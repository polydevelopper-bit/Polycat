// SPDX-License-Identifier: AGPL-3.0-or-later

//! Every package's shader, run on the CPU: translated to Rust ahead of time
//! (`generate.rs` writes `gen.rs`), so the CPU draws what the GPU would.
//!
//! A shader runs once a pixel. One that turns out to be a function of the
//! pixel's colour alone - found by asking it - is run once over a table
//! instead, and a frame then costs what a hand-written colour filter does.

#[allow(warnings, clippy::all)]
mod r#gen;
#[cfg(test)]
mod generate;
mod rt;

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, OnceLock};

use concat_core::frame::Frame;
use concat_core::{ShaderPass, TransitionPass};

use self::r#gen::{EFFECTS, Entry, Layout, TRANSITIONS};
use self::rt::{Ctx, Picture};
use crate::kernels::{NODES, Table, in_rows};
use crate::reference::encoded;

fn effect_of(package: &str) -> Option<(&'static [Entry], Layout)> {
    EFFECTS
        .iter()
        .find(|(id, _, _)| *id == package)
        .map(|(_, entries, layout)| (*entries, *layout))
}

/// Whether the CPU has `package`'s shader.
pub(crate) fn handles(package: &str) -> bool {
    effect_of(package).is_some() || TRANSITIONS.iter().any(|(id, _, _)| *id == package)
}

fn light() -> &'static [f32; 256] {
    static LIGHT: OnceLock<[f32; 256]> = OnceLock::new();
    LIGHT.get_or_init(|| std::array::from_fn(|i| (i as f32 / 255.0).powf(2.4)))
}

fn linear_picture(frame: &Frame) -> Vec<[f32; 4]> {
    let light = light();
    frame
        .pixels()
        .chunks_exact(4)
        .map(|p| {
            [
                light[usize::from(p[0])],
                light[usize::from(p[1])],
                light[usize::from(p[2])],
                f32::from(p[3]) / 255.0,
            ]
        })
        .collect()
}

fn store(pixel: &mut [u8], value: [f32; 4]) {
    for c in 0..3 {
        pixel[c] = encoded(value[c]);
    }
    pixel[3] = (value[3].clamp(0.0, 1.0) * 255.0).round() as u8;
}

/// What the `frame` uniform holds, at the offsets the shader reads.
fn uniforms(layout: Layout, width: u32, height: u32, rest: [f32; 4]) -> Vec<u8> {
    let [time, intensity, clip_time, progress] = rest;
    let mut bytes = vec![0u8; 32];
    for (name, at) in layout {
        let at = *at as usize;
        let mut put = |at: usize, value: f32| {
            if let Some(slot) = bytes.get_mut(at..at + 4) {
                slot.copy_from_slice(&value.to_le_bytes());
            }
        };
        match *name {
            "size" => {
                put(at, width as f32);
                put(at + 4, height as f32);
            }
            "time" => put(at, time),
            "intensity" => put(at, intensity),
            "clip_time" => put(at, clip_time),
            "progress" => put(at, progress),
            _ => {}
        }
    }
    bytes
}

/// Draws `entry` over every pixel of a picture `width` by `height`.
fn fill(ctx: &Ctx<'_>, entry: Entry, width: usize, height: usize) -> Vec<[f32; 4]> {
    let mut out = vec![[0.0f32; 4]; width * height];
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    let rows = height.div_ceil(cores).max(1);
    std::thread::scope(|scope| {
        for (band, lines) in out.chunks_mut(rows * width).enumerate() {
            scope.spawn(move || {
                for (i, value) in lines.iter_mut().enumerate() {
                    let (x, y) = (i % width, band * rows + i / width);
                    let uv = [
                        (x as f32 + 0.5) / width as f32,
                        (y as f32 + 0.5) / height as f32,
                    ];
                    *value = entry(ctx, uv);
                }
            });
        }
    });
    out
}

/// One pixel of `entry` over a picture that is `colour` everywhere.
fn answer(entry: Entry, frame: &[u8], params: &[u8], colour: [f32; 4], uv: [f32; 2]) -> [f32; 4] {
    let data = [colour];
    let mut ctx = Ctx {
        pictures: [Picture::NONE; 16],
        frame,
        params,
    };
    ctx.pictures[0] = Picture {
        data: &data,
        width: 1,
        height: 1,
    };
    entry(&ctx, uv)
}

/// Whether `entry` gives each pixel an answer that depends on its colour
/// alone: the same wherever it is, whatever is around it, and with its
/// opacity left as it was.
fn colour_alone(entry: Entry, frame: &[u8], params: &[u8]) -> bool {
    let near = |a: [f32; 4], b: [f32; 4]| (0..4).all(|i| (a[i] - b[i]).abs() < 1e-5);
    // A small picture of different colours, asked at the middle of each.
    let data: Vec<[f32; 4]> = (0..16)
        .map(|i| {
            let v = i as f32 / 15.0;
            [
                v,
                1.0 - v,
                (v * 7.0).fract(),
                if i % 5 == 0 { 0.5 } else { 1.0 },
            ]
        })
        .collect();
    let mut ctx = Ctx {
        pictures: [Picture::NONE; 16],
        frame,
        params,
    };
    ctx.pictures[0] = Picture {
        data: &data,
        width: 4,
        height: 4,
    };
    (0..16).all(|i| {
        let uv = [(i % 4) as f32 / 4.0 + 0.125, (i / 4) as f32 / 4.0 + 0.125];
        let here = entry(&ctx, uv);
        let alone = answer(entry, frame, params, data[i], uv);
        let elsewhere = answer(entry, frame, params, data[i], [0.031, 0.947]);
        near(here, alone) && near(alone, elsewhere) && (alone[3] - data[i][3]).abs() < 1e-3
    })
}

/// The table of a colour-only shader, kept while its settings hold.
fn table(entry: Entry, frame: &[u8], params: &[u8], key: &str) -> Arc<Table> {
    type Kept = (Vec<u8>, Arc<Table>);
    static CACHE: Mutex<VecDeque<Kept>> = Mutex::new(VecDeque::new());
    // Asked for one colour, so a shader that moves with time bakes afresh
    // when it has moved and one that does not is baked once.
    let witness = answer(entry, frame, params, [0.21, 0.47, 0.73, 1.0], [0.5, 0.5]);
    let mut id = key.as_bytes().to_vec();
    id.extend_from_slice(params);
    for value in witness {
        id.extend_from_slice(&value.to_le_bytes());
    }
    let mut cache = CACHE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some((_, table)) = cache.iter().find(|(k, _)| *k == id) {
        return Arc::clone(table);
    }
    let light = light();
    let level = |i: usize| light[(i * 255 + (NODES - 1) / 2) / (NODES - 1)];
    let mut nodes = Vec::with_capacity(NODES * NODES * NODES);
    for b in 0..NODES {
        for g in 0..NODES {
            for r in 0..NODES {
                let out = answer(
                    entry,
                    frame,
                    params,
                    [level(r), level(g), level(b), 1.0],
                    [0.5, 0.5],
                );
                nodes.push(std::array::from_fn(|c| u16::from(encoded(out[c])) * 256));
            }
        }
    }
    let made = Arc::new(Table(nodes));
    cache.push_front((id, Arc::clone(&made)));
    cache.truncate(16);
    made
}

/// Runs an effect's passes over `frame`. `false`, with the frame as it was,
/// when there is no translation of the package.
pub(crate) fn run_effect(frame: &mut Frame, pass: &ShaderPass, time: f32, clip_time: f32) -> bool {
    let Some((entries, layout)) = effect_of(&pass.package) else {
        return false;
    };
    let (width, height) = (frame.width(), frame.height());
    let Some((&last, stages)) = entries.split_last() else {
        return false;
    };
    if width == 0 || height == 0 || stages.len() != pass.stages.len() || stages.len() > 14 {
        return false;
    }
    let intensity = pass.intensity.clamp(0.0, 1.0);
    let uniform = uniforms(layout, width, height, [time, intensity, clip_time, 0.0]);
    let mut params = pass.params.clone();
    params.resize(params.len().max(ShaderPass::MIN_PARAMS), 0);
    if stages.is_empty() && colour_alone(last, &uniform, &params) {
        let table = table(last, &uniform, &params, &pass.key);
        in_rows(frame.pixels_mut(), width as usize, |_, band| {
            table.apply_to(band)
        });
        return true;
    }
    let source = linear_picture(frame);
    let mut drawn: Vec<(Vec<[f32; 4]>, usize, usize)> = Vec::new();
    let result = {
        let context = |drawn: &[(Vec<[f32; 4]>, usize, usize)], run: Entry, w: usize, h: usize| {
            let mut ctx = Ctx {
                pictures: [Picture::NONE; 16],
                frame: &uniform,
                params: &params,
            };
            ctx.pictures[0] = Picture {
                data: &source,
                width: width as usize,
                height: height as usize,
            };
            for (slot, (data, w, h)) in drawn.iter().enumerate() {
                ctx.pictures[2 + slot] = Picture {
                    data,
                    width: *w,
                    height: *h,
                };
            }
            fill(&ctx, run, w, h)
        };
        for (stage, &run) in pass.stages.iter().zip(stages) {
            let (w, h) = stage.size(width, height);
            let picture = context(&drawn, run, w as usize, h as usize);
            drawn.push((picture, w as usize, h as usize));
        }
        context(&drawn, last, width as usize, height as usize)
    };
    for (pixel, value) in frame.pixels_mut().chunks_exact_mut(4).zip(result) {
        store(pixel, value);
    }
    true
}

/// The transition's own shader from `from` to `to`.
pub(crate) fn run_transition(
    from: &Frame,
    to: &Frame,
    pass: &TransitionPass,
    time: f32,
) -> Option<Frame> {
    let package = pass.key.split_once('@')?.0;
    let (_, entry, layout) = TRANSITIONS.iter().find(|(id, _, _)| *id == package)?;
    let (width, height) = (from.width(), from.height());
    if width == 0 || height == 0 || to.width() != width || to.height() != height {
        return None;
    }
    let uniform = uniforms(layout, width, height, [time, 1.0, 0.0, pass.progress]);
    let mut params = pass.params.clone();
    params.resize(params.len().max(ShaderPass::MIN_PARAMS), 0);
    let (outgoing, incoming) = (linear_picture(from), linear_picture(to));
    let mut ctx = Ctx {
        pictures: [Picture::NONE; 16],
        frame: &uniform,
        params: &params,
    };
    for (slot, data) in [(0, &outgoing), (1, &incoming)] {
        ctx.pictures[slot] = Picture {
            data,
            width: width as usize,
            height: height as usize,
        };
    }
    let result = fill(&ctx, *entry, width as usize, height as usize);
    let mut frame = Frame::black(width, height);
    for (pixel, value) in frame.pixels_mut().chunks_exact_mut(4).zip(result) {
        store(pixel, value);
    }
    Some(frame)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use concat_effects::Catalogue;

    use super::*;

    fn picture(width: u32, height: u32) -> Frame {
        let mut pixels = Vec::new();
        for y in 0..height {
            for x in 0..width {
                let r = (x * 255 / width) as u8;
                let g = (y * 255 / height) as u8;
                let b = if (x / 8 + y / 8) % 2 == 0 { 200 } else { 40 };
                pixels.extend_from_slice(&[r, g, b, 255]);
            }
        }
        Frame::from_rgba(width, height, pixels).expect("sized")
    }

    fn mean(a: &Frame, b: &Frame) -> f64 {
        let total: u64 = a
            .pixels()
            .iter()
            .zip(b.pixels())
            .map(|(x, y)| u64::from(x.abs_diff(*y)))
            .sum();
        total as f64 / a.pixels().len() as f64
    }

    fn pass_of(id: &str) -> Option<ShaderPass> {
        Catalogue::builtin()
            .get(id)
            .and_then(|p| p.pass(&BTreeMap::new(), None))
    }

    #[test]
    fn translations_agree_with_the_kernels_written_by_hand() {
        for name in [
            "exposure",
            "contrast",
            "saturation",
            "warm",
            "cool",
            "teal-orange",
            "mono",
            "vintage",
            "vignette",
            "mirror",
        ] {
            let pass = pass_of(&format!("concat.{name}")).expect("a package");
            let source = picture(96, 54);
            let mut hand = source.clone();
            crate::kernels::run(&mut hand, std::slice::from_ref(&pass), 1.3, 0.2);
            let mut translated = source.clone();
            assert!(run_effect(&mut translated, &pass, 1.3, 0.2), "{name}");
            let apart = mean(&hand, &translated);
            assert!(apart < 3.0, "{name}: {apart} apart");
        }
    }

    #[test]
    fn every_effect_in_the_catalogue_runs() {
        let catalogue = Catalogue::builtin();
        let mut still = Vec::new();
        let mut run = 0;
        for package in catalogue.packages() {
            let id = package.manifest.effect.id.clone();
            let Some(pass) = pass_of(&id) else {
                continue;
            };
            assert!(handles(&id), "{id} has no translation");
            let source = picture(96, 54);
            let mut frame = source.clone();
            assert!(run_effect(&mut frame, &pass, 1.7, 0.3), "{id}");
            run += 1;
            if mean(&frame, &source) < 0.05 {
                still.push(id);
            }
        }
        println!("{run} effects ran; unchanged at their defaults: {still:?}");
        assert!(run > 90, "{run}");
        assert!(still.len() < 12, "{still:?}");
    }

    #[test]
    fn every_transition_starts_and_ends_where_it_should() {
        let catalogue = Catalogue::builtin();
        let from = picture(64, 36);
        let mut to = Frame::black(64, 36);
        to.fill([30, 90, 220, 255]);
        let mut wrong = Vec::new();
        for package in catalogue.packages() {
            let id = package.manifest.effect.id.clone();
            let at = |progress: f64| {
                let pass = catalogue.transition_pass(&id, &BTreeMap::new(), progress)?;
                Some(run_transition(&from, &to, &pass, 1.0).expect("translated"))
            };
            let (Some(start), Some(end)) = (at(0.0), at(1.0)) else {
                continue;
            };
            if mean(&start, &from) > 12.0 || mean(&end, &to) > 12.0 {
                wrong.push((id, mean(&start, &from), mean(&end, &to)));
            }
        }
        assert!(wrong.len() <= 2, "{wrong:?}");
        println!("transitions off at an end: {wrong:?}");
    }

    /// `cargo test --release -p concat-render shader_speed -- --ignored --nocapture`
    #[test]
    #[ignore = "a measurement, not a check"]
    fn shader_speed() {
        let catalogue = Catalogue::builtin();
        let source = picture(240, 135);
        let mut times = Vec::new();
        for package in catalogue.packages() {
            let id = package.manifest.effect.id.clone();
            if crate::draws_on_cpu(&id)
                && let Some(pass) = pass_of(&id)
            {
                let mut frame = source.clone();
                crate::run_effects(&mut frame, std::slice::from_ref(&pass), 1.0, 0.2);
                let start = std::time::Instant::now();
                for n in 0..3 {
                    let mut frame = source.clone();
                    crate::run_effects(
                        &mut frame,
                        std::slice::from_ref(&pass),
                        1.0 + n as f32 / 30.0,
                        0.2,
                    );
                }
                times.push((start.elapsed().as_secs_f64() * 1000.0 / 3.0, id));
            }
        }
        times.sort_by(|a, b| b.0.total_cmp(&a.0));
        let total: f64 = times.iter().map(|t| t.0).sum();
        println!("240x135: {} effects, {:.0} ms in all", times.len(), total);
        for (ms, id) in times.iter().take(14) {
            println!("  slowest {id}: {ms:.1} ms");
        }
    }
}
