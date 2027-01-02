// SPDX-License-Identifier: AGPL-3.0-or-later

//! Every package's shader, run on the CPU: translated to Rust ahead of time
//! (`generate.rs` writes `gen.rs`), so the CPU draws what the GPU would.
//!
//! A shader runs once a pixel. One that turns out to be a function of the
//! pixel's colour alone - found by asking it - is run once over a table
//! instead, and a frame then costs what a hand-written colour filter does.

mod blur;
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
        blurs: Default::default(),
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
        blurs: Default::default(),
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

/// How much smaller a preview works a shader out: by half each way, then
/// scaled back, on a build drawing the quick way. The uniforms keep the full
/// size, so blurs and grain stay as wide as they were; only the fineness
/// halves. An export is never reduced, whatever its size.
fn preview_shrink(width: u32, height: u32) -> usize {
    let preview = crate::quick_draw_enabled() && !crate::reference::exporting_now();
    if preview && width.max(height) <= 480 && width.min(height) >= 8 {
        2
    } else {
        1
    }
}

/// Averages `shrink`-square blocks.
fn smaller(
    data: &[[f32; 4]],
    width: usize,
    height: usize,
    shrink: usize,
) -> (Vec<[f32; 4]>, usize, usize) {
    let (w, h) = (width.div_ceil(shrink), height.div_ceil(shrink));
    let mut out = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let mut sum = [0.0f32; 4];
            let mut count = 0.0;
            for dy in 0..shrink {
                for dx in 0..shrink {
                    let (sx, sy) = (x * shrink + dx, y * shrink + dy);
                    if sx < width && sy < height {
                        let texel = data[sy * width + sx];
                        for c in 0..4 {
                            sum[c] += texel[c];
                        }
                        count += 1.0;
                    }
                }
            }
            out.push(sum.map(|v| v / count));
        }
    }
    (out, w, h)
}

/// Writes `data`, `w` by `h`, over the whole of `frame`, scaled bilinearly.
fn store_scaled(frame: &mut Frame, data: &[[f32; 4]], w: usize, h: usize) {
    let (width, height) = (frame.width() as usize, frame.height() as usize);
    if (w, h) == (width, height) {
        for (pixel, value) in frame.pixels_mut().chunks_exact_mut(4).zip(data) {
            store(pixel, *value);
        }
        return;
    }
    let picture = Picture {
        data,
        width: w,
        height: h,
    };
    for (i, pixel) in frame.pixels_mut().chunks_exact_mut(4).enumerate() {
        let uv = [
            ((i % width) as f32 + 0.5) / width as f32,
            ((i / width) as f32 + 0.5) / height as f32,
        ];
        store(pixel, picture.sample(uv));
    }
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
    let shrink = preview_shrink(width, height);
    let full = linear_picture(frame);
    let (source, source_w, source_h) = if shrink > 1 {
        smaller(&full, width as usize, height as usize, shrink)
    } else {
        (full, width as usize, height as usize)
    };
    let mut drawn: Vec<(Vec<[f32; 4]>, usize, usize)> = Vec::new();
    let result = {
        let context = |drawn: &[(Vec<[f32; 4]>, usize, usize)], run: Entry, w: usize, h: usize| {
            let mut ctx = Ctx {
                pictures: [Picture::NONE; 16],
                frame: &uniform,
                params: &params,
                blurs: Default::default(),
            };
            ctx.pictures[0] = Picture {
                data: &source,
                width: source_w,
                height: source_h,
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
            let (w, h) = ((w as usize).div_ceil(shrink), (h as usize).div_ceil(shrink));
            let picture = context(&drawn, run, w, h);
            drawn.push((picture, w, h));
        }
        context(&drawn, last, source_w, source_h)
    };
    store_scaled(frame, &result, source_w, source_h);
    true
}

/// Each pixel's angle clockwise from twelve (nought to one) and the length
/// of that circle through it in pixels: what the clock wipe's shape is made
/// of, worked out once a size and kept.
fn clock_face(width: usize, height: usize) -> Arc<Vec<[f32; 2]>> {
    type Kept = Option<(usize, usize, Arc<Vec<[f32; 2]>>)>;
    static FACE: Mutex<Kept> = Mutex::new(None);
    let mut kept = FACE.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some((w, h, face)) = kept.as_ref()
        && (*w, *h) == (width, height)
    {
        return Arc::clone(face);
    }
    let face: Arc<Vec<[f32; 2]>> = Arc::new(
        (0..width * height)
            .map(|i| {
                let x = (i % width) as f32 + 0.5 - width as f32 / 2.0;
                let y = (i / width) as f32 + 0.5 - height as f32 / 2.0;
                let turned = (x.atan2(-y) / std::f32::consts::TAU).rem_euclid(1.0);
                [turned, (x * x + y * y).sqrt() * std::f32::consts::TAU]
            })
            .collect(),
    );
    *kept = Some((width, height, Arc::clone(&face)));
    face
}

/// `concat.clock-wipe` without running its shader for every pixel: off the
/// hand's edge a pixel is one picture's or the other's, copied, and only the
/// pixel and a half the shader softens is mixed, in light as it mixes.
fn clock_wipe(from: &Frame, to: &Frame, progress: f32) -> Frame {
    let (width, height) = (from.width() as usize, from.height() as usize);
    let face = clock_face(width, height);
    let p = progress.clamp(0.0, 1.0);
    let light = light();
    let mut out = Frame::black(from.width(), from.height());
    in_rows(out.pixels_mut(), width, |top, band| {
        let start = top * width;
        let end = start + band.len() / 4;
        let pairs = from.pixels()[start * 4..end * 4]
            .chunks_exact(4)
            .zip(to.pixels()[start * 4..end * 4].chunks_exact(4));
        for ((pixel, (a, b)), &[turned, arc]) in
            band.chunks_exact_mut(4).zip(pairs).zip(&face[start..end])
        {
            let behind = (p - turned) * arc;
            if p >= 1.0 || behind >= 0.75 {
                pixel.copy_from_slice(b);
            } else if behind <= -0.75 {
                pixel.copy_from_slice(a);
            } else {
                let t = (behind + 0.75) / 1.5;
                let w = t * t * (3.0 - 2.0 * t);
                let mix = |a: f32, b: f32| a + (b - a) * w;
                let value = [
                    mix(light[usize::from(a[0])], light[usize::from(b[0])]),
                    mix(light[usize::from(a[1])], light[usize::from(b[1])]),
                    mix(light[usize::from(a[2])], light[usize::from(b[2])]),
                    mix(f32::from(a[3]) / 255.0, f32::from(b[3]) / 255.0),
                ];
                store(pixel, value);
            }
        }
    });
    out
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
    if package == "concat.clock-wipe" {
        return Some(clock_wipe(from, to, pass.progress));
    }
    let uniform = uniforms(layout, width, height, [time, 1.0, 0.0, pass.progress]);
    let mut params = pass.params.clone();
    params.resize(params.len().max(ShaderPass::MIN_PARAMS), 0);
    let shrink = preview_shrink(width, height);
    let prepared = |frame: &Frame| {
        let full = linear_picture(frame);
        if shrink > 1 {
            smaller(&full, width as usize, height as usize, shrink)
        } else {
            (full, width as usize, height as usize)
        }
    };
    let ((outgoing, w, h), (incoming, _, _)) = (prepared(from), prepared(to));
    let mut ctx = Ctx {
        pictures: [Picture::NONE; 16],
        frame: &uniform,
        params: &params,
        blurs: Default::default(),
    };
    for (slot, data) in [(0, &outgoing), (1, &incoming)] {
        ctx.pictures[slot] = Picture {
            data,
            width: w,
            height: h,
        };
    }
    let result = fill(&ctx, *entry, w, h);
    let mut frame = Frame::black(width, height);
    store_scaled(&mut frame, &result, w, h);
    Some(frame)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use concat_effects::Catalogue;

    use super::*;

    /// The hand-written clock wipe is the translated shader's picture.
    #[test]
    fn the_clock_wipe_is_the_shader_s_own() {
        let from = picture(96, 54);
        let mut to = picture(96, 54);
        for pixel in to.pixels_mut().chunks_exact_mut(4) {
            pixel.swap(0, 2);
        }
        let (_, entry, layout) = TRANSITIONS
            .iter()
            .find(|(id, _, _)| *id == "concat.clock-wipe")
            .expect("translated");
        for progress in [0.0, 0.2, 0.5, 0.83, 1.0] {
            let uniform = uniforms(layout, 96, 54, [0.0, 1.0, 0.0, progress]);
            let params = vec![0u8; ShaderPass::MIN_PARAMS];
            let (outgoing, incoming) = (linear_picture(&from), linear_picture(&to));
            let mut ctx = Ctx {
                pictures: [Picture::NONE; 16],
                frame: &uniform,
                params: &params,
                blurs: Default::default(),
            };
            for (slot, data) in [(0, &outgoing), (1, &incoming)] {
                ctx.pictures[slot] = Picture {
                    data,
                    width: 96,
                    height: 54,
                };
            }
            let mut shader = Frame::black(96, 54);
            store_scaled(&mut shader, &fill(&ctx, *entry, 96, 54), 96, 54);
            let quick = clock_wipe(&from, &to, progress);
            let worst = quick
                .pixels()
                .iter()
                .zip(shader.pixels())
                .map(|(a, b)| a.abs_diff(*b))
                .max()
                .unwrap_or(0);
            assert!(worst <= 1, "at {progress}: {worst}");
        }
    }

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

    #[test]
    fn a_reduced_preview_looks_like_the_full_one() {
        let source = picture(160, 90);
        for name in ["soft-light", "vhs", "neon", "corona"] {
            let pass = pass_of(&format!("concat.{name}")).expect("a package");
            let full_size = {
                let mut frame = source.clone();
                run_effect(&mut frame, &pass, 1.0, 0.2);
                frame
            };
            let full = linear_picture(&source);
            let (small, w, h) = smaller(&full, 160, 90, 2);
            let mut frame = source.clone();
            store_scaled(&mut frame, &small, w, h);
            let mut reduced = frame.clone();
            run_effect(&mut reduced, &pass, 1.0, 0.2);
            assert!(
                mean(&full_size, &reduced) < 20.0,
                "{name}: {}",
                mean(&full_size, &reduced)
            );
        }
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
