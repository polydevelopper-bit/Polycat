// SPDX-License-Identifier: AGPL-3.0-or-later

//! Optimizations tried out here before the engine is changed. Nothing in
//! this file is used by the app: each section times a possible new way
//! beside the way the app does it now, and says how far its picture is from
//! the current one, so the choice is made on numbers from the PC itself.

use std::collections::BTreeMap;

use concat_core::frame::Frame;
use concat_effects::Catalogue;
use concat_render::{Compositor, CpuCompositor, FramePlan};

use crate::measure::measure;
use crate::sections::layer;
use crate::{Report, synth};

/// `(mean, largest)` difference of the colour channels, in levels of 255.
fn difference(a: &[u8], b: &[u8]) -> (f64, u8) {
    if a.len() != b.len() || a.is_empty() {
        return (f64::INFINITY, 255);
    }
    let (mut total, mut most) = (0u64, 0u8);
    for (p, q) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        for c in 0..3 {
            let d = p[c].abs_diff(q[c]);
            total += u64::from(d);
            most = most.max(d);
        }
    }
    (total as f64 / (a.len() / 4 * 3) as f64, most)
}

/// One line a decision can be read from.
fn verdict(report: &mut Report, what: &str, now: f64, new: f64, differs: (f64, u8)) {
    report.line(format!(
        "CANDIDATE {what}: now {now:.2} ms, new {new:.2} ms, {:.2}x as fast; picture differs by {:.2} on average, {} at most",
        now / new.max(1e-6),
        differs.0,
        differs.1
    ));
}

/// A bilinear resize, edges held.
fn resize(source: &Frame, width: u32, height: u32) -> Frame {
    let (sw, sh) = (source.width() as usize, source.height() as usize);
    let src = source.pixels();
    let mut out = Frame::black(width, height);
    let (w, h) = (width as usize, height as usize);
    // Positions in 1/256ths of a source pixel.
    let at = |i: usize, from: usize, to: usize| -> (usize, usize, u32) {
        let p = (((2 * i + 1) * from * 128) / to).saturating_sub(128);
        let low = (p >> 8).min(from - 1);
        (low, (low + 1).min(from - 1), (p & 255) as u32)
    };
    let columns: Vec<_> = (0..w).map(|x| at(x, sw, w)).collect();
    for (y, row) in out.pixels_mut().chunks_exact_mut(w * 4).enumerate() {
        let (y0, y1, fy) = at(y, sh, h);
        for (x, pixel) in row.chunks_exact_mut(4).enumerate() {
            let (x0, x1, fx) = columns[x];
            for c in 0..4 {
                let get = |x: usize, y: usize| u32::from(src[(y * sw + x) * 4 + c]);
                let top = get(x0, y0) * (256 - fx) + get(x1, y0) * fx;
                let low = get(x0, y1) * (256 - fx) + get(x1, y1) * fx;
                pixel[c] = ((top * (256 - fy) + low * fy + 32768) >> 16) as u8;
            }
        }
    }
    out
}

// ── the 5x5 blur behind `soften` and `halation` ─────────────────────────

/// Where each of the five taps of an axis reads, for every position: two
/// neighbours and the weight of the second.
fn taps(length: usize, spacing: f32) -> Vec<[(usize, usize, f32); 5]> {
    (0..length)
        .map(|i| {
            std::array::from_fn(|k| {
                let p = (i as f32 + (k as f32 - 2.0) * spacing).clamp(0.0, length as f32 - 1.0);
                let low = p as usize;
                (low, (low + 1).min(length - 1), p - low as f32)
            })
        })
        .collect()
}

/// What a glow keeps of a pixel: its colour, weighted by how far it is past
/// the threshold.
fn bright(rgb: [f32; 3]) -> [f32; 3] {
    let luma = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
    let t = ((luma - 0.5) / 0.5).clamp(0.0, 1.0);
    let keep = t * t * (3.0 - 2.0 * t);
    [rgb[0] * keep, rgb[1] * keep, rgb[2] * keep]
}

fn store(pixel: &mut [u8], sum: [f32; 3]) {
    for c in 0..3 {
        pixel[c] = (sum[c] / 25.0 * 255.0 + 0.5) as u8;
    }
    pixel[3] = 255;
}

/// The shader's way: twenty-five bilinear reads for every pixel, and for a
/// glow the brightness test after each.
fn blur_per_tap(source: &Frame, out: &mut Frame, spacing: f32, glow: bool) {
    let (w, h) = (source.width() as usize, source.height() as usize);
    let src = source.pixels();
    let (xs, ys) = (taps(w, spacing), taps(h, spacing));
    let get = |x: usize, y: usize, c: usize| f32::from(src[(y * w + x) * 4 + c]) / 255.0;
    for (i, pixel) in out.pixels_mut().chunks_exact_mut(4).enumerate() {
        let (x, y) = (i % w, i / w);
        let mut sum = [0.0f32; 3];
        for &(y0, y1, fy) in &ys[y] {
            for &(x0, x1, fx) in &xs[x] {
                let mut s: [f32; 3] = std::array::from_fn(|c| {
                    let top = get(x0, y0, c) + (get(x1, y0, c) - get(x0, y0, c)) * fx;
                    let low = get(x0, y1, c) + (get(x1, y1, c) - get(x0, y1, c)) * fx;
                    top + (low - top) * fy
                });
                if glow {
                    s = bright(s);
                }
                for c in 0..3 {
                    sum[c] += s[c];
                }
            }
        }
        store(pixel, sum);
    }
}

/// The same sum in two passes, along and then down: ten reads a pixel, and
/// the brightness test once. Both buffers are kept between frames.
fn blur_two_pass(
    source: &Frame,
    out: &mut Frame,
    spacing: f32,
    glow: bool,
    first: &mut Vec<[f32; 3]>,
    along: &mut Vec<[f32; 3]>,
) {
    let (w, h) = (source.width() as usize, source.height() as usize);
    let (xs, ys) = (taps(w, spacing), taps(h, spacing));
    first.clear();
    first.extend(source.pixels().chunks_exact(4).map(|p| {
        let rgb = std::array::from_fn(|c| f32::from(p[c]) / 255.0);
        if glow { bright(rgb) } else { rgb }
    }));
    along.clear();
    for row in first.chunks_exact(w) {
        along.extend(xs.iter().map(|taps| {
            let mut sum = [0.0f32; 3];
            for &(x0, x1, f) in taps {
                for c in 0..3 {
                    sum[c] += row[x0][c] + (row[x1][c] - row[x0][c]) * f;
                }
            }
            sum
        }));
    }
    for (i, pixel) in out.pixels_mut().chunks_exact_mut(4).enumerate() {
        let (x, y) = (i % w, i / w);
        let mut sum = [0.0f32; 3];
        for &(y0, y1, f) in &ys[y] {
            let (a, b) = (along[y0 * w + x], along[y1 * w + x]);
            for c in 0..3 {
                sum[c] += a[c] + (b[c] - a[c]) * f;
            }
        }
        store(pixel, sum);
    }
}

pub fn blur(report: &mut Report) {
    report.head("candidate: the 5x5 blur of `soften` and `halation`, in two passes");
    report.line(
        "14 effects use it: soft-light, film, neon, vhs, night, vivid, dreamy, blush and others.",
    );
    let (w, h) = (480, 270);
    let picture = synth::frame(w, h, 4);
    let catalogue = Catalogue::builtin();
    for name in ["soft-light", "dreamy"] {
        let Some(pass) = catalogue
            .get(&format!("concat.{name}"))
            .and_then(|package| package.pass(&BTreeMap::new(), None))
        else {
            continue;
        };
        report.step(&format!("{name} as it is"), |report| {
            let stat = measure(200, || {
                let mut frame = picture.clone();
                concat_render::run_effects(&mut frame, std::slice::from_ref(&pass), 1.0, 0.2);
                std::hint::black_box(frame);
            });
            report.timing(
                &format!("the whole concat.{name} at {w}x{h}, for scale"),
                stat,
                "frame",
            );
            Ok(())
        });
    }
    let (mut first, mut along) = (Vec::new(), Vec::new());
    for (label, spacing, glow) in [
        ("soften, radius 3", 1.5, false),
        ("halation, radius 10", 5.0, true),
    ] {
        report.step(label, |report| {
            let mut old = Frame::black(w, h);
            let mut new = Frame::black(w, h);
            let now = measure(300, || blur_per_tap(&picture, &mut old, spacing, glow));
            let two = measure(300, || {
                blur_two_pass(&picture, &mut new, spacing, glow, &mut first, &mut along);
            });
            let differs = difference(old.pixels(), new.pixels());
            verdict(report, label, now.avg_ms, two.avg_ms, differs);
            Ok(())
        });
    }
}

// ── drawing the preview smaller ─────────────────────────────────────────

pub fn smaller_preview(report: &mut Report) {
    report.head(
        "candidate: heavy looks and transitions drawn at a quarter of the pixels, then enlarged",
    );
    let catalogue = Catalogue::builtin();
    let (w, h) = (480, 270);
    let picture = synth::frame(w, h, 4);
    let other = synth::frame(w, h, 9);
    // As the monitor draws them: the engine's own preview halving stays on.
    concat_render::force_quick_draw(true);
    for name in ["soft-light", "film", "vhs", "neon"] {
        let Some(pass) = catalogue
            .get(&format!("concat.{name}"))
            .and_then(|package| package.pass(&BTreeMap::new(), None))
        else {
            continue;
        };
        report.step(&format!("small {name}"), |report| {
            let run = |frame: &mut Frame| {
                concat_render::run_effects(frame, std::slice::from_ref(&pass), 1.0, 0.2);
            };
            let mut old = picture.clone();
            let now = measure(200, || {
                old = picture.clone();
                run(&mut old);
            });
            let mut new = picture.clone();
            let small = measure(200, || {
                let mut frame = resize(&picture, w / 2, h / 2);
                run(&mut frame);
                new = resize(&frame, w, h);
            });
            let differs = difference(old.pixels(), new.pixels());
            verdict(report, name, now.avg_ms, small.avg_ms, differs);
            Ok(())
        });
    }
    for name in [
        "luma-wipe",
        "clock-wipe",
        "glitch-warp",
        "zoom-blur-transition",
        "doors",
    ] {
        let Some(pass) =
            catalogue.transition_pass(&format!("concat.{name}"), &BTreeMap::new(), 0.5)
        else {
            report.line(format!("{name}: not in this build"));
            continue;
        };
        report.step(&format!("small {name}"), |report| {
            let mut old = None;
            let now = measure(200, || {
                old = CpuCompositor.combine(w, h, 0.0, &picture, &other, &pass);
            });
            let mut new = None;
            let small = measure(200, || {
                let from = resize(&picture, w / 2, h / 2);
                let to = resize(&other, w / 2, h / 2);
                new = CpuCompositor
                    .combine(w / 2, h / 2, 0.0, &from, &to, &pass)
                    .map(|frame| resize(&frame, w, h));
            });
            let (old, new) = (old.ok_or("not drawn")?, new.ok_or("not drawn small")?);
            let differs = difference(old.pixels(), new.pixels());
            verdict(report, name, now.avg_ms, small.avg_ms, differs);
            Ok(())
        });
    }
    concat_render::unforce_quick_draw();
}

// ── a wipe's shape worked out once ──────────────────────────────────────

pub fn cached_mask(report: &mut Report) {
    report
        .head("candidate: a wipe's shape worked out once and kept, then blended in whole numbers");
    let (w, h) = (480u32, 270u32);
    let from = synth::frame(w, h, 1);
    let to = synth::frame(w, h, 9);
    let Some(pass) =
        Catalogue::builtin().transition_pass("concat.clock-wipe", &BTreeMap::new(), 0.5)
    else {
        return;
    };
    report.step("clock wipe", |report| {
        concat_render::force_quick_draw(true);
        let mut old = None;
        let now = measure(200, || {
            old = CpuCompositor.combine(w, h, 0.0, &from, &to, &pass);
        });
        concat_render::unforce_quick_draw();
        let old = old.ok_or("not drawn")?;
        // Each pixel's angle from twelve o'clock, 0..65535: made once.
        let angles: Vec<u16> = (0..w * h)
            .map(|i| {
                let x = (i % w) as f32 + 0.5 - w as f32 / 2.0;
                let y = (i / w) as f32 + 0.5 - h as f32 / 2.0;
                let turn = x.atan2(-y) / std::f32::consts::TAU;
                (turn.rem_euclid(1.0) * 65535.0) as u16
            })
            .collect();
        let mut new = Frame::black(w, h);
        let kept = measure(200, || {
            let edge = 32768i32;
            let out = new.pixels_mut().chunks_exact_mut(4);
            let pairs = from
                .pixels()
                .chunks_exact(4)
                .zip(to.pixels().chunks_exact(4));
            for ((pixel, (a, b)), &angle) in out.zip(pairs).zip(&angles) {
                let mix = ((edge - i32::from(angle)) / 2 + 128).clamp(0, 256) as u32;
                for c in 0..4 {
                    pixel[c] = ((u32::from(a[c]) * (256 - mix) + u32::from(b[c]) * mix) >> 8) as u8;
                }
            }
        });
        let differs = difference(old.pixels(), new.pixels());
        verdict(
            report,
            "clock wipe from a kept mask",
            now.avg_ms,
            kept.avg_ms,
            differs,
        );
        Ok(())
    });
}

// ── rotation in whole numbers ───────────────────────────────────────────

pub fn rotation(report: &mut Report) {
    report.head("candidate: a rotated clip sampled in whole numbers");
    let source = std::sync::Arc::new(synth::frame(1920, 1080, 0));
    for (w, h) in [(480u32, 270u32), (960, 540)] {
        report.step(&format!("rotation at {w}x{h}"), |report| {
            let mut turned = layer(&source);
            turned.transform.rotation = 10.0;
            let plan = FramePlan {
                layers: vec![turned],
                ..FramePlan::empty(w, h)
            };
            concat_render::force_quick_draw(true);
            let mut old = Frame::black(w, h);
            let now = measure(200, || old = CpuCompositor.render(&plan));
            concat_render::unforce_quick_draw();
            let (sw, sh) = (source.width() as i32, source.height() as i32);
            let src = source.pixels();
            let scale = f64::from(sw) / f64::from(w);
            let (sin, cos) = 10f64.to_radians().sin_cos();
            let fixed = |v: f64| (v * 65536.0) as i32;
            let (dx, dy) = (fixed(cos * scale), fixed(-sin * scale));
            let mut new = Frame::black(w, h);
            let whole = measure(200, || {
                for (y, row) in new
                    .pixels_mut()
                    .chunks_exact_mut(w as usize * 4)
                    .enumerate()
                {
                    let px = 0.5 - f64::from(w) / 2.0;
                    let py = y as f64 + 0.5 - f64::from(h) / 2.0;
                    let mut sx = fixed((cos * px + sin * py) * scale + f64::from(sw) / 2.0 - 0.5);
                    let mut sy = fixed((cos * py - sin * px) * scale + f64::from(sh) / 2.0 - 0.5);
                    for pixel in row.chunks_exact_mut(4) {
                        let (x0, y0) = (sx >> 16, sy >> 16);
                        if x0 >= 0 && y0 >= 0 && x0 < sw - 1 && y0 < sh - 1 {
                            let i = ((y0 * sw + x0) * 4) as usize;
                            let below = i + sw as usize * 4;
                            let fx = ((sx >> 8) & 255) as u32;
                            let fy = ((sy >> 8) & 255) as u32;
                            for c in 0..3 {
                                let mix = |at: usize| {
                                    u32::from(src[at + c]) * (256 - fx)
                                        + u32::from(src[at + 4 + c]) * fx
                                };
                                pixel[c] = ((mix(i) * (256 - fy) + mix(below) * fy) >> 16) as u8;
                            }
                        } else {
                            pixel[..3].fill(0);
                        }
                        pixel[3] = 255;
                        sx += dx;
                        sy += dy;
                    }
                }
            });
            let differs = difference(old.pixels(), new.pixels());
            verdict(
                report,
                &format!("rotation {w}x{h}"),
                now.avg_ms,
                whole.avg_ms,
                differs,
            );
            Ok(())
        });
    }
}

// ── SSE4.1 kernels beside plain loops ───────────────────────────────────

/// `over`: a translucent picture on an opaque one, in the stored levels.
fn over_plain(top: &[u8], under: &mut [u8]) {
    for (s, d) in top.chunks_exact(4).zip(under.chunks_exact_mut(4)) {
        let a = u32::from(s[3]);
        for c in 0..3 {
            let v = u32::from(s[c]) * a + u32::from(d[c]) * (255 - a) + 128;
            d[c] = ((v + (v >> 8)) >> 8) as u8;
        }
        d[3] = 255;
    }
}

/// A gain and a lift on the colour, alpha left alone.
fn grade_plain(pixels: &mut [u8]) {
    for p in pixels.chunks_exact_mut(4) {
        for c in 0..3 {
            p[c] = (((u32::from(p[c]) * 280) >> 8) + 6).min(255) as u8;
        }
    }
}

/// Half the width and height, each pixel the mean of four.
fn halve_plain(src: &[u8], width: usize, out: &mut [u8]) {
    let rows = src.chunks_exact(width * 4 * 2);
    for (pair, row) in rows.zip(out.chunks_exact_mut(width * 2)) {
        let (a, b) = pair.split_at(width * 4);
        for (x, p) in row.chunks_exact_mut(4).enumerate() {
            for c in 0..4 {
                let i = x * 8 + c;
                let sum =
                    u32::from(a[i]) + u32::from(a[i + 4]) + u32::from(b[i]) + u32::from(b[i + 4]);
                p[c] = ((sum + 2) >> 2) as u8;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod sse {
    use std::arch::x86_64::*;

    /// # Safety
    /// SSE4.1, and two slices of the same length, a multiple of 16.
    #[target_feature(enable = "sse4.1")]
    pub unsafe fn over(top: &[u8], under: &mut [u8]) {
        let low_alpha = _mm_set_epi8(-1, 7, -1, 7, -1, 7, -1, 7, -1, 3, -1, 3, -1, 3, -1, 3);
        let high_alpha = _mm_set_epi8(
            -1, 15, -1, 15, -1, 15, -1, 15, -1, 11, -1, 11, -1, 11, -1, 11,
        );
        let full = _mm_set1_epi16(255);
        let half = _mm_set1_epi16(128);
        let opaque = _mm_set1_epi32(0xff00_0000u32 as i32);
        let zero = _mm_setzero_si128();
        for (s, d) in top.chunks_exact(16).zip(under.chunks_exact_mut(16)) {
            // SAFETY: both chunks are 16 bytes; the loads are unaligned.
            let (s, was) = unsafe {
                (
                    _mm_loadu_si128(s.as_ptr().cast()),
                    _mm_loadu_si128(d.as_ptr().cast()),
                )
            };
            let blend = |s: __m128i, d: __m128i, a: __m128i| {
                let v = _mm_add_epi16(
                    _mm_add_epi16(
                        _mm_mullo_epi16(s, a),
                        _mm_mullo_epi16(d, _mm_sub_epi16(full, a)),
                    ),
                    half,
                );
                _mm_srli_epi16(_mm_add_epi16(v, _mm_srli_epi16(v, 8)), 8)
            };
            let low = blend(
                _mm_cvtepu8_epi16(s),
                _mm_cvtepu8_epi16(was),
                _mm_shuffle_epi8(s, low_alpha),
            );
            let high = blend(
                _mm_unpackhi_epi8(s, zero),
                _mm_unpackhi_epi8(was, zero),
                _mm_shuffle_epi8(s, high_alpha),
            );
            let out = _mm_or_si128(_mm_packus_epi16(low, high), opaque);
            // SAFETY: `d` is 16 writable bytes.
            unsafe { _mm_storeu_si128(d.as_mut_ptr().cast(), out) };
        }
    }

    /// # Safety
    /// SSE4.1, and a slice whose length is a multiple of 16.
    #[target_feature(enable = "sse4.1")]
    pub unsafe fn grade(pixels: &mut [u8]) {
        let gain = _mm_set_epi16(256, 280, 280, 280, 256, 280, 280, 280);
        let lift = _mm_set_epi16(0, 6, 6, 6, 0, 6, 6, 6);
        let zero = _mm_setzero_si128();
        for chunk in pixels.chunks_exact_mut(16) {
            // SAFETY: the chunk is 16 bytes; the load is unaligned.
            let p = unsafe { _mm_loadu_si128(chunk.as_ptr().cast()) };
            // v * gain >> 8 as the high half of (v << 8) * gain.
            let one = |v: __m128i| _mm_add_epi16(_mm_mulhi_epu16(_mm_slli_epi16(v, 8), gain), lift);
            let out = _mm_packus_epi16(one(_mm_cvtepu8_epi16(p)), one(_mm_unpackhi_epi8(p, zero)));
            // SAFETY: the chunk is 16 writable bytes.
            unsafe { _mm_storeu_si128(chunk.as_mut_ptr().cast(), out) };
        }
    }

    /// # Safety
    /// SSE4.1; `width` a multiple of 4, `src` of `width` pixel rows in
    /// pairs, `out` a quarter of its size.
    #[target_feature(enable = "sse4.1")]
    pub unsafe fn halve(src: &[u8], width: usize, out: &mut [u8]) {
        let two = _mm_set1_epi16(2);
        let zero = _mm_setzero_si128();
        let rows = src.chunks_exact(width * 4 * 2);
        for (pair, row) in rows.zip(out.chunks_exact_mut(width * 2)) {
            let (a, b) = pair.split_at(width * 4);
            let blocks = a.chunks_exact(16).zip(b.chunks_exact(16));
            for ((a, b), out) in blocks.zip(row.chunks_exact_mut(8)) {
                // SAFETY: both chunks are 16 bytes; the loads are unaligned.
                let (a, b) = unsafe {
                    (
                        _mm_loadu_si128(a.as_ptr().cast()),
                        _mm_loadu_si128(b.as_ptr().cast()),
                    )
                };
                // Four pixels of each row added down, then in pairs across.
                let low = _mm_add_epi16(_mm_cvtepu8_epi16(a), _mm_cvtepu8_epi16(b));
                let high = _mm_add_epi16(_mm_unpackhi_epi8(a, zero), _mm_unpackhi_epi8(b, zero));
                let sum =
                    _mm_add_epi16(_mm_unpacklo_epi64(low, high), _mm_unpackhi_epi64(low, high));
                let mean = _mm_srli_epi16(_mm_add_epi16(sum, two), 2);
                // SAFETY: `out` is 8 writable bytes.
                unsafe { _mm_storel_epi64(out.as_mut_ptr().cast(), _mm_packus_epi16(mean, mean)) };
            }
        }
    }
}

pub fn simd(report: &mut Report) {
    report.head("candidate: SSE4.1 by hand beside the compiler's own loops, 1920x1080");
    #[cfg(not(target_arch = "x86_64"))]
    report.line("skipped: not an x86-64 build");
    #[cfg(target_arch = "x86_64")]
    {
        if !std::arch::is_x86_feature_detected!("sse4.1") {
            report.line("skipped: this CPU has no SSE4.1");
            return;
        }
        let (w, h) = (1920usize, 1080usize);
        let mut top = synth::frame(w as u32, h as u32, 3).into_pixels();
        for (i, p) in top.chunks_exact_mut(4).enumerate() {
            p[3] = (i % 256) as u8;
        }
        let under = synth::frame(w as u32, h as u32, 7).into_pixels();
        let mut plain = under.clone();
        let mut fast = under.clone();
        // Each run starts from the same picture; the copy is in both times.
        report.step("sse blend", |report| {
            let now = measure(250, || {
                plain.copy_from_slice(&under);
                over_plain(&top, &mut plain);
            });
            let new = measure(250, || {
                fast.copy_from_slice(&under);
                // SAFETY: SSE4.1 is checked above; the sizes match.
                unsafe { sse::over(&top, &mut fast) };
            });
            verdict(
                report,
                "alpha blend (copy included)",
                now.avg_ms,
                new.avg_ms,
                difference(&plain, &fast),
            );
            Ok(())
        });
        report.step("sse grade", |report| {
            let now = measure(250, || {
                plain.copy_from_slice(&under);
                grade_plain(&mut plain);
            });
            let new = measure(250, || {
                fast.copy_from_slice(&under);
                // SAFETY: SSE4.1 is checked above.
                unsafe { sse::grade(&mut fast) };
            });
            verdict(
                report,
                "gain and lift (copy included)",
                now.avg_ms,
                new.avg_ms,
                difference(&plain, &fast),
            );
            Ok(())
        });
        report.step("sse halve", |report| {
            let mut plain = vec![0u8; w * h];
            let mut fast = vec![0u8; w * h];
            let now = measure(250, || halve_plain(&under, w, &mut plain));
            // SAFETY: SSE4.1 is checked above; the sizes are as it asks.
            let new = measure(250, || unsafe { sse::halve(&under, w, &mut fast) });
            verdict(
                report,
                "halving a picture",
                now.avg_ms,
                new.avg_ms,
                difference(&plain, &fast),
            );
            Ok(())
        });
    }
}
