// SPDX-License-Identifier: AGPL-3.0-or-later

//! The quick way to draw an ordinary layer: integer arithmetic, one
//! bilinear step, and the blend looked up.
//!
//! The exact path in the parent module samples in floating point and blends
//! in light, which costs a power and a search a channel a pixel. This one
//! samples in 256ths and, where a whole layer has one opacity, reads the same
//! blend in light from a table made once for that opacity, so it lands within
//! a level of the exact path and takes a 1080p clip to a 720p frame in a few
//! milliseconds a core instead of tens. Exports draw through it too. It draws
//! the layers nothing but their own alpha and opacity weighs, scaled and
//! moved but not turned; the rest go the exact way.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use concat_core::frame::Frame;

use super::{Band, Geometry, Placed, Weighing, curves, encoded, linear};

const BYTES: usize = 4;

/// 0: as the build decides; 1: forced on; 2: forced off.
static FORCED: AtomicU8 = AtomicU8::new(0);

/// Whether this build draws the quick way: always on Windows 7 and 8, whose
/// machines it is for, unless the benchmark or a test says otherwise.
pub fn enabled() -> bool {
    match FORCED.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => cfg!(target_vendor = "win7"),
    }
}

/// Switches the quick way on or off, for the benchmark to time both.
pub fn force(on: bool) {
    FORCED.store(if on { 1 } else { 2 }, Ordering::Relaxed);
}

/// Goes back to what the build decides.
pub fn unforce() {
    FORCED.store(0, Ordering::Relaxed);
}

/// Exports drawing now: while there are any, nothing takes a preview's
/// shortcuts.
static EXPORTS: AtomicUsize = AtomicUsize::new(0);

/// Held for as long as an export draws; see [`exporting`].
pub struct Exporting(());

/// Marks an export under way until the guard is dropped.
pub fn exporting() -> Exporting {
    EXPORTS.fetch_add(1, Ordering::SeqCst);
    Exporting(())
}

impl Drop for Exporting {
    fn drop(&mut self) {
        EXPORTS.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Whether an export is drawing.
pub(crate) fn exporting_now() -> bool {
    EXPORTS.load(Ordering::SeqCst) > 0
}

/// Every level over every level at one opacity, blended in light: indexed by
/// the level over, times 256, plus the level under.
type Blends = [u8; 1 << 16];

fn blends(alpha: f32) -> Arc<Blends> {
    // A few opacities in use at once: an overlay, a watermark, a fade.
    static MADE: Mutex<VecDeque<(u32, Arc<Blends>)>> = Mutex::new(VecDeque::new());
    let key = alpha.to_bits();
    if let Ok(made) = MADE.lock()
        && let Some((_, table)) = made.iter().find(|(at, _)| *at == key)
    {
        return Arc::clone(table);
    }
    let levels = &curves().levels;
    let mut table = Box::new([0u8; 1 << 16]);
    for (over, row) in table.chunks_exact_mut(256).enumerate() {
        let light = linear(over as f32) * alpha;
        for (under, out) in row.iter_mut().enumerate() {
            *out = encoded(light + levels[under] * (1.0 - alpha));
        }
    }
    let table: Arc<Blends> = Arc::from(table);
    if let Ok(mut made) = MADE.lock() {
        made.push_front((key, Arc::clone(&table)));
        made.truncate(8);
    }
    table
}

/// A layer's opacity, and for a translucent one its table of blends.
pub(super) struct Opacity {
    alpha: f32,
    table: Option<Arc<Blends>>,
}

impl Opacity {
    pub(super) fn of(opacity: f32) -> Self {
        let alpha = opacity.clamp(0.0, 1.0);
        Self {
            alpha,
            table: (alpha > 0.0 && alpha < 1.0).then(|| blends(alpha)),
        }
    }
}

/// One destination column: the two source texels it reads and how far
/// between them, in 256ths.
#[derive(Clone, Copy)]
struct Tap {
    x: usize,
    at0: usize,
    at1: usize,
    fraction: u32,
}

/// Puts one sample on the ground: `rgba` is the picture's pixel, `opacity`
/// the layer's.
#[inline(always)]
pub(super) fn put(under: &mut [u8], rgba: [u32; 4], opacity: &Opacity, weigh_slow: &Weighing<'_>) {
    if rgba[3] == 0 || opacity.alpha <= 0.0 {
        return;
    }
    if under[3] != 255 {
        // Ground with its own transparency: the exact weights decide.
        let sample = [
            rgba[0] as f32,
            rgba[1] as f32,
            rgba[2] as f32,
            rgba[3] as f32,
        ];
        weigh_slow.blend_into(under, sample, 0.5, 0.5);
        return;
    }
    if rgba[3] == 255 {
        match &opacity.table {
            None => {
                under[0] = rgba[0] as u8;
                under[1] = rgba[1] as u8;
                under[2] = rgba[2] as u8;
            }
            Some(table) => {
                for c in 0..3 {
                    under[c] = table[(rgba[c] as usize) << 8 | usize::from(under[c])];
                }
            }
        }
        return;
    }
    // A soft edge: its own alpha, worked out as the exact path does.
    let alpha = rgba[3] as f32 / 255.0 * opacity.alpha;
    let levels = &curves().levels;
    for c in 0..3 {
        let ground = levels[usize::from(under[c])] * (1.0 - alpha);
        under[c] = encoded(linear(rgba[c] as f32) * alpha + ground);
    }
}

/// Draws `layer` into `band` the quick way. `false`, with nothing drawn,
/// when the layer is one this does not take.
pub(super) fn draw(band: &mut Band<'_>, layer: &Placed<'_>) -> bool {
    if !layer.weigh.trivial {
        return false;
    }
    let geometry = &layer.geometry;
    if geometry.rotation.abs() > 1e-6 || !geometry.warp.is_none() {
        return false;
    }
    scaled(
        band,
        &layer.picture,
        geometry,
        layer.flip_h,
        layer.flip_v,
        &layer.weigh,
    )
}

fn scaled(
    band: &mut Band<'_>,
    picture: &Frame,
    geometry: &Geometry,
    flip_h: bool,
    flip_v: bool,
    weigh_slow: &Weighing<'_>,
) -> bool {
    let (scale_x, scale_y) = geometry.scale;
    let (fitted_w, fitted_h) = (geometry.fitted.0 as f32, geometry.fitted.1 as f32);
    let (centre_x, centre_y) = geometry.centre;
    if fitted_w < 1.0 || fitted_h < 1.0 || scale_x <= 0.0 || scale_y <= 0.0 {
        return false;
    }
    // The source texel under the picture's edges; the picture is a plain
    // rectangle of the source, so everything between is a straight line.
    let (ax, ay) = geometry.source_of(0.0, 0.0, flip_h, flip_v);
    let (bx, by) = geometry.source_of(1.0, 1.0, flip_h, flip_v);
    let (mx, my) = geometry.source_of(0.5, 0.5, flip_h, flip_v);
    let slack = 1e-3 * (picture.width().max(picture.height()) as f32);
    if (mx - (ax + bx) / 2.0).abs() > slack || (my - (ay + by) / 2.0).abs() > slack {
        return false;
    }
    let (width, height) = (picture.width() as usize, picture.height() as usize);
    if width == 0 || height == 0 {
        return false;
    }
    let source = picture.pixels();
    let stride = width * BYTES;
    let opacity = Opacity::of(weigh_slow.opacity);

    // The columns this layer covers, and what each reads.
    let half_w = fitted_w * scale_x / 2.0;
    let half_h = fitted_h * scale_y / 2.0;
    let x_from = (centre_x - half_w).floor().max(0.0) as u32;
    let x_to = (centre_x + half_w).ceil().min(band.width as f32) as u32;
    let y_from = (centre_y - half_h).floor().max(band.top as f32) as u32;
    let y_to = (centre_y + half_h)
        .ceil()
        .min((band.top + band.rows) as f32) as u32;
    if x_from >= x_to || y_from >= y_to {
        return true;
    }
    let mut taps = Vec::with_capacity((x_to - x_from) as usize);
    for x in x_from..x_to {
        let px = (x as f32 + 0.5 - centre_x) / scale_x + fitted_w / 2.0;
        if px < 0.0 || px > fitted_w {
            continue;
        }
        let sx = ax + (bx - ax) * (px / fitted_w);
        let x0 = (sx.floor().max(0.0) as usize).min(width - 1);
        let x1 = (x0 + 1).min(width - 1);
        let fraction = ((sx - x0 as f32).clamp(0.0, 1.0) * 256.0).round() as u32;
        taps.push(Tap {
            x: x as usize,
            at0: x0 * BYTES,
            at1: x1 * BYTES,
            fraction,
        });
    }
    let dst_stride = band.width as usize * BYTES;
    for y in y_from..y_to {
        let py = (y as f32 + 0.5 - centre_y) / scale_y + fitted_h / 2.0;
        if py < 0.0 || py > fitted_h {
            continue;
        }
        let sy = ay + (by - ay) * (py / fitted_h);
        let y0 = (sy.floor().max(0.0) as usize).min(height - 1);
        let y1 = (y0 + 1).min(height - 1);
        let fy = ((sy - y0 as f32).clamp(0.0, 1.0) * 256.0).round() as u32;
        let row0 = &source[y0 * stride..(y0 + 1) * stride];
        let row1 = &source[y1 * stride..(y1 + 1) * stride];
        let out = &mut band.pixels[(y - band.top) as usize * dst_stride..][..dst_stride];
        for tap in &taps {
            let (fx, ix) = (tap.fraction, 256 - tap.fraction);
            let mut rgba = [0u32; 4];
            for (c, value) in rgba.iter_mut().enumerate() {
                let top = u32::from(row0[tap.at0 + c]) * ix + u32::from(row0[tap.at1 + c]) * fx;
                let bottom = u32::from(row1[tap.at0 + c]) * ix + u32::from(row1[tap.at1 + c]) * fx;
                *value = (top * (256 - fy) + bottom * fy + 32768) >> 16;
            }
            put(
                &mut out[tap.x * BYTES..tap.x * BYTES + BYTES],
                rgba,
                &opacity,
                weigh_slow,
            );
        }
    }
    true
}
