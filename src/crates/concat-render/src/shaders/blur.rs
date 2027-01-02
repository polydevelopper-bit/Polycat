// SPDX-License-Identifier: AGPL-3.0-or-later

//! The 5x5 blur behind `soften` and `halation`, worked out for the whole
//! picture at once.
//!
//! A shader reads its twenty-five samples again for every pixel, and for a
//! look drawn in the display encoding each one costs three powers. Here each
//! position is read once, summed along the rows and kept; a pixel then adds
//! five rows. The samples come from the shader's own translated function, so
//! colour and edges are the shader's.
//!
//! An export reads every position a tap lands on, so its sums are the
//! shader's. A preview reads whole pixels only and mixes between them.

use super::rt::Ctx;

/// `sample_premultiplied`, as translated.
pub(super) type Sample = fn(&Ctx<'_>, [f32; 2]) -> [f32; 4];
/// `luma`, as translated.
pub(super) type Luma = fn(&Ctx<'_>, [f32; 3]) -> f32;

/// One read along an axis: which phase, how many pixels over, how much of it.
struct Tap {
    phase: usize,
    at: i64,
    weight: f32,
}

/// The five taps of one axis, `step` pixels apart, and the fractions of a
/// pixel they land on. Not `exact`, every tap reads whole pixels and is
/// mixed between the two it lands among.
fn axis(step: f32, exact: bool) -> (Vec<f32>, Vec<Tap>) {
    let mut phases: Vec<f32> = if exact { Vec::new() } else { vec![0.0] };
    let mut taps = Vec::with_capacity(10);
    for k in -2..=2i8 {
        let offset = f32::from(k) * step;
        let mut at = offset.floor();
        let mut part = offset - at;
        if part < 1e-4 {
            part = 0.0;
        } else if part > 1.0 - 1e-4 {
            part = 0.0;
            at += 1.0;
        }
        let at = at as i64;
        if exact {
            let phase = phases
                .iter()
                .position(|p| (p - part).abs() < 1e-4)
                .unwrap_or_else(|| {
                    phases.push(part);
                    phases.len() - 1
                });
            taps.push(Tap {
                phase,
                at,
                weight: 1.0,
            });
        } else {
            taps.push(Tap {
                phase: 0,
                at,
                weight: 1.0 - part,
            });
            if part > 0.0 {
                taps.push(Tap {
                    phase: 0,
                    at: at + 1,
                    weight: part,
                });
            }
        }
    }
    (phases, taps)
}

/// One blur of one picture.
pub(super) struct Blur {
    key: [u32; 3],
    width: usize,
    /// For each of the down axis's phases, the sums along the rows:
    /// `width` across, and `pad` rows past each edge.
    rows: Vec<Vec<[f32; 4]>>,
    pad: i64,
    down: Vec<Tap>,
}

impl Blur {
    fn build(
        ctx: &Ctx<'_>,
        sample: Sample,
        reach: [f32; 2],
        glow: Option<(Luma, f32)>,
        key: [u32; 3],
    ) -> Blur {
        let exact = !crate::quick_draw_enabled() || crate::reference::exporting_now();
        let (width, height) = (ctx.pictures[0].width, ctx.pictures[0].height);
        let (x_phases, across) = axis(reach[0], exact);
        let (y_phases, down) = axis(reach[1], exact);
        let furthest = |taps: &[Tap]| taps.iter().map(|t| t.at.abs()).max().unwrap_or(0) + 1;
        let (pad_x, pad) = (furthest(&across), furthest(&down));
        let wide = width + 2 * pad_x as usize;
        let tall = height + 2 * pad as usize;

        // What one tap adds: the premultiplied sample, and for a glow only
        // as much of it as is past the threshold.
        let read = |x: f32, y: f32| -> [f32; 4] {
            let uv = [(x + 0.5) / width as f32, (y + 0.5) / height as f32];
            let s = sample(ctx, uv);
            let Some((luma, threshold)) = glow else {
                return s;
            };
            let alpha = s[3].max(1e-6);
            let light = luma(ctx, [s[0] / alpha, s[1] / alpha, s[2] / alpha]);
            let t = ((light - threshold) / (1.0 - threshold)).clamp(0.0, 1.0);
            let bright = t * t * (3.0 - 2.0 * t);
            [s[0] * bright, s[1] * bright, s[2] * bright, 0.0]
        };

        let cores = std::thread::available_parallelism().map_or(1, usize::from);
        let band = tall.div_ceil(cores).max(1);
        let rows = y_phases
            .iter()
            .map(|&down_part| {
                let mut out = vec![[0.0f32; 4]; width * tall];
                std::thread::scope(|scope| {
                    for (index, lines) in out.chunks_mut(band * width).enumerate() {
                        let (read, across, x_phases) = (&read, &across, &x_phases);
                        scope.spawn(move || {
                            let mut line = vec![vec![[0.0f32; 4]; wide]; x_phases.len()];
                            for (r, sums) in lines.chunks_mut(width).enumerate() {
                                let y = (index * band + r) as f32 - pad as f32 + down_part;
                                for (values, &part) in line.iter_mut().zip(x_phases) {
                                    for (i, value) in values.iter_mut().enumerate() {
                                        *value = read(i as f32 - pad_x as f32 + part, y);
                                    }
                                }
                                for (x, sum) in sums.iter_mut().enumerate() {
                                    let mut total = [0.0f32; 4];
                                    for tap in across {
                                        let i = (x as i64 + pad_x + tap.at) as usize;
                                        let value = line[tap.phase][i];
                                        for c in 0..4 {
                                            total[c] += value[c] * tap.weight;
                                        }
                                    }
                                    *sum = total;
                                }
                            }
                        });
                    }
                });
                out
            })
            .collect();
        Blur {
            key,
            width,
            rows,
            pad,
            down,
        }
    }

    /// The sum of all twenty-five taps about the pixel at `x`, `y`.
    fn at(&self, x: usize, y: usize) -> [f32; 4] {
        let mut total = [0.0f32; 4];
        for tap in &self.down {
            let row = (y as i64 + self.pad + tap.at) as usize;
            let value = self.rows[tap.phase][row * self.width + x];
            for c in 0..4 {
                total[c] += value[c] * tap.weight;
            }
        }
        total
    }
}

/// The sum of the 5x5 taps `step` apart (in `uv`) about the pixel at `uv`,
/// or `None` where `uv` is not a pixel's own centre and the shader has to
/// read for itself. With `glow`, each tap counts by how far its light is
/// past the threshold.
pub(super) fn gather(
    ctx: &Ctx<'_>,
    sample: Sample,
    uv: [f32; 2],
    step: [f32; 2],
    glow: Option<(Luma, f32)>,
) -> Option<[f32; 4]> {
    let (width, height) = (ctx.pictures[0].width, ctx.pictures[0].height);
    let (fx, fy) = (uv[0] * width as f32 - 0.5, uv[1] * height as f32 - 0.5);
    let (x, y) = (fx.round(), fy.round());
    let inside = x >= 0.0 && y >= 0.0 && x < width as f32 && y < height as f32;
    if !inside || (fx - x).abs() > 1e-3 || (fy - y).abs() > 1e-3 {
        return None;
    }
    // The spacing in the picture's own pixels.
    let reach = [step[0] * width as f32, step[1] * height as f32];
    if !reach.iter().all(|r| r.abs() <= 64.0) {
        return None;
    }
    let key = [
        step[0].to_bits(),
        step[1].to_bits(),
        glow.map_or(u32::MAX, |(_, threshold)| threshold.to_bits()),
    ];
    for slot in &ctx.blurs {
        let blur = slot.get_or_init(|| Blur::build(ctx, sample, reach, glow, key));
        if blur.key == key {
            return Some(blur.at(x as usize, y as usize));
        }
    }
    None
}
