// SPDX-License-Identifier: AGPL-3.0-or-later

//! Effects on the CPU, for machines that run no shaders.
//!
//! Colour effects are functions of one pixel's colour alone, so they are
//! worked out once into a 33-point table and every pixel reads the table in
//! integer arithmetic. Several in a row fold into one table: five filters
//! cost a frame what one does. Effects that read neighbours or positions
//! have their own loops. The maths follows each package's WGSL.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use concat_core::ShaderPass;
use concat_core::frame::Frame;

type Rgb = [f32; 3];

const LUMA: Rgb = [0.2126, 0.7152, 0.0722];
pub(crate) const NODES: usize = 33;

fn value(pass: &ShaderPass, key: &str) -> f32 {
    pass.values.get(key).copied().unwrap_or(0.0) as f32
}

fn map(c: Rgb, f: impl Fn(f32) -> f32) -> Rgb {
    [f(c[0]), f(c[1]), f(c[2])]
}

fn luma(c: Rgb) -> f32 {
    c[0] * LUMA[0] + c[1] * LUMA[1] + c[2] * LUMA[2]
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn to_display(c: Rgb) -> Rgb {
    map(c, |v| v.abs().powf(1.0 / 2.4).copysign(v))
}

fn from_display(c: Rgb) -> Rgb {
    map(c, |v| v.abs().powf(2.4).copysign(v))
}

fn saturation(c: Rgb, amount: f32) -> Rgb {
    let y = luma(c);
    map(c, |v| y + (v - y) * amount)
}

/// The saturation slider, `-100..=100`, as a multiplier.
fn slider_saturation(s: f32) -> f32 {
    if s > 0.0 {
        1.0 + 2.0 * s
    } else {
        (1.0 + s) * (1.0 + s)
    }
}

/// Contrast in light, pivoting on mid grey.
fn linear_contrast(c: Rgb, amount: f32) -> Rgb {
    map(c, |v| {
        if v > 0.0 {
            0.18 * (v / 0.18).powf(amount)
        } else {
            v
        }
    })
}

fn kelvin(k: f32) -> Rgb {
    let t = k.clamp(1000.0, 40000.0) / 100.0;
    let unit = |v: f32| (v / 255.0).clamp(0.0, 1.0);
    if t <= 66.0 {
        let b = if t <= 19.0 {
            0.0
        } else {
            unit(138.5177 * (t - 10.0).ln() - 305.0448)
        };
        [1.0, unit(99.4708 * t.ln() - 161.1196), b]
    } else {
        [
            unit(329.6987 * (t - 60.0).powf(-0.1332)),
            unit(288.1222 * (t - 60.0).powf(-0.0755)),
            1.0,
        ]
    }
}

/// White balance on display levels, as the warm and cool filters do it.
fn warmth(c: Rgb, k: f32) -> Rgb {
    let (a, b) = (kelvin(k), kelvin(6500.0));
    let tint = [a[0] / b[0], a[1] / b[1], a[2] / b[2]];
    let y = luma(tint).max(0.001);
    [c[0] * tint[0] / y, c[1] * tint[1] / y, c[2] * tint[2] / y]
}

fn hue_mask(c: Rgb, centre: f32, width: f32) -> f32 {
    let [r, g, b] = c;
    let mx = r.max(g).max(b);
    let d = mx - r.min(g).min(b);
    if d < 0.0001 {
        return 0.0;
    }
    let h = if mx == r {
        (g - b) / d
    } else if mx == g {
        2.0 + (b - r) / d
    } else {
        4.0 + (r - g) / d
    };
    let hue = (h / 6.0).rem_euclid(1.0) * 360.0;
    let away = (((hue - centre) / 360.0 + 0.5).rem_euclid(1.0) * 360.0 - 180.0).abs();
    (1.0 - smoothstep(width * 0.5, width, away)) * smoothstep(0.0, 0.25, d)
}

fn hue_rotate(c: Rgb, degrees: f32) -> Rgb {
    let (sin, cos) = degrees.to_radians().sin_cos();
    let dot = |w: Rgb| c[0] * w[0] + c[1] * w[1] + c[2] * w[2];
    let y = dot([0.299, 0.587, 0.114]);
    let i = dot([0.596, -0.274, -0.322]);
    let q = dot([0.211, -0.523, 0.312]);
    let (i, q) = (i * cos - q * sin, i * sin + q * cos);
    [
        y + 0.956 * i + 0.621 * q,
        y - 0.272 * i - 0.647 * q,
        y - 1.106 * i + 1.703 * q,
    ]
}

/// The adjust panel's white balance: von Kries scaling of Bradford's cone
/// responses, in light. See concat-effects' `white_balance`.
fn adapt(c: Rgb, temperature: f32, tint: f32) -> Rgb {
    // Matrices by columns, as the shader writes them.
    type Mat = [Rgb; 3];
    const BRADFORD: Mat = [
        [0.8951, -0.7502, 0.0389],
        [0.2664, 1.7135, -0.0685],
        [-0.1614, 0.0367, 1.0296],
    ];
    const CONES: Mat = [
        [0.422_725_3, 0.055_699_78, 0.021_382_644],
        [0.491_345_32, 0.961_534_1, 0.087_641_87],
        [0.027_357_945, 0.023_183_81, 0.980_508_1],
    ];
    const FROM_CONES: Mat = [
        [2.538_044_5, -0.146_004_06, -0.042_298_51],
        [-1.293_277, 1.116_648_3, -0.071_607_22],
        [-0.040_236_884, -0.022_329_026, 1.022_752_9],
    ];
    fn mul(m: &Mat, v: Rgb) -> Rgb {
        std::array::from_fn(|row| m[0][row] * v[0] + m[1][row] * v[1] + m[2][row] * v[2])
    }
    fn planckian(kelvin: f32) -> [f32; 2] {
        let t = kelvin.clamp(1667.0, 25000.0);
        let k = 1000.0 / t;
        let x = if t <= 4000.0 {
            ((-0.266_123_9 * k - 0.234_358_9) * k + 0.877_695_6) * k + 0.179_910
        } else {
            ((-3.025_846_9 * k + 2.107_037_9) * k + 0.222_634_7) * k + 0.240_390
        };
        let y = if t <= 2222.0 {
            ((-1.106_381_4 * x - 1.348_110_2) * x + 2.185_558_3) * x - 0.202_196_83
        } else if t <= 4000.0 {
            ((-0.954_947_6 * x - 1.374_185_9) * x + 2.091_37) * x - 0.167_488_67
        } else {
            ((3.081_758 * x - 5.873_386_7) * x + 3.751_13) * x - 0.370_014_83
        };
        let d = -2.0 * x + 12.0 * y + 3.0;
        [4.0 * x / d, 6.0 * y / d]
    }
    let white = |kelvin: f32, tint: f32| -> Rgb {
        let here = planckian(kelvin);
        let next = planckian(kelvin * 1.01);
        let (dx, dy) = (next[0] - here[0], next[1] - here[1]);
        let length = dx.hypot(dy).max(1e-9);
        let mut across = [dy / length, -dx / length];
        if across[1] > 0.0 {
            across = [-across[0], -across[1]];
        }
        let u = here[0] + across[0] * tint * 0.0007;
        let v = here[1] + across[1] * tint * 0.0007;
        let d = 2.0 * u - 8.0 * v + 4.0;
        let (x, y) = (3.0 * u / d, 2.0 * v / d);
        mul(&BRADFORD, [x / y, 1.0, (1.0 - x - y) / y])
    };
    let (asked, shot) = (white(temperature, tint), white(6500.0, 0.0));
    let gains = [asked[0] / shot[0], asked[1] / shot[1], asked[2] / shot[2]];
    let apply = |v: Rgb| {
        let cones = mul(&CONES, v);
        mul(
            &FROM_CONES,
            [
                cones[0] * gains[0],
                cones[1] * gains[1],
                cones[2] * gains[2],
            ],
        )
    };
    let grey = luma(apply([1.0; 3]));
    map(apply(c), |v| v / grey)
}

/// The adjust panel's colour knobs, without sharpen and vignette, which are
/// not functions of colour alone. `params` carries the wheels and curves at
/// the offsets the shader's `Params` struct puts them.
fn adjust(pass: &ShaderPass, light: Rgb) -> Rgb {
    let v = |key: &str| value(pass, key);
    let mut c = map(light, |x| x * v("exposure").exp2());
    let bright = v("brightness") / 100.0 * 0.5;
    c = from_display(map(to_display(c), |x| (x + bright).max(0.0)));
    let temperature = if pass.values.contains_key("temperature") {
        v("temperature")
    } else {
        6500.0
    };
    c = adapt(c, temperature, v("tint"));
    c = linear_contrast(c, 1.0 + v("contrast") / 100.0);
    let mut d = saturation(to_display(c), slider_saturation(v("saturation") / 100.0));
    let l = luma(map(d, |x| x.clamp(0.0, 1.0)));
    let lift = (1.0 - smoothstep(0.0, 0.5, l)) * v("shadows") / 100.0 * 0.18
        + smoothstep(0.5, 1.0, l) * v("highlights") / 100.0 * 0.18
        + (1.0 - smoothstep(0.0, 0.25, l)) * v("blacks") / 100.0 * 0.1
        + smoothstep(0.75, 1.0, l) * v("whites") / 100.0 * 0.1;
    d = map(d, |x| (x + lift).max(0.0));
    let matte = v("fade") / 100.0 * 0.25;
    d = map(d, |x| {
        let below = x.min(1.0);
        below * (1.0 - matte) + matte + (x - below)
    });
    d = wheels(d, &pass.params);
    d = curves(d, &pass.params);
    from_display(d)
}

fn float(params: &[u8], at: usize) -> f32 {
    params
        .get(at..at + 4)
        .map_or(0.0, |b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn wheels(level: Rgb, params: &[u8]) -> Rgb {
    let read = |at: usize| -> Rgb { std::array::from_fn(|i| float(params, at + i * 4)) };
    let (lift, gamma, gain) = (read(64), read(80), read(96));
    if lift == [0.0; 3] && gamma == [0.0; 3] && gain == [0.0; 3] {
        return level;
    }
    let hue = |w: Rgb| -> Rgb {
        let reach = w[0].hypot(w[1]).min(1.0);
        if reach < 1e-5 {
            return [0.0; 3];
        }
        let turn = (w[0].atan2(w[1]) / std::f32::consts::TAU).rem_euclid(1.0);
        let pure = [1.0, 2.0 / 3.0, 1.0 / 3.0]
            .map(|k: f32| (((turn + k).fract() * 6.0 - 3.0).abs() - 1.0).clamp(0.0, 1.0));
        let y = luma(pure);
        let chroma = map(pure, |x| x - y);
        let peak = chroma[0].abs().max(chroma[1].abs()).max(chroma[2].abs());
        map(chroma, |x| x / peak * reach)
    };
    let (hl, hm, hn) = (hue(lift), hue(gamma), hue(gain));
    std::array::from_fn(|i| {
        let below = level[i].min(1.0);
        let black = hl[i] * 0.25 + lift[2] * 0.5;
        let bend = hm[i] * 0.5 + gamma[2];
        let scale = hn[i] * 0.5 + gain[2];
        let mut graded = below + black * (1.0 - below);
        if bend != 0.0 {
            graded = graded.abs().powf((-bend).exp2()).copysign(graded);
        }
        (graded + (level[i] - below)) * scale.exp2()
    })
}

fn curves(level: Rgb, params: &[u8]) -> Rgb {
    // Four curves of eight points, each `x, y, slope, count`.
    let point = |curve: usize, i: usize| -> [f32; 4] {
        std::array::from_fn(|k| float(params, 112 + curve * 128 + i * 16 + k * 4))
    };
    let straight = |curve: usize| {
        let (a, b) = (point(curve, 0), point(curve, 1));
        a[3] < 2.5 && a[0] == 0.0 && a[1] == 0.0 && b[0] == 1.0 && b[1] == 1.0
    };
    if params.len() < 624 || (0..4).all(straight) {
        return level;
    }
    let at = |curve: usize, x: f32| -> f32 {
        let inside = x.clamp(0.0, 1.0);
        let count = (point(curve, 0)[3] as usize).clamp(2, 8);
        let i = (1..count - 1)
            .filter(|&k| inside >= point(curve, k)[0])
            .last()
            .unwrap_or(0);
        let (a, b) = (point(curve, i), point(curve, i + 1));
        let (first, last) = (point(curve, 0), point(curve, count - 1));
        let y = if inside <= first[0] {
            first[1]
        } else if inside >= last[0] {
            last[1]
        } else {
            let h = (b[0] - a[0]).max(1e-6);
            let s = (inside - a[0]) / h;
            let (s2, s3) = (s * s, s * s * s);
            (2.0 * s3 - 3.0 * s2 + 1.0) * a[1]
                + (s3 - 2.0 * s2 + s) * h * a[2]
                + (3.0 * s2 - 2.0 * s3) * b[1]
                + (s3 - s2) * h * b[2]
        };
        y + (x - inside)
    };
    let y = luma(level);
    let moved = at(0, y);
    let c = if y.abs() > 1e-4 {
        map(level, |x| x * (moved / y))
    } else {
        map(level, |x| x + (moved - y))
    };
    [at(1, c[0]), at(2, c[1]), at(3, c[2])]
}

/// Whether `pass` is a function of colour alone here.
fn is_colour(package: &str) -> bool {
    matches!(
        package,
        "concat.exposure"
            | "concat.contrast"
            | "concat.saturation"
            | "concat.warm"
            | "concat.cool"
            | "concat.mono"
            | "concat.vintage"
            | "concat.teal-orange"
    )
}

/// One colour effect on display levels in and out, mixed by its intensity
/// in light, as the GPU's host does it.
fn colour(pass: &ShaderPass, display: Rgb) -> Rgb {
    let v = |key: &str| value(pass, key);
    let light = || from_display(display);
    let treated = match pass.package.as_str() {
        "concat.adjust" => to_display(adjust(pass, light())),
        "concat.exposure" => to_display(map(light(), |x| x * v("stops").exp2())),
        "concat.contrast" => to_display(linear_contrast(light(), 1.0 + v("amount") / 100.0)),
        "concat.saturation" => saturation(display, slider_saturation(v("amount") / 100.0)),
        "concat.warm" | "concat.cool" => warmth(display, v("temperature")),
        "concat.mono" => {
            let f = v("colour") / 100.0;
            let (r, b) = (0.3 + 0.35 * f, 0.11 - 0.05 * f);
            let g = display[0] * r + display[1] * (1.0 - r - b) + display[2] * b;
            let amount = v("contrast") / 100.0 * 0.8;
            let x = g.clamp(0.0, 1.0);
            [x + (x * x * (3.0 - 2.0 * x) - x) * amount + (g - x); 3]
        }
        "concat.vintage" => {
            let age = v("age") / 100.0;
            let t = v("tint") / 100.0;
            let mut out = map(display, |x| {
                x * (1.0 - age * 0.06 - age * 0.12) + age * 0.12
            });
            out = saturation(out, 1.0 - age * 0.35);
            out = map(out, |x| (x - 0.5) * (1.0 - age * 0.1) + 0.5);
            let weight = hue_mask(out, 120.0, 70.0);
            let band = saturation(hue_rotate(out, -35.0 * t), 1.0 - t * 0.1);
            out = std::array::from_fn(|i| out[i] + (band[i] - out[i]) * weight);
            let mid = 1.0 - ((luma(out) - 0.5).abs() * 2.0).min(1.0);
            [
                out[0] + 0.05 * mid * t,
                out[1] + 0.03 * mid * t,
                out[2] - 0.08 * mid * t,
            ]
        }
        "concat.teal-orange" => {
            let keep = 1.0 - hue_mask(display, 25.0, 40.0) * v("skin") / 100.0;
            let y = luma(display);
            let low = 1.0 - smoothstep(0.0, 0.6, y);
            let high = smoothstep(0.4, 1.0, y);
            let amount = v("amount") / 100.0 * keep;
            let (shadow, highlight) = ([-0.12, 0.04, 0.16], [0.16, 0.04, -0.12]);
            let toned: Rgb = std::array::from_fn(|i| {
                display[i] + (shadow[i] * low + highlight[i] * high) * amount
            });
            let (toe, shoulder) = (v("contrast") / 100.0 * 0.6, v("contrast") / 100.0 * 0.5);
            map(toned, |x| {
                let c = x.clamp(0.0, 1.0);
                let t = c + (c * c - c) * toe * (1.0 - c);
                let lifted = 1.0 - (1.0 - t) * (1.0 - t);
                t + (lifted - t) * shoulder * t + (x - c)
            })
        }
        _ => display,
    };
    let k = pass.intensity.clamp(0.0, 1.0);
    if k >= 1.0 {
        return treated;
    }
    let (from, to) = (light(), from_display(treated));
    to_display(std::array::from_fn(|i| from[i] + (to[i] - from[i]) * k))
}

/// A table over display colour, `NODES` a side, red fastest, in 8.8 fixed
/// point.
pub(crate) struct Table(pub(crate) Vec<[u16; 3]>);

impl Table {
    fn bake(passes: &[&ShaderPass]) -> Table {
        let mut nodes = Vec::with_capacity(NODES * NODES * NODES);
        let step = |i: usize| i as f32 / (NODES - 1) as f32;
        for b in 0..NODES {
            for g in 0..NODES {
                for r in 0..NODES {
                    let mut c = [step(r), step(g), step(b)];
                    for pass in passes {
                        c = colour(pass, c);
                    }
                    nodes.push(c.map(|v| (v.clamp(0.0, 1.0) * 65280.0).round() as u16));
                }
            }
        }
        Table(nodes)
    }

    /// Tetrahedral interpolation: four reads a pixel, all integer.
    pub(crate) fn apply_to(&self, pixels: &mut [u8]) {
        // Each level's cell and how far into it, in 256ths.
        let cell: [(u32, u32); 256] = std::array::from_fn(|level| {
            let at = level as u32 * (NODES as u32 - 1) * 256 / 255;
            let index = (at >> 8).min(NODES as u32 - 2);
            (index, at - index * 256)
        });
        const STEP: [usize; 3] = [1, NODES, NODES * NODES];
        for pixel in pixels.chunks_exact_mut(4) {
            let (r, fr) = cell[pixel[0] as usize];
            let (g, fg) = cell[pixel[1] as usize];
            let (b, fb) = cell[pixel[2] as usize];
            let base = r as usize + g as usize * STEP[1] + b as usize * STEP[2];
            // The three axes, the furthest into the cell first.
            let mut axes = [(fr, STEP[0]), (fg, STEP[1]), (fb, STEP[2])];
            if axes[0].0 < axes[1].0 {
                axes.swap(0, 1);
            }
            if axes[1].0 < axes[2].0 {
                axes.swap(1, 2);
            }
            if axes[0].0 < axes[1].0 {
                axes.swap(0, 1);
            }
            let first = base + axes[0].1;
            let second = first + axes[1].1;
            let third = second + axes[2].1;
            let weights = [
                256 - axes[0].0,
                axes[0].0 - axes[1].0,
                axes[1].0 - axes[2].0,
                axes[2].0,
            ];
            let corners = [base, first, second, third].map(|i| self.0[i]);
            for channel in 0..3 {
                let sum: u32 = (0..4)
                    .map(|k| u32::from(corners[k][channel]) * weights[k])
                    .sum();
                pixel[channel] = ((sum + 32768) >> 16) as u8;
            }
        }
    }
}

/// The last few tables, so a still setting bakes once rather than a frame.
fn table(passes: &[&ShaderPass]) -> Arc<Table> {
    type Entry = (Vec<u8>, Arc<Table>);
    static CACHE: Mutex<VecDeque<Entry>> = Mutex::new(VecDeque::new());
    let mut key = Vec::new();
    for pass in passes {
        key.extend_from_slice(pass.key.as_bytes());
        key.extend_from_slice(&pass.params);
        key.extend_from_slice(&pass.intensity.to_le_bytes());
    }
    let mut cache = CACHE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some((_, found)) = cache.iter().find(|(k, _)| *k == key) {
        return Arc::clone(found);
    }
    let made = Arc::new(Table::bake(passes));
    cache.push_front((key, Arc::clone(&made)));
    cache.truncate(8);
    made
}

/// Runs `work` over `pixels` in one band of whole rows a core.
pub(crate) fn in_rows(pixels: &mut [u8], width: usize, work: impl Fn(usize, &mut [u8]) + Sync) {
    let stride = width * 4;
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    let rows = (pixels.len() / stride).div_ceil(cores).max(1);
    std::thread::scope(|scope| {
        let work = &work;
        let mut bands = pixels.chunks_mut(rows * stride).enumerate();
        let first = bands.next();
        for (index, band) in bands {
            scope.spawn(move || work(index * rows, band));
        }
        if let Some((_, band)) = first {
            work(0, band);
        }
    });
}

/// Darkens towards the corners. `gain` takes the distance from the middle
/// and gives the multiplier for a display level.
fn vignette(frame: &mut Frame, distance_scale: f32, gain: impl Fn(f32) -> f32 + Sync) {
    let (width, height) = (frame.width() as usize, frame.height() as usize);
    // By squared distance, so a pixel costs a multiply and a read.
    let steps: Vec<u32> = (0..=1024)
        .map(|i| {
            let d = (i as f32 / 1024.0 * 0.5).sqrt() * distance_scale;
            (gain(d).clamp(0.0, 1.0) * 256.0).round() as u32
        })
        .collect();
    in_rows(frame.pixels_mut(), width, |top, band| {
        for (row, line) in band.chunks_exact_mut(width * 4).enumerate() {
            let v = ((top + row) as f32 + 0.5) / height as f32 - 0.5;
            for (x, pixel) in line.chunks_exact_mut(4).enumerate() {
                let u = (x as f32 + 0.5) / width as f32 - 0.5;
                let g = steps[((u * u + v * v) * 2048.0) as usize];
                for channel in &mut pixel[..3] {
                    *channel = ((u32::from(*channel) * g + 128) >> 8) as u8;
                }
            }
        }
    });
}

/// One box blur along a row: a running sum, so the radius costs nothing.
fn box_line(line: &[u8], out: &mut [u8], width: usize, radius: usize) {
    let span = (2 * radius + 1) as u32;
    let scale = (1u32 << 16) / span;
    let at = |x: isize| x.clamp(0, width as isize - 1) as usize * 4;
    let mut sum = [0u32; 4];
    for x in -(radius as isize)..=radius as isize {
        for c in 0..4 {
            sum[c] += u32::from(line[at(x) + c]);
        }
    }
    for x in 0..width {
        let (add, gone) = (
            at(x as isize + radius as isize + 1),
            at(x as isize - radius as isize),
        );
        for c in 0..4 {
            out[x * 4 + c] = ((sum[c] * scale + 32768) >> 16).min(255) as u8;
            sum[c] = sum[c] + u32::from(line[add + c]) - u32::from(line[gone + c]);
        }
    }
}

/// Blurs every row of `source` into `target`, the rows spread over the cores.
fn box_rows(source: &[u8], target: &mut [u8], width: usize, radius: usize) {
    let stride = width * 4;
    in_rows(target, width, |top, band| {
        for (index, out) in band.chunks_exact_mut(stride).enumerate() {
            let y = top + index;
            box_line(&source[y * stride..(y + 1) * stride], out, width, radius);
        }
    });
}

/// Row `y` of `source`, the nearest edge row where `y` is off the picture.
fn row_at(source: &[u8], stride: usize, height: usize, y: isize) -> &[u8] {
    let y = y.clamp(0, height as isize - 1) as usize;
    &source[y * stride..(y + 1) * stride]
}

/// Blurs down the columns of `source` into `target`: a running sum per
/// column, kept for a whole row at once, in bands of rows a core.
fn box_columns(source: &[u8], target: &mut [u8], width: usize, height: usize, radius: usize) {
    let stride = width * 4;
    let span = (2 * radius + 1) as u32;
    let scale = (1u32 << 16) / span;
    in_rows(target, width, |top, band| {
        let mut sum = vec![0u32; stride];
        let (low, high) = (
            top as isize - radius as isize,
            top as isize + radius as isize,
        );
        for y in low..=high {
            for (s, p) in sum.iter_mut().zip(row_at(source, stride, height, y)) {
                *s += u32::from(*p);
            }
        }
        for (index, out) in band.chunks_exact_mut(stride).enumerate() {
            let y = (top + index) as isize;
            let add = row_at(source, stride, height, y + radius as isize + 1);
            let gone = row_at(source, stride, height, y - radius as isize);
            for (((o, s), a), g) in out.iter_mut().zip(sum.iter_mut()).zip(add).zip(gone) {
                *o = ((*s * scale + 32768) >> 16).min(255) as u8;
                *s = *s + u32::from(*a) - u32::from(*g);
            }
        }
    });
}

/// Three box blurs: close to a Gaussian of `sigma` pixels.
fn gaussian(frame: &mut Frame, sigma: f32) {
    let (width, height) = (frame.width() as usize, frame.height() as usize);
    let radius = (((4.0 * sigma * sigma + 1.0).sqrt() - 1.0) / 2.0).round() as usize;
    let radius = radius.clamp(1, 127);
    let pixels = frame.pixels_mut();
    let mut scratch = vec![0u8; pixels.len()];
    for _ in 0..3 {
        box_rows(pixels, &mut scratch, width, radius);
        box_columns(&scratch, pixels, width, height, radius);
    }
}

fn sharpen(frame: &mut Frame, amount: f32) {
    let width = frame.width() as usize;
    let height = frame.height() as usize;
    let source = frame.pixels().to_vec();
    let amount = (amount * 256.0) as i32;
    in_rows(frame.pixels_mut(), width, |top, band| {
        for (row, line) in band.chunks_exact_mut(width * 4).enumerate() {
            let y = top + row;
            let up = y.saturating_sub(1) * width * 4;
            let here = y * width * 4;
            let down = (y + 1).min(height - 1) * width * 4;
            for (x, pixel) in line.chunks_exact_mut(4).enumerate() {
                let (l, m, r) = (x.saturating_sub(1) * 4, x * 4, (x + 1).min(width - 1) * 4);
                for c in 0..3 {
                    let read = |row: usize, at: usize| i32::from(source[row + at + c]);
                    let blur = (read(up, l)
                        + read(up, r)
                        + read(down, l)
                        + read(down, r)
                        + 2 * (read(up, m) + read(down, m) + read(here, l) + read(here, r))
                        + 4 * read(here, m))
                        / 16;
                    let own = read(here, m);
                    pixel[c] = (own + (((own - blur) * amount) >> 8)).clamp(0, 255) as u8;
                }
            }
        }
    });
}

/// Redraws every pixel from wherever `from` says, nearest texel.
fn remap(frame: &mut Frame, from: impl Fn(usize, usize, usize) -> (f32, f32) + Sync) {
    let width = frame.width() as usize;
    let height = frame.height() as usize;
    let source = frame.pixels().to_vec();
    in_rows(frame.pixels_mut(), width, |top, band| {
        for (row, line) in band.chunks_exact_mut(width * 4).enumerate() {
            for (x, pixel) in line.chunks_exact_mut(4).enumerate() {
                for (c, value) in pixel.iter_mut().enumerate() {
                    let (sx, sy) = from(x, top + row, c);
                    let sx = (sx.max(0.0) as usize).min(width - 1);
                    let sy = (sy.max(0.0) as usize).min(height - 1);
                    *value = source[(sy * width + sx) * 4 + c];
                }
            }
        }
    });
}

/// Whether the CPU draws `package`.
pub fn draws(package: &str) -> bool {
    native(package) || crate::shaders::handles(package)
}

/// The packages with a kernel written by hand, which is quicker than their
/// translated shader.
fn native(package: &str) -> bool {
    is_colour(package)
        || matches!(
            package,
            "concat.adjust"
                | "concat.vignette"
                | "concat.gaussian-blur"
                | "concat.sharpen"
                | "concat.mirror"
                | "concat.pixelate"
                | "concat.chromatic-aberration"
                | "concat.flash"
                | "concat.glitch"
                | "concat.kaleidoscope"
                | "concat.halftone"
                | "concat.corona"
                | "concat.film-grain"
                | "concat.shake"
                | "concat.zoom-pulse"
        )
}

/// Runs `passes` over `frame` in order; those with no kernel are skipped.
/// `clip_time` is how long the layer has been on screen, in seconds.
pub fn run(frame: &mut Frame, passes: &[ShaderPass], time: f32, clip_time: f32) {
    if frame.width() == 0 || frame.height() == 0 {
        return;
    }
    let mut waiting: Vec<&ShaderPass> = Vec::new();
    let flush = |frame: &mut Frame, waiting: &mut Vec<&ShaderPass>| {
        if waiting.is_empty() {
            return;
        }
        let table = table(waiting);
        let width = frame.width() as usize;
        in_rows(frame.pixels_mut(), width, |_, band| table.apply_to(band));
        waiting.clear();
    };
    for pass in passes {
        if is_colour(&pass.package) {
            waiting.push(pass);
            // The two looks that also darken their corners end the run.
            let edge = match pass.package.as_str() {
                "concat.vintage" => value(pass, "age") / 100.0 * 0.4,
                _ => continue,
            } * pass.intensity;
            flush(frame, &mut waiting);
            vignette(frame, 1.4142, |d| 1.0 - smoothstep(0.35, 1.1, d) * edge);
            continue;
        }
        if !native(&pass.package) {
            flush(frame, &mut waiting);
            crate::shaders::run_effect(frame, pass, time, clip_time);
            continue;
        }
        flush(frame, &mut waiting);
        let v = |key: &str| value(pass, key);
        let (w, h) = (frame.width() as f32, frame.height() as f32);
        match pass.package.as_str() {
            "concat.adjust" => {
                waiting.push(pass);
                flush(frame, &mut waiting);
                if v("sharpen") > 0.0 {
                    sharpen(frame, v("sharpen") / 100.0 * 2.0);
                }
                let s = v("vignette") / 100.0;
                if s > 0.0 {
                    vignette(frame, 2.0, |r| {
                        1.0 - smoothstep(1.4 - s * 0.9, 1.6 - s * 0.3, r) * (0.4 + 0.6 * s)
                    });
                }
            }
            "concat.vignette" => {
                let s = v("strength") / 100.0;
                vignette(frame, 2.0, |r| {
                    1.0 - smoothstep(1.4 - s * 0.9, 1.6 - s * 0.3, r) * (0.4 + 0.6 * s)
                });
            }
            "concat.gaussian-blur" => gaussian(frame, v("radius").max(0.5)),
            "concat.sharpen" => sharpen(frame, v("amount")),
            "concat.mirror" => {
                let mode = v("mode").round() as i32;
                remap(frame, |x, y, _| {
                    let (x, y) = (x as f32, y as f32);
                    let (rx, ry) = (w - 1.0 - x, h - 1.0 - y);
                    match mode {
                        0 => (x.min(rx), y),
                        1 => (x.max(rx), y),
                        2 => (x, y.min(ry)),
                        3 => (x, y.max(ry)),
                        _ => (x.min(rx), y.min(ry)),
                    }
                });
            }
            "concat.pixelate" => {
                // The middle texel of each block: sharper than upstream's
                // average, and no sums.
                let block = v("size").round().max(1.0);
                remap(frame, |x, y, _| {
                    let middle = |at: usize| (at as f32 / block).floor() * block + block / 2.0;
                    (middle(x), middle(y))
                });
            }
            "concat.chromatic-aberration" => {
                let scale = v("shift") / (0.5 * w);
                remap(frame, |x, y, c| {
                    let grow = match c {
                        0 => 1.0 / (1.0 + scale),
                        2 => 1.0 / (1.0 - scale).max(0.01),
                        _ => 1.0,
                    };
                    (
                        w / 2.0 + (x as f32 + 0.5 - w / 2.0) * grow,
                        h / 2.0 + (y as f32 + 0.5 - h / 2.0) * grow,
                    )
                });
            }
            "concat.flash" => {
                let left = 1.0 - (clip_time.max(0.0) / v("length").clamp(0.05, 2.0)).min(1.0);
                let e = left * left * left * v("amount").clamp(0.0, 100.0) / 100.0;
                if e > 0.0 {
                    let packed = v_packed(pass, "colour");
                    let tint =
                        from_display([24, 16, 8].map(|s| ((packed >> s) & 255) as f32 / 255.0));
                    let tables: [[u8; 256]; 3] = std::array::from_fn(|c| {
                        std::array::from_fn(|level| {
                            let light = (level as f32 / 255.0).powf(2.4);
                            let lit = light * (3.0 * e).exp2() * (1.0 + (tint[c] - 1.0) * e);
                            let out = lit + (tint[c] - lit) * e * e * 0.8;
                            (out.clamp(0.0, 1.0).powf(1.0 / 2.4) * 255.0).round() as u8
                        })
                    });
                    for pixel in frame.pixels_mut().chunks_exact_mut(4) {
                        for (value, table) in pixel.iter_mut().zip(&tables) {
                            *value = table[*value as usize];
                        }
                    }
                }
            }
            "concat.glitch" => glitch(frame, v("amount"), v("speed"), v("split"), time),
            "concat.kaleidoscope" => {
                let wedge = std::f32::consts::TAU / v("pieces").round().clamp(3.0, 16.0);
                let turn_by = time * v("spin").clamp(0.0, 100.0) / 100.0 * 0.8;
                let zoom = 1.0 - 0.65 * v("zoom").clamp(0.0, 100.0) / 100.0;
                move_pixels(frame, |x, y| {
                    let (px, py) = (x - w / 2.0, y - h / 2.0);
                    let turn = (py.atan2(px) + turn_by).rem_euclid(wedge);
                    let (sin, cos) = (turn - wedge * 0.5).abs().sin_cos();
                    let r = px.hypot(py) * zoom;
                    (
                        mirrored(cos * r + w / 2.0, w),
                        mirrored(sin * r + h / 2.0, h),
                    )
                });
            }
            "concat.halftone" => halftone(frame, v("size").max(2.0)),
            "concat.corona" => corona(
                frame,
                v("threshold").clamp(20.0, 95.0) / 100.0,
                v("radius").clamp(4.0, 60.0),
                v("amount").clamp(0.0, 100.0) * 0.018,
                v("cool").clamp(0.0, 100.0) / 100.0,
            ),
            "concat.film-grain" => grain(frame, v("amount"), time),
            "concat.shake" => shake(
                frame,
                v("style").round() as i32,
                v("amount").clamp(0.0, 100.0) / 50.0,
                v("speed").clamp(0.0, 100.0),
                v("rotation").clamp(0.0, 100.0) / 50.0,
                time,
            ),
            "concat.zoom-pulse" => {
                let beat = 60.0 / v("bpm").clamp(40.0, 240.0);
                let since = clip_time.max(0.0).rem_euclid(beat);
                let zoom =
                    1.0 + 0.2 * v("amount").clamp(0.0, 100.0) / 100.0 * (-5.0 * since / beat).exp();
                move_pixels(frame, |x, y| {
                    (
                        (x - w / 2.0) / zoom + w / 2.0,
                        (y - h / 2.0) / zoom + h / 2.0,
                    )
                });
            }
            _ => {}
        }
    }
    flush(frame, &mut waiting);
}

/// The shaders' `hash`, bit for bit, so a glitch breaks where upstream's does.
fn hash(x: f32, y: f32, seed: f32) -> f32 {
    let mut h = x.to_bits()
        ^ y.to_bits().wrapping_mul(0x9e37_79b9)
        ^ seed.to_bits().wrapping_mul(0x85eb_ca6b);
    h = (h ^ (h >> 16)).wrapping_mul(0x7feb_352d);
    h = (h ^ (h >> 15)).wrapping_mul(0x846c_a68b);
    h ^= h >> 16;
    (h >> 8) as f32 / 16_777_216.0
}

/// `at` folded back into `0..size`, mirroring at each edge.
fn mirrored(at: f32, size: f32) -> f32 {
    let m = at.rem_euclid(2.0 * size);
    if m > size { 2.0 * size - m } else { m }
}

/// Redraws every pixel whole from wherever `from` says for its centre.
fn move_pixels(frame: &mut Frame, from: impl Fn(f32, f32) -> (f32, f32) + Sync) {
    let width = frame.width() as usize;
    let height = frame.height() as usize;
    let source = frame.pixels().to_vec();
    in_rows(frame.pixels_mut(), width, |top, band| {
        for (row, line) in band.chunks_exact_mut(width * 4).enumerate() {
            for (x, pixel) in line.chunks_exact_mut(4).enumerate() {
                let (sx, sy) = from(x as f32 + 0.5, (top + row) as f32 + 0.5);
                let sx = (sx.max(0.0) as usize).min(width - 1);
                let sy = (sy.max(0.0) as usize).min(height - 1);
                let at = (sy * width + sx) * 4;
                pixel.copy_from_slice(&source[at..at + 4]);
            }
        }
    });
}

fn glitch(frame: &mut Frame, amount: f32, speed: f32, split: f32, time: f32) {
    let width = frame.width() as usize;
    let height = frame.height() as usize;
    let (w, h) = (width as f32, height as f32);
    let a = amount.clamp(0.0, 100.0) / 100.0;
    let n = (time * speed.clamp(1.0, 30.0)).floor();
    let wild = if hash(n, 3.0, 7.0) >= 0.6 - 0.5 * a {
        1.0
    } else {
        0.0
    };
    let g = a * (0.4 + 0.6 * hash(n, 5.0, 7.0)) * wild;
    let across = 3.0 + 9.0 * hash(n, 11.0, 7.0);
    let down = 6.0 + 20.0 * hash(n, 13.0, 7.0);
    let source = frame.pixels().to_vec();
    in_rows(frame.pixels_mut(), width, |top, band| {
        for (row, line) in band.chunks_exact_mut(width * 4).enumerate() {
            let y = top + row;
            let v = (y as f32 + 0.5) / h;
            let tear_row = (v * h / 2.0).floor();
            let torn = hash(tear_row, n, 23.0) >= 0.985 - 0.05 * g;
            let pull = if torn {
                (hash(tear_row, n, 29.0) - 0.5) * 0.1 * g
            } else {
                0.0
            };
            let dim = if (v * h / 3.0).fract() >= 0.5 {
                1.0 - 0.2 * a
            } else {
                1.0
            };
            let dim = (dim.powf(1.0 / 2.4) * 256.0) as u32;
            for (x, pixel) in line.chunks_exact_mut(4).enumerate() {
                let u = (x as f32 + 0.5) / w;
                let (cx, cy) = ((u * across).floor(), (v * down).floor());
                let hit = hash(cx + n * 7.0, cy + n * 3.0, 17.0) >= 1.0 - 0.4 * g;
                let jump = if hit {
                    (hash(cx, cy, n + 19.0) - 0.5) * 0.25 * g
                } else {
                    0.0
                };
                let at = u + jump + pull;
                let at = if torn { at.rem_euclid(1.0) } else { at };
                let burst = if hit { 3.0 } else { 1.0 };
                let reach = (0.002 + 0.012 * g * burst) * split.clamp(0.0, 100.0) / 100.0;
                let read = |u: f32, c: usize| {
                    let sx = ((u * w).max(0.0) as usize).min(width - 1);
                    source[(y * width + sx) * 4 + c]
                };
                let mut rgb = [read(at + reach, 0), read(at, 1), read(at - reach, 2)];
                if hit && hash(cx, cy, n + 31.0) >= 0.75 {
                    rgb.rotate_left(1);
                }
                for (out, value) in pixel.iter_mut().zip(rgb) {
                    *out = ((u32::from(value) * dim) >> 8) as u8;
                }
            }
        }
    });
}

/// Black dots on white, a dot a cell, sized by how dark the cell's middle is.
fn halftone(frame: &mut Frame, cell: f32) {
    let width = frame.width() as usize;
    let height = frame.height() as usize;
    let source = frame.pixels().to_vec();
    in_rows(frame.pixels_mut(), width, |top, band| {
        for (row, line) in band.chunks_exact_mut(width * 4).enumerate() {
            let y = (top + row) as f32 + 0.5;
            let my = ((y / cell).floor() + 0.5) * cell;
            let mut held = (f32::MIN, 0.0);
            for (x, pixel) in line.chunks_exact_mut(4).enumerate() {
                let x = x as f32 + 0.5;
                let mx = ((x / cell).floor() + 0.5) * cell;
                if held.0 != mx {
                    let at = (my as usize).min(height - 1) * width + (mx as usize).min(width - 1);
                    let light = |c: usize| (f32::from(source[at * 4 + c]) / 255.0).powf(2.4);
                    let seen = luma([light(0), light(1), light(2)]).clamp(0.0, 1.0);
                    held = (
                        mx,
                        (1.0 - seen).sqrt() * cell * std::f32::consts::FRAC_1_SQRT_2,
                    );
                }
                let radius = held.1;
                let away = (x - mx).hypot(y - my);
                let paper = smoothstep(radius - 0.75, radius + 0.75, away);
                let level = (paper.powf(1.0 / 2.4) * 255.0).round() as u8;
                pixel[..3].fill(level);
            }
        }
    });
}

/// A wide cool glow off the highlights, made at a quarter size.
fn corona(frame: &mut Frame, onset: f32, radius: f32, lift: f32, cool: f32) {
    let width = frame.width() as usize;
    let height = frame.height() as usize;
    let (small_w, small_h) = (width.div_ceil(4), height.div_ceil(4));
    let mut small = Frame::transparent(small_w as u32, small_h as u32);
    for (i, out) in small.pixels_mut().chunks_exact_mut(4).enumerate() {
        let x = (i % small_w * 4 + 1).min(width - 1);
        let y = (i / small_w * 4 + 1).min(height - 1);
        let p = &frame.pixels()[(y * width + x) * 4..][..4];
        let level = luma([p[0], p[1], p[2]].map(|v| f32::from(v) / 255.0));
        let glow = level * smoothstep(onset, (onset + 0.3).min(1.0), level);
        out.fill((glow * 255.0).round() as u8);
    }
    let sigma = radius / 100.0 * 0.5 * width.max(height) as f32 / 4.0;
    gaussian(&mut small, sigma.max(1.0));
    let tone =
        [0.55, 0.78, 1.0].map(|cold: f32| ((1.0 + (cold - 1.0) * cool) * lift * 256.0) as u32);
    let small = small.pixels();
    in_rows(frame.pixels_mut(), width, |top, band| {
        for (row, line) in band.chunks_exact_mut(width * 4).enumerate() {
            let from = (top + row) / 4 * small_w;
            for (x, pixel) in line.chunks_exact_mut(4).enumerate() {
                let glow = u32::from(small[(from + x / 4) * 4]);
                for c in 0..3 {
                    pixel[c] = (u32::from(pixel[c]) + ((glow * tone[c]) >> 8)).min(255) as u8;
                }
            }
        }
    });
}

fn grain(frame: &mut Frame, amount: f32, time: f32) {
    let width = frame.width() as usize;
    let seed = (time * 7.31).fract();
    // A step of `n` in ACEScct log is a gain in light; this is it on levels.
    let gains: [u32; 64] = std::array::from_fn(|i| {
        let n = (i as f32 + 0.5) / 64.0 - 0.5;
        ((n * amount * 0.008 * 17.52 / 2.4).exp2() * 256.0).round() as u32
    });
    in_rows(frame.pixels_mut(), width, |top, band| {
        for (row, line) in band.chunks_exact_mut(width * 4).enumerate() {
            for (x, pixel) in line.chunks_exact_mut(4).enumerate() {
                let noise = hash(x as f32, (top + row) as f32, seed);
                let gain = gains[((noise * 64.0) as usize).min(63)];
                for value in &mut pixel[..3] {
                    *value = ((u32::from(*value) * gain) >> 8).min(255) as u8;
                }
            }
        }
    });
}

/// A hand-held camera: a drift and tilt from smooth noise, zoomed in enough
/// to hide most of the edge.
fn shake(frame: &mut Frame, style: i32, amount: f32, speed: f32, rotation: f32, time: f32) {
    let (w, h) = (frame.width() as f32, frame.height() as f32);
    let (reach, tilt, rate) = match style {
        1 => (0.008, 0.006, 14.0),
        2 => (0.035, 0.022, 7.0),
        _ => (0.016, 0.014, 1.4),
    };
    let (reach, tilt) = (reach * amount, tilt * amount * rotation);
    let t = time * rate * ((speed - 50.0) / 25.0).exp2();
    let wobble = |t: f32, seed: f32| {
        let i = t.floor();
        let f = t - i;
        let a = hash(i, seed, 5.0) * 2.0 - 1.0;
        let b = hash(i + 1.0, seed, 5.0) * 2.0 - 1.0;
        a + (b - a) * f * f * f * (f * (f * 6.0 - 15.0) + 10.0)
    };
    let dx = (wobble(t, 1.0) * 0.75 + wobble(t * 2.3, 2.0) * 0.25) * reach * h;
    let dy = (wobble(t, 3.0) * 0.75 + wobble(t * 2.3, 4.0) * 0.25) * reach * h;
    let angle = (wobble(t * 0.8, 5.0) * 0.8 + wobble(t * 1.9, 6.0) * 0.2) * tilt;
    let (sin, cos) = angle.sin_cos();
    let zoom = (tilt.cos() + tilt.sin() * (w / h).max(h / w)) * (1.0 + 2.0 * reach);
    move_pixels(frame, |x, y| {
        let (px, py) = (x - w / 2.0 - dx, y - h / 2.0 - dy);
        let sx = (cos * px + sin * py) / zoom + w / 2.0;
        let sy = (cos * py - sin * px) / zoom + h / 2.0;
        (mirrored(sx, w), mirrored(sy, h))
    });
}

/// A colour parameter, packed `0xRRGGBBAA`, kept whole: `f32` would not.
fn v_packed(pass: &ShaderPass, key: &str) -> u32 {
    pass.values.get(key).copied().unwrap_or(f64::from(u32::MAX)) as u32
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use concat_effects::Catalogue;

    use super::*;

    const DRAWN: [&str; 24] = [
        "adjust",
        "exposure",
        "contrast",
        "saturation",
        "warm",
        "cool",
        "noir",
        "mono",
        "vintage",
        "teal-orange",
        "vignette",
        "gaussian-blur",
        "sharpen",
        "mirror",
        "pixelate",
        "chromatic-aberration",
        "flash",
        "glitch",
        "kaleidoscope",
        "halftone",
        "corona",
        "film-grain",
        "shake",
        "zoom-pulse",
    ];

    fn pass(name: &str, set: &[(&str, f64)]) -> ShaderPass {
        let set: BTreeMap<String, f64> = set.iter().map(|(k, v)| ((*k).to_owned(), *v)).collect();
        Catalogue::builtin()
            .get(&format!("concat.{name}"))
            .and_then(|package| package.pass(&set, None))
            .expect("a built-in shader package")
    }

    fn picture(width: u32, height: u32) -> Frame {
        let mut pixels = Vec::with_capacity((width * height * 4) as usize);
        for y in 0..height {
            for x in 0..width {
                pixels.extend_from_slice(&[x as u8, y as u8, (x ^ y) as u8, 255]);
            }
        }
        Frame::from_rgba(width, height, pixels).expect("sized")
    }

    #[test]
    fn every_listed_package_draws_and_changes_nothing_it_should_not() {
        for name in DRAWN {
            let pass = pass(name, &[]);
            assert!(draws(&pass.package), "{name}");
            let mut frame = picture(64, 36);
            run(&mut frame, &[pass], 1.0, 0.0);
            assert!(
                frame.pixels().chunks_exact(4).all(|p| p[3] == 255),
                "{name}"
            );
        }
    }

    #[test]
    fn settings_at_rest_leave_the_picture_as_it_was() {
        for name in ["adjust", "exposure", "contrast", "saturation"] {
            let mut frame = picture(256, 256);
            let before = frame.pixels().to_vec();
            run(&mut frame, &[pass(name, &[])], 1.0, 0.0);
            let worst = frame
                .pixels()
                .iter()
                .zip(&before)
                .map(|(a, b)| a.abs_diff(*b))
                .max();
            assert!(worst <= Some(2), "{name}: {worst:?}");
        }
    }

    #[test]
    fn the_table_agrees_with_the_plain_maths() {
        for name in ["warm", "teal-orange", "vintage", "mono"] {
            let pass = pass(name, &[]);
            let table = Table::bake(&[&pass]);
            let mut off = 0u32;
            let mut count = 0u32;
            for level in (0..=255u32).step_by(7) {
                let rgb = [level as u8, (255 - level) as u8, (level * 3 % 256) as u8];
                let mut pixel = [rgb[0], rgb[1], rgb[2], 255];
                table.apply_to(&mut pixel);
                let exact = colour(&pass, rgb.map(|v| f32::from(v) / 255.0));
                for c in 0..3 {
                    let want = (exact[c].clamp(0.0, 1.0) * 255.0).round() as u8;
                    off += u32::from(pixel[c].abs_diff(want));
                    count += 1;
                }
            }
            assert!(off < count * 3, "{name}: {off} over {count}");
        }
    }

    /// `cargo test --release -p concat-render kernel_speed -- --ignored --nocapture`
    #[test]
    #[ignore = "a measurement, not a check"]
    fn kernel_speed() {
        for (width, height) in [(1280, 720), (640, 360)] {
            for name in DRAWN {
                let passes = [pass(name, &[])];
                let source = picture(width, height);
                run(&mut source.clone(), &passes, 1.0, 0.0);
                let start = std::time::Instant::now();
                for _ in 0..10 {
                    run(&mut source.clone(), &passes, 1.0, 0.0);
                }
                let ms = start.elapsed().as_secs_f64() * 100.0;
                println!("{height}p {name}: {ms:.1} ms");
            }
        }
    }
}
