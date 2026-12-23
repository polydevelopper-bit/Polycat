// SPDX-License-Identifier: AGPL-3.0-or-later

//! Footage made up for the benchmark, so it needs none of the person's.

use std::path::Path;

use concat_core::frame::Frame;
use concat_core::time::FrameRate;
use concat_media::{EncodeOptions, Encoder, FrameSink};

/// A picture that compresses about as screen recordings do: smooth
/// gradients, hard-edged boxes that move, and a little noise.
pub fn frame(width: u32, height: u32, n: u32) -> Frame {
    let (w, h) = (width as usize, height as usize);
    let mut pixels = vec![255u8; w * h * 4];
    let mut seed = 0x9e37_79b9u32 ^ n.wrapping_mul(0x85eb_ca6b);
    let box_x = (n as usize * 7) % w.max(1);
    let box_y = (n as usize * 3) % h.max(1);
    for y in 0..h {
        for x in 0..w {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            let noise = (seed & 7) as u8;
            let at = (y * w + x) * 4;
            let in_box = x.wrapping_sub(box_x) < w / 5 && y.wrapping_sub(box_y) < h / 5;
            pixels[at] = if in_box { 230 } else { (x * 255 / w) as u8 }.saturating_add(noise);
            pixels[at + 1] = if in_box { 60 } else { (y * 255 / h) as u8 }.saturating_add(noise);
            pixels[at + 2] = if in_box {
                40
            } else {
                ((x + y + n as usize) % 256) as u8
            };
        }
    }
    Frame::from_rgba(width, height, pixels).expect("sized to the pixels")
}

/// Writes `frames` frames to `path` and says how long the encoding took.
pub fn video(
    path: &Path,
    width: u32,
    height: u32,
    frames: u32,
    options: &EncodeOptions,
) -> Result<f64, String> {
    // The pictures first, so the clock times the encoder and not this.
    let made: Vec<Frame> = (0..frames.min(24))
        .map(|n| frame(width, height, n))
        .collect();
    let mut encoder = Encoder::create(path, width, height, FrameRate::THIRTY, options)
        .map_err(|error| error.to_string())?;
    let start = std::time::Instant::now();
    for n in 0..frames as usize {
        encoder
            .write_frame(&made[n % made.len()])
            .map_err(|error| error.to_string())?;
    }
    encoder.finish().map_err(|error| error.to_string())?;
    Ok(start.elapsed().as_secs_f64())
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xedb8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &byte in data {
        a = (a + u32::from(byte)) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

/// A PNG with a translucent disc, deflated with stored blocks: no
/// compression, and so no zlib to write it with.
pub fn png(path: &Path, size: u32) -> Result<(), String> {
    let mut raw = Vec::new();
    for y in 0..size {
        raw.push(0);
        for x in 0..size {
            let (dx, dy) = (x as i64 - size as i64 / 2, y as i64 - size as i64 / 2);
            let inside = dx * dx + dy * dy < (size as i64 / 3).pow(2);
            raw.extend_from_slice(if inside {
                &[0, 200, 0, 255]
            } else {
                &[0, 0, 0, 0]
            });
        }
    }
    let mut z = vec![0x78, 0x01];
    let mut chunks = raw.chunks(65535).peekable();
    while let Some(block) = chunks.next() {
        z.push(u8::from(chunks.peek().is_none()));
        z.extend_from_slice(&(block.len() as u16).to_le_bytes());
        z.extend_from_slice(&(!(block.len() as u16)).to_le_bytes());
        z.extend_from_slice(block);
    }
    z.extend_from_slice(&adler32(&raw).to_be_bytes());
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut chunk = |kind: &[u8; 4], data: &[u8]| {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let mut body = kind.to_vec();
        body.extend_from_slice(data);
        out.extend_from_slice(&body);
        out.extend_from_slice(&crc32(&body).to_be_bytes());
    };
    let mut header = Vec::new();
    header.extend_from_slice(&size.to_be_bytes());
    header.extend_from_slice(&size.to_be_bytes());
    header.extend_from_slice(&[8, 6, 0, 0, 0]);
    chunk(b"IHDR", &header);
    chunk(b"IDAT", &z);
    chunk(b"IEND", &[]);
    std::fs::write(path, out).map_err(|error| error.to_string())
}

/// Stereo 44.1 kHz 16-bit sound: a steady tone with a slow wobble.
pub fn wav(path: &Path, seconds: u32) -> Result<(), String> {
    let rate = 44_100u32;
    let samples = rate * seconds;
    let mut data = Vec::with_capacity(samples as usize * 4);
    for n in 0..samples {
        let t = n as f32 / rate as f32;
        let level =
            ((t * 440.0 * std::f32::consts::TAU).sin() * (0.4 + 0.2 * (t * 3.0).sin())) * 20_000.0;
        let value = (level as i16).to_le_bytes();
        data.extend_from_slice(&value);
        data.extend_from_slice(&value);
    }
    let mut out = b"RIFF".to_vec();
    out.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&(rate * 4).to_le_bytes());
    out.extend_from_slice(&4u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(&data);
    std::fs::write(path, out).map_err(|error| error.to_string())
}
