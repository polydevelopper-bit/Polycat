// SPDX-License-Identifier: AGPL-3.0-or-later

//! What the translated shaders call: pictures to sample and uniforms to read.

/// A picture in light, straight alpha, as a shader's texture holds it.
#[derive(Clone, Copy)]
pub struct Picture<'a> {
    pub data: &'a [[f32; 4]],
    pub width: usize,
    pub height: usize,
}

impl Picture<'_> {
    pub const NONE: Picture<'static> = Picture {
        data: &[[0.0; 4]],
        width: 1,
        height: 1,
    };

    #[inline]
    fn texel(&self, x: i64, y: i64) -> [f32; 4] {
        let x = x.clamp(0, self.width as i64 - 1) as usize;
        let y = y.clamp(0, self.height as i64 - 1) as usize;
        self.data[y * self.width + x]
    }

    /// Bilinear, clamped at the edges, `uv` in `0..1`.
    #[inline]
    pub fn sample(&self, uv: [f32; 2]) -> [f32; 4] {
        let x = uv[0] * self.width as f32 - 0.5;
        let y = uv[1] * self.height as f32 - 0.5;
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        let (x0, y0) = (x0 as i64, y0 as i64);
        // The middle of a texel, which most samples are, needs one read.
        if fx.abs() < 1e-3 && fy.abs() < 1e-3 {
            return self.texel(x0, y0);
        }
        let (a, b) = (self.texel(x0, y0), self.texel(x0 + 1, y0));
        let (c, d) = (self.texel(x0, y0 + 1), self.texel(x0 + 1, y0 + 1));
        std::array::from_fn(|i| {
            let top = a[i] + (b[i] - a[i]) * fx;
            let bottom = c[i] + (d[i] - c[i]) * fx;
            top + (bottom - top) * fy
        })
    }

    #[inline]
    pub fn load(&self, at: [i32; 2]) -> [f32; 4] {
        self.texel(i64::from(at[0]), i64::from(at[1]))
    }

    #[inline]
    pub fn dimensions(&self) -> [u32; 2] {
        [self.width as u32, self.height as u32]
    }
}

/// The pictures and uniforms one pixel of a shader reads.
pub struct Ctx<'a> {
    /// The layer (or the outgoing picture), the incoming one, then the
    /// pictures of earlier passes in their order.
    pub pictures: [Picture<'a>; 16],
    pub frame: &'a [u8],
    pub params: &'a [u8],
    /// The blurs worked out for these pictures; see `blur.rs`.
    pub(super) blurs: [std::sync::OnceLock<super::blur::Blur>; 2],
}

#[inline]
pub fn word(bytes: &[u8], at: usize) -> u32 {
    bytes
        .get(at..at + 4)
        .map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}
