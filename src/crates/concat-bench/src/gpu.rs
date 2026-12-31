// SPDX-License-Identifier: AGPL-3.0-or-later

//! A trial of Direct3D 11 for the preview, before any backend is written.
//!
//! The window is drawn by OpenGL, so a picture made by Direct3D has to come
//! back to memory before it can be shown. The trial times that whole trip:
//! send the pictures to the chip, draw, copy the result back. An earlier GPU
//! path of this project lost to the CPU on exactly that copy.

#[cfg(windows)]
use std::collections::BTreeMap;

#[cfg(windows)]
use concat_effects::Catalogue;
#[cfg(windows)]
use concat_render::{Compositor, CpuCompositor, FramePlan};

use crate::Report;
#[cfg(windows)]
use crate::{measure::measure, sections::layer, synth};

#[cfg(not(windows))]
pub fn trial(report: &mut Report) {
    report.head("Direct3D 11 trial");
    report.line("skipped: Windows only");
}

#[cfg(windows)]
pub fn trial(report: &mut Report) {
    report.head("Direct3D 11 trial: the chip draws, the frame is copied back");
    let gpu = match d3d::Gpu::open() {
        Ok(gpu) => gpu,
        Err(error) => {
            report.line(format!("not measured: {error}"));
            return;
        }
    };
    report.line(format!(
        "adapter: {}, feature level {}",
        gpu.name(),
        gpu.level()
    ));
    let catalogue = Catalogue::builtin();
    let soft = catalogue
        .get("concat.soft-light")
        .and_then(|package| package.pass(&BTreeMap::new(), None));
    // Sources the size of the scrub copies, as the preview has them.
    let pictures = [synth::frame(640, 360, 1), synth::frame(640, 360, 8)];
    for (w, h) in [(480u32, 270u32), (960, 540)] {
        report.step(&format!("Direct3D layers at {w}x{h}"), |report| {
            let layers = gpu.scene(&pictures, w, h, d3d::Look::Plain)?;
            let mut out = Vec::new();
            let mut failed = None;
            let trip = measure(600, || {
                if let Err(error) = layers.frame(true, Some(&mut out)) {
                    failed = Some(error);
                }
            });
            let drawn = measure(400, || {
                if let Err(error) = layers.frame(true, None) {
                    failed = Some(error);
                }
            });
            if let Some(error) = failed {
                return Err(error);
            }
            let under = std::sync::Arc::new(pictures[0].clone());
            let over = std::sync::Arc::new(pictures[1].clone());
            let mut top = layer(&over);
            top.opacity = 0.5;
            let plan = FramePlan {
                layers: vec![layer(&under), top],
                ..FramePlan::empty(w, h)
            };
            concat_render::force_quick_draw(true);
            let mut cpu = None;
            let now = measure(600, || cpu = Some(CpuCompositor.render(&plan)));
            concat_render::unforce_quick_draw();
            let cpu = cpu.ok_or("the CPU drew nothing")?;
            report.line(format!(
                "CANDIDATE Direct3D two layers {w}x{h}: CPU {:.2} ms, Direct3D {:.2} ms with upload and copy back ({:.2}x as fast); {:.2} ms without the copy back; differs by {:.2} on average",
                now.avg_ms,
                trip.avg_ms,
                now.avg_ms / trip.avg_ms.max(1e-6),
                drawn.avg_ms,
                mean(cpu.pixels(), &out),
            ));
            Ok(())
        });
        let Some(pass) = soft.as_ref() else {
            continue;
        };
        report.step(&format!("Direct3D glow at {w}x{h}"), |report| {
            let picture = synth::frame(w, h, 4);
            let glow = gpu.scene(std::slice::from_ref(&picture), w, h, d3d::Look::Glow)?;
            let mut out = Vec::new();
            let mut failed = None;
            let trip = measure(600, || {
                if let Err(error) = glow.frame(true, Some(&mut out)) {
                    failed = Some(error);
                }
            });
            if let Some(error) = failed {
                return Err(error);
            }
            concat_render::force_quick_draw(true);
            let now = measure(400, || {
                let mut frame = picture.clone();
                concat_render::run_effects(&mut frame, std::slice::from_ref(pass), 1.0, 0.2);
                std::hint::black_box(frame);
            });
            concat_render::unforce_quick_draw();
            report.line(format!(
                "CANDIDATE Direct3D 25-sample glow {w}x{h}: CPU soft-light {:.1} ms, Direct3D {:.1} ms with upload and copy back ({:.1}x as fast). A stand-in of the same weight, not the exact look.",
                now.avg_ms,
                trip.avg_ms,
                now.avg_ms / trip.avg_ms.max(1e-6),
            ));
            Ok(())
        });
    }
}

#[cfg(windows)]
fn mean(a: &[u8], b: &[u8]) -> f64 {
    if a.len() != b.len() {
        return f64::INFINITY;
    }
    let total: u64 = a
        .iter()
        .zip(b)
        .map(|(a, b)| u64::from(a.abs_diff(*b)))
        .sum();
    total as f64 / a.len() as f64
}

#[cfg(windows)]
mod d3d {
    use concat_core::frame::Frame;
    use windows::Win32::Foundation::HMODULE;
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::*;
    use windows::Win32::Graphics::Direct3D11::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::Graphics::Dxgi::IDXGIDevice;
    use windows::core::{Interface, PCSTR, s};

    const SHADERS: &str = r"
struct V { float4 at : SV_Position; float2 uv : TEXCOORD0; };
V vs(uint i : SV_VertexID) {
    V v;
    v.uv = float2((i << 1) & 2, i & 2);
    v.at = float4(v.uv * float2(2, -2) + float2(-1, 1), 0, 1);
    return v;
}
Texture2D picture : register(t0);
SamplerState linear_edge : register(s0);
float4 plain(V v) : SV_Target { return picture.Sample(linear_edge, v.uv); }
float4 glow(V v) : SV_Target {
    float w, h;
    picture.GetDimensions(w, h);
    float4 base = picture.SampleLevel(linear_edge, v.uv, 0);
    float3 sum = 0;
    [unroll] for (int y = -2; y <= 2; y++)
    [unroll] for (int x = -2; x <= 2; x++) {
        float3 c = picture.SampleLevel(linear_edge, v.uv + float2(x, y) * 5.0 / float2(w, h), 0).rgb;
        sum += c * smoothstep(0.5, 1.0, dot(c, float3(0.2126, 0.7152, 0.0722)));
    }
    return float4(1 - (1 - base.rgb) * (1 - sum / 25.0 * 0.6), base.a);
}
";

    #[derive(Clone, Copy, PartialEq)]
    pub enum Look {
        /// Layers, the first opaque and the rest at half strength.
        Plain,
        /// One picture through the 25-sample glow.
        Glow,
    }

    fn text(error: impl std::fmt::Display) -> String {
        error.to_string()
    }

    fn compile(entry: PCSTR, target: PCSTR) -> Result<Vec<u8>, String> {
        let mut code = None;
        let mut errors = None;
        // SAFETY: the source outlives the call, and the blob is read for its
        // own length.
        unsafe {
            let built = D3DCompile(
                SHADERS.as_ptr().cast(),
                SHADERS.len(),
                PCSTR::null(),
                None,
                None,
                entry,
                target,
                0,
                0,
                &mut code,
                Some(&mut errors),
            );
            if let Err(error) = built {
                let said = errors.map(|blob| {
                    let bytes = std::slice::from_raw_parts(
                        blob.GetBufferPointer().cast::<u8>(),
                        blob.GetBufferSize(),
                    );
                    String::from_utf8_lossy(bytes).into_owned()
                });
                return Err(format!("shader: {error} {}", said.unwrap_or_default()));
            }
            let code = code.ok_or("shader: nothing came out")?;
            Ok(std::slice::from_raw_parts(
                code.GetBufferPointer().cast::<u8>(),
                code.GetBufferSize(),
            )
            .to_vec())
        }
    }

    pub struct Gpu {
        device: ID3D11Device,
        context: ID3D11DeviceContext,
        level: D3D_FEATURE_LEVEL,
        vertex: ID3D11VertexShader,
        plain: ID3D11PixelShader,
        glow: ID3D11PixelShader,
        sampler: ID3D11SamplerState,
        blend: ID3D11BlendState,
    }

    impl Gpu {
        pub fn open() -> Result<Gpu, String> {
            let mut device = None;
            let mut context = None;
            let mut level = D3D_FEATURE_LEVEL::default();
            // SAFETY: each out-pointer is a local that outlives its call.
            unsafe {
                D3D11CreateDevice(
                    None,
                    D3D_DRIVER_TYPE_HARDWARE,
                    HMODULE::default(),
                    D3D11_CREATE_DEVICE_FLAG(0),
                    Some(&[
                        D3D_FEATURE_LEVEL_11_0,
                        D3D_FEATURE_LEVEL_10_1,
                        D3D_FEATURE_LEVEL_10_0,
                    ]),
                    D3D11_SDK_VERSION,
                    Some(&mut device),
                    Some(&mut level),
                    Some(&mut context),
                )
                .map_err(|error| format!("no Direct3D 11 device: {error}"))?;
            }
            let device: ID3D11Device = device.ok_or("no device")?;
            let context = context.ok_or("no context")?;
            let vs = compile(s!("vs"), s!("vs_4_0"))?;
            let ps = compile(s!("plain"), s!("ps_4_0"))?;
            let pg = compile(s!("glow"), s!("ps_4_0"))?;
            let (mut vertex, mut plain, mut glow) = (None, None, None);
            let (mut sampler, mut blend) = (None, None);
            // SAFETY: descriptions and byte code are locals read during the
            // call only.
            unsafe {
                device
                    .CreateVertexShader(&vs, None, Some(&mut vertex))
                    .map_err(text)?;
                device
                    .CreatePixelShader(&ps, None, Some(&mut plain))
                    .map_err(text)?;
                device
                    .CreatePixelShader(&pg, None, Some(&mut glow))
                    .map_err(text)?;
                device
                    .CreateSamplerState(
                        &D3D11_SAMPLER_DESC {
                            Filter: D3D11_FILTER_MIN_MAG_MIP_LINEAR,
                            AddressU: D3D11_TEXTURE_ADDRESS_CLAMP,
                            AddressV: D3D11_TEXTURE_ADDRESS_CLAMP,
                            AddressW: D3D11_TEXTURE_ADDRESS_CLAMP,
                            ComparisonFunc: D3D11_COMPARISON_NEVER,
                            MaxLOD: f32::MAX,
                            ..Default::default()
                        },
                        Some(&mut sampler),
                    )
                    .map_err(text)?;
                let mut over = D3D11_BLEND_DESC::default();
                over.RenderTarget[0] = D3D11_RENDER_TARGET_BLEND_DESC {
                    BlendEnable: true.into(),
                    SrcBlend: D3D11_BLEND_BLEND_FACTOR,
                    DestBlend: D3D11_BLEND_INV_BLEND_FACTOR,
                    BlendOp: D3D11_BLEND_OP_ADD,
                    SrcBlendAlpha: D3D11_BLEND_ONE,
                    DestBlendAlpha: D3D11_BLEND_ZERO,
                    BlendOpAlpha: D3D11_BLEND_OP_ADD,
                    RenderTargetWriteMask: D3D11_COLOR_WRITE_ENABLE_ALL.0 as u8,
                };
                device
                    .CreateBlendState(&over, Some(&mut blend))
                    .map_err(text)?;
            }
            Ok(Gpu {
                device,
                context,
                level,
                vertex: vertex.ok_or("no vertex shader")?,
                plain: plain.ok_or("no pixel shader")?,
                glow: glow.ok_or("no glow shader")?,
                sampler: sampler.ok_or("no sampler")?,
                blend: blend.ok_or("no blend state")?,
            })
        }

        pub fn name(&self) -> String {
            // SAFETY: COM calls on a live device.
            let described = unsafe {
                self.device
                    .cast::<IDXGIDevice>()
                    .and_then(|device| device.GetAdapter())
                    .and_then(|adapter| adapter.GetDesc())
            };
            described.map_or_else(
                |_| "unknown".to_owned(),
                |desc| {
                    let end = desc.Description.iter().position(|&c| c == 0);
                    String::from_utf16_lossy(&desc.Description[..end.unwrap_or(128)])
                },
            )
        }

        pub fn level(&self) -> String {
            format!("{}.{}", self.level.0 >> 12, (self.level.0 >> 8) & 0xf)
        }

        fn texture(
            &self,
            width: u32,
            height: u32,
            usage: D3D11_USAGE,
            bind: u32,
            access: u32,
        ) -> Result<ID3D11Texture2D, String> {
            let desc = D3D11_TEXTURE2D_DESC {
                Width: width,
                Height: height,
                MipLevels: 1,
                ArraySize: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Usage: usage,
                BindFlags: bind,
                CPUAccessFlags: access,
                MiscFlags: 0,
            };
            let mut texture = None;
            // SAFETY: a valid description and a local out-pointer.
            unsafe {
                self.device
                    .CreateTexture2D(&desc, None, Some(&mut texture))
                    .map_err(text)?;
            }
            texture.ok_or_else(|| "no texture".to_owned())
        }

        /// The textures for one output size, the sources ready to be sent.
        pub fn scene<'a>(
            &'a self,
            pictures: &'a [Frame],
            width: u32,
            height: u32,
            look: Look,
        ) -> Result<Scene<'a>, String> {
            let mut sources = Vec::new();
            for picture in pictures {
                let texture = self.texture(
                    picture.width(),
                    picture.height(),
                    D3D11_USAGE_DEFAULT,
                    D3D11_BIND_SHADER_RESOURCE.0 as u32,
                    0,
                )?;
                let mut view = None;
                // SAFETY: the texture was made for shader reads.
                unsafe {
                    self.device
                        .CreateShaderResourceView(&texture, None, Some(&mut view))
                        .map_err(text)?;
                }
                sources.push((texture, view.ok_or("no view")?, picture));
            }
            let target = self.texture(
                width,
                height,
                D3D11_USAGE_DEFAULT,
                D3D11_BIND_RENDER_TARGET.0 as u32,
                0,
            )?;
            let staging = self.texture(
                width,
                height,
                D3D11_USAGE_STAGING,
                0,
                D3D11_CPU_ACCESS_READ.0 as u32,
            )?;
            let mut view = None;
            let mut done = None;
            // SAFETY: the target was made to be drawn into.
            unsafe {
                self.device
                    .CreateRenderTargetView(&target, None, Some(&mut view))
                    .map_err(text)?;
                self.device
                    .CreateQuery(
                        &D3D11_QUERY_DESC {
                            Query: D3D11_QUERY_EVENT,
                            MiscFlags: 0,
                        },
                        Some(&mut done),
                    )
                    .map_err(text)?;
            }
            Ok(Scene {
                gpu: self,
                sources,
                target,
                view: view.ok_or("no target view")?,
                staging,
                done: done.ok_or("no query")?,
                width,
                height,
                look,
            })
        }
    }

    pub struct Scene<'a> {
        gpu: &'a Gpu,
        sources: Vec<(ID3D11Texture2D, ID3D11ShaderResourceView, &'a Frame)>,
        target: ID3D11Texture2D,
        view: ID3D11RenderTargetView,
        staging: ID3D11Texture2D,
        done: ID3D11Query,
        width: u32,
        height: u32,
        look: Look,
    }

    impl Scene<'_> {
        /// One frame: sends the pictures (when `send`), draws them, and
        /// either copies the result into `out` or waits for the chip.
        pub fn frame(&self, send: bool, out: Option<&mut Vec<u8>>) -> Result<(), String> {
            let context = &self.gpu.context;
            // SAFETY: every resource belongs to this device and lives as long
            // as the scene; the source pointers cover a whole picture, and the
            // mapped rows are read within the pitch and height the map gives.
            unsafe {
                context.OMSetRenderTargets(Some(&[Some(self.view.clone())]), None);
                context.RSSetViewports(Some(&[D3D11_VIEWPORT {
                    TopLeftX: 0.0,
                    TopLeftY: 0.0,
                    Width: self.width as f32,
                    Height: self.height as f32,
                    MinDepth: 0.0,
                    MaxDepth: 1.0,
                }]));
                context.IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                context.VSSetShader(&self.gpu.vertex, None);
                let shader = if self.look == Look::Glow {
                    &self.gpu.glow
                } else {
                    &self.gpu.plain
                };
                context.PSSetShader(shader, None);
                context.PSSetSamplers(0, Some(&[Some(self.gpu.sampler.clone())]));
                for (index, (texture, view, picture)) in self.sources.iter().enumerate() {
                    if send {
                        context.UpdateSubresource(
                            texture,
                            0,
                            None,
                            picture.pixels().as_ptr().cast(),
                            picture.width() * 4,
                            0,
                        );
                    }
                    let strength = if index == 0 { 1.0 } else { 0.5 };
                    context.OMSetBlendState(&self.gpu.blend, Some(&[strength; 4]), u32::MAX);
                    context.PSSetShaderResources(0, Some(&[Some(view.clone())]));
                    context.Draw(3, 0);
                }
                let Some(out) = out else {
                    context.End(&self.done);
                    let mut finished = 0i32;
                    // Spins until the chip says it is done.
                    let began = std::time::Instant::now();
                    while finished == 0 {
                        context
                            .GetData(&self.done, Some((&raw mut finished).cast()), 4, 0)
                            .map_err(text)?;
                        if began.elapsed().as_secs() > 5 {
                            return Err("the chip never finished".into());
                        }
                    }
                    return Ok(());
                };
                context.CopyResource(&self.staging, &self.target);
                let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
                context
                    .Map(&self.staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped))
                    .map_err(text)?;
                let row = self.width as usize * 4;
                out.resize(row * self.height as usize, 0);
                for (y, line) in out.chunks_exact_mut(row).enumerate() {
                    let at = mapped.pData.cast::<u8>().add(y * mapped.RowPitch as usize);
                    line.copy_from_slice(std::slice::from_raw_parts(at, row));
                }
                context.Unmap(&self.staging, 0);
            }
            Ok(())
        }
    }
}
