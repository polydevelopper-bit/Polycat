// SPDX-License-Identifier: AGPL-3.0-or-later

//! What the benchmark runs, one section at a time.

use std::collections::BTreeMap;
use std::ffi::CString;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use concat_core::frame::Frame;
use concat_core::time::{FrameRate, Rational};
use concat_core::timeline::{Clip, ClipId, MediaRef, Timeline, Track, TrackKind};
use concat_effects::{AppliedFilter, Catalogue};
use concat_export::{ClipKind, ExportClip, ExportRequest, Reporter, TransitionSpec};
use concat_media::{DecodeOptions, Decoder, FrameSource, SeekableSource};
use concat_media::{EncodeOptions, VideoCodec};
use concat_render::{Compositor, CpuCompositor, FramePlan, PlannedLayer};
use ffmpeg_the_third as ffmpeg;

use crate::measure::{Stat, measure, ram};
use crate::{Report, synth};

fn mean_difference(a: &Frame, b: &Frame) -> f64 {
    let (a, b) = (a.pixels(), b.pixels());
    if a.len() != b.len() || a.is_empty() {
        return f64::MAX;
    }
    let step = 4 * 7;
    let (mut total, mut count) = (0u64, 0u64);
    for i in (0..a.len() - 3).step_by(step) {
        for c in 0..3 {
            total += u64::from(a[i + c].abs_diff(b[i + c]));
            count += 1;
        }
    }
    total as f64 / count.max(1) as f64
}

fn mb(bytes: u64) -> u64 {
    bytes / 1_000_000
}

pub fn system(report: &mut Report) {
    report.head("system");
    report.line(format!(
        "logical processors: {}",
        std::thread::available_parallelism().map_or(0, usize::from)
    ));
    #[cfg(target_arch = "x86_64")]
    {
        report.line(format!(
            "cpu features: sse4.2 {} popcnt {} aes {} avx {} avx2 {}",
            std::arch::is_x86_feature_detected!("sse4.2"),
            std::arch::is_x86_feature_detected!("popcnt"),
            std::arch::is_x86_feature_detected!("aes"),
            std::arch::is_x86_feature_detected!("avx"),
            std::arch::is_x86_feature_detected!("avx2"),
        ));
    }
    if let Some((total, avail)) = ram() {
        report.line(format!(
            "memory: {} MB in all, {} MB free at the start",
            mb(total),
            mb(avail)
        ));
    }
    report.line(format!("ffmpeg: {}", concat_media::linked_version()));
    let source = vec![7u8; 8 * 1024 * 1024];
    let mut target = vec![0u8; source.len()];
    let stat = measure(300, || {
        target.copy_from_slice(std::hint::black_box(&source));
        std::hint::black_box(&mut target);
    });
    report.line(format!(
        "memory copy: {:.1} GB/s",
        source.len() as f64 / 1e9 / (stat.avg_ms / 1000.0)
    ));
}

fn hardware_probe(name: &str) -> String {
    let Ok(cname) = CString::new(name) else {
        return "bad name".into();
    };
    // SAFETY: a lookup in libavutil's static table by a valid C string.
    let kind = unsafe { ffmpeg::sys::av_hwdevice_find_type_by_name(cname.as_ptr()) };
    if kind == ffmpeg::sys::AVHWDeviceType::NONE {
        return "not built into this FFmpeg".into();
    }
    let mut context = std::ptr::null_mut();
    // SAFETY: the call fills `context` or leaves it null; a made one is
    // released at once.
    let code = unsafe {
        ffmpeg::sys::av_hwdevice_ctx_create(
            &mut context,
            kind,
            std::ptr::null(),
            std::ptr::null_mut(),
            0,
        )
    };
    if code == 0 {
        // SAFETY: `context` is the reference just made.
        unsafe { ffmpeg::sys::av_buffer_unref(&mut context) };
        "opens a device".into()
    } else {
        format!("built in, but no device opens (error {code})")
    }
}

pub fn codecs(report: &mut Report) {
    report.head("codecs and hardware");
    concat_media::init();
    let mut missing = Vec::new();
    for name in [
        "h264",
        "hevc",
        "vp8",
        "vp9",
        "av1",
        "libdav1d",
        "mpeg4",
        "mpeg2video",
        "mjpeg",
        "png",
        "gif",
        "webp",
        "bmp",
        "tiff",
        "prores",
        "aac",
        "mp3",
        "opus",
        "vorbis",
        "flac",
        "pcm_s16le",
        "wmav2",
        "ac3",
    ] {
        if ffmpeg::decoder::find_by_name(name).is_none() {
            missing.push(name);
        }
    }
    report.line(format!("decoders missing: {}", list(&missing)));
    let mut missing = Vec::new();
    for name in [
        "libx264",
        "h264_mf",
        "libopenh264",
        "aac",
        "mjpeg",
        "mpeg4",
        "prores_ks",
        "png",
        "pcm_s16le",
    ] {
        if ffmpeg::encoder::find_by_name(name).is_none() {
            missing.push(name);
        }
    }
    report.line(format!("encoders missing: {}", list(&missing)));
    for name in ["d3d11va", "dxva2"] {
        report.line(format!("hardware decode {name}: {}", hardware_probe(name)));
    }
}

fn list(names: &[&str]) -> String {
    if names.is_empty() {
        "none".into()
    } else {
        names.join(", ")
    }
}

const NOT_ENOUGH: &str = "the catalogue has no packages";

pub fn selftest_effects(report: &mut Report) {
    report.head("self-test: effects and filters");
    let catalogue = Catalogue::builtin();
    let picture = synth::frame(160, 90, 3);
    let mut not_drawn = Vec::new();
    let (mut ok, mut dead) = (0, 0);
    for package in catalogue.packages() {
        let kind = package.kind();
        if matches!(
            kind,
            concat_effects::manifest::Kind::Transition | concat_effects::manifest::Kind::Audio
        ) {
            continue;
        }
        let id = package.manifest.effect.id.clone();
        if package.pass(&BTreeMap::new(), None).is_none() {
            continue;
        }
        if !concat_render::draws_on_cpu(&id) {
            not_drawn.push(id);
            continue;
        }
        report.line(format!("> effect {id}"));
        let mut settings: Vec<BTreeMap<String, f64>> = vec![BTreeMap::new()];
        for param in &package.manifest.params {
            for value in [param.min, param.max, (param.min + param.max) / 2.0] {
                settings.push(BTreeMap::from([(param.key.clone(), value)]));
            }
        }
        let mut most = 0.0f64;
        let mut broken_alpha = false;
        for set in &settings {
            let Some(pass) = package.pass(set, None) else {
                continue;
            };
            let mut frame = picture.clone();
            concat_render::run_effects(&mut frame, &[pass], 1.7, 0.3);
            most = most.max(mean_difference(&frame, &picture));
            broken_alpha |= frame.pixels().chunks_exact(4).any(|p| p[3] != 255);
        }
        let keys = [
            "concat.luma-key",
            "concat.chroma-key",
            "concat.remove-black",
            "concat.difference-matte",
        ]
        .contains(&id.as_str());
        if keys && broken_alpha {
            // A key's whole work is the opacity: that is it working.
            ok += 1;
            continue;
        }
        if ["concat.color-wheels", "concat.curves"].contains(&id.as_str()) {
            report.line(format!(
                "{id}: not judged, it is set by dragging, not by a slider"
            ));
            continue;
        }
        if broken_alpha {
            report.line(format!("PROBLEM {id}: it changes the picture's opacity"));
        }
        if most < 0.05 {
            dead += 1;
            report.line(format!("PROBLEM {id}: no setting changes the picture"));
        } else {
            ok += 1;
        }
    }
    report.line(format!(
        "drawn and changing the picture: {ok}; drawn but changing nothing: {dead}"
    ));
    report.line(format!(
        "not drawn on this PC, so not on the shelf ({}): {}",
        not_drawn.len(),
        if not_drawn.is_empty() {
            "none".into()
        } else {
            not_drawn.join(" ")
        }
    ));
    if ok + dead + not_drawn.len() == 0 {
        report.line(NOT_ENOUGH);
    }
}

pub fn selftest_transitions(report: &mut Report) {
    report.head("self-test: transitions");
    let catalogue = Catalogue::builtin();
    let from = synth::frame(160, 90, 1);
    let mut to = Frame::black(160, 90);
    to.fill([30, 80, 220, 255]);
    let mut compositor = CpuCompositor;
    let (mut fine, mut problems) = (0, 0);
    for package in catalogue.packages() {
        if package.kind() != concat_effects::manifest::Kind::Transition {
            continue;
        }
        let id = package.manifest.effect.id.clone();
        let mut shown = Vec::new();
        let mut shape = String::from("none");
        for progress in [0.0, 0.25, 0.5, 0.75, 1.0] {
            let Some(pass) = catalogue.transition_pass(&id, &BTreeMap::new(), progress) else {
                shown.push(None);
                continue;
            };
            shape = pass.xfade.clone().unwrap_or_else(|| "none".into());
            shown.push(compositor.combine(160, 90, 0.0, &from, &to, &pass));
        }
        let mut notes = Vec::new();
        match (&shown[0], &shown[4], &shown[2]) {
            (Some(start), Some(end), Some(mid)) => {
                if mean_difference(start, &from) > 12.0 {
                    notes.push("does not start on the outgoing picture");
                }
                if mean_difference(end, &to) > 12.0 {
                    notes.push("does not end on the incoming picture");
                }
                if mean_difference(mid, &from) < 1.0 || mean_difference(mid, &to) < 1.0 {
                    if mean_difference(mid, &from) < 1.0 && mean_difference(mid, &to) < 1.0 {
                        notes.push("shows nothing in the middle");
                    }
                }
            }
            _ => notes.push("the CPU declined it"),
        }
        if notes.is_empty() {
            fine += 1;
        } else {
            problems += 1;
            report.line(format!(
                "PROBLEM {id} (shape {shape}): {}",
                notes.join(", ")
            ));
        }
    }
    report.line(format!(
        "transitions fine: {fine}; with problems: {problems}"
    ));
}

pub fn selftest_audio(report: &mut Report) {
    report.head("self-test: audio effects");
    let catalogue = Catalogue::builtin();
    let (mut ok, mut bad) = (0, 0);
    for package in catalogue.packages() {
        if package.kind() != concat_effects::manifest::Kind::Audio {
            continue;
        }
        let id = package.manifest.effect.id.clone();
        let chain = catalogue.audio_chain(&[AppliedFilter::new(id.as_str())]);
        if chain.is_empty() {
            continue;
        }
        match concat_media::audio::validate_chain(&chain) {
            Ok(()) => ok += 1,
            Err(error) => {
                bad += 1;
                report.line(format!("PROBLEM {id}: {error}"));
            }
        }
    }
    report.line(format!(
        "audio effects that build: {ok}; that do not: {bad}"
    ));
}

fn a_clip() -> ClipId {
    let mut timeline = Timeline::new(8, 8, FrameRate::THIRTY);
    let track = timeline.add_track(Track::new("V1", TrackKind::Video));
    timeline
        .add_clip(
            track,
            Clip::new(MediaRef::new("a.mp4"), Rational::ZERO, Rational::ONE),
        )
        .expect("the track exists")
}

pub(crate) fn layer(frame: &Arc<Frame>) -> PlannedLayer {
    PlannedLayer::picture(a_clip(), Arc::clone(frame))
}

pub fn compositor(report: &mut Report) {
    report.head("speed: the CPU compositor, per frame (exact = blending in light; quick = the stored levels)");
    let big = Arc::new(synth::frame(1920, 1080, 0));
    let small = Arc::new(synth::frame(640, 360, 0));
    let mut half = synth::frame(1920, 1080, 5);
    for pixel in half.pixels_mut().chunks_exact_mut(4) {
        pixel[3] = 128;
    }
    let half = Arc::new(half);
    let sizes: &[(u32, u32)] = if report.quick {
        &[(480, 270), (960, 540)]
    } else {
        &[
            (480, 270),
            (640, 360),
            (960, 540),
            (1280, 720),
            (1920, 1080),
        ]
    };
    let budget = if report.quick { 120 } else { 250 };
    for &(w, h) in sizes {
        let cases: Vec<(&str, Vec<PlannedLayer>)> = vec![
            ("1080p clip", vec![layer(&big)]),
            ("360p scrub copy", vec![layer(&small)]),
            ("two clips stacked", vec![layer(&big), layer(&big)]),
            ("translucent overlay", vec![layer(&big), layer(&half)]),
            ("clip at 50% opacity", {
                let mut top = layer(&big);
                top.opacity = 0.5;
                vec![layer(&big), top]
            }),
            ("clip scaled and moved", {
                let mut one = layer(&big);
                one.transform.scale = 0.8;
                one.transform.offset_x = 0.1;
                vec![one]
            }),
            ("clip rotated", {
                let mut one = layer(&big);
                one.transform.rotation = 10.0;
                vec![one]
            }),
        ];
        for (name, layers) in cases {
            let plan = FramePlan {
                layers,
                ..FramePlan::empty(w, h)
            };
            for (how, quick) in [("exact", false), ("quick", true)] {
                concat_render::force_quick_draw(quick);
                report.step(&format!("compositor {name} at {w}x{h} {how}"), |report| {
                    let stat = measure(budget, || {
                        std::hint::black_box(CpuCompositor.render(&plan));
                    });
                    report.timing(&format!("{w}x{h} {name} [{how}]"), stat, "frame");
                    Ok(())
                });
            }
            concat_render::unforce_quick_draw();
        }
    }
}

fn baseline(frame: &Frame, budget: u64) -> Stat {
    measure(budget, || {
        std::hint::black_box(frame.clone());
    })
}

pub fn effect_speed(report: &mut Report) {
    report.head("speed: effects on the CPU, per frame (the copy of the picture taken off)");
    let catalogue = Catalogue::builtin();
    // The preview sizes, Eighth and Quarter: the heavier looks take seconds a
    // frame at full size, and their speed there follows from these.
    let sizes: &[(u32, u32)] = if report.quick {
        &[(240, 135)]
    } else {
        &[(240, 135), (480, 270)]
    };
    let budget = if report.quick { 40 } else { 100 };
    for &(w, h) in sizes {
        let picture = synth::frame(w, h, 2);
        let copy = baseline(&picture, 60).avg_ms;
        for package in catalogue.packages() {
            let id = package.manifest.effect.id.clone();
            let Some(pass) = package.pass(&BTreeMap::new(), None) else {
                continue;
            };
            if !concat_render::draws_on_cpu(&id) {
                continue;
            }
            report.step(&format!("effect speed {id} at {w}x{h}"), |report| {
                let stat = measure(budget, || {
                    let mut frame = picture.clone();
                    concat_render::run_effects(&mut frame, std::slice::from_ref(&pass), 1.0, 0.2);
                    std::hint::black_box(frame);
                });
                let net = Stat {
                    avg_ms: (stat.avg_ms - copy).max(0.0),
                    min_ms: (stat.min_ms - copy).max(0.0),
                    runs: stat.runs,
                };
                report.timing(&format!("{w}x{h} {id}"), net, "frame");
                Ok(())
            });
        }
    }
}

/// The costs this round's changes are about: the heavy looks and shader
/// transitions at preview size, whole and halved.
pub fn preview_tricks(report: &mut Report) {
    report.head("speed: heavy looks and transitions in preview, full size then halved");
    let catalogue = Catalogue::builtin();
    let (w, h) = (480, 270);
    let picture = synth::frame(w, h, 4);
    let other = synth::frame(w, h, 9);
    for name in ["soft-light", "film", "vhs", "neon", "dreamy"] {
        let Some(pass) = catalogue
            .get(&format!("concat.{name}"))
            .and_then(|package| package.pass(&BTreeMap::new(), None))
        else {
            continue;
        };
        for (how, halved) in [("full", false), ("halved", true)] {
            concat_render::force_quick_draw(halved);
            report.step(&format!("{name} {how}"), |report| {
                let stat = measure(150, || {
                    let mut frame = picture.clone();
                    concat_render::run_effects(&mut frame, std::slice::from_ref(&pass), 1.0, 0.2);
                    std::hint::black_box(frame);
                });
                report.timing(&format!("{w}x{h} concat.{name} [{how}]"), stat, "frame");
                Ok(())
            });
        }
    }
    for name in ["spin", "swirl", "cube", "ripple"] {
        let Some(pass) =
            catalogue.transition_pass(&format!("concat.{name}"), &BTreeMap::new(), 0.5)
        else {
            continue;
        };
        for (how, halved) in [("full", false), ("halved", true)] {
            concat_render::force_quick_draw(halved);
            report.step(&format!("{name} {how}"), |report| {
                let stat = measure(150, || {
                    std::hint::black_box(CpuCompositor.combine(w, h, 0.0, &picture, &other, &pass));
                });
                report.timing(&format!("{w}x{h} concat.{name} [{how}]"), stat, "frame");
                Ok(())
            });
        }
    }
    concat_render::unforce_quick_draw();
}

/// A frame of a busy project: clips and titles stacked, at the preview
/// sizes, which is what a heavy timeline asks for thirty times a second.
pub fn busy_frame(report: &mut Report) {
    report.head("speed: a busy frame, many layers stacked");
    let clip = Arc::new(synth::frame(640, 360, 1));
    let mut title = synth::frame(640, 360, 2);
    for (i, pixel) in title.pixels_mut().chunks_exact_mut(4).enumerate() {
        pixel[3] = if i % 7 == 0 { 255 } else { 0 };
    }
    let title = Arc::new(title);
    for (w, h) in [(240, 135), (480, 270)] {
        for count in [1usize, 4, 8, 12] {
            let layers: Vec<PlannedLayer> = (0..count)
                .map(|i| {
                    let mut one = layer(if i % 2 == 1 { &title } else { &clip });
                    if i % 3 == 2 {
                        one.transform.scale = 0.6;
                        one.opacity = 0.8;
                    }
                    one
                })
                .collect();
            let plan = FramePlan {
                layers,
                ..FramePlan::empty(w, h)
            };
            report.step(&format!("{count} layers at {w}x{h}"), |report| {
                let stat = measure(150, || {
                    std::hint::black_box(CpuCompositor.render(&plan));
                });
                report.timing(&format!("{w}x{h} {count} layers"), stat, "frame");
                Ok(())
            });
        }
    }
}

/// Several scrub copies read at once, a frame of each in turn, as a stack of
/// clips asks during a playback.
pub fn many_clips(report: &mut Report) {
    report.head("speed: reading several scrub copies at once");
    let path = report.work.join("copy360.mp4");
    report.step("writing a 360p clip", |_| {
        synth::video(&path, 640, 360, 90, &encode_options("veryfast")).map(|_| ())
    });
    if !path.exists() {
        return;
    }
    for count in [1usize, 2, 4, 8] {
        report.step(&format!("{count} clips at once"), |report| {
            let options = DecodeOptions::default().in_software();
            let mut decoders = Vec::new();
            for _ in 0..count {
                decoders.push(Decoder::open(&path, &options).map_err(|error| error.to_string())?);
            }
            let start = std::time::Instant::now();
            let mut frames = 0;
            'all: loop {
                for decoder in &mut decoders {
                    if decoder
                        .next_frame()
                        .map_err(|error| error.to_string())?
                        .is_none()
                    {
                        break 'all;
                    }
                }
                frames += 1;
            }
            let each = start.elapsed().as_secs_f64() * 1000.0 / f64::from(frames.max(1));
            report.line(format!(
                "{count} clips at once: {each:.1} ms to read one frame of every one"
            ));
            Ok(())
        });
    }
}

/// The whole path of a preview frame, as a playback asks for it: read the
/// scrub copy, composite it, with a title, an effect or a transition. The
/// figure to hold against the 33 ms a 30 fps playback allows.
pub fn preview_pipeline(report: &mut Report) {
    report.head("speed: the whole preview path, per frame");
    let path = report.work.join("copy360.mp4");
    if !path.exists() {
        report.line("skipped: no 360p clip");
        return;
    }
    let catalogue = Catalogue::builtin();
    let pass = |name: &str| {
        catalogue
            .get(&format!("concat.{name}"))
            .and_then(|package| package.pass(&BTreeMap::new(), None))
    };
    let swirl = catalogue.transition_pass("concat.swirl", &BTreeMap::new(), 0.5);
    let mut title = synth::frame(640, 360, 2);
    for (i, pixel) in title.pixels_mut().chunks_exact_mut(4).enumerate() {
        pixel[3] = if i % 7 == 0 { 255 } else { 0 };
    }
    let title = Arc::new(title);
    for (w, h) in [(240, 135), (480, 270)] {
        for (label, effect, titled, transition) in [
            ("clip", None, false, false),
            ("clip and title", None, true, false),
            ("clip, title, vignette", Some("vignette"), true, false),
            ("clip, title, soft-light", Some("soft-light"), true, false),
            ("two clips in a swirl", None, false, true),
        ] {
            report.step(&format!("{label} at {w}x{h}"), |report| {
                let options = DecodeOptions::default().in_software();
                let mut decoder =
                    Decoder::open(&path, &options).map_err(|error| error.to_string())?;
                let effect = effect.and_then(pass);
                let mut frames = 0u32;
                let start = std::time::Instant::now();
                while frames < 60 {
                    let Some(picture) = decoder.next_frame().map_err(|error| error.to_string())?
                    else {
                        break;
                    };
                    let picture = Arc::new(picture);
                    let mut video = layer(&picture);
                    if let Some(effect) = &effect {
                        video.effects = vec![effect.clone()];
                    }
                    let mut layers = vec![video];
                    if titled {
                        layers.push(layer(&title));
                    }
                    let plan = FramePlan {
                        layers,
                        ..FramePlan::empty(w, h)
                    };
                    let drawn = CpuCompositor.render(&plan);
                    if transition && let Some(swirl) = &swirl {
                        std::hint::black_box(
                            CpuCompositor.combine(w, h, 0.0, &drawn, &drawn, swirl),
                        );
                    }
                    std::hint::black_box(drawn);
                    frames += 1;
                }
                let each = start.elapsed().as_secs_f64() * 1000.0 / f64::from(frames.max(1));
                report.line(format!(
                    "{w}x{h} {label}: {each:.1} ms a frame ({:.0} fps)",
                    1000.0 / each.max(0.001)
                ));
                Ok(())
            });
        }
    }
}

/// A clip's row of thumbnails: a seek and a frame for each, on long-GOP
/// footage and on a scrub copy.
pub fn thumbnails(report: &mut Report) {
    report.head("speed: making a clip's thumbnail strip (20 pictures)");
    for (label, name, seconds) in [
        ("original 720p, keyframes far apart", "a720.mp4", 10.0),
        ("360p scrub copy", "copy360.mp4", 3.0),
    ] {
        let path = report.work.join(name);
        if !path.exists() {
            continue;
        }
        report.step(label, |report| {
            let options = DecodeOptions::default().in_software();
            let start = std::time::Instant::now();
            let mut decoder = Decoder::open(&path, &options).map_err(|error| error.to_string())?;
            for i in 0..20u32 {
                let at = seconds * (f64::from(i) + 0.5) / 20.0;
                let target = Rational::approximate(at).ok_or("a time")?;
                decoder.seek(target).map_err(|error| error.to_string())?;
                decoder.next_frame().map_err(|error| error.to_string())?;
            }
            report.line(format!(
                "20 thumbnails from the {label}: {:.1} s",
                start.elapsed().as_secs_f64()
            ));
            Ok(())
        });
    }
}

pub fn transition_speed(report: &mut Report) {
    report.head("speed: transitions on the CPU, per frame");
    let catalogue = Catalogue::builtin();
    let sizes: &[(u32, u32)] = if report.quick {
        &[(480, 270)]
    } else {
        &[(480, 270), (1280, 720)]
    };
    for &(w, h) in sizes {
        let from = synth::frame(w, h, 1);
        let to = synth::frame(w, h, 9);
        for package in catalogue.packages() {
            if package.kind() != concat_effects::manifest::Kind::Transition {
                continue;
            }
            let id = package.manifest.effect.id.clone();
            let Some(pass) = catalogue.transition_pass(&id, &BTreeMap::new(), 0.5) else {
                continue;
            };
            report.step(&format!("transition speed {id} at {w}x{h}"), |report| {
                let stat = measure(80, || {
                    std::hint::black_box(CpuCompositor.combine(w, h, 0.0, &from, &to, &pass));
                });
                report.timing(&format!("{w}x{h} {id}"), stat, "frame");
                Ok(())
            });
        }
    }
}

fn encode_options(preset: &str) -> EncodeOptions {
    EncodeOptions {
        codec: VideoCodec::H264,
        preset: preset.into(),
        ..EncodeOptions::default()
    }
}

fn read_all(path: &Path, options: &DecodeOptions) -> Result<(u32, f64, String), String> {
    let start = std::time::Instant::now();
    let mut decoder = Decoder::open(path, options).map_err(|error| error.to_string())?;
    let how = match decoder.hardware() {
        Some(device) => format!("hardware ({})", device.label()),
        None => "software".to_owned(),
    };
    let how = format!("{} {how}", decoder.codec_name());
    let mut frames = 0;
    while decoder
        .next_frame()
        .map_err(|error| error.to_string())?
        .is_some()
    {
        frames += 1;
    }
    Ok((frames, start.elapsed().as_secs_f64(), how))
}

pub fn media(report: &mut Report) {
    report.head("speed: video encode and decode, made-up footage");
    let quick = report.quick;
    // Always 300 at 720p: x264 puts a keyframe every 250, as OBS does, and
    // the seeks need a second one to walk back to.
    let (frames_720, frames_1080) = if quick { (300, 45) } else { (300, 90) };
    let p720 = report.work.join("a720.mp4");
    let p1080 = report.work.join("a1080.mp4");
    let p1080_average = report.work.join("a1080_average.mp4");
    // x264 runs "superfast" whatever preset is asked for; what an export
    // chooses is how its quality is steered.
    let constant = EncodeOptions {
        crf: 16,
        ..encode_options("veryfast")
    };
    let average = EncodeOptions {
        rate_mode: concat_media::RateMode::Average,
        bitrate_kbps: 8000,
        ..encode_options("veryfast")
    };
    for (label, path, w, h, frames, options) in [
        (
            "encode 1280x720 x264 CRF 18",
            &p720,
            1280,
            720,
            frames_720,
            encode_options("veryfast"),
        ),
        (
            "encode 1920x1080 x264 CRF 16 (exports with no bitrate typed)",
            &p1080,
            1920,
            1080,
            frames_1080,
            constant,
        ),
        (
            "encode 1920x1080 x264 at 8 Mbps (exports with a typed bitrate)",
            &p1080_average,
            1920,
            1080,
            frames_1080,
            average,
        ),
    ] {
        report.step(label, |report| {
            let seconds = synth::video(path, w, h, frames, &options)?;
            let size = std::fs::metadata(path).map_or(0, |meta| meta.len());
            report.line(format!(
                "{label}: {:.1} fps, {:.1} s for {frames} frames, file {:.1} MB",
                f64::from(frames) / seconds,
                seconds,
                size as f64 / 1e6
            ));
            Ok(())
        });
    }
    if !p1080.exists() {
        return;
    }
    let software = DecodeOptions::default().in_software();
    let mut software_fps = 0.0;
    for (label, options) in [
        ("decode 1080p, software", software.clone()),
        (
            "decode 1080p, software, deblocking skipped (how scrub copies are made)",
            software.clone().roughly(),
        ),
        (
            "decode 1080p, software, converted exactly (how exports read)",
            software.clone().exactly(),
        ),
    ] {
        report.step(label, |report| {
            let (frames, seconds, how) = read_all(&p1080, &options)?;
            let fps = f64::from(frames) / seconds;
            if label == "decode 1080p, software" {
                software_fps = fps;
            }
            report.line(format!("{label}: {fps:.1} fps [{how}]"));
            if label.contains("deblocking") {
                report.line(format!(
                    "  so a 15 minute 30 fps video gets its scrub copies in about {:.0} minutes",
                    27_000.0 / fps / 60.0
                ));
            }
            Ok(())
        });
    }
    // The hardware runs: the app keeps 8-bit H.264 on the CPU unless told,
    // so tell it, for these only.
    // SAFETY: the benchmark runs alone in its process, before anything else
    // reads the environment.
    unsafe { std::env::set_var("CONCAT_HW_H264", "1") };
    concat_media::set_hardware_decode(true);
    let mut hardware_fps = 0.0;
    let mut hardware_active = false;
    report.step("decode 1080p, on the video chip", |report| {
        let (frames, seconds, how) = read_all(&p1080, &DecodeOptions::default())?;
        hardware_fps = f64::from(frames) / seconds;
        hardware_active = how.contains("hardware");
        report.line(format!(
            "decode 1080p, on the video chip: {hardware_fps:.1} fps [{how}]"
        ));
        Ok(())
    });
    let mut seeks = [f64::MAX; 2];
    if p720.exists() {
        for (slot, (label, options, chip)) in [
            ("software", DecodeOptions::default().in_software(), false),
            ("on the video chip", DecodeOptions::default(), true),
        ]
        .into_iter()
        .enumerate()
        {
            report.step(&format!("seeks in a 720p clip, {label}"), |report| {
                let _ = chip;
                let mut decoder =
                    Decoder::open(&p720, &options).map_err(|error| error.to_string())?;
                let total = f64::from(frames_720) / 30.0;
                let mut times = Vec::new();
                for step in 0..10u32 {
                    let at = total * (f64::from((step * 7) % 10) + 0.5) / 10.0;
                    let target = Rational::approximate(at).ok_or("a time")?;
                    let start = std::time::Instant::now();
                    decoder.seek(target).map_err(|error| error.to_string())?;
                    decoder.next_frame().map_err(|error| error.to_string())?;
                    times.push(start.elapsed().as_secs_f64() * 1000.0);
                }
                let avg = times.iter().sum::<f64>() / times.len() as f64;
                let worst = times.iter().copied().fold(0.0, f64::max);
                seeks[slot] = avg;
                report.line(format!(
                    "seek then one frame, {label}: average {avg:.0} ms, worst {worst:.0} ms (keyframes 250 frames apart)"
                ));
                Ok(())
            });
        }
    }
    // SAFETY: as above.
    unsafe { std::env::remove_var("CONCAT_HW_H264") };
    // The verdict the app reads: the chip only if it really decoded, kept up
    // with the CPU, and seeks were not much worse.
    let chip_wins = hardware_active
        && hardware_fps >= software_fps * 0.9
        && (seeks[1] == f64::MAX || seeks[0] == f64::MAX || seeks[1] <= seeks[0] * 1.5);
    report.line(format!(
        "video chip decoding for 8-bit H.264 is switched {} for this PC (chip {hardware_fps:.0} fps vs CPU {software_fps:.0} fps)",
        if chip_wins { "ON" } else { "OFF" }
    ));
    if let Some(path) = report.hw_choice.clone() {
        let _ = std::fs::write(&path, if chip_wins { "on" } else { "off" });
        report.line(format!(
            "written to {}; the app reads it when it starts",
            path.display()
        ));
    }
}

fn export_request(path: &Path, clips: Vec<ExportClip>) -> ExportRequest {
    ExportRequest {
        canvas: [0, 0, 0, 255],
        output: path.to_string_lossy().into_owned(),
        width: 1280,
        height: 720,
        rate_num: 30,
        rate_den: 1,
        crf: 23,
        preset: "veryfast".into(),
        codec: VideoCodec::H264,
        ten_bit: false,
        rate_mode: concat_media::RateMode::Vbr,
        bitrate_kbps: 0,
        color_range: concat_media::ColorRange::Limited,
        color_space: concat_export::ColorSpace::default(),
        hdr: false,
        effect_time_offset: 0.0,
        clips,
        resume: None,
    }
}

pub fn export(report: &mut Report) {
    report.head("export: the whole path, 720p30, 5 seconds");
    let source = report.work.join("a720.mp4");
    if !source.exists() {
        report.line("skipped: there is no video to export from (the encode failed above)");
        return;
    }
    let wav = report.work.join("tone.wav");
    let png = report.work.join("title.png");
    if let Err(error) = synth::wav(&wav, 6).and_then(|()| synth::png(&png, 256)) {
        report.line(format!("FAILED making the test sound and picture: {error}"));
        return;
    }
    let footage = |start: f64, source_start: f64, effects: bool| {
        let mut clip = ExportClip {
            path: source.to_string_lossy().into_owned(),
            source_start,
            media_width: Some(1280),
            media_height: Some(720),
            has_audio: Some(false),
            ..ExportClip::blank(ClipKind::Video, start, 2.5, 0)
        };
        if effects {
            clip.effects = ["concat.vignette", "concat.warm", "concat.sharpen"]
                .iter()
                .map(|id| AppliedFilter::new(*id))
                .collect();
        }
        clip
    };
    let title = ExportClip {
        path: png.to_string_lossy().into_owned(),
        media_width: Some(256),
        media_height: Some(256),
        ..ExportClip::blank(ClipKind::Image, 0.5, 3.0, 1)
    };
    let sound = ExportClip {
        path: wav.to_string_lossy().into_owned(),
        ..ExportClip::blank(ClipKind::Audio, 0.0, 5.0, 2)
    };
    let cut = ExportClip {
        transition: Some(TransitionSpec {
            kind: "concat.push".into(),
            duration: 1.0,
            params: BTreeMap::new(),
        }),
        ..ExportClip::blank(ClipKind::Transition, 2.0, 1.0, 3)
    };
    let runs: [(&str, Vec<ExportClip>); 3] = [
        (
            "plain: two clips",
            vec![footage(0.0, 0.0, false), footage(2.5, 3.0, false)],
        ),
        (
            "effects, a PNG title and sound",
            vec![
                footage(0.0, 0.0, true),
                footage(2.5, 3.0, true),
                title,
                sound,
            ],
        ),
        (
            "a transition over the cut",
            vec![footage(0.0, 0.0, false), footage(2.5, 3.0, false), cut],
        ),
    ];
    for (label, clips) in runs {
        let target = report.work.join("out.mp4");
        report.step(&format!("export {label}"), |report| {
            let request = export_request(&target, clips);
            let cancel = AtomicBool::new(false);
            let mut progress = |_: i64, _: i64, _: &'static str| {};
            let reporter = Reporter {
                progress: &mut progress,
                cancel: &cancel,
            };
            let start = std::time::Instant::now();
            let written = concat_export::render_on(&request, None, reporter)
                .map_err(|error| error.to_string())?;
            let seconds = start.elapsed().as_secs_f64();
            let info = concat_media::probe(&written).map_err(|error| error.to_string())?;
            report.line(format!(
                "export {label}: {:.1} fps ({:.2}x real time), took {seconds:.1} s, video {}, sound {}",
                150.0 / seconds,
                5.0 / seconds,
                if info.video.is_some() { "yes" } else { "MISSING" },
                if info.audio.is_some() { "yes" } else { "no" },
            ));
            let _ = std::fs::remove_file(&target);
            Ok(())
        });
    }
}

pub fn disk(report: &mut Report) {
    report.head("disk: where projects and scrub copies are written");
    let path = report.work.join("disk.bin");
    let size_mb = if report.quick { 32 } else { 96 };
    report.step("disk write and read", |report| {
        let chunk = vec![0x5au8; 1 << 20];
        let start = std::time::Instant::now();
        {
            use std::io::Write;
            let mut file = std::fs::File::create(&path).map_err(|error| error.to_string())?;
            for _ in 0..size_mb {
                file.write_all(&chunk).map_err(|error| error.to_string())?;
            }
            file.sync_all().map_err(|error| error.to_string())?;
        }
        let write = f64::from(size_mb) / start.elapsed().as_secs_f64();
        let start = std::time::Instant::now();
        let read = std::fs::read(&path).map_err(|error| error.to_string())?.len();
        let read = read as f64 / 1e6 / start.elapsed().as_secs_f64();
        report.line(format!(
            "write {write:.0} MB/s; read {read:.0} MB/s (a read just after a write may come from memory)"
        ));
        Ok(())
    });
}
