// SPDX-License-Identifier: AGPL-3.0-or-later

//! Tests of how the whole program uses the PC: threads, memory, what is
//! kept between frames, the video chip, AV1, where an export's time goes,
//! loading media, and the built-in captions model. Measurements only.

use std::collections::BTreeMap;
use std::ffi::CString;
use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

use concat_core::frame::Frame;
use concat_core::time::{FrameRate, Rational};
use concat_effects::Catalogue;
use concat_media::{
    AudioDecoder, AudioOptions, DecodeOptions, Decoder, EncodeOptions, Encoder, FrameSink,
    FrameSource, SampleFormat, SeekableSource, VideoCodec,
};
use concat_render::{Compositor, CpuCompositor, FramePlan};
use ffmpeg_the_third::ffi;

use crate::measure::measure;
use crate::sections::layer;
use crate::{Report, synth};

fn text(error: impl std::fmt::Display) -> String {
    error.to_string()
}

fn ms(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1000.0
}

/// How many worker threads suit this CPU, and what each choice costs the
/// thread that draws the window.
pub fn scheduling(report: &mut Report) {
    report.head("threads: compositing on 1-4 workers while a window thread wants 4 ms every 16 ms");
    let source = std::sync::Arc::new(synth::frame(1280, 720, 0));
    for workers in 1..=4u32 {
        report.step(&format!("{workers} workers"), |report| {
            let done = AtomicU32::new(0);
            let budget = Duration::from_millis(1500);
            let began = Instant::now();
            let (mut late_total, mut late_most, mut wakes) = (0.0f64, 0.0f64, 0u32);
            std::thread::scope(|scope| {
                for _ in 0..workers {
                    scope.spawn(|| {
                        let mut over = layer(&source);
                        over.transform.scale = 0.6;
                        over.opacity = 0.5;
                        let plan = FramePlan {
                            layers: vec![layer(&source), over],
                            ..FramePlan::empty(960, 540)
                        };
                        while began.elapsed() < budget {
                            std::hint::black_box(CpuCompositor.render(&plan));
                            done.fetch_add(1, Ordering::Relaxed);
                        }
                    });
                }
                while began.elapsed() < budget {
                    let asleep = Instant::now();
                    std::thread::sleep(Duration::from_millis(12));
                    let woke = Instant::now();
                    while woke.elapsed() < Duration::from_millis(4) {
                        std::hint::spin_loop();
                    }
                    let late = (ms(asleep) - 16.0).max(0.0);
                    late_total += late;
                    late_most = late_most.max(late);
                    wakes += 1;
                }
            });
            report.line(format!(
                "{workers} worker(s): {:.1} frames a second in all; the window thread ran {:.1} ms late on average, {late_most:.0} ms at worst",
                f64::from(done.load(Ordering::Relaxed)) / began.elapsed().as_secs_f64(),
                late_total / f64::from(wakes.max(1)),
            ));
            Ok(())
        });
    }
}

pub fn memory(report: &mut Report) {
    report.head("memory: a new 1080p buffer for every frame, or one kept");
    let source = synth::frame(1920, 1080, 0).into_pixels();
    let fresh = measure(300, || {
        let mut buffer = vec![0u8; source.len()];
        buffer.copy_from_slice(&source);
        std::hint::black_box(buffer);
    });
    report.timing("copy into a new buffer each time", fresh, "frame");
    let mut kept = vec![0u8; source.len()];
    let reused = measure(300, || {
        kept.copy_from_slice(&source);
        std::hint::black_box(&kept);
    });
    report.timing("copy into the same buffer", reused, "frame");
    let frame = synth::frame(1920, 1080, 0);
    let recycled = measure(300, || {
        std::hint::black_box(frame.clone());
    });
    report.timing(
        "copy a frame as the engine does now, its buffer recycled",
        recycled,
        "frame",
    );
    report.line(format!(
        "CANDIDATE buffer reuse: saves {:.2} ms for every 1080p copy that now allocates",
        fresh.avg_ms - reused.avg_ms
    ));
}

/// What keeping a finished or decoded frame would save.
pub fn frame_cache(report: &mut Report) {
    report.head("preview cache: making a frame again, against keeping it");
    let picture = synth::frame(480, 270, 3);
    let pass = Catalogue::builtin()
        .get("concat.soft-light")
        .and_then(|package| package.pass(&BTreeMap::new(), None));
    if let Some(pass) = pass {
        report.step("effect cache", |report| {
            concat_render::force_quick_draw(true);
            let again = measure(300, || {
                let mut frame = picture.clone();
                concat_render::run_effects(&mut frame, std::slice::from_ref(&pass), 1.0, 0.2);
                std::hint::black_box(frame);
            });
            concat_render::unforce_quick_draw();
            let kept = measure(100, || {
                std::hint::black_box(picture.clone());
            });
            report.line(format!(
                "soft-light frame at 480x270: {:.1} ms to make, {:.2} ms to copy from a cache (holds only while clip, time and settings are unchanged)",
                again.avg_ms, kept.avg_ms
            ));
            Ok(())
        });
    }
    let path = report.work.join("copy360.mp4");
    if !path.exists() {
        report.line("decode cache skipped: no 360p clip");
        return;
    }
    report.step("decode cache", |report| {
        let mut decoder =
            Decoder::open(&path, &DecodeOptions::default().in_software()).map_err(text)?;
        let mut kept = None;
        let again = measure(800, || {
            // One step back from where the playhead was: a seek and a walk.
            if decoder.seek(Rational::new(3, 2)).is_ok() {
                kept = decoder.next_frame().ok().flatten();
            }
        });
        let kept = kept.ok_or("no frame after the seek")?;
        let copy = measure(100, || {
            std::hint::black_box(kept.clone());
        });
        report.line(format!(
            "a step back in the scrub copy: {:.1} ms to seek and decode, {:.2} ms from a cache",
            again.avg_ms, copy.avg_ms
        ));
        Ok(())
    });
}

/// The pixel format the device's frames come in, chosen when FFmpeg asks.
unsafe extern "C" fn pick(
    context: *mut ffi::AVCodecContext,
    offered: *const ffi::AVPixelFormat,
) -> ffi::AVPixelFormat {
    // SAFETY: `opaque` holds the wanted format; the list ends in NONE.
    unsafe {
        let wanted = (*context).opaque as usize as i32;
        let mut at = offered;
        while *at != ffi::AVPixelFormat::NONE {
            if (*at).0 as i32 == wanted {
                return *at;
            }
            at = at.add(1);
        }
        *offered
    }
}

/// Decodes `path` on one kind of video-chip device, timing the decode and
/// the copy back to memory apart. Returns `(frames, decode s, copy s)`.
fn chip(path: &Path, kind: ffi::AVHWDeviceType) -> Result<(u32, f64, f64), String> {
    let name = CString::new(path.to_string_lossy().as_bytes()).map_err(text)?;
    // SAFETY: plain FFmpeg decoding. Every pointer is checked before use and
    // everything allocated is freed below, whichever way the work ends.
    unsafe {
        let mut input = std::ptr::null_mut();
        let mut context = std::ptr::null_mut();
        let mut device = std::ptr::null_mut();
        let mut packet = ffi::av_packet_alloc();
        let mut frame = ffi::av_frame_alloc();
        let mut memory = ffi::av_frame_alloc();
        let result = (|| {
            if ffi::avformat_open_input(
                &mut input,
                name.as_ptr(),
                std::ptr::null(),
                std::ptr::null_mut(),
            ) < 0
                || ffi::avformat_find_stream_info(input, std::ptr::null_mut()) < 0
            {
                return Err("could not open the clip".to_owned());
            }
            let stream = ffi::av_find_best_stream(
                input,
                ffi::AVMediaType::VIDEO,
                -1,
                -1,
                std::ptr::null_mut(),
                0,
            );
            if stream < 0 {
                return Err("no video stream".to_owned());
            }
            let parameters = (**(*input).streams.add(stream as usize)).codecpar;
            let codec = ffi::avcodec_find_decoder((*parameters).codec_id);
            if codec.is_null() {
                return Err("no decoder".to_owned());
            }
            let mut format = None;
            for index in 0.. {
                let config = ffi::avcodec_get_hw_config(codec, index);
                if config.is_null() {
                    break;
                }
                if (*config).device_type == kind && (*config).methods & 1 != 0 {
                    format = Some((*config).pix_fmt);
                    break;
                }
            }
            let format = format.ok_or("this decoder has no such device")?;
            if ffi::av_hwdevice_ctx_create(
                &mut device,
                kind,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
            ) < 0
            {
                return Err("the device did not open".to_owned());
            }
            context = ffi::avcodec_alloc_context3(codec);
            if context.is_null() || ffi::avcodec_parameters_to_context(context, parameters) < 0 {
                return Err("no decoder context".to_owned());
            }
            (*context).hw_device_ctx = ffi::av_buffer_ref(device);
            (*context).opaque = format.0 as usize as *mut _;
            (*context).get_format = Some(pick);
            if ffi::avcodec_open2(context, codec, std::ptr::null_mut()) < 0 {
                return Err("the decoder did not open".to_owned());
            }
            let (mut frames, mut copying) = (0u32, Duration::ZERO);
            let began = Instant::now();
            let mut ended = false;
            while !ended {
                if ffi::av_read_frame(input, packet) < 0 {
                    ended = true;
                    ffi::avcodec_send_packet(context, std::ptr::null());
                } else {
                    if (*packet).stream_index == stream {
                        ffi::avcodec_send_packet(context, packet);
                    }
                    ffi::av_packet_unref(packet);
                }
                while ffi::avcodec_receive_frame(context, frame) >= 0 {
                    if (*frame).format != format.0 as i32 {
                        return Err("the chip refused this video and the CPU decoded it".to_owned());
                    }
                    let copy = Instant::now();
                    ffi::av_frame_unref(memory);
                    if ffi::av_hwframe_transfer_data(memory, frame, 0) < 0 {
                        return Err("a frame could not be copied back".to_owned());
                    }
                    copying += copy.elapsed();
                    frames += 1;
                    ffi::av_frame_unref(frame);
                }
            }
            let copying = copying.as_secs_f64();
            Ok((frames, began.elapsed().as_secs_f64() - copying, copying))
        })();
        ffi::av_frame_free(&mut memory);
        ffi::av_frame_free(&mut frame);
        ffi::av_packet_free(&mut packet);
        ffi::avcodec_free_context(&mut context);
        ffi::av_buffer_unref(&mut device);
        ffi::avformat_close_input(&mut input);
        result
    }
}

pub fn video_chip(report: &mut Report) {
    report.head("video chip: D3D11VA and DXVA2 apart, decode and copy back, 1080p H.264");
    let path = report.work.join("a1080.mp4");
    if !path.exists() {
        report.line("skipped: no 1080p clip");
        return;
    }
    for (label, kind) in [
        ("D3D11VA", ffi::AVHWDeviceType::D3D11VA),
        ("DXVA2", ffi::AVHWDeviceType::DXVA2),
    ] {
        match chip(&path, kind) {
            Ok((frames, decode, copy)) if frames > 0 => report.line(format!(
                "{label}: {:.1} fps with the copy; decode {:.1} ms and copy {:.1} ms a frame",
                f64::from(frames) / (decode + copy),
                decode * 1000.0 / f64::from(frames),
                copy * 1000.0 / f64::from(frames),
            )),
            Ok(_) => report.line(format!("{label}: no frame came out")),
            Err(error) => report.line(format!("{label}: not measured - {error}")),
        }
    }
    report.line("Compare with `decode 1080p, software` above: that is the CPU on the same clip.");
}

pub fn av1(report: &mut Report) {
    report.head("AV1: software decode, 1920x1080, 60 frames");
    report.step("av1", |report| {
        let path = report.work.join("av1.mp4");
        std::fs::write(&path, include_bytes!("../clips/av1-1080p.mp4")).map_err(text)?;
        let start = Instant::now();
        let mut decoder = Decoder::open(&path, &DecodeOptions::default().in_software())
            .map_err(|error| format!("no AV1 decoder in this build? {error}"))?;
        let mut frames = 0u32;
        while decoder
            .next_frame()
            .map_err(|error| format!("no AV1 decoder in this build? {error}"))?
            .is_some()
        {
            frames += 1;
        }
        if frames == 0 {
            return Err("no AV1 decoder in this build: not one frame came out".into());
        }
        report.line(format!(
            "AV1 1080p: {:.1} fps ({})",
            f64::from(frames) / start.elapsed().as_secs_f64(),
            decoder.codec_name()
        ));
        Ok(())
    });
}

/// The heavy looks at the size and the sampling an export draws them.
pub fn export_looks(report: &mut Report) {
    report.head("heavy looks as an export draws them: 1920x1080, exact");
    report.step("looks", |report| {
        let catalogue = Catalogue::builtin();
        let _exporting = concat_render::exporting();
        let source = synth::frame(1920, 1080, 3);
        for name in ["soft-light", "dreamy", "vivid"] {
            let Some(pass) = catalogue
                .get(&format!("concat.{name}"))
                .and_then(|package| package.pass(&BTreeMap::new(), None))
            else {
                continue;
            };
            let mut frame = source.clone();
            let t = Instant::now();
            concat_render::run_effects(&mut frame, std::slice::from_ref(&pass), 1.0, 0.2);
            report.line(format!("  {name}: {:.0} ms a frame", ms(t)));
        }
        Ok(())
    });
}

/// Each stage of an export on its own, on the same 90 frames, so the slow
/// one is known.
pub fn export_stages(report: &mut Report) {
    report.head("export, stage by stage: 90 frames of 720p");
    let source = report.work.join("a720.mp4");
    if !source.exists() {
        report.line("skipped: no 720p clip");
        return;
    }
    report.step("stages", |report| {
        let catalogue = Catalogue::builtin();
        let passes: Vec<_> = ["vignette", "warm", "sharpen"]
            .iter()
            .filter_map(|name| catalogue.get(&format!("concat.{name}")))
            .filter_map(|package| package.pass(&BTreeMap::new(), None))
            .collect();
        let mut decoder =
            Decoder::open(&source, &DecodeOptions::default().in_software()).map_err(text)?;
        let out = report.work.join("stages.mp4");
        let options = EncodeOptions {
            codec: VideoCodec::H264,
            preset: "veryfast".into(),
            ..EncodeOptions::default()
        };
        let mut encoder =
            Encoder::create(&out, 1280, 720, FrameRate::THIRTY, &options).map_err(text)?;
        let [mut decode, mut composite, mut effects, mut encode] = [0.0f64; 4];
        let mut frames = 0u32;
        while frames < 90 {
            let t = Instant::now();
            let Some(picture) = decoder.next_frame().map_err(text)? else {
                break;
            };
            decode += ms(t);
            let t = Instant::now();
            let plan = FramePlan {
                layers: vec![layer(&std::sync::Arc::new(picture))],
                ..FramePlan::empty(1280, 720)
            };
            let mut drawn: Frame = CpuCompositor.render(&plan);
            composite += ms(t);
            let t = Instant::now();
            concat_render::run_effects(&mut drawn, &passes, 1.0, f64::from(frames) as f32 / 30.0);
            effects += ms(t);
            let t = Instant::now();
            encoder.write_frame(&drawn).map_err(text)?;
            encode += ms(t);
            frames += 1;
        }
        if frames == 0 {
            return Err("no frames decoded".into());
        }
        let t = Instant::now();
        encoder.finish().map_err(text)?;
        encode += ms(t);
        let bytes = std::fs::read(&out).map_err(text)?;
        let t = Instant::now();
        let copy = report.work.join("stages.copy");
        std::fs::write(&copy, &bytes)
            .and_then(|()| std::fs::File::options().write(true).open(&copy)?.sync_all())
            .map_err(text)?;
        let disk = ms(t);
        let all = decode + composite + effects + encode + disk;
        for (stage, took) in [
            ("decode", decode),
            ("composite", composite),
            ("effects (vignette, warm, sharpen)", effects),
            ("encode", encode),
            ("write to disk", disk),
        ] {
            report.line(format!(
                "{stage:36} {:7.1} ms a frame, {:4.1}% of the time",
                took / f64::from(frames),
                took * 100.0 / all
            ));
        }
        Ok(())
    });
}

/// The work a project asks for each media file as it opens.
pub fn loading(report: &mut Report) {
    report.head("loading media: what a project asks of each file as it opens");
    let video = report.work.join("a1080.mp4");
    if video.exists() {
        report.step("probe and first frame", |report| {
            let probe = measure(500, || {
                std::hint::black_box(concat_media::probe(&video).ok());
            });
            report.timing("probe one video", probe, "file");
            let first = measure(800, || {
                if let Ok(mut decoder) =
                    Decoder::open(&video, &DecodeOptions::default().in_software())
                {
                    std::hint::black_box(decoder.next_frame().ok());
                }
            });
            report.timing("open one 1080p video and decode a frame", first, "file");
            Ok(())
        });
    }
    let wav = report.work.join("loading.wav");
    report.step("read sound", |report| {
        synth::wav(&wav, 60)?;
        let start = Instant::now();
        let options = AudioOptions {
            format: SampleFormat::F32,
            ..AudioOptions::default()
        };
        let samples = AudioDecoder::open(&wav, &options)
            .and_then(|mut decoder| decoder.collect_f32())
            .map_err(text)?;
        std::hint::black_box(samples);
        report.line(format!(
            "reading one minute of sound whole: {:.0} ms",
            ms(start)
        ));
        Ok(())
    });
    report
        .line("The app's own log now times each step of opening a project: `project: open steps`.");
}

/// The built-in captions model on a real voice.
pub fn captions(report: &mut Report) {
    report.head("auto captions: TinyASR, the built-in model");
    let folder = std::env::var_os("TINYASR_DIR")
        .map(std::path::PathBuf::from)
        .or_else(|| {
            let exe = std::env::current_exe().ok()?;
            Some(exe.parent()?.join("models").join("tinyasr"))
        });
    let found = folder.and_then(|folder| {
        let vad = folder.join("silero_vad.onnx");
        let model = std::fs::read_dir(&folder)
            .ok()?
            .filter_map(|entry| Some(entry.ok()?.path()))
            .find(|path| path.extension().is_some_and(|ext| ext == "tzf"))?;
        vad.is_file().then_some((model, vad))
    });
    let Some((model, vad)) = found else {
        report.line("skipped: no models/tinyasr folder beside the program");
        return;
    };
    report.step("tinyasr", |report| {
        let voice = report.work.join("voice.flac");
        std::fs::write(
            &voice,
            include_bytes!("../../concat-speech/voices/mark-f-smith.flac"),
        )
        .map_err(text)?;
        let options = AudioOptions {
            rate: 16_000,
            channels: 1,
            format: SampleFormat::F32,
            ..AudioOptions::default()
        };
        let pcm = AudioDecoder::open(&voice, &options)
            .and_then(|mut decoder| decoder.collect_f32())
            .map_err(text)?;
        let seconds = pcm.len() as f64 / 16_000.0;
        let start = Instant::now();
        let mut models = tinyasr::Models::load_file(&model, &vad)?;
        report.line(format!("loading the model: {:.0} ms", ms(start)));
        for threads in [1, 2] {
            models.set_threads(threads);
            let start = Instant::now();
            let mut run = tinyasr::Transcription::new(&models, "en", tinyasr::DEFAULT_BEAM)?;
            run.push(&pcm);
            run.finish();
            let words: usize = run.map(|piece| piece.len()).sum();
            let took = start.elapsed().as_secs_f64();
            report.line(format!(
                "TinyASR, {threads} thread(s): {seconds:.1} s of speech in {took:.1} s ({:.1}x real time), {words} words",
                seconds / took
            ));
        }
        report.line("To compare with Whisper: caption the same clip with each and read the times in the log.");
        Ok(())
    });
}
