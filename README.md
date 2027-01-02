# Polycat

A personal video editor for one low-end PC: a fork of [Concat](https://github.com/jub0t/Concat) 0.2.14 (Rust + Slint), rebuilt to run on **Windows 8.1** and tuned for speed over preview quality. Repo: <https://github.com/polydevelopper-bit/Polycat>.

**Read this file first.** It is the handover: goal, constraints, what was changed and why, what is verified, and what is open. Last updated: 2 January 2027.

---

## 1. Goal

1. Editing must feel fast: responsive timeline, smooth preview and playback. **Preview quality may be sacrificed**; export quality must stay good.
2. Run on the exact PC below, which upstream Concat cannot (it needs Windows 10, Direct3D 12 and AVX).
3. Used for YouTube montage and devlogs. **Next phase: the owner's own features** to speed up montage work.

### Target hardware

| Part | Value | Consequence |
|---|---|---|
| CPU | Intel Pentium G860, 3.0 GHz, 2 threads (Sandy Bridge) | SSE4.2 only. **No AVX, AVX2, FMA, BMI2, AES** |
| GPU | Intel HD Graphics, OpenGL 3.1 (driver 9.17.10.4229) | **No Direct3D 12, no Vulkan.** Video compositing is CPU only; OpenGL draws the window |
| RAM | 4 GB (3.89 usable), often only 0.9–2.4 GB free | Memory pressure causes freezes |
| Disk | 25–90 MB/s write | Slow |
| OS | Windows 8.1 build 9600 | No Windows 10 APIs |

Upgrading hardware is not an option.

### Owner's working rules (follow these)

- A CI build takes about an hour. **Batch many fixes and features into each build.**
- **Before every build, add new measurements to the benchmark** so each build returns new data.
- **Never compile or build in the assistant's sandbox** (owner, 1 January 2027: it takes far too long). Parse-check with `rustfmt --edition 2024` only; GitHub Actions compiles and builds. Say what that leaves untested.
- Use the logs and benchmark reports to decide what to optimize.
- **Never remove essential editor features** (thumbnails, waveforms) to gain speed.
- Changes are applied from the browser (GitHub "Upload files"), so deliver changed files as a zip that keeps repo paths.
- Say plainly what was tested and what was not.

---

## 2. Hard constraints for any change

- Rust target `x86_64-win7-windows-msvc`, `-C target-cpu=x86-64-v2 -Z tune-cpu=sandybridge`. Never use `target-cpu=sandybridge` (it enables AVX) or `westmere` (AES).
- Toolchain 1.95.0 (`src/rust-toolchain.toml`), with `RUSTC_BOOTSTRAP=1` and `-Z build-std=std,panic_abort`.
- No import of `d3d12.dll`, `bcryptprimitives.dll` (`ProcessPrng`), `SetThreadDescription` or other Windows 10 calls. CI checks this with `scripts/ci/check-win81.py`.
- Build features: `--no-default-features --features legacy` on the `concat` crate. `legacy` means FemtoVG (OpenGL) renderer, no Skia, no shared wgpu device. `modern` is upstream's path.
- **Logging:** only targets starting with `concat` print at Info. Do **not** pass `target: "x"` to `log::info!`; the line is silently dropped. Write `log::info!("topic: message")`.
- Internal names stay `concat` (crate names, module paths, `CONCAT_GPU`, data folder `%LOCALAPPDATA%\app.concat.editor`). Only user-visible strings were renamed to Polycat. Do not rename internals casually.

---

## 3. Build and release

`.github/workflows/win81.yml` ("Windows 8.1 build"), on `windows-2022`:

1. Builds x264, zlib and FFmpeg `n8.1.3` from source with MSVC, `_WIN32_WINNT=0x0602`, D3D11VA and DXVA2 on. zlib is required (PNG titles). Official FFmpeg builds need Windows 10.
2. Downloads ONNX Runtime 1.28.0. whisper.cpp with CPU variants, Vulkan off.
3. Builds with profile `app` (fat LTO).
4. Checks imports, then starts the exe under Intel SDE `-nhm` (no AVX).
5. Zips `Polycat-win81-x64`.

`publish.yml` publishes an existing build as a release.

**Browser-only loop:** upload changed files to `main` → Actions → Windows 8.1 build → **Run workflow** on `main` (tag builds cannot share caches; "Re-run jobs" rebuilds the *old* commit) → download artifact → run `polycat.exe`. The log's first lines show the commit built.

---

## 4. Code map (what differs from upstream)

Paths are under `src/crates/`.

### Engine: `concat-render`
| File | Role |
|---|---|
| `src/reference.rs` | CPU compositor. Added: CPU effects and treatments, opaque-copy shortcut, faster exact encoding, transition shapes/fallbacks |
| `src/reference/fast.rs` | **Quick path** (on for win7, exports included): integer bilinear scaling, and blending **in light** through a per-opacity table, within 2 levels of the exact path. Rotated, masked or transitioning layers use the exact path |
| `src/shaders/blur.rs` | `soften` / `halation` worked out once per picture (14 looks). Exact in exports; previews read whole pixels only |
| `src/kernels.rs` | Hand-written CPU effects (LUT-baked colour, blur, vignette, glitch and others). Faster than the translated shaders for the same names |
| `src/shaders/mod.rs`, `rt.rs` | Runs **every** package shader on the CPU: all effects, filters and transitions. Colour-only shaders are auto-detected and baked to a LUT. In preview (≤480 px) heavy shaders run at half size, never in an export. `concat.clock-wipe` is hand-written (same picture) |
| `src/shaders/gen.rs` | **Generated, about 25k lines. Do not edit or read it.** One exception, by script: the `blur::gather` early returns in the `soften` and `halation` functions, which `generate.rs` now also writes |
| `src/shaders/generate.rs` | Translator (naga IR → Rust). After changing any `concat-effects/packages/*`: `cargo test -p concat-render translate_shaders -- --ignored`. If `gen.rs` does not compile, replace it with an empty stub first |

### Other crates
| File | Change |
|---|---|
| `concat-effects/src/catalogue.rs` | Upstream bug fixed: transitions now carry their `xfade` shape to the CPU |
| `concat-media/src/hardware.rs` | 8-bit H.264 may use the video chip; `hw-h264.txt` next to the exe (`on`/`off`, written by the benchmark) decides |
| `concat-media/src/encode.rs` | x264 first on win7, always preset `superfast`. H.264 is 8-bit only. `create_like` writes the footage's own colour tags |
| `concat-media/src/decode.rs` (`exact`) | Exports convert to RGB with full chroma and accurate rounding |
| `concat-speech/src/tinyasr.rs` | Built-in TinyASR (en es it pt) and downloads for Arabic and French+German |
| `concat-media/src/decode.rs` | `rough` option (skip deblocking) for scrub copies |
| `concat-export/src/lib.rs` | Exports fall back to the CPU on win7 with no GPU; clearer error text |
| `concat-host/src/proxy.rs` | Scrub copies: long side 640, one thread, lowest priority |
| `concat-host/src/preview.rs` | Profiler: a `monitor:` log line every few seconds (fps, read ms, draw ms) |
| `concat-host/src/titles.rs` | Title painting uses cores − 1 |
| `concat-host/src/record.rs`, `playback.rs` | Windows 8.1 default audio device fix; buffer under/overrun no longer kills voiceover or restarts audio |
| `concat-bench/` | **New crate:** benchmark and self-test |

### App: `concat`
| File | Change |
|---|---|
| `src/platform.rs` | FemtoVG; requests OpenGL 2.1; **native Windows title bar** (`NATIVE_FRAME`: a frameless window made clicks land about 30 px off on 8.1) |
| `src/lib.rs` | Software-drawing relaunch only if OpenGL fails (no sticky fallback); benchmark button; starts `ui_watch` |
| `src/ui_watch.rs` | Logs `window: late …` when the UI loop stalls |
| `src/benchmark.rs`, `launch.rs`, `main.rs` | `polycat.exe --benchmark <report>`; Settings > Version button runs it in a child process |
| `src/panes/monitor.rs` | Preview tiers Full/Half/Quarter/**Eighth**, default Quarter. Scrub copies used only at Quarter and Eighth, and their frames count as final there |
| `src/panes/settings.rs` | "Check for updates" only opens the GitHub page |
| `ui/timeline/lanes.slint` | Clips held in one `cache-rendering-hint` layer (the key playback fix); Camtasia-style dark clips; full thumbnail strip; waveforms; volume line on hover/selection; transitions drawn over the cut on the row below |
| `ui/timeline/tray.slint` | Toolbar: add, undo, redo, cut, copy, paste, split, **Fit**, zoom slider, **Snap**, ⋯ (everything else) |
| `ui/timeline/track-header.slint` | Row size, mute and ⋯ are faint; eye and lock prominent |
| `ui/icons.slint`, `ui/util.slint` | `cut`/`paste` glyphs; `H:MM:SS;FF` ruler format |

---

## 5. History

| Step | Problem | Fix |
|---|---|---|
| 1 | `d3d12.dll is missing`; Rust and FFmpeg needed Windows 10 | `legacy` feature, win7 target, FFmpeg from source |
| 2 | No audio on 8.1 | Open the listed speaker device, not cpal's virtual default |
| 3 | Export: "Decoder not found" on title PNG | Build zlib into FFmpeg |
| 4 | Effects invisible; export refused | CPU kernels, later all shaders translated |
| 5 | Transitions were all plain dissolves | Catalogue `xfade` bug fixed |
| 6 | Owner removed Hub/login UI, renamed to Polycat, disabled auto-update | (owner's own edits) |
| 7 | Silent crash with OpenGL | Request OpenGL 2.1, relaunch in software on failure (owner's fix) |
| 8 | Clicks offset by the title bar height | Native window frame |
| 9 | Slow preview | Quarter/Eighth, 360p scrub copies, quick compositor path |
| 10 | Exports would fail with GPU drawing on (CPU fallback needed a flag) | Fallback always on win7 |
| 11 | Profiler lines never appeared | Custom log targets were filtered out |
| 12 | Playback stuck near 20 fps: whole timeline redrawn every frame | Cached clip layer → about 30 fps |
| 13 | Voiceover stopped instantly | Ignore audio xrun errors |
| 14 | 80 effects hidden | Shader translation; all back |
| 15 | Timeline too busy | Camtasia-style redesign |
| 16 | A "light timeline" removed thumbnails and waveforms | Restored; light mode retired |
| 17 | Effects/transitions missing while playing | Removed the rule that skipped layers without a scrub copy |

Lessons: a "lite" mode that hides features was rejected. An integer GPU path with read-back was slower than a CPU path (owner tested). Custom fast `pow`/`exp` was slower than the built-in one and was reverted.

---

## 6. Measured on the target PC

- Playback at Eighth, 22-track project: **29.5–30 fps** after the cache fix.
- A frame with 12 stacked layers: about 4 ms at 240×135. Drawing plain layers is no longer the bottleneck.
- Heavy film-style looks (soft-light, neon, film, VHS): about 65–70 ms at 480×270 even halved. Seconds per frame when exporting 1080p.
- 1080p H.264 decode: CPU about 69–87 fps; video chip about 45 fps (but seeks about 2× faster). Chip is **off**.
- Export 720p: about 40 fps plain, 13–17 fps with effects, title and sound.
- Scrub copies: about 5 minutes per 15 minutes of footage.
- Heaviest real project: 53 tracks, 404 clips, 42 s.

---

## 7. Status

**Latest delivery, not yet built by CI:** `Polycat-delivery-2027-01-02.zip`. It is applied if `src/crates/concat-render/src/shaders/blur.rs` exists.

*Export (owner: quality is never traded for speed)*
- The poor colours and quality had three causes: the file was 10-bit H.264 (High 10, which many players cannot show), x264 ran `ultrafast`, and the fast YUV→RGB conversion darkened everything by about a level.
- Now 8-bit only, `superfast`, CRF 16 when no bitrate is typed (a typed bitrate is honoured), exact conversion, and the footage's colour matrix is kept (the owner's footage is BT.601).
- Measured on the owner's `original.mp4` through the real export code: luma 55.8 dB against 48.9 dB for the file the owner sent, slightly smaller. Encoding takes about twice as long as `ultrafast`. The size shown before exporting is now a rough estimate.

*Captions*: TinyASR Arabic and French+German download in Settings > Transcriber (pinned upstream commit, SHA-256 checked). "Auto-detect" on French+German tries both on the first 30 s.

*Bugs*
- **Black monitor until restart:** a frame asked for before a project closed was dropped, and `busy` stayed set. Flags are now cleared on open and close, and a frame out for 10 s is given up.
- **Play stops after a few seconds:** the playhead follows the audio device's clock, and the log shows it standing still. Why the device stopped is not known. The clock now goes on by itself after 1.5 s and the stream is rebuilt (`audio: the clock stopped while playing` in the log).
- The log's "1415 skipped" were seeks, not dropped frames. Counted as `jumps` now. Real Quarter playback in that log was 22–29 fps.

*Speed*
- Two-pass blur (trial: 12–14×, same picture; the trial was a stand-in, so measure again).
- Clock wipe (trial 35×; this one gives the shader's picture).
- SSSE3 for the whole-frame mix in crossfades and partial effects. The trial's other loops have no counterpart in the engine (video blending and colour are table lookups).
- 1080p buffers recycled. Paused monitor frames kept (16–64 MB by free memory, 30 s).
- Zoomed filmstrips read the scrub copy.
- Project open: saved thumbnails and strips are read on workers, not the window thread; `media art asked` logs its parts when over 100 ms. The cause of the freeze is not proven.
- Not done: integer rotation (some pixels differ by 255), quarter-size looks (visibly different), a lower thread cap, Direct3D 11.

**What was tested.** Compiled and tested on Linux before the owner stopped sandbox compiling: `concat-media` (175 pass; 8 fail the same way unchanged code does there), `concat-render` (148 pass, before the blur, clock wipe, mix and buffer changes), `concat-export` (58 pass; 1 expects the CPU to be unable to draw an effect it now draws), TinyASR download and transcription end to end. **Never compiled:** the whole `concat` app crate, the benchmark, and everything under *Bugs* and *Speed* except the quick path. Tests added with those have not run (CI only builds).

**Waiting on owner:** CI result (paste the errors if it fails), then a benchmark report and a log with one export.

**Open issues**
- Transition tracks leave an empty thin row (the engine keeps transitions on their own track).
- Camtasia spec not done: green/red range handles and range delete, track names, drag above the top track to make one (unchecked). Spec: follow behaviour, use own icons and colours.
- Effect/filter thumbnails on the shelf are blank (no GPU to draw them).
- AI features (cutout, enhance, voices) untested. Windows 7 unsupported.
- `LICENSE` and `THIRD_PARTY_NOTICES.md` were missing from the 30 December repo zip; restore them (AGPL).
- Some log text still says effects are left out of previews; it is out of date.

**Next**
1. Read the new report: heavy looks at export size, exact decode and encode cost.
2. Direct3D 11 for heavy looks only if they are still too slow (trial: 21–69× on a stand-in).
3. Features (tracking, better captions, 3D screen tilt, ...).

---

## 8. Diagnostics

- **Logs and reports:** `%LOCALAPPDATA%\app.concat.editor\logs` (Settings > About > folder icon). Set Settings > General > Log level to Everything.
- **Benchmark:** Settings > Version > Run benchmark (about 10 minutes, close other programs and projects). It self-tests effects, transitions, audio effects, codecs and export, and times compositing, effects, decode, seeks, stacked layers, the whole preview path, thumbnails and disk, then tries candidate optimisations (Direct3D 11 with copy back, two-pass blur, quarter-size looks, SSE4.1, threads, memory, caches, D3D11VA/DXVA2, AV1, export stages, TinyASR).
- **Log lines to read:** `project: open steps`, `monitor:` (preview fps, read vs draw), `window: late` (UI stalls), `held the window's thread`, `held a frame worker`, the `playback` summary (shown/skipped/jumps), `media art asked in`, `audio: the clock stopped`, `monitor: a frame asked for never came back`.
- **Variables:** `CONCAT_GPU=software` (draw window on CPU) or `gpu`; `CONCAT_HW_H264=1|0`. About > Renderer should read `OpenGL (FemtoVG)`.

## 9. Testing without the target PC

The full `concat` app crate is too large to compile on a small machine, so app-side Rust is often first compiled by CI. Still verifiable locally:

- `cargo test -p concat-render` (compositor, effects, translated shaders)
- `cargo test -p concat-bench --test run -- --ignored` (needs FFmpeg 8 development libraries; on non-win7 hosts x264 is not selected for H.264)
- UI syntax: a tiny crate whose `build.rs` runs `slint_build` on `src/crates/concat/ui/app.slint` with a large thread stack
- `rustfmt --edition 2024`

## 10. Licence and credit

Based on Concat by Jareer Abdullah and Concat contributors, **AGPL-3.0-or-later** (see `LICENSE`, `THIRD_PARTY_NOTICES.md`, `TRADEMARK.md`). Keep upstream copyright headers. The bundled FFmpeg includes x264, so binaries are GPL: keep the source public when sharing builds.
