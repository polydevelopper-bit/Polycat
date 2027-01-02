// SPDX-License-Identifier: AGPL-3.0-or-later

//! TinyASR: the captions model that ships with the app, and the ones for
//! other languages that Settings downloads.
//!
//! A small Zipformer recogniser in plain Rust (patches/tinyasr): no ONNX
//! Runtime, no ggml. The shipped model's files sit in `models/tinyasr`
//! beside the program, put there by the Windows build. It brings its own
//! voice detector, so a run needs nothing of whisper's. The downloaded ones
//! live in `<app data>/tinyasr-models` and use the same detector.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use concat_core::Halt;
use concat_host::AppDirs;
use tinyasr::{Models, Transcription};

use crate::DownloadProgress;
use crate::words::{Recogniser, Word};

/// The shipped model's id in Settings and in a request.
pub const ID: &str = "tinyasr";

/// Sound fed between two looks at Cancel: five seconds at 16 kHz.
const CHUNK: usize = 5 * 16_000;

/// Sound each language is tried on at a time when the run asks for none.
const PROBE: usize = 30 * 16_000;

/// TinyASR's own repository, at the commit the shipped model is taken from
/// (.github/workflows/win81.yml), so the digests below stay true.
const UPSTREAM: &str = "https://raw.githubusercontent.com/dkaraush/tinyasr/c2e03f26442ab2e4b9e14c3919a85eede2f86d84/models";

/// The voice detector's file, its gzipped digest and size. Downloaded only
/// where the app did not ship it.
const VAD: (&str, &str, u64) = (
    "silero_vad.onnx",
    "4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13",
    1_936_861,
);

/// A model downloaded from Settings.
pub struct Variant {
    /// Its id in Settings and in a request.
    pub id: &'static str,
    /// Its name in the list.
    pub label: &'static str,
    /// One line under the name.
    pub blurb: &'static str,
    /// The model's file name; it is fetched gzipped, as `<file>.gz`.
    file: &'static str,
    /// The sha256 of the gzipped file.
    sha256: &'static str,
    /// The size of the download.
    pub download_bytes: u64,
}

/// The downloadable models.
pub const VARIANTS: [Variant; 2] = [
    Variant {
        id: "tinyasr-ar",
        label: "TinyASR Arabic",
        blurb: "Arabic captions: light, punctuated, every word timed. Downloaded once, then works offline.",
        file: "ar.tzf",
        sha256: "5fe1ead077de58c3ad899b9ca8f25bf64797872ca8f8a380d41a8ed927e8cbb4",
        download_bytes: 31_288_207,
    },
    Variant {
        id: "tinyasr-fr-de",
        label: "TinyASR French + German",
        blurb: "French and German captions: light, punctuated, every word timed. Auto-detect hears which is spoken.",
        file: "fr-de.tzf",
        sha256: "bad824503ae2250abab9004e36e863746e540209e01200a2294314e185a6b226",
        download_bytes: 32_274_593,
    },
];

/// The downloadable model `id`, if it is one.
pub fn variant(id: &str) -> Option<&'static Variant> {
    VARIANTS.iter().find(|variant| variant.id == id)
}

/// Whether `id` is a TinyASR model, shipped or downloaded.
pub fn is_ours(id: &str) -> bool {
    id == ID || variant(id).is_some()
}

/// Where the files are: `TINYASR_DIR` when set, else `models/tinyasr`
/// beside the program.
fn folder() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("TINYASR_DIR") {
        return Some(PathBuf::from(dir));
    }
    let exe = std::env::current_exe().ok()?;
    Some(exe.parent()?.join("models").join("tinyasr"))
}

/// Where downloaded models go.
fn downloads(dirs: &AppDirs) -> PathBuf {
    dirs.data.join("tinyasr-models")
}

/// The voice detector: the shipped one, else one a download brought.
fn detector(dirs: &AppDirs) -> Option<PathBuf> {
    folder()
        .map(|folder| folder.join(VAD.0))
        .filter(|path| path.is_file())
        .or_else(|| Some(downloads(dirs).join(VAD.0)).filter(|path| path.is_file()))
}

/// A downloaded model's file and the voice detector, when both are there.
pub fn variant_files(dirs: &AppDirs, variant: &Variant) -> Option<(PathBuf, PathBuf)> {
    let model = downloads(dirs).join(variant.file);
    model.is_file().then_some(())?;
    Some((model, detector(dirs)?))
}

/// What a downloaded model is called as a file and where it comes from, for
/// a person who fetches it in a browser instead.
pub fn sources(variant: &Variant) -> (String, Vec<String>) {
    let file = format!("{}.gz", variant.file);
    let url = format!("{UPSTREAM}/{file}");
    (file, vec![url])
}

/// Downloads a model, and the voice detector where there is none, checks
/// each against its digest and unpacks it.
pub fn download(
    dirs: &AppDirs,
    variant: &Variant,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(DownloadProgress),
) -> Result<(), Halt> {
    let folder = downloads(dirs);
    std::fs::create_dir_all(&folder)
        .map_err(|error| format!("could not create {}: {error}", folder.display()))?;
    if detector(dirs).is_none() {
        fetch_unpacked(&folder, VAD.0, VAD.1, VAD.2, variant.id, cancel, progress)?;
    }
    let (received, total) = fetch_unpacked(
        &folder,
        variant.file,
        variant.sha256,
        variant.download_bytes,
        variant.id,
        cancel,
        progress,
    )?;
    progress(DownloadProgress {
        id: variant.id.to_owned(),
        received,
        total,
        unpacking: false,
        done: true,
    });
    Ok(())
}

/// `<name>.gz` from upstream into `folder/name`, unless it is there.
fn fetch_unpacked(
    folder: &Path,
    name: &str,
    sha256: &str,
    estimate: u64,
    id: &str,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(DownloadProgress),
) -> Result<(u64, u64), Halt> {
    let destination = folder.join(name);
    if destination.is_file() {
        return Ok((estimate, estimate));
    }
    let gz = format!("{name}.gz");
    let partial = folder.join(format!("{gz}.part"));
    let (received, total) = concat_host::models::fetch_direct(
        &gz,
        &format!("{UPSTREAM}/{gz}"),
        &partial,
        estimate,
        sha256,
        cancel,
        &mut |received, total| {
            progress(DownloadProgress {
                id: id.to_owned(),
                received,
                total,
                unpacking: false,
                done: false,
            })
        },
    )?;
    progress(DownloadProgress {
        id: id.to_owned(),
        received,
        total,
        unpacking: true,
        done: false,
    });
    unpack(&partial, &destination)?;
    let _ = std::fs::remove_file(&partial);
    Ok((received, total))
}

/// Unpacks a gzip file, through a part file so a half-written model is
/// never taken for one.
fn unpack(from: &Path, to: &Path) -> Result<(), String> {
    let failed = |error: std::io::Error| format!("could not unpack {}: {error}", to.display());
    let source = std::fs::File::open(from).map_err(failed)?;
    let mut packed = flate2::read::GzDecoder::new(std::io::BufReader::new(source));
    let part = to.with_extension("part");
    let mut out = std::fs::File::create(&part).map_err(failed)?;
    std::io::copy(&mut packed, &mut out).map_err(failed)?;
    out.sync_all().map_err(failed)?;
    drop(out);
    std::fs::rename(&part, to).map_err(failed)
}

/// Removes a downloaded model. The voice detector stays for the others.
pub fn delete(dirs: &AppDirs, variant: &Variant) -> Result<(), String> {
    let file = downloads(dirs).join(variant.file);
    std::fs::remove_file(&file)
        .map_err(|error| format!("could not remove {}: {error}", file.display()))
}

/// The recogniser and the voice detector, when both are there. With more
/// than one `.tzf` in the folder, the first by name is used.
pub fn files() -> Option<(PathBuf, PathBuf)> {
    let folder = folder()?;
    let vad = folder.join("silero_vad.onnx");
    let mut models: Vec<PathBuf> = std::fs::read_dir(&folder)
        .ok()?
        .filter_map(|entry| Some(entry.ok()?.path()))
        .filter(|path| path.extension().is_some_and(|ext| ext == "tzf"))
        .collect();
    models.sort();
    let model = models.into_iter().next()?;
    vad.is_file().then_some((model, vad))
}

/// Whether the model's files are there to load.
pub fn installed() -> bool {
    files().is_some()
}

/// The size of the files on disk, for the Settings row.
pub fn bytes() -> u64 {
    files().map_or(0, |(model, vad)| {
        [model, vad]
            .iter()
            .filter_map(|path| std::fs::metadata(path).ok())
            .map(|meta| meta.len())
            .sum()
    })
}

/// A loaded model.
pub struct TinyAsr {
    models: Models,
    /// What an error calls it.
    name: &'static str,
}

impl TinyAsr {
    /// Loads the model `id`, shipped or downloaded, running its heavy steps
    /// on `threads` threads.
    pub fn open(dirs: &AppDirs, id: &str, threads: usize) -> Result<TinyAsr, String> {
        let (name, (model, vad)) = match variant(id) {
            Some(variant) => (
                variant.label,
                variant_files(dirs, variant).ok_or_else(|| {
                    format!(
                        "{} is not downloaded - see Settings > Transcriber",
                        variant.label
                    )
                })?,
            ),
            None => (
                "TinyASR's built-in model",
                files().ok_or(
                    "TinyASR's files are missing: models/tinyasr beside the program should hold a .tzf model and silero_vad.onnx",
                )?,
            ),
        };
        let mut models = Models::load_file(&model, &vad)
            .map_err(|error| format!("could not load {name}: {error}"))?;
        models.set_threads(threads.max(1));
        Ok(TinyAsr { models, name })
    }

    /// Which of `languages` the sound is in. The model writes nothing for a
    /// language it is not listening for, so each is tried on a stretch at a
    /// time until one has clearly heard more; with none clearly ahead, the
    /// one that heard most, the first on a tie.
    fn detect(
        &self,
        pcm16k: &[f32],
        languages: &[&str],
        cancel: &AtomicBool,
    ) -> Result<String, Halt> {
        let mut heard = vec![0usize; languages.len()];
        for stretch in pcm16k.chunks(PROBE) {
            for (count, language) in heard.iter_mut().zip(languages) {
                if cancel.load(Ordering::Relaxed) {
                    return Err(Halt::Cancelled);
                }
                let mut run = Transcription::new(&self.models, language, tinyasr::DEFAULT_BEAM)?;
                run.push(stretch);
                run.finish();
                *count += run.map(|piece| piece.len()).sum::<usize>();
            }
            let mut ranked = heard.clone();
            ranked.sort_unstable_by(|a, b| b.cmp(a));
            if ranked[0] >= 3 && ranked[0] >= 2 * ranked.get(1).copied().unwrap_or(0) {
                break;
            }
        }
        let most = heard.iter().copied().max().unwrap_or(0);
        let at = heard.iter().position(|count| *count == most).unwrap_or(0);
        Ok(languages[at].to_owned())
    }
}

/// Adds what the model heard to `words`. A piece written without a space
/// before it (Khmer syllables, Chinese characters) joins the word before.
fn push_words(words: &mut Vec<Word>, heard: Vec<tinyasr::Word>) {
    for word in heard {
        match words.last_mut() {
            Some(last) if word.join => {
                last.text.push_str(&word.text);
                last.end = f64::from(word.end);
            }
            _ => words.push(Word {
                start: f64::from(word.start),
                end: f64::from(word.end),
                text: word.text,
                confidence: 1.0,
                keyword: false,
            }),
        }
    }
}

impl Recogniser for TinyAsr {
    fn recognise(
        &mut self,
        pcm16k: &[f32],
        language: Option<&str>,
        cancel: &AtomicBool,
        progress: &mut dyn FnMut(f64),
    ) -> Result<Vec<Word>, Halt> {
        // The model hears one language at a time and does not tell which is
        // spoken: with none asked for, it is told English where it has it,
        // and otherwise the sound is tried in each of its languages. Dialect
        // codes ("ar-DZ") are not languages to choose between.
        let all: Vec<String> = self.models.langs().iter().map(|&l| l.to_owned()).collect();
        let main: Vec<&str> = all
            .iter()
            .map(String::as_str)
            .filter(|code| !code.contains('-'))
            .collect();
        let language = match language {
            Some(code) => code.to_owned(),
            None if main.contains(&"en") => "en".to_owned(),
            None if main.len() > 1 => self.detect(pcm16k, &main, cancel)?,
            None => main
                .first()
                .map(|code| (*code).to_owned())
                .unwrap_or_default(),
        };
        if !all.iter().any(|l| *l == language) {
            return Err(format!(
                "{} hears {} - choose another model for this language in Settings > Transcriber",
                self.name,
                main.join(", ")
            )
            .into());
        }
        let mut run = Transcription::new(&self.models, &language, tinyasr::DEFAULT_BEAM)?;
        let mut words = Vec::new();
        for chunk in pcm16k.chunks(CHUNK) {
            if cancel.load(Ordering::Relaxed) {
                return Err(Halt::Cancelled);
            }
            run.push(chunk);
            for piece in run.by_ref() {
                push_words(&mut words, piece);
            }
            progress(f64::from(run.position()));
        }
        run.finish();
        while let Some(piece) = run.next() {
            if cancel.load(Ordering::Relaxed) {
                return Err(Halt::Cancelled);
            }
            push_words(&mut words, piece);
            progress(f64::from(run.position()));
        }
        Ok(words)
    }
}
