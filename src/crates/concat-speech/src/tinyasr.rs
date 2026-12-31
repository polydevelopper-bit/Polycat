// SPDX-License-Identifier: AGPL-3.0-or-later

//! TinyASR, the captions model that ships with the app.
//!
//! A small Zipformer recogniser in plain Rust (patches/tinyasr): no ONNX
//! Runtime, no ggml, no download. Its files sit in `models/tinyasr` beside
//! the program, put there by the Windows build. It brings its own voice
//! detector, so a run needs nothing of whisper's.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};

use concat_core::Halt;
use tinyasr::{Models, Transcription};

use crate::words::{Recogniser, Word};

/// The model's id in Settings and in a request.
pub const ID: &str = "tinyasr";

/// Sound fed between two looks at Cancel: five seconds at 16 kHz.
const CHUNK: usize = 5 * 16_000;

/// Where the files are: `TINYASR_DIR` when set, else `models/tinyasr`
/// beside the program.
fn folder() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("TINYASR_DIR") {
        return Some(PathBuf::from(dir));
    }
    let exe = std::env::current_exe().ok()?;
    Some(exe.parent()?.join("models").join("tinyasr"))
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
}

impl TinyAsr {
    /// Loads the model, running its heavy steps on `threads` threads.
    pub fn open(threads: usize) -> Result<TinyAsr, String> {
        let (model, vad) = files().ok_or(
            "TinyASR's files are missing: models/tinyasr beside the program should hold a .tzf model and silero_vad.onnx",
        )?;
        let mut models = Models::load_file(&model, &vad)
            .map_err(|error| format!("could not load TinyASR: {error}"))?;
        models.set_threads(threads.max(1));
        Ok(TinyAsr { models })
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
        // spoken: with none asked for, it is told English where it has it.
        let heard: Vec<String> = self.models.langs().iter().map(|&l| l.to_owned()).collect();
        let language = match language {
            Some(code) => code.to_owned(),
            None if heard.iter().any(|l| l == "en") => "en".to_owned(),
            None => heard.first().cloned().unwrap_or_default(),
        };
        if !heard.iter().any(|l| *l == language) {
            return Err(format!(
                "TinyASR's built-in model hears {} - choose another model for this language in Settings > Transcriber",
                heard.join(", ")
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
