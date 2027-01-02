// SPDX-License-Identifier: AGPL-3.0-or-later

//! The benchmark and self-test.
//!
//! It makes its own footage, so it needs nothing from the person running
//! it, times the engine's hot paths at four sizes, and checks that every
//! effect, transition, audio effect and codec the app offers works. The
//! report is plain text, written a line at a time so that a crash still
//! leaves everything up to it, with the step that was running last.

mod candidates;
mod gpu;
mod measure;
mod sections;
mod synth;
mod system;

use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

pub use measure::memory;

/// What to run and where.
pub struct Options {
    /// A folder the benchmark may fill with scratch files. Emptied after.
    pub work_dir: PathBuf,
    /// Where the report is written, a line at a time.
    pub report: PathBuf,
    /// Lines about the machine and the app that only the app knows, put at
    /// the top of the report.
    pub header: String,
    /// Fewer sizes and shorter timings, for a quick look.
    pub quick: bool,
    /// Where to write `on` or `off`: whether decoding 8-bit H.264 on the
    /// video chip beat the CPU here. The app reads it as it starts.
    pub hw_choice: Option<PathBuf>,
}

/// The report as it is written: to a file, to the progress callback, and
/// kept as text.
pub struct Report {
    file: Option<std::fs::File>,
    text: String,
    progress: Box<dyn FnMut(&str)>,
    pub(crate) quick: bool,
    pub(crate) work: PathBuf,
    pub(crate) hw_choice: Option<PathBuf>,
}

impl Report {
    /// One line of the report.
    pub fn line(&mut self, line: impl AsRef<str>) {
        let line = line.as_ref();
        self.text.push_str(line);
        self.text.push('\n');
        if let Some(file) = &mut self.file {
            let _ = writeln!(file, "{line}");
            let _ = file.flush();
        }
    }

    /// A section's heading, and the progress line the window shows.
    pub fn head(&mut self, title: &str) {
        self.line("");
        self.line(format!("=== {title}"));
        (self.progress)(title);
    }

    /// Runs one step. The report says it is starting before it does, so a
    /// crash leaves the name of what crashed as the last line; and says why
    /// when it fails, so one failure does not stop the rest.
    pub fn step<T>(
        &mut self,
        name: &str,
        run: impl FnOnce(&mut Report) -> Result<T, String>,
    ) -> Option<T> {
        self.line(format!("> {name}"));
        match run(self) {
            Ok(value) => Some(value),
            Err(error) => {
                self.line(format!("FAILED {name}: {error}"));
                None
            }
        }
    }

    /// A timed result: `label: 12.3 ms/frame (81 fps), best 11.0 ms, n=20`.
    pub fn timing(&mut self, label: &str, stat: measure::Stat, per: &str) {
        self.line(format!(
            "{label}: {:.2} ms/{per} ({:.1}/s), best {:.2} ms, n={}",
            stat.avg_ms,
            1000.0 / stat.avg_ms.max(1e-6),
            stat.min_ms,
            stat.runs
        ));
    }
}

/// Runs everything and returns the report. `progress` is told each
/// section as it starts.
pub fn run(options: &Options, progress: Box<dyn FnMut(&str)>) -> String {
    let started = Instant::now();
    let _ = std::fs::create_dir_all(&options.work_dir);
    if let Some(parent) = options.report.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let mut report = Report {
        file: std::fs::File::create(&options.report).ok(),
        text: String::new(),
        progress,
        quick: options.quick,
        work: options.work_dir.clone(),
        hw_choice: options.hw_choice.clone(),
    };
    report.line("Polycat benchmark and self-test");
    report.line(options.header.trim_end());
    sections::system(&mut report);
    sections::codecs(&mut report);
    sections::selftest_effects(&mut report);
    sections::selftest_transitions(&mut report);
    sections::selftest_audio(&mut report);
    sections::compositor(&mut report);
    sections::effect_speed(&mut report);
    sections::transition_speed(&mut report);
    sections::preview_tricks(&mut report);
    sections::busy_frame(&mut report);
    sections::many_clips(&mut report);
    sections::preview_pipeline(&mut report);
    sections::media(&mut report);
    sections::thumbnails(&mut report);
    sections::export(&mut report);
    sections::disk(&mut report);
    // Trials of changes not made yet. Each CANDIDATE line is one to decide on.
    gpu::trial(&mut report);
    candidates::blur(&mut report);
    candidates::smaller_preview(&mut report);
    candidates::cached_mask(&mut report);
    candidates::rotation(&mut report);
    candidates::simd(&mut report);
    system::scheduling(&mut report);
    system::memory(&mut report);
    system::frame_cache(&mut report);
    system::video_chip(&mut report);
    system::av1(&mut report);
    system::export_stages(&mut report);
    system::export_looks(&mut report);
    system::loading(&mut report);
    system::captions(&mut report);
    report.head("end");
    if let Some((now, peak)) = memory() {
        report.line(format!(
            "memory in use at the end {} MB, most it ever used {} MB",
            now / 1_000_000,
            peak / 1_000_000
        ));
    }
    report.line(format!("DONE in {:.0} s", started.elapsed().as_secs_f64()));
    let _ = std::fs::remove_dir_all(&options.work_dir);
    report.text
}
