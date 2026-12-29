// SPDX-License-Identifier: AGPL-3.0-or-later

//! The benchmark button on Settings > Version, and the `--benchmark` run it
//! starts. The window starts the program again for it, so that the timings
//! are the engine's alone and a crash in a codec ends that process and not
//! the editor; the report it writes is read afterwards.

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// The run itself, in the process `--benchmark` starts: writes the report
/// to `report`, a line at a time, and returns.
pub fn run_here(report: &Path) {
    let header = format!(
        "Polycat {} · {} {}{} · {} · commit {}\nsystem: {}\nwindow drawing: {}",
        env!("CARGO_PKG_VERSION"),
        std::env::consts::OS,
        std::env::consts::ARCH,
        if cfg!(feature = "legacy") {
            " · legacy build"
        } else {
            ""
        },
        if cfg!(debug_assertions) {
            "debug (slow!)"
        } else {
            "optimised"
        },
        option_env!("GITHUB_SHA").map_or("unknown", |sha| &sha[..sha.len().min(12)]),
        crate::sysinfo::os_description(),
        std::env::var("CONCAT_GPU").unwrap_or_else(|_| "not forced".into()),
    );
    let options = concat_bench::Options {
        work_dir: std::env::temp_dir().join(format!("polycat-benchmark-{}", std::process::id())),
        report: report.to_path_buf(),
        header,
        quick: false,
        hw_choice: std::env::current_exe()
            .ok()
            .and_then(|program| program.parent().map(|dir| dir.join("hw-h264.txt"))),
    };
    let _ = concat_bench::run(&options, Box::new(|_| {}));
}

/// Starts the benchmark in a process of its own and waits for it. Returns
/// the report's path, which holds everything up to a crash if there was
/// one.
pub fn run_in_child() -> Result<PathBuf, String> {
    let dirs = concat_host::AppDirs::locate()?;
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| since.as_secs());
    let report = dirs
        .data
        .join("logs")
        .join(format!("polycat-benchmark-{seconds}.txt"));
    let program = std::env::current_exe().map_err(|error| error.to_string())?;
    let status = std::process::Command::new(program)
        .arg("--benchmark")
        .arg(&report)
        .status()
        .map_err(|error| error.to_string())?;
    if !report.exists() {
        return Err(format!("it wrote no report (it ended with {status})"));
    }
    if !status.success() {
        use std::io::Write;
        if let Ok(mut file) = std::fs::OpenOptions::new().append(true).open(&report) {
            let _ = writeln!(
                file,
                "\nTHE BENCHMARK PROCESS STOPPED EARLY ({status}): the last step above is the one that did it"
            );
        }
    }
    Ok(report)
}
