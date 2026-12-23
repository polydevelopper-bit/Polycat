// SPDX-License-Identifier: AGPL-3.0-or-later

//! Timing, and what the machine says about its memory.

use std::time::{Duration, Instant};

/// How long something took, over several runs.
#[derive(Clone, Copy)]
pub struct Stat {
    pub avg_ms: f64,
    pub min_ms: f64,
    pub runs: u32,
}

/// Runs `work` once to warm up, then until `budget_ms` has passed and at
/// least three times (and at most 300).
pub fn measure(budget_ms: u64, mut work: impl FnMut()) -> Stat {
    work();
    let budget = Duration::from_millis(budget_ms);
    let start = Instant::now();
    let (mut runs, mut best, mut total) = (0u32, f64::MAX, 0.0);
    while runs < 3 || (start.elapsed() < budget && runs < 300) {
        let one = Instant::now();
        work();
        let ms = one.elapsed().as_secs_f64() * 1000.0;
        best = best.min(ms);
        total += ms;
        runs += 1;
    }
    Stat {
        avg_ms: total / f64::from(runs),
        min_ms: best,
        runs,
    }
}

/// `(total, available)` physical memory in bytes, where the system says.
pub fn ram() -> Option<(u64, u64)> {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct Status {
            length: u32,
            load: u32,
            total: u64,
            avail: u64,
            total_page: u64,
            avail_page: u64,
            total_virtual: u64,
            avail_virtual: u64,
            avail_extended: u64,
        }
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(status: *mut Status) -> i32;
        }
        let mut status = Status {
            length: std::mem::size_of::<Status>() as u32,
            load: 0,
            total: 0,
            avail: 0,
            total_page: 0,
            avail_page: 0,
            total_virtual: 0,
            avail_virtual: 0,
            avail_extended: 0,
        };
        // SAFETY: `status` is the struct the call fills, with its length set.
        let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
        (ok != 0).then_some((status.total, status.avail))
    }
    #[cfg(not(windows))]
    {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        let kb = |key: &str| -> Option<u64> {
            text.lines()
                .find(|line| line.starts_with(key))?
                .split_whitespace()
                .nth(1)?
                .parse::<u64>()
                .ok()
                .map(|kb| kb * 1024)
        };
        Some((kb("MemTotal:")?, kb("MemAvailable:")?))
    }
}

/// `(working set now, the most it has been)` of this process, in bytes.
pub fn memory() -> Option<(u64, u64)> {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct Counters {
            cb: u32,
            faults: u32,
            peak: usize,
            working: usize,
            rest: [usize; 6],
        }
        unsafe extern "system" {
            fn GetCurrentProcess() -> isize;
            fn K32GetProcessMemoryInfo(process: isize, counters: *mut Counters, cb: u32) -> i32;
        }
        let mut counters = Counters {
            cb: std::mem::size_of::<Counters>() as u32,
            faults: 0,
            peak: 0,
            working: 0,
            rest: [0; 6],
        };
        // SAFETY: `counters` is the struct the call fills, with its size set.
        let ok = unsafe {
            K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb)
        };
        (ok != 0).then_some((counters.working as u64, counters.peak as u64))
    }
    #[cfg(not(windows))]
    {
        let text = std::fs::read_to_string("/proc/self/status").ok()?;
        let kb = |key: &str| -> Option<u64> {
            text.lines()
                .find(|line| line.starts_with(key))?
                .split_whitespace()
                .nth(1)?
                .parse::<u64>()
                .ok()
                .map(|kb| kb * 1024)
        };
        Some((kb("VmRSS:")?, kb("VmHWM:")?))
    }
}
