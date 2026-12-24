// SPDX-License-Identifier: AGPL-3.0-or-later

//! How late the window answers, written to the log.
//!
//! A timer set to fire every 16 ms is run by the same loop that draws the
//! window and handles every click, so how late it fires is how long that
//! loop was busy: what a timeline dragged through mud feels like, as a
//! number. Quiet while the window keeps up; one line every few seconds
//! when it does not, with how often and how badly.

use std::cell::Cell;
use std::rc::Rc;
use std::time::{Duration, Instant};

const TICK: Duration = Duration::from_millis(16);
const LATE: Duration = Duration::from_millis(40);
const REPORT: Duration = Duration::from_secs(5);

/// Starts the watch. The timer lives as long as the program.
pub fn start() {
    let last = Rc::new(Cell::new(Instant::now()));
    let window_start = Rc::new(Cell::new(Instant::now()));
    let counts = Rc::new(Cell::new((0u32, 0u32, Duration::ZERO, Duration::ZERO)));
    let timer = slint::Timer::default();
    timer.start(slint::TimerMode::Repeated, TICK, move || {
        let now = Instant::now();
        let lateness = now.duration_since(last.get()).saturating_sub(TICK);
        last.set(now);
        let (ticks, late, total, worst) = counts.get();
        let late_now = lateness >= LATE;
        counts.set((
            ticks + 1,
            late + u32::from(late_now),
            total + if late_now { lateness } else { Duration::ZERO },
            worst.max(lateness),
        ));
        if now.duration_since(window_start.get()) >= REPORT {
            let (ticks, late, total, worst) = counts.get();
            // A window that was idle fires every tick on time; only a busy
            // one is worth a line.
            if late > 0 {
                log::info!(
                    target: "window",
                    "the window was late {late} times in {ticks} ticks over {:.0} s: {:.0} ms late on average, worst {:.0} ms",
                    now.duration_since(window_start.get()).as_secs_f64(),
                    total.as_secs_f64() * 1000.0 / f64::from(late),
                    worst.as_secs_f64() * 1000.0,
                );
            }
            counts.set((0, 0, Duration::ZERO, Duration::ZERO));
            window_start.set(now);
        }
    });
    // The timer stops when dropped; this one is wanted for good.
    std::mem::forget(timer);
}
