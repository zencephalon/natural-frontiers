//! `NF_BENCH=<frames>`: an uncapped frame-time benchmark of the real app.
//!
//! The window opens as usual (combine with `--load`, `NF_THEATER`, `NF_OBSERVER`,
//! `NF_SPEED`, `NF_CAMERA`, `NF_WINDOW`...), vsync is switched off, every frame
//! advances by a fixed 1/60 s so runs are comparable, and a per-section table is
//! printed once `<frames>` frames have been measured.
//!
//! `NF_BENCH_SYNC=1` closes every section with `glFinish`, which attributes GPU
//! time to the section that caused it. It slows the total down by breaking CPU /
//! GPU overlap, so read totals from a run without it. `NF_BENCH_PAUSED=1`
//! measures the paused map instead of a running campaign, and `NF_BENCH_ORBIT=1`
//! keeps the camera turning, so nothing can be reused from the last frame.

use eframe::glow::{self, HasContext};
use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// Real time each benchmark frame pretends to take.
pub const FRAME_DT: f32 = 1.0 / 60.0;
/// Frames ignored after the map has bloomed (shader compiles, glyph atlas).
const SETTLE_FRAMES: u32 = 40;

static ON: AtomicBool = AtomicBool::new(false);
static SYNC: AtomicBool = AtomicBool::new(false);

thread_local! {
    static SECTIONS: RefCell<Vec<(&'static str, Vec<Duration>)>> = const { RefCell::new(Vec::new()) };
}

fn env_on(k: &str) -> bool {
    std::env::var(k).is_ok_and(|v| !v.trim().is_empty() && v.trim() != "0")
}

/// Whether this process was started as a benchmark.
pub fn requested() -> Option<u32> {
    std::env::var("NF_BENCH").ok()?.trim().parse().ok().filter(|&n| n > 0)
}

/// Open section; closes (and records) on drop.
pub struct Scope(Option<(&'static str, Instant)>);

/// Time a CPU section. Free when no benchmark is running.
#[inline]
pub fn scope(name: &'static str) -> Scope {
    Scope(ON.load(Ordering::Relaxed).then(|| (name, Instant::now())))
}

impl Drop for Scope {
    fn drop(&mut self) {
        if let Some((name, t)) = self.0.take() {
            let d = t.elapsed();
            SECTIONS.with_borrow_mut(|s| {
                let row = match s.iter().position(|r| r.0 == name) {
                    Some(i) => &mut s[i],
                    None => {
                        s.push((name, Vec::new()));
                        s.last_mut().unwrap()
                    }
                };
                row.1.push(d);
            });
        }
    }
}

/// End of a GPU section: with `NF_BENCH_SYNC=1`, wait for the GPU so its time
/// lands in the enclosing [`scope`].
#[inline]
pub fn gpu_fence(gl: &glow::Context) {
    if ON.load(Ordering::Relaxed) && SYNC.load(Ordering::Relaxed) {
        unsafe { gl.finish() };
    }
}

pub struct Bench {
    frames: u32,
    settle: u32,
    pub paused: bool,
    pub orbit: bool,
    pub speed: Option<f32>,
    done: bool,
    walls: Vec<Duration>,
    last: Option<Instant>,
    start_day: f64,
}

impl Bench {
    pub fn from_env() -> Option<Self> {
        Some(Self {
            frames: requested()?,
            settle: SETTLE_FRAMES,
            paused: env_on("NF_BENCH_PAUSED"),
            orbit: env_on("NF_BENCH_ORBIT"),
            speed: std::env::var("NF_SPEED").ok().and_then(|v| v.trim().parse().ok()),
            done: false,
            walls: Vec::new(),
            last: None,
            start_day: 0.0,
        })
    }

    /// Call once per frame after the map has bloomed. Returns `true` when done.
    pub fn frame(&mut self, sim_day: f64) -> bool {
        if self.done {
            return false;
        }
        let now = Instant::now();
        if self.settle > 0 {
            self.settle -= 1;
            if self.settle == 0 {
                SYNC.store(env_on("NF_BENCH_SYNC"), Ordering::Relaxed);
                ON.store(true, Ordering::Relaxed);
                self.last = Some(now);
                self.start_day = sim_day;
            }
            return false;
        }
        if let Some(prev) = self.last.replace(now) {
            self.walls.push(now - prev);
        }
        self.done = self.walls.len() as u32 >= self.frames;
        self.done
    }

    pub fn report(&mut self, sim_day: f64, extra: &str) {
        ON.store(false, Ordering::Relaxed);
        let ms = |d: Duration| d.as_secs_f64() * 1000.0;
        let n = self.walls.len().max(1) as f64;
        let total: f64 = self.walls.iter().map(|&d| ms(d)).sum();
        self.walls.sort_unstable();
        let pct = |v: &[Duration], q: f64| ms(v[((v.len() - 1) as f64 * q) as usize]);
        println!("== frame bench == {extra}");
        println!(
            "frame ms: mean {:.2}  p50 {:.2}  p95 {:.2}  p99 {:.2}  max {:.2}  ({:.0} fps)  over {} frames, {:.1} sim days",
            total / n,
            pct(&self.walls, 0.5),
            pct(&self.walls, 0.95),
            pct(&self.walls, 0.99),
            pct(&self.walls, 1.0),
            1000.0 * n / total.max(1e-9),
            self.walls.len(),
            sim_day - self.start_day,
        );
        println!("{:<22} {:>9} {:>9} {:>9} {:>9}", "section", "ms/frame", "calls/fr", "p95 call", "max call");
        SECTIONS.with_borrow_mut(|s| {
            s.sort_by_key(|r| std::cmp::Reverse(r.1.iter().sum::<Duration>()));
            for (name, v) in s.iter_mut() {
                let sum: f64 = v.iter().map(|&d| ms(d)).sum();
                v.sort_unstable();
                println!(
                    "{name:<22} {:>9.3} {:>9.2} {:>9.3} {:>9.3}",
                    sum / n,
                    v.len() as f64 / n,
                    pct(v, 0.95),
                    pct(v, 1.0)
                );
            }
        });
    }
}
