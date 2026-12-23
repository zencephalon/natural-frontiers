//! CPU cost and outcome of the campaign simulation on a saved campaign.
//!
//!     cargo run --release --example tick_bench -- save.json [days]
//!
//! Runs `Campaign::tick` at the game's fixed step against the save's own field
//! snapshot and prints a hash of the final state, so two builds can be compared
//! for speed *and* for identical results.

use natural_frontiers::continuum::ContinuumWorld;
use natural_frontiers::telemetry;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::Path;
use std::time::Instant;

const STEP_DAYS: f32 = 0.05;
/// Ticks per 60 Hz frame at 16x speed.
const FRAME_TICKS: usize = 8;
/// Frames between field snapshots, as in the game.
const SNAPSHOT_FRAMES: usize = 15;

fn main() {
    let mut args = std::env::args().skip(1);
    let save = args.next().expect("usage: tick_bench <save.json> [days]");
    let days: f32 = args.next().map_or(120.0, |d| d.parse().expect("days"));
    let world = ContinuumWorld::load_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("data")).expect("world");
    let (state, snap) = telemetry::load_game(Path::new(&save)).expect("save");
    let snap = snap.expect("the save has no field");
    let mut c = state.campaign;
    c.restore_after_load(&world);

    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1000.0;
    let (mut frames, mut snapshots) = (Vec::new(), Vec::new());
    for i in 0..(days / STEP_DAYS) as usize / FRAME_TICKS {
        if i % SNAPSHOT_FRAMES == 0 {
            let t = Instant::now();
            c.on_snapshot(&snap);
            snapshots.push(ms(t));
        }
        let t = Instant::now();
        for _ in 0..FRAME_TICKS {
            c.tick(STEP_DAYS, &world, &snap);
        }
        frames.push(ms(t));
    }
    let report = |name: &str, times: &mut Vec<f64>| {
        times.sort_by(f64::total_cmp);
        let at = |q: f64| times[((times.len() - 1) as f64 * q) as usize];
        let mean = times.iter().sum::<f64>() / times.len() as f64;
        println!("{name:<16} mean {mean:>7.3}  p50 {:>7.3}  p95 {:>7.3}  p99 {:>7.3}  max {:>7.3} ms", at(0.5), at(0.95), at(0.99), at(1.0));
    };
    report("8 ticks", &mut frames);
    report("on_snapshot", &mut snapshots);
    // Through `Value`, whose maps are sorted.
    let mut hash = DefaultHasher::new();
    serde_json::to_value(&c).expect("serialize").to_string().hash(&mut hash);
    println!("state {:016x} on day {:.2}", hash.finish(), c.sim_days);
}
