//! Low-latency sound effects for the interface and the campaign map.
//!
//! Sounds are diegetic. The interface is a map room (pins, parchment, a clock,
//! quill and wax) and orders and news are what an observer of the realm's own
//! era would hear: oars and cornu, field drums and cannon, telegraph and steam,
//! radio and sirens. `scripts/gen_sfx.py` generates every file.
//!
//! Files in `assets/sfx/` are named `<cue>[_<era>][_<take>].ogg`. A cue uses the
//! nearest era at or before the requested one, then the era-less file, and
//! rotates through its takes. Levels are balanced in the files, not here.
//!
//! Playback is best-effort: missing assets or no audio output device simply
//! leave SFX silent.

use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::{self, SyncSender, TryRecvError};
use std::sync::Arc;
use std::time::{Duration, Instant};

use rodio::Source;

use crate::continuum::Era;

/// Named UI and campaign sound effects.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SfxCue {
    // --- The map room (same in every era) ---
    /// A map pin set down on the table.
    UiClick,
    /// A leaf of the atlas turned.
    UiTab,
    /// The clock is stopped.
    Pause,
    /// The clock is wound and runs.
    Resume,
    SpeedTick,
    /// Signature and wax seal.
    TreatySeal,
    /// Parchment ripped across.
    TreatyTorn,
    /// A purse emptied on the table.
    Coin,
    TechComplete,
    /// Great gong: someone is close to winning.
    Supremacy,

    // --- Orders ---
    OrderArmy,
    OrderFleet,
    OrderScout,
    Recruit,
    BuildCity,
    BuildFleet,
    BuildRoad,
    BuildRail,

    // --- News ---
    Dispatch,
    /// A hostile column on the road.
    Approach,
    WarHorn,
    /// The alarm raised in a city of yours.
    SiegeBell,
    SiegeLifted,
    CityCapture,
    CityLost,
    Rout,
    Unrest,
    Battle,
    BattleNaval,
}

impl SfxCue {
    pub const ALL: [SfxCue; 29] = [
        SfxCue::UiClick,
        SfxCue::UiTab,
        SfxCue::Pause,
        SfxCue::Resume,
        SfxCue::SpeedTick,
        SfxCue::TreatySeal,
        SfxCue::TreatyTorn,
        SfxCue::Coin,
        SfxCue::TechComplete,
        SfxCue::Supremacy,
        SfxCue::OrderArmy,
        SfxCue::OrderFleet,
        SfxCue::OrderScout,
        SfxCue::Recruit,
        SfxCue::BuildCity,
        SfxCue::BuildFleet,
        SfxCue::BuildRoad,
        SfxCue::BuildRail,
        SfxCue::Dispatch,
        SfxCue::Approach,
        SfxCue::WarHorn,
        SfxCue::SiegeBell,
        SfxCue::SiegeLifted,
        SfxCue::CityCapture,
        SfxCue::CityLost,
        SfxCue::Rout,
        SfxCue::Unrest,
        SfxCue::Battle,
        SfxCue::BattleNaval,
    ];

    /// File name without era, take or extension.
    pub fn stem(self) -> &'static str {
        match self {
            SfxCue::UiClick => "ui_click",
            SfxCue::UiTab => "ui_tab",
            SfxCue::Pause => "pause",
            SfxCue::Resume => "resume",
            SfxCue::SpeedTick => "speed_tick",
            SfxCue::TreatySeal => "treaty_seal",
            SfxCue::TreatyTorn => "treaty_torn",
            SfxCue::Coin => "coin",
            SfxCue::TechComplete => "tech_complete",
            SfxCue::Supremacy => "supremacy",
            SfxCue::OrderArmy => "order_army",
            SfxCue::OrderFleet => "order_fleet",
            SfxCue::OrderScout => "order_scout",
            SfxCue::Recruit => "recruit",
            SfxCue::BuildCity => "build_city",
            SfxCue::BuildFleet => "build_fleet",
            SfxCue::BuildRoad => "build_road",
            SfxCue::BuildRail => "build_rail",
            SfxCue::Dispatch => "dispatch",
            SfxCue::Approach => "approach",
            SfxCue::WarHorn => "war_horn",
            SfxCue::SiegeBell => "siege_bell",
            SfxCue::SiegeLifted => "siege_lifted",
            SfxCue::CityCapture => "city_capture",
            SfxCue::CityLost => "city_lost",
            SfxCue::Rout => "rout",
            SfxCue::Unrest => "unrest",
            SfxCue::Battle => "battle",
            SfxCue::BattleNaval => "battle_naval",
        }
    }

    /// Minimum interval between repeated triggers of the same cue.
    fn cooldown(self) -> Duration {
        Duration::from_millis(match self {
            SfxCue::UiClick | SfxCue::UiTab | SfxCue::SpeedTick => 45,
            SfxCue::Pause | SfxCue::Resume => 100,
            SfxCue::OrderArmy | SfxCue::OrderFleet | SfxCue::OrderScout => 250,
            SfxCue::Battle | SfxCue::BattleNaval => 4200,
            SfxCue::SiegeBell | SfxCue::Approach | SfxCue::Unrest | SfxCue::Supremacy => 2500,
            SfxCue::WarHorn | SfxCue::CityCapture | SfxCue::CityLost | SfxCue::SiegeLifted | SfxCue::Rout => 1500,
            _ => 300,
        })
    }
}

fn era_slug(era: Era) -> &'static str {
    match era {
        Era::Ancient => "ancient",
        Era::Napoleonic => "napoleonic",
        Era::Rail => "rail",
        Era::Modern => "modern",
    }
}

/// `<stem>.ogg`, or every `<stem>_1.ogg`, `<stem>_2.ogg`, ...
fn takes(dir: &Path, stem: &str) -> Vec<PathBuf> {
    let single = dir.join(format!("{stem}.ogg"));
    if single.is_file() {
        return vec![single];
    }
    (1..).map(|n| dir.join(format!("{stem}_{n}.ogg"))).take_while(|p| p.is_file()).collect()
}

/// The files that voice `cue` in `era`.
fn resolve(dir: &Path, cue: SfxCue, era: Era) -> Vec<PathBuf> {
    let stem = cue.stem();
    Era::ALL[..=era.index()]
        .iter()
        .rev()
        .map(|&e| takes(dir, &format!("{stem}_{}", era_slug(e))))
        .find(|t| !t.is_empty())
        .unwrap_or_else(|| takes(dir, stem))
}

#[derive(Clone)]
struct Clip {
    samples: Arc<[i16]>,
    channels: u16,
    sample_rate: u32,
}

fn decode_ogg(path: &Path) -> Result<Clip, String> {
    let f = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let dec = rodio::Decoder::new(BufReader::new(f)).map_err(|e| format!("{}: {e}", path.display()))?;
    let (channels, sample_rate) = (dec.channels(), dec.sample_rate());
    let samples: Arc<[i16]> = dec.collect();
    if samples.is_empty() {
        return Err(format!("{}: empty audio stream", path.display()));
    }
    Ok(Clip { samples, channels, sample_rate })
}

/// One playing voice: shares the decoded samples, with its own pan and pitch.
struct Voice {
    clip: Clip,
    pos: usize,
    /// Left and right gain.
    gains: [f32; 2],
    /// Set from the playback thread to fade this voice out early.
    release: Arc<AtomicBool>,
    /// 1 while sounding, falling to 0 once released.
    env: f32,
}

/// How long a released voice takes to fall silent.
const RELEASE: Duration = Duration::from_millis(180);

impl Iterator for Voice {
    type Item = f32;

    fn next(&mut self) -> Option<f32> {
        let s = *self.clip.samples.get(self.pos)?;
        if self.release.load(Ordering::Relaxed) {
            self.env -= 1.0 / (RELEASE.as_secs_f32() * self.clip.sample_rate as f32 * self.clip.channels as f32);
            if self.env <= 0.0 {
                return None;
            }
        }
        let side = if self.clip.channels == 2 { self.pos % 2 } else { 0 };
        self.pos += 1;
        Some(s as f32 / 32_768.0 * self.gains[side] * self.env)
    }
}

impl Source for Voice {
    fn current_frame_len(&self) -> Option<usize> {
        None
    }
    fn channels(&self) -> u16 {
        self.clip.channels
    }
    fn sample_rate(&self) -> u32 {
        self.clip.sample_rate
    }
    fn total_duration(&self) -> Option<Duration> {
        None
    }
}

/// Balance for a stereo clip: the far side drops, the near side never gets louder.
fn pan_gains(pan: f32) -> [f32; 2] {
    let p = pan.clamp(-1.0, 1.0);
    [1.0 - p.max(0.0), 1.0 + p.min(0.0)]
}

#[derive(Clone, Copy)]
struct Request {
    cue: SfxCue,
    era: Era,
    gain: f32,
    pan: f32,
    at: Instant,
}

/// Picks takes and holds decoded clips. Lives on the playback thread.
struct Library {
    dir: PathBuf,
    /// Failed decodes are remembered as `None` so they are not retried.
    clips: HashMap<PathBuf, Option<Clip>>,
    files: HashMap<(SfxCue, usize), Vec<PathBuf>>,
    last_take: HashMap<SfxCue, usize>,
    rng: u32,
}

impl Library {
    fn new(dir: &Path) -> Self {
        Self {
            dir: dir.to_path_buf(),
            clips: HashMap::new(),
            files: HashMap::new(),
            last_take: HashMap::new(),
            rng: 0x9E37_79B9,
        }
    }

    fn files(&mut self, cue: SfxCue, era: Era) -> &[PathBuf] {
        let dir = &self.dir;
        self.files.entry((cue, era.index())).or_insert_with(|| resolve(dir, cue, era))
    }

    fn load(&mut self, path: &Path) -> Option<Clip> {
        if let Some(c) = self.clips.get(path) {
            return c.clone();
        }
        let clip = decode_ogg(path).map_err(|e| eprintln!("sfx: {e}")).ok();
        self.clips.insert(path.to_path_buf(), clip.clone());
        clip
    }

    fn roll(&mut self, n: usize) -> usize {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 17;
        self.rng ^= self.rng << 5;
        self.rng as usize % n.max(1)
    }

    /// Next take for `cue`: never the same one twice running, and shifted
    /// slightly in pitch when the cue is one of the often-repeated ones.
    fn pick(&mut self, cue: SfxCue, era: Era) -> Option<Clip> {
        let n = self.files(cue, era).len();
        if n == 0 {
            return None;
        }
        let k = match self.last_take.get(&cue) {
            Some(&last) if n > 1 => (last + 1 + self.roll(n - 1)) % n,
            _ => self.roll(n),
        };
        self.last_take.insert(cue, k);
        let path = self.files(cue, era)[k].clone();
        let mut clip = self.load(&path)?;
        if n > 1 {
            // ±2.5 % in steps of 0.5 %.
            clip.sample_rate = clip.sample_rate / 200 * (195 + self.roll(11) as u32);
        }
        Some(clip)
    }
}

const MAX_ACTIVE_SINKS: usize = 10;
/// Requests older than this (the thread was busy) are dropped, not played late.
const STALE: Duration = Duration::from_millis(400);

/// Non-blocking handle to the background SFX playback thread.
pub struct SfxPlayer {
    tx: SyncSender<Request>,
    volume_bits: Arc<AtomicU32>,
    muted: Arc<AtomicBool>,
    last_played: HashMap<SfxCue, Instant>,
}

impl SfxPlayer {
    /// Spin up the playback thread over the cues in `dir`. Clips decode on that
    /// thread: on demand, then the rest of the era's set while idle.
    /// Returns `None` if no cues exist or no audio output device is available.
    pub fn start(dir: &Path, volume: f32, muted: bool) -> Option<Self> {
        if SfxCue::ALL.iter().all(|&c| resolve(dir, c, Era::Modern).is_empty()) {
            return None;
        }
        let mut lib = Library::new(dir);
        let volume_bits = Arc::new(AtomicU32::new(volume.clamp(0.0, 1.0).to_bits()));
        let muted_flag = Arc::new(AtomicBool::new(muted));
        let (tx, rx) = mpsc::sync_channel::<Request>(32);
        let (ready_tx, ready_rx) = mpsc::channel();
        let vol_t = Arc::clone(&volume_bits);
        let muted_t = Arc::clone(&muted_flag);

        std::thread::Builder::new()
            .name("sfx".into())
            .spawn(move || {
                let (_stream, handle) = match rodio::OutputStream::try_default() {
                    Ok(s) => s,
                    Err(e) => {
                        eprintln!("sfx: no audio output ({e})");
                        let _ = ready_tx.send(false);
                        return;
                    }
                };
                let _ = ready_tx.send(true);
                let mut active: VecDeque<(SfxCue, Arc<AtomicBool>, rodio::Sink)> = VecDeque::new();
                let mut warm_era = None;
                let mut to_warm: Vec<PathBuf> = Vec::new();
                loop {
                    let req = match rx.try_recv() {
                        Ok(r) => r,
                        Err(TryRecvError::Disconnected) => break,
                        Err(TryRecvError::Empty) => {
                            if let Some(p) = to_warm.pop() {
                                lib.load(&p);
                                continue;
                            }
                            match rx.recv() {
                                Ok(r) => r,
                                Err(_) => break,
                            }
                        }
                    };
                    if warm_era != Some(req.era) {
                        warm_era = Some(req.era);
                        to_warm = SfxCue::ALL.iter().flat_map(|&c| lib.files(c, req.era).to_vec()).collect();
                    }
                    active.retain(|(_, _, s)| !s.empty());
                    let master = f32::from_bits(vol_t.load(Ordering::Relaxed)).clamp(0.0, 1.0);
                    let gain = master * master * req.gain;
                    if muted_t.load(Ordering::Relaxed) || gain <= 1e-4 || req.at.elapsed() > STALE {
                        continue;
                    }
                    let Some(clip) = lib.pick(req.cue, req.era) else { continue };
                    // A repeated cue replaces itself, so quick orders never pile up.
                    for (_, release, _) in active.iter().filter(|(c, _, _)| *c == req.cue) {
                        release.store(true, Ordering::Relaxed);
                    }
                    if active.len() >= MAX_ACTIVE_SINKS {
                        if let Some((_, _, oldest)) = active.pop_front() {
                            oldest.stop();
                        }
                    }
                    if let Ok(sink) = rodio::Sink::try_new(&handle) {
                        sink.set_volume(gain);
                        let release = Arc::new(AtomicBool::new(false));
                        let gains = pan_gains(req.pan);
                        sink.append(Voice { clip, pos: 0, gains, release: Arc::clone(&release), env: 1.0 });
                        active.push_back((req.cue, release, sink));
                    }
                }
                for (_, _, s) in active {
                    s.stop();
                }
            })
            .ok()?;

        if !ready_rx.recv_timeout(Duration::from_secs(5)).unwrap_or(false) {
            return None;
        }
        Some(Self {
            tx,
            volume_bits,
            muted: muted_flag,
            last_played: HashMap::new(),
        })
    }

    /// Trigger `cue` as heard in `era`, unless muted or inside its debounce window.
    pub fn play(&mut self, cue: SfxCue, era: Era) {
        self.play_at(cue, era, 1.0, 0.0);
    }

    /// [`Self::play`] from a place: `gain` in `0..=1`, `pan` from -1 (left) to 1 (right).
    pub fn play_at(&mut self, cue: SfxCue, era: Era, gain: f32, pan: f32) {
        if self.muted.load(Ordering::Relaxed) {
            return;
        }
        let now = Instant::now();
        if self
            .last_played
            .get(&cue)
            .is_some_and(|t| now.duration_since(*t) < cue.cooldown())
        {
            return;
        }
        self.last_played.insert(cue, now);
        let _ = self.tx.try_send(Request { cue, era, gain: gain.clamp(0.0, 1.0), pan, at: now });
    }

    pub fn set_volume(&self, v: f32) {
        self.volume_bits.store(v.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
    }

    pub fn set_muted(&self, m: bool) {
        self.muted.store(m, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/sfx")
    }

    #[test]
    fn every_cue_sounds_in_every_era_and_no_file_is_orphaned() {
        let mut used = HashSet::new();
        for cue in SfxCue::ALL {
            for era in Era::ALL {
                let files = resolve(&dir(), cue, era);
                assert!(!files.is_empty(), "{cue:?} is silent in {era:?}");
                used.extend(files);
            }
        }
        for f in std::fs::read_dir(dir()).unwrap() {
            let p = f.unwrap().path();
            if p.extension().is_some_and(|e| e == "ogg") {
                assert!(used.contains(&p), "{} is never played", p.display());
            }
        }
        for path in used {
            let clip = decode_ogg(&path).unwrap();
            assert_eq!((clip.sample_rate, clip.channels), (48_000, 2), "{}", path.display());
            let peak = clip.samples.iter().map(|s| s.unsigned_abs()).max().unwrap();
            assert!((3_000..32_000).contains(&peak), "{} peaks at {peak}", path.display());
        }
    }

    #[test]
    fn eras_fall_back_to_the_nearest_earlier_one() {
        let name = |cue, era| resolve(&dir(), cue, era)[0].file_name().unwrap().to_str().unwrap().to_string();
        assert_eq!(name(SfxCue::WarHorn, Era::Modern), "war_horn_modern.ogg");
        assert_eq!(name(SfxCue::BuildFleet, Era::Napoleonic), "build_fleet.ogg");
        assert_eq!(name(SfxCue::BuildFleet, Era::Modern), "build_fleet_rail.ogg");
        assert_eq!(name(SfxCue::SiegeLifted, Era::Ancient), "siege_lifted.ogg");
    }

    #[test]
    fn takes_rotate_without_immediate_repeats() {
        let mut lib = Library::new(&dir());
        let mut last = None;
        for _ in 0..24 {
            let clip = lib.pick(SfxCue::UiClick, Era::Ancient).unwrap();
            assert!((46_800..=49_200).contains(&clip.sample_rate));
            let k = lib.last_take[&SfxCue::UiClick];
            assert_ne!(Some(k), last);
            last = Some(k);
        }
    }

    #[test]
    fn a_released_voice_fades_out_and_ends() {
        let clip = Clip { samples: vec![16_384; 96_000].into(), channels: 2, sample_rate: 48_000 };
        let release = Arc::new(AtomicBool::new(false));
        let mut v = Voice { clip, pos: 0, gains: [1.0, 1.0], release: Arc::clone(&release), env: 1.0 };
        assert_eq!(v.next(), Some(0.5));
        release.store(true, Ordering::Relaxed);
        let rest: Vec<f32> = v.collect();
        assert!((17_000..17_500).contains(&rest.len()), "{}", rest.len());
        assert!(rest.windows(2).all(|w| w[1] <= w[0]) && *rest.last().unwrap() < 0.001);
    }

    #[test]
    fn panning_only_attenuates_the_far_side() {
        assert_eq!(pan_gains(0.0), [1.0, 1.0]);
        assert_eq!(pan_gains(0.5), [0.5, 1.0]);
        assert_eq!(pan_gains(-0.5), [1.0, 0.5]);
    }
}
