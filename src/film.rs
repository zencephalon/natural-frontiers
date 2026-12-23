//! `NF_FILM=<shot.json>`: play a scripted shot through the real app and record it.
//!
//! Every frame advances by exactly `1 / fps` of game, animation and UI time, however long
//! it takes to draw, and is piped to ffmpeg, so the footage is always smooth. The camera
//! follows keyframes. The pointer and keyboard are scripted too, but they go through the
//! ordinary input path: a click in a shot is a click on the real interface. The desktop's
//! own mouse and keys are ignored while filming.
//!
//! Sound cues and campaign news are written to `<out>.jsonl` with their time in the shot,
//! so the game's own effects can be laid under the picture afterwards. See `trailer/`.

use eframe::egui::{self, Pos2};
use serde::Deserialize;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};

#[derive(Clone, Copy, Debug, Deserialize)]
pub struct CamKey {
    pub t: f32,
    pub lat: f32,
    pub lon: f32,
    /// Distance from the globe's centre, as in `NF_CAMERA`.
    pub dist: f32,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "snake_case", tag = "do")]
pub enum Act {
    /// Glide the pointer to a place on the map, over `over` seconds.
    Point { lat: f32, lon: f32, #[serde(default = "glide")] over: f32 },
    /// Glide the pointer to a spot in the window, in points.
    PointAt { x: f32, y: f32, #[serde(default = "glide")] over: f32 },
    /// Glide the pointer to a unit's badge: the `owner`'s army or fleet nearest `lat, lon`.
    PointUnit { lat: f32, lon: f32, #[serde(default)] fleet: bool, #[serde(default = "glide")] over: f32 },
    Click,
    RightClick,
    /// Press a key by its egui name (`D`, `Space`, `Escape`...).
    Key { key: String },
    HidePointer,
    /// Lead this realm from here on.
    Lead { realm: String },
    /// Staging: open a war between two realms.
    War { a: String, b: String },
    Save { path: PathBuf },
}

fn glide() -> f32 {
    0.6
}

#[derive(Clone, Debug, Deserialize)]
pub struct Cue {
    pub t: f32,
    #[serde(flatten)]
    pub act: Act,
}

fn yes() -> bool {
    true
}
fn sixty() -> u32 {
    60
}
fn one() -> u32 {
    1
}

#[derive(Clone, Debug, Deserialize)]
pub struct Shot {
    pub out: PathBuf,
    pub seconds: f32,
    #[serde(default = "sixty")]
    pub fps: u32,
    /// Show the interface panels.
    #[serde(default = "yes")]
    pub hud: bool,
    /// What to leave out. Map: `markers` (all of them), `units`, `names`, `lanes`, `roads`.
    /// Panels: `forces`, `events`, and `tips` (what the map says under the pointer).
    #[serde(default)]
    pub hide: Vec<String>,
    #[serde(default)]
    pub camera: Vec<CamKey>,
    /// `[time, speed]` keys; 0 pauses. Without any, the interface controls the clock.
    #[serde(default)]
    pub speed: Vec<[f32; 2]>,
    /// Seconds to play before recording starts.
    #[serde(default)]
    pub preroll: f32,
    /// Start from an empty map and let influence spread, by `[time, days a second]` keys.
    /// Use it with the campaign stopped (`speed: [[0, 0]]`).
    #[serde(default)]
    pub bloom: Vec<[f32; 2]>,
    /// Map text and unit badge size, as in Settings.
    #[serde(default)]
    pub map_text: Option<f32>,
    /// Record one frame in this many, for time-lapses.
    #[serde(default = "one")]
    pub stride: u32,
    /// Small, quick footage for finding a shot.
    #[serde(default)]
    pub draft: bool,
    /// Also save the campaign every this many days, beside `out`.
    #[serde(default)]
    pub save_every: Option<f64>,
    #[serde(default)]
    pub cues: Vec<Cue>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// The map is still filling in.
    Settle,
    Preroll,
    Rolling,
    /// All frames are asked for; the last is still on its way.
    Wrapping,
}

pub struct Film {
    pub shot: Shot,
    pub phase: Phase,
    /// Frames since the phase began.
    pub frame: u32,
    /// Frames since filming began, for the animation clock.
    total: u64,
    next_cue: usize,
    /// Map area of the last frame, for aiming the pointer.
    pub map_rect: egui::Rect,
    pub pointer: Option<Pos2>,
    glide: Option<(f32, f32, Pos2, Pos2)>,
    /// Time of the last click, for the ring drawn around the pointer.
    pub clicked: f32,
    release: Option<egui::PointerButton>,
    pub last_save: f64,
    pub last_seq: u64,
    sink: Option<Child>,
    log: Option<BufWriter<File>>,
}

pub fn requested() -> bool {
    std::env::var("NF_FILM").is_ok_and(|v| !v.trim().is_empty())
}

/// The value of `[time, value]` keys at `t`, straight between keys and level beyond them.
pub fn ramp(k: &[[f32; 2]], t: f32) -> Option<f32> {
    let i = k.iter().rposition(|p| p[0] <= t).unwrap_or(0);
    let a = k.get(i)?;
    let Some(b) = k.get(i + 1) else { return Some(a[1]) };
    let u = ((t - a[0]) / (b[0] - a[0]).max(1e-4)).clamp(0.0, 1.0);
    Some(a[1] + (b[1] - a[1]) * u)
}

impl Film {
    pub fn from_env() -> Option<Self> {
        let path = std::env::var("NF_FILM").ok().filter(|v| !v.trim().is_empty())?;
        let mut shot: Shot = std::fs::read_to_string(&path)
            .map_err(|e| e.to_string())
            .and_then(|s| serde_json::from_str(&s).map_err(|e| e.to_string()))
            .unwrap_or_else(|e| {
                eprintln!("NF_FILM {path}: {e}");
                std::process::exit(2);
            });
        shot.cues.sort_by(|a, b| a.t.total_cmp(&b.t));
        let log = File::create(shot.out.with_extension("jsonl")).ok().map(BufWriter::new);
        Some(Self {
            shot,
            phase: Phase::Settle,
            frame: 0,
            total: 0,
            next_cue: 0,
            map_rect: egui::Rect::NOTHING,
            pointer: None,
            glide: None,
            clicked: -9.0,
            release: None,
            last_save: 0.0,
            last_seq: 0,
            sink: None,
            log,
        })
    }

    pub fn dt(&self) -> f32 {
        1.0 / self.shot.fps as f32
    }

    /// Time in the shot; negative before it rolls.
    pub fn t(&self) -> f32 {
        match self.phase {
            Phase::Settle => -self.shot.preroll,
            Phase::Preroll => self.frame as f32 * self.dt() - self.shot.preroll,
            Phase::Rolling | Phase::Wrapping => self.frame as f32 * self.dt(),
        }
    }

    /// Steady time for animations.
    pub fn clock(&self) -> f64 {
        self.total as f64 / self.shot.fps as f64
    }

    /// Step to the next frame. Returns true on the first recorded frame.
    pub fn advance(&mut self, map_ready: bool) -> bool {
        self.total += 1;
        self.frame += 1;
        let next = match self.phase {
            Phase::Settle if map_ready => Phase::Preroll,
            Phase::Preroll if self.t() >= 0.0 => Phase::Rolling,
            Phase::Rolling if self.t() >= self.shot.seconds => Phase::Wrapping,
            _ => return false,
        };
        self.phase = next;
        if next != Phase::Wrapping {
            self.frame = 0;
        }
        if next == Phase::Preroll && self.shot.preroll <= 0.0 {
            self.phase = Phase::Rolling;
        }
        self.phase == Phase::Rolling
    }

    pub fn wants_frame(&self) -> bool {
        self.phase == Phase::Rolling && self.frame % self.shot.stride.max(1) == 0
    }

    pub fn speed(&self) -> Option<f32> {
        ramp(&self.shot.speed, self.t())
    }

    /// Camera as (lat, lon, dist): a smooth curve through the keys that rests at both ends.
    /// Altitude moves by ratio, so zooms feel even.
    pub fn camera(&self) -> Option<(f32, f32, f32)> {
        let k = &self.shot.camera;
        let first = k.first()?;
        let t = self.t();
        let val = |c: &CamKey| [c.lat, c.lon, (c.dist - 1.0).max(1e-3).ln()];
        let out = |v: [f32; 3]| Some((v[0], v[1], 1.0 + v[2].exp()));
        if t <= first.t || k.len() == 1 {
            return out(val(first));
        }
        let Some(i) = k.windows(2).position(|w| t < w[1].t) else { return out(val(&k[k.len() - 1])) };
        let (a, b) = (&k[i], &k[i + 1]);
        let span = (b.t - a.t).max(1e-4);
        let u = (t - a.t) / span;
        let slope = |j: usize, c: usize| {
            if j == 0 || j + 1 == k.len() {
                0.0
            } else {
                (val(&k[j + 1])[c] - val(&k[j - 1])[c]) / (k[j + 1].t - k[j - 1].t).max(1e-4)
            }
        };
        let (u2, u3) = (u * u, u * u * u);
        let mut v = [0.0; 3];
        for (c, x) in v.iter_mut().enumerate() {
            *x = (2.0 * u3 - 3.0 * u2 + 1.0) * val(a)[c]
                + (u3 - 2.0 * u2 + u) * span * slope(i, c)
                + (3.0 * u2 - 2.0 * u3) * val(b)[c]
                + (u3 - u2) * span * slope(i + 1, c);
        }
        out(v)
    }

    /// The next cue whose time has come.
    pub fn due(&mut self) -> Option<Act> {
        if self.phase == Phase::Settle {
            return None;
        }
        let c = self.shot.cues.get(self.next_cue).filter(|c| c.t <= self.t())?.act.clone();
        self.next_cue += 1;
        Some(c)
    }

    pub fn glide_to(&mut self, to: Pos2, over: f32) {
        let from = self.pointer.unwrap_or(to + egui::vec2(140.0, 110.0));
        self.glide = Some((self.t(), over.max(0.01), from, to));
    }

    pub fn press(&mut self, raw: &mut egui::RawInput, button: egui::PointerButton) {
        let Some(pos) = self.pointer else { return };
        raw.events.push(egui::Event::PointerButton { pos, button, pressed: true, modifiers: Default::default() });
        self.release = Some(button);
        self.clicked = self.t();
    }

    /// Replace the desktop's input with this frame's scripted input.
    pub fn clean_input(&mut self, raw: &mut egui::RawInput) {
        raw.events.retain(|e| matches!(e, egui::Event::Screenshot { .. }));
        raw.time = Some(self.clock());
        raw.predicted_dt = self.dt();
        raw.modifiers = Default::default();
        raw.focused = true;
        if let Some((t0, over, from, to)) = self.glide {
            let u = ((self.t() - t0) / over).clamp(0.0, 1.0);
            let s = u * u * u * (u * (u * 6.0 - 15.0) + 10.0);
            // A slight arc, as a hand makes.
            let side = (to - from).rot90() * 0.06 * (std::f32::consts::PI * s).sin();
            self.pointer = Some(from + (to - from) * s + side);
            if u >= 1.0 {
                self.glide = None;
            }
        }
        match self.pointer {
            Some(p) => raw.events.push(egui::Event::PointerMoved(p)),
            None => raw.events.push(egui::Event::PointerGone),
        }
        if let (Some(button), Some(pos)) = (self.release, self.pointer) {
            if self.t() - self.clicked >= 0.06 {
                self.release = None;
                raw.events.push(egui::Event::PointerButton { pos, button, pressed: false, modifiers: Default::default() });
            }
        }
    }

    pub fn note(&mut self, kind: &str, mut data: serde_json::Value) {
        let t = self.t();
        if self.phase != Phase::Rolling {
            return;
        }
        if let (Some(log), Some(o)) = (self.log.as_mut(), data.as_object_mut()) {
            o.insert("t".into(), t.into());
            o.insert("kind".into(), kind.into());
            let _ = writeln!(log, "{data}");
        }
    }

    pub fn push(&mut self, img: &egui::ColorImage) {
        if self.sink.is_none() {
            let [w, h] = img.size;
            let fps = self.shot.fps.to_string();
            let mut cmd = Command::new("ffmpeg");
            cmd.args(["-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", &format!("{w}x{h}"), "-r", &fps, "-i", "-"]);
            if self.shot.draft {
                cmd.args(["-vf", "scale=960:-2", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p"]);
            } else {
                cmd.args(["-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv422p10le", "-c:v", "prores_videotoolbox", "-profile:v", "standard"]);
                cmd.args(["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709"]);
            }
            match cmd.arg(&self.shot.out).stdin(Stdio::piped()).spawn() {
                Ok(c) => self.sink = Some(c),
                Err(e) => {
                    eprintln!("NF_FILM needs ffmpeg: {e}");
                    std::process::exit(2);
                }
            }
        }
        let bytes: Vec<u8> = img.pixels.iter().flat_map(|p| [p.r(), p.g(), p.b(), 255]).collect();
        if let Some(pipe) = self.sink.as_mut().and_then(|c| c.stdin.as_mut()) {
            if let Err(e) = pipe.write_all(&bytes) {
                eprintln!("ffmpeg stopped: {e}");
                std::process::exit(2);
            }
        }
    }

    /// Close the files. Safe to call more than once.
    pub fn finish(&mut self) {
        if let Some(mut c) = self.sink.take() {
            drop(c.stdin.take());
            let _ = c.wait();
            println!("film: {} ({} frames)", self.shot.out.display(), self.frame / self.shot.stride.max(1));
        }
        if let Some(mut l) = self.log.take() {
            let _ = l.flush();
        }
    }

    /// The pointer, which is not part of the window's own picture.
    pub fn paint_pointer(&self, ctx: &egui::Context) {
        let Some(p) = self.pointer else { return };
        let paint = ctx.layer_painter(egui::LayerId::new(egui::Order::Debug, egui::Id::new("film_pointer")));
        let since = self.t() - self.clicked;
        if (0.0..0.45).contains(&since) {
            let u = since / 0.45;
            let a = ((1.0 - u) * 220.0) as u8;
            paint.circle_stroke(p, 6.0 + 20.0 * u.sqrt(), egui::Stroke::new(2.2_f32, egui::Color32::from_rgba_unmultiplied(255, 226, 150, a)));
        }
        let shape = |d: egui::Vec2| -> Vec<Pos2> {
            [(0.0, 0.0), (0.0, 19.0), (4.4, 15.0), (7.4, 21.6), (10.4, 20.2), (7.5, 13.8), (13.4, 13.4)]
                .iter()
                .map(|&(x, y)| p + egui::vec2(x, y) * 1.25 + d)
                .collect()
        };
        // The arrow is not convex: fill it as a head and a tail.
        for (off, fill) in [(egui::vec2(1.2, 2.0), egui::Color32::from_black_alpha(90)), (egui::Vec2::ZERO, egui::Color32::WHITE)] {
            let s = shape(off);
            let none = egui::Stroke::NONE;
            paint.add(egui::Shape::convex_polygon(vec![s[0], s[1], s[2]], fill, none));
            paint.add(egui::Shape::convex_polygon(vec![s[0], s[2], s[5], s[6]], fill, none));
            paint.add(egui::Shape::convex_polygon(vec![s[2], s[3], s[4], s[5]], fill, none));
        }
        paint.add(egui::Shape::closed_line(shape(egui::Vec2::ZERO), egui::Stroke::new(1.3_f32, egui::Color32::from_rgb(20, 22, 28))));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn film(json: &str) -> Film {
        Film {
            shot: serde_json::from_str(json).unwrap(),
            phase: Phase::Rolling,
            frame: 0,
            total: 0,
            next_cue: 0,
            map_rect: egui::Rect::NOTHING,
            pointer: None,
            glide: None,
            clicked: -9.0,
            release: None,
            last_save: 0.0,
            last_seq: 0,
            sink: None,
            log: None,
        }
    }

    #[test]
    fn the_camera_passes_through_its_keys_and_rests_at_the_ends() {
        let mut f = film(r#"{"out":"x","seconds":4,"camera":[{"t":0,"lat":10,"lon":0,"dist":2.0},{"t":2,"lat":20,"lon":5,"dist":1.5},{"t":4,"lat":10,"lon":10,"dist":1.2}]}"#);
        for (frame, lat, dist) in [(0, 10.0, 2.0), (120, 20.0, 1.5), (240, 10.0, 1.2)] {
            f.frame = frame;
            let c = f.camera().unwrap();
            assert!((c.0 - lat).abs() < 1e-3 && (c.2 - dist).abs() < 1e-3, "{c:?}");
        }
        f.frame = 1;
        assert!((f.camera().unwrap().0 - 10.0).abs() < 0.01);
    }

    #[test]
    fn speed_ramps_between_keys_and_cues_fire_once_in_order() {
        let mut f = film(r#"{"out":"x","seconds":2,"speed":[[0,0],[1,8]],"cues":[{"t":0.5,"do":"click"},{"t":0,"do":"key","key":"D"}]}"#);
        f.shot.cues.sort_by(|a, b| a.t.total_cmp(&b.t));
        assert_eq!(f.speed(), Some(0.0));
        assert!(matches!(f.due(), Some(Act::Key { .. })) && f.due().is_none());
        f.frame = 30;
        assert_eq!(f.speed(), Some(4.0));
        assert!(matches!(f.due(), Some(Act::Click)) && f.due().is_none());
        f.frame = 90;
        assert_eq!(f.speed(), Some(8.0));
    }
}
