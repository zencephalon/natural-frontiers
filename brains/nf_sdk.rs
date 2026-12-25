//! Zero-dependency Rust SDK for Natural Frontiers WASM AI brains.
//!
//! Compile any standalone brain file next to `nf_sdk.rs` in ~0.4s:
//! ```bash
//! rustc --edition=2021 --target=wasm32-unknown-unknown --crate-type=cdylib -C opt-level=s brain.rs -o brain.wasm
//! ```
#![allow(dead_code)]

use std::fmt::Write as _;

// ---------------------------------------------------------------------------
// Host imports (`env` module, 100% fog-honest read-only queries)
// ---------------------------------------------------------------------------

#[link(wasm_import_module = "env")]
extern "C" {
    fn host_dist_km(la1: f32, lo1: f32, la2: f32, lo2: f32) -> f32;
    fn host_is_land(lat: f32, lon: f32) -> i32;
    fn host_same_landmass(la1: f32, lo1: f32, la2: f32, lo2: f32) -> i32;
    fn host_has_river_between(la1: f32, lo1: f32, la2: f32, lo2: f32) -> i32;
    fn host_sample_own_land(lat: f32, lon: f32) -> f32;
    fn host_find_city_site(near_lat: f32, near_lon: f32, seed: u32) -> i64;
    fn host_find_flank_pt(pin_lat: f32, pin_lon: f32, tgt_lat: f32, tgt_lon: f32, sign: f32) -> i64;
    fn host_log(ptr: i32, len: i32);
}

pub fn dist_km(la1: f32, lo1: f32, la2: f32, lo2: f32) -> f32 {
    unsafe { host_dist_km(la1, lo1, la2, lo2) }
}
pub fn is_land(lat: f32, lon: f32) -> bool {
    unsafe { host_is_land(lat, lon) != 0 }
}
pub fn same_landmass(la1: f32, lo1: f32, la2: f32, lo2: f32) -> bool {
    unsafe { host_same_landmass(la1, lo1, la2, lo2) != 0 }
}
pub fn has_river_between(la1: f32, lo1: f32, la2: f32, lo2: f32) -> bool {
    unsafe { host_has_river_between(la1, lo1, la2, lo2) != 0 }
}
pub fn sample_own_land(lat: f32, lon: f32) -> f32 {
    unsafe { host_sample_own_land(lat, lon) }
}
fn unpack_latlon(packed: i64) -> Option<(f32, f32)> {
    if packed == 0 {
        return None;
    }
    let la = (packed >> 32) as i32;
    let lo = (packed & 0xFFFF_FFFF) as i32;
    Some((la as f32 / 10_000.0, lo as f32 / 10_000.0))
}
pub fn find_city_site(near_lat: f32, near_lon: f32, seed: u32) -> Option<(f32, f32)> {
    unpack_latlon(unsafe { host_find_city_site(near_lat, near_lon, seed) })
}
pub fn find_flank_pt(pin_lat: f32, pin_lon: f32, tgt_lat: f32, tgt_lon: f32, sign: f32) -> Option<(f32, f32)> {
    unpack_latlon(unsafe { host_find_flank_pt(pin_lat, pin_lon, tgt_lat, tgt_lon, sign) })
}
pub fn log(msg: &str) {
    unsafe { host_log(msg.as_ptr() as i32, msg.len() as i32) };
}

// ---------------------------------------------------------------------------
// Minimal Zero-Dependency JSON Parser
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    pub fn get(&self, key: &str) -> &Json {
        if let Json::Obj(fields) = self {
            for (k, v) in fields {
                if k == key {
                    return v;
                }
            }
        }
        &Json::Null
    }
    pub fn as_f32(&self) -> f32 {
        match self {
            Json::Num(n) => *n as f32,
            _ => 0.0,
        }
    }
    pub fn as_f64(&self) -> f64 {
        match self {
            Json::Num(n) => *n,
            _ => 0.0,
        }
    }
    pub fn as_u32(&self) -> u32 {
        match self {
            Json::Num(n) => (*n).max(0.0) as u32,
            _ => 0,
        }
    }
    pub fn as_usize(&self) -> usize {
        self.as_u32() as usize
    }
    pub fn as_bool(&self) -> bool {
        matches!(self, Json::Bool(true))
    }
    pub fn as_str(&self) -> &str {
        match self {
            Json::Str(s) => s.as_str(),
            _ => "",
        }
    }
    pub fn as_arr(&self) -> &[Json] {
        match self {
            Json::Arr(v) => v.as_slice(),
            _ => &[],
        }
    }
    pub fn is_null(&self) -> bool {
        matches!(self, Json::Null)
    }
}

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\n' | b'\r' | b'\t') {
            self.i += 1;
        }
    }
    fn parse_val(&mut self) -> Json {
        self.skip_ws();
        if self.i >= self.b.len() {
            return Json::Null;
        }
        match self.b[self.i] {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => Json::Str(self.parse_str()),
            b't' => {
                self.i = (self.i + 4).min(self.b.len());
                Json::Bool(true)
            }
            b'f' => {
                self.i = (self.i + 5).min(self.b.len());
                Json::Bool(false)
            }
            b'n' => {
                self.i = (self.i + 4).min(self.b.len());
                Json::Null
            }
            _ => self.parse_num(),
        }
    }
    fn parse_str(&mut self) -> String {
        self.i += 1; // skip '"'
        let mut s = String::new();
        while self.i < self.b.len() {
            let c = self.b[self.i];
            self.i += 1;
            if c == b'"' {
                break;
            }
            if c == b'\\' && self.i < self.b.len() {
                let esc = self.b[self.i];
                self.i += 1;
                match esc {
                    b'"' => s.push('"'),
                    b'\\' => s.push('\\'),
                    b'/' => s.push('/'),
                    b'n' => s.push('\n'),
                    b'r' => s.push('\r'),
                    b't' => s.push('\t'),
                    b'u' => {
                        if self.i + 4 <= self.b.len() {
                            if let Ok(hex) = std::str::from_utf8(&self.b[self.i..self.i + 4]) {
                                if let Ok(code) = u32::from_str_radix(hex, 16) {
                                    if let Some(ch) = char::from_u32(code) {
                                        s.push(ch);
                                    }
                                }
                            }
                            self.i += 4;
                        }
                    }
                    other => s.push(other as char),
                }
            } else {
                // Copy UTF-8 chunk cleanly
                let start = self.i - 1;
                while self.i < self.b.len() && self.b[self.i] >= 0x80 && (self.b[self.i] & 0xC0) == 0x80 {
                    self.i += 1;
                }
                if let Ok(chunk) = std::str::from_utf8(&self.b[start..self.i]) {
                    s.push_str(chunk);
                }
            }
        }
        s
    }
    fn parse_num(&mut self) -> Json {
        let start = self.i;
        while self.i < self.b.len()
            && matches!(self.b[self.i], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9')
        {
            self.i += 1;
        }
        let n = std::str::from_utf8(&self.b[start..self.i])
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(0.0);
        Json::Num(n)
    }
    fn parse_arr(&mut self) -> Json {
        self.i += 1;
        let mut out = Vec::new();
        loop {
            self.skip_ws();
            if self.i >= self.b.len() || self.b[self.i] == b']' {
                self.i = (self.i + 1).min(self.b.len());
                break;
            }
            out.push(self.parse_val());
            self.skip_ws();
            if self.i < self.b.len() && self.b[self.i] == b',' {
                self.i += 1;
            }
        }
        Json::Arr(out)
    }
    fn parse_obj(&mut self) -> Json {
        self.i += 1;
        let mut out = Vec::new();
        loop {
            self.skip_ws();
            if self.i >= self.b.len() || self.b[self.i] == b'}' {
                self.i = (self.i + 1).min(self.b.len());
                break;
            }
            let k = self.parse_str();
            self.skip_ws();
            if self.i < self.b.len() && self.b[self.i] == b':' {
                self.i += 1;
            }
            let v = self.parse_val();
            out.push((k, v));
            self.skip_ws();
            if self.i < self.b.len() && self.b[self.i] == b',' {
                self.i += 1;
            }
        }
        Json::Obj(out)
    }
}

pub fn parse_json(bytes: &[u8]) -> Json {
    Parser { b: bytes, i: 0 }.parse_val()
}

// ---------------------------------------------------------------------------
// Typed Fog-Honest Observation Structs
// ---------------------------------------------------------------------------

pub struct Obs {
    pub day: f64,
    pub me: usize,
    pub treasury: f32,
    pub net: f32,
    pub trade: f32,
    pub power_pct: f32,
    pub trade_pct: f32,
    pub manpower_k: f32,
    pub manpower_max_k: f32,
    pub rp_per_day: f32,
    pub active_tech: String,
    pub active_rp: f32,
    pub active_cost: f32,
    pub funding: String,
    pub researchable: Vec<(String, f32)>,
    pub supremacy: Option<(usize, f32)>,
    pub trade_hegemony: Option<(usize, f32)>,
    pub nukes: Vec<(usize, f32, f32)>,
    pub polities: Vec<Polity>,
    pub proposals: Vec<Proposal>,
    pub my_cities: Vec<MyCity>,
    pub road_cands: Vec<RoadCand>,
    pub my_armies: Vec<MyArmy>,
    pub my_fleets: Vec<MyFleet>,
    pub enemy_cities: Vec<EnemyCity>,
    pub enemy_armies: Vec<EnemyArmy>,
    pub enemy_fleets: Vec<EnemyFleet>,
}

pub struct Polity {
    pub id: usize,
    pub name: String,
    pub alive: bool,
    pub rel: String,
    pub truce: f32,
    pub opinion: f32,
    pub friction: f32,
    pub power_pct: f32,
    pub trade_pct: f32,
    pub cities: usize,
    pub techs: usize,
}

pub struct Proposal {
    pub id: u32,
    pub from: usize,
    pub kind: String,
    pub white: bool,
}

pub struct MyCity {
    pub id: u32,
    pub name: String,
    pub lat: f32,
    pub lon: f32,
    pub size: f32,
    pub port: bool,
    pub capital: bool,
    pub siege: f32,
    pub unrest: f32,
    pub blockaded: f32,
    pub building: bool,
    pub uni: bool,
    pub fort: u8,
    pub can_build: Vec<(String, f32)>,
    pub rails: Vec<u32>,
}

pub struct RoadCand {
    pub from_id: u32,
    pub to_id: u32,
    pub km: f32,
    pub tier: String,
    pub cost: f32,
}

pub struct MyArmy {
    pub id: u32,
    pub lat: f32,
    pub lon: f32,
    pub men_k: f32,
    pub target_k: f32,
    pub mor: f32,
    pub ent: f32,
    pub sup: String,
    pub moving: bool,
    pub combat: bool,
    pub routing: bool,
    pub embarked: bool,
    pub mustering: bool,
    pub cd: f32,
    pub dest_lat: f32,
    pub dest_lon: f32,
}

pub struct MyFleet {
    pub id: u32,
    pub lat: f32,
    pub lon: f32,
    pub hull: f32,
    pub moving: bool,
    pub combat: bool,
    pub cd: f32,
}

pub struct EnemyCity {
    pub id: u32,
    pub owner: usize,
    pub name: String,
    pub lat: f32,
    pub lon: f32,
    pub port: bool,
    pub fort: u8,
    pub uni: bool,
    pub siege: f32,
    pub garrison_k: f32,
}

pub struct EnemyArmy {
    pub id: u32,
    pub owner: usize,
    pub lat: f32,
    pub lon: f32,
    pub men_k: f32,
    pub mor: f32,
    pub combat: bool,
    pub embarked: bool,
}

pub struct EnemyFleet {
    pub id: u32,
    pub owner: usize,
    pub lat: f32,
    pub lon: f32,
    pub hull: f32,
}

impl Obs {
    pub fn from_json(j: &Json) -> Self {
        let parse_claim = |v: &Json| {
            if v.is_null() {
                None
            } else {
                Some((v.get("polity").as_usize(), v.get("days_left").as_f32()))
            }
        };
        Obs {
            day: j.get("day").as_f64(),
            me: j.get("me").as_usize(),
            treasury: j.get("treasury").as_f32(),
            net: j.get("net").as_f32(),
            trade: j.get("trade").as_f32(),
            power_pct: j.get("power_pct").as_f32(),
            trade_pct: j.get("trade_pct").as_f32(),
            manpower_k: j.get("manpower_k").as_f32(),
            manpower_max_k: j.get("manpower_max_k").as_f32(),
            rp_per_day: j.get("rp_per_day").as_f32(),
            active_tech: j.get("active_tech").as_str().to_string(),
            active_rp: j.get("active_rp").as_f32(),
            active_cost: j.get("active_cost").as_f32(),
            funding: j.get("funding").as_str().to_string(),
            researchable: j
                .get("researchable")
                .as_arr()
                .iter()
                .map(|t| (t.get("tech").as_str().to_string(), t.get("cost").as_f32()))
                .collect(),
            supremacy: parse_claim(j.get("supremacy")),
            trade_hegemony: parse_claim(j.get("trade_hegemony")),
            nukes: j
                .get("nukes")
                .as_arr()
                .iter()
                .map(|n| (n.get("polity").as_usize(), n.get("pct").as_f32(), n.get("eta").as_f32()))
                .collect(),
            polities: j
                .get("polities")
                .as_arr()
                .iter()
                .map(|p| Polity {
                    id: p.get("id").as_usize(),
                    name: p.get("name").as_str().to_string(),
                    alive: p.get("alive").as_bool(),
                    rel: p.get("rel").as_str().to_string(),
                    truce: p.get("truce").as_f32(),
                    opinion: p.get("opinion").as_f32(),
                    friction: p.get("friction").as_f32(),
                    power_pct: p.get("power_pct").as_f32(),
                    trade_pct: p.get("trade_pct").as_f32(),
                    cities: p.get("cities").as_usize(),
                    techs: p.get("techs").as_usize(),
                })
                .collect(),
            proposals: j
                .get("proposals")
                .as_arr()
                .iter()
                .map(|p| Proposal {
                    id: p.get("id").as_u32(),
                    from: p.get("from").as_usize(),
                    kind: p.get("kind").as_str().to_string(),
                    white: p.get("white").as_bool(),
                })
                .collect(),
            my_cities: j
                .get("my_cities")
                .as_arr()
                .iter()
                .map(|c| MyCity {
                    id: c.get("id").as_u32(),
                    name: c.get("name").as_str().to_string(),
                    lat: c.get("lat").as_f32(),
                    lon: c.get("lon").as_f32(),
                    size: c.get("size").as_f32(),
                    port: c.get("port").as_bool(),
                    capital: c.get("capital").as_bool(),
                    siege: c.get("siege").as_f32(),
                    unrest: c.get("unrest").as_f32(),
                    blockaded: c.get("blockaded").as_f32(),
                    building: c.get("building").as_bool(),
                    uni: c.get("uni").as_bool(),
                    fort: c.get("fort").as_u32() as u8,
                    can_build: c
                        .get("can_build")
                        .as_arr()
                        .iter()
                        .map(|o| (o.get("b").as_str().to_string(), o.get("cost").as_f32()))
                        .collect(),
                    rails: c.get("rails").as_arr().iter().map(|r| r.as_u32()).collect(),
                })
                .collect(),
            road_cands: j
                .get("road_cands")
                .as_arr()
                .iter()
                .map(|r| RoadCand {
                    from_id: r.get("from_id").as_u32(),
                    to_id: r.get("to_id").as_u32(),
                    km: r.get("km").as_f32(),
                    tier: r.get("tier").as_str().to_string(),
                    cost: r.get("cost").as_f32(),
                })
                .collect(),
            my_armies: j
                .get("my_armies")
                .as_arr()
                .iter()
                .map(|a| MyArmy {
                    id: a.get("id").as_u32(),
                    lat: a.get("lat").as_f32(),
                    lon: a.get("lon").as_f32(),
                    men_k: a.get("men_k").as_f32(),
                    target_k: a.get("target_k").as_f32(),
                    mor: a.get("mor").as_f32(),
                    ent: a.get("ent").as_f32(),
                    sup: a.get("sup").as_str().to_string(),
                    moving: a.get("moving").as_bool(),
                    combat: a.get("combat").as_bool(),
                    routing: a.get("routing").as_bool(),
                    embarked: a.get("embarked").as_bool(),
                    mustering: a.get("mustering").as_bool(),
                    cd: a.get("cd").as_f32(),
                    dest_lat: a.get("dest_lat").as_f32(),
                    dest_lon: a.get("dest_lon").as_f32(),
                })
                .collect(),
            my_fleets: j
                .get("my_fleets")
                .as_arr()
                .iter()
                .map(|f| MyFleet {
                    id: f.get("id").as_u32(),
                    lat: f.get("lat").as_f32(),
                    lon: f.get("lon").as_f32(),
                    hull: f.get("hull").as_f32(),
                    moving: f.get("moving").as_bool(),
                    combat: f.get("combat").as_bool(),
                    cd: f.get("cd").as_f32(),
                })
                .collect(),
            enemy_cities: j
                .get("enemy_cities")
                .as_arr()
                .iter()
                .map(|c| EnemyCity {
                    id: c.get("id").as_u32(),
                    owner: c.get("owner").as_usize(),
                    name: c.get("name").as_str().to_string(),
                    lat: c.get("lat").as_f32(),
                    lon: c.get("lon").as_f32(),
                    port: c.get("port").as_bool(),
                    fort: c.get("fort").as_u32() as u8,
                    uni: c.get("uni").as_bool(),
                    siege: c.get("siege").as_f32(),
                    garrison_k: c.get("garrison_k").as_f32(),
                })
                .collect(),
            enemy_armies: j
                .get("enemy_armies")
                .as_arr()
                .iter()
                .map(|a| EnemyArmy {
                    id: a.get("id").as_u32(),
                    owner: a.get("owner").as_usize(),
                    lat: a.get("lat").as_f32(),
                    lon: a.get("lon").as_f32(),
                    men_k: a.get("men_k").as_f32(),
                    mor: a.get("mor").as_f32(),
                    combat: a.get("combat").as_bool(),
                    embarked: a.get("embarked").as_bool(),
                })
                .collect(),
            enemy_fleets: j
                .get("enemy_fleets")
                .as_arr()
                .iter()
                .map(|f| EnemyFleet {
                    id: f.get("id").as_u32(),
                    owner: f.get("owner").as_usize(),
                    lat: f.get("lat").as_f32(),
                    lon: f.get("lon").as_f32(),
                    hull: f.get("hull").as_f32(),
                })
                .collect(),
        }
    }

    pub fn at_war_with(&self, pid: usize) -> bool {
        self.polities.get(pid).is_some_and(|p| p.alive && p.rel == "War")
    }
    pub fn allied_with(&self, pid: usize) -> bool {
        self.polities.get(pid).is_some_and(|p| p.alive && p.rel == "Alliance")
    }
    pub fn any_war(&self) -> bool {
        self.polities.iter().any(|p| p.id != self.me && p.alive && p.rel == "War")
    }
    pub fn can_research(&self, tech: &str) -> bool {
        self.researchable.iter().any(|(t, _)| t == tech)
    }
    pub fn uni_count(&self) -> usize {
        self.my_cities.iter().filter(|c| c.uni).count()
    }
    /// Any rival currently threatening an imminent victory (Supremacy, Trade Hegemony, or Nuclear).
    pub fn urgent_victory_threat(&self) -> Option<usize> {
        if let Some((p, left)) = self.supremacy {
            if p != self.me && left < 160.0 {
                return Some(p);
            }
        }
        if let Some((p, left)) = self.trade_hegemony {
            if p != self.me && left < 160.0 {
                return Some(p);
            }
        }
        for &(p, pct, _) in &self.nukes {
            if p != self.me && pct >= 30.0 {
                return Some(p);
            }
        }
        None
    }
}

// ---------------------------------------------------------------------------
// Command Builder (emits JSON array directly to host)
// ---------------------------------------------------------------------------

pub struct CmdBuf {
    items: Vec<String>,
}

impl CmdBuf {
    pub fn new() -> Self {
        Self { items: Vec::new() }
    }
    fn push(&mut self, s: String) {
        if self.items.len() < 24 {
            self.items.push(s);
        }
    }
    pub fn set_tech(&mut self, tech: &str) {
        self.push(format!(r#"{{"cmd":"set_tech","tech":"{tech}"}}"#));
    }
    pub fn set_funding(&mut self, funding: &str) {
        self.push(format!(r#"{{"cmd":"set_funding","funding":"{funding}"}}"#));
    }
    pub fn build_upgrade(&mut self, city_id: u32, building: &str) {
        self.push(format!(r#"{{"cmd":"build_upgrade","city_id":{city_id},"building":"{building}"}}"#));
    }
    pub fn build_road(&mut self, from_id: u32, to_id: u32, tier: &str) {
        self.push(format!(r#"{{"cmd":"build_road","from_id":{from_id},"to_id":{to_id},"tier":"{tier}"}}"#));
    }
    pub fn found_city(&mut self, lat: f32, lon: f32) {
        self.push(format!(r#"{{"cmd":"found_city","lat":{lat:.3},"lon":{lon:.3}}}"#));
    }
    pub fn raise_army(&mut self, lat: f32, lon: f32) {
        self.push(format!(r#"{{"cmd":"raise_army","lat":{lat:.3},"lon":{lon:.3}}}"#));
    }
    pub fn build_fleet(&mut self, lat: f32, lon: f32) {
        self.push(format!(r#"{{"cmd":"build_fleet","lat":{lat:.3},"lon":{lon:.3}}}"#));
    }
    pub fn order_army(&mut self, army_id: u32, lat: f32, lon: f32, overland: bool, append: bool) {
        self.push(format!(
            r#"{{"cmd":"order_army","army_id":{army_id},"lat":{lat:.3},"lon":{lon:.3},"overland":{overland},"append":{append}}}"#
        ));
    }
    pub fn order_fleet(&mut self, fleet_id: u32, lat: f32, lon: f32) {
        self.push(format!(r#"{{"cmd":"order_fleet","fleet_id":{fleet_id},"lat":{lat:.3},"lon":{lon:.3}}}"#));
    }
    pub fn pursue(&mut self, unit_kind: &str, unit_id: u32, target_kind: &str, target_id: u32, overland: bool) {
        self.push(format!(
            r#"{{"cmd":"pursue","unit_kind":"{unit_kind}","unit_id":{unit_id},"target_kind":"{target_kind}","target_id":{target_id},"overland":{overland}}}"#
        ));
    }
    pub fn posture(&mut self, unit_kind: &str, unit_id: u32, posture: &str) {
        self.push(format!(
            r#"{{"cmd":"posture","unit_kind":"{unit_kind}","unit_id":{unit_id},"posture":"{posture}"}}"#
        ));
    }
    pub fn halt(&mut self, unit_kind: &str, unit_id: u32) {
        self.push(format!(r#"{{"cmd":"halt","unit_kind":"{unit_kind}","unit_id":{unit_id}}}"#));
    }
    pub fn declare_war(&mut self, target: usize) {
        self.push(format!(r#"{{"cmd":"declare_war","target":{target}}}"#));
    }
    pub fn propose_alliance(&mut self, target: usize) {
        self.push(format!(r#"{{"cmd":"propose_alliance","target":{target}}}"#));
    }
    pub fn break_alliance(&mut self, target: usize) {
        self.push(format!(r#"{{"cmd":"break_alliance","target":{target}}}"#));
    }
    pub fn offer_peace(&mut self, target: usize) {
        self.push(format!(r#"{{"cmd":"offer_peace","target":{target}}}"#));
    }
    pub fn accept_proposal(&mut self, proposal_id: u32) {
        self.push(format!(r#"{{"cmd":"accept_proposal","proposal_id":{proposal_id}}}"#));
    }
    pub fn decline_proposal(&mut self, proposal_id: u32) {
        self.push(format!(r#"{{"cmd":"decline_proposal","proposal_id":{proposal_id}}}"#));
    }
    pub fn finish(self) -> String {
        let mut s = String::from("[");
        for (i, item) in self.items.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let _ = s.write_str(item);
        }
        s.push(']');
        s
    }
}

pub fn pack_slice(bytes: &[u8]) -> i64 {
    let ptr = bytes.as_ptr() as u32 as u64;
    let len = bytes.len() as u32 as u64;
    ((ptr << 32) | len) as i64
}

#[macro_export]
macro_rules! export_brain {
    ($name:expr, $decide:path) => {
        static mut OUT_BUF: Vec<u8> = Vec::new();
        static mut IN_BUF: Vec<u8> = Vec::new();

        #[no_mangle]
        #[allow(static_mut_refs)]
        pub extern "C" fn alloc(len: i32) -> i32 {
            let n = len.max(0) as usize;
            unsafe {
                IN_BUF.clear();
                IN_BUF.resize(n, 0);
                IN_BUF.as_mut_ptr() as i32
            }
        }

        #[no_mangle]
        pub extern "C" fn brain_name() -> i64 {
            $crate::nf_sdk::pack_slice($name.as_bytes())
        }

        #[no_mangle]
        #[allow(static_mut_refs)]
        pub extern "C" fn tick(obs_ptr: i32, obs_len: i32) -> i64 {
            let slice = unsafe { std::slice::from_raw_parts(obs_ptr as *const u8, obs_len.max(0) as usize) };
            let j = $crate::nf_sdk::parse_json(slice);
            let obs = $crate::nf_sdk::Obs::from_json(&j);
            let mut cmds = $crate::nf_sdk::CmdBuf::new();
            $decide(&obs, &mut cmds);
            let out = cmds.finish();
            unsafe {
                OUT_BUF = out.into_bytes();
                $crate::nf_sdk::pack_slice(&OUT_BUF)
            }
        }
    };
}
