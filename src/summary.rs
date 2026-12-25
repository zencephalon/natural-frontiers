//! End-of-campaign summary data: lifetime per-polity statistics, downsampled
//! time-series history, campaign milestones, Age-of-Empires-II-style category
//! scoring, and campaign honors.

use crate::campaign::Campaign;
use crate::continuum::Era;
use crate::tech::TechId;
use serde::{Deserialize, Serialize};

/// Initial sampling cadence (sim-days) for [`CampaignHistory`].
pub const INITIAL_HISTORY_INTERVAL_DAYS: f32 = 5.0;
/// Maximum retained timeline samples; older interior samples thin cleanly by 2x
/// whenever this cap is reached so multi-thousand-day campaigns stay compact.
pub const MAX_HISTORY_SAMPLES: usize = 240;
/// Maximum retained campaign milestones for the timeline rail & chronicle.
pub const MAX_MILESTONES: usize = 160;

/// How a campaign concluded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CampaignOutcome {
    Victory,
    Defeat,
    Resigned,
}

/// Lifetime per-polity statistics accumulated across a campaign.
/// Every field defaults cleanly so pre-summary saves load without error.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PolityStats {
    // ---- Military ----
    /// Enemy soldiers & sailors inflicted as casualties (thousands).
    #[serde(default)]
    pub kills_k: f32,
    #[serde(default)]
    pub cities_captured: u32,
    #[serde(default)]
    pub ports_captured: u32,
    #[serde(default)]
    pub cities_lost: u32,
    #[serde(default)]
    pub ports_lost: u32,
    #[serde(default)]
    pub armies_lost: u32,
    #[serde(default)]
    pub fleets_lost: u32,
    #[serde(default)]
    pub peak_soldiers_k: f32,
    #[serde(default)]
    pub peak_fleets: u32,

    // ---- Economy ----
    #[serde(default)]
    pub total_harvest_gold: f32,
    #[serde(default)]
    pub total_sea_trade_gold: f32,
    #[serde(default)]
    pub total_land_trade_gold: f32,
    #[serde(default)]
    pub total_market_gold: f32,
    #[serde(default)]
    pub total_upkeep_gold: f32,
    #[serde(default)]
    pub peak_net_income: f32,
    #[serde(default)]
    pub peak_treasury: f32,
    #[serde(default)]
    pub subsidies_sent: f32,
    #[serde(default)]
    pub subsidies_received: f32,

    // ---- Territory & Empire ----
    #[serde(default)]
    pub peak_land_mass: f32,
    #[serde(default)]
    pub peak_sea_mass: f32,
    #[serde(default)]
    pub peak_cities: u32,
    #[serde(default)]
    pub peak_ports: u32,
    #[serde(default)]
    pub cities_founded: u32,
    #[serde(default)]
    pub ports_built: u32,
    #[serde(default)]
    pub upgrades_built: u32,
    #[serde(default)]
    pub roads_built: u32,
    /// Sim-day on which this polity lost its last City & Port, if eliminated.
    #[serde(default)]
    pub eliminated_day: Option<f32>,

    // ---- Technology & Epochs ----
    #[serde(default)]
    pub start_era: Option<Era>,
    /// Sim-day when this polity reached `[Ancient, Napoleonic, Rail, Modern]`.
    #[serde(default)]
    pub epoch_days: [Option<f32>; 4],

    // ---- Diplomacy ----
    #[serde(default)]
    pub wars_declared: u32,
    #[serde(default)]
    pub alliances_formed: u32,
    #[serde(default)]
    pub peace_treaties: u32,
}

impl PolityStats {
    pub fn for_start_era(era: Era, start_treasury: f32) -> Self {
        let mut s = Self {
            peak_treasury: start_treasury,
            start_era: Some(era),
            ..Self::default()
        };
        for e in Era::ALL {
            if e.index() <= era.index() {
                s.epoch_days[e.index()] = Some(0.0);
            }
        }
        s
    }

    pub fn record_epoch(&mut self, era: Era, day: f32) {
        let idx = era.index().min(3);
        if self.epoch_days[idx].is_none() {
            self.epoch_days[idx] = Some(day);
        }
    }

    pub fn total_trade_gold(&self) -> f32 {
        self.total_sea_trade_gold + self.total_land_trade_gold
    }

    pub fn total_gold_earned(&self) -> f32 {
        self.total_harvest_gold + self.total_sea_trade_gold + self.total_land_trade_gold + self.total_market_gold
    }
}

/// Snapshot of one polity at a point along the campaign timeline.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PolitySample {
    pub land_mass: f32,
    pub sea_mass: f32,
    pub cities: u16,
    pub ports: u16,
    pub soldiers_k: f32,
    pub fleets: u16,
    /// Gross daily income (harvest + sea trade + overland trade + markets).
    pub income: f32,
    pub treasury: f32,
    pub techs: u8,
    pub score: u32,
    pub alive: bool,
}

/// One time slice across all polities.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct HistorySample {
    pub day: f32,
    pub polities: Vec<PolitySample>,
}

/// Category of major campaign milestone shown on the timeline rail & chronicle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MilestoneKind {
    EpochAdvance,
    CapitalFall,
    Elimination,
    WarDeclared,
    AllianceFormed,
    CoalitionFormed,
    /// An occupied city threw out its rulers.
    Revolt,
    /// A realm claimed or achieved supremacy.
    Supremacy,
}

impl MilestoneKind {
    pub fn label(self) -> &'static str {
        match self {
            MilestoneKind::EpochAdvance => "Epoch",
            MilestoneKind::CapitalFall => "Capital",
            MilestoneKind::Elimination => "Elimination",
            MilestoneKind::WarDeclared => "War",
            MilestoneKind::AllianceFormed => "Alliance",
            MilestoneKind::CoalitionFormed => "Coalition",
            MilestoneKind::Revolt => "Revolt",
            MilestoneKind::Supremacy => "Supremacy",
        }
    }
}

/// Major turning point pinned onto the campaign timeline.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TimelineMilestone {
    pub day: f32,
    pub polity: usize,
    pub kind: MilestoneKind,
    pub label: String,
}

/// Compact time-series history and milestones for the campaign summary screen.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CampaignHistory {
    #[serde(default)]
    pub samples: Vec<HistorySample>,
    #[serde(default)]
    pub milestones: Vec<TimelineMilestone>,
    #[serde(default = "default_sample_interval")]
    pub sample_interval_days: f32,
    #[serde(default)]
    pub next_sample_day: f32,
}

fn default_sample_interval() -> f32 {
    INITIAL_HISTORY_INTERVAL_DAYS
}

impl Default for CampaignHistory {
    fn default() -> Self {
        Self {
            samples: Vec::new(),
            milestones: Vec::new(),
            sample_interval_days: INITIAL_HISTORY_INTERVAL_DAYS,
            next_sample_day: INITIAL_HISTORY_INTERVAL_DAYS,
        }
    }
}

impl CampaignHistory {
    /// Push a sample; when `samples` hits [`MAX_HISTORY_SAMPLES`], thin interior
    /// entries by 2x and double the sampling cadence so long campaigns stay bounded.
    pub fn push_sample(&mut self, sample: HistorySample) {
        if let Some(last) = self.samples.last_mut() {
            if (sample.day - last.day).abs() < 1e-3 {
                *last = sample;
                return;
            }
        }
        if self.samples.len() >= MAX_HISTORY_SAMPLES {
            let mut thinned = Vec::with_capacity(self.samples.len() / 2 + 2);
            let last_idx = self.samples.len() - 1;
            for (i, s) in self.samples.drain(..).enumerate() {
                if i == 0 || i == last_idx || i % 2 == 0 {
                    thinned.push(s);
                }
            }
            self.samples = thinned;
            self.sample_interval_days = (self.sample_interval_days * 2.0).min(160.0);
        }
        self.samples.push(sample);
    }

    pub fn push_milestone(&mut self, day: f32, polity: usize, kind: MilestoneKind, label: String) {
        if self.milestones.len() >= MAX_MILESTONES {
            // Preserve eliminations, capital falls, and epoch advances over routine wars/alliances.
            if let Some(pos) = self
                .milestones
                .iter()
                .position(|m| matches!(m.kind, MilestoneKind::WarDeclared | MilestoneKind::AllianceFormed))
            {
                self.milestones.remove(pos);
            } else {
                self.milestones.remove(0);
            }
        }
        self.milestones.push(TimelineMilestone { day, polity, kind, label });
    }
}

/// Age-of-Empires-II-style four-pillar score breakdown for one polity.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PolityScore {
    pub military: u32,
    pub economy: u32,
    pub territory: u32,
    pub technology: u32,
    pub total: u32,
}

/// Compute a balanced four-pillar score for polity `pid` at the current moment.
pub fn compute_polity_score(c: &Campaign, pid: usize) -> PolityScore {
    let Some(p) = c.polities.get(pid) else {
        return PolityScore::default();
    };
    let s = &p.stats;
    let cities_count = c.cities.iter().filter(|x| x.owner == pid).count() as f32;
    let total_city_size: f32 = c.cities.iter().filter(|x| x.owner == pid).map(|x| x.size).sum();
    let ports_count = c.cities.iter().filter(|x| x.owner == pid && x.is_port()).count() as f32;
    let fleets_count = c.fleets.iter().filter(|x| x.owner == pid).count() as f32;
    let market_tax: f32 = c.cities.iter().filter(|x| x.owner == pid).map(|x| x.market_tax()).sum();
    let gross_income = if p.alive {
        (p.harvest_income + p.trade_income + market_tax).max(0.0)
    } else {
        0.0
    };

    let military = (s.kills_k.max(0.0) * 18.0
        + s.cities_captured as f32 * 130.0
        + s.ports_captured as f32 * 85.0
        + p.soldiers_in_arms_k.max(0.0) * 7.0
        + fleets_count * 45.0
        + p.armies_raised() as f32 * 15.0
        + p.fleets_launched() as f32 * 25.0)
        .round()
        .max(0.0) as u32;

    let economy = (s.total_gold_earned().max(0.0) * 0.55
        + p.treasury.max(0.0) * 0.45
        + s.upgrades_built as f32 * 65.0
        + s.roads_built as f32 * 45.0
        + gross_income * 35.0
        + p.trade_income.max(0.0) * 18.0)
        .round()
        .max(0.0) as u32;

    let territory = (p.land_mass.max(0.0) * 0.42
        + s.peak_land_mass.max(p.land_mass).max(0.0) * 0.14
        + cities_count * 150.0
        + ports_count * 85.0
        + total_city_size * 45.0)
        .round()
        .max(0.0) as u32;

    let unlocked = p.tech.unlocked.len() as u32;
    let era_idx = p.tech.derived_era().index() as u32;
    let full_tree_bonus = if unlocked as usize >= TechId::STANDARD_COUNT { 450 } else { 0 };
    let technology = unlocked * 75 + era_idx * 250 + full_tree_bonus;

    PolityScore {
        military,
        economy,
        territory,
        technology,
        total: military + economy + territory + technology,
    }
}

/// Snapshot the current campaign state into a [`HistorySample`].
pub fn build_history_sample(c: &Campaign) -> HistorySample {
    let mut polities = Vec::with_capacity(c.polities.len());
    for pid in 0..c.polities.len() {
        let p = &c.polities[pid];
        let cities = c.cities.iter().filter(|x| x.owner == pid).count().min(u16::MAX as usize) as u16;
        let ports = c.cities.iter().filter(|x| x.owner == pid && x.is_port()).count().min(u16::MAX as usize) as u16;
        let fleets = c.fleets.iter().filter(|x| x.owner == pid).count().min(u16::MAX as usize) as u16;
        let market_tax: f32 = c.cities.iter().filter(|x| x.owner == pid).map(|x| x.market_tax()).sum();
        let income = if p.alive {
            (p.harvest_income + p.trade_income + market_tax).max(0.0)
        } else {
            0.0
        };
        let score = compute_polity_score(c, pid).total;
        polities.push(PolitySample {
            land_mass: if p.alive { p.land_mass.max(0.0) } else { 0.0 },
            sea_mass: if p.alive { p.sea_mass.max(0.0) } else { 0.0 },
            cities,
            ports,
            soldiers_k: if p.alive { p.soldiers_in_arms_k.max(0.0) } else { 0.0 },
            fleets,
            income,
            treasury: p.treasury,
            techs: p.tech.unlocked.len().min(u8::MAX as usize) as u8,
            score,
            alive: p.alive,
        });
    }
    HistorySample {
        day: c.sim_days as f32,
        polities,
    }
}

/// Distinction awarded on the Overview tab (e.g. *Hegemon of the Earth*).
#[derive(Clone, Debug)]
pub struct CampaignAward {
    pub title: &'static str,
    pub subtitle: &'static str,
    pub polity: usize,
    pub value_text: String,
}

/// Compute up to 6 distinctive campaign honors for the Overview tab.
pub fn compute_awards(c: &Campaign) -> Vec<CampaignAward> {
    if c.polities.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();

    // 1. Greatest Empire (Peak Land)
    if let Some((pid, val)) = c
        .polities
        .iter()
        .enumerate()
        .map(|(i, p)| (i, p.stats.peak_land_mass.max(p.land_mass)))
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .filter(|&(_, v)| v > 1.0)
    {
        out.push(CampaignAward {
            title: "Greatest Empire",
            subtitle: "Most land held at one time",
            polity: pid,
            value_text: format!("{}k km²", fmt_commas(val.round() as u32)),
        });
    }

    // 2. Master of Trade (Most Trade Gold Earned)
    if let Some((pid, val)) = c
        .polities
        .iter()
        .enumerate()
        .map(|(i, p)| (i, p.stats.total_trade_gold().max(p.trade_income)))
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .filter(|&(_, v)| v > 1.0)
    {
        out.push(CampaignAward {
            title: "Master of Trade",
            subtitle: "Greatest maritime & overland trade volume",
            polity: pid,
            value_text: format!("{} gold", fmt_commas(val.round() as u32)),
        });
    }

    // 3. Scourge of Armies (Most Enemy Casualties Inflicted)
    if let Some((pid, val)) = c
        .polities
        .iter()
        .enumerate()
        .map(|(i, p)| (i, p.stats.kills_k))
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .filter(|&(_, v)| v >= 0.5)
    {
        out.push(CampaignAward {
            title: "Scourge of Armies",
            subtitle: "Most enemy losses inflicted",
            polity: pid,
            value_text: if val >= 1000.0 { format!("{:.2}M men", val / 1000.0) } else { format!("{val:.1}k men") },
        });
    }

    // 4. Master of Commerce (Total Trade Gold: Maritime + Overland)
    if let Some((pid, val)) = c
        .polities
        .iter()
        .enumerate()
        .map(|(i, p)| (i, p.stats.total_trade_gold()))
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .filter(|&(_, v)| v >= 1.0)
    {
        out.push(CampaignAward {
            title: "Master of Commerce",
            subtitle: "Most gold from trade",
            polity: pid,
            value_text: format!("{} gold", fmt_commas(val.round() as u32)),
        });
    }

    // 5. Iron Conqueror (Most Cities + Ports Captured)
    if let Some((pid, val)) = c
        .polities
        .iter()
        .enumerate()
        .map(|(i, p)| (i, p.stats.cities_captured + p.stats.ports_captured))
        .max_by_key(|&(_, v)| v)
        .filter(|&(_, v)| v > 0)
    {
        out.push(CampaignAward {
            title: "Iron Conqueror",
            subtitle: "Most cities captured",
            polity: pid,
            value_text: format!("{val} {}", if val == 1 { "city" } else { "cities" }),
        });
    }

    // 6. Grand Scholar (Most Techs / Highest Epoch, breaking ties by active research progress)
    if let Some((pid, techs, _, _)) = c
        .polities
        .iter()
        .enumerate()
        .map(|(i, p)| (i, p.tech.unlocked.len(), p.tech.derived_era(), p.tech.progress_rp))
        .max_by(|a, b| {
            a.1.cmp(&b.1)
                .then_with(|| a.2.index().cmp(&b.2.index()))
                .then_with(|| a.3.total_cmp(&b.3))
                .then_with(|| {
                    let da = c.polities[a.0].stats.epoch_days[a.2.index()].unwrap_or(f32::MAX);
                    let db = c.polities[b.0].stats.epoch_days[b.2.index()].unwrap_or(f32::MAX);
                    db.total_cmp(&da)
                })
                .then_with(|| b.0.cmp(&a.0))
        })
        .filter(|&(_, t, _, _)| t > 0)
    {
        out.push(CampaignAward {
            title: "Grand Scholar",
            subtitle: "Furthest along the tech tree",
            polity: pid,
            value_text: format!("{techs} of {} techs", TechId::ALL.len()),
        });
    }

    out
}

fn fmt_commas(n: u32) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

/// Format campaign duration cleanly (`Day 412  •  1y 47d` or `Day 84`).
pub fn format_duration(sim_days: f64) -> String {
    let total = sim_days.max(0.0).round() as u32;
    let years = total / 365;
    let rem = total % 365;
    if years > 0 {
        format!("Day {total} ({years}y {rem}d)")
    } else {
        format!("Day {total}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::continuum::ContinuumWorld;
    use crate::gpu_sim::FieldSnapshot;
    use std::path::Path;
    use std::sync::OnceLock;

    fn world() -> &'static ContinuumWorld {
        static W: OnceLock<ContinuumWorld> = OnceLock::new();
        W.get_or_init(|| {
            let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data");
            ContinuumWorld::load_dir(&dir).expect("load continuum + overlays")
        })
    }

    #[test]
    fn history_thins_cleanly_at_cap() {
        let mut h = CampaignHistory::default();
        for i in 0..(MAX_HISTORY_SAMPLES + 40) {
            h.push_sample(HistorySample {
                day: (i as f32) * 5.0,
                polities: vec![PolitySample {
                    land_mass: 100.0 + i as f32,
                    alive: true,
                    ..Default::default()
                }],
            });
        }
        assert!(h.samples.len() <= MAX_HISTORY_SAMPLES);
        assert_eq!(h.samples.first().unwrap().day, 0.0, "day 0 preserved");
        assert_eq!(
            h.samples.last().unwrap().day,
            ((MAX_HISTORY_SAMPLES + 39) as f32) * 5.0,
            "latest day preserved"
        );
        assert!(h.sample_interval_days >= INITIAL_HISTORY_INTERVAL_DAYS * 2.0);
        for w in h.samples.windows(2) {
            assert!(w[1].day > w[0].day, "strictly increasing timeline");
        }
    }

    #[test]
    fn campaign_tracks_kills_economy_history_and_resign() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        c.rebuild_lanes(w);
        let mut snap = FieldSnapshot::new();
        for cell in snap.land.iter_mut() {
            cell.set(0, 0.8);
            cell.set(2, 0.6);
        }
        c.on_snapshot(&snap);
        assert_eq!(c.history.samples.len(), 1, "day 0 sample captured on first snapshot");
        assert_eq!(c.history.samples[0].day, 0.0);

        // Declare war between France (0) and Austria (2) and stage a clash.
        c.declare_war(0, 2).unwrap();
        assert_eq!(c.polities[0].stats.wars_declared, 1);
        assert!(c.history.milestones.iter().any(|m| m.kind == MilestoneKind::WarDeclared));

        // Park an Austrian army right on top of France's first army so combat fires.
        let (la, lo) = (c.armies[0].lat, c.armies[0].lon);
        if let Some(aus) = c.armies.iter_mut().find(|a| a.owner == 2) {
            aus.lat = la;
            aus.lon = lo;
            aus.waypoints.clear();
        }
        for _ in 0..30 {
            c.tick(0.5, w, &snap);
        }

        // Both sides inflicted casualties on each other and accumulated economy gold.
        assert!(c.polities[0].stats.kills_k > 0.1, "France inflicted casualties");
        assert!(c.polities[2].stats.kills_k > 0.1, "Austria inflicted casualties");
        assert!(c.polities[0].stats.total_harvest_gold > 0.0, "harvest gold tracked");
        assert!(c.history.samples.len() >= 4, "periodic timeline samples recorded");

        // Resigning concludes the campaign with Resigned outcome and a final sample.
        c.resign();
        assert_eq!(c.resolved_outcome(), Some(CampaignOutcome::Resigned));
        assert!(c.game_over.is_some());
        let last_day = c.history.samples.last().unwrap().day;
        assert!((last_day - c.sim_days as f32).abs() < 1e-3);

        // Scoring and awards populate cleanly.
        let sc = compute_polity_score(&c, 0);
        assert!(sc.total > 0 && sc.military > 0 && sc.territory > 0 && sc.technology > 0);
        let awards = compute_awards(&c);
        assert!(!awards.is_empty());
    }

    #[test]
    fn legacy_save_without_summary_fields_loads_cleanly() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        let snap = FieldSnapshot::new();
        c.on_snapshot(&snap);
        c.game_over = Some("Every rival has fallen: your realm stands alone. Victory!".into());
        for p in c.polities.iter_mut().skip(1) {
            p.alive = false;
        }
        let mut v = serde_json::to_value(&c).unwrap();
        let obj = v.as_object_mut().unwrap();
        obj.remove("outcome");
        obj.remove("start_era");
        obj.remove("history");
        for p in obj["polities"].as_array_mut().unwrap() {
            p.as_object_mut().unwrap().remove("stats");
        }
        let mut back: Campaign = serde_json::from_value(v).expect("pre-summary save deserializes");
        back.restore_after_load(w);
        assert_eq!(back.resolved_outcome(), Some(CampaignOutcome::Victory));
        assert_eq!(back.start_era, Some(Era::Napoleonic));
        assert!(!back.history.samples.is_empty(), "synthesized at least 1 timeline point");
        assert_eq!(back.polities[0].stats.epoch_days[Era::Napoleonic.index()], Some(0.0));
    }
}
