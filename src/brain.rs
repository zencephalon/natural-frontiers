//! Embedded sandboxed WASM AI brain runtime (`wasmi`).
//!
//! Unifies shipped AI personalities (`assets/brains/*.wasm`), untrusted contest
//! bots, and live LLM-authored hot-swappable controllers behind a single
//! fog-honest, fuel-metered ABI:
//!
//! * Input: serialized [`PolityObservation`] built strictly through the polity's
//!   own fog-of-war view (`polity_sees_point`).
//! * Host imports (`env`): pure read-only terrain/geometry queries (`host_dist_km`,
//!   `host_same_landmass`, `host_has_river_between`, `host_is_land`,
//!   `host_sample_own_land`, `host_find_city_site`, `host_find_flank_pt`, `host_log`).
//! * Output: JSON array of [`BrainCommand`] mapped to [`CommandAction`] and
//!   validated through the exact same command bus humans use.

use crate::campaign::{
    destination, Campaign, PeaceTerms, ProposalKind, PursuitTarget, SupplyStatus, UnitPosture,
};
use crate::command::CommandAction;
use crate::continuum::{great_circle_km, ContinuumWorld, Era, MAX_POLITIES};
use crate::gpu_sim::FieldSnapshot;
use crate::tech::{CityBuilding, ResearchFunding, RoadTier, SiteRef, TechId};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use wasmi::{Caller, Config, Engine, Linker, Module, Store};

/// Hard per-tick WASM instruction budget (~1-2 ms in `wasmi`), preventing infinite loops.
pub const MAX_FUEL_PER_TICK: u64 = 6_000_000;
/// Cap on output JSON returned by a single brain tick (256 KB).
const MAX_OUTPUT_BYTES: usize = 256 * 1024;
/// Cap on commands executed per brain tick.
pub const MAX_COMMANDS_PER_TICK: usize = 24;

// ---------------------------------------------------------------------------
// Fog-Honest Observation Schema (serialized JSON -> WASM linear memory)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PolityObservation {
    pub day: f64,
    pub me: usize,
    pub name: String,
    pub era: String,
    pub treasury: f32,
    pub net: f32,
    pub gross: f32,
    pub harvest: f32,
    pub trade: f32,
    pub power_pct: f32,
    pub trade_pct: f32,
    pub manpower_k: f32,
    pub manpower_max_k: f32,
    pub order_cd: f32,
    pub rp_per_day: f32,
    pub active_tech: Option<String>,
    pub active_rp: f32,
    pub active_cost: f32,
    pub funding: String,
    pub researchable: Vec<ObsTech>,
    pub supremacy: Option<ObsClaim>,
    pub trade_hegemony: Option<ObsClaim>,
    pub nukes: Vec<ObsNuke>,
    pub polities: Vec<ObsPolity>,
    pub proposals: Vec<ObsProposal>,
    pub my_cities: Vec<ObsMyCity>,
    pub road_cands: Vec<ObsRoadCand>,
    pub my_armies: Vec<ObsMyArmy>,
    pub my_fleets: Vec<ObsMyFleet>,
    pub enemy_cities: Vec<ObsEnemyCity>,
    pub enemy_armies: Vec<ObsEnemyArmy>,
    pub enemy_fleets: Vec<ObsEnemyFleet>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ObsTech {
    pub tech: String,
    pub cost: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ObsClaim {
    pub polity: usize,
    pub days_left: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ObsNuke {
    pub polity: usize,
    pub pct: f32,
    pub eta: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ObsPolity {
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

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ObsProposal {
    pub id: u32,
    pub from: usize,
    pub kind: String,
    pub white: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ObsBuildOpt {
    pub b: String,
    pub cost: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ObsMyCity {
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
    pub can_build: Vec<ObsBuildOpt>,
    pub rails: Vec<u32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ObsRoadCand {
    pub from_id: u32,
    pub to_id: u32,
    pub km: f32,
    pub tier: String,
    pub cost: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ObsMyArmy {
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

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ObsMyFleet {
    pub id: u32,
    pub lat: f32,
    pub lon: f32,
    pub hull: f32,
    pub moving: bool,
    pub combat: bool,
    pub cd: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ObsEnemyCity {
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

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ObsEnemyArmy {
    pub id: u32,
    pub owner: usize,
    pub lat: f32,
    pub lon: f32,
    pub men_k: f32,
    pub mor: f32,
    pub combat: bool,
    pub embarked: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ObsEnemyFleet {
    pub id: u32,
    pub owner: usize,
    pub lat: f32,
    pub lon: f32,
    pub hull: f32,
}

/// Build a strictly fog-honest [`PolityObservation`] for polity `pid`.
pub fn build_observation(
    c: &Campaign,
    world: &ContinuumWorld,
    snap: &FieldSnapshot,
    pid: usize,
) -> PolityObservation {
    let p = &c.polities[pid];
    let power_shares = c.polity_power_shares();
    let (trade_shares, _) = c.polity_trade_shares();
    let (rb, ru, rf) = c.polity_research_rate(pid);
    let eff = c.polity_effects(pid);

    let researchable = TechId::ALL
        .iter()
        .copied()
        .filter(|&t| p.tech.can_research(t))
        .map(|t| ObsTech {
            tech: format!("{t:?}"),
            cost: t.cost_rp(),
        })
        .collect();

    let supremacy = c.supremacy.map(|cl| ObsClaim {
        polity: cl.polity,
        days_left: cl.days_left(),
    });
    let trade_hegemony = c.trade_hegemony.map(|cl| ObsClaim {
        polity: cl.polity,
        days_left: cl.days_left(),
    });
    let nukes = c
        .nuclear_programs()
        .into_iter()
        .map(|(npid, frac)| {
            let rem = (TechId::NuclearWeapons.cost_rp() * (1.0 - frac)).max(0.0);
            let (nb, nu, nf) = c.polity_research_rate(npid);
            ObsNuke {
                polity: npid,
                pct: (frac * 1000.0).round() / 10.0,
                eta: rem / (nb + nu + nf).max(0.1),
            }
        })
        .collect();

    let mut polities = Vec::with_capacity(c.polities.len());
    for (i, q) in c.polities.iter().enumerate() {
        let rel = if i == pid || c.relations.len() <= pid || c.relations[pid].len() <= i {
            "Self".to_string()
        } else {
            format!("{:?}", c.relations[pid][i].state)
        };
        let (truce, opinion, friction) = if i != pid && c.relations.len() > pid && c.relations[pid].len() > i {
            let r = &c.relations[pid][i];
            ((r.truce_until - c.sim_days).max(0.0) as f32, r.opinion, r.friction)
        } else {
            (0.0, 0.0, 0.0)
        };
        polities.push(ObsPolity {
            id: i,
            name: q.name.clone(),
            alive: q.alive,
            rel,
            truce,
            opinion,
            friction,
            power_pct: (power_shares.get(i).copied().unwrap_or(0.0) * 1000.0).round() / 10.0,
            trade_pct: (trade_shares.get(i).copied().unwrap_or(0.0) * 1000.0).round() / 10.0,
            cities: c.cities.iter().filter(|ci| ci.owner == i).count(),
            techs: q.tech.unlocked.len(),
        });
    }

    let proposals = c
        .proposals
        .iter()
        .filter(|pr| pr.to == pid)
        .map(|pr| ObsProposal {
            id: pr.id,
            from: pr.from,
            kind: match pr.kind {
                ProposalKind::Alliance => "Alliance".into(),
                ProposalKind::Peace => "Peace".into(),
                ProposalKind::Coalition(_) => "Coalition".into(),
                ProposalKind::SubsidyDemand(_) => "SubsidyDemand".into(),
            },
            white: pr.terms.is_white(),
        })
        .collect();

    let mut my_cities = Vec::new();
    let mut own_city_ids = Vec::new();
    for ci in c.cities.iter().filter(|x| x.owner == pid) {
        own_city_ids.push(ci.id);
        let can_build = CityBuilding::ALL
            .iter()
            .copied()
            .filter_map(|b| {
                c.can_build_city_upgrade(pid, ci.id, b)
                    .ok()
                    .map(|cost| ObsBuildOpt {
                        b: format!("{b:?}"),
                        cost,
                    })
            })
            .collect();
        let rails = c
            .roads
            .iter()
            .filter(|r| r.tier == RoadTier::Rail)
            .filter_map(|r| match (r.from, r.to) {
                (SiteRef::City(a), SiteRef::City(b)) if a == ci.id => Some(b),
                (SiteRef::City(a), SiteRef::City(b)) if b == ci.id => Some(a),
                _ => None,
            })
            .collect();
        my_cities.push(ObsMyCity {
            id: ci.id,
            name: ci.name.clone(),
            lat: ci.lat.to_degrees(),
            lon: ci.lon.to_degrees(),
            size: ci.size,
            port: ci.is_port(),
            capital: ci.is_capital,
            siege: ci.siege,
            unrest: ci.unrest,
            blockaded: ci.harbour.as_ref().map_or(0.0, |h| h.blockade),
            building: ci.building_in_progress.is_some() || ci.is_under_construction(),
            uni: ci.has_building(CityBuilding::University),
            fort: ci.fort_level(),
            can_build,
            rails,
        });
    }

    // Pre-vet top affordable/near-affordable road/rail candidates between own cities.
    let mut road_cands = Vec::new();
    let want_tier = if p.tech.has(TechId::Railways) {
        Some(RoadTier::Rail)
    } else if p.tech.has(TechId::ImperialRoads) {
        Some(RoadTier::Road)
    } else {
        None
    };
    if let Some(tier) = want_tier {
        for i in 0..own_city_ids.len() {
            for j in (i + 1)..own_city_ids.len() {
                let (a, b) = (own_city_ids[i], own_city_ids[j]);
                if let Ok((cost, km, _, _)) = c.can_build_road(world, pid, SiteRef::City(a), SiteRef::City(b), tier) {
                    if km <= 950.0 {
                        road_cands.push(ObsRoadCand {
                            from_id: a,
                            to_id: b,
                            km: km.round(),
                            tier: format!("{tier:?}"),
                            cost: cost.round(),
                        });
                    }
                }
            }
        }
        road_cands.sort_by(|x, y| x.cost.total_cmp(&y.cost));
        road_cands.truncate(8);
    }

    let my_armies = c
        .armies
        .iter()
        .filter(|a| a.owner == pid)
        .map(|a| {
            let (dlat, dlon) = a
                .waypoints
                .last()
                .map_or((a.lat.to_degrees(), a.lon.to_degrees()), |w| (w.0.to_degrees(), w.1.to_degrees()));
            ObsMyArmy {
                id: a.id,
                lat: a.lat.to_degrees(),
                lon: a.lon.to_degrees(),
                men_k: a.men_k,
                target_k: a.target_men_k,
                mor: a.morale,
                ent: a.entrenchment,
                sup: match a.supply {
                    SupplyStatus::Supplied(_) => "Supplied".into(),
                    SupplyStatus::Strained(_) => "Strained".into(),
                    SupplyStatus::CutOff => "CutOff".into(),
                },
                moving: !a.waypoints.is_empty() || a.pursue.is_some(),
                combat: a.in_combat,
                routing: a.is_routing(),
                embarked: a.embarked,
                mustering: a.is_mustering(),
                cd: a.order_cooldown,
                dest_lat: dlat,
                dest_lon: dlon,
            }
        })
        .collect();

    let my_fleets = c
        .fleets
        .iter()
        .filter(|f| f.owner == pid)
        .map(|f| ObsMyFleet {
            id: f.id,
            lat: f.lat.to_degrees(),
            lon: f.lon.to_degrees(),
            hull: f.strength,
            moving: !f.waypoints.is_empty() || f.pursue.is_some(),
            combat: f.in_combat,
            cd: f.order_cooldown,
        })
        .collect();

    // Strictly fog-filtered hostile units.
    let enemy_armies: Vec<ObsEnemyArmy> = c
        .armies
        .iter()
        .filter(|a| a.owner != pid && c.polity_sees_point(snap, pid, a.lat, a.lon))
        .map(|a| ObsEnemyArmy {
            id: a.id,
            owner: a.owner,
            lat: a.lat.to_degrees(),
            lon: a.lon.to_degrees(),
            men_k: a.men_k,
            mor: a.morale,
            combat: a.in_combat,
            embarked: a.embarked,
        })
        .collect();

    let enemy_fleets: Vec<ObsEnemyFleet> = c
        .fleets
        .iter()
        .filter(|f| f.owner != pid && c.polity_sees_point(snap, pid, f.lat, f.lon))
        .map(|f| ObsEnemyFleet {
            id: f.id,
            owner: f.owner,
            lat: f.lat.to_degrees(),
            lon: f.lon.to_degrees(),
            hull: f.strength,
        })
        .collect();

    let enemy_cities: Vec<ObsEnemyCity> = c
        .cities
        .iter()
        .filter(|ci| ci.owner != pid && !ci.is_under_construction())
        .map(|ci| {
            let garrison_k: f32 = enemy_armies
                .iter()
                .filter(|ea| {
                    ea.owner == ci.owner
                        && !ea.embarked
                        && great_circle_km(
                            ea.lat.to_radians(),
                            ea.lon.to_radians(),
                            ci.lat,
                            ci.lon,
                        ) <= 65.0
                })
                .map(|ea| ea.men_k)
                .sum();
            ObsEnemyCity {
                id: ci.id,
                owner: ci.owner,
                name: ci.name.clone(),
                lat: ci.lat.to_degrees(),
                lon: ci.lon.to_degrees(),
                port: ci.is_port(),
                fort: ci.fort_level(),
                uni: ci.has_building(CityBuilding::University),
                siege: ci.siege,
                garrison_k,
            }
        })
        .collect();

    PolityObservation {
        day: (c.sim_days * 10.0).round() / 10.0,
        me: pid,
        name: p.name.clone(),
        era: format!("{:?}", c.polity_era(pid)),
        treasury: p.treasury,
        net: p.net_income,
        gross: p.gross_income,
        harvest: p.harvest_income,
        trade: p.trade_income,
        power_pct: (power_shares.get(pid).copied().unwrap_or(0.0) * 1000.0).round() / 10.0,
        trade_pct: (trade_shares.get(pid).copied().unwrap_or(0.0) * 1000.0).round() / 10.0,
        manpower_k: p.manpower_avail_k,
        manpower_max_k: p.manpower_max_k,
        order_cd: eff.order_cooldown_days,
        rp_per_day: rb + ru + rf,
        active_tech: p.tech.active.map(|t| format!("{t:?}")),
        active_rp: p.tech.progress_rp,
        active_cost: p.tech.active.map_or(0.0, TechId::cost_rp),
        funding: format!("{:?}", p.tech.funding),
        researchable,
        supremacy,
        trade_hegemony,
        nukes,
        polities,
        proposals,
        my_cities,
        road_cands,
        my_armies,
        my_fleets,
        enemy_cities,
        enemy_armies,
        enemy_fleets,
    }
}

// ---------------------------------------------------------------------------
// Brain Command Schema (WASM JSON -> Campaign CommandAction)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum BrainCommand {
    OrderArmy {
        army_id: u32,
        lat: f32,
        lon: f32,
        #[serde(default = "default_true")]
        overland: bool,
        #[serde(default)]
        append: bool,
    },
    OrderFleet {
        fleet_id: u32,
        lat: f32,
        lon: f32,
        #[serde(default)]
        append: bool,
    },
    Pursue {
        unit_kind: String,
        unit_id: u32,
        target_kind: String,
        target_id: u32,
        #[serde(default = "default_true")]
        overland: bool,
    },
    Halt {
        unit_kind: String,
        unit_id: u32,
    },
    Posture {
        unit_kind: String,
        unit_id: u32,
        posture: String,
    },
    FoundCity {
        lat: f32,
        lon: f32,
    },
    RaiseArmy {
        lat: f32,
        lon: f32,
    },
    BuildFleet {
        lat: f32,
        lon: f32,
    },
    BuildUpgrade {
        city_id: u32,
        building: String,
    },
    BuildRoad {
        from_id: u32,
        to_id: u32,
        #[serde(default)]
        tier: Option<String>,
    },
    SetTech {
        tech: String,
    },
    SetFunding {
        funding: String,
    },
    DeclareWar {
        target: usize,
    },
    ProposeAlliance {
        target: usize,
    },
    BreakAlliance {
        target: usize,
    },
    ProposeCoalition {
        target: usize,
        hegemon: usize,
    },
    OfferPeace {
        target: usize,
    },
    AcceptProposal {
        proposal_id: u32,
    },
    DeclineProposal {
        proposal_id: u32,
    },
    Disband {
        unit_kind: String,
        unit_id: u32,
    },
}

fn default_true() -> bool {
    true
}

fn parse_unit_ref(kind: &str, id: u32) -> Option<PursuitTarget> {
    match kind.trim().to_ascii_lowercase().as_str() {
        "army" | "a" => Some(PursuitTarget::Army(id)),
        "fleet" | "f" => Some(PursuitTarget::Fleet(id)),
        "scout" | "s" => Some(PursuitTarget::Scout(id)),
        _ => None,
    }
}

fn parse_building_str(s: &str) -> Option<CityBuilding> {
    let k = s.trim().to_ascii_lowercase().replace([' ', '_', '-'], "");
    CityBuilding::ALL.into_iter().find(|&b| {
        let dbg = format!("{b:?}").to_ascii_lowercase();
        let lbl = b.label().to_ascii_lowercase().replace([' ', '_', '-'], "");
        k == dbg || k == lbl || k == b.short_tag().to_ascii_lowercase()
    })
}

fn parse_tech_str(s: &str) -> Option<TechId> {
    let k = s.trim().to_ascii_lowercase().replace([' ', '_', '-'], "");
    TechId::ALL.into_iter().find(|&t| {
        let dbg = format!("{t:?}").to_ascii_lowercase();
        let lbl = t.label().to_ascii_lowercase().replace([' ', '_', '-'], "");
        k == dbg || k == lbl
    })
}

fn parse_funding_str(s: &str) -> Option<ResearchFunding> {
    match s.trim().to_ascii_lowercase().as_str() {
        "none" | "0" => Some(ResearchFunding::None),
        "modest" | "low" => Some(ResearchFunding::Modest),
        "generous" | "med" | "medium" => Some(ResearchFunding::Generous),
        "crash" | "high" => Some(ResearchFunding::Crash),
        "national" | "max" => Some(ResearchFunding::National),
        _ => None,
    }
}

impl BrainCommand {
    pub fn into_command_action(self) -> Option<CommandAction> {
        match self {
            Self::OrderArmy { army_id, lat, lon, overland, append } => Some(CommandAction::OrderArmy {
                army_id,
                lat: lat.to_radians(),
                lon: lon.to_radians(),
                overland,
                append,
            }),
            Self::OrderFleet { fleet_id, lat, lon, append } => Some(CommandAction::OrderFleet {
                fleet_id,
                lat: lat.to_radians(),
                lon: lon.to_radians(),
                append,
            }),
            Self::Pursue { unit_kind, unit_id, target_kind, target_id, overland } => Some(CommandAction::OrderPursue {
                unit: parse_unit_ref(&unit_kind, unit_id)?,
                target: parse_unit_ref(&target_kind, target_id)?,
                overland,
            }),
            Self::Halt { unit_kind, unit_id } => Some(CommandAction::HaltUnit {
                unit: parse_unit_ref(&unit_kind, unit_id)?,
            }),
            Self::Posture { unit_kind, unit_id, posture } => {
                let p = match posture.trim().to_ascii_lowercase().as_str() {
                    "hold" => UnitPosture::Hold,
                    "engage" => UnitPosture::Engage,
                    _ => return None,
                };
                Some(CommandAction::SetUnitPosture {
                    unit: parse_unit_ref(&unit_kind, unit_id)?,
                    posture: p,
                })
            }
            Self::FoundCity { lat, lon } => Some(CommandAction::FoundCity {
                lat: lat.to_radians(),
                lon: lon.to_radians(),
            }),
            Self::RaiseArmy { lat, lon } => Some(CommandAction::RaiseArmy {
                lat: lat.to_radians(),
                lon: lon.to_radians(),
            }),
            Self::BuildFleet { lat, lon } => Some(CommandAction::BuildFleet {
                lat: lat.to_radians(),
                lon: lon.to_radians(),
            }),
            Self::BuildUpgrade { city_id, building } => Some(CommandAction::BuildCityUpgrade {
                city_id,
                building: parse_building_str(&building)?,
            }),
            Self::BuildRoad { from_id, to_id, tier } => {
                let t = match tier.as_deref().unwrap_or("Rail").trim().to_ascii_lowercase().as_str() {
                    "road" | "highway" => RoadTier::Road,
                    _ => RoadTier::Rail,
                };
                Some(CommandAction::BuildRoad {
                    from: SiteRef::City(from_id),
                    to: SiteRef::City(to_id),
                    tier: t,
                })
            }
            Self::SetTech { tech } => Some(CommandAction::SetActiveTech {
                tech: parse_tech_str(&tech)?,
            }),
            Self::SetFunding { funding } => Some(CommandAction::SetResearchFunding {
                funding: parse_funding_str(&funding)?,
            }),
            Self::DeclareWar { target } => Some(CommandAction::DeclareWar { target }),
            Self::ProposeAlliance { target } => Some(CommandAction::ProposeAlliance { target }),
            Self::BreakAlliance { target } => Some(CommandAction::BreakAlliance { target }),
            Self::ProposeCoalition { target, hegemon } => Some(CommandAction::ProposeCoalition { target, hegemon }),
            Self::OfferPeace { target } => Some(CommandAction::OfferTreaty {
                target,
                terms: PeaceTerms::default(),
            }),
            Self::AcceptProposal { proposal_id } => Some(CommandAction::AcceptProposal { proposal_id }),
            Self::DeclineProposal { proposal_id } => Some(CommandAction::DeclineProposal { proposal_id }),
            Self::Disband { unit_kind, unit_id } => match unit_kind.trim().to_ascii_lowercase().as_str() {
                "army" | "a" => Some(CommandAction::DisbandArmy { army_id: unit_id }),
                "fleet" | "f" => Some(CommandAction::DisbandFleet { fleet_id: unit_id }),
                "scout" | "s" => Some(CommandAction::DisbandScout { scout_id: unit_id }),
                _ => None,
            },
        }
    }
}

// ---------------------------------------------------------------------------
// Host Context & WASM Execution
// ---------------------------------------------------------------------------

struct HostCtx {
    world: *const ContinuumWorld,
    snap: *const FieldSnapshot,
    era: Era,
    pid: usize,
    engage_km: f32,
    city_coords: Vec<(f32, f32)>,
    logs: Vec<String>,
}

fn pack_latlon(lat_rad: f32, lon_rad: f32) -> i64 {
    let la = (lat_rad.to_degrees() * 10_000.0).round() as i32;
    let lo = (lon_rad.to_degrees() * 10_000.0).round() as i32;
    ((la as i64) << 32) | ((lo as u32) as i64)
}

fn bearing_rad(la1: f32, lo1: f32, la2: f32, lo2: f32) -> f32 {
    let dl = lo2 - lo1;
    let y = dl.sin() * la2.cos();
    let x = la1.cos() * la2.sin() - la1.sin() * la2.cos() * dl.cos();
    y.atan2(x)
}

fn build_linker(engine: &Engine) -> Result<Linker<HostCtx>, String> {
    let mut linker = Linker::<HostCtx>::new(engine);

    linker
        .func_wrap("env", "host_dist_km", |_: Caller<'_, HostCtx>, la1: f32, lo1: f32, la2: f32, lo2: f32| -> f32 {
            great_circle_km(la1.to_radians(), lo1.to_radians(), la2.to_radians(), lo2.to_radians())
        })
        .map_err(|e| format!("link host_dist_km: {e}"))?;

    linker
        .func_wrap("env", "host_is_land", |caller: Caller<'_, HostCtx>, lat: f32, lon: f32| -> i32 {
            let ctx = caller.data();
            let world = unsafe { &*ctx.world };
            i32::from(world.is_land(lat.to_radians(), lon.to_radians(), ctx.era))
        })
        .map_err(|e| format!("link host_is_land: {e}"))?;

    linker
        .func_wrap(
            "env",
            "host_same_landmass",
            |caller: Caller<'_, HostCtx>, la1: f32, lo1: f32, la2: f32, lo2: f32| -> i32 {
                let ctx = caller.data();
                let world = unsafe { &*ctx.world };
                let (x1, y1) = world.latlon_to_px(la1.to_radians(), lo1.to_radians());
                let (x2, y2) = world.latlon_to_px(la2.to_radians(), lo2.to_radians());
                let c1 = world.land_component(x1, y1, ctx.era);
                let c2 = world.land_component(x2, y2, ctx.era);
                i32::from(c1 != 0 && c1 == c2)
            },
        )
        .map_err(|e| format!("link host_same_landmass: {e}"))?;

    linker
        .func_wrap(
            "env",
            "host_has_river_between",
            |caller: Caller<'_, HostCtx>, la1: f32, lo1: f32, la2: f32, lo2: f32| -> i32 {
                let ctx = caller.data();
                let world = unsafe { &*ctx.world };
                i32::from(world.has_river_crossing_at_least(
                    (la1.to_radians(), lo1.to_radians()),
                    (la2.to_radians(), lo2.to_radians()),
                    1,
                ))
            },
        )
        .map_err(|e| format!("link host_has_river_between: {e}"))?;

    linker
        .func_wrap(
            "env",
            "host_sample_own_land",
            |caller: Caller<'_, HostCtx>, lat: f32, lon: f32| -> f32 {
                let ctx = caller.data();
                if ctx.pid >= MAX_POLITIES {
                    return 0.0;
                }
                let snap = unsafe { &*ctx.snap };
                snap.sample_land(lat.to_radians(), lon.to_radians())[ctx.pid]
            },
        )
        .map_err(|e| format!("link host_sample_own_land: {e}"))?;

    linker
        .func_wrap(
            "env",
            "host_find_city_site",
            |caller: Caller<'_, HostCtx>, near_lat: f32, near_lon: f32, seed: u32| -> i64 {
                let ctx = caller.data();
                let world = unsafe { &*ctx.world };
                let snap = unsafe { &*ctx.snap };
                let base_la = near_lat.to_radians();
                let base_lo = near_lon.to_radians();
                let mut best: Option<(f32, f32, f32)> = None;
                let mut st = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                for k in 0..20u32 {
                    st = st.wrapping_mul(1664525).wrapping_add(1013904223);
                    let ang = (k as f32 * 0.314159 + ((st >> 16) as f32 / 65535.0) * 0.3) % std::f32::consts::TAU;
                    let dist = 165.0 + ((st & 0xFFFF) as f32 / 65535.0) * 260.0;
                    let (la, lo) = destination(base_la, base_lo, ang, dist);
                    if !world.is_land(la, lo, ctx.era) {
                        continue;
                    }
                    let own = if ctx.pid < MAX_POLITIES {
                        snap.sample_land(la, lo)[ctx.pid]
                    } else {
                        0.0
                    };
                    if own < 0.28 {
                        continue;
                    }
                    if ctx.city_coords.iter().any(|&(cl, co)| great_circle_km(la, lo, cl, co) < 145.0) {
                        continue;
                    }
                    let fert = world.arability_at(la, lo);
                    let score = fert * 2.0 + own;
                    if best.map_or(true, |b| score > b.2) {
                        best = Some((la, lo, score));
                    }
                }
                best.map_or(0, |(la, lo, _)| pack_latlon(la, lo))
            },
        )
        .map_err(|e| format!("link host_find_city_site: {e}"))?;

    linker
        .func_wrap(
            "env",
            "host_find_flank_pt",
            |caller: Caller<'_, HostCtx>, pin_lat: f32, pin_lon: f32, tgt_lat: f32, tgt_lon: f32, sign: f32| -> i64 {
                let ctx = caller.data();
                let world = unsafe { &*ctx.world };
                let pla = pin_lat.to_radians();
                let plo = pin_lon.to_radians();
                let tla = tgt_lat.to_radians();
                let tlo = tgt_lon.to_radians();
                let (px, py) = world.latlon_to_px(pla, plo);
                let lcomp = world.land_component(px, py, ctx.era);
                let pin_brg = bearing_rad(tla, tlo, pla, plo);
                let s = if sign < 0.0 { -1.0 } else { 1.0 };
                let att_dist = (ctx.engage_km * 0.70).clamp(22.0, 29.0);
                for require_clear_bank in [true, false] {
                    for &ang_deg in &[150.0f32, 130.0, 165.0, 112.0] {
                        let brg = pin_brg + s * ang_deg.to_radians();
                        let (la, lo) = destination(tla, tlo, brg, att_dist);
                        if !world.is_land(la, lo, ctx.era) {
                            continue;
                        }
                        if lcomp != 0 {
                            let (tx, ty) = world.latlon_to_px(la, lo);
                            if world.land_component(tx, ty, ctx.era) != lcomp {
                                continue;
                            }
                        }
                        if require_clear_bank && world.has_river_crossing_at_least((la, lo), (tla, tlo), 1) {
                            continue;
                        }
                        return pack_latlon(la, lo);
                    }
                }
                0
            },
        )
        .map_err(|e| format!("link host_find_flank_pt: {e}"))?;

    linker
        .func_wrap("env", "host_log", |mut caller: Caller<'_, HostCtx>, ptr: i32, len: i32| {
            if ptr < 0 || len <= 0 || len > 512 {
                return;
            }
            let Some(mem) = caller.get_export("memory").and_then(|e| e.into_memory()) else {
                return;
            };
            let mut buf = vec![0u8; len as usize];
            if mem.read(&caller, ptr as usize, &mut buf).is_ok() {
                if let Ok(s) = String::from_utf8(buf) {
                    let logs = &mut caller.data_mut().logs;
                    if logs.len() < 8 {
                        logs.push(s);
                    }
                }
            }
        })
        .map_err(|e| format!("link host_log: {e}"))?;

    Ok(linker)
}

#[derive(Clone)]
pub struct CompiledBrain {
    pub name: String,
    pub wasm_bytes: Vec<u8>,
    module: Module,
    pub ticks: u64,
    pub total_cmds: u64,
    pub last_fuel_used: u64,
    pub last_logs: Vec<String>,
    pub last_error: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct BrainTickReport {
    pub brain_name: String,
    pub fuel_used: u64,
    pub commands: Vec<BrainCommand>,
    pub logs: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct SwapReport {
    pub brain_name: String,
    pub wasm_bytes_len: usize,
    pub dry_run_cmds: usize,
    pub dry_run_fuel: u64,
    pub dry_run_logs: Vec<String>,
}

/// Manages per-polity embedded WASM brains with atomic hot-swap and rollback.
pub struct BrainManager {
    engine: Engine,
    active: HashMap<usize, CompiledBrain>,
    previous: HashMap<usize, CompiledBrain>,
}

impl Default for BrainManager {
    fn default() -> Self {
        let mut cfg = Config::default();
        cfg.consume_fuel(true);
        Self {
            engine: Engine::new(&cfg),
            active: HashMap::new(),
            previous: HashMap::new(),
        }
    }
}

impl BrainManager {
    pub fn has_brain(&self, pid: usize) -> bool {
        self.active.contains_key(&pid)
    }

    pub fn brain_info(&self, pid: usize) -> Option<&CompiledBrain> {
        self.active.get(&pid)
    }

    pub fn remove_brain(&mut self, pid: usize) {
        self.active.remove(&pid);
        self.previous.remove(&pid);
    }

    fn execute_module(
        &self,
        module: &Module,
        obs_json: &[u8],
        c: &Campaign,
        world: &ContinuumWorld,
        snap: &FieldSnapshot,
        pid: usize,
    ) -> Result<(String, Vec<BrainCommand>, u64, Vec<String>), String> {
        let ctx = HostCtx {
            world: world as *const ContinuumWorld,
            snap: snap as *const FieldSnapshot,
            era: c.era,
            pid,
            engage_km: c.polity_effects(pid).army_engage_km,
            city_coords: c.cities.iter().map(|ci| (ci.lat, ci.lon)).collect(),
            logs: Vec::new(),
        };
        let mut store = Store::new(&self.engine, ctx);
        store
            .set_fuel(MAX_FUEL_PER_TICK)
            .map_err(|e| format!("set_fuel: {e}"))?;
        let linker = build_linker(&self.engine)?;
        let instance = linker
            .instantiate(&mut store, module)
            .map_err(|e| format!("instantiate: {e}"))?
            .start(&mut store)
            .map_err(|e| format!("start: {e}"))?;

        let mem = instance
            .get_memory(&store, "memory")
            .ok_or_else(|| "WASM brain missing exported `memory`".to_string())?;
        let alloc = instance
            .get_typed_func::<i32, i32>(&store, "alloc")
            .map_err(|e| format!("WASM brain missing `alloc(i32) -> i32`: {e}"))?;
        let tick = instance
            .get_typed_func::<(i32, i32), i64>(&store, "tick")
            .map_err(|e| format!("WASM brain missing `tick(i32, i32) -> i64`: {e}"))?;

        let mut bname = "wasm-brain".to_string();
        if let Ok(name_fn) = instance.get_typed_func::<(), i64>(&store, "brain_name") {
            if let Ok(packed) = name_fn.call(&mut store, ()) {
                let np = ((packed as u64) >> 32) as usize;
                let nl = ((packed as u64) & 0xFFFF_FFFF) as usize;
                if nl > 0 && nl <= 128 {
                    let mut nbuf = vec![0u8; nl];
                    if mem.read(&store, np, &mut nbuf).is_ok() {
                        if let Ok(s) = String::from_utf8(nbuf) {
                            let tr = s.trim();
                            if !tr.is_empty() {
                                bname = tr.to_string();
                            }
                        }
                    }
                }
            }
        }

        let obs_len = obs_json.len() as i32;
        let obs_ptr = alloc
            .call(&mut store, obs_len)
            .map_err(|e| format!("alloc({obs_len}) trapped: {e}"))?;
        if obs_ptr < 0 {
            return Err("alloc returned negative pointer".into());
        }
        mem.write(&mut store, obs_ptr as usize, obs_json)
            .map_err(|e| format!("memory write failed: {e}"))?;

        let packed = tick
            .call(&mut store, (obs_ptr, obs_len))
            .map_err(|e| format!("tick() trapped (or ran out of fuel): {e}"))?;
        let rem_fuel = store.get_fuel().unwrap_or(0);
        let fuel_used = MAX_FUEL_PER_TICK.saturating_sub(rem_fuel);

        let out_ptr = ((packed as u64) >> 32) as usize;
        let out_len = ((packed as u64) & 0xFFFF_FFFF) as usize;
        if out_len > MAX_OUTPUT_BYTES {
            return Err(format!("tick output too large ({out_len} bytes > {MAX_OUTPUT_BYTES})"));
        }
        let cmds: Vec<BrainCommand> = if out_len == 0 {
            Vec::new()
        } else {
            let mut out_buf = vec![0u8; out_len];
            mem.read(&store, out_ptr, &mut out_buf)
                .map_err(|e| format!("memory read failed: {e}"))?;
            let raw = std::str::from_utf8(&out_buf).map_err(|e| format!("output not UTF-8: {e}"))?;
            let mut parsed: Vec<BrainCommand> =
                serde_json::from_str(raw).map_err(|e| format!("output JSON parse error: {e} | raw={}", &raw[..raw.len().min(180)]))?;
            parsed.truncate(MAX_COMMANDS_PER_TICK);
            parsed
        };
        let logs = std::mem::take(&mut store.data_mut().logs);
        Ok((bname, cmds, fuel_used, logs))
    }

    /// Compile, dry-run validate against live state, and atomically hot-swap a polity's WASM brain.
    pub fn swap_brain(
        &mut self,
        pid: usize,
        wasm_bytes: Vec<u8>,
        c: &Campaign,
        world: &ContinuumWorld,
        snap: &FieldSnapshot,
    ) -> Result<SwapReport, String> {
        let module = Module::new(&self.engine, &wasm_bytes)
            .map_err(|e| format!("WASM compile failed: {e}"))?;
        let obs = build_observation(c, world, snap, pid);
        let obs_json = serde_json::to_vec(&obs).map_err(|e| format!("serialize obs: {e}"))?;
        let (bname, cmds, fuel_used, logs) = self.execute_module(&module, &obs_json, c, world, snap, pid)?;

        let report = SwapReport {
            brain_name: bname.clone(),
            wasm_bytes_len: wasm_bytes.len(),
            dry_run_cmds: cmds.len(),
            dry_run_fuel: fuel_used,
            dry_run_logs: logs.clone(),
        };
        if let Some(old) = self.active.remove(&pid) {
            self.previous.insert(pid, old);
        }
        self.active.insert(
            pid,
            CompiledBrain {
                name: bname,
                wasm_bytes,
                module,
                ticks: 0,
                total_cmds: 0,
                last_fuel_used: fuel_used,
                last_logs: logs,
                last_error: None,
            },
        );
        Ok(report)
    }

    /// Load a `.wasm` file directly from disk and validate/install it for `pid`.
    pub fn load_brain_file(
        &mut self,
        pid: usize,
        path: &Path,
        c: &Campaign,
        world: &ContinuumWorld,
        snap: &FieldSnapshot,
    ) -> Result<SwapReport, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        self.swap_brain(pid, bytes, c, world, snap)
    }

    /// Run one fog-honest tick of polity `pid`'s active WASM brain.
    /// Automatically rolls back to the previous working brain if the active brain traps.
    pub fn step_brain(
        &mut self,
        pid: usize,
        c: &Campaign,
        world: &ContinuumWorld,
        snap: &FieldSnapshot,
    ) -> Option<Result<BrainTickReport, String>> {
        let module = self.active.get(&pid)?.module.clone();
        let obs = build_observation(c, world, snap, pid);
        let obs_json = match serde_json::to_vec(&obs) {
            Ok(v) => v,
            Err(e) => return Some(Err(format!("serialize obs: {e}"))),
        };
        match self.execute_module(&module, &obs_json, c, world, snap, pid) {
            Ok((bname, cmds, fuel_used, logs)) => {
                if let Some(b) = self.active.get_mut(&pid) {
                    b.name = bname.clone();
                    b.ticks += 1;
                    b.total_cmds += cmds.len() as u64;
                    b.last_fuel_used = fuel_used;
                    b.last_logs = logs.clone();
                    b.last_error = None;
                }
                Some(Ok(BrainTickReport {
                    brain_name: bname,
                    fuel_used,
                    commands: cmds,
                    logs,
                }))
            }
            Err(err) => {
                // Automatic rollback to previous working brain on runtime trap / OOF.
                if let Some(prev) = self.previous.remove(&pid) {
                    let prev_name = prev.name.clone();
                    self.active.insert(pid, prev);
                    if let Some(b) = self.active.get_mut(&pid) {
                        b.last_error = Some(format!("Rolled back to {prev_name} after trap: {err}"));
                    }
                    Some(Err(format!("Brain trapped ({err}) — rolled back to {prev_name}")))
                } else {
                    if let Some(b) = self.active.get_mut(&pid) {
                        b.last_error = Some(err.clone());
                    }
                    Some(Err(err))
                }
            }
        }
    }
}

/// Compile a standalone Rust brain source file against `nf_sdk.rs` to a `wasm32-unknown-unknown`
/// cdylib `.wasm` binary (zero Cargo dependencies, ~0.4s compile time).
pub fn compile_rust_brain(source: &str, sdk_path: &Path) -> Result<Vec<u8>, String> {
    if !sdk_path.is_file() {
        return Err(format!("SDK not found at {}", sdk_path.display()));
    }
    let tmp = std::env::temp_dir().join(format!(
        "nf_wasm_brain_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    std::fs::create_dir_all(&tmp).map_err(|e| format!("mkdir temp: {e}"))?;
    let sdk_dst = tmp.join("nf_sdk.rs");
    let src_dst = tmp.join("brain.rs");
    let out_wasm = tmp.join("brain.wasm");
    std::fs::copy(sdk_path, &sdk_dst).map_err(|e| format!("copy sdk: {e}"))?;
    std::fs::write(&src_dst, source).map_err(|e| format!("write brain.rs: {e}"))?;

    let output = Command::new("rustc")
        .arg("--edition=2021")
        .arg("--target=wasm32-unknown-unknown")
        .arg("--crate-type=cdylib")
        .arg("-C")
        .arg("opt-level=s")
        .arg("-C")
        .arg("panic=abort")
        .arg("-C")
        .arg("strip=symbols")
        .arg(&src_dst)
        .arg("-o")
        .arg(&out_wasm)
        .output()
        .map_err(|e| format!("failed to invoke rustc: {e}"))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).to_string();
        let _ = std::fs::remove_dir_all(&tmp);
        return Err(format!("rustc compile failed:\n{stderr}"));
    }
    let bytes = std::fs::read(&out_wasm).map_err(|e| format!("read compiled wasm: {e}"))?;
    let _ = std::fs::remove_dir_all(&tmp);
    Ok(bytes)
}

/// Locate `brains/nf_sdk.rs` relative to CWD or `CARGO_MANIFEST_DIR`.
pub fn default_sdk_path() -> PathBuf {
    let local = PathBuf::from("brains/nf_sdk.rs");
    if local.is_file() {
        return local;
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("brains/nf_sdk.rs")
}

/// Locate a named personality `.wasm` under `assets/brains/<name>.wasm`.
pub fn find_brain_wasm(name_or_path: &str) -> Option<PathBuf> {
    let direct = PathBuf::from(name_or_path);
    if direct.is_file() {
        return Some(direct);
    }
    let stem = name_or_path.trim().trim_end_matches(".wasm");
    for base in [
        PathBuf::from("assets/brains"),
        Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/brains"),
    ] {
        let cand = base.join(format!("{stem}.wasm"));
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::continuum::Era;

    fn load_world() -> ContinuumWorld {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data");
        ContinuumWorld::load(&dir.join("continuum.bin"), &dir.join("overlays.bin"))
            .expect("load world data")
    }

    #[test]
    fn wasm_brains_compile_load_and_step_cleanly() {
        let world = load_world();
        let snap = FieldSnapshot::new();
        let mut c = Campaign::new_for_player(&world, Era::Napoleonic, "Europe & Med", 0);

        // Compile napoleon.rs directly from Rust source and hot-swap onto polity 1 (Britain).
        let sdk = default_sdk_path();
        let nap_src = std::fs::read_to_string(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("brains/napoleon.rs"),
        )
        .expect("read napoleon.rs");
        let wasm = compile_rust_brain(&nap_src, &sdk).expect("compile napoleon.rs");
        let rep = c
            .load_wasm_brain(1, wasm, &world, &snap)
            .expect("load compiled napoleon brain");
        assert!(rep.brain_name.contains("Napoleon"), "got {}", rep.brain_name);
        assert!(rep.dry_run_fuel > 0 && rep.dry_run_fuel < MAX_FUEL_PER_TICK);
        assert!(c.has_wasm_brain(1));

        // Load all 3 shipped .wasm personalities via NF_AI_BRAINS spec.
        let msgs = c.apply_wasm_brains_from_spec(
            &world,
            &snap,
            "Britain:nelson,Russia:bismarck,Austria:napoleon",
        );
        assert!(msgs.iter().all(|m| !m.contains("failed") && !m.contains("not found")), "{msgs:?}");
        assert!(c.wasm_brain_name(1).unwrap_or("").contains("Nelson"));

        // Step the campaign for several days so each WASM brain ticks and issues commands.
        for _ in 0..40 {
            c.tick(0.5, &world, &snap);
        }
        // Nelson / Bismarck / Napoleon should all have selected active tech or built upgrades.
        let any_tech = [1usize, 2, 3]
            .iter()
            .any(|&pid| c.polities.get(pid).is_some_and(|p| p.tech.active.is_some()));
        assert!(any_tech, "WASM brains should select opening tech");
    }

    #[test]
    fn observation_is_strictly_fog_honest() {
        let world = load_world();
        let snap = FieldSnapshot::new();
        let mut c = Campaign::new_for_player(&world, Era::Napoleonic, "Europe & Med", 0);
        // Find an enemy army far from France (polity 0) and ensure it is hidden from fog.
        let far_enemy = c
            .armies
            .iter()
            .find(|a| a.owner != 0 && !c.polity_sees_point(&snap, 0, a.lat, a.lon))
            .map(|a| a.id);
        let far_id = far_enemy.expect("should have at least one fog-hidden enemy army");
        let obs = build_observation(&c, &world, &snap, 0);
        assert!(
            !obs.enemy_armies.iter().any(|a| a.id == far_id),
            "fog-hidden enemy army #{far_id} leaked into PolityObservation!"
        );
        // Place that enemy army right next to Paris (polity 0 capital) -> must now appear!
        let (plat, plon) = c
            .cities
            .iter()
            .find(|ci| ci.owner == 0 && ci.is_capital)
            .map(|ci| (ci.lat, ci.lon))
            .unwrap();
        if let Some(a) = c.armies.iter_mut().find(|a| a.id == far_id) {
            a.lat = plat + 0.002;
            a.lon = plon + 0.002;
        }
        let obs2 = build_observation(&c, &world, &snap, 0);
        assert!(
            obs2.enemy_armies.iter().any(|a| a.id == far_id),
            "visible enemy army #{far_id} near Paris should appear in PolityObservation"
        );
    }

    #[test]
    fn fuel_exhaustion_rejected_and_runtime_trap_rolls_back() {
        let world = load_world();
        let snap = FieldSnapshot::new();
        let mut c = Campaign::new_for_player(&world, Era::Napoleonic, "Europe & Med", 0);
        let sdk = default_sdk_path();

        // 1. Load a valid working brain first.
        let good_src = r#"
mod nf_sdk;
use nf_sdk::*;
export_brain!("Good Brain", decide);
fn decide(_obs: &Obs, _out: &mut CmdBuf) {}
"#;
        let good_wasm = compile_rust_brain(good_src, &sdk).expect("compile good");
        c.load_wasm_brain(1, good_wasm, &world, &snap).expect("load good");
        assert_eq!(c.wasm_brain_name(1), Some("Good Brain"));

        // 2. An infinite-loop brain must fail dry-run due to fuel exhaustion and NOT replace Good Brain.
        let loop_src = r#"
mod nf_sdk;
use nf_sdk::*;
export_brain!("Infinite Loop", decide);
fn decide(_obs: &Obs, _out: &mut CmdBuf) {
    let mut x: u64 = 1;
    loop { x = x.wrapping_add(1); std::hint::black_box(x); }
}
"#;
        let loop_wasm = compile_rust_brain(loop_src, &sdk).expect("compile loop");
        let err = c.load_wasm_brain(1, loop_wasm, &world, &snap).unwrap_err();
        assert!(
            err.to_lowercase().contains("fuel") || err.to_lowercase().contains("dry-run"),
            "unexpected err: {err}"
        );
        assert_eq!(c.wasm_brain_name(1), Some("Good Brain"));

        // 3. A time-bomb brain that passes Day 0 dry-run but panics after Day 5 must auto-rollback!
        let bomb_src = r#"
mod nf_sdk;
use nf_sdk::*;
export_brain!("Time Bomb", decide);
fn decide(obs: &Obs, _out: &mut CmdBuf) {
    if obs.day > 5.0 { panic!("boom"); }
}
"#;
        let bomb_wasm = compile_rust_brain(bomb_src, &sdk).expect("compile bomb");
        c.load_wasm_brain(1, bomb_wasm, &world, &snap).expect("load bomb on Day 0");
        assert_eq!(c.wasm_brain_name(1), Some("Time Bomb"));

        c.sim_days = 10.0;
        c.step_wasm_brain(&world, &snap, 1);
        assert_eq!(
            c.wasm_brain_name(1),
            Some("Good Brain"),
            "runtime trap must roll back to previous working brain!"
        );
    }
}
