//! Typed player command bus, authoritative validation, and fixed-step clock.
//!
//! Every player-initiated mutation of [`Campaign`] flows through
//! [`PlayerCommand`] -> [`Campaign::apply_command`]. Local single-player runs
//! this directly in-process; online multiplayer serializes the same
//! [`PlayerCommand`] over QUIC to the host and returns [`CommandAck`] (or an
//! error string) back to the sender.

use crate::campaign::{fmt_men, Campaign, PeaceTerms, PursuitTarget, UnitPosture, CITY_BUILD_DAYS, SCOUT_MEN_K};
use crate::continuum::ContinuumWorld;
use crate::gpu_sim::FieldSnapshot;
use crate::tech::{CityBuilding, ResearchFunding, RoadTier, SiteRef, TechId};
use serde::{Deserialize, Serialize};
use std::f32::consts::{FRAC_PI_2, PI};

/// Fixed simulation step in simulated days (`1/20` day = 20 ticks per sim-day,
/// 30 Hz at `1x` speed where `1x = 1.5` sim-days/s).
pub const FIXED_TICK_DAYS: f32 = 0.05;
/// Cap fixed ticks executed in a single frame to avoid spiral-of-death on hitches.
pub const MAX_TICKS_PER_FRAME: u32 = 16;
/// Max UTF-8 characters stored for an allied war target label.
pub const MAX_WAR_TARGET_LABEL_CHARS: usize = 80;

/// Envelope for every player-issued command.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlayerCommand {
    /// Polity issuing the command.
    pub actor: usize,
    /// Client-monotonic sequence number for ack matching and idempotency.
    pub seq: u32,
    pub action: CommandAction,
}

impl PlayerCommand {
    pub fn new(actor: usize, seq: u32, action: CommandAction) -> Self {
        Self { actor, seq, action }
    }
}

/// Every mutating action a human (or external agent) can issue to [`Campaign`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum CommandAction {
    // --- Capital placement ---
    FoundCustomCapital { lat: f32, lon: f32 },

    // --- Unit movement & pursuit ---
    OrderArmy {
        army_id: u32,
        lat: f32,
        lon: f32,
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
    OrderScout {
        scout_id: u32,
        lat: f32,
        lon: f32,
        overland: bool,
        #[serde(default)]
        append: bool,
    },
    OrderPursue { unit: PursuitTarget, target: PursuitTarget, overland: bool },

    // --- Unit management ---
    HaltUnit { unit: PursuitTarget },
    SetUnitPosture { unit: PursuitTarget, posture: UnitPosture },
    SplitArmy { army_id: u32, frac: f32 },
    MergeArmy { into: u32, other: u32 },
    CombineArmies { army_ids: Vec<u32> },
    DisbandArmy { army_id: u32 },
    DisbandFleet { fleet_id: u32 },
    DisbandScout { scout_id: u32 },

    // --- Founding & military recruitment ---
    FoundCity { lat: f32, lon: f32 },
    RaiseArmy { lat: f32, lon: f32 },
    SetArmyMusterPaused { army_id: u32, paused: bool },
    DeployMusteringArmy { army_id: u32 },
    CancelArmyMuster { army_id: u32 },
    BuildFleet { lat: f32, lon: f32 },
    RaiseScout { lat: f32, lon: f32 },

    // --- City upgrades & corridors ---
    BuildCityUpgrade { city_id: u32, building: CityBuilding },
    CancelCityUpgrade { city_id: u32 },
    CancelQueuedCityUpgrade { city_id: u32, queue_idx: usize },
    DemolishCityUpgrade { city_id: u32, building: CityBuilding },
    BuildRoad { from: SiteRef, to: SiteRef, tier: RoadTier },
    CancelRoadConstruction { road_id: u32 },

    // --- Research ---
    SetActiveTech { tech: TechId },
    SetResearchFunding { funding: ResearchFunding },

    // --- Diplomacy & coalition coordination ---
    DeclareWar { target: usize },
    ProposeAlliance { target: usize },
    ProposeCoalition { target: usize, hegemon: usize },
    OfferPeace { target: usize },
    OfferTreaty { target: usize, terms: PeaceTerms },
    BreakAlliance { target: usize },
    SendSubsidy { target: usize },
    AcceptProposal { proposal_id: u32 },
    DeclineProposal { proposal_id: u32 },
    CancelProposal { proposal_id: u32 },
    SetWarTarget { lat: f32, lon: f32, label: String },
    ClearWarTarget,

    // --- Match lifecycle ---
    Resign,
}

impl CommandAction {
    /// Short snake_case telemetry event tag for `events.jsonl`.
    pub fn telemetry_tag(&self) -> &'static str {
        match self {
            CommandAction::FoundCustomCapital { .. } => "found_capital",
            CommandAction::OrderArmy { overland: true, .. } => "order_army_overland",
            CommandAction::OrderArmy { overland: false, .. } => "order_army",
            CommandAction::OrderFleet { .. } => "order_fleet",
            CommandAction::OrderScout { overland: true, .. } => "order_scout_overland",
            CommandAction::OrderScout { overland: false, .. } => "order_scout",
            CommandAction::OrderPursue { overland: true, .. } => "pursue_overland",
            CommandAction::OrderPursue { overland: false, .. } => "pursue",
            CommandAction::HaltUnit { .. } => "halt_units",
            CommandAction::SetUnitPosture { .. } => "set_posture",
            CommandAction::SplitArmy { .. } => "split_army",
            CommandAction::MergeArmy { .. } => "merge_army",
            CommandAction::CombineArmies { .. } => "combine_armies",
            CommandAction::DisbandArmy { .. } => "disband_army",
            CommandAction::DisbandFleet { .. } => "disband_fleet",
            CommandAction::DisbandScout { .. } => "disband_scout",
            CommandAction::FoundCity { .. } => "found_city",
            CommandAction::RaiseArmy { .. } => "raise_army",
            CommandAction::SetArmyMusterPaused { .. } => "army_muster_pause",
            CommandAction::DeployMusteringArmy { .. } => "deploy_mustering_army",
            CommandAction::CancelArmyMuster { .. } => "cancel_army_muster",
            CommandAction::BuildFleet { .. } => "build_fleet",
            CommandAction::RaiseScout { .. } => "raise_scout",
            CommandAction::BuildCityUpgrade { .. } => "build_city_upgrade",
            CommandAction::CancelCityUpgrade { .. } => "cancel_city_upgrade",
            CommandAction::CancelQueuedCityUpgrade { .. } => "cancel_queued_city_upgrade",
            CommandAction::DemolishCityUpgrade { .. } => "demolish_city_upgrade",
            CommandAction::BuildRoad { .. } => "build_road",
            CommandAction::CancelRoadConstruction { .. } => "cancel_road_construction",
            CommandAction::SetActiveTech { .. } => "research_tech",
            CommandAction::SetResearchFunding { .. } => "research_funding",
            CommandAction::DeclareWar { .. }
            | CommandAction::ProposeAlliance { .. }
            | CommandAction::ProposeCoalition { .. }
            | CommandAction::OfferPeace { .. }
            | CommandAction::OfferTreaty { .. }
            | CommandAction::BreakAlliance { .. }
            | CommandAction::SendSubsidy { .. }
            | CommandAction::AcceptProposal { .. }
            | CommandAction::DeclineProposal { .. }
            | CommandAction::CancelProposal { .. }
            | CommandAction::SetWarTarget { .. }
            | CommandAction::ClearWarTarget => "diplomacy",
            CommandAction::Resign => "campaign_resigned",
        }
    }
}

/// Structured result returned on successful command execution.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CommandAck {
    pub seq: u32,
    pub message: String,
    pub payload: AckPayload,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum AckPayload {
    None,
    CityFounded {
        city_id: u32,
        is_coastal: bool,
    },
    ArmyRaised {
        army_id: u32,
    },
    FleetBuilt {
        fleet_id: u32,
    },
    ScoutRaised {
        scout_id: u32,
    },
    ArmySplit {
        new_army_id: u32,
    },
    ArmyMerged {
        men_k: f32,
    },
    ArmiesCombined {
        lead_name: String,
        lead_men_k: f32,
        merged_count: usize,
        rallying_count: usize,
        survivors: Vec<u32>,
    },
    UnitDisbanded {
        returned_k: f32,
    },
    /// Whether an idempotent toggle (`HaltUnit`, `SetUnitPosture`) changed state.
    Changed(bool),
}

// ---------------------------------------------------------------------------
// Fixed-timestep simulation accumulator
// ---------------------------------------------------------------------------

/// Decouples deterministic simulation ticks (`FIXED_TICK_DAYS`) from variable
/// render frame rates.
#[derive(Clone, Copy, Debug)]
pub struct FixedStepClock {
    step_days: f32,
    max_ticks_per_frame: u32,
    accum_days: f32,
    total_ticks: u64,
}

impl Default for FixedStepClock {
    fn default() -> Self {
        Self::new(FIXED_TICK_DAYS, MAX_TICKS_PER_FRAME)
    }
}

impl FixedStepClock {
    pub fn new(step_days: f32, max_ticks_per_frame: u32) -> Self {
        Self {
            step_days: step_days.max(1e-4),
            max_ticks_per_frame: max_ticks_per_frame.max(1),
            accum_days: 0.0,
            total_ticks: 0,
        }
    }

    pub fn step_days(&self) -> f32 {
        self.step_days
    }

    pub fn total_ticks(&self) -> u64 {
        self.total_ticks
    }

    pub fn remainder_days(&self) -> f32 {
        self.accum_days
    }

    /// Clear fractional carryover (call on pause, restart, or save load).
    pub fn reset_remainder(&mut self) {
        self.accum_days = 0.0;
    }

    /// Reset both carryover and tick counter (call on new campaign or load).
    pub fn reset(&mut self) {
        self.accum_days = 0.0;
        self.total_ticks = 0;
    }

    /// Feed `delta_sim_days` elapsed this frame and return how many fixed ticks
    /// of length [`Self::step_days`] should execute right now.
    pub fn consume(&mut self, delta_sim_days: f32) -> u32 {
        if !delta_sim_days.is_finite() || delta_sim_days <= 0.0 {
            return 0;
        }
        let max_backlog = self.step_days * self.max_ticks_per_frame as f32;
        self.accum_days = (self.accum_days + delta_sim_days).min(max_backlog);
        let ticks = ((self.accum_days / self.step_days).floor() as u32).min(self.max_ticks_per_frame);
        self.accum_days = (self.accum_days - ticks as f32 * self.step_days).max(0.0);
        self.total_ticks = self.total_ticks.saturating_add(ticks as u64);
        ticks
    }

    /// Feed `delta_sim_days` into the accumulator (clamped to `max_ticks_per_frame`)
    /// and return how many ticks are ready to run this frame. Pair with
    /// [`Self::commit_tick`] after each executed tick so a wall-clock frame budget
    /// can stop early cleanly without miscounting `total_ticks`.
    pub fn prepare(&mut self, delta_sim_days: f32) -> u32 {
        if !delta_sim_days.is_finite() || delta_sim_days <= 0.0 {
            return 0;
        }
        let max_backlog = self.step_days * self.max_ticks_per_frame as f32;
        self.accum_days = (self.accum_days + delta_sim_days).min(max_backlog);
        ((self.accum_days / self.step_days).floor() as u32).min(self.max_ticks_per_frame)
    }

    /// Consume one executed fixed tick from the accumulator.
    pub fn commit_tick(&mut self) {
        self.accum_days = (self.accum_days - self.step_days).max(0.0);
        self.total_ticks = self.total_ticks.saturating_add(1);
    }
}

// ---------------------------------------------------------------------------
// Input sanitization & authoritative command execution
// ---------------------------------------------------------------------------

fn validate_lat_lon(lat: f32, lon: f32) -> Result<(), String> {
    if !lat.is_finite() || !lon.is_finite() {
        return Err("Coordinates must be finite".into());
    }
    if lat.abs() > FRAC_PI_2 + 1e-3 || lon.abs() > PI + 1e-3 {
        return Err("Coordinates out of geographic range".into());
    }
    Ok(())
}

impl Campaign {
    fn require_live_actor(&self, actor: usize) -> Result<(), String> {
        let p = self.polities.get(actor).ok_or_else(|| format!("Unknown polity {actor}"))?;
        if !p.alive {
            return Err(format!("{} has fallen", p.name));
        }
        Ok(())
    }

    fn require_live_rival(&self, actor: usize, target: usize) -> Result<(), String> {
        if target == actor {
            return Err("Cannot target your own realm".into());
        }
        let p = self.polities.get(target).ok_or_else(|| format!("Unknown polity {target}"))?;
        if !p.alive {
            return Err(format!("{} has fallen", p.name));
        }
        Ok(())
    }

    fn require_unit_owner(&self, actor: usize, unit: PursuitTarget) -> Result<(), String> {
        let (owner, _, _, _, _) = self.target_info(unit).ok_or_else(|| match unit {
            PursuitTarget::Army(_) => "No such army".to_string(),
            PursuitTarget::Fleet(_) => "No such fleet".to_string(),
            PursuitTarget::Scout(_) => "No such scouts".to_string(),
        })?;
        if owner != actor {
            return Err(match unit {
                PursuitTarget::Army(_) => "That army is not yours".to_string(),
                PursuitTarget::Fleet(_) => "That fleet is not yours".to_string(),
                PursuitTarget::Scout(_) => "Those scouts are not yours".to_string(),
            });
        }
        Ok(())
    }

    /// Validate and execute a [`PlayerCommand`] on this campaign.
    ///
    /// Enforces coordinate sanity, actor liveness, strict unit/city/proposal
    /// ownership, and fog-honest target visibility for every polity.
    pub fn apply_command(
        &mut self,
        world: &ContinuumWorld,
        snap: &FieldSnapshot,
        cmd: PlayerCommand,
    ) -> Result<CommandAck, String> {
        let PlayerCommand { actor, seq, action } = cmd;
        let ack = |message: String, payload: AckPayload| Ok(CommandAck { seq, message, payload });

        match action {
            CommandAction::FoundCustomCapital { lat, lon } => {
                validate_lat_lon(lat, lon)?;
                self.found_custom_capital(world, lat, lon)?;
                return ack("Capital founded".into(), AckPayload::None);
            }
            CommandAction::Resign => {
                if !self.observer {
                    self.require_live_actor(actor)?;
                }
                self.resign_polity(actor);
                return ack("Campaign concluded".into(), AckPayload::None);
            }
            _ => {}
        }

        if self.awaiting_capital {
            return Err("Found a capital first".into());
        }
        if self.game_over.is_some() {
            return Err("Campaign has already concluded".into());
        }
        self.require_live_actor(actor)?;

        match action {
            CommandAction::FoundCustomCapital { .. } | CommandAction::Resign => unreachable!(),

            CommandAction::OrderArmy { army_id, lat, lon, overland, append } => {
                validate_lat_lon(lat, lon)?;
                self.require_unit_owner(actor, PursuitTarget::Army(army_id))?;
                if append {
                    self.order_army_append(world, army_id, lat, lon, overland)?;
                    ack("Waypoint queued".into(), AckPayload::None)
                } else if overland {
                    self.order_army_overland(world, army_id, lat, lon)?;
                    ack("Army ordered".into(), AckPayload::None)
                } else {
                    self.order_army(world, army_id, lat, lon)?;
                    ack("Army ordered".into(), AckPayload::None)
                }
            }

            CommandAction::OrderFleet { fleet_id, lat, lon, append } => {
                validate_lat_lon(lat, lon)?;
                self.require_unit_owner(actor, PursuitTarget::Fleet(fleet_id))?;
                if append {
                    self.order_fleet_append(world, fleet_id, lat, lon)?;
                    ack("Waypoint queued".into(), AckPayload::None)
                } else {
                    self.order_fleet(world, fleet_id, lat, lon)?;
                    ack("Fleet ordered".into(), AckPayload::None)
                }
            }

            CommandAction::OrderScout { scout_id, lat, lon, overland, append } => {
                validate_lat_lon(lat, lon)?;
                self.require_unit_owner(actor, PursuitTarget::Scout(scout_id))?;
                if append {
                    self.order_scout_append(world, scout_id, lat, lon, overland)?;
                    ack("Waypoint queued".into(), AckPayload::None)
                } else if overland {
                    self.order_scout_overland(world, scout_id, lat, lon)?;
                    ack("Scouts ordered".into(), AckPayload::None)
                } else {
                    self.order_scout(world, scout_id, lat, lon)?;
                    ack("Scouts ordered".into(), AckPayload::None)
                }
            }

            CommandAction::OrderPursue { unit, target, overland } => {
                self.require_unit_owner(actor, unit)?;
                let (towner, la, lo, tname, _) = self.target_info(target).ok_or("That unit no longer exists")?;
                let tname = tname.to_string();
                if towner == actor {
                    return Err("Cannot pursue your own units".into());
                }
                if !self.polity_sees_point(snap, actor, la, lo) {
                    return Err(format!("{tname} is not in sight"));
                }
                let msg = match (unit, target) {
                    (PursuitTarget::Fleet(id), _) => self.order_fleet_pursue(world, id, target)?,
                    (PursuitTarget::Army(id), PursuitTarget::Army(_) | PursuitTarget::Scout(_)) => {
                        if overland {
                            self.order_army_pursue_overland(world, id, target)?
                        } else {
                            self.order_army_pursue(world, id, target)?
                        }
                    }
                    (PursuitTarget::Army(_), PursuitTarget::Fleet(_)) => {
                        return Err("Armies cannot chase fleets: select a squadron".into());
                    }
                    (PursuitTarget::Scout(id), _) => {
                        if overland {
                            self.order_scout_pursue_overland(world, id, target)?
                        } else {
                            self.order_scout_pursue(world, id, target)?
                        }
                    }
                };
                ack(msg, AckPayload::None)
            }

            CommandAction::HaltUnit { unit } => {
                self.require_unit_owner(actor, unit)?;
                let changed = self.halt_unit(unit);
                let msg = if changed { "Unit halted" } else { "Already holding position" };
                ack(msg.into(), AckPayload::Changed(changed))
            }

            CommandAction::SetUnitPosture { unit, posture } => {
                if !matches!(unit, PursuitTarget::Army(_) | PursuitTarget::Fleet(_)) {
                    return Err("Select an Army or Fleet to change posture".into());
                }
                self.require_unit_owner(actor, unit)?;
                let changed = self.set_unit_posture(unit, posture);
                let lbl = posture.label();
                let msg = if changed {
                    format!("Posture set to {lbl}")
                } else {
                    format!("Already in {lbl} posture")
                };
                ack(msg, AckPayload::Changed(changed))
            }

            CommandAction::SplitArmy { army_id, frac } => {
                if !frac.is_finite() || !(0.05..=0.95).contains(&frac) {
                    return Err("Split fraction must be between 0.05 and 0.95".into());
                }
                self.require_unit_owner(actor, PursuitTarget::Army(army_id))?;
                let orig_name = self.army(army_id).map(|a| a.name.clone()).unwrap_or_default();
                let new_id = self.split_army(army_id, frac)?;
                let msg = if let Some(child) = self.army(new_id) {
                    format!(
                        "Split {orig_name} > {} ({} men) — new detachment selected",
                        child.name,
                        fmt_men(child.men_k)
                    )
                } else {
                    format!("Split {orig_name}")
                };
                ack(msg, AckPayload::ArmySplit { new_army_id: new_id })
            }

            CommandAction::MergeArmy { into, other } => {
                self.require_unit_owner(actor, PursuitTarget::Army(into))?;
                self.require_unit_owner(actor, PursuitTarget::Army(other))?;
                let an = self.army(into).map(|a| a.name.clone()).unwrap_or_default();
                let bn = self.army(other).map(|a| a.name.clone()).unwrap_or_default();
                let men_k = self.merge_army(into, other)?;
                ack(format!("{bn} merged into {an}: {} men", fmt_men(men_k)), AckPayload::ArmyMerged { men_k })
            }

            CommandAction::CombineArmies { army_ids } => {
                if army_ids.len() < 2 {
                    return Err("Select at least two armies to combine".into());
                }
                for &id in &army_ids {
                    self.require_unit_owner(actor, PursuitTarget::Army(id))?;
                }
                let out = self.combine_armies(world, &army_ids)?;
                let msg = match (out.merged_count, out.rallying_count) {
                    (m, 0) => format!("Combined into {} ({} men, {m} merged)", out.lead_name, fmt_men(out.lead_men_k)),
                    (0, r) => format!("{r} {} marching to merge into {}", if r == 1 { "army" } else { "armies" }, out.lead_name),
                    (m, r) => format!("{m} merged into {}; {r} marching to join", out.lead_name),
                };
                ack(
                    msg,
                    AckPayload::ArmiesCombined {
                        lead_name: out.lead_name,
                        lead_men_k: out.lead_men_k,
                        merged_count: out.merged_count,
                        rallying_count: out.rallying_count,
                        survivors: out.survivors,
                    },
                )
            }

            CommandAction::DisbandArmy { army_id } => {
                self.require_unit_owner(actor, PursuitTarget::Army(army_id))?;
                let name = self.army(army_id).map(|a| a.name.clone()).unwrap_or_default();
                let k = self.disband_army(snap, army_id)?;
                let msg = if k > 0.0 {
                    format!("{name} disbanded: ~{} men return home", fmt_men(k))
                } else {
                    format!("{name} disbanded behind enemy lines")
                };
                ack(msg, AckPayload::UnitDisbanded { returned_k: k })
            }

            CommandAction::DisbandFleet { fleet_id } => {
                self.require_unit_owner(actor, PursuitTarget::Fleet(fleet_id))?;
                let name = self.fleet(fleet_id).map(|f| f.name.clone()).unwrap_or_default();
                let k = self.disband_fleet(snap, fleet_id)?;
                let msg = if k > 0.0 {
                    format!("{name} decommissioned: ~{} sailors return home", fmt_men(k))
                } else {
                    format!("{name} scuttled far from port")
                };
                ack(msg, AckPayload::UnitDisbanded { returned_k: k })
            }

            CommandAction::DisbandScout { scout_id } => {
                self.require_unit_owner(actor, PursuitTarget::Scout(scout_id))?;
                let name = self.scout(scout_id).map(|s| s.name.clone()).unwrap_or_default();
                let k = self.disband_scout(snap, scout_id)?;
                let msg = if k > 0.0 {
                    format!("{name} recalled: ~{} riders return home", fmt_men(k))
                } else {
                    format!("{name} disbanded far from home")
                };
                ack(msg, AckPayload::UnitDisbanded { returned_k: k })
            }

            CommandAction::FoundCity { lat, lon } => {
                validate_lat_lon(lat, lon)?;
                let is_coastal = self.coastal_water_for(world, lat, lon).is_some();
                let city_id = self.found_city(world, snap, actor, lat, lon)?;
                let msg = if is_coastal {
                    format!("Founding coastal port city ({CITY_BUILD_DAYS:.0} d)")
                } else {
                    format!("Founding city ({CITY_BUILD_DAYS:.0} d)")
                };
                ack(msg, AckPayload::CityFounded { city_id, is_coastal })
            }

            CommandAction::RaiseArmy { lat, lon } => {
                validate_lat_lon(lat, lon)?;
                let army_id = self.try_raise_army(world, snap, actor, lat, lon)?;
                let msg = if let Some(a) = self.army(army_id) {
                    let tgt = a.muster.map_or(a.men_k, |m| m.target_men_k);
                    format!("Muster started: {} (target {})", a.name, fmt_men(tgt))
                } else {
                    "Muster started".into()
                };
                ack(msg, AckPayload::ArmyRaised { army_id })
            }

            CommandAction::SetArmyMusterPaused { army_id, paused } => {
                let msg = self.set_army_muster_paused(actor, army_id, paused)?;
                ack(msg, AckPayload::None)
            }

            CommandAction::DeployMusteringArmy { army_id } => {
                let msg = self.deploy_mustering_army(actor, army_id)?;
                ack(msg, AckPayload::None)
            }

            CommandAction::CancelArmyMuster { army_id } => {
                let msg = self.cancel_army_muster(actor, army_id, snap)?;
                ack(msg, AckPayload::None)
            }

            CommandAction::BuildFleet { lat, lon } => {
                validate_lat_lon(lat, lon)?;
                let fleet_id = self.try_build_fleet(world, snap, actor, lat, lon)?;
                let msg = if let Some(f) = self.fleet(fleet_id) {
                    format!("{} launched: {} sailors", f.name, fmt_men(f.crew_k()))
                } else {
                    "Fleet launched".into()
                };
                ack(msg, AckPayload::FleetBuilt { fleet_id })
            }

            CommandAction::RaiseScout { lat, lon } => {
                validate_lat_lon(lat, lon)?;
                let scout_id = self.try_raise_scout(world, snap, actor, lat, lon)?;
                let msg = if let Some(s) = self.scout(scout_id) {
                    let vis = self.unit_vision_km(PursuitTarget::Scout(scout_id), s.lat, s.lon);
                    format!("{} ride out ({} riders, {vis:.0} km sight)", s.name, fmt_men(SCOUT_MEN_K))
                } else {
                    "Scouts raised".into()
                };
                ack(msg, AckPayload::ScoutRaised { scout_id })
            }

            CommandAction::BuildCityUpgrade { city_id, building } => {
                let msg = self.build_city_upgrade(actor, city_id, building)?;
                ack(msg, AckPayload::None)
            }

            CommandAction::CancelCityUpgrade { city_id } => {
                let msg = self.cancel_city_upgrade(actor, city_id)?;
                ack(msg, AckPayload::None)
            }

            CommandAction::CancelQueuedCityUpgrade { city_id, queue_idx } => {
                let msg = self.cancel_queued_city_upgrade(actor, city_id, queue_idx)?;
                ack(msg, AckPayload::None)
            }

            CommandAction::DemolishCityUpgrade { city_id, building } => {
                let msg = self.demolish_building(actor, city_id, building)?;
                ack(msg, AckPayload::None)
            }

            CommandAction::BuildRoad { from, to, tier } => {
                let msg = self.build_road(world, actor, from, to, tier)?;
                ack(msg, AckPayload::None)
            }

            CommandAction::CancelRoadConstruction { road_id } => {
                let msg = self.cancel_road_construction(world, actor, road_id)?;
                ack(msg, AckPayload::None)
            }

            CommandAction::SetActiveTech { tech } => {
                let msg = self.set_active_tech(actor, tech)?;
                ack(msg, AckPayload::None)
            }

            CommandAction::SetResearchFunding { funding } => {
                self.set_research_funding(actor, funding);
                ack(
                    format!("Research patronage set to {} (+{:.1} RP/d)", funding.label(), funding.bonus_rp_per_day()),
                    AckPayload::None,
                )
            }

            CommandAction::DeclareWar { target } => {
                self.require_live_rival(actor, target)?;
                let msg = self.declare_war(actor, target)?;
                ack(msg, AckPayload::None)
            }

            CommandAction::ProposeAlliance { target } => {
                self.require_live_rival(actor, target)?;
                let msg = self.propose_alliance(actor, target)?;
                ack(msg, AckPayload::None)
            }

            CommandAction::ProposeCoalition { target, hegemon } => {
                self.require_live_rival(actor, target)?;
                self.require_live_rival(actor, hegemon)?;
                let msg = self.propose_coalition(actor, target, hegemon)?;
                ack(msg, AckPayload::None)
            }

            CommandAction::OfferPeace { target } => {
                self.require_live_rival(actor, target)?;
                let msg = self.offer_peace(actor, target)?;
                ack(msg, AckPayload::None)
            }

            CommandAction::OfferTreaty { target, terms } => {
                self.require_live_rival(actor, target)?;
                let msg = self.propose_peace(actor, target, terms)?;
                ack(msg, AckPayload::None)
            }

            CommandAction::BreakAlliance { target } => {
                self.require_live_rival(actor, target)?;
                let msg = self.break_alliance(actor, target)?;
                ack(msg, AckPayload::None)
            }

            CommandAction::SendSubsidy { target } => {
                self.require_live_rival(actor, target)?;
                let msg = self.send_subsidy(actor, target)?;
                ack(msg, AckPayload::None)
            }

            CommandAction::AcceptProposal { proposal_id } => {
                let prop = self.proposals.iter().find(|p| p.id == proposal_id).ok_or("Dispatch expired")?;
                if prop.to != actor {
                    return Err("That diplomatic dispatch is not addressed to your realm".into());
                }
                let msg = self.accept_proposal(proposal_id)?;
                ack(msg, AckPayload::None)
            }

            CommandAction::DeclineProposal { proposal_id } => {
                let prop = self.proposals.iter().find(|p| p.id == proposal_id).ok_or("Dispatch expired")?;
                if prop.to != actor {
                    return Err("That diplomatic dispatch is not addressed to your realm".into());
                }
                let msg = self.decline_proposal(proposal_id)?;
                ack(msg, AckPayload::None)
            }

            CommandAction::CancelProposal { proposal_id } => {
                let msg = self.cancel_proposal(actor, proposal_id)?;
                ack(msg, AckPayload::None)
            }

            CommandAction::SetWarTarget { lat, lon, label } => {
                validate_lat_lon(lat, lon)?;
                let clean: String = label.trim().chars().take(MAX_WAR_TARGET_LABEL_CHARS).collect();
                let clean = if clean.is_empty() { "War Target".to_string() } else { clean };
                self.set_war_target(actor, lat, lon, clean.clone());
                ack(format!("Allied War Target set: {clean}"), AckPayload::None)
            }

            CommandAction::ClearWarTarget => {
                self.clear_war_target(actor);
                ack("Allied War Target cleared".into(), AckPayload::None)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::campaign::{DipProposal, ProposalKind};
    use crate::continuum::{ContinuumWorld, Era};
    use crate::gpu_sim::FieldSnapshot;
    use std::path::Path;

    fn load_world() -> ContinuumWorld {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("data");
        ContinuumWorld::load(&root.join("continuum.bin"), &root.join("overlays.bin"))
            .expect("data/continuum.bin and data/overlays.bin required for tests")
    }

    #[test]
    fn command_actions_serde_roundtrip() {
        let cases = vec![
            CommandAction::FoundCustomCapital { lat: 0.85, lon: 0.04 },
            CommandAction::OrderArmy { army_id: 1, lat: 0.8, lon: 0.1, overland: true, append: false },
            CommandAction::OrderFleet { fleet_id: 2, lat: 0.6, lon: -0.1, append: true },
            CommandAction::OrderScout { scout_id: 3, lat: 0.7, lon: 0.2, overland: false, append: false },
            CommandAction::OrderPursue {
                unit: PursuitTarget::Fleet(2),
                target: PursuitTarget::Army(9),
                overland: false,
            },
            CommandAction::HaltUnit { unit: PursuitTarget::Army(1) },
            CommandAction::SetUnitPosture { unit: PursuitTarget::Army(1), posture: UnitPosture::Hold },
            CommandAction::SplitArmy { army_id: 1, frac: 0.5 },
            CommandAction::MergeArmy { into: 1, other: 4 },
            CommandAction::CombineArmies { army_ids: vec![1, 4, 5] },
            CommandAction::DisbandArmy { army_id: 1 },
            CommandAction::DisbandFleet { fleet_id: 2 },
            CommandAction::DisbandScout { scout_id: 3 },
            CommandAction::FoundCity { lat: 0.82, lon: 0.05 },
            CommandAction::RaiseArmy { lat: 0.82, lon: 0.05 },
            CommandAction::SetArmyMusterPaused { army_id: 1, paused: true },
            CommandAction::DeployMusteringArmy { army_id: 1 },
            CommandAction::CancelArmyMuster { army_id: 1 },
            CommandAction::BuildFleet { lat: 0.82, lon: 0.05 },
            CommandAction::RaiseScout { lat: 0.82, lon: 0.05 },
            CommandAction::BuildCityUpgrade { city_id: 1, building: CityBuilding::Market },
            CommandAction::CancelCityUpgrade { city_id: 1 },
            CommandAction::CancelQueuedCityUpgrade { city_id: 1, queue_idx: 0 },
            CommandAction::DemolishCityUpgrade { city_id: 1, building: CityBuilding::Market },
            CommandAction::BuildRoad { from: SiteRef::City(1), to: SiteRef::City(2), tier: RoadTier::Road },
            CommandAction::CancelRoadConstruction { road_id: 7 },
            CommandAction::SetActiveTech { tech: TechId::ImperialRoads },
            CommandAction::SetResearchFunding { funding: ResearchFunding::Generous },
            CommandAction::DeclareWar { target: 2 },
            CommandAction::ProposeAlliance { target: 2 },
            CommandAction::ProposeCoalition { target: 2, hegemon: 3 },
            CommandAction::OfferPeace { target: 2 },
            CommandAction::OfferTreaty {
                target: 2,
                terms: PeaceTerms { take_cities: vec![4], give_gold: 50, ..Default::default() },
            },
            CommandAction::BreakAlliance { target: 2 },
            CommandAction::SendSubsidy { target: 2 },
            CommandAction::AcceptProposal { proposal_id: 11 },
            CommandAction::DeclineProposal { proposal_id: 11 },
            CommandAction::CancelProposal { proposal_id: 11 },
            CommandAction::SetWarTarget { lat: 0.84, lon: 0.28, label: "Vienna".into() },
            CommandAction::ClearWarTarget,
            CommandAction::Resign,
        ];
        for (i, action) in cases.into_iter().enumerate() {
            let cmd = PlayerCommand::new(i % 4, i as u32, action);
            let json = serde_json::to_string(&cmd).expect("serialize PlayerCommand");
            let back: PlayerCommand = serde_json::from_str(&json).expect("deserialize PlayerCommand");
            assert_eq!(back, cmd);
            assert!(!back.action.telemetry_tag().is_empty());
        }
    }

    #[test]
    fn ownership_and_proposal_validation_rejects_foreign_actors() {
        let world = load_world();
        let snap = FieldSnapshot::new();
        let mut c = Campaign::new(&world, Era::Napoleonic, "Europe & Med");
        let p0_army = c.armies.iter().find(|a| a.owner == 0).unwrap().id;
        let p1_armies: Vec<u32> = c.armies.iter().filter(|a| a.owner == 1).map(|a| a.id).collect();
        assert!(!p1_armies.is_empty());

        // Polity 0 cannot order, halt, posture-change, disband, or combine Polity 1's army.
        let p1_a = p1_armies[0];
        let err = c
            .apply_command(
                &world,
                &snap,
                PlayerCommand::new(0, 1, CommandAction::OrderArmy { army_id: p1_a, lat: 0.85, lon: 0.04, overland: false, append: false }),
            )
            .unwrap_err();
        assert!(err.contains("not yours"), "unexpected err: {err}");

        assert!(c
            .apply_command(&world, &snap, PlayerCommand::new(0, 2, CommandAction::HaltUnit { unit: PursuitTarget::Army(p1_a) }))
            .is_err());

        assert!(c
            .apply_command(
                &world,
                &snap,
                PlayerCommand::new(
                    0,
                    3,
                    CommandAction::SetUnitPosture { unit: PursuitTarget::Army(p1_a), posture: UnitPosture::Hold }
                )
            )
            .is_err());

        assert!(c
            .apply_command(&world, &snap, PlayerCommand::new(0, 4, CommandAction::DisbandArmy { army_id: p1_a }))
            .is_err());

        assert!(c
            .apply_command(
                &world,
                &snap,
                PlayerCommand::new(0, 5, CommandAction::CombineArmies { army_ids: vec![p0_army, p1_a] })
            )
            .is_err());

        // Proposal addressed to polity 1 cannot be accepted or declined by polity 0.
        c.proposals.push(DipProposal {
            id: 999,
            from: 2,
            to: 1,
            kind: ProposalKind::Alliance,
            created_day: 0.0,
            expires_day: 45.0,
            reason: "Test".into(),
            terms: Default::default(),
        });
        assert!(c
            .apply_command(&world, &snap, PlayerCommand::new(0, 6, CommandAction::AcceptProposal { proposal_id: 999 }))
            .is_err());
        assert!(c
            .apply_command(&world, &snap, PlayerCommand::new(0, 7, CommandAction::DeclineProposal { proposal_id: 999 }))
            .is_err());
        // Addressee (polity 1) can decline cleanly.
        assert!(c
            .apply_command(&world, &snap, PlayerCommand::new(1, 8, CommandAction::DeclineProposal { proposal_id: 999 }))
            .is_ok());
    }

    #[test]
    fn pursuit_command_enforces_symmetric_fog_for_every_polity() {
        let world = load_world();
        let snap = FieldSnapshot::new();
        let mut c = Campaign::new(&world, Era::Napoleonic, "Europe & Med");
        c.fog_enabled = true;
        c.on_snapshot(&snap);
        c.refresh_vision();

        // Pick a non-player polity (e.g. Ottomans or Russia) far from France so France's army lies in fog.
        let p0_army = c.armies.iter().find(|a| a.owner == 0).unwrap().id;
        let far_polity = (1..c.polities.len())
            .find(|&pid| {
                c.armies.iter().any(|a| a.owner == pid)
                    && !c.polity_sees_point(&snap, pid, c.army(p0_army).unwrap().lat, c.army(p0_army).unwrap().lon)
            })
            .expect("expected at least one polity unable to see polity 0's army");
        let far_army = c.armies.iter().find(|a| a.owner == far_polity).unwrap().id;
        c.declare_war(far_polity, 0).unwrap();

        let err = c
            .apply_command(
                &world,
                &snap,
                PlayerCommand::new(
                    far_polity,
                    1,
                    CommandAction::OrderPursue {
                        unit: PursuitTarget::Army(far_army),
                        target: PursuitTarget::Army(p0_army),
                        overland: false,
                    },
                ),
            )
            .unwrap_err();
        assert!(err.contains("not in sight"), "expected fog rejection, got: {err}");
    }

    #[test]
    fn coordinate_and_fraction_sanitization_rejects_bad_inputs() {
        let world = load_world();
        let snap = FieldSnapshot::new();
        let mut c = Campaign::new(&world, Era::Napoleonic, "Europe & Med");
        let p0_army = c.armies.iter().find(|a| a.owner == 0).unwrap().id;

        assert!(c
            .apply_command(
                &world,
                &snap,
                PlayerCommand::new(0, 1, CommandAction::OrderArmy { army_id: p0_army, lat: f32::NAN, lon: 0.0, overland: false, append: false })
            )
            .is_err());
        assert!(c
            .apply_command(
                &world,
                &snap,
                PlayerCommand::new(0, 2, CommandAction::FoundCity { lat: 5.0, lon: 0.0 })
            )
            .is_err());
        assert!(c
            .apply_command(
                &world,
                &snap,
                PlayerCommand::new(0, 3, CommandAction::SplitArmy { army_id: p0_army, frac: f32::INFINITY })
            )
            .is_err());
        assert!(c
            .apply_command(
                &world,
                &snap,
                PlayerCommand::new(0, 4, CommandAction::SplitArmy { army_id: p0_army, frac: 0.0 })
            )
            .is_err());
    }

    #[test]
    fn fixed_step_clock_is_frame_rate_independent_and_bounded() {
        // Simulate 1.0 sim-day at 120 Hz vs 30 Hz: both must produce exact same 20 ticks.
        let mut fast = FixedStepClock::default();
        let mut slow = FixedStepClock::default();
        let mut fast_ticks = 0u32;
        for _ in 0..120 {
            fast_ticks += fast.consume(1.0 / 120.0);
        }
        let mut slow_ticks = 0u32;
        for _ in 0..30 {
            slow_ticks += slow.consume(1.0 / 30.0);
        }
        // Account for tiny float rounding at 1.0 boundary by adding epsilon
        fast_ticks += fast.consume(1e-5);
        slow_ticks += slow.consume(1e-5);
        assert_eq!(fast_ticks, 20);
        assert_eq!(slow_ticks, 20);
        assert_eq!(fast.total_ticks(), slow.total_ticks());

        // Huge lag spike clamps cleanly to MAX_TICKS_PER_FRAME without backlog spiral.
        let mut spiked = FixedStepClock::default();
        assert_eq!(spiked.consume(100.0), MAX_TICKS_PER_FRAME);
        assert_eq!(spiked.remainder_days(), 0.0);
        assert_eq!(spiked.consume(f32::NAN), 0);
        assert_eq!(spiked.consume(-1.0), 0);
    }

    #[test]
    fn multi_human_diplomacy_proposals_cancel_and_independent_alerts() {
        use crate::alerts::{AlertKind, AlertTracker};
        use crate::campaign::{DipState, PlayerId};

        let world = load_world();
        let snap = FieldSnapshot::new();
        let mut c = Campaign::new(&world, Era::Napoleonic, "Europe & Med");
        c.set_human_controller(0, PlayerId(1)).unwrap();
        c.set_human_controller(1, PlayerId(2)).unwrap();
        assert!(c.is_multiplayer());
        assert_eq!(c.human_count(), 2);
        assert_eq!(c.polity_of_player(PlayerId(1)), Some(0));
        assert_eq!(c.polity_of_player(PlayerId(2)), Some(1));

        // Human 0 proposing alliance to Human 1 enqueues a pending DipProposal (does NOT auto-accept).
        let ack = c
            .apply_command(&world, &snap, PlayerCommand::new(0, 1, CommandAction::ProposeAlliance { target: 1 }))
            .expect("alliance proposal to human 1");
        assert!(ack.message.contains("sent"));
        assert_eq!(c.dip_state(0, 1), DipState::Peace);
        let prop_id = c
            .proposals
            .iter()
            .find(|p| p.from == 0 && p.to == 1 && matches!(p.kind, ProposalKind::Alliance))
            .expect("pending human-to-human alliance proposal")
            .id;

        // Sender can cancel before recipient replies; recipient cannot cancel sender's proposal.
        assert!(c
            .apply_command(&world, &snap, PlayerCommand::new(1, 2, CommandAction::CancelProposal { proposal_id: prop_id }))
            .is_err());
        c.apply_command(&world, &snap, PlayerCommand::new(0, 3, CommandAction::CancelProposal { proposal_id: prop_id }))
            .expect("sender cancels own proposal");
        assert!(c.proposals.iter().all(|p| p.id != prop_id));

        // Re-send and have Human 1 accept -> Alliance forged.
        c.apply_command(&world, &snap, PlayerCommand::new(0, 4, CommandAction::ProposeAlliance { target: 1 }))
            .unwrap();
        let prop_id = c.proposals.last().unwrap().id;
        c.apply_command(&world, &snap, PlayerCommand::new(1, 5, CommandAction::AcceptProposal { proposal_id: prop_id }))
            .expect("human 1 accepts alliance");
        assert_eq!(c.dip_state(0, 1), DipState::Alliance);

        // Client AlertTracker tracks Human 1 independently of Human 0 (WarDeclared alert).
        let mut tracker_p1 = AlertTracker::new();
        tracker_p1.update(&c, &snap, 1);
        let before = tracker_p1.seq();
        c.apply_command(&world, &snap, PlayerCommand::new(2, 6, CommandAction::DeclareWar { target: 1 }))
            .unwrap();
        tracker_p1.update(&c, &snap, 1);
        assert!(tracker_p1.seq() > before);
        assert!(tracker_p1.alerts.iter().any(|a| a.kind == AlertKind::WarDeclared && a.other == Some(2)));

        // Human 0 and Human 1 go to war; Human 0 offers peace -> pending proposal -> Human 1 accepts.
        c.break_alliance(0, 1).unwrap();
        c.relations[0][1].truce_until = 0.0;
        c.relations[1][0].truce_until = 0.0;
        c.apply_command(&world, &snap, PlayerCommand::new(0, 7, CommandAction::DeclareWar { target: 1 }))
            .unwrap();
        assert_eq!(c.dip_state(0, 1), DipState::War);
        c.apply_command(&world, &snap, PlayerCommand::new(0, 8, CommandAction::OfferPeace { target: 1 }))
            .expect("peace offer to human 1");
        assert_eq!(c.dip_state(0, 1), DipState::War);
        let peace_id = c
            .proposals
            .iter()
            .find(|p| p.from == 0 && p.to == 1 && matches!(p.kind, ProposalKind::Peace))
            .unwrap()
            .id;
        c.apply_command(&world, &snap, PlayerCommand::new(1, 9, CommandAction::AcceptProposal { proposal_id: peace_id }))
            .unwrap();
        assert_eq!(c.dip_state(0, 1), DipState::Peace);

        // Resigning one human in multiplayer hands that polity to AI without ending the match.
        c.apply_command(&world, &snap, PlayerCommand::new(1, 10, CommandAction::Resign))
            .unwrap();
        assert!(c.game_over.is_none());
        assert!(!c.is_human_controlled(1));
        assert!(c.is_human_controlled(0));
    }

    #[test]
    fn multi_human_elimination_keeps_match_alive_for_survivors() {
        use crate::campaign::PlayerId;

        let world = load_world();
        let snap = FieldSnapshot::new();
        let mut c = Campaign::new(&world, Era::Napoleonic, "Europe & Med");
        c.set_human_controller(0, PlayerId(1)).unwrap();
        c.set_human_controller(1, PlayerId(2)).unwrap();
        // Strip all cities from Human 1 and tick -> Human 1 eliminated, match continues for Human 0.
        c.cities.retain(|city| city.owner != 1);
        c.tick(0.1, &world, &snap);
        assert!(!c.polities[1].alive);
        assert!(c.polities[0].alive);
        assert!(c.game_over.is_none(), "surviving human should keep playing: {:?}", c.game_over);
    }

    #[test]
    fn simultaneous_multiplayer_placement_resolves_collisions_and_seeds_rivals() {
        use crate::campaign::{PlayerId, PLACEMENT_MIN_SEP_KM};
        use crate::continuum::great_circle_km;

        let world = load_world();
        let mut c = Campaign::new(&world, Era::Napoleonic, "Custom Start");
        c.begin_multiplayer_placement(
            &[
                (PlayerId(10), "Alice".into()),
                (PlayerId(20), "Bob".into()),
                (PlayerId(30), "Cara".into()),
            ],
            PLACEMENT_MIN_SEP_KM,
        );
        assert!(c.awaiting_capital);
        assert!(!c.all_placements_ready());

        // Alice and Bob both pick Paris (collision); Cara picks Rome.
        let paris = (48.86_f32.to_radians(), 2.35_f32.to_radians());
        let rome = (41.90_f32.to_radians(), 12.50_f32.to_radians());
        c.submit_placement_pin(&world, PlayerId(10), paris.0, paris.1).unwrap();
        c.submit_placement_pin(&world, PlayerId(20), paris.0, paris.1).unwrap();
        c.submit_placement_pin(&world, PlayerId(30), rome.0, rome.1).unwrap();

        assert!(!c.set_placement_ready(PlayerId(10), true).unwrap());
        assert!(!c.set_placement_ready(PlayerId(20), true).unwrap());
        assert!(c.set_placement_ready(PlayerId(30), true).unwrap());

        let assigned = c.resolve_multiplayer_placements(&world).expect("resolve placements");
        assert!(!c.awaiting_capital);
        assert!(!c.placement.active);
        assert_eq!(assigned.len(), 3);
        assert_eq!(c.human_count(), 3);
        assert!(c.polities.len() >= 6, "should backfill AI rivals");

        // Verify Alice's and Bob's capitals were separated by at least PLACEMENT_MIN_SEP_KM.
        let cap_of = |pid: usize| c.cities.iter().find(|x| x.owner == pid && x.is_capital).unwrap();
        let cap_a = cap_of(assigned[0].1);
        let cap_b = cap_of(assigned[1].1);
        let dist = great_circle_km(cap_a.lat, cap_a.lon, cap_b.lat, cap_b.lon);
        assert!(
            dist >= PLACEMENT_MIN_SEP_KM - 25.0,
            "colliding human pins should be separated: got {dist:.1} km"
        );
    }

    #[test]
    fn fixed_step_clock_prepare_and_commit_support_budget_break() {
        let mut clock = FixedStepClock::new(0.05, 16);
        let ready = clock.prepare(0.50);
        assert_eq!(ready, 10);
        for _ in 0..4 {
            clock.commit_tick();
        }
        clock.reset_remainder();
        assert_eq!(clock.total_ticks(), 4);
        // Next frame starts cleanly with no backlog spiral.
        assert_eq!(clock.prepare(0.05), 1);
        clock.commit_tick();
        assert_eq!(clock.total_ticks(), 5);
    }
}
