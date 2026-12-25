//! City/Port upgrades, per-polity technology tree, organic era evolution,
//! signaling cooldowns, optics LoS, and city-to-city roads/railways.

use crate::continuum::{great_circle_km, Era};
use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// City & Port Upgrades
// ---------------------------------------------------------------------------

/// An active construction project inside a City.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Construction<T> {
    pub item: T,
    pub remaining_days: f32,
    pub total_days: f32,
}

impl<T> Construction<T> {
    pub fn new(item: T, total_days: f32) -> Self {
        let d = total_days.max(1.0);
        Self {
            item,
            remaining_days: d,
            total_days: d,
        }
    }

    /// Completion fraction in `0.0..=1.0`.
    pub fn progress(&self) -> f32 {
        if self.total_days <= 0.0 {
            1.0
        } else {
            (1.0 - self.remaining_days / self.total_days).clamp(0.0, 1.0)
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum CityBuilding {
    /// Agrarian works: boosts local harvest, urban levies, and regional manpower recovery.
    Granary,
    /// Center of learning: generates Research/day and slight cultural authority.
    University,
    /// Stone walls & keep: doubles siege duration, boosts local defense & garrison fire.
    Fortress,
    /// Star-fort / concrete citadel (requires Artillery): upgrades Fortress defenses further.
    Bastion,
    /// Military depot & barracks: faster local reinforcement, recovery, and supply anchor.
    Depot,
    /// Guildhall / urban exchange (requires Cartography): direct tax + export wealth boost.
    Market,
    /// Coastal slipways (coastal cities only): -35% shipyard cooldown, +60% fleet refit speed, +3k harbour sailors.
    Drydock,
    /// Coastal battery (coastal cities only): stronger siege hold, -35% blockade pressure, fires on blockaders.
    HarbourFort,
    /// Maritime exchange (coastal cities, requires Cartography): +35% export wealth & +25% port trade bonus.
    CustomHouse,
}

impl CityBuilding {
    pub const ALL: [CityBuilding; 9] = [
        CityBuilding::Granary,
        CityBuilding::University,
        CityBuilding::Depot,
        CityBuilding::Fortress,
        CityBuilding::Bastion,
        CityBuilding::Market,
        CityBuilding::Drydock,
        CityBuilding::HarbourFort,
        CityBuilding::CustomHouse,
    ];

    pub const LAND_ALL: [CityBuilding; 6] = [
        CityBuilding::Granary,
        CityBuilding::University,
        CityBuilding::Depot,
        CityBuilding::Fortress,
        CityBuilding::Bastion,
        CityBuilding::Market,
    ];

    pub const HARBOUR_ALL: [CityBuilding; 3] = [
        CityBuilding::Drydock,
        CityBuilding::HarbourFort,
        CityBuilding::CustomHouse,
    ];

    pub fn requires_port(self) -> bool {
        matches!(self, Self::Drydock | Self::HarbourFort | Self::CustomHouse)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Granary => "Granary",
            Self::University => "University",
            Self::Fortress => "Fortress",
            Self::Bastion => "Bastion Citadel",
            Self::Depot => "Supply Depot",
            Self::Market => "Grand Market",
            Self::Drydock => "Naval Drydock",
            Self::HarbourFort => "Coastal Battery",
            Self::CustomHouse => "Custom House",
        }
    }

    pub fn short_tag(self) -> &'static str {
        match self {
            Self::Granary => "GRN",
            Self::University => "UNI",
            Self::Fortress => "FRT",
            Self::Bastion => "CIT",
            Self::Depot => "DEP",
            Self::Market => "MKT",
            Self::Drydock => "DCK",
            Self::HarbourFort => "BAT",
            Self::CustomHouse => "EXG",
        }
    }

    pub fn cost(self) -> f32 {
        match self {
            Self::Granary => 45.0,
            Self::University => 80.0,
            Self::Fortress => 60.0,
            Self::Bastion => 95.0,
            Self::Depot => 55.0,
            Self::Market => 70.0,
            Self::Drydock => 65.0,
            Self::HarbourFort => 60.0,
            Self::CustomHouse => 75.0,
        }
    }

    pub fn upkeep(self) -> f32 {
        match self {
            Self::Granary => 0.06,
            Self::University => 0.22,
            Self::Fortress => 0.10,
            Self::Bastion => 0.18,
            Self::Depot => 0.10,
            Self::Market => 0.05,
            Self::Drydock => 0.10,
            Self::HarbourFort => 0.10,
            Self::CustomHouse => 0.05,
        }
    }

    /// Sim-days required to complete this city upgrade.
    pub fn build_days(self) -> f32 {
        match self {
            Self::Granary => 20.0,
            Self::Depot => 24.0,
            Self::CustomHouse => 24.0,
            Self::Market => 25.0,
            Self::Drydock => 28.0,
            Self::Fortress => 30.0,
            Self::HarbourFort => 30.0,
            Self::University => 35.0,
            Self::Bastion => 45.0,
        }
    }

    /// Technology required to construct this upgrade (`None` = available from Ancient).
    pub fn required_tech(self) -> Option<TechId> {
        match self {
            Self::Bastion => Some(TechId::Artillery),
            Self::Market | Self::CustomHouse => Some(TechId::Cartography),
            _ => None,
        }
    }

    /// Prerequisite building in the same city (e.g. Bastion upgrades a Fortress).
    pub fn requires_building(self) -> Option<CityBuilding> {
        match self {
            Self::Bastion => Some(CityBuilding::Fortress),
            _ => None,
        }
    }

    /// Upgrades that replace another building take no building slot of their own.
    pub fn takes_slot(self) -> bool {
        self.requires_building().is_none()
    }

    /// Minimum settlement size required to construct this building.
    /// Military/frontier and harbour works can stand even in small villages;
    /// civic works require an established town or city.
    pub fn min_city_size(self) -> f32 {
        match self {
            Self::Fortress | Self::Bastion | Self::Depot | Self::Drydock | Self::HarbourFort | Self::CustomHouse => 0.0,
            Self::Granary => 0.90,
            Self::Market => 1.10,
            Self::University => 1.45,
        }
    }

    /// Human-readable tier label for [`Self::min_city_size`], if gated.
    pub fn min_tier_label(self) -> Option<&'static str> {
        match self {
            Self::Granary => Some("Town"),
            Self::Market => Some("Town"),
            Self::University => Some("City"),
            Self::Fortress | Self::Bastion | Self::Depot | Self::Drydock | Self::HarbourFort | Self::CustomHouse => None,
        }
    }

    pub fn summary(self) -> &'static str {
        match self {
            Self::Granary => "Town (0.90+): scaled urban levies, +60% local levy recovery, +30% city exports",
            Self::University => "City (1.45+): scaled RP/day (base 0.65, 0.85 w/ Telegraph; diminishing per extra), +8% authority",
            Self::Fortress => "2x siege hold, +0.55 local defense, +0.45 garrison fire",
            Self::Bastion => "3.2x siege hold, +1.15 local defense, +0.95 garrison fire",
            Self::Depot => "+50% nearby reinforce, +25% levy recovery, +20% authority",
            Self::Market => "Town (1.10+): scaled urban tax, +40% city exports, +15% basin pull",
            Self::Drydock => "Coastal: -35% shipyard days, +60% refit speed, +3k sailors",
            Self::HarbourFort => "Coastal: +0.8x siege hold, -35% blockade, fires on blockading fleets",
            Self::CustomHouse => "Coastal: +35% export wealth, +25% port trade income",
        }
    }
}

// ---------------------------------------------------------------------------
// Technology Tree (6 branches x 6 steps = 36 techs, two steps per tier)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum TechBranch {
    Logistics,
    Signaling,
    Optics,
    Warfare,
    Maritime,
    Administration,
}

impl TechBranch {
    pub const ALL: [TechBranch; 6] = [
        TechBranch::Logistics,
        TechBranch::Signaling,
        TechBranch::Optics,
        TechBranch::Warfare,
        TechBranch::Maritime,
        TechBranch::Administration,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Logistics => "Logistics & Roads",
            Self::Signaling => "Signaling & Command",
            Self::Optics => "Optics & Recon",
            Self::Warfare => "Warfare & Siege",
            Self::Maritime => "Maritime & Trade",
            Self::Administration => "Administration & Society",
        }
    }
}

/// Discriminants feed [`TechId::bit`]; saves and the wire format store names, so
/// variants may be appended freely.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum TechId {
    ImperialRoads,
    Railways,
    Motorization,
    Semaphore,
    Telegraph,
    Radio,
    Spyglass,
    Rangefinders,
    AerialRecon,
    Artillery,
    Rifling,
    CombinedArms,
    Cartography,
    Steamships,
    BlueWater,
    SupplyTrains,
    PreservedRations,
    StrategicReserves,
    PostalRelays,
    GeneralStaff,
    SignalsIntelligence,
    SurveyCorps,
    ObservationBalloons,
    Radar,
    ProfessionalDrill,
    MachineGuns,
    ArmoredSpearheads,
    CharteredCompanies,
    DryDockYards,
    ContainerPorts,
    CivilService,
    Banking,
    Industrialization,
    PublicSchooling,
    MassMedia,
    UrbanPlanning,
    /// Late-game capstone technology: completing it wins the campaign outright.
    NuclearWeapons,
}

impl TechId {
    #[inline]
    pub const fn bit(self) -> u64 {
        1u64 << (self as u64)
    }

    /// Number of regular branch technologies (6 branches x 6 steps).
    pub const STANDARD_COUNT: usize = 36;

    /// True for the campaign-ending capstone technology.
    #[inline]
    pub const fn is_capstone(self) -> bool {
        matches!(self, Self::NuclearWeapons)
    }

    pub const TIER_1_MASK: u64 = Self::ImperialRoads.bit()
        | Self::SupplyTrains.bit()
        | Self::Semaphore.bit()
        | Self::PostalRelays.bit()
        | Self::Spyglass.bit()
        | Self::SurveyCorps.bit()
        | Self::Artillery.bit()
        | Self::ProfessionalDrill.bit()
        | Self::Cartography.bit()
        | Self::CharteredCompanies.bit()
        | Self::CivilService.bit()
        | Self::Banking.bit();

    pub const TIER_2_MASK: u64 = Self::Railways.bit()
        | Self::PreservedRations.bit()
        | Self::Telegraph.bit()
        | Self::GeneralStaff.bit()
        | Self::Rangefinders.bit()
        | Self::ObservationBalloons.bit()
        | Self::Rifling.bit()
        | Self::MachineGuns.bit()
        | Self::Steamships.bit()
        | Self::DryDockYards.bit()
        | Self::Industrialization.bit()
        | Self::PublicSchooling.bit();

    pub const TIER_3_MASK: u64 = Self::Motorization.bit()
        | Self::StrategicReserves.bit()
        | Self::Radio.bit()
        | Self::SignalsIntelligence.bit()
        | Self::AerialRecon.bit()
        | Self::Radar.bit()
        | Self::CombinedArms.bit()
        | Self::ArmoredSpearheads.bit()
        | Self::BlueWater.bit()
        | Self::ContainerPorts.bit()
        | Self::MassMedia.bit()
        | Self::UrbanPlanning.bit();

    /// Every tech, branch by branch in research order, followed by the capstone.
    pub const ALL: [TechId; 37] = [
        Self::ImperialRoads,
        Self::SupplyTrains,
        Self::Railways,
        Self::PreservedRations,
        Self::Motorization,
        Self::StrategicReserves,
        Self::Semaphore,
        Self::PostalRelays,
        Self::Telegraph,
        Self::GeneralStaff,
        Self::Radio,
        Self::SignalsIntelligence,
        Self::Spyglass,
        Self::SurveyCorps,
        Self::Rangefinders,
        Self::ObservationBalloons,
        Self::AerialRecon,
        Self::Radar,
        Self::Artillery,
        Self::ProfessionalDrill,
        Self::Rifling,
        Self::MachineGuns,
        Self::CombinedArms,
        Self::ArmoredSpearheads,
        Self::Cartography,
        Self::CharteredCompanies,
        Self::Steamships,
        Self::DryDockYards,
        Self::BlueWater,
        Self::ContainerPorts,
        Self::CivilService,
        Self::Banking,
        Self::Industrialization,
        Self::PublicSchooling,
        Self::MassMedia,
        Self::UrbanPlanning,
        Self::NuclearWeapons,
    ];

    pub const TIER_1: [TechId; 12] = [
        Self::ImperialRoads,
        Self::SupplyTrains,
        Self::Semaphore,
        Self::PostalRelays,
        Self::Spyglass,
        Self::SurveyCorps,
        Self::Artillery,
        Self::ProfessionalDrill,
        Self::Cartography,
        Self::CharteredCompanies,
        Self::CivilService,
        Self::Banking,
    ];

    pub const TIER_2: [TechId; 12] = [
        Self::Railways,
        Self::PreservedRations,
        Self::Telegraph,
        Self::GeneralStaff,
        Self::Rangefinders,
        Self::ObservationBalloons,
        Self::Rifling,
        Self::MachineGuns,
        Self::Steamships,
        Self::DryDockYards,
        Self::Industrialization,
        Self::PublicSchooling,
    ];

    pub const TIER_3: [TechId; 12] = [
        Self::Motorization,
        Self::StrategicReserves,
        Self::Radio,
        Self::SignalsIntelligence,
        Self::AerialRecon,
        Self::Radar,
        Self::CombinedArms,
        Self::ArmoredSpearheads,
        Self::BlueWater,
        Self::ContainerPorts,
        Self::MassMedia,
        Self::UrbanPlanning,
    ];

    /// The branch's six techs in research order.
    pub fn by_branch(branch: TechBranch) -> [TechId; 6] {
        match branch {
            TechBranch::Logistics => [
                Self::ImperialRoads,
                Self::SupplyTrains,
                Self::Railways,
                Self::PreservedRations,
                Self::Motorization,
                Self::StrategicReserves,
            ],
            TechBranch::Signaling => [
                Self::Semaphore,
                Self::PostalRelays,
                Self::Telegraph,
                Self::GeneralStaff,
                Self::Radio,
                Self::SignalsIntelligence,
            ],
            TechBranch::Optics => [
                Self::Spyglass,
                Self::SurveyCorps,
                Self::Rangefinders,
                Self::ObservationBalloons,
                Self::AerialRecon,
                Self::Radar,
            ],
            TechBranch::Warfare => [
                Self::Artillery,
                Self::ProfessionalDrill,
                Self::Rifling,
                Self::MachineGuns,
                Self::CombinedArms,
                Self::ArmoredSpearheads,
            ],
            TechBranch::Maritime => [
                Self::Cartography,
                Self::CharteredCompanies,
                Self::Steamships,
                Self::DryDockYards,
                Self::BlueWater,
                Self::ContainerPorts,
            ],
            TechBranch::Administration => [
                Self::CivilService,
                Self::Banking,
                Self::Industrialization,
                Self::PublicSchooling,
                Self::MassMedia,
                Self::UrbanPlanning,
            ],
        }
    }

    pub fn branch(self) -> TechBranch {
        match self {
            Self::ImperialRoads
            | Self::SupplyTrains
            | Self::Railways
            | Self::PreservedRations
            | Self::Motorization
            | Self::StrategicReserves => TechBranch::Logistics,
            Self::Semaphore
            | Self::PostalRelays
            | Self::Telegraph
            | Self::GeneralStaff
            | Self::Radio
            | Self::SignalsIntelligence => TechBranch::Signaling,
            Self::Spyglass
            | Self::SurveyCorps
            | Self::Rangefinders
            | Self::ObservationBalloons
            | Self::AerialRecon
            | Self::Radar => TechBranch::Optics,
            Self::Artillery
            | Self::ProfessionalDrill
            | Self::Rifling
            | Self::MachineGuns
            | Self::CombinedArms
            | Self::ArmoredSpearheads
            | Self::NuclearWeapons => TechBranch::Warfare,
            Self::Cartography
            | Self::CharteredCompanies
            | Self::Steamships
            | Self::DryDockYards
            | Self::BlueWater
            | Self::ContainerPorts => TechBranch::Maritime,
            Self::CivilService
            | Self::Banking
            | Self::Industrialization
            | Self::PublicSchooling
            | Self::MassMedia
            | Self::UrbanPlanning => TechBranch::Administration,
        }
    }

    /// Zero-based position within its branch (`0..=5`, or `6` for the capstone).
    pub fn step(self) -> usize {
        if self.is_capstone() {
            return 6;
        }
        Self::by_branch(self.branch()).iter().position(|&t| t == self).unwrap_or(0)
    }

    /// 1 = Gunpowder/Classical, 2 = Railway/Industrial, 3 = Modern, 4 = Capstone.
    pub fn tier(self) -> u8 {
        if self.is_capstone() {
            return 4;
        }
        (self.step() / 2 + 1) as u8
    }

    /// The previous tech in the same branch (`None` for step 0 and the capstone).
    pub fn prereq(self) -> Option<TechId> {
        if self.is_capstone() {
            return None;
        }
        let i = self.step();
        (i > 0).then(|| Self::by_branch(self.branch())[i - 1])
    }

    /// Human-readable prerequisite description shown in tooltips and errors.
    pub fn prereq_label(self) -> Option<&'static str> {
        if self == Self::NuclearWeapons {
            return Some("Modern era (4 Modern techs), Combined Arms & Wireless Radio");
        }
        self.prereq().map(TechId::label)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::ImperialRoads => "Imperial Highways",
            Self::SupplyTrains => "Supply Trains",
            Self::Railways => "Steam Railways",
            Self::PreservedRations => "Preserved Rations",
            Self::Motorization => "Mechanized Logistics",
            Self::StrategicReserves => "Strategic Reserves",
            Self::Semaphore => "Optical Semaphore",
            Self::PostalRelays => "Postal Relays",
            Self::Telegraph => "Electric Telegraph",
            Self::GeneralStaff => "General Staff",
            Self::Radio => "Wireless Radio",
            Self::SignalsIntelligence => "Signals Intelligence",
            Self::Spyglass => "Field Optics",
            Self::SurveyCorps => "Survey Corps",
            Self::Rangefinders => "Telemeters",
            Self::ObservationBalloons => "Observation Balloons",
            Self::AerialRecon => "Aerial Recon",
            Self::Radar => "Radar",
            Self::Artillery => "Field Artillery",
            Self::ProfessionalDrill => "Professional Drill",
            Self::Rifling => "Rifled Arms",
            Self::MachineGuns => "Machine Guns",
            Self::CombinedArms => "Combined Arms",
            Self::ArmoredSpearheads => "Armoured Spearheads",
            Self::Cartography => "Oceanic Navigation",
            Self::CharteredCompanies => "Chartered Companies",
            Self::Steamships => "Steam & Ironclads",
            Self::DryDockYards => "Industrial Shipyards",
            Self::BlueWater => "Blue-Water Fleet",
            Self::ContainerPorts => "Container Ports",
            Self::CivilService => "Civil Service",
            Self::Banking => "National Banking",
            Self::Industrialization => "Industrialization",
            Self::PublicSchooling => "Public Schooling",
            Self::MassMedia => "Mass Media",
            Self::UrbanPlanning => "Urban Planning",
            Self::NuclearWeapons => "Nuclear Weapons",
        }
    }

    /// Research points needed to unlock this tech.
    pub fn cost_rp(self) -> f32 {
        match self {
            Self::ImperialRoads => 120.0,
            Self::SupplyTrains => 150.0,
            Self::Railways => 340.0,
            Self::PreservedRations => 380.0,
            Self::Motorization => 800.0,
            Self::StrategicReserves => 900.0,
            Self::Semaphore => 120.0,
            Self::PostalRelays => 155.0,
            Self::Telegraph => 330.0,
            Self::GeneralStaff => 390.0,
            Self::Radio => 780.0,
            Self::SignalsIntelligence => 910.0,
            Self::Spyglass => 110.0,
            Self::SurveyCorps => 140.0,
            Self::Rangefinders => 310.0,
            Self::ObservationBalloons => 360.0,
            Self::AerialRecon => 780.0,
            Self::Radar => 900.0,
            Self::Artillery => 130.0,
            Self::ProfessionalDrill => 165.0,
            Self::Rifling => 350.0,
            Self::MachineGuns => 410.0,
            Self::CombinedArms => 850.0,
            Self::ArmoredSpearheads => 960.0,
            Self::Cartography => 130.0,
            Self::CharteredCompanies => 165.0,
            Self::Steamships => 350.0,
            Self::DryDockYards => 390.0,
            Self::BlueWater => 830.0,
            Self::ContainerPorts => 920.0,
            Self::CivilService => 125.0,
            Self::Banking => 170.0,
            Self::Industrialization => 370.0,
            Self::PublicSchooling => 400.0,
            Self::MassMedia => 810.0,
            Self::UrbanPlanning => 940.0,
            Self::NuclearWeapons => 1800.0,
        }
    }

    pub fn summary(self) -> &'static str {
        match self {
            Self::ImperialRoads => "Unlocks Stone Highways (2x march on roads for all realms) & land reach",
            Self::SupplyTrains => "-30% attrition when strained or cut off; -15% unbridged river fording time",
            Self::Railways => "Build & run Railways (7.5x march on track; tech needed to operate)",
            Self::PreservedRations => "-30% attrition; +20% off-road march speed",
            Self::Motorization => "2x off-road, 126 km/d on roads, 216 km/d on rail; -25% river fording time; low authority decay",
            Self::StrategicReserves => "+40% army reinforcement; -20% attrition",
            Self::Semaphore => "Order cooldown 10d -> 5d (scouts 4d -> 2d); +15% authority spread",
            Self::PostalRelays => "Order cooldown 5d -> 3.5d; +8% authority spread",
            Self::Telegraph => "Order cooldown -> 2d; +25% spread; Universities +0.20 base RP/d",
            Self::GeneralStaff => "Order cooldown -> 1.25d; armies recover morale 50% faster",
            Self::Radio => "Order cooldown -> 0.5d (scouts instant); +30% fleet/land C2",
            Self::SignalsIntelligence => "Order cooldown -> 0.25d; +10% army & fleet firepower",
            Self::Spyglass => "+25% sight radius for all units, cities, ports & scouts",
            Self::SurveyCorps => "+10% sight radius; -15% mountain ridge shadow",
            Self::Rangefinders => "+30% sight radius; +18% naval gunnery & fleet combat",
            Self::ObservationBalloons => "+10% sight radius; -15% mountain ridge shadow",
            Self::AerialRecon => "+35% sight radius; cuts mountain ridge LoS shadow by 50%",
            Self::Radar => "+20% sight radius; 85 km fleet range; +15% fleet combat",
            Self::Artillery => "+25% army firepower; 34 km combat range; unlocks Bastion Citadel; field redoubts (+0.45 entrench)",
            Self::ProfessionalDrill => "Armies lose morale 20% slower in battle",
            Self::Rifling => "+30% army firepower; 44 km combat range; +20% garrison; +25% reinforce; deep trenches (+0.85 entrench)",
            Self::MachineGuns => "+25% garrison fire; stronger trenches (+1.00 entrench)",
            Self::CombinedArms => "+35% army firepower; 56 km combat range; +35% siege speed; pierces 55% of trenches; -30% river fording time",
            Self::ArmoredSpearheads => "+15% army firepower; flanking attacks hit 50% harder",
            Self::Cartography => "Sea reach 1,200 -> 3,200 km; 50 km fleet range; +90% fleet speed; unlocks Market & Custom House",
            Self::CharteredCompanies => "+10% trade income",
            Self::Steamships => "Sea reach 3,200 -> 6,500 km; 65 km fleet range; +120% fleet speed; +25% naval combat",
            Self::DryDockYards => "-25% shipyard days; +10% fleet combat",
            Self::BlueWater => "Sea reach 6,500 -> 14,000 km; +70% fleet speed; polar sea-ice lanes",
            Self::ContainerPorts => "+15% trade income",
            Self::CivilService => "Govern 14% more income free of administration costs; occupied cities settle 25% faster",
            Self::Banking => "+15% Grand Market tax",
            Self::Industrialization => "+1 building slot in every city",
            Self::PublicSchooling => "Universities +0.15 base RP/d; occupied cities settle 25% faster",
            Self::MassMedia => "Govern 18% more income free of administration costs; occupied cities settle 50% faster",
            Self::UrbanPlanning => "+1 building slot in every city",
            Self::NuclearWeapons => "Ultimate strategic deterrent — completing this program wins the campaign outright (alerts all rivals)",
        }
    }
}

/// Optional treasury-to-research patronage tier: turns surplus cash into RP/day.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ResearchFunding {
    #[default]
    None,
    Modest,
    Generous,
    Crash,
    /// Late-game sink for industrial treasuries.
    National,
}

impl ResearchFunding {
    pub const ALL: [ResearchFunding; 5] = [
        Self::None,
        Self::Modest,
        Self::Generous,
        Self::Crash,
        Self::National,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::None => "0g/d",
            Self::Modest => "1.5g/d",
            Self::Generous => "3.0g/d",
            Self::Crash => "6.0g/d",
            Self::National => "12g/d",
        }
    }

    pub fn gold_per_day(self) -> f32 {
        match self {
            Self::None => 0.0,
            Self::Modest => 1.5,
            Self::Generous => 3.0,
            Self::Crash => 6.0,
            Self::National => 12.0,
        }
    }

    /// Extra RP/day earned when treasury can pay the daily patronage.
    pub fn bonus_rp_per_day(self) -> f32 {
        match self {
            Self::None => 0.0,
            Self::Modest => 0.6,
            Self::Generous => 1.1,
            Self::Crash => 2.0,
            Self::National => 3.2,
        }
    }
}

/// Per-polity technology state (serialized on `Polity` with `#[serde(default)]`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct TechState {
    #[serde(default)]
    pub unlocked: Vec<TechId>,
    #[serde(default)]
    pub active: Option<TechId>,
    #[serde(default)]
    pub progress_rp: f32,
    #[serde(default)]
    pub funding: ResearchFunding,
    /// Last computed research output (RP/day), for UI display.
    #[serde(skip)]
    pub rp_per_day: f32,
}

impl TechState {
    /// Pre-seed technologies corresponding to a campaign starting epoch.
    pub fn for_start_era(era: Era) -> Self {
        let mut unlocked = Vec::new();
        match era {
            Era::Ancient => {}
            Era::Napoleonic => unlocked.extend_from_slice(&TechId::TIER_1),
            Era::Rail => {
                unlocked.extend_from_slice(&TechId::TIER_1);
                unlocked.extend_from_slice(&TechId::TIER_2);
            }
            Era::Modern => {
                unlocked.extend_from_slice(&TechId::TIER_1);
                unlocked.extend_from_slice(&TechId::TIER_2);
                unlocked.extend_from_slice(&TechId::TIER_3);
            }
        }
        let mut st = Self {
            unlocked,
            active: None,
            progress_rp: 0.0,
            funding: ResearchFunding::None,
            rp_per_day: 0.0,
        };
        st.active = st.next_default_tech();
        st
    }

    #[inline]
    pub fn bitmask(&self) -> u64 {
        let mut mask = 0u64;
        for &t in &self.unlocked {
            mask |= t.bit();
        }
        mask
    }

    #[inline]
    pub fn has(&self, id: TechId) -> bool {
        self.unlocked.contains(&id)
    }

    pub fn can_research(&self, id: TechId) -> bool {
        if self.has(id) {
            return false;
        }
        if id == TechId::NuclearWeapons {
            return self.derived_era() == Era::Modern && self.has(TechId::CombinedArms) && self.has(TechId::Radio);
        }
        id.prereq().map_or(true, |p| self.has(p))
    }

    pub fn available(&self) -> Vec<TechId> {
        TechId::ALL.into_iter().filter(|&t| self.can_research(t)).collect()
    }

    /// Pick a sensible default research target if none is currently selected.
    pub fn next_default_tech(&self) -> Option<TechId> {
        // Lowest step first, rotating through the branches.
        (0..6)
            .flat_map(|step| TechBranch::ALL.into_iter().map(move |b| TechId::by_branch(b)[step]))
            .find(|&t| self.can_research(t))
    }

    /// Grant every prerequisite of an already unlocked tech. Saves from the
    /// 15-tech tree lack the steps inserted between their old techs.
    pub fn backfill_prereqs(&mut self) {
        let mut i = 0;
        while i < self.unlocked.len() {
            if let Some(p) = self.unlocked[i].prereq() {
                if !self.has(p) {
                    self.unlocked.push(p);
                }
            }
            i += 1;
        }
    }

    /// Organic epoch derived from unlocked technologies.
    #[inline]
    pub fn derived_era(&self) -> Era {
        let mask = self.bitmask();
        let t3 = (mask & TechId::TIER_3_MASK).count_ones();
        if t3 >= 4 {
            return Era::Modern;
        }
        let t2 = (mask & TechId::TIER_2_MASK).count_ones();
        if t2 >= 5 || t3 >= 1 {
            return Era::Rail;
        }
        let t1 = (mask & TechId::TIER_1_MASK).count_ones();
        if t1 >= 4 || t2 >= 1 {
            Era::Napoleonic
        } else {
            Era::Ancient
        }
    }

    /// Derived simulation multipliers & limits for this polity.
    #[inline]
    pub fn effects(&self) -> PolityTechEffects {
        let mut e = PolityTechEffects::ancient_base();
        let mask = self.bitmask();
        if mask == 0 {
            return e;
        }
        let has = |id: TechId| (mask & id.bit()) != 0;

        // Logistics & Roads
        // ImperialRoads and Railways unlock infrastructure without speeding up off-road foot marches:
        // Stone Highways boost any army symmetrically, while Railways require the Railways tech to operate.
        if has(TechId::ImperialRoads) {
            e.land_diff_rate *= 1.25;
            e.land_decay *= 0.85;
            e.max_road_tier = Some(RoadTier::Road);
        }
        if has(TechId::Railways) {
            e.land_diff_rate *= 1.50;
            e.land_decay *= 0.85;
            e.max_road_tier = Some(RoadTier::Rail);
            e.road_profile.rail_mult = RoadTier::Rail.speed_mult();
            e.road_profile.can_use_rail = true;
        }
        if has(TechId::Motorization) {
            e.army_speed_km_per_day = 36.0; // Motorized cross-country; 126 km/d on roads, 216 km/d on rail.
            e.land_diff_rate *= 1.40;
            e.land_decay *= 0.82;
            e.road_profile.road_mult = 3.5;
            e.road_profile.rail_mult = 6.0;
            e.road_profile.can_use_rail = true;
            e.fording_time_mult *= 0.75;
        }

        if has(TechId::SupplyTrains) {
            e.attrition_mult *= 0.70;
            e.fording_time_mult *= 0.85;
        }
        if has(TechId::PreservedRations) {
            e.attrition_mult *= 0.70;
            e.army_speed_km_per_day *= 1.20;
        }
        if has(TechId::StrategicReserves) {
            e.attrition_mult *= 0.80;
            e.reinforce_mult *= 1.40;
        }

        // Signaling & Command
        if has(TechId::Semaphore) {
            e.order_cooldown_days = 5.0;
            e.scout_order_cooldown_days = 2.0;
            e.land_diff_rate *= 1.15;
        }
        if has(TechId::PostalRelays) {
            e.order_cooldown_days = 3.5;
            e.land_diff_rate *= 1.08;
        }
        if has(TechId::Telegraph) {
            e.order_cooldown_days = 2.0;
            e.scout_order_cooldown_days = 1.0;
            e.land_diff_rate *= 1.20;
            e.university_rp = 0.85;
        }
        if has(TechId::GeneralStaff) {
            e.order_cooldown_days = 1.25;
            e.morale_recovery_mult *= 1.50;
        }
        if has(TechId::Radio) {
            e.order_cooldown_days = 0.5;
            e.scout_order_cooldown_days = 0.0;
            e.land_diff_rate *= 1.15;
            e.sea_diff_scale *= 1.25;
        }

        if has(TechId::SignalsIntelligence) {
            e.order_cooldown_days = 0.25;
            e.army_combat_mult *= 1.10;
            e.fleet_combat_mult *= 1.10;
        }

        // Optics & Recon
        if has(TechId::Spyglass) {
            e.vision_mult *= 1.25;
        }
        if has(TechId::Rangefinders) {
            e.vision_mult *= 1.30;
            e.fleet_combat_mult *= 1.18;
        }
        if has(TechId::AerialRecon) {
            e.vision_mult *= 1.35;
            e.ridge_shadow_mult *= 0.50;
        }
        if has(TechId::SurveyCorps) {
            e.vision_mult *= 1.10;
            e.ridge_shadow_mult *= 0.85;
        }
        if has(TechId::ObservationBalloons) {
            e.vision_mult *= 1.10;
            e.ridge_shadow_mult *= 0.85;
        }
        if has(TechId::Radar) {
            e.vision_mult *= 1.20;
            e.fleet_combat_mult *= 1.15;
            e.fleet_engage_km = e.fleet_engage_km.max(85.0);
        }

        // Warfare & Siege
        if has(TechId::Artillery) {
            e.army_combat_mult *= 1.25;
            e.entrench_cap_def = 0.45;
            e.army_engage_km = e.army_engage_km.max(34.0);
        }
        if has(TechId::Rifling) {
            e.army_combat_mult *= 1.30;
            e.garrison_mult *= 1.20;
            e.reinforce_mult *= 1.25;
            e.entrench_cap_def = 0.85;
            e.army_engage_km = e.army_engage_km.max(44.0);
        }
        if has(TechId::CombinedArms) {
            e.army_combat_mult *= 1.35;
            e.siege_speed_mult *= 1.35;
            e.entrench_pierce = 0.55;
            e.fording_time_mult *= 0.70;
            e.army_engage_km = e.army_engage_km.max(56.0);
        }
        if has(TechId::ProfessionalDrill) {
            e.morale_loss_mult *= 0.80;
        }
        if has(TechId::MachineGuns) {
            e.garrison_mult *= 1.25;
            e.entrench_cap_def = 1.00;
        }
        if has(TechId::ArmoredSpearheads) {
            e.army_combat_mult *= 1.15;
            e.flank_mult *= 1.50;
        }

        // Maritime & Trade
        if has(TechId::Cartography) {
            e.shipping_max_km = 3200.0;
            e.fleet_speed_km_per_day = 160.0;
            e.sea_diff_scale *= 1.55;
            e.sea_decay *= 0.80;
            e.shipyard_days = 45.0;
            e.fleet_engage_km = e.fleet_engage_km.max(50.0);
        }
        if has(TechId::Steamships) {
            e.shipping_max_km = 6500.0;
            e.fleet_speed_km_per_day = 380.0;
            e.sea_diff_scale *= 1.50;
            e.sea_decay *= 0.85;
            e.fleet_combat_mult *= 1.25;
            e.shipyard_days = 35.0;
            e.fleet_engage_km = e.fleet_engage_km.max(65.0);
        }
        if has(TechId::BlueWater) {
            e.shipping_max_km = 14000.0;
            e.fleet_speed_km_per_day = 650.0;
            e.sea_diff_scale *= 1.35;
            e.sea_decay *= 0.82;
            e.shipyard_days = 30.0;
            e.sea_ice_passable = true;
        }
        if has(TechId::CharteredCompanies) {
            e.trade_mult *= 1.10;
        }
        if has(TechId::DryDockYards) {
            e.shipyard_days *= 0.75;
            e.fleet_combat_mult *= 1.10;
        }
        if has(TechId::ContainerPorts) {
            e.trade_mult *= 1.15;
        }

        // Administration & Society
        if has(TechId::CivilService) {
            e.admin_mult *= 0.88;
            e.settle_mult *= 1.25;
        }
        if has(TechId::Banking) {
            e.market_mult *= 1.15;
        }
        if has(TechId::Industrialization) {
            e.extra_slots += 1;
        }
        if has(TechId::PublicSchooling) {
            e.university_rp += 0.15;
            e.settle_mult *= 1.25;
        }
        if has(TechId::MassMedia) {
            e.admin_mult *= 0.85;
            e.settle_mult *= 1.50;
        }
        if has(TechId::UrbanPlanning) {
            e.extra_slots += 1;
        }

        e
    }
}

/// Effective simulation modifiers derived from a polity's unlocked technologies.
#[derive(Clone, Copy, Debug)]
pub struct PolityTechEffects {
    pub land_diff_rate: f32,
    pub land_decay: f32,
    /// Scale factor applied to the GPU's base sea diffusion for this polity.
    pub sea_diff_scale: f32,
    pub sea_decay: f32,
    pub army_speed_km_per_day: f32,
    pub fleet_speed_km_per_day: f32,
    pub shipping_max_km: f32,
    pub shipyard_days: f32,
    pub sea_ice_passable: bool,
    /// Per-unit command cooldown (sim-days) for armies and fleets.
    pub order_cooldown_days: f32,
    /// Per-unit command cooldown (sim-days) for scout detachments.
    pub scout_order_cooldown_days: f32,
    /// Multiplier on base sight radii (Optics).
    pub vision_mult: f32,
    /// Multiplier on mountain-ridge LoS blocking (`1.0` full shadow, `0.5` Aerial Recon).
    pub ridge_shadow_mult: f32,
    pub scout_speed_mult: f32,
    pub army_combat_mult: f32,
    pub fleet_combat_mult: f32,
    /// Land army flat-ground firing radius (km); scales with Warfare tech (`26 -> 34 -> 44 -> 56`),
    /// boosted by elevation and clipped by mountain ridges via shared LoS geometry.
    pub army_engage_km: f32,
    /// Naval squadron firing & convoy-intercept radius (km); scales with Maritime / Radar tech (`38 -> 50 -> 65 -> 85`).
    pub fleet_engage_km: f32,
    pub garrison_mult: f32,
    pub reinforce_mult: f32,
    pub siege_speed_mult: f32,
    /// Maximum additive defense bonus from full (`1.0`) field entrenchment.
    pub entrench_cap_def: f32,
    /// Fraction (`0..1`) of enemy field entrenchment pierced when attacking.
    pub entrench_pierce: f32,
    pub university_rp: f32,
    pub max_road_tier: Option<RoadTier>,
    pub road_profile: RoadSpeedProfile,
    /// Multiplier on hunger / disease losses out of supply.
    pub attrition_mult: f32,
    /// Multiplier on morale lost in battle (lower = steadier).
    pub morale_loss_mult: f32,
    pub morale_recovery_mult: f32,
    /// Scales the bonus damage dealt to flanked armies.
    pub flank_mult: f32,
    pub trade_mult: f32,
    pub market_mult: f32,
    /// Lower values widen the income a realm governs free of administration
    /// costs (the allowance is divided by this).
    pub admin_mult: f32,
    /// How quickly occupied cities settle down.
    pub settle_mult: f32,
    /// Extra building slots in every city.
    pub extra_slots: usize,
    /// Multiplier on unbridged river fording duration (lower = better pontoons / engineers).
    pub fording_time_mult: f32,
}

impl PolityTechEffects {
    pub fn ancient_base() -> Self {
        let a = Era::Ancient.params();
        Self {
            land_diff_rate: a.land_diff_rate,
            land_decay: a.land_decay,
            sea_diff_scale: 1.0,
            sea_decay: a.sea_decay,
            army_speed_km_per_day: a.army_speed_km_per_day,
            fleet_speed_km_per_day: a.fleet_speed_km_per_day,
            shipping_max_km: a.shipping_max_km,
            shipyard_days: 40.0,
            sea_ice_passable: false,
            order_cooldown_days: 10.0,
            scout_order_cooldown_days: 4.0,
            vision_mult: 1.0,
            ridge_shadow_mult: 1.0,
            scout_speed_mult: 1.0,
            army_combat_mult: 1.0,
            fleet_combat_mult: 1.0,
            army_engage_km: 26.0,
            fleet_engage_km: 38.0,
            garrison_mult: 1.0,
            reinforce_mult: 1.0,
            siege_speed_mult: 1.0,
            entrench_cap_def: 0.25,
            entrench_pierce: 0.0,
            university_rp: 0.65,
            max_road_tier: None,
            road_profile: RoadSpeedProfile::foot_base(),
            attrition_mult: 1.0,
            morale_loss_mult: 1.0,
            morale_recovery_mult: 1.0,
            flank_mult: 1.0,
            trade_mult: 1.0,
            market_mult: 1.0,
            admin_mult: 1.0,
            settle_mult: 1.0,
            extra_slots: 0,
            fording_time_mult: 1.0,
        }
    }
}

/// How a polity's land forces utilize constructed Stone Highways and Railways.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoadSpeedProfile {
    /// Speed multiplier on Stone Highways (and on Railways walked on foot without rail tech).
    pub road_mult: f32,
    /// Speed multiplier when operating trains on Railways (`can_use_rail == true`).
    pub rail_mult: f32,
    /// Whether this polity can operate rail traffic (requires [`TechId::Railways`]).
    pub can_use_rail: bool,
}

impl RoadSpeedProfile {
    /// Base profile for polities without `Railways` or `Motorization`:
    /// Stone Highways work symmetrically for everyone; Railways can only be walked as roads.
    pub fn foot_base() -> Self {
        let rm = RoadTier::Road.speed_mult();
        Self {
            road_mult: rm,
            rail_mult: rm,
            can_use_rail: false,
        }
    }

    /// Decode a `road_grid` byte (`0..255`) into `(speed_mult, min_land_cond)` for this polity.
    #[inline]
    pub fn for_byte(self, v: u8) -> (f32, f32) {
        if v >= 200 {
            if self.can_use_rail {
                (self.rail_mult, 0.88)
            } else {
                (self.road_mult, 0.65)
            }
        } else if v >= 60 {
            (self.road_mult, 0.65)
        } else {
            (1.0, 0.0)
        }
    }

    /// Highest possible speed multiplier on any cell (for admissible A* heuristics).
    #[inline]
    pub fn max_mult(self) -> f32 {
        let rail = if self.can_use_rail { self.rail_mult } else { self.road_mult };
        self.road_mult.max(rail).max(1.0)
    }

    /// Mask rail capability off when no railways exist on the map, keeping A* heuristics tight.
    #[inline]
    pub fn for_map(self, has_any_rail: bool) -> Self {
        if has_any_rail {
            self
        } else {
            Self {
                can_use_rail: false,
                ..self
            }
        }
    }
}

// ---------------------------------------------------------------------------
// City-to-City Roads & Railways
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum RoadTier {
    /// Stone highway (ImperialRoads): 2.0x march speed for all realms, +0.45 GPU infra weight.
    Road,
    /// Steam railway (Railways): 7.5x march speed for rail-capable realms, +1.0 GPU infra weight.
    Rail,
}

impl RoadTier {
    pub fn label(self) -> &'static str {
        match self {
            Self::Road => "Stone Highway",
            Self::Rail => "Railway",
        }
    }

    pub fn required_tech(self) -> TechId {
        match self {
            Self::Road => TechId::ImperialRoads,
            Self::Rail => TechId::Railways,
        }
    }

    /// Max direct great-circle / land corridor span between connected sites (km).
    pub fn max_length_km(self) -> f32 {
        match self {
            Self::Road => 1100.0,
            Self::Rail => 2200.0,
        }
    }

    /// Gold cost to lay a fresh corridor of `length_km`.
    pub fn build_cost(self, length_km: f32) -> f32 {
        let km = length_km.max(60.0);
        match self {
            Self::Road => (24.0 + 0.065 * km).round(),
            Self::Rail => (44.0 + 0.115 * km).round(),
        }
    }

    /// Sim-days required to lay a fresh corridor of `length_km` from origin to destination.
    pub fn build_days(self, length_km: f32) -> f32 {
        let km = length_km.max(60.0);
        match self {
            Self::Road => (10.0 + km / 35.0).round(),
            Self::Rail => (16.0 + km / 28.0).round(),
        }
    }

    /// Sim-days required to upgrade an existing Stone Highway to this tier.
    pub fn upgrade_days(self, length_km: f32) -> f32 {
        let km = length_km.max(60.0);
        match self {
            Self::Road => self.build_days(km),
            Self::Rail => (10.0 + km / 40.0).round(),
        }
    }

    /// Daily maintenance upkeep.
    pub fn upkeep(self) -> f32 {
        match self {
            Self::Road => 0.04,
            Self::Rail => 0.09,
        }
    }

    /// Encoded value in the 1440x720 `road_grid` / `infra_tex` R channel (`0..255`).
    pub fn raster_value(self) -> u8 {
        match self {
            Self::Road => 115, // ~0.45
            Self::Rail => 255, // 1.00
        }
    }

    /// Base foot-army speed multiplier on a pixel of this tier.
    pub fn speed_mult(self) -> f32 {
        match self {
            Self::Road => 2.0,
            Self::Rail => 7.5,
        }
    }
}

/// Reference to a land site endpoint (City) for road/rail networks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum SiteRef {
    City(u32),
}

fn default_road_throughput() -> f32 {
    1.0
}

fn default_road_built_frac() -> f32 {
    1.0
}

/// A constructed (or actively growing) overland road or railway linking two sites.
/// Construction grows linearly along `waypoints` from `from` (the builder's site) toward `to`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Road {
    pub id: u32,
    pub owner: usize,
    pub from: SiteRef,
    pub to: SiteRef,
    pub tier: RoadTier,
    /// Smoothed overland waypoints `(lat_rad, lon_rad)` ordered from `from` to `to`.
    pub waypoints: Vec<(f32, f32)>,
    pub length_km: f32,
    /// Overland corridor security / throughput (`0..=1`), choked by war or raiding forces.
    #[serde(default = "default_road_throughput")]
    pub throughput: f32,
    /// Fraction (`0..=1`) of `tier` constructed from `from` toward `to` (`1.0` = finished).
    #[serde(default = "default_road_built_frac")]
    pub built_frac: f32,
    /// Total sim-days for the active construction pass (`0.0` once complete).
    #[serde(default)]
    pub build_total_days: f32,
    /// Previous completed tier when upgrading an existing corridor (e.g. `Some(Road)` while
    /// laying `Rail` over a finished Stone Highway).
    #[serde(default)]
    pub base_tier: Option<RoadTier>,
    /// True when the active construction front is currently paused by war, siege, or hostiles.
    #[serde(skip)]
    pub build_stalled: bool,
    /// Last `built_frac` quantized into `road_grid` (avoids needless GPU re-uploads every frame).
    #[serde(skip)]
    pub last_raster_frac: f32,
    /// Daily overland trade cargo flowing along this corridor (gold/day, derived each snapshot).
    #[serde(skip)]
    pub cargo_value: f32,
    /// Number of active overland trade trunks routed over this leg (derived each snapshot).
    #[serde(skip)]
    pub trunk_count: u16,
    /// Cached 60 km resampled points along `waypoints` for fast snapshot security checks.
    #[serde(skip)]
    pub samples_60km: Vec<(f32, f32)>,
}

impl Road {
    pub fn connects(&self, a: SiteRef, b: SiteRef) -> bool {
        (self.from == a && self.to == b) || (self.from == b && self.to == a)
    }

    pub fn is_complete(&self) -> bool {
        self.built_frac >= 1.0 - 1e-4
    }

    pub fn is_upgrading(&self) -> bool {
        !self.is_complete() && self.base_tier.is_some()
    }

    /// Operational end-to-end tier for trade & basin catchment (`None` while a fresh link
    /// has not yet reached its destination; `Some(Road)` while a finished Road upgrades to Rail).
    pub fn completed_tier(&self) -> Option<RoadTier> {
        if self.is_complete() {
            Some(self.tier)
        } else {
            self.base_tier
        }
    }

    /// Whether any completed Railway track currently sits on the ground along this corridor.
    pub fn has_any_rail_segment(&self) -> bool {
        self.tier == RoadTier::Rail && self.built_frac > 0.01
    }

    pub fn remaining_days(&self) -> f32 {
        if self.is_complete() {
            0.0
        } else {
            ((1.0 - self.built_frac).max(0.0) * self.build_total_days).max(0.0)
        }
    }

    /// Active daily upkeep proportional to completed work on the ground.
    pub fn active_upkeep(&self) -> f32 {
        let f = self.built_frac.clamp(0.0, 1.0);
        if self.is_complete() {
            self.tier.upkeep()
        } else if let Some(base) = self.base_tier {
            base.upkeep() + (self.tier.upkeep() - base.upkeep()) * f
        } else {
            self.tier.upkeep() * f
        }
    }

    /// Split `waypoints` at arc-length fraction `frac` (`0..=1`) into `(built_prefix, planned_suffix)`.
    pub fn split_at_frac(&self, frac: f32) -> (Vec<(f32, f32)>, Vec<(f32, f32)>) {
        split_polyline_at_frac(&self.waypoints, frac)
    }

    /// Geographic `(lat_rad, lon_rad)` of the active construction head (railhead / roadhead).
    pub fn head_pos(&self) -> Option<(f32, f32)> {
        let wps = &self.waypoints;
        if wps.is_empty() {
            return None;
        }
        if self.is_complete() || wps.len() < 2 {
            return wps.last().copied();
        }
        let f = self.built_frac.clamp(0.0, 1.0);
        if f <= 1e-5 {
            return wps.first().copied();
        }
        if f >= 1.0 - 1e-5 {
            return wps.last().copied();
        }
        let total: f32 = wps.windows(2).map(|w| great_circle_km(w[0].0, w[0].1, w[1].0, w[1].1)).sum();
        if total <= 1e-4 {
            return wps.last().copied();
        }
        let target = total * f;
        let mut acc = 0.0f32;
        let last_seg = wps.len() - 2;
        for (i, w) in wps.windows(2).enumerate() {
            let seg = great_circle_km(w[0].0, w[0].1, w[1].0, w[1].1);
            let next_acc = acc + seg;
            if next_acc >= target || i == last_seg {
                let t = if seg > 1e-5 { ((target - acc) / seg).clamp(0.0, 1.0) } else { 1.0 };
                let (a, b) = (w[0], w[1]);
                let mut dlon = b.1 - a.1;
                if dlon > std::f32::consts::PI {
                    dlon -= std::f32::consts::TAU;
                } else if dlon < -std::f32::consts::PI {
                    dlon += std::f32::consts::TAU;
                }
                return Some((a.0 + (b.0 - a.0) * t, a.1 + dlon * t));
            }
            acc = next_acc;
        }
        wps.last().copied()
    }
}

/// Interpolate a `(lat_rad, lon_rad)` polyline at arc-length fraction `frac` (`0..=1`),
/// returning `(prefix, suffix)` joined at the split vertex.
pub fn split_polyline_at_frac(wps: &[(f32, f32)], frac: f32) -> (Vec<(f32, f32)>, Vec<(f32, f32)>) {
    if wps.len() < 2 {
        return (wps.to_vec(), Vec::new());
    }
    let f = frac.clamp(0.0, 1.0);
    if f <= 1e-5 {
        return (Vec::new(), wps.to_vec());
    }
    if f >= 1.0 - 1e-5 {
        return (wps.to_vec(), Vec::new());
    }
    let segs: Vec<f32> = wps.windows(2).map(|w| great_circle_km(w[0].0, w[0].1, w[1].0, w[1].1)).collect();
    let total: f32 = segs.iter().sum();
    if total <= 1e-4 {
        return (wps.to_vec(), Vec::new());
    }
    let target = total * f;
    let mut acc = 0.0f32;
    let mut prefix = Vec::with_capacity(wps.len());
    prefix.push(wps[0]);
    for (i, &seg) in segs.iter().enumerate() {
        let next_acc = acc + seg;
        if next_acc >= target || i + 1 == segs.len() {
            let t = if seg > 1e-5 { ((target - acc) / seg).clamp(0.0, 1.0) } else { 1.0 };
            let a = wps[i];
            let b = wps[i + 1];
            let mut dlon = b.1 - a.1;
            if dlon > std::f32::consts::PI {
                dlon -= std::f32::consts::TAU;
            } else if dlon < -std::f32::consts::PI {
                dlon += std::f32::consts::TAU;
            }
            let mid = (a.0 + (b.0 - a.0) * t, a.1 + dlon * t);
            prefix.push(mid);
            let mut suffix = Vec::with_capacity(wps.len() - i);
            suffix.push(mid);
            suffix.extend_from_slice(&wps[i + 1..]);
            return (prefix, suffix);
        }
        prefix.push(wps[i + 1]);
        acc = next_acc;
    }
    (wps.to_vec(), Vec::new())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tech_tree_prerequisites_and_era_progression() {
        let mut st = TechState::for_start_era(Era::Ancient);
        assert_eq!(st.derived_era(), Era::Ancient);
        assert!(st.can_research(TechId::ImperialRoads));
        assert!(!st.can_research(TechId::Railways));

        for t in [TechId::ImperialRoads, TechId::SupplyTrains, TechId::Semaphore, TechId::Spyglass] {
            st.unlocked.push(t);
        }
        assert_eq!(st.derived_era(), Era::Napoleonic);
        assert!(st.can_research(TechId::Railways));

        st.unlocked.push(TechId::Railways);
        assert_eq!(st.derived_era(), Era::Napoleonic);
        for t in [TechId::Telegraph, TechId::Steamships, TechId::Rifling, TechId::Industrialization] {
            st.unlocked.push(t);
        }
        assert_eq!(st.derived_era(), Era::Rail);

        for t in [TechId::Motorization, TechId::Radio, TechId::BlueWater, TechId::MassMedia] {
            st.unlocked.push(t);
        }
        assert_eq!(st.derived_era(), Era::Modern);
    }

    #[test]
    fn every_branch_is_a_six_step_chain_and_old_saves_backfill() {
        let mut seen = 0u64;
        for b in TechBranch::ALL {
            let chain = TechId::by_branch(b);
            assert_eq!(chain[0].prereq(), None);
            for w in chain.windows(2) {
                assert_eq!(w[1].prereq(), Some(w[0]));
                assert!(w[1].cost_rp() > w[0].cost_rp(), "{:?} should cost more than {:?}", w[1], w[0]);
            }
            for t in chain {
                assert_eq!(t.branch(), b);
                seen |= t.bit();
            }
        }
        assert_eq!(seen.count_ones() as usize, TechId::STANDARD_COUNT);
        assert_eq!(TechId::ALL.len(), TechId::STANDARD_COUNT + 1);

        // Nuclear Weapons requires Modern era + Combined Arms + Radio and is not pre-unlocked on Modern start.
        let mut st_mod = TechState::for_start_era(Era::Modern);
        assert!(!st_mod.has(TechId::NuclearWeapons));
        assert!(st_mod.can_research(TechId::NuclearWeapons));
        st_mod.unlocked.retain(|&t| t != TechId::Radio);
        assert!(!st_mod.can_research(TechId::NuclearWeapons));

        // A finished tree from a 15-tech save keeps everything and gains the steps between.
        let mut st = TechState { unlocked: vec![TechId::Motorization, TechId::Railways, TechId::ImperialRoads], ..Default::default() };
        st.backfill_prereqs();
        assert!(st.has(TechId::SupplyTrains) && st.has(TechId::PreservedRations));
        assert!(st.can_research(TechId::StrategicReserves));
        assert_eq!(st.unlocked.len(), 5);
    }

    #[test]
    fn signaling_and_optics_scale_monotonically() {
        let mut st = TechState::for_start_era(Era::Ancient);
        let e0 = st.effects();
        assert_eq!(e0.order_cooldown_days, 10.0);
        assert_eq!(e0.vision_mult, 1.0);

        st.unlocked.push(TechId::Semaphore);
        st.unlocked.push(TechId::Spyglass);
        let e1 = st.effects();
        assert!(e1.order_cooldown_days < e0.order_cooldown_days);
        assert!(e1.vision_mult > e0.vision_mult);

        st.unlocked.push(TechId::Telegraph);
        st.unlocked.push(TechId::Rangefinders);
        let e2 = st.effects();
        assert!(e2.order_cooldown_days < e1.order_cooldown_days);
        assert!(e2.vision_mult > e1.vision_mult);

        st.unlocked.push(TechId::Radio);
        st.unlocked.push(TechId::AerialRecon);
        let e3 = st.effects();
        assert!(e3.order_cooldown_days < e2.order_cooldown_days);
        assert!(e3.vision_mult > e2.vision_mult);
        assert!(e3.ridge_shadow_mult < 1.0);
    }

    #[test]
    fn road_and_rail_speed_profiles_enforce_symmetry_and_rail_operation() {
        let ancient = TechState::for_start_era(Era::Ancient).effects();
        let mut st_road = TechState::for_start_era(Era::Ancient);
        st_road.unlocked.push(TechId::ImperialRoads);
        let roads = st_road.effects();

        let mut st_rail = st_road.clone();
        st_rail.unlocked.push(TechId::Railways);
        let rail = st_rail.effects();

        let mut st_mot = st_rail.clone();
        st_mot.unlocked.push(TechId::Motorization);
        let mot = st_mot.effects();

        // Off-road foot speed stays identical across Ancient, ImperialRoads, and Railways.
        assert_eq!(ancient.army_speed_km_per_day, 18.0);
        assert_eq!(roads.army_speed_km_per_day, ancient.army_speed_km_per_day);
        assert_eq!(rail.army_speed_km_per_day, ancient.army_speed_km_per_day);

        // Stone highways work symmetrically for Ancient, ImperialRoads, and Railways realms.
        let road_b = RoadTier::Road.raster_value();
        assert_eq!(ancient.road_profile.for_byte(road_b), (2.0, 0.65));
        assert_eq!(roads.road_profile.for_byte(road_b), (2.0, 0.65));
        assert_eq!(rail.road_profile.for_byte(road_b), (2.0, 0.65));

        // Railways require Railways tech to operate trains; others only walk the graded right-of-way.
        let rail_b = RoadTier::Rail.raster_value();
        assert_eq!(ancient.road_profile.for_byte(rail_b), (2.0, 0.65));
        assert_eq!(roads.road_profile.for_byte(rail_b), (2.0, 0.65));
        assert_eq!(rail.road_profile.for_byte(rail_b), (7.5, 0.88));

        // Motorization boosts cross-country, paved highways, and modern railways.
        assert!(mot.army_speed_km_per_day > ancient.army_speed_km_per_day);
        assert!(mot.army_speed_km_per_day * mot.road_profile.for_byte(road_b).0 > 120.0);
        assert!(mot.army_speed_km_per_day * mot.road_profile.for_byte(rail_b).0 > 200.0);
    }
}
