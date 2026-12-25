//! Bismarck — Realpolitik Industrializer & Nuclear Deterrent WASM Personality.
//! Builds a disciplined 3-University research core, heavy rail & Grand Market
//! economy, fortified Bastion border lines, high research patronage, and races
//! straight to Modern era + Nuclear Weapons while containing any hegemon.

mod nf_sdk;
use nf_sdk::*;

export_brain!("Bismarck (Realpolitik)", decide);

// Fastest clean path into Modern era (4 Tier-3 techs + CombinedArms + Radio -> NuclearWeapons).
const TECH_PRIORITY: &[&str] = &[
    "NuclearWeapons",
    "Telegraph",
    "PublicSchooling",
    "Industrialization",
    "Railways",
    "Banking",
    "Rifling",
    "MachineGuns",
    "GeneralStaff",
    "Radio",
    "CombinedArms",
    "Motorization",
    "MassMedia",
    "UrbanPlanning",
    "SignalsIntelligence",
];

fn decide(obs: &Obs, cmds: &mut CmdBuf) {
    let mut gold = obs.treasury;

    // 1. Laser-focused tech sprint toward Modern era & Nuclear Weapons.
    if obs.active_tech.is_empty() || obs.active_rp < 20.0 || obs.can_research("NuclearWeapons") {
        if let Some(&want) = TECH_PRIORITY.iter().find(|&&t| obs.can_research(t)) {
            if obs.active_tech != want {
                cmds.set_tech(want);
            }
        }
    }
    let want_fund = if obs.active_tech == "NuclearWeapons" && obs.treasury > 50.0 {
        "National"
    } else if obs.net > 10.0 && obs.treasury > 260.0 {
        "National"
    } else if obs.net > 5.0 && obs.treasury > 160.0 {
        "Crash"
    } else if obs.net > 2.5 && obs.treasury > 100.0 {
        "Generous"
    } else if obs.net > 1.2 && obs.treasury > 65.0 {
        "Modest"
    } else {
        "None"
    };
    if obs.funding != want_fund {
        cmds.set_funding(want_fund);
    }

    // 2. Realpolitik diplomacy: accept useful alliances, make peace in distractions, strike victory threats.
    let allies = obs.polities.iter().filter(|p| p.id != obs.me && p.alive && p.rel == "Alliance").count();
    for pr in &obs.proposals {
        if pr.kind == "Alliance" && allies < 2 && obs.urgent_victory_threat() != Some(pr.from) {
            cmds.accept_proposal(pr.id);
        } else if pr.kind == "Peace" && pr.white && obs.urgent_victory_threat() != Some(pr.from) {
            cmds.accept_proposal(pr.id);
        }
    }
    if let Some(threat) = obs.urgent_victory_threat() {
        if obs.allied_with(threat) {
            cmds.break_alliance(threat);
        } else if !obs.at_war_with(threat) {
            log("Bismarck forms anti-hegemon strike against victory claimant");
            cmds.declare_war(threat);
        }
    }

    // 3. Disciplined economy: cap Universities at 3 (avoid 0.65^rank diminishing trap!),
    //    build Railways, Grand Markets, Custom Houses, and Bastion border citadels.
    if let Some(rc) = obs.road_cands.first() {
        if gold >= rc.cost + 25.0 {
            cmds.build_road(rc.from_id, rc.to_id, &rc.tier);
            gold -= rc.cost;
        }
    }
    let unis = obs.uni_count();
    for ci in &obs.my_cities {
        if ci.building || ci.siege > 0.01 {
            continue;
        }
        let pref: &[&str] = if unis < 3 {
            &["University", "Market", "CustomHouse", "Fortress", "Bastion", "Granary"]
        } else {
            &["Market", "CustomHouse", "Fortress", "Bastion", "Granary", "Depot"]
        };
        for &bname in pref {
            if bname == "University" && unis >= 3 {
                continue;
            }
            if let Some((_, cost)) = ci.can_build.iter().find(|(b, _)| b == bname) {
                if gold >= *cost + 30.0 {
                    cmds.build_upgrade(ci.id, bname);
                    gold -= *cost;
                    break;
                }
            }
        }
    }
    if gold >= 115.0 && !obs.any_war() && obs.my_cities.len() < 14 {
        if let Some(anchor) = obs.my_cities.get((obs.day as usize) % obs.my_cities.len().max(1)) {
            if let Some((la, lo)) = find_city_site(anchor.lat, anchor.lon, obs.day as u32 + 77) {
                cmds.found_city(la, lo);
                gold -= 55.0;
            }
        }
    }

    // 4. Lean, heavily entrenched defensive corps (expand rapidly if at war).
    let target_armies = if obs.any_war() {
        (obs.my_cities.len() / 2 + 2).clamp(3, 9)
    } else {
        (obs.my_cities.len() / 3 + 1).clamp(2, 5)
    };
    if obs.my_armies.len() < target_armies && gold >= 70.0 && obs.manpower_k >= 25.0 && (obs.net > 0.8 || obs.any_war()) {
        if let Some(ci) = obs.my_cities.iter().find(|c| c.siege <= 0.01) {
            cmds.raise_army(ci.lat, ci.lon);
            gold -= 50.0;
        }
    }
    let _ = gold;

    // 5. Defensive entrenchment + surgical counter-attacks on University cities of war enemies.
    let mut war_cities: Vec<&EnemyCity> = obs.enemy_cities.iter().filter(|c| obs.at_war_with(c.owner)).collect();
    war_cities.sort_by(|a, b| b.uni.cmp(&a.uni));

    for (idx, a) in obs.my_armies.iter().enumerate() {
        if a.routing || a.mustering || a.embarked || a.cd > 0.1 {
            continue;
        }
        if (a.mor < 0.45 || a.sup == "CutOff") && !a.combat {
            if let Some(home) = obs
                .my_cities
                .iter()
                .filter(|c| same_landmass(a.lat, a.lon, c.lat, c.lon))
                .min_by(|x, y| dist_km(a.lat, a.lon, x.lat, x.lon).total_cmp(&dist_km(a.lat, a.lon, y.lat, y.lon)))
            {
                if dist_km(a.dest_lat, a.dest_lon, home.lat, home.lon) > 50.0 {
                    cmds.posture("army", a.id, "hold");
                    cmds.order_army(a.id, home.lat, home.lon, true, false);
                }
            }
            continue;
        }
        if let Some(bes) = obs
            .my_cities
            .iter()
            .filter(|c| c.siege > 0.05 && same_landmass(a.lat, a.lon, c.lat, c.lon))
            .min_by(|x, y| dist_km(a.lat, a.lon, x.lat, x.lon).total_cmp(&dist_km(a.lat, a.lon, y.lat, y.lon)))
        {
            if dist_km(a.dest_lat, a.dest_lon, bes.lat, bes.lon) > 40.0 {
                cmds.posture("army", a.id, "engage");
                cmds.order_army(a.id, bes.lat, bes.lon, true, false);
            }
            continue;
        }
        if !obs.any_war() {
            // Keep peacetime corps entrenched at border cities.
            if !a.moving && a.ent < 0.1 {
                cmds.posture("army", a.id, "hold");
            }
            continue;
        }
        // Only counter-attack when holding >= 2 corps; otherwise hold Bastions!
        if obs.my_armies.len() >= 2 {
            if let Some(tgt) = war_cities
                .iter()
                .filter(|c| same_landmass(a.lat, a.lon, c.lat, c.lon) && dist_km(a.lat, a.lon, c.lat, c.lon) < 750.0)
                .next()
            {
                if dist_km(a.lat, a.lon, tgt.lat, tgt.lon) <= 32.0 || (a.moving && dist_km(a.dest_lat, a.dest_lon, tgt.lat, tgt.lon) <= 36.0) {
                    continue;
                }
                let sign = if idx % 2 == 0 { 1.0 } else { -1.0 };
                cmds.posture("army", a.id, "engage");
                if let Some((fla, flo)) = find_flank_pt(a.lat, a.lon, tgt.lat, tgt.lon, sign) {
                    cmds.order_army(a.id, fla, flo, true, false);
                } else {
                    cmds.order_army(a.id, tgt.lat, tgt.lon, true, false);
                }
            }
        }
    }
}
