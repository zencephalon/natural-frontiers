//! Napoleon — Aggressive Continental Blitzkrieg & Power Supremacy WASM Personality.
//! Prioritizes warfare tech, railway troop networks, city founding, multi-corps
//! flanked sieges, and opportunistic wars against isolated neighbors.

mod nf_sdk;
use nf_sdk::*;

export_brain!("Napoleon (Blitzkrieg)", decide);

const TECH_PRIORITY: &[&str] = &[
    "NuclearWeapons",
    "CombinedArms",
    "ArmoredSpearheads",
    "Rifling",
    "MachineGuns",
    "Railways",
    "Telegraph",
    "Radio",
    "Motorization",
    "StrategicReserves",
    "Artillery",
    "ProfessionalDrill",
    "Industrialization",
    "PublicSchooling",
    "Banking",
];

fn decide(obs: &Obs, cmds: &mut CmdBuf) {
    let mut gold = obs.treasury;

    // 1. Research steering (prioritize military & rail mobility; take NuclearWeapons when ready).
    if obs.active_tech.is_empty() || obs.active_rp < 20.0 || obs.can_research("NuclearWeapons") {
        if let Some(&want) = TECH_PRIORITY.iter().find(|&&t| obs.can_research(t)) {
            if obs.active_tech != want {
                cmds.set_tech(want);
            }
        }
    }
    let want_fund = if obs.active_tech == "NuclearWeapons" && obs.treasury > 80.0 {
        "National"
    } else if obs.net > 6.0 && obs.treasury > 200.0 {
        "Crash"
    } else if obs.net > 3.0 && obs.treasury > 110.0 {
        "Generous"
    } else if obs.net > 1.5 && obs.treasury > 70.0 {
        "Modest"
    } else {
        "None"
    };
    if obs.funding != want_fund {
        cmds.set_funding(want_fund);
    }

    // 2. Proposals & Victory-Clock Emergency Diplomacy.
    for pr in &obs.proposals {
        if pr.kind == "Alliance" && obs.polities.iter().filter(|p| p.alive && p.rel == "Alliance").count() < 2 {
            cmds.accept_proposal(pr.id);
        } else if pr.kind == "Peace" && pr.white && obs.urgent_victory_threat().is_some_and(|t| t != pr.from) {
            cmds.accept_proposal(pr.id);
        }
    }
    if let Some(threat) = obs.urgent_victory_threat() {
        if obs.allied_with(threat) {
            cmds.break_alliance(threat);
        } else if !obs.at_war_with(threat) {
            cmds.declare_war(threat);
        }
    } else if !obs.any_war() && obs.day >= 65.0 && obs.my_armies.len() >= 3 && obs.manpower_k > 35.0 {
        // Opportunistic strike on a weaker reachable neighbor on the same landmass.
        if let Some(cap) = obs.my_cities.iter().find(|c| c.capital).or_else(|| obs.my_cities.first()) {
            let target = obs
                .polities
                .iter()
                .filter(|p| {
                    p.id != obs.me
                        && p.alive
                        && p.rel == "Peace"
                        && p.truce < 0.5
                        && p.power_pct < obs.power_pct * 1.15
                })
                .filter(|p| {
                    obs.enemy_cities
                        .iter()
                        .any(|ec| ec.owner == p.id && same_landmass(cap.lat, cap.lon, ec.lat, ec.lon) && dist_km(cap.lat, cap.lon, ec.lat, ec.lon) < 1200.0)
                })
                .min_by(|a, b| a.power_pct.total_cmp(&b.power_pct));
            if let Some(t) = target {
                log(&format!("Napoleon launches blitz against {}", t.name));
                cmds.declare_war(t.id);
            }
        }
    }

    // 3. Economy: railways first (mobility + overland trade), smart 2-University cap, markets & forts, new cities.
    if let Some(rc) = obs.road_cands.first() {
        if gold >= rc.cost + 20.0 {
            cmds.build_road(rc.from_id, rc.to_id, &rc.tier);
            gold -= rc.cost;
        }
    }
    let unis = obs.uni_count();
    for ci in &obs.my_cities {
        if ci.building || ci.siege > 0.01 {
            continue;
        }
        let pref: &[&str] = if unis < 2 {
            &["University", "Market", "CustomHouse", "Granary", "Depot", "Fortress"]
        } else {
            &["Market", "CustomHouse", "Depot", "Granary", "Fortress", "Bastion"]
        };
        for &bname in pref {
            if let Some((_, cost)) = ci.can_build.iter().find(|(b, _)| b == bname) {
                if gold >= *cost + 25.0 {
                    cmds.build_upgrade(ci.id, bname);
                    gold -= *cost;
                    break;
                }
            }
        }
    }
    if gold >= 95.0 && !obs.any_war() && obs.my_cities.len() < 16 {
        if let Some(anchor) = obs.my_cities.get((obs.day as usize) % obs.my_cities.len().max(1)) {
            if let Some((la, lo)) = find_city_site(anchor.lat, anchor.lon, obs.day as u32 + obs.me as u32) {
                cmds.found_city(la, lo);
                gold -= 55.0;
            }
        }
    }

    // 4. Recruitment: maintain a strong field army proportional to income & manpower.
    let target_armies = ((obs.my_cities.len() / 2).max(2) + if obs.any_war() { 2 } else { 1 }).min(10);
    if obs.my_armies.len() < target_armies && gold >= 65.0 && obs.manpower_k >= 25.0 && (obs.net > 0.6 || obs.any_war()) {
        if let Some(ci) = obs.my_cities.iter().find(|c| c.siege <= 0.01 && c.unrest < 0.2) {
            cmds.raise_army(ci.lat, ci.lon);
            gold -= 50.0;
        }
    }
    let _ = gold;

    // 5. Military maneuvering: relieve sieges, flank & envelop war targets on the clear river bank!
    let war_cities: Vec<&EnemyCity> = obs.enemy_cities.iter().filter(|c| obs.at_war_with(c.owner)).collect();
    let war_armies: Vec<&EnemyArmy> = obs.enemy_armies.iter().filter(|a| obs.at_war_with(a.owner) && !a.embarked).collect();

    for (idx, a) in obs.my_armies.iter().enumerate() {
        if a.routing || a.mustering || a.embarked || a.cd > 0.1 {
            continue;
        }
        // Save battered/cut-off corps.
        if (a.mor < 0.42 || a.sup == "CutOff") && !a.combat {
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
        // Relieve besieged home city first.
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
            continue;
        }
        // Attack nearest reachable enemy city: even-indexed corps pin/assault, odd-indexed corps flank from >120 deg!
        if let Some(tgt) = war_cities
            .iter()
            .filter(|c| same_landmass(a.lat, a.lon, c.lat, c.lon))
            .min_by(|x, y| dist_km(a.lat, a.lon, x.lat, x.lon).total_cmp(&dist_km(a.lat, a.lon, y.lat, y.lon)))
        {
            let d_now = dist_km(a.lat, a.lon, tgt.lat, tgt.lon);
            let d_dest = dist_km(a.dest_lat, a.dest_lon, tgt.lat, tgt.lon);
            if d_now <= 32.0 || (a.moving && d_dest <= 36.0) {
                continue; // Already besieging or committed to the flank!
            }
            cmds.posture("army", a.id, "engage");
            let sign = if idx % 2 == 0 { 1.0 } else { -1.0 };
            if (idx % 2 == 1 || tgt.garrison_k > 1.0 || has_river_between(a.lat, a.lon, tgt.lat, tgt.lon))
                && find_flank_pt(a.lat, a.lon, tgt.lat, tgt.lon, sign).is_some()
            {
                let (fla, flo) = find_flank_pt(a.lat, a.lon, tgt.lat, tgt.lon, sign).unwrap();
                cmds.order_army(a.id, fla, flo, true, false);
            } else {
                cmds.order_army(a.id, tgt.lat, tgt.lon, true, false);
            }
        } else if let Some(ea) = war_armies
            .iter()
            .filter(|e| same_landmass(a.lat, a.lon, e.lat, e.lon))
            .min_by(|x, y| dist_km(a.lat, a.lon, x.lat, x.lon).total_cmp(&dist_km(a.lat, a.lon, y.lat, y.lon)))
        {
            cmds.pursue("army", a.id, "army", ea.id, true);
        }
    }

    // 6. Fleets: blockade hostile ports (especially University ports!).
    let war_ports: Vec<&EnemyCity> = war_cities.iter().copied().filter(|c| c.port).collect();
    for (idx, f) in obs.my_fleets.iter().enumerate() {
        if f.cd > 0.1 || f.moving || f.combat || war_ports.is_empty() {
            continue;
        }
        let tgt = war_ports[idx % war_ports.len()];
        if dist_km(f.lat, f.lon, tgt.lat, tgt.lon) > 65.0 {
            cmds.order_fleet(f.id, tgt.lat, tgt.lon);
        }
    }
}
