//! Nelson — Maritime Trade Hegemony & Naval Blockade WASM Personality.
//! Prioritizes maritime/trade techs, Custom Houses, Grand Markets, Rail hubs,
//! allied sea-trade pacts, strong fleets blockading trade/nuclear rivals, and
//! defensive home garrisons.

mod nf_sdk;
use nf_sdk::*;

export_brain!("Nelson (Trade Hegemon)", decide);

const TECH_PRIORITY: &[&str] = &[
    "NuclearWeapons",
    "ContainerPorts",
    "BlueWater",
    "Steamships",
    "DryDockYards",
    "CharteredCompanies",
    "Cartography",
    "Banking",
    "Railways",
    "Industrialization",
    "Telegraph",
    "PublicSchooling",
    "MachineGuns",
    "Rifling",
    "CombinedArms",
    "Radio",
];

fn decide(obs: &Obs, cmds: &mut CmdBuf) {
    let mut gold = obs.treasury;

    // 1. Maritime & Trade Techs first.
    if obs.active_tech.is_empty() || obs.active_rp < 20.0 || obs.can_research("NuclearWeapons") {
        if let Some(&want) = TECH_PRIORITY.iter().find(|&&t| obs.can_research(t)) {
            if obs.active_tech != want {
                cmds.set_tech(want);
            }
        }
    }
    let want_fund = if obs.active_tech == "NuclearWeapons" && obs.treasury > 90.0 {
        "National"
    } else if obs.net > 5.0 && obs.treasury > 180.0 {
        "Generous"
    } else if obs.net > 2.0 && obs.treasury > 90.0 {
        "Modest"
    } else {
        "None"
    };
    if obs.funding != want_fund {
        cmds.set_funding(want_fund);
    }

    // 2. Diplomacy: ally with peaceful maritime trading partners; turn instantly on victory claimants!
    for pr in &obs.proposals {
        if pr.kind == "Alliance" && obs.urgent_victory_threat() != Some(pr.from) {
            cmds.accept_proposal(pr.id);
        } else if pr.kind == "Peace" && pr.white && obs.urgent_victory_threat() != Some(pr.from) {
            cmds.accept_proposal(pr.id);
        }
    }
    if let Some(threat) = obs.urgent_victory_threat() {
        if obs.allied_with(threat) {
            cmds.break_alliance(threat);
        } else if !obs.at_war_with(threat) {
            log("Nelson declares blockade war on victory claimant");
            cmds.declare_war(threat);
        }
    } else if obs.day >= 90.0 && !obs.any_war() {
        // Contest #1 trade rival if they are pulling ahead of us.
        if let Some(rival) = obs
            .polities
            .iter()
            .filter(|p| p.id != obs.me && p.alive && p.rel == "Peace" && p.truce < 0.5 && p.trade_pct > obs.trade_pct + 8.0 && p.trade_pct > 25.0)
            .max_by(|a, b| a.trade_pct.total_cmp(&b.trade_pct))
        {
            if obs.my_fleets.len() >= 2 {
                log(&format!("Nelson contests trade rival {}", rival.name));
                cmds.declare_war(rival.id);
            }
        }
    }

    // 3. Economy: Custom Houses, Markets, Drydocks, HarbourForts, and Rail corridors.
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
        let pref: &[&str] = if ci.port {
            &["CustomHouse", "Market", "HarbourFort", "Drydock", "University", "Granary", "Fortress"]
        } else if unis < 2 {
            &["University", "Market", "Granary", "Fortress"]
        } else {
            &["Market", "Granary", "Fortress", "Depot"]
        };
        for &bname in pref {
            if bname == "University" && unis >= 2 {
                continue;
            }
            if let Some((_, cost)) = ci.can_build.iter().find(|(b, _)| b == bname) {
                if gold >= *cost + 20.0 {
                    cmds.build_upgrade(ci.id, bname);
                    gold -= *cost;
                    break;
                }
            }
        }
    }

    // 4. Build strong navy (up to 4-5 squadrons) + defensive home armies.
    let target_fleets = (obs.my_cities.iter().filter(|c| c.port).count().min(4)).max(2);
    if obs.my_fleets.len() < target_fleets && gold >= 85.0 && obs.net > 1.2 {
        if let Some(port) = obs.my_cities.iter().find(|c| c.port && c.blockaded < 0.2 && c.siege <= 0.01) {
            cmds.build_fleet(port.lat, port.lon);
            gold -= 75.0;
        }
    }
    let target_armies = (obs.my_cities.len() / 3).clamp(2, 6);
    if obs.my_armies.len() < target_armies && gold >= 65.0 && obs.manpower_k >= 25.0 && obs.net > 0.5 {
        if let Some(ci) = obs.my_cities.iter().find(|c| c.siege <= 0.01) {
            cmds.raise_army(ci.lat, ci.lon);
            gold -= 50.0;
        }
    }
    let _ = gold;

    // 5. Fleets: clear blockades on home ports first, hunt weaker enemy fleets, blockade rival trade/University ports!
    let blockaded_home = obs.my_cities.iter().find(|c| c.port && c.blockaded > 0.15);
    let mut war_ports: Vec<&EnemyCity> = obs.enemy_cities.iter().filter(|c| c.port && obs.at_war_with(c.owner)).collect();
    // Prioritize University ports (cuts enemy RP by 50%!) then other enemy ports.
    war_ports.sort_by(|a, b| b.uni.cmp(&a.uni));

    for (idx, f) in obs.my_fleets.iter().enumerate() {
        if f.cd > 0.1 || f.combat {
            continue;
        }
        if f.hull < 45.0 {
            if let Some(port) = obs.my_cities.iter().find(|c| c.port && c.blockaded < 0.1) {
                cmds.order_fleet(f.id, port.lat, port.lon);
            }
            continue;
        }
        if let Some(bh) = blockaded_home {
            if !f.moving {
                cmds.order_fleet(f.id, bh.lat, bh.lon);
            }
            continue;
        }
        if !f.moving && !war_ports.is_empty() {
            let tgt = war_ports[idx % war_ports.len()];
            if dist_km(f.lat, f.lon, tgt.lat, tgt.lon) > 65.0 {
                cmds.order_fleet(f.id, tgt.lat, tgt.lon);
            }
        }
    }

    // 6. Armies: defend home territory tightly, opportunistically take undefended border ports.
    for a in &obs.my_armies {
        if a.routing || a.mustering || a.embarked || a.cd > 0.1 {
            continue;
        }
        if let Some(bes) = obs.my_cities.iter().find(|c| c.siege > 0.05 && same_landmass(a.lat, a.lon, c.lat, c.lon)) {
            if dist_km(a.dest_lat, a.dest_lon, bes.lat, bes.lon) > 40.0 {
                cmds.posture("army", a.id, "engage");
                cmds.order_army(a.id, bes.lat, bes.lon, true, false);
            }
            continue;
        }
        if let Some(tgt) = obs
            .enemy_cities
            .iter()
            .filter(|c| obs.at_war_with(c.owner) && c.garrison_k < 5.0 && same_landmass(a.lat, a.lon, c.lat, c.lon))
            .min_by(|x, y| dist_km(a.lat, a.lon, x.lat, x.lon).total_cmp(&dist_km(a.lat, a.lon, y.lat, y.lon)))
        {
            if dist_km(a.lat, a.lon, tgt.lat, tgt.lon) > 32.0 && dist_km(a.dest_lat, a.dest_lon, tgt.lat, tgt.lon) > 36.0 {
                cmds.posture("army", a.id, "engage");
                cmds.order_army(a.id, tgt.lat, tgt.lon, true, false);
            }
        }
    }
}
