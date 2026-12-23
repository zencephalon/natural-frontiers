//! The ledger (`L`): diplomacy, the relations web, cities, powers, trade and
//! the chronicle, plus the peace-terms editor that opens from a war.

use super::*;

enum DipCmd {
    DeclareWar(usize),
    ProposeAlliance(usize),
    OfferPeace(usize),
    DraftTreaty(usize),
    BreakAlliance(usize),
    SendSubsidy(usize),
    AcceptProp(u32),
    DeclineProp(u32),
    ClearTarget,
}

enum CityCmd {
    Build(u32, CityBuilding),
    MassBuild(CityBuilding, Vec<u32>),
    CancelActive(u32),
    CancelQueued(u32, usize),
}

/// What the player asked for while the ledger was being drawn.
#[derive(Default)]
struct Acts {
    pan: Option<(f32, f32)>,
    select_city: Option<u32>,
    take_command: Option<usize>,
    dip: Option<DipCmd>,
    city: Option<CityCmd>,
}

const TENSION: Color32 = Color32::from_rgb(238, 146, 84);

// ---- Table helpers ------------------------------------------------------------

fn capital_pos(c: &Campaign, pid: usize) -> Option<(f32, f32)> {
    let home = c.cities.iter().find(|x| x.owner == pid && x.is_capital);
    home.or_else(|| c.cities.iter().find(|x| x.owner == pid)).map(|x| (x.lat, x.lon))
}

/// Shield and name; click to go to the realm's capital on the map.
fn realm_cell(ui: &mut egui::Ui, c: &Campaign, r: Rect, pid: usize, tag: &str, acts: &mut Acts) {
    let s = scale_of(ui);
    let p = &c.polities[pid];
    let resp = ui.interact(r, ui.id().with(("realm", tag, pid)), egui::Sense::click());
    let hot = resp.hovered() && p.alive;
    let col = if !p.alive {
        with_alpha(TEXT_DIM, 150)
    } else if hot {
        BRASS_BRIGHT
    } else {
        TEXT_HEAD
    };
    let crest_col = c32(p.color, if p.alive { 1.0 } else { 0.35 });
    paint_crest(ui.painter(), Pos2::new(r.left() + 7.0 * s, r.center().y), 6.5 * s, crest_col, with_alpha(TEXT_HEAD, if p.alive { 190 } else { 60 }));
    let name = if p.alive { p.name.clone() } else { format!("{} (fallen)", p.name) };
    let name_r = Rect::from_min_max(Pos2::new(r.left() + 19.0 * s, r.top()), r.max);
    cell_text(ui, name_r, &name, font_bold(12.0 * s), col, false);
    if p.alive && resp.on_hover_text("Show on the map").clicked() {
        acts.pan = capital_pos(c, pid);
    }
}

fn opinion_col(v: f32) -> Color32 {
    if v >= 15.0 {
        GOOD
    } else if v <= -15.0 {
        BAD
    } else {
        TEXT_BODY
    }
}

/// Bar that grows left (hostile) or right (friendly) from its middle.
fn paint_opinion(p: &egui::Painter, r: Rect, v: f32) {
    p.rect_filled(r, r.height() * 0.5, TRACK_BG);
    let mid = r.center().x;
    let x = mid + r.width() * 0.5 * (v / 100.0).clamp(-1.0, 1.0);
    let fill = Rect::from_x_y_ranges(mid.min(x)..=mid.max(x), r.y_range());
    p.rect_filled(fill, r.height() * 0.5, opinion_col(v));
    p.vline(mid, (r.top() - 2.0)..=(r.bottom() + 2.0), Stroke::new(1.0, TEXT_DIM));
}

fn opinion_drivers(ui: &mut egui::Ui, c: &Campaign, me: usize, i: usize) {
    let bd = c.opinion_breakdown(me, i);
    ui.set_width(200.0 * scale_of(ui));
    ui.label(eyebrow("What shapes their opinion"));
    let mut row = |label: &str, v: f32| {
        if v.abs() > 0.5 {
            tip_row(ui, label, &format!("{v:+.0}"), if v > 0.0 { GOOD } else { BAD });
        }
    };
    row("Starting view", bd.base);
    row("Border friction", bd.friction_pen);
    row("Shared enemies", bd.shared_enemies);
    row(if bd.hegemon_mod > 0.0 { "United against the leader" } else { "Fear of the leader" }, bd.hegemon_mod);
    row("War or alliance", bd.state_mod);
    row(if bd.goodwill_mod > 0.0 { "Gifts and pacts" } else { "Broken pact" }, bd.goodwill_mod);
    let ours = c.trespass_grievance(i, me) >= c.trespass_grievance(me, i);
    row(if ours { "Our troops on their soil" } else { "Their troops on our soil" }, bd.trespass_mod);
}

/// `(words, color, explanation)` for how two realms stand.
fn standing(c: &Campaign, me: usize, i: usize) -> (String, Color32, Option<String>) {
    let truce = c.truce_remaining(me, i);
    match c.dip_state(me, i) {
        DipState::War => ("At war".into(), BAD, None),
        DipState::Alliance => {
            if let Some(r) = c.endgame_break_reason(i, me) {
                ("Pact failing".into(), BAD, Some(format!("This pact is about to collapse: {r}")))
            } else if let Some(r) = c.alliance_strain_reason(i, me) {
                ("Strained".into(), WARN, Some(format!("{r}. Send gold, or expect a demand for concessions.")))
            } else {
                ("Allied".into(), GOOD, None)
            }
        }
        DipState::Peace if truce > 0.5 => (format!("Truce {:.0}d", truce.ceil()), WARN, None),
        DipState::Peace => ("Peace".into(), TEXT_DIM, None),
    }
}

/// Every diplomatic move open to the player against realm `i`.
fn dip_buttons(ui: &mut egui::Ui, c: &Campaign, me: usize, i: usize, acts: &mut Acts) {
    let name = c.polity_name(i);
    let subsidy = |ui: &mut egui::Ui, acts: &mut Acts, effect: &str| {
        let res = c.can_send_subsidy(me, i);
        let label = format!("Send {}", c.proactive_subsidy_gold(me, i));
        let b = action_button(ui, res.is_ok(), icon::COINS, &label, "", GOLD);
        if b.clicked() {
            acts.dip = Some(DipCmd::SendSubsidy(i));
        }
        match res {
            Ok(a) => b.on_hover_text(format!("Send {a} gold to {name}: {effect}")),
            Err(why) => b.on_hover_text(why),
        };
    };
    match c.dip_state(me, i) {
        DipState::Peace => {
            let (will, why) = c.will_accept_alliance(me, i);
            let b = action_button(ui, will, icon::HANDSHAKE, "Ally", "", GOOD);
            if b.clicked() {
                acts.dip = Some(DipCmd::ProposeAlliance(i));
            }
            b.on_hover_text(why);
            subsidy(ui, acts, "+15 opinion, once every 30 days");
            let ok = c.can_declare_war(me, i);
            let id = ui.id().with(("war", i));
            let (b, go) = confirm_button(ui, id, ok.is_ok(), icon::SWORD, "Declare war", "Confirm war", BAD);
            if go {
                acts.dip = Some(DipCmd::DeclareWar(i));
            }
            b.on_hover_text(ok.err().unwrap_or_else(|| "Open hostilities. Their allies will be called to arms.".into()));
        }
        DipState::War => {
            let b = action_button(ui, true, icon::SCROLL, "Terms", "", TEXT_HEAD);
            if b.clicked() {
                acts.dip = Some(DipCmd::DraftTreaty(i));
            }
            b.on_hover_text(format!("Demand or offer cities and gold (war score {:+.0})", c.war_score(me, i)));
            let (will, why) =
                if c.is_human_controlled(i) { (true, "Offer peace with nothing changing hands".to_string()) } else { c.will_accept_peace(me, i) };
            let b = action_button(ui, will, icon::PEACE, "White peace", "", GOOD);
            if b.clicked() {
                acts.dip = Some(DipCmd::OfferPeace(i));
            }
            b.on_hover_text(why);
        }
        DipState::Alliance => {
            subsidy(ui, acts, "+15 opinion and a steadier pact for 45 days");
            let id = ui.id().with(("break", i));
            let (b, go) = confirm_button(ui, id, true, icon::LINK_BREAK, "Break alliance", "Confirm break", WARN);
            if go {
                acts.dip = Some(DipCmd::BreakAlliance(i));
            }
            b.on_hover_text("Dissolve the alliance. A 45 day truce follows.");
        }
    }
}

// ---- Tabs ---------------------------------------------------------------------

/// Observer view: every war, alliance and tense border in the world.
fn world_affairs_tab(ui: &mut egui::Ui, c: &Campaign, acts: &mut Acts) {
    let s = scale_of(ui);
    let alive: Vec<usize> = (0..c.polities.len()).filter(|&i| c.polities[i].alive).collect();
    let mut wars = Vec::new();
    let mut pacts = Vec::new();
    let mut tense = Vec::new();
    for (k, &i) in alive.iter().enumerate() {
        for &j in &alive[k + 1..] {
            let since = c.relations.get(i).and_then(|r| r.get(j)).map_or(0.0, |r| r.changed_day);
            let days = (c.sim_days - since).max(0.0);
            match c.dip_state(i, j) {
                DipState::War => wars.push((i, j, days)),
                DipState::Alliance => pacts.push((i, j, days)),
                DipState::Peace => {
                    let fr = c.border_friction(i, j);
                    if fr >= 8.0 {
                        tense.push((i, j, fr, c.opinion(i, j)));
                    }
                }
            }
        }
    }
    wars.sort_by(|a, b| b.2.total_cmp(&a.2));
    pacts.sort_by(|a, b| b.2.total_cmp(&a.2));
    tense.sort_by(|a, b| b.2.total_cmp(&a.2));

    let mut pair = |ui: &mut egui::Ui, idx: usize, a: usize, b: usize, glyph: &str, col: Color32, note: &str, tag: &str| {
        let r = table_row(ui, 26.0 * s, idx);
        let cols = columns(r, &[0.34, 0.06, 0.34, 0.26]);
        realm_cell(ui, c, cols[0], a, &format!("{tag}a{idx}"), acts);
        ui.painter().text(cols[1].center(), Align2::CENTER_CENTER, glyph, font_icon(12.0 * s), col);
        realm_cell(ui, c, cols[2], b, &format!("{tag}b{idx}"), acts);
        cell_text(ui, cols[3], note, font(10.5 * s), TEXT_DIM, true);
    };
    section(ui, icon::SWORD, "Wars", wars.len(), BAD);
    for (k, &(a, b, d)) in wars.iter().enumerate() {
        pair(ui, k, a, b, icon::SWORD, BAD, &format!("{d:.0} days"), "w");
    }
    if wars.is_empty() {
        hint(ui, "The world is at peace, for now.");
    }
    section(ui, icon::HANDSHAKE, "Alliances", pacts.len(), GOOD);
    for (k, &(a, b, d)) in pacts.iter().enumerate() {
        pair(ui, k, a, b, icon::HANDSHAKE, GOOD, &format!("{d:.0} days"), "p");
    }
    if pacts.is_empty() {
        hint(ui, "No realm has found an ally yet.");
    }
    if !tense.is_empty() {
        section(ui, icon::FIRE, "Tense borders", tense.len(), TENSION);
        for (k, &(a, b, fr, op)) in tense.iter().take(10).enumerate() {
            pair(ui, k, a, b, icon::WARNING, TENSION, &format!("friction {fr:.0}, opinion {op:+.0}"), "t");
        }
    }
}

fn section(ui: &mut egui::Ui, glyph: &str, title: &str, count: usize, col: Color32) {
    ui.add_space(6.0);
    ui.horizontal(|ui| {
        ui.label(RichText::new(iconed(glyph, title)).bold().color(col));
        if count > 0 {
            ui.label(RichText::new(count.to_string()).small().bold().color(TEXT_DIM));
        }
    });
    ui.add_space(2.0);
}

fn diplomacy_tab(ui: &mut egui::Ui, c: &Campaign, me: usize, acts: &mut Acts) {
    let s = scale_of(ui);
    let incoming: Vec<_> = c.proposals.iter().filter(|p| p.to == me).collect();
    if !incoming.is_empty() {
        section(ui, icon::ENVELOPE_SIMPLE, "Letters awaiting your answer", incoming.len(), GOLD);
        for prop in incoming {
            let from = c.polity_name(prop.from);
            let demand = match prop.kind {
                ProposalKind::SubsidyDemand(gold) => Some(gold),
                _ => None,
            };
            let title = match prop.kind {
                ProposalKind::Alliance => format!("{from} proposes an alliance"),
                ProposalKind::Peace => format!("{from} offers peace"),
                ProposalKind::Coalition(h) => format!("{from} invites you to a coalition against {}", c.polity_name(h)),
                ProposalKind::SubsidyDemand(gold) => format!("{from} demands {gold} gold to stay allied"),
            };
            let tint = if demand.is_some() { WARN } else { GOOD };
            let frame = well_frame(egui::Margin::symmetric(10.0, 7.0)).fill(with_alpha(tint, 16)).stroke(Stroke::new(1.0, with_alpha(tint, 90)));
            frame.show(ui, |ui| {
                ui.horizontal(|ui| {
                    crest(ui, 8.0 * s, c32(c.polities[prop.from].color, 1.0));
                    let room = (ui.available_width() - 250.0 * s).max(180.0);
                    ui.vertical(|ui| {
                        ui.set_width(room);
                        ui.label(RichText::new(title).bold().color(TEXT_HEAD));
                        let left = (prop.expires_day - c.sim_days).max(0.0);
                        let tail = if demand.is_some() { ". Silence breaks the pact." } else { "" };
                        ui.label(RichText::new(format!("{} ({left:.0} days to answer{tail})", prop.reason)).small().color(TEXT_DIM));
                    });
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let (yes, no) = if let Some(gold) = demand {
                            let can_pay = c.polities[me].treasury >= gold as f32;
                            let no = action_button(ui, true, icon::LINK_BREAK, "Refuse", "", BAD)
                                .on_hover_text("Refuse and end the alliance (45 day truce)");
                            let yes = action_button(ui, can_pay, icon::COINS, &format!("Pay {gold}"), "", GOLD).on_hover_text(if can_pay {
                                "+25 opinion and a steadier pact for 90 days".to_string()
                            } else {
                                format!("You need {gold} gold and have {:.0}", c.polities[me].treasury)
                            });
                            (yes, no)
                        } else {
                            let no = action_button(ui, true, icon::X_CIRCLE, "Decline", "", TEXT_DIM);
                            let yes = action_button(ui, true, icon::CHECK_CIRCLE, "Accept", "", GOOD);
                            (yes, no)
                        };
                        if yes.clicked() {
                            acts.dip = Some(DipCmd::AcceptProp(prop.id));
                        }
                        if no.clicked() {
                            acts.dip = Some(DipCmd::DeclineProp(prop.id));
                        }
                    });
                });
            });
            ui.add_space(3.0);
        }
        ui.add_space(6.0);
    }

    let home = capital_pos(c, me);
    let dist = |pid: usize| -> f32 {
        let (Some((a, b)), Some((la, lo))) = (home, capital_pos(c, pid)) else { return f32::INFINITY };
        great_circle_km(a, b, la, lo)
    };
    let tier = |pid: usize| match c.dip_state(me, pid) {
        DipState::War => 0u8,
        DipState::Alliance => 1,
        DipState::Peace => 2,
    };
    let mut foreign: Vec<usize> = (0..c.polities.len()).filter(|&i| i != me && c.polities[i].alive).collect();
    foreign.sort_by(|&a, &b| {
        tier(a).cmp(&tier(b)).then_with(|| c.border_friction(me, b).total_cmp(&c.border_friction(me, a))).then_with(|| dist(a).total_cmp(&dist(b)))
    });

    let w = [0.19, 0.12, 0.18, 0.11, 0.40];
    table_head(
        ui,
        &w,
        &[
            ("Realm", false, ""),
            ("Standing", false, ""),
            ("Opinion of you", false, "From −100 (hatred) to +100 (devotion). Hover a bar to see what shapes it."),
            ("Friction", false, "Overlapping influence on land and sea. High friction sours opinion."),
            ("Actions", false, ""),
        ],
    );
    for (k, i) in foreign.into_iter().enumerate() {
        let row = table_row(ui, 33.0 * s, k);
        let cols = columns(row, &w);
        realm_cell(ui, c, cols[0], i, "dip", acts);

        let (words, col, tip) = standing(c, me, i);
        let mut cell = ui.child_ui(cols[1], egui::Layout::left_to_right(egui::Align::Center), None);
        let r = chip(&mut cell, &words, col);
        if let Some(tip) = tip {
            r.on_hover_text(tip);
        }

        let v = c.opinion(me, i);
        let num = Rect::from_min_max(cols[2].min, Pos2::new(cols[2].left() + 30.0 * s, cols[2].bottom()));
        cell_text(ui, num, &format!("{v:+.0}"), font_bold(11.5 * s), opinion_col(v), true);
        let bar = Rect::from_min_max(Pos2::new(num.right() + 8.0, row.center().y - 2.5), Pos2::new(cols[2].right() - 4.0, row.center().y + 2.5));
        paint_opinion(ui.painter(), bar, v);
        ui.interact(cols[2], ui.id().with(("op", i)), egui::Sense::hover()).on_hover_ui(|ui| opinion_drivers(ui, c, me, i));

        let fr = c.border_friction(me, i);
        let (word, col) = if fr > 30.0 {
            ("High", BAD)
        } else if fr > 12.0 {
            ("Rising", WARN)
        } else if fr >= 1.0 {
            ("Low", TEXT_DIM)
        } else {
            ("None", with_alpha(TEXT_DIM, 150))
        };
        let text = if fr >= 1.0 { format!("{word} {fr:.0}") } else { word.to_string() };
        cell_text(ui, cols[3], &text, font(11.0 * s), col, false);

        let mut cell = ui.child_ui(cols[4], egui::Layout::left_to_right(egui::Align::Center), None);
        cell.spacing_mut().item_spacing.x = 5.0;
        dip_buttons(&mut cell, c, me, i, acts);
    }

    if !c.allies_of(me).is_empty() {
        ui.add_space(10.0);
        ui.horizontal(|ui| {
            ui.label(RichText::new(iconed(icon::TARGET, "Shared war target")).bold().color(BRASS));
            if let Some(wt) = c.war_target_of(me) {
                ui.label(RichText::new(&wt.label).bold().color(TEXT_HEAD));
                if action_button(ui, true, icon::CROSSHAIR_SIMPLE, "Show", "", TEXT_BODY).clicked() {
                    acts.pan = Some((wt.lat, wt.lon));
                }
                if action_button(ui, true, icon::X_CIRCLE, "Clear", "", TEXT_DIM).clicked() {
                    acts.dip = Some(DipCmd::ClearTarget);
                }
            } else {
                ui.label(RichText::new("None. Select an enemy city to mark it for your allies.").small().color(TEXT_DIM));
            }
        });
    }
}

fn powers_tab(ui: &mut egui::Ui, c: &Campaign, obs: bool, acts: &mut Acts) {
    let s = scale_of(ui);
    let shares = c.polity_power_shares();
    let share = |i: usize| shares.get(i).copied().unwrap_or(0.0);
    let mut order: Vec<usize> = (0..c.polities.len()).collect();
    order.sort_by(|&a, &b| c.polities[b].alive.cmp(&c.polities[a].alive).then_with(|| share(b).total_cmp(&share(a))));

    // Balance of power: one bar, every realm, and the line the leader must reach.
    let bar_share = c.supremacy_bar();
    let (rect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 34.0 * s), egui::Sense::hover());
    let track = Rect::from_min_max(Pos2::new(rect.left(), rect.top() + 4.0), Pos2::new(rect.right(), rect.top() + 21.0 * s));
    let goal = track.left() + track.width() * bar_share;
    let mut x = track.left();
    for &i in order.iter().filter(|&&i| share(i) > 0.0) {
        let next = (x + track.width() * share(i)).min(track.right());
        let seg = Rect::from_min_max(Pos2::new(x, track.top()), Pos2::new((next - 1.0).max(x), track.bottom()));
        let fill = c32(c.polities[i].color, 0.92);
        ui.painter().rect_filled(seg, 2.0, fill);
        let label = format!("{} {:.0}%", c.polities[i].name, share(i) * 100.0);
        let f = font_bold(10.0 * s);
        let wide = ui.painter().layout_no_wrap(label.clone(), f.clone(), INK).size().x + 10.0;
        // Start the caption past the supremacy line when the line would cut through it.
        let left = if (seg.left()..seg.left() + wide).contains(&goal) { goal } else { seg.left() };
        if left + wide < seg.right() {
            ui.painter().text(Pos2::new(left + 6.0, seg.center().y), Align2::LEFT_CENTER, &label, f, text_on(fill));
        }
        ui.interact(seg, ui.id().with(("share", i)), egui::Sense::hover()).on_hover_text(format!("{label} of world power"));
        x = next;
    }
    for (a, b) in [(track.top() - 4.0, track.top()), (track.bottom(), track.bottom() + 9.0 * s)] {
        ui.painter().vline(goal, a..=b, Stroke::new(2.0, TEXT_HEAD));
    }
    ui.painter().vline(goal, track.y_range(), Stroke::new(1.0, Color32::from_black_alpha(120)));
    ui.painter().text(
        Pos2::new(goal + 6.0, track.bottom() + 8.0 * s),
        Align2::LEFT_CENTER,
        format!("Supremacy at {:.0}%", bar_share * 100.0),
        font_bold(9.6 * s),
        TEXT_HEAD,
    );
    ui.add_space(2.0);
    ui.label(
        RichText::new(format!(
            "Hold {:.0}% of world power, and {SUPREMACY_RATIO:.2} times the runner-up, for {SUPREMACY_DAYS:.0} days to win.",
            bar_share * 100.0
        ))
        .small()
        .color(TEXT_DIM),
    );
    ui.add_space(8.0);

    let mut w = vec![0.035, 0.185, 0.105, 0.17, 0.065, 0.075, 0.075, 0.065, 0.075, 0.08, 0.07];
    let mut heads = vec![
        ("", true, ""),
        ("Realm", false, ""),
        ("Era", false, ""),
        ("Power", false, "Share of world power: land, sea and cities"),
        ("Techs", true, ""),
        ("Land", true, "Area under influence, thousands of km²"),
        ("Sea", true, "Waters under influence, thousands of km²"),
        ("Cities", true, ""),
        ("Coastal", true, "Cities on the coast"),
        ("Gold", true, "Treasury"),
        ("Per day", true, "Net income"),
    ];
    if obs {
        w.push(0.12);
        heads.push(("", false, ""));
    }
    table_head(ui, &w, &heads);
    let top = shares.iter().copied().fold(0.01, f32::max);
    for (k, &i) in order.iter().enumerate() {
        let p = &c.polities[i];
        let row = table_row(ui, 27.0 * s, k);
        if p.is_player && !obs {
            ui.painter().rect(row, 4.0, with_alpha(BRASS, 18), Stroke::new(1.0, BRASS_DIM));
        }
        let cols = columns(row, &w);
        realm_cell(ui, c, cols[1], i, "pow", acts);
        if !p.alive {
            continue;
        }
        let num = |r: Rect, t: String, col: Color32| cell_text(ui, r, &t, font(11.5 * s), col, true);
        num(cols[0], format!("{}", k + 1), if k == 0 { GOLD } else { TEXT_DIM });
        cell_text(ui, cols[2], era_short(c.polity_era(i)), font(11.0 * s), TEXT_DIM, false);
        let pct = Rect::from_min_max(cols[3].min, Pos2::new(cols[3].left() + 28.0 * s, cols[3].bottom()));
        cell_text(ui, pct, &format!("{:.0}%", share(i) * 100.0), font_bold(11.5 * s), TEXT_HEAD, true);
        let bar = Rect::from_min_max(Pos2::new(pct.right() + 8.0, row.center().y - 2.5), Pos2::new(cols[3].right(), row.center().y + 2.5));
        paint_meter(ui.painter(), bar, share(i) / top, c32(p.color, 1.0));
        num(cols[4], format!("{}/{}", p.tech.unlocked.len(), TechId::ALL.len()), TEXT_BODY);
        num(cols[5], format!("{}k", group_digits(p.land_mass as f64)), TEXT_BODY);
        num(cols[6], format!("{}k", group_digits(p.sea_mass as f64)), TEXT_BODY);
        num(cols[7], c.cities.iter().filter(|x| x.owner == i).count().to_string(), TEXT_HEAD);
        num(cols[8], c.cities.iter().filter(|x| x.owner == i && x.is_port()).count().to_string(), TEXT_BODY);
        num(cols[9], group_digits(p.treasury as f64), GOLD);
        num(cols[10], format!("{:+.1}", p.net_income), if p.net_income >= 0.0 { GOOD } else { BAD });
        if obs {
            let mut cell = ui.child_ui(cols[11], egui::Layout::left_to_right(egui::Align::Center), None);
            let b = action_button(&mut cell, true, icon::CROWN, "Command", "", BRASS);
            if b.on_hover_text(format!("Stop observing and lead {}", p.name)).clicked() {
                acts.take_command = Some(i);
            }
        }
    }
}

fn cities_tab(ui: &mut egui::Ui, c: &Campaign, snapshot: &FieldSnapshot, hud: &mut HudState, me: usize, room: f32, acts: &mut Acts) {
    let s = scale_of(ui);
    let floor = ui.cursor().top() + room;
    let realm = &c.polities[me];
    let treasury = realm.treasury;
    let mine: Vec<&City> = c.cities.iter().filter(|x| x.owner == me).collect();
    let coastal = mine.iter().filter(|x| x.is_port()).count();
    let building = mine.iter().filter(|x| x.building_in_progress.is_some()).count();
    let queued: usize = mine.iter().map(|x| x.building_queue.len()).sum();

    ui.horizontal(|ui| {
        let gold = format!("{} gold", group_digits(treasury as f64));
        ui.label(RichText::new(iconed(icon::COINS, gold)).bold().color(GOLD));
        ui.label(RichText::new(format!("{:+.2} a day", realm.net_income)).color(if realm.net_income >= 0.0 { GOOD } else { BAD }));
        ui.add_space(8.0);
        ui.label(RichText::new(format!("{} cities, {coastal} coastal", mine.len())).color(TEXT_BODY));
        ui.label(RichText::new(format!("{building} building, {queued} queued")).color(TEXT_DIM));
    });
    ui.add_space(5.0);
    toolbar(ui, |ui| {
        let labels = |xs: &[&str]| xs.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        ui.label(RichText::new("Show").small().color(TEXT_DIM));
        let filters = [CityFilter::All, CityFilter::Coastal, CityFilter::Inland, CityFilter::Idle, CityFilter::Unfortified];
        let on = filters.iter().position(|f| *f == hud.city_filter);
        if let Some(k) = segmented(ui, "city_filter", &labels(&["All", "Coastal", "Inland", "Idle", "Unfortified"]), on, true) {
            hud.city_filter = filters[k];
        }
        ui.add_space(8.0);
        ui.label(RichText::new("Sort by").small().color(TEXT_DIM));
        let sorts = [CitySort::Size, CitySort::Basin, CitySort::Name, CitySort::Coastal];
        let on = sorts.iter().position(|f| *f == hud.city_sort);
        if let Some(k) = segmented(ui, "city_sort", &labels(&["Size", "Farmland", "Name", "Coast"]), on, true) {
            hud.city_sort = sorts[k];
        }
    });
    ui.add_space(6.0);

    let mut shown: Vec<&City> = mine
        .into_iter()
        .filter(|x| match hud.city_filter {
            CityFilter::All => true,
            CityFilter::Coastal => x.is_port(),
            CityFilter::Inland => !x.is_port(),
            CityFilter::Idle => x.building_in_progress.is_none() && x.building_queue.is_empty(),
            CityFilter::Unfortified => !x.has_or_queued(CityBuilding::Fortress),
        })
        .collect();
    let by_size = |a: &&City, b: &&City| b.size.total_cmp(&a.size);
    match hud.city_sort {
        CitySort::Size => shown.sort_by(|a, b| b.is_capital.cmp(&a.is_capital).then_with(|| by_size(a, b)).then_with(|| a.name.cmp(&b.name))),
        CitySort::Basin => shown.sort_by(|a, b| b.basin_wealth.total_cmp(&a.basin_wealth).then_with(|| by_size(a, b))),
        CitySort::Name => shown.sort_by(|a, b| a.name.cmp(&b.name)),
        CitySort::Coastal => shown.sort_by(|a, b| b.is_port().cmp(&a.is_port()).then_with(|| by_size(a, b)).then_with(|| a.name.cmp(&b.name))),
    }

    // Column heads double as "order this everywhere" buttons.
    let mut w = vec![0.185, 0.06, 0.155];
    w.extend([0.6 / CityBuilding::ALL.len() as f32; CityBuilding::ALL.len()]);
    let (head, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 58.0 * s), egui::Sense::hover());
    let hcols = columns(head, &w);
    for (r, cap) in hcols.iter().zip(["City", "Size", "Work"]) {
        let foot = Rect::from_min_max(Pos2::new(r.left(), r.bottom() - 18.0 * s), r.max);
        cell_text(ui, foot, cap, font_bold(9.6 * s), BRASS, false);
    }
    let extra_slots = c.polity_effects(me).extra_slots;
    for (&b, r) in CityBuilding::ALL.iter().zip(&hcols[3..]) {
        let r = r.expand2(egui::vec2(2.0, 0.0));
        let price = c.upgrade_price(me, b);
        let missing = b.required_tech().filter(|t| !realm.tech.has(*t));
        let eligible: Vec<u32> = shown
            .iter()
            .filter(|x| {
                missing.is_none()
                    && !x.has_or_queued(b)
                    && (!b.requires_port() || x.is_port())
                    && x.size >= b.min_city_size()
                    && b.requires_building().map_or(true, |req| x.has_or_queued(req))
                    && (!b.takes_slot() || x.has_free_slot(extra_slots))
                    && !x.is_restless()
            })
            .map(|x| x.id)
            .collect();
        let afford = if price > 0.0 { ((treasury / price).floor().max(0.0) as usize).min(eligible.len()) } else { eligible.len() };
        let total = afford as f32 * price;
        let can = afford > 0;
        let resp = ui.interact(r, ui.id().with(("mass", b as usize)), if can { egui::Sense::click() } else { egui::Sense::hover() });
        let hot = can && resp.hovered();
        let (fill, edge) = if hot {
            (PILL_HOVER, BRASS)
        } else if can {
            (PILL_BG, EDGE_DIM)
        } else {
            (rgba(255, 244, 220, 5), rgba(222, 208, 178, 18))
        };
        let p = ui.painter();
        p.rect(r.shrink2(egui::vec2(0.0, 2.0)), 5.0, fill, Stroke::new(1.0, edge));
        let tint = if !can {
            with_alpha(TEXT_DIM, 140)
        } else if b.requires_port() {
            SEA
        } else {
            BRASS
        };
        p.text(Pos2::new(r.center().x, r.top() + 15.0 * s), Align2::CENTER_CENTER, building_glyph(b), font_icon(15.0 * s), tint);
        let name = match b {
            CityBuilding::CustomHouse => "Customs",
            _ => b.label().split(' ').last().unwrap_or_default(),
        };
        let name = fit_text(ui, name, font(9.6 * s), r.width() - 4.0);
        ui.painter().text(
            Pos2::new(r.center().x, r.top() + 31.0 * s),
            Align2::CENTER_CENTER,
            name,
            font(9.6 * s),
            if can { TEXT_BODY } else { TEXT_DIM },
        );
        let foot = if missing.is_some() {
            icon::LOCK_SIMPLE.to_string()
        } else if can {
            format!("order {afford}")
        } else if eligible.is_empty() {
            icon::CHECK.to_string()
        } else {
            format!("{price:.0} gold")
        };
        let foot_col = if can { BRASS_BRIGHT } else { with_alpha(TEXT_DIM, 150) };
        ui.painter().text(Pos2::new(r.center().x, r.top() + 45.0 * s), Align2::CENTER_CENTER, foot, font_bold(9.6 * s), foot_col);
        let verdict = if can {
            format!("Click to order it in {afford} of the cities listed, for {total:.0} gold.")
        } else if let Some(t) = missing {
            format!("Needs {}.", t.label())
        } else if eligible.is_empty() {
            "No listed city can take one: already built, too small, restless or out of slots.".to_string()
        } else {
            format!("You need {price:.0} gold and have {treasury:.0}.")
        };
        resp.clone().on_hover_ui(|ui| {
            ui.set_max_width(280.0 * s);
            ui.label(RichText::new(b.label()).bold().color(TEXT_HEAD));
            ui.label(RichText::new(b.summary()).color(TEXT_BODY));
            ui.label(RichText::new(format!("{price:.0} gold, {:.0} days", b.build_days())).color(GOLD));
            ui.label(RichText::new(verdict).color(if can { GOOD } else { TEXT_DIM }));
        });
        if can && resp.clicked() {
            acts.city = Some(CityCmd::MassBuild(b, eligible.into_iter().take(afford).collect()));
        }
    }
    ui.painter().hline(head.x_range(), head.bottom() + 1.0, Stroke::new(1.0, EDGE_DIM));
    ui.add_space(3.0);
    if shown.is_empty() {
        hint(ui, "No city matches this filter.");
        return;
    }
    let rows = egui::ScrollArea::vertical().id_source("city_matrix").max_height((floor - ui.cursor().top()).max(120.0));
    rows.auto_shrink([false, true]).show(ui, |ui| {
        for (k, x) in shown.into_iter().enumerate() {
            let row = table_row(ui, 28.0 * s, k);
            if !ui.is_rect_visible(row) {
                continue;
            }
            let cols = columns(row, &w);
            let resp = ui.interact(cols[0], ui.id().with(("city", x.id)), egui::Sense::click());
            let glyph = if x.is_capital {
                icon::CROWN
            } else if x.is_port() {
                icon::ANCHOR
            } else {
                icon::CASTLE_TURRET
            };
            let gcol = if x.is_capital {
                GOLD
            } else if x.is_port() {
                SEA
            } else {
                TEXT_DIM
            };
            ui.painter().text(Pos2::new(cols[0].left() + 7.0 * s, row.center().y), Align2::CENTER_CENTER, glyph, font_icon(11.0 * s), gcol);
            let name_r = Rect::from_min_max(Pos2::new(cols[0].left() + 18.0 * s, row.top()), cols[0].max);
            let ncol = if resp.hovered() {
                BRASS_BRIGHT
            } else if x.is_restless() {
                WARN
            } else {
                TEXT_HEAD
            };
            cell_text(ui, name_r, &x.name, font_bold(11.5 * s), ncol, false);
            let resp = resp.on_hover_ui(|ui| {
                let levy_k = c.city_raiseable_army_k(snapshot, me, x.id).map_or(0.0, |v| v.0);
                ui.set_width(190.0 * s);
                ui.label(RichText::new(&x.name).bold().color(TEXT_HEAD));
                tip_row(ui, "Size", &format!("{:.2}, {}", x.size, x.tier_label()), TEXT_BODY);
                tip_row(ui, "Farmland", &format!("{:.2}", x.basin_wealth), TEXT_BODY);
                tip_row(ui, "Army it can raise", &format!("about {levy_k:.0}k"), TEXT_BODY);
                if x.is_restless() {
                    ui.label(RichText::new("Restless: nothing can be built until it settles.").small().color(WARN));
                }
                ui.label(RichText::new("Click to show on the map").small().color(TEXT_DIM));
            });
            if resp.clicked() {
                acts.pan = Some((x.lat, x.lon));
                acts.select_city = Some(x.id);
            }
            cell_text(ui, cols[1], &format!("{:.2}", x.size), font(11.0 * s), TEXT_BODY, false);
            if let Some(job) = &x.building_in_progress {
                let more = if x.building_queue.is_empty() { String::new() } else { format!(" +{}", x.building_queue.len()) };
                let top = Rect::from_min_max(cols[2].min, Pos2::new(cols[2].right(), row.bottom() - 6.0));
                cell_text(ui, top, &format!("{}{more}", job.item.label()), font(10.5 * s), GOLD, false);
                let bar = Rect::from_min_max(Pos2::new(cols[2].left(), row.bottom() - 7.0), Pos2::new(cols[2].right() - 4.0, row.bottom() - 4.0));
                paint_meter(ui.painter(), bar, job.progress(), GOLD);
            } else {
                cell_text(ui, cols[2], "Idle", font(10.5 * s), TEXT_DIM, false);
            }
            for (&b, r) in CityBuilding::ALL.iter().zip(&cols[3..]) {
                if let Some(cmd) = building_cell(ui, c, me, x, b, r.shrink2(egui::vec2(0.0, 3.5))) {
                    acts.city = Some(cmd);
                }
            }
        }
    });
}

/// One city × building square in the cities table.
fn building_cell(ui: &mut egui::Ui, c: &Campaign, me: usize, x: &City, b: CityBuilding, r: Rect) -> Option<CityCmd> {
    let s = scale_of(ui);
    let id = ui.id().with(("cell", x.id, b as usize));
    let paint = |ui: &egui::Ui, text: &str, f: FontId, col: Color32, fill: Color32, edge: Color32| {
        ui.painter().rect(r, 4.0, fill, Stroke::new(1.0, edge));
        ui.painter().text(r.center(), Align2::CENTER_CENTER, text, f, col);
    };
    let clear = Color32::TRANSPARENT;
    if x.has_building(b) {
        paint(ui, icon::CHECK, font_icon(11.0 * s), GOOD, with_alpha(GOOD, 20), clear);
        ui.interact(r, id, egui::Sense::hover()).on_hover_text(format!("{} stands in {}", b.label(), x.name));
        return None;
    }
    if let Some(job) = x.building_in_progress.as_ref().filter(|p| p.item == b) {
        let resp = ui.interact(r, id, egui::Sense::click());
        let text = if resp.hovered() { "Cancel".to_string() } else { format!("{:.0}%", job.progress() * 100.0) };
        paint(ui, &text, font_bold(10.0 * s), GOLD, with_alpha(GOLD, 34), with_alpha(GOLD, 110));
        let resp = resp.on_hover_text(format!(
            "Building {}: {:.0} of {:.0} days.\nClick to cancel and recover half of the remaining cost.",
            b.label(),
            (job.total_days - job.remaining_days).max(0.0),
            job.total_days
        ));
        return resp.clicked().then_some(CityCmd::CancelActive(x.id));
    }
    if let Some(q) = x.building_queue.iter().position(|&q| q == b) {
        let resp = ui.interact(r, id, egui::Sense::click());
        let text = if resp.hovered() { "Remove".to_string() } else { format!("next {}", q + 1) };
        paint(ui, &text, font_bold(10.0 * s), SEA, with_alpha(SEA, 26), with_alpha(SEA, 90));
        let resp = resp.on_hover_text(format!("{} is number {} in the queue.\nClick to remove it for a full refund.", b.label(), q + 1));
        return resp.clicked().then_some(CityCmd::CancelQueued(x.id, q));
    }
    if b.requires_port() && !x.is_port() {
        ui.painter().text(r.center(), Align2::CENTER_CENTER, "–", font(11.0 * s), with_alpha(TEXT_DIM, 70));
        ui.interact(r, id, egui::Sense::hover()).on_hover_text("Harbour works need a coast");
        return None;
    }
    let price = c.upgrade_price(me, b);
    match c.can_build_city_upgrade(me, x.id, b) {
        Ok(_) => {
            let busy = x.building_in_progress.is_some();
            let resp = ui.interact(r, id, egui::Sense::click());
            let hot = resp.hovered();
            let (fill, edge) = if hot { (PILL_HOVER, BRASS) } else { (PILL_BG, EDGE_DIM) };
            paint(ui, &format!("{price:.0}"), font_bold(10.5 * s), if hot { BRASS_BRIGHT } else { TEXT_BODY }, fill, edge);
            let verb = if busy { "Queue" } else { "Build" };
            let resp =
                resp.on_hover_text(format!("{verb} {} in {}\n{price:.0} gold, {:.0} days\n{}", b.label(), x.name, b.build_days(), b.summary()));
            resp.clicked().then_some(CityCmd::Build(x.id, b))
        }
        Err(why) => {
            ui.painter().text(r.center(), Align2::CENTER_CENTER, format!("{price:.0}"), font(10.0 * s), with_alpha(TEXT_DIM, 90));
            ui.interact(r, id, egui::Sense::hover()).on_hover_text(format!("{}: {why}", b.label()));
            None
        }
    }
}

fn chronicle_tab(ui: &mut egui::Ui, c: &Campaign) {
    let s = scale_of(ui);
    if c.log.is_empty() {
        hint(ui, "Nothing worth writing down has happened yet.");
    }
    let mut last = None;
    for e in c.log.iter().rev() {
        let day = e.day.floor() as i64;
        if last != Some(day) {
            if last.is_some() {
                ui.add_space(3.0);
            }
            last = Some(day);
            ui.label(eyebrow(format!("Day {day}")));
        }
        ui.horizontal(|ui| {
            ui.add_space(6.0);
            let col = e.polity.and_then(|p| c.polities.get(p)).map_or(TEXT_DIM, |p| c32(p.color, 1.0));
            crest(ui, 5.0 * s, col);
            ui.add(egui::Label::new(RichText::new(&e.text).color(TEXT_BODY)).wrap());
        });
    }
}

// ---- Trade --------------------------------------------------------------------

fn flow_col(v: f32) -> Color32 {
    if v > 0.6 {
        GOOD
    } else if v > 0.2 {
        WARN
    } else {
        BAD
    }
}

struct Route {
    glyph: &'static str,
    name: String,
    detail: String,
    /// Realm to credit in Observer Mode.
    owner: Option<usize>,
    flow: Option<f32>,
    income: f32,
}

fn route_row(ui: &mut egui::Ui, c: &Campaign, k: usize, r: &Route) {
    let s = scale_of(ui);
    let row = table_row(ui, 33.0 * s, k);
    let tint = r.owner.map_or(BRASS, |o| c32(lighten(c.polities[o].color, 0.2), 1.0));
    ui.painter().text(Pos2::new(row.left() + 13.0 * s, row.center().y), Align2::CENTER_CENTER, r.glyph, font_icon(13.0 * s), tint);
    let right = row.right() - 6.0;
    let col = if r.income > 0.005 { GOOD } else { TEXT_DIM };
    let inc = ui.painter().text(Pos2::new(right, row.top() + 11.0 * s), Align2::RIGHT_CENTER, format!("{:+.2}", r.income), font_bold(11.5 * s), col);
    if let Some(f) = r.flow {
        let bar = Rect::from_min_max(Pos2::new(right - 46.0 * s, row.top() + 22.0 * s), Pos2::new(right, row.top() + 26.0 * s));
        paint_meter(ui.painter(), bar, f, flow_col(f));
    }
    let x = row.left() + 26.0 * s;
    let room = inc.left().min(right - 46.0 * s) - 10.0 - x;
    let name = fit_text(ui, &r.name, font_bold(11.5 * s), room);
    let detail = fit_text(ui, &r.detail, font(9.8 * s), room);
    ui.painter().text(Pos2::new(x, row.top() + 11.0 * s), Align2::LEFT_CENTER, name, font_bold(11.5 * s), TEXT_BODY);
    ui.painter().text(Pos2::new(x, row.top() + 24.0 * s), Align2::LEFT_CENTER, detail, font(9.8 * s), TEXT_DIM);
    let resp = ui.interact(row, ui.id().with(("route", r.glyph, k)), egui::Sense::hover());
    resp.on_hover_ui(|ui| {
        ui.set_max_width(320.0 * s);
        ui.label(RichText::new(&r.name).bold().color(TEXT_HEAD));
        ui.label(RichText::new(&r.detail).small().color(TEXT_DIM));
        if let Some(o) = r.owner {
            tip_row(ui, "Owner", c.polity_name(o), TEXT_BODY);
        }
        tip_row(ui, "Income", &format!("{:+.2} gold a day", r.income), GOOD);
        if let Some(f) = r.flow {
            tip_row(ui, "Flow", &format!("{:.0}%", f * 100.0), flow_col(f));
        }
    });
}

fn route_list(ui: &mut egui::Ui, c: &Campaign, title: &str, routes: &[Route], cap: usize) {
    if routes.is_empty() {
        return;
    }
    ui.add_space(4.0);
    ui.label(eyebrow(title));
    for (k, r) in routes.iter().take(cap).enumerate() {
        route_row(ui, c, k, r);
    }
    if routes.len() > cap {
        let rest: f32 = routes[cap..].iter().map(|r| r.income).sum();
        hint(ui, format!("and {} more, worth {rest:+.2} a day", routes.len() - cap));
    }
}

fn trade_tab(ui: &mut egui::Ui, c: &Campaign, obs: bool, me: usize) {
    let mine = |a: usize, b: Option<usize>| obs || a == me || b == Some(me);
    let port = |id: u32| c.cities.iter().find(|p| p.id == id).map_or("?", |p| p.name.as_str());
    let through = |n: u32| match n {
        0 => "local traffic".to_string(),
        1 => "carries 1 trade route".to_string(),
        n => format!("carries {n} trade routes"),
    };
    let stops = |n: usize| match n {
        0 => "direct".to_string(),
        1 => "one stop on the way".to_string(),
        n => format!("{n} stops on the way"),
    };
    let by_income = |v: &mut Vec<Route>| v.sort_by(|a, b| b.income.total_cmp(&a.income));

    let mut sea_routes: Vec<Route> = c
        .trunks
        .iter()
        .filter(|t| mine(t.owner, None))
        .map(|t| Route {
            glyph: icon::BOAT,
            name: trunk_chain(c, t),
            detail: stops(t.via_port_ids.len()),
            owner: obs.then_some(t.owner),
            flow: Some(t.throughput),
            income: t.value,
        })
        .collect();
    by_income(&mut sea_routes);
    let mut lanes: Vec<Route> = c
        .lanes
        .iter()
        .filter(|l| mine(l.owner, l.partner_owner))
        .map(|l| {
            let mut detail = format!("{} km, {}", group_digits(l.sea_km as f64), through(l.trunk_count as u32));
            if let Some((la, lo)) = l.min_security_pos {
                detail.push_str(&format!(", weakest near {}", fmt_latlon(la, lo, 1)));
            }
            Route {
                glyph: icon::ANCHOR,
                name: format!("{} – {}", port(l.from_port_id), port(l.to_port_id)),
                detail,
                owner: obs.then_some(l.owner),
                flow: Some(l.throughput),
                income: l.cargo_value,
            }
        })
        .collect();
    by_income(&mut lanes);
    let mut land_routes: Vec<Route> = c
        .overland_trunks
        .iter()
        .filter(|t| mine(t.from_owner, Some(t.to_owner)))
        .map(|t| Route {
            glyph: if t.all_rail { icon::TRAIN } else { icon::PATH },
            name: overland_trunk_chain(c, t),
            detail: format!("{}, {}", if t.all_rail { "by rail" } else { "by road" }, stops(t.via.len())),
            owner: obs.then_some(t.from_owner),
            flow: Some(t.throughput),
            income: if obs || (t.from_owner == me && t.to_owner == me) { t.value } else { 0.5 * t.value },
        })
        .collect();
    by_income(&mut land_routes);
    let site = |r: SiteRef| c.site_info(r).map_or_else(|| "?".to_string(), |x| x.3);
    let owns = |r: SiteRef| c.site_info(r).is_some_and(|x| x.0 == me);
    let mut roads: Vec<Route> = c
        .roads
        .iter()
        .filter(|r| obs || r.owner == me || owns(r.from) || owns(r.to))
        .map(|r| {
            let state = if !r.is_complete() {
                let stall = if r.build_stalled { ", work has stopped" } else { "" };
                format!("{:.0}% built, {:.0} days left{stall}", r.built_frac * 100.0, r.remaining_days().ceil())
            } else {
                through(r.trunk_count as u32)
            };
            Route {
                glyph: icon::ROAD_HORIZON,
                name: format!("{} – {}", site(r.from), site(r.to)),
                detail: format!("{}, {} km, {state}", r.tier.label(), group_digits(r.length_km as f64)),
                owner: obs.then_some(r.owner),
                flow: r.is_complete().then_some(r.throughput),
                income: r.cargo_value,
            }
        })
        .collect();
    by_income(&mut roads);

    let cap = if obs { 8 } else { 5 };
    let land_total: f32 = if obs {
        c.polities.iter().filter(|p| p.alive).map(|p| p.overland_trade_income).sum()
    } else {
        c.polities.get(me).map_or(0.0, |p| p.overland_trade_income)
    };
    ui.columns(2, |cols| {
        for ui in cols.iter_mut() {
            ui.spacing_mut().item_spacing.x = 8.0;
        }
        let ui = &mut cols[0];
        section(ui, icon::BOAT, "By sea", lanes.len(), SEA);
        if lanes.is_empty() {
            hint(ui, if obs { "No shipping lanes are open yet." } else { "Hold two coastal cities to open a shipping lane." });
        }
        route_list(ui, c, "Best routes", &sea_routes, cap);
        route_list(ui, c, "Shipping lanes", &lanes, if obs { 40 } else { usize::MAX });

        let ui = &mut cols[1];
        section(ui, icon::ROAD_HORIZON, "Overland", roads.len(), BRASS);
        if roads.is_empty() {
            hint(ui, if obs { "No roads or railways are built yet." } else { "Join two cities with a road or railway (key 6) to trade overland." });
        } else {
            hint(ui, format!("Earns {land_total:+.2} gold a day in all"));
        }
        route_list(ui, c, "Best routes", &land_routes, cap);
        route_list(ui, c, "Roads and railways", &roads, if obs { 40 } else { usize::MAX });
    });
}

// ---- Relations web --------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum EdgeKind {
    War,
    Alliance,
    Truce,
    Tension,
    Cordial,
}

impl EdgeKind {
    fn look(self) -> (Color32, f32, bool) {
        match self {
            Self::War => (Color32::from_rgb(240, 88, 78), 2.8, false),
            Self::Alliance => (Color32::from_rgb(88, 212, 150), 2.6, false),
            Self::Truce => (Color32::from_rgb(240, 196, 92), 1.9, true),
            Self::Tension => (TENSION, 1.6, true),
            Self::Cordial => (Color32::from_rgb(116, 186, 232), 1.4, false),
        }
    }
}

struct GraphEdge {
    u: usize, // index into visible
    v: usize,
    a: usize, // polity id
    b: usize,
    kind: EdgeKind,
    opinion: f32,
    friction: f32,
    truce: f64,
    days_in_state: f64,
}

/// Line-style switch that doubles as the web's legend.
fn edge_toggle(ui: &mut egui::Ui, kind: EdgeKind, label: &str, on: &mut bool) {
    let s = scale_of(ui);
    let (col, w, dashed) = kind.look();
    let text_col = if *on { TEXT_HEAD } else { with_alpha(TEXT_DIM, 150) };
    let g = ui.painter().layout_no_wrap(label.to_owned(), font(10.5 * s), text_col);
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(g.size().x + 34.0 * s, 22.0 * s), egui::Sense::click());
    let p = ui.painter();
    if resp.hovered() {
        p.rect_filled(rect, 5.0, PILL_HOVER);
    }
    let col = if *on { col } else { with_alpha(col, 70) };
    let (x, y) = (rect.left() + 6.0 * s, rect.center().y);
    if dashed {
        for k in 0..3 {
            let x = x + k as f32 * 6.4 * s;
            p.hline(x..=(x + 3.6 * s), y, Stroke::new(w, col));
        }
    } else {
        p.hline(x..=(x + 17.0 * s), y, Stroke::new(w, col));
    }
    p.galley(Pos2::new(x + 22.0 * s, y - g.size().y * 0.5), g, text_col);
    if resp.on_hover_text(if *on { "Click to hide" } else { "Click to show" }).clicked() {
        *on = !*on;
    }
}

fn relations_tab(ui: &mut egui::Ui, c: &Campaign, hud: &mut HudState, obs: bool, me: usize, room: f32, acts: &mut Acts) {
    let s = scale_of(ui);
    let floor = ui.cursor().top() + room;
    let n = c.polities.len();
    let alive_all: Vec<usize> = (0..n).filter(|&i| c.polities[i].alive).collect();
    if hud.rel_focus.is_some_and(|f| f >= n || !c.polities[f].alive) {
        hud.rel_focus = None;
    }
    let default_focus = if !obs && c.polities.get(me).is_some_and(|p| p.alive) {
        Some(me)
    } else {
        alive_all.iter().copied().max_by(|&a, &b| c.polities[a].land_mass.total_cmp(&c.polities[b].land_mass))
    };
    let inspected = hud.rel_focus.or(default_focus);

    ui.horizontal_wrapped(|ui| {
        let labels = |xs: &[&str]| xs.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        if let Some(k) = segmented(ui, "rel_layout", &labels(&["Ring", "Web"]), Some(hud.rel_web_layout as usize), true) {
            hud.rel_web_layout = k == 1;
        }
        let scopes = [RelGraphScope::Auto, RelGraphScope::All, RelGraphScope::Top16, RelGraphScope::FocusWeb];
        let on = scopes.iter().position(|x| *x == hud.rel_scope);
        if let Some(k) = segmented(ui, "rel_scope", &labels(&["Auto", "All", "Top 16", "One realm"]), on, true) {
            hud.rel_scope = scopes[k];
        }
        ui.spacing_mut().item_spacing.x = 2.0;
        edge_toggle(ui, EdgeKind::War, "War", &mut hud.rel_show_wars);
        edge_toggle(ui, EdgeKind::Alliance, "Alliance", &mut hud.rel_show_allies);
        edge_toggle(ui, EdgeKind::Truce, "Truce", &mut hud.rel_show_truces);
        edge_toggle(ui, EdgeKind::Tension, "Tension", &mut hud.rel_show_tensions);
        edge_toggle(ui, EdgeKind::Cordial, "Cordial", &mut hud.rel_show_cordial);
    });
    ui.add_space(6.0);

    // Determine visible node subset according to RelGraphScope.
    let effective_scope = match hud.rel_scope {
        RelGraphScope::Auto if alive_all.len() <= 18 => RelGraphScope::All,
        RelGraphScope::Auto => RelGraphScope::Top16,
        other => other,
    };
    let mut visible: Vec<usize> = match effective_scope {
        RelGraphScope::All | RelGraphScope::Auto => alive_all.clone(),
        RelGraphScope::Top16 => {
            let mut ranked = alive_all.clone();
            ranked.sort_by(|&a, &b| {
                let pa = c.polities[a].land_mass + c.polities[a].sea_mass * 0.45;
                let pb = c.polities[b].land_mass + c.polities[b].sea_mass * 0.45;
                pb.total_cmp(&pa)
            });
            let mut out: Vec<usize> = ranked.into_iter().take(16).collect();
            for must in [(!obs).then_some(me), hud.rel_focus].into_iter().flatten() {
                if c.polities.get(must).is_some_and(|p| p.alive) && !out.contains(&must) {
                    out.push(must);
                }
            }
            out
        }
        RelGraphScope::FocusWeb => {
            let anchor = inspected.unwrap_or(0);
            let mut out = vec![anchor];
            let mut peers: Vec<(usize, f32)> = alive_all
                .iter()
                .copied()
                .filter(|&i| i != anchor)
                .filter_map(|i| {
                    let st = c.dip_state(anchor, i);
                    let tr = c.truce_remaining(anchor, i);
                    let fr = c.border_friction(anchor, i);
                    let op = c.opinion(anchor, i);
                    let score = match st {
                        DipState::War => 1000.0 + fr,
                        DipState::Alliance => 800.0 + op,
                        DipState::Peace if tr > 0.5 => 500.0 + tr as f32,
                        DipState::Peace if fr >= 6.0 || op.abs() >= 12.0 => fr * 4.0 + op.abs(),
                        _ => return None,
                    };
                    Some((i, score))
                })
                .collect();
            peers.sort_by(|a, b| b.1.total_cmp(&a.1));
            out.extend(peers.into_iter().take(17).map(|(i, _)| i));
            out
        }
    };

    // Capital geo anchor per polity for intuitive angular ordering.
    let cap_geo = |pid: usize| -> (f32, f32) {
        c.cities
            .iter()
            .find(|ci| ci.owner == pid && ci.is_capital)
            .or_else(|| c.cities.iter().find(|ci| ci.owner == pid))
            .map_or((0.0, 0.0), |ci| (ci.lat, ci.lon))
    };
    let (avg_lat, avg_lon) = if visible.is_empty() {
        (0.0, 0.0)
    } else {
        let (sl, so) = visible.iter().fold((0.0f32, 0.0f32), |(al, ao), &pid| {
            let (la, lo) = cap_geo(pid);
            (al + la, ao + lo)
        });
        (sl / visible.len() as f32, so / visible.len() as f32)
    };
    visible.sort_by(|&a, &b| {
        let (la, lo) = cap_geo(a);
        let (lb, lob) = cap_geo(b);
        let aa = (la - avg_lat).atan2(lo - avg_lon);
        let ab = (lb - avg_lat).atan2(lob - avg_lon);
        aa.total_cmp(&ab)
    });

    let mut edges: Vec<GraphEdge> = Vec::new();
    let mut war_cnt = 0usize;
    let mut ally_cnt = 0usize;
    for u in 0..visible.len() {
        for v in (u + 1)..visible.len() {
            let a = visible[u];
            let b = visible[v];
            let st = c.dip_state(a, b);
            let truce = c.truce_remaining(a, b);
            let friction = c.border_friction(a, b);
            let opinion = c.opinion(a, b);
            let since = c.relations.get(a).and_then(|r| r.get(b)).map_or(0.0, |r| r.changed_day);
            let days_in_state = (c.sim_days - since).max(0.0);
            let kind = match st {
                DipState::War => {
                    war_cnt += 1;
                    if !hud.rel_show_wars {
                        continue;
                    }
                    EdgeKind::War
                }
                DipState::Alliance => {
                    ally_cnt += 1;
                    if !hud.rel_show_allies {
                        continue;
                    }
                    EdgeKind::Alliance
                }
                DipState::Peace if truce > 0.5 => {
                    if !hud.rel_show_truces {
                        continue;
                    }
                    EdgeKind::Truce
                }
                DipState::Peace if friction >= 10.0 || opinion <= -15.0 => {
                    if !hud.rel_show_tensions {
                        continue;
                    }
                    EdgeKind::Tension
                }
                DipState::Peace if opinion >= 15.0 => {
                    if !hud.rel_show_cordial {
                        continue;
                    }
                    EdgeKind::Cordial
                }
                DipState::Peace => continue,
            };
            edges.push(GraphEdge { u, v, a, b, kind, opinion, friction, truce, days_in_state });
        }
    }

    let avail = egui::vec2(ui.available_width(), floor - ui.cursor().top());
    let side_w = (238.0 * s).min(avail.x * 0.36).max(210.0);
    let canvas_w = (avail.x - side_w - 12.0).max(280.0);
    let canvas_h = (avail.y - 2.0).max(240.0);

    ui.horizontal_top(|ui| {
        ui.spacing_mut().item_spacing.x = 12.0;
        let (canvas_rect, resp) = ui.allocate_exact_size(Vec2::new(canvas_w, canvas_h), egui::Sense::click());
        let p = ui.painter_at(canvas_rect);
        p.rect(canvas_rect, 6.0, WELL_BG, Stroke::new(1.0, EDGE_DIM));

        // Compute node positions & radii.
        let total_power: f32 =
            visible.iter().map(|&pid| (c.polities[pid].land_mass + c.polities[pid].sea_mass * 0.45).max(1.0)).sum::<f32>().max(1.0);
        let radii: Vec<f32> = visible
            .iter()
            .map(|&pid| {
                let pw = (c.polities[pid].land_mass + c.polities[pid].sea_mass * 0.45).max(1.0);
                let share = (pw / total_power).clamp(0.0, 1.0);
                (12.0 + 26.0 * share.sqrt()).clamp(12.0, 26.0) * s.sqrt()
            })
            .collect();

        let pad_x = 58.0 * s;
        let pad_top = 40.0 * s;
        let pad_bot = 56.0 * s;
        let center = Pos2::new(canvas_rect.center().x, canvas_rect.top() + pad_top + (canvas_rect.height() - pad_top - pad_bot) * 0.5);
        let rx = ((canvas_rect.width() - pad_x * 2.0) * 0.5).max(60.0);
        let ry = ((canvas_rect.height() - pad_top - pad_bot) * 0.5).max(60.0);

        let mut pos: Vec<Pos2> = if visible.len() == 1 {
            vec![center]
        } else {
            (0..visible.len())
                .map(|k| {
                    let ang = std::f32::consts::TAU * (k as f32 / visible.len() as f32) - std::f32::consts::FRAC_PI_2;
                    Pos2::new(center.x + rx * ang.cos(), center.y + ry * ang.sin())
                })
                .collect()
        };

        if hud.rel_web_layout && visible.len() > 2 {
            // Deterministic spring-force relaxation starting from the geographic ring.
            let area = (rx * 2.0) * (ry * 2.0);
            let k_ideal = (area / visible.len() as f32).sqrt().clamp(52.0, 150.0);
            let mut pts: Vec<Vec2> = pos.iter().map(|pt| *pt - center).collect();
            for iter in 0..48 {
                let step = (1.0 - iter as f32 / 52.0) * 14.0 + 1.5;
                let mut disp = vec![Vec2::ZERO; pts.len()];
                for i in 0..pts.len() {
                    for j in (i + 1)..pts.len() {
                        let d = pts[i] - pts[j];
                        let dist = d.length().max(4.0);
                        let dir = d / dist;
                        let rep = (k_ideal * k_ideal) / dist;
                        disp[i] += dir * rep * 0.55;
                        disp[j] -= dir * rep * 0.55;
                    }
                    // Gentle gravity toward center.
                    disp[i] -= pts[i] * 0.08;
                }
                for e in &edges {
                    let d = pts[e.v] - pts[e.u];
                    let dist = d.length().max(4.0);
                    let dir = d / dist;
                    let weight = match e.kind {
                        EdgeKind::War => 1.35,
                        EdgeKind::Alliance => 1.25,
                        EdgeKind::Truce => 0.75,
                        EdgeKind::Tension => 0.45,
                        EdgeKind::Cordial => 0.35,
                    };
                    let attr = (dist * dist / k_ideal) * weight * 0.32;
                    disp[e.u] += dir * attr;
                    disp[e.v] -= dir * attr;
                }
                for i in 0..pts.len() {
                    let len = disp[i].length();
                    if len > 1e-3 {
                        pts[i] += disp[i] / len * len.min(step);
                    }
                    pts[i].x = pts[i].x.clamp(-rx, rx);
                    pts[i].y = pts[i].y.clamp(-ry, ry);
                }
            }
            // Normalize spread cleanly into the canvas box.
            let (mut min_x, mut max_x, mut min_y, mut max_y) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for pt in &pts {
                min_x = min_x.min(pt.x);
                max_x = max_x.max(pt.x);
                min_y = min_y.min(pt.y);
                max_y = max_y.max(pt.y);
            }
            let sx = ((max_x - min_x) * 0.5).max(1.0);
            let sy = ((max_y - min_y) * 0.5).max(1.0);
            let mx = (min_x + max_x) * 0.5;
            let my = (min_y + max_y) * 0.5;
            let scale = (rx / sx).min(ry / sy).clamp(0.6, 1.15);
            for (i, pt) in pts.iter().enumerate() {
                pos[i] = Pos2::new(
                    (center.x + (pt.x - mx) * scale).clamp(canvas_rect.left() + pad_x, canvas_rect.right() - pad_x),
                    (center.y + (pt.y - my) * scale).clamp(canvas_rect.top() + pad_top, canvas_rect.bottom() - pad_bot),
                );
            }
        }

        // Hit test pointer against nodes (priority) and curved edges.
        let ptr = resp.hover_pos();
        let mut hovered_node: Option<usize> = None;
        if let Some(mp) = ptr {
            let mut best_d = f32::INFINITY;
            for (idx, &pt) in pos.iter().enumerate() {
                let d = pt.distance(mp);
                if d <= radii[idx] + 6.0 && d < best_d {
                    best_d = d;
                    hovered_node = Some(idx);
                }
            }
        }

        let quad_pts = |p0: Pos2, p1: Pos2| -> Vec<Pos2> {
            let mid = Pos2::new((p0.x + p1.x) * 0.5, (p0.y + p1.y) * 0.5);
            let to_c = center - mid;
            let ctrl = if to_c.length() > 4.0 {
                mid + to_c * 0.18
            } else {
                let perp = Vec2::new(-(p1.y - p0.y), p1.x - p0.x).normalized();
                mid + perp * 22.0
            };
            let steps = 23usize;
            (0..=steps)
                .map(|s| {
                    let t = s as f32 / steps as f32;
                    let u = 1.0 - t;
                    Pos2::new(u * u * p0.x + 2.0 * u * t * ctrl.x + t * t * p1.x, u * u * p0.y + 2.0 * u * t * ctrl.y + t * t * p1.y)
                })
                .collect()
        };

        let mut hovered_edge: Option<usize> = None;
        if hovered_node.is_none() {
            if let Some(mp) = ptr {
                let mut best_d = 9.0f32;
                for (ei, e) in edges.iter().enumerate() {
                    let pts = quad_pts(pos[e.u], pos[e.v]);
                    for seg in pts.windows(2) {
                        let ab = seg[1] - seg[0];
                        let ab_len2 = ab.length_sq().max(1e-4);
                        let t = ((mp - seg[0]).dot(ab) / ab_len2).clamp(0.0, 1.0);
                        let proj = seg[0] + ab * t;
                        let d = proj.distance(mp);
                        if d < best_d {
                            best_d = d;
                            hovered_edge = Some(ei);
                        }
                    }
                }
            }
        }

        if resp.double_clicked() {
            if let Some(ni) = hovered_node {
                acts.pan = Some(cap_geo(visible[ni]));
            }
        } else if resp.clicked() {
            let hit = hovered_node.map(|ni| visible[ni]);
            hud.rel_focus = if hud.rel_focus == hit { None } else { hit };
        }

        let focus_pid = hud.rel_focus;
        let spotlight_pid = hovered_node.map(|ni| visible[ni]).or(focus_pid);

        // Quiet ties first, wars and alliances on top.
        let mut draw_order: Vec<usize> = (0..edges.len()).collect();
        draw_order.sort_by_key(|&ei| match edges[ei].kind {
            EdgeKind::Cordial => 0,
            EdgeKind::Tension => 1,
            EdgeKind::Truce => 2,
            EdgeKind::Alliance => 3,
            EdgeKind::War => 4,
        });
        for ei in draw_order {
            let e = &edges[ei];
            let connected = spotlight_pid.map_or(true, |sp| e.a == sp || e.b == sp);
            let is_hov = hovered_edge == Some(ei);
            let alpha = if is_hov {
                1.0
            } else if connected {
                0.88
            } else {
                0.13
            };
            let (base_col, base_w, dashed) = e.kind.look();
            let col = base_col.gamma_multiply(alpha);
            let width = base_w
                + if is_hov {
                    1.6
                } else if spotlight_pid.is_some() && connected {
                    0.7
                } else {
                    0.0
                };
            let pts = quad_pts(pos[e.u], pos[e.v]);
            if matches!(e.kind, EdgeKind::War | EdgeKind::Alliance) && (connected || is_hov) {
                p.add(egui::Shape::line(pts.clone(), Stroke::new(width + 4.0, base_col.gamma_multiply(0.16))));
            }
            if dashed {
                for seg in pts.windows(2).step_by(2) {
                    p.line_segment([seg[0], seg[1]], Stroke::new(width, col));
                }
            } else {
                p.add(egui::Shape::line(pts, Stroke::new(width, col)));
            }
        }

        for (idx, &pid) in visible.iter().enumerate() {
            let pt = pos[idx];
            let r = radii[idx];
            let pol = &c.polities[pid];
            let is_player = !obs && pid == me;
            let lit = focus_pid == Some(pid) || hovered_node == Some(idx);
            let connected =
                spotlight_pid.map_or(true, |sp| sp == pid || edges.iter().any(|e| (e.a == sp && e.b == pid) || (e.b == sp && e.a == pid)));
            let fade = if connected || lit { 1.0 } else { 0.34 };
            if lit {
                p.circle_stroke(pt, r + 5.0, Stroke::new(2.0, BRASS_BRIGHT));
            } else if is_player {
                p.circle_stroke(pt, r + 4.0, Stroke::new(1.6, BRASS));
            }
            let fill = c32(pol.color, 1.0);
            p.circle(pt, r, WELL_BG, Stroke::NONE);
            p.circle(pt, r, fill.gamma_multiply(fade), Stroke::new(1.4, TEXT_HEAD.gamma_multiply(0.75 * fade)));
            let abbr: String = pol.name.chars().filter(|ch| ch.is_alphabetic()).take(2).collect();
            p.text(pt, Align2::CENTER_CENTER, abbr, font_bold((r * 0.78).clamp(9.0, 17.0)), text_on(fill).gamma_multiply(fade));
            let f = if lit || is_player { font_bold(11.0 * s) } else { font(11.0 * s) };
            let col = if lit || is_player { TEXT_HEAD } else { TEXT_BODY.gamma_multiply(fade) };
            let g = p.layout_no_wrap(pol.name.clone(), f, col);
            let at = Pos2::new(pt.x - g.size().x * 0.5, pt.y + r + 5.0);
            p.rect_filled(Rect::from_min_size(at, g.size()).expand2(egui::vec2(3.0, 0.0)), 3.0, with_alpha(WELL_BG, 200));
            p.galley(at, g, col);
        }

        let plural = |n: usize, one: &str, many: &str| format!("{n} {}", if n == 1 { one } else { many });
        p.text(
            canvas_rect.left_top() + egui::vec2(12.0, 9.0 * s + 4.0),
            Align2::LEFT_CENTER,
            format!("{}, {}", plural(war_cnt, "war", "wars"), plural(ally_cnt, "alliance", "alliances")),
            font_bold(10.5 * s),
            TEXT_BODY,
        );
        p.text(
            canvas_rect.left_bottom() + egui::vec2(12.0, -9.0 * s - 2.0),
            Align2::LEFT_CENTER,
            "Click a realm to follow its ties. Double click to find it on the map.",
            font(9.6 * s),
            TEXT_DIM,
        );

        if let Some(ni) = hovered_node {
            let pid = visible[ni];
            let pol = &c.polities[pid];
            let cities = c.cities.iter().filter(|x| x.owner == pid).count();
            let ports = c.cities.iter().filter(|x| x.owner == pid && x.is_port()).count();
            let count = |st: DipState| alive_all.iter().filter(|&&o| o != pid && c.dip_state(pid, o) == st).count();
            resp.on_hover_ui_at_pointer(|ui| {
                ui.set_width(170.0 * s);
                ui.label(RichText::new(&pol.name).bold().color(TEXT_HEAD));
                tip_row(ui, "Era", era_short(c.polity_era(pid)), TEXT_BODY);
                tip_row(ui, "Cities", &format!("{cities}, {ports} coastal"), TEXT_BODY);
                tip_row(ui, "Treasury", &format!("{} gold", group_digits(pol.treasury as f64)), GOLD);
                tip_row(ui, "Wars", &count(DipState::War).to_string(), TEXT_BODY);
                tip_row(ui, "Alliances", &count(DipState::Alliance).to_string(), TEXT_BODY);
                if !obs && pid != me {
                    let op = c.opinion(me, pid);
                    tip_row(ui, "Opinion of you", &format!("{op:+.0}"), opinion_col(op));
                    tip_row(ui, "Friction with you", &format!("{:.0}", c.border_friction(me, pid)), TEXT_BODY);
                }
            });
        } else if let Some(ei) = hovered_edge {
            let e = &edges[ei];
            let words = match e.kind {
                EdgeKind::War => format!("At war for {:.0} days", e.days_in_state),
                EdgeKind::Alliance => format!("Allied for {:.0} days", e.days_in_state),
                EdgeKind::Truce => format!("Truce, {:.0} days left", e.truce.ceil()),
                EdgeKind::Tension => "Tense border".to_string(),
                EdgeKind::Cordial => "On good terms".to_string(),
            };
            resp.on_hover_ui_at_pointer(|ui| {
                ui.set_width(170.0 * s);
                ui.label(RichText::new(format!("{} and {}", c.polity_name(e.a), c.polity_name(e.b))).bold().color(TEXT_HEAD));
                ui.label(RichText::new(words).bold().color(e.kind.look().0));
                tip_row(ui, "Opinion", &format!("{:+.0}", e.opinion), opinion_col(e.opinion));
                tip_row(ui, "Friction", &format!("{:.0}", e.friction), TEXT_BODY);
            });
        }

        ui.allocate_ui_with_layout(Vec2::new(side_w, canvas_h), egui::Layout::top_down(egui::Align::Min), |ui| {
            let Some(fid) = inspected else { return };
            relations_sidebar(ui, c, hud, obs, me, fid, &alive_all, acts);
        });
    });
}

/// The inspected realm: vitals, what the player can do, and everyone it has ties with.
#[allow(clippy::too_many_arguments)]
fn relations_sidebar(ui: &mut egui::Ui, c: &Campaign, hud: &mut HudState, obs: bool, me: usize, fid: usize, alive: &[usize], acts: &mut Acts) {
    let s = scale_of(ui);
    let fp = &c.polities[fid];
    ui.horizontal(|ui| {
        crest(ui, 9.0 * s, c32(fp.color, 1.0));
        ui.label(RichText::new(&fp.name).font(font_display(15.0 * s)).color(TEXT_HEAD));
        if !obs && fid == me {
            ui.label(RichText::new("you").small().color(BRASS));
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if icon_button(ui, icon::MAP_PIN, "Show on the map").clicked() {
                acts.pan = capital_pos(c, fid);
            }
        });
    });
    ui.add_space(4.0);
    let cities = c.cities.iter().filter(|x| x.owner == fid).count();
    let ports = c.cities.iter().filter(|x| x.owner == fid && x.is_port()).count();
    stat_grid(
        ui,
        3,
        &[
            ("Era", era_short(c.polity_era(fid)).to_string(), TEXT_HEAD, String::new()),
            ("Cities", cities.to_string(), TEXT_HEAD, format!("{cities} cities, {ports} on the coast")),
            ("Gold", group_digits(fp.treasury as f64), GOLD, "Treasury".into()),
        ],
    );
    if !obs && fid != me {
        ui.add_space(6.0);
        let v = c.opinion(me, fid);
        ui.horizontal(|ui| {
            ui.label(RichText::new("Opinion of you").small().color(TEXT_DIM));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(RichText::new(format!("{v:+.0}")).small().bold().color(opinion_col(v)));
            });
        });
        let (bar, resp) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 5.0), egui::Sense::hover());
        paint_opinion(ui.painter(), bar, v);
        resp.on_hover_ui(|ui| opinion_drivers(ui, c, me, fid));
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(5.0, 5.0);
            dip_buttons(ui, c, me, fid, acts);
        });
    }
    ui.add_space(6.0);
    rule(ui);

    let mut groups: [(&str, EdgeKind, Vec<(usize, String, f32)>); 5] = [
        ("At war with", EdgeKind::War, Vec::new()),
        ("Allied with", EdgeKind::Alliance, Vec::new()),
        ("Truces", EdgeKind::Truce, Vec::new()),
        ("Tense borders", EdgeKind::Tension, Vec::new()),
        ("On good terms", EdgeKind::Cordial, Vec::new()),
    ];
    for &o in alive.iter().filter(|&&o| o != fid) {
        let (tr, fr, op) = (c.truce_remaining(fid, o), c.border_friction(fid, o), c.opinion(fid, o));
        let (g, detail, rank) = match c.dip_state(fid, o) {
            DipState::War => (0, String::new(), 0.0),
            DipState::Alliance => (1, String::new(), 0.0),
            DipState::Peace if tr > 0.5 => (2, format!("{:.0} days", tr.ceil()), 0.0),
            DipState::Peace if fr >= 10.0 || op <= -15.0 => (3, format!("{op:+.0}"), fr),
            DipState::Peace if op >= 15.0 => (4, format!("{op:+.0}"), op),
            DipState::Peace => continue,
        };
        groups[g].2.push((o, detail, rank));
    }
    let mut pick = None;
    let empty = groups.iter().all(|g| g.2.is_empty());
    egui::ScrollArea::vertical().id_source("rel_focus_list").auto_shrink([false, false]).show(ui, |ui| {
        if empty {
            ui.add_space(6.0);
            hint(ui, "No strong ties, good or bad.");
        }
        for (title, kind, mut list) in groups {
            if list.is_empty() {
                continue;
            }
            list.sort_by(|a, b| b.2.total_cmp(&a.2));
            let cap = if matches!(kind, EdgeKind::Tension | EdgeKind::Cordial) { 6 } else { usize::MAX };
            ui.add_space(6.0);
            ui.label(RichText::new(title).small().bold().color(kind.look().0));
            ui.spacing_mut().item_spacing.y = 1.0;
            for (o, detail, _) in list.into_iter().take(cap) {
                let row = ListRow {
                    glyph: icon::SHIELD,
                    tint: c32(c.polities[o].color, 1.0),
                    name: c.polity_name(o),
                    status: &detail,
                    ..Default::default()
                };
                if row.show(ui).on_hover_text("Follow this realm").clicked() {
                    pick = Some(o);
                }
            }
        }
    });
    if pick.is_some() {
        hud.rel_focus = pick;
    }
}

fn hint(ui: &mut egui::Ui, text: impl Into<String>) {
    note(ui, &text.into(), TEXT_DIM);
}

// ---- Windows --------------------------------------------------------------------

impl App {
    /// The ledger (`L`): one window, a tab per question.
    pub(super) fn ledger_window(&mut self, ctx: &egui::Context) {
        if !self.hud.ledger_open {
            return;
        }
        let obs = self.is_observer();
        let me = self.player();
        if obs && self.hud.ledger_tab == LedgerTab::Cities {
            self.hud.ledger_tab = LedgerTab::Powers;
        }
        let screen = ctx.screen_rect();
        let s = self.settings.ui_font_scale.clamp(0.8, 1.8);
        let top = self.top_bar_h();
        let w = (980.0 * s).min(screen.width() - 72.0);
        let y = top + (44.0 / s).min(28.0);
        let h = (600.0 * s).min(screen.height() - y - 50.0);
        let mut acts = Acts::default();
        let mut close = false;
        modal("ledger_window").anchor(Align2::CENTER_TOP, [0.0, y]).show(ctx, |ui| {
            ui.set_width(w);
            ui.set_max_height(h);
            let body_top = ui.cursor().top();
            close = modal_header(ui, icon::BOOK_OPEN_TEXT, "Ledger", Some("L"));
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 2.0;
                let tabs = [
                    (LedgerTab::Diplomacy, icon::HANDSHAKE, if obs { "Wars and pacts" } else { "Diplomacy" }),
                    (LedgerTab::Relations, icon::GRAPH, "Relations"),
                    (LedgerTab::Cities, icon::CASTLE_TURRET, "Cities"),
                    (LedgerTab::Powers, icon::RANKING, "Powers"),
                    (LedgerTab::Trade, icon::BOAT, "Trade"),
                    (LedgerTab::Chronicle, icon::SCROLL, "Chronicle"),
                ];
                for (t, glyph, label) in tabs {
                    if (!obs || t != LedgerTab::Cities) && tab(ui, glyph, label, self.hud.ledger_tab == t) {
                        self.hud.ledger_tab = t;
                    }
                }
            });
            let y = ui.cursor().top();
            ui.painter().hline(ui.max_rect().x_range(), y - ui.spacing().item_spacing.y, Stroke::new(1.0, EDGE_DIM));
            ui.add_space(6.0);
            let c = &self.campaign;
            // The title stays put; only the foot moves with how much there is to show.
            let room = (h - (ui.cursor().top() - body_top)).max(200.0);
            match self.hud.ledger_tab {
                LedgerTab::Relations => relations_tab(ui, c, &mut self.hud, obs, me, room, &mut acts),
                LedgerTab::Cities => cities_tab(ui, c, &self.snapshot, &mut self.hud, me, room, &mut acts),
                which => {
                    let body = egui::ScrollArea::vertical().id_source(("ledger_body", which as usize)).max_height(room);
                    body.auto_shrink([false, true]).show(ui, |ui| match which {
                        LedgerTab::Diplomacy if obs => world_affairs_tab(ui, c, &mut acts),
                        LedgerTab::Diplomacy => diplomacy_tab(ui, c, me, &mut acts),
                        LedgerTab::Powers => powers_tab(ui, c, obs, &mut acts),
                        LedgerTab::Trade => trade_tab(ui, c, obs, me),
                        _ => chronicle_tab(ui, c),
                    });
                }
            }
        });
        if close {
            self.hud.ledger_open = false;
        }
        self.apply_ledger_acts(acts, me);
    }

    fn report(&mut self, action: &str, r: Result<String, String>) -> bool {
        self.log_action(action, None, &r);
        let ok = r.is_ok();
        let (Ok(msg) | Err(msg)) = r;
        self.set_toast(msg, ok);
        ok
    }

    fn apply_ledger_acts(&mut self, acts: Acts, me: usize) {
        if let Some((la, lo)) = acts.pan {
            // The ledger covers the middle of the globe, so step aside.
            self.hud.ledger_open = false;
            self.focus_on(la, lo);
        }
        if let Some(cid) = acts.select_city {
            self.selection = Selection::City(cid);
        }
        if let Some(pid) = acts.take_command {
            self.hud.ledger_open = false;
            self.take_command_of(pid);
            return;
        }
        let tut_gates = self.tutorial.gates();
        match acts.city {
            Some(CityCmd::Build(city_id, building)) => {
                if !tut_gates.allow_buildings {
                    self.set_toast("Buildings unlock in the next tutorial step.", false);
                } else if tut_gates.limit_one_building {
                    self.set_toast("One building is enough for this step — click Next step → to continue.", true);
                } else {
                    let r = self.dispatch_command_as(me, CommandAction::BuildCityUpgrade { city_id, building }).map(|a| a.message);
                    self.report("build_city_upgrade", r);
                }
            }
            Some(CityCmd::MassBuild(b, cids)) => {
                if !tut_gates.allow_buildings {
                    self.set_toast("Buildings unlock in the next tutorial step.", false);
                } else if tut_gates.limit_one_building {
                    self.set_toast("One building is enough for this step — click Next step → to continue.", true);
                } else if self.tutorial.active && self.tutorial.current_step() == natural_frontiers::tutorial::TutorialStep::UpgradeCity {
                    if let Some(&city_id) = cids.first() {
                        let r = self
                            .dispatch_command_as(me, CommandAction::BuildCityUpgrade { city_id, building: b })
                            .map(|a| a.message);
                        self.report("build_city_upgrade", r);
                    }
                } else {
                    let price = self.campaign.upgrade_price(me, b);
                    let mut ok = 0usize;
                    for city_id in cids {
                        if self.dispatch_command_as(me, CommandAction::BuildCityUpgrade { city_id, building: b }).is_ok() {
                            ok += 1;
                        }
                    }
                    if ok > 0 {
                        let cities = if ok == 1 { "city" } else { "cities" };
                        let msg = format!("Ordered {} in {ok} {cities} for {:.0} gold", b.label(), ok as f32 * price);
                        self.report("mass_city_upgrade", Ok(msg));
                    } else {
                        self.set_toast(format!("No city could start {}", b.label()), false);
                    }
                }
            }
            Some(CityCmd::CancelActive(city_id)) => {
                let r = self.dispatch_command_as(me, CommandAction::CancelCityUpgrade { city_id }).map(|a| a.message);
                self.report("cancel_city_upgrade", r);
            }
            Some(CityCmd::CancelQueued(city_id, queue_idx)) => {
                let r = self.dispatch_command_as(me, CommandAction::CancelQueuedCityUpgrade { city_id, queue_idx }).map(|a| a.message);
                self.report("cancel_queued_city_upgrade", r);
            }
            None => {}
        }
        let Some(cmd) = acts.dip else { return };
        let action = match cmd {
            DipCmd::DraftTreaty(target) => {
                self.hud.treaty_draft = Some((target, self.campaign.suggest_peace_terms(me, target)));
                return;
            }
            DipCmd::DeclareWar(target) => CommandAction::DeclareWar { target },
            DipCmd::ProposeAlliance(target) => CommandAction::ProposeAlliance { target },
            DipCmd::OfferPeace(target) => CommandAction::OfferPeace { target },
            DipCmd::BreakAlliance(target) => CommandAction::BreakAlliance { target },
            DipCmd::SendSubsidy(target) => CommandAction::SendSubsidy { target },
            DipCmd::AcceptProp(proposal_id) => CommandAction::AcceptProposal { proposal_id },
            DipCmd::DeclineProp(proposal_id) => CommandAction::DeclineProposal { proposal_id },
            DipCmd::ClearTarget => CommandAction::ClearWarTarget,
        };
        let r = self.dispatch_command_as(me, action).map(|a| a.message);
        if self.report("diplomacy", r) {
            self.ribbons_dirty = true;
        }
    }

    /// Peace-terms editor, opened with "Terms" from a war.
    pub(super) fn treaty_window(&mut self, ctx: &egui::Context) {
        let Some((target, mut terms)) = self.hud.treaty_draft.take() else { return };
        let me = self.player();
        let c = &self.campaign;
        if self.is_observer() || !c.are_at_war(me, target) {
            return;
        }
        // Drop anything that changed hands while the draft was open.
        let still = |id: &u32, owner: usize| c.city(*id).is_some_and(|x| x.owner == owner && !x.is_capital);
        terms.take_cities.retain(|id| still(id, target));
        terms.give_cities.retain(|id| still(id, me));
        let (mut close, mut send, mut suggest) = (false, false, false);
        let name = c.polity_name(target).to_string();
        let screen = ctx.screen_rect();
        let s = self.settings.ui_font_scale.clamp(0.8, 1.8);
        let w = (640.0 * s).min(screen.width() - 80.0);
        modal("treaty_window").show(ctx, |ui| {
            ui.set_width(w);
            close = modal_header(ui, icon::SCROLL, &format!("Peace with {name}"), None);
            let score = c.war_score(me, target);
            ui.horizontal(|ui| {
                ui.label(RichText::new("War score").bold().color(TEXT_BODY));
                ui.label(RichText::new(format!("{score:+.0}")).bold().color(if score >= 0.0 { GOOD } else { BAD }));
                let (bar, _) = ui.allocate_exact_size(egui::vec2(ui.available_width() - 4.0, 6.0), egui::Sense::hover());
                paint_opinion(ui.painter(), bar, score as f32);
            })
            .response
            .on_hover_text("Won by taking cities, routing armies and inflicting losses. Runs from −100 to +100.");
            hint(ui, "You can ask for as much as your war score supports. The figure beside each city is its price.");
            ui.add_space(8.0);
            ui.columns(2, |cols| {
                let sides = [
                    ("You take", icon::ARROW_FAT_LINES_DOWN, target, &mut terms.take_cities, &mut terms.take_gold),
                    ("You give", icon::ARROW_FAT_LINES_UP, me, &mut terms.give_cities, &mut terms.give_gold),
                ];
                for (ui, (title, glyph, owner, picked, gold)) in cols.iter_mut().zip(sides) {
                    well_frame(egui::Margin::same(9.0)).show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(iconed(glyph, title)).bold().color(BRASS));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                ui.label(RichText::new(format!("{}/{TREATY_MAX_CITIES} cities", picked.len())).small().color(TEXT_DIM));
                            });
                        });
                        let most = c.polities[owner].treasury.max(0.0) as u32;
                        *gold = (*gold).min(most);
                        ui.spacing_mut().slider_width = (ui.available_width() - 92.0 * s).max(80.0);
                        ui.add(egui::Slider::new(gold, 0..=most).step_by(5.0).suffix(" gold"));
                        ui.add_space(3.0);
                        let max_h = (screen.height() - 420.0 * s).clamp(110.0, 230.0 * s);
                        let list = egui::ScrollArea::vertical().id_source(("treaty_cities", title)).max_height(max_h).min_scrolled_height(max_h);
                        list.auto_shrink([false, false]).show(ui, |ui| {
                            ui.spacing_mut().item_spacing.y = 1.0;
                            for x in c.cities.iter().filter(|x| x.owner == owner && !x.is_under_construction()) {
                                let on = picked.contains(&x.id);
                                let full = !on && picked.len() >= TREATY_MAX_CITIES;
                                let can = !x.is_capital && !full;
                                let value = format!("{:.0}", c.city_treaty_value(x.id));
                                let row = ListRow {
                                    glyph: if on {
                                        icon::CHECK_CIRCLE
                                    } else if x.is_capital {
                                        icon::CROWN
                                    } else {
                                        icon::PLUS_CIRCLE
                                    },
                                    tint: if on { GOOD } else { with_alpha(TEXT_DIM, if can { 150 } else { 80 }) },
                                    name: &x.name,
                                    status: if x.is_capital { "capital" } else { x.tier_label() },
                                    value: if x.is_capital { "" } else { &value },
                                    selected: on,
                                    ..Default::default()
                                };
                                let resp = row.show(ui);
                                if can && resp.clicked() {
                                    if on {
                                        picked.retain(|&id| id != x.id);
                                    } else {
                                        picked.push(x.id);
                                    }
                                }
                                if x.is_capital {
                                    resp.on_hover_text("Capitals cannot be ceded");
                                } else if full {
                                    resp.on_hover_text(format!("At most {TREATY_MAX_CITIES} cities each way"));
                                }
                            }
                        });
                    });
                }
            });
            ui.add_space(8.0);
            let (will, why) = if c.is_human_controlled(target) {
                match c.check_peace_terms(me, target, &terms) {
                    Ok(()) => (true, format!("{name} will be asked to sign")),
                    Err(e) => (false, e),
                }
            } else {
                c.will_accept_terms(me, target, &terms)
            };
            ui.label(RichText::new(c.peace_terms_text(me, target, &terms)).color(TEXT_BODY));
            let verdict = iconed(if will { icon::CHECK_CIRCLE } else { icon::WARNING_CIRCLE }, &why);
            ui.label(RichText::new(verdict).bold().color(if will { GOOD } else { WARN }));
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                send = ui.add_enabled(will, primary_button("Send treaty")).on_disabled_hover_text(&why).clicked();
                suggest = ui.button("Suggest terms").on_hover_text("Fill in terms this war could support").clicked();
            });
        });
        if suggest {
            terms = c.suggest_peace_terms(me, target);
        }
        if send {
            let r = self.dispatch_command_as(me, CommandAction::OfferTreaty { target, terms: terms.clone() }).map(|a| a.message);
            if self.report("diplomacy", r) {
                self.ribbons_dirty = true;
                self.sources_dirty = true;
                return;
            }
        }
        if !close {
            self.hud.treaty_draft = Some((target, terms));
        }
    }
}
