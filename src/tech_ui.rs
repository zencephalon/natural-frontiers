//! The research window (`T`): one column per branch, read top to bottom, with
//! the hovered technology explained along the foot.

use super::*;

/// What a technology is to the realm being viewed.
#[derive(Clone, Copy, PartialEq, Eq)]
enum TechState {
    Known,
    Active,
    Ready,
    Locked,
}

fn branch_glyph(b: TechBranch) -> &'static str {
    match b {
        TechBranch::Logistics => icon::TRAIN,
        TechBranch::Signaling => icon::BROADCAST,
        TechBranch::Optics => icon::BINOCULARS,
        TechBranch::Warfare => icon::SWORD,
        TechBranch::Maritime => icon::BOAT,
        TechBranch::Administration => icon::BANK,
    }
}

fn branch_name(b: TechBranch) -> &'static str {
    match b {
        TechBranch::Logistics => "Logistics",
        TechBranch::Signaling => "Command",
        TechBranch::Optics => "Recon",
        TechBranch::Warfare => "Warfare",
        TechBranch::Maritime => "Maritime",
        TechBranch::Administration => "Society",
    }
}

/// Split a label over at most two lines of `max_w`.
fn two_lines(ui: &egui::Ui, text: &str, f: &FontId, max_w: f32) -> Vec<String> {
    let width = |t: &str| ui.painter().layout_no_wrap(t.to_owned(), f.clone(), TEXT_BODY).size().x;
    if width(text) <= max_w {
        return vec![text.to_string()];
    }
    let mut first = String::new();
    let mut words = text.split(' ').peekable();
    while let Some(w) = words.peek() {
        let next = if first.is_empty() { w.to_string() } else { format!("{first} {w}") };
        if !first.is_empty() && width(&next) > max_w {
            break;
        }
        first = next;
        words.next();
    }
    let rest = words.collect::<Vec<_>>().join(" ");
    let mut out = vec![fit_text(ui, &first, f.clone(), max_w)];
    if !rest.is_empty() {
        out.push(fit_text(ui, &rest, f.clone(), max_w));
    }
    out
}

/// Plain sentence for a duration in days.
fn days(d: f32) -> String {
    match d.ceil() as i64 {
        1 => "1 day".to_string(),
        n if n > 9999 => "a very long time".to_string(),
        n => format!("{} days", group_digits(n as f64)),
    }
}

fn tech_card(ui: &mut egui::Ui, rect: Rect, tech: TechId, state: TechState, frac: f32, foot: &str, hot: bool, lit: bool) {
    let s = scale_of(ui);
    let (fill, edge, name_col, foot_col) = match state {
        TechState::Known => (with_alpha(GOOD, 26), with_alpha(GOOD, 90), TEXT_HEAD, GOOD),
        TechState::Active => (with_alpha(RESEARCH, 34), RESEARCH, TEXT_HEAD, RESEARCH),
        TechState::Ready if hot => (PILL_HOVER, BRASS_BRIGHT, TEXT_HEAD, BRASS_BRIGHT),
        TechState::Ready => (PILL_BG, BRASS_DIM, TEXT_HEAD, BRASS),
        TechState::Locked => (rgba(255, 244, 220, 5), rgba(222, 208, 178, 22), with_alpha(TEXT_DIM, 190), with_alpha(TEXT_DIM, 130)),
    };
    ui.painter().rect(rect, 6.0, fill, Stroke::new(if state == TechState::Active { 1.6 } else { 1.0_f32 }, edge));
    if lit {
        ui.painter().rect_stroke(rect.expand(2.0), 7.0, Stroke::new(1.0_f32, with_alpha(TEXT_HEAD, 120)));
    }
    let f = font_bold(11.0 * s);
    let lines = two_lines(ui, tech.label(), &f, rect.width() - 14.0);
    for (k, line) in lines.iter().enumerate() {
        let y = rect.top() + (11.0 + 12.5 * k as f32) * s;
        ui.painter().text(Pos2::new(rect.left() + 7.0, y), Align2::LEFT_CENTER, line, f.clone(), name_col);
    }
    let y = rect.bottom() - 10.0 * s;
    let mut x = rect.left() + 7.0;
    let glyph = match state {
        TechState::Known => Some(icon::CHECK),
        TechState::Active => Some(icon::FLASK),
        TechState::Ready => None,
        TechState::Locked => Some(icon::LOCK_SIMPLE),
    };
    if let Some(g) = glyph {
        ui.painter().text(Pos2::new(x + 5.0 * s, y), Align2::CENTER_CENTER, g, font_icon(9.5 * s), foot_col);
        x += 13.0 * s;
    }
    let foot = fit_text(ui, foot, font(9.6 * s), rect.right() - x - 5.0);
    ui.painter().text(Pos2::new(x, y), Align2::LEFT_CENTER, foot, font(9.6 * s), foot_col);
    if state == TechState::Active {
        let bar = Rect::from_min_max(Pos2::new(rect.left() + 1.0, rect.bottom() - 3.5), Pos2::new(rect.right() - 1.0, rect.bottom() - 1.0));
        paint_meter(ui.painter(), bar, frac, RESEARCH);
    }
}

impl App {
    /// Whose research the window shows: the player's own, or the realm an observer picked.
    fn tech_view_pid(&self) -> usize {
        if !self.is_observer() {
            return self.player();
        }
        let ps = &self.campaign.polities;
        let alive = |pid: &usize| ps.get(*pid).is_some_and(|p| p.alive);
        let largest = || (0..ps.len()).filter(alive).max_by(|&a, &b| ps[a].land_mass.total_cmp(&ps[b].land_mass));
        self.hud.observer_tech_pid.filter(alive).or_else(|| self.selected_owner().filter(alive)).or_else(largest).unwrap_or(0)
    }

    pub(super) fn tech_window(&mut self, ctx: &egui::Context) {
        if !self.hud.tech_open {
            return;
        }
        let obs = self.is_observer();
        let view_pid = self.tech_view_pid();
        let Some(p) = self.campaign.polities.get(view_pid) else { return };
        let mut close = false;
        let mut pick_tech: Option<TechId> = None;
        let mut pick_funding: Option<ResearchFunding> = None;
        let mut pick_realm: Option<usize> = None;

        let screen = ctx.screen_rect();
        let s = self.settings.ui_font_scale.clamp(0.8, 1.8);
        let y = self.top_bar_h() + (44.0 / s).min(28.0);
        let w = (1000.0 * s).min(screen.width() - 72.0);
        let max_h = screen.height() - y - 50.0;

        let (r_base, r_uni, r_fund) = self.campaign.polity_research_rate(view_pid);
        let rate = r_base + r_uni + r_fund;
        let eff = p.tech.effects();
        let state_of = |t: TechId| {
            if p.tech.has(t) {
                TechState::Known
            } else if p.tech.active == Some(t) {
                TechState::Active
            } else if p.tech.can_research(t) {
                TechState::Ready
            } else {
                TechState::Locked
            }
        };
        let eta = |rp: f32| if rate > 1e-3 { rp / rate } else { f32::INFINITY };

        let tech_spot = self.active_spotlight();
        modal("tech_window").anchor(Align2::CENTER_TOP, [0.0, y]).show(ctx, |ui| {
            ui.set_width(w);
            let top = ui.cursor().top();
            close = modal_header(ui, icon::FLASK, "Research", Some("T"));

            // Whose research, how fast, and what pays for it.
            toolbar(ui, |ui| {
                if obs {
                    crest(ui, 8.0 * s, c32(p.color, 1.0));
                    ui.spacing_mut().interact_size.y = 28.0 * s;
                    egui::ComboBox::from_id_source("obs_tech_realm").selected_text(&p.name).width(170.0 * s).show_ui(ui, |ui| {
                        for (i, q) in self.campaign.polities.iter().enumerate().filter(|(_, q)| q.alive) {
                            let label = format!("{} ({} of {})", q.name, q.tech.unlocked.len(), TechId::ALL.len());
                            if ui.selectable_label(i == view_pid, label).clicked() {
                                pick_realm = Some(i);
                            }
                        }
                    });
                }
                ui.label(RichText::new(format!("{} era", p.tech.derived_era().short_label())).bold().color(BRASS));
                ui.label(RichText::new(iconed(icon::FLASK, format!("{rate:.1} a day"))).bold().color(RESEARCH)).on_hover_ui(|ui| {
                    ui.set_width(180.0 * s);
                    ui.label(eyebrow("Research points a day"));
                    tip_row(ui, "Capital", &format!("{r_base:+.1}"), TEXT_BODY);
                    tip_row(ui, "Universities", &format!("{:+.1}", r_uni.max(0.0) + 0.0), TEXT_BODY);
                    tip_row(ui, "Patronage", &format!("{r_fund:+.1}"), TEXT_BODY);
                });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let on = ResearchFunding::ALL.iter().position(|f| *f == p.tech.funding);
                    if obs {
                        let g = p.tech.funding.gold_per_day();
                        ui.label(RichText::new(format!("Patronage: {g} gold a day")).color(TEXT_DIM));
                        return;
                    }
                    let labels: Vec<String> = ResearchFunding::ALL
                        .iter()
                        .map(|f| if *f == ResearchFunding::None { "None".to_string() } else { format!("{}", f.gold_per_day()) })
                        .collect();
                    let spot_pat = tech_spot == Spotlight::TechPatronage;
                    let pat_scope = ui.scope(|ui| {
                        let picked = segmented(ui, "patronage", &labels, on, true);
                        let lbl_col = if spot_pat { BRASS_BRIGHT } else { TEXT_BODY };
                        let mut lbl = RichText::new(iconed(icon::COINS, "Patronage, gold a day")).color(lbl_col);
                        if spot_pat {
                            lbl = lbl.bold();
                        }
                        ui.label(lbl).on_hover_ui(|ui| {
                            ui.set_width(230.0 * s);
                            ui.label(RichText::new("Turn spare gold into research. Stops by itself when the treasury is empty.").color(TEXT_BODY));
                            for f in ResearchFunding::ALL.into_iter().skip(1) {
                                tip_row(ui, &format!("{} gold a day", f.gold_per_day()), &format!("{:+.1} research", f.bonus_rp_per_day()), RESEARCH);
                            }
                        });
                        picked
                    });
                    if spot_pat {
                        self.paint_spotlight_rect(ui.painter(), pat_scope.response.rect.expand2(egui::vec2(5.0, 2.0)), 6.0);
                    }
                    if let Some(k) = pat_scope.inner {
                        pick_funding = Some(ResearchFunding::ALL[k]);
                    }
                });
            });
            ui.add_space(8.0);

            // The tree: tiers down the left edge, one column per branch.
            let foot_h = (24.0 + 72.0) * s + 36.0; // branch heads and the detail card
            let tree_h = (max_h - (ui.cursor().top() - top) - foot_h).max(180.0);
            let mut hovered: Option<TechId> = None;
            let gutter = 22.0 * s;
            let gap = egui::vec2(10.0, 9.0 * s);
            let col_w = (w - gutter - gap.x * 6.0) / 6.0;
            let head_h = 24.0 * s;
            let card_h = 47.0 * s;
            let (head, _) = ui.allocate_exact_size(egui::vec2(w, head_h), egui::Sense::hover());
            let col_x = |b: usize| head.left() + gutter + gap.x + b as f32 * (col_w + gap.x);
            for (b, branch) in TechBranch::ALL.into_iter().enumerate() {
                let known = TechId::by_branch(branch).iter().filter(|t| p.tech.has(**t)).count();
                let y = head.center().y;
                ui.painter().text(Pos2::new(col_x(b) + 8.0 * s, y), Align2::CENTER_CENTER, branch_glyph(branch), font_icon(14.0 * s), BRASS);
                ui.painter().text(Pos2::new(col_x(b) + 20.0 * s, y), Align2::LEFT_CENTER, branch_name(branch), font_bold(12.0 * s), TEXT_HEAD);
                ui.painter().text(Pos2::new(col_x(b) + col_w - 2.0, y), Align2::RIGHT_CENTER, format!("{known}/6"), font(9.6 * s), TEXT_DIM);
            }
            egui::ScrollArea::vertical().id_source("tech_tree").max_height(tree_h).auto_shrink([false, true]).show(ui, |ui| {
                let capstone_h = 44.0 * s;
                let total_h = 6.0 * card_h + 5.0 * gap.y + 2.0 * gap.y + gap.y * 1.6 + capstone_h + 6.0;
                let (area, _) = ui.allocate_exact_size(egui::vec2(w, total_h), egui::Sense::hover());
                let row_y = |step: usize| area.top() + 3.0 + step as f32 * (card_h + gap.y) + (step / 2) as f32 * gap.y;
                for (t, name) in ["Gunpowder", "Industrial", "Modern"].into_iter().enumerate() {
                    let (a, b) = (row_y(t * 2), row_y(t * 2 + 1) + card_h);
                    let band = Rect::from_min_max(Pos2::new(area.left(), a - gap.y * 0.5), Pos2::new(area.right(), b + gap.y * 0.5));
                    ui.painter().rect_filled(band, 6.0, rgba(255, 244, 220, 6));
                    let g = ui.painter().layout_no_wrap(name.to_string(), font_bold(9.6 * s), BRASS);
                    let at = Pos2::new(area.left() + gutter * 0.5 - g.size().y * 0.5 + 1.0, (a + b + g.size().x) * 0.5);
                    ui.painter().add(egui::epaint::TextShape::new(at, g, BRASS).with_angle(-std::f32::consts::FRAC_PI_2));
                }
                for (b, branch) in TechBranch::ALL.into_iter().enumerate() {
                    for (step, &tech) in TechId::by_branch(branch).iter().enumerate() {
                        let rect = Rect::from_min_size(Pos2::new(col_x(b), row_y(step)), egui::vec2(col_w, card_h));
                        let state = state_of(tech);
                        if step > 0 {
                            let col = if state == TechState::Locked { rgba(222, 208, 178, 40) } else { with_alpha(BRASS, 170) };
                            ui.painter().vline(rect.center().x, row_y(step - 1) + card_h..=rect.top(), Stroke::new(1.6_f32, col));
                        }
                        let can = state == TechState::Ready && !obs;
                        let resp = ui.interact(rect, ui.id().with(("tech", b, step)), if can { egui::Sense::click() } else { egui::Sense::hover() });
                        if resp.contains_pointer() {
                            hovered = Some(tech);
                        }
                        let frac = (p.tech.progress_rp / tech.cost_rp()).clamp(0.0, 1.0);
                        let foot = match state {
                            TechState::Known => "Known".to_string(),
                            TechState::Active => format!("{:.0}%, {}", frac * 100.0, days(eta(tech.cost_rp() - p.tech.progress_rp))),
                            TechState::Ready => format!("{:.0} points, {}", tech.cost_rp(), days(eta(tech.cost_rp()))),
                            TechState::Locked => format!("{:.0} points", tech.cost_rp()),
                        };
                        tech_card(ui, rect, tech, state, frac, &foot, resp.hovered(), hovered == Some(tech));
                        if tech_spot == Spotlight::TechPick && state == TechState::Ready {
                            self.paint_spotlight_rect(ui.painter(), rect, 6.0);
                        }
                        if can && resp.clicked() {
                            pick_tech = Some(tech);
                        }
                    }
                }
                // Endgame Capstone: Nuclear Weapons (full width beneath the 6 branches).
                let cap_tech = TechId::NuclearWeapons;
                let cap_y = row_y(5) + card_h + gap.y * 1.6;
                let cap_rect = Rect::from_min_max(Pos2::new(col_x(0), cap_y), Pos2::new(col_x(5) + col_w, cap_y + capstone_h));
                let cap_state = state_of(cap_tech);
                let cap_can = cap_state == TechState::Ready && !obs;
                let cap_resp = ui.interact(cap_rect, ui.id().with("tech_capstone_nuke"), if cap_can { egui::Sense::click() } else { egui::Sense::hover() });
                if cap_resp.contains_pointer() {
                    hovered = Some(cap_tech);
                }
                let cap_frac = (p.tech.progress_rp / cap_tech.cost_rp()).clamp(0.0, 1.0);
                let cap_foot = match cap_state {
                    TechState::Known => "Completed — Campaign Victory".to_string(),
                    TechState::Active => format!("Nuclear Program active — {:.0}%, {} left (all rivals alerted)", cap_frac * 100.0, days(eta(cap_tech.cost_rp() - p.tech.progress_rp))),
                    TechState::Ready => format!("{:.0} points, {} — Victory Technology (alerts all rivals)", cap_tech.cost_rp(), days(eta(cap_tech.cost_rp()))),
                    TechState::Locked => format!("{:.0} points — Requires {}", cap_tech.cost_rp(), cap_tech.prereq_label().unwrap_or("Modern era")),
                };
                tech_card(ui, cap_rect, cap_tech, cap_state, cap_frac, &cap_foot, cap_resp.hovered(), hovered == Some(cap_tech));
                if cap_can && cap_resp.clicked() {
                    pick_tech = Some(cap_tech);
                }
            });
            ui.add_space(8.0);

            // Foot: the technology under the pointer, or the one being studied.
            let shown = hovered.or(p.tech.active);
            well_frame(egui::Margin::symmetric(12.0, 8.0)).show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.set_height(72.0 * s);
                ui.columns(2, |cols| {
                    let ui = &mut cols[0];
                    if let Some(t) = shown {
                        let state = state_of(t);
                        ui.label(RichText::new(iconed(branch_glyph(t.branch()), t.label())).bold().color(TEXT_HEAD));
                        ui.add(egui::Label::new(RichText::new(t.summary().replace("->", "to")).color(TEXT_BODY)).wrap());
                        let (line, col) = match state {
                            TechState::Known => ("Already known".to_string(), GOOD),
                            TechState::Active => (format!("Being studied, {} left", days(eta(t.cost_rp() - p.tech.progress_rp))), RESEARCH),
                            TechState::Ready if obs => ("Ready to study".to_string(), BRASS),
                            TechState::Ready if p.tech.active.is_some() => ("Click to study this instead".to_string(), BRASS_BRIGHT),
                            TechState::Ready => ("Click to study this".to_string(), BRASS_BRIGHT),
                            TechState::Locked => (format!("Needs {}", t.prereq_label().unwrap_or("an earlier step")), TEXT_DIM),
                        };
                        ui.label(RichText::new(line).small().bold().color(col));
                    } else {
                        ui.label(RichText::new("Nothing is being studied").bold().color(WARN));
                        ui.label(RichText::new("Pick any brass-edged technology to begin.").color(TEXT_BODY));
                    }
                    let ui = &mut cols[1];
                    let road = eff.army_speed_km_per_day * eff.road_profile.road_mult;
                    let rail = eff.road_profile.can_use_rail.then(|| eff.army_speed_km_per_day * eff.road_profile.rail_mult);
                    let march = format!("{:.0} km a day off road, {road:.0} by road", eff.army_speed_km_per_day);
                    let march = rail.map_or(march.clone(), |r| format!("{march}, {r:.0} by rail"));
                    stat_grid(
                        ui,
                        3,
                        &[
                            (
                                "Order delay",
                                format!("{:.1} days", eff.order_cooldown_days),
                                TEXT_HEAD,
                                format!("Couriers need this long between orders to a unit. Scouts: {:.1} days.", eff.scout_order_cooldown_days),
                            ),
                            ("March by road", format!("{road:.0} km a day"), TEXT_HEAD, march),
                            (
                                "Firepower",
                                format!("{:.0}%", eff.army_combat_mult * 100.0),
                                TEXT_HEAD,
                                "Army firepower against the starting level".into(),
                            ),
                            (
                                "Sight",
                                format!("{:.0}%", eff.vision_mult * 100.0),
                                TEXT_HEAD,
                                "How far units and cities see against the starting level".into(),
                            ),
                            ("Fleet speed", format!("{:.0} km a day", eff.fleet_speed_km_per_day), TEXT_HEAD, String::new()),
                            (
                                "Sea trade reach",
                                format!("{} km", group_digits(eff.shipping_max_km as f64)),
                                TEXT_HEAD,
                                "Longest shipping lane your ports can open".into(),
                            ),
                        ],
                    );
                });
            });
        });

        if close {
            self.hud.tech_open = false;
        }
        if pick_realm.is_some() {
            self.hud.observer_tech_pid = pick_realm;
        }
        if obs {
            return;
        }
        if let Some(funding) = pick_funding {
            match self.dispatch_command_as(view_pid, CommandAction::SetResearchFunding { funding }) {
                Ok(ack) => self.set_toast(ack.message, true),
                Err(e) => self.set_toast(e, false),
            }
        }
        if let Some(tech) = pick_tech {
            let r = self.dispatch_command_as(view_pid, CommandAction::SetActiveTech { tech }).map(|ack| ack.message);
            self.log_action("research_tech", None, &r);
            match r {
                Ok(m) => self.set_toast(m, true),
                Err(e) => self.set_toast(e, false),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn durations_read_as_words() {
        assert_eq!(days(0.4), "1 day");
        assert_eq!(days(12.2), "13 days");
        assert_eq!(days(f32::INFINITY), "a very long time");
    }
}
