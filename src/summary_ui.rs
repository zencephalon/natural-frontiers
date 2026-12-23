//! End-of-campaign summary: standings and honors, an interactive timeline,
//! tables for war, economy and progress, and the chronicle.

use eframe::egui::{self, Align2, Color32, Pos2, Rect, RichText, Stroke, Vec2};
use natural_frontiers::campaign::{Campaign, THEATERS};
use natural_frontiers::continuum::Era;
use natural_frontiers::summary::{
    compute_awards, compute_polity_score, format_duration, CampaignOutcome, HistorySample, MilestoneKind, PolityScore, TimelineMilestone,
};
use natural_frontiers::tech::TechId;

use crate::theme::*;

fn c32(c: [f32; 3], a: f32) -> Color32 {
    Color32::from_rgba_unmultiplied(
        (c[0].clamp(0.0, 1.0) * 255.0) as u8,
        (c[1].clamp(0.0, 1.0) * 255.0) as u8,
        (c[2].clamp(0.0, 1.0) * 255.0) as u8,
        (a.clamp(0.0, 1.0) * 255.0) as u8,
    )
}

fn lighten(c: [f32; 3], t: f32) -> [f32; 3] {
    [c[0] + (1.0 - c[0]) * t, c[1] + (1.0 - c[1]) * t, c[2] + (1.0 - c[2]) * t]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SummaryTab {
    Overview,
    Timeline,
    Military,
    Economy,
    Technology,
    Chronicle,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimelineMetric {
    TerritoryShare,
    Score,
    Land,
    Sea,
    Income,
    Military,
    Sites,
}

impl TimelineMetric {
    const ALL: [Self; 7] = [Self::TerritoryShare, Self::Score, Self::Land, Self::Sea, Self::Income, Self::Military, Self::Sites];

    fn label(self) -> &'static str {
        match self {
            Self::TerritoryShare => "Territory",
            Self::Score => "Points",
            Self::Land => "Land",
            Self::Sea => "Sea",
            Self::Income => "Income",
            Self::Military => "Forces",
            Self::Sites => "Cities",
        }
    }

    fn value(self, s: &HistorySample, pid: usize) -> f32 {
        let Some(p) = s.polities.get(pid) else { return 0.0 };
        match self {
            Self::TerritoryShare => p.land_mass + 0.30 * p.sea_mass,
            Self::Score => p.score as f32,
            Self::Land => p.land_mass,
            Self::Sea => p.sea_mass,
            Self::Income => p.income,
            Self::Military => p.soldiers_k + p.fleets as f32 * 4.0,
            Self::Sites => (p.cities + p.ports) as f32,
        }
    }

    fn fmt_val(self, v: f32) -> String {
        match self {
            Self::TerritoryShare => format!("{v:.1}%"),
            Self::Score => fmt_int(v.round() as u32),
            Self::Land | Self::Sea => format!("{v:.0}k"),
            Self::Income => format!("{v:.1} gold a day"),
            Self::Military => format!("{v:.1}k"),
            Self::Sites => format!("{v:.0}"),
        }
    }

    fn fmt_axis(self, v: f32) -> String {
        match self {
            Self::TerritoryShare => format!("{v:.0}%"),
            Self::Score => fmt_int(v.round() as u32),
            Self::Land | Self::Sea => {
                if v >= 1000.0 {
                    format!("{:.1}M", v / 1000.0)
                } else {
                    format!("{v:.0}k")
                }
            }
            Self::Income => format!("{v:.0}"),
            Self::Military => format!("{v:.0}k"),
            Self::Sites => format!("{v:.0}"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChronicleFilter {
    AllMilestones,
    Conquests,
    Epochs,
    Diplomacy,
    EventLog,
}

impl ChronicleFilter {
    const ALL: [Self; 5] = [Self::AllMilestones, Self::Conquests, Self::Epochs, Self::Diplomacy, Self::EventLog];

    fn label(self) -> &'static str {
        match self {
            Self::AllMilestones => "Turning points",
            Self::Conquests => "Conquests",
            Self::Epochs => "Eras",
            Self::Diplomacy => "Diplomacy",
            Self::EventLog => "Everything",
        }
    }

    fn matches(self, k: MilestoneKind) -> bool {
        match self {
            Self::AllMilestones => true,
            Self::Conquests => {
                matches!(k, MilestoneKind::Elimination | MilestoneKind::CapitalFall | MilestoneKind::Revolt | MilestoneKind::Supremacy)
            }
            Self::Epochs => matches!(k, MilestoneKind::EpochAdvance),
            Self::Diplomacy => matches!(k, MilestoneKind::WarDeclared | MilestoneKind::AllianceFormed | MilestoneKind::CoalitionFormed),
            Self::EventLog => false,
        }
    }
}

/// Persistent UI state for the Campaign Summary modal.
pub struct SummaryUiState {
    pub open: bool,
    pub auto_opened_for_game_over: bool,
    pub tab: SummaryTab,
    pub metric: TimelineMetric,
    pub focused_polity: Option<usize>,
    pub chronicle_filter: ChronicleFilter,
    pub next_theater: &'static str,
}

impl Default for SummaryUiState {
    fn default() -> Self {
        Self {
            open: false,
            auto_opened_for_game_over: false,
            tab: SummaryTab::Overview,
            metric: TimelineMetric::TerritoryShare,
            focused_polity: None,
            chronicle_filter: ChronicleFilter::AllMilestones,
            next_theater: THEATERS[0],
        }
    }
}

impl SummaryUiState {
    pub fn reset_for_campaign(&mut self, theater: &str) {
        self.open = false;
        self.auto_opened_for_game_over = false;
        self.tab = SummaryTab::Overview;
        self.metric = TimelineMetric::TerritoryShare;
        self.focused_polity = None;
        self.chronicle_filter = ChronicleFilter::AllMilestones;
        self.next_theater = THEATERS.iter().copied().find(|t| *t == theater).unwrap_or(THEATERS[0]);
    }
}

/// Actions emitted by the Summary modal back to `App`.
pub enum SummaryAction {
    ReturnToMap,
    SaveArchive,
    StartNewCampaign(&'static str),
}

fn fmt_int(n: u32) -> String {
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

/// Heraldic color of a realm, softened for text.
fn realm_col(c: &Campaign, pid: usize, light: f32) -> Color32 {
    c.polities.get(pid).map_or(BRASS, |p| c32(lighten(p.color, light), 1.0))
}

/// Render the end-of-campaign summary over the dimmed globe.
pub fn show_campaign_summary(
    ctx: &egui::Context,
    campaign: &Campaign,
    theater: &str,
    state: &mut SummaryUiState,
    font_scale: f32,
) -> Option<SummaryAction> {
    if !state.open {
        return None;
    }
    let outcome = campaign.resolved_outcome().unwrap_or(CampaignOutcome::Resigned);
    let screen = ctx.screen_rect();
    let s = font_scale.clamp(0.8, 1.8);
    let mut action: Option<SummaryAction> = None;

    egui::Area::new(egui::Id::new("campaign_summary_scrim")).fixed_pos(screen.min).order(egui::Order::Middle).show(ctx, |ui| {
        let (rect, _) = ui.allocate_exact_size(screen.size(), egui::Sense::click());
        ui.painter().rect_filled(rect, 0.0, rgba(5, 8, 14, 165));
    });

    // The frame adds 16 px of margin on each side.
    let modal_w = (1000.0 * s.max(1.0)).min(screen.width() - 72.0);
    let modal_h = (700.0 * s.max(1.0)).min(screen.height() - 72.0);

    let scores: Vec<PolityScore> = (0..campaign.polities.len()).map(|i| compute_polity_score(campaign, i)).collect();
    let mut ranked: Vec<usize> = (0..campaign.polities.len()).collect();
    ranked.sort_by(|&a, &b| {
        campaign.polities[b].alive.cmp(&campaign.polities[a].alive).then_with(|| scores[b].total.cmp(&scores[a].total)).then_with(|| a.cmp(&b))
    });

    let observer = campaign.is_observer();
    let hero = if observer { ranked.first().copied().unwrap_or(0) } else { campaign.polities.iter().position(|p| p.is_player).unwrap_or(0) };
    let rank = ranked.iter().position(|&i| i == hero).map_or(1, |r| r + 1);
    let points = scores.get(hero).map_or(0, |x| x.total);
    let (title, title_col) = match outcome {
        CampaignOutcome::Victory => ("Victory", BRASS_BRIGHT),
        CampaignOutcome::Defeat => ("Defeat", BAD),
        CampaignOutcome::Resigned => ("The campaign ends", TEXT_HEAD),
    };

    egui::Area::new(egui::Id::new("campaign_summary_modal")).anchor(Align2::CENTER_CENTER, [0.0, 0.0]).order(egui::Order::Foreground).show(
        ctx,
        |ui| {
            modal_frame().stroke(Stroke::new(1.0_f32, BRASS)).show(ui, |ui| {
                ui.set_width(modal_w);
                ui.set_min_height(modal_h);
                ui.set_max_height(modal_h);

                // Crest, outcome and what happened; the score sits opposite.
                let (head, _) = ui.allocate_exact_size(egui::vec2(modal_w, 54.0 * s), egui::Sense::hover());
                let p = ui.painter().clone();
                paint_crest(&p, Pos2::new(head.left() + 22.0 * s, head.center().y), 20.0 * s, realm_col(campaign, hero, 0.0), BRASS_BRIGHT);
                let standing = format!("{}, {} of {}", campaign.polity_name(hero), ordinal(rank), campaign.polities.len().max(1));
                let right = head.right() - 2.0;
                let a = p.text(
                    Pos2::new(right, head.top() + 16.0 * s),
                    Align2::RIGHT_CENTER,
                    format!("{} points", fmt_int(points)),
                    font_bold(18.0 * s),
                    BRASS_BRIGHT,
                );
                let b = p.text(Pos2::new(right, head.top() + 38.0 * s), Align2::RIGHT_CENTER, standing, font(12.0 * s), TEXT_DIM);
                let x = head.left() + 50.0 * s;
                let room = a.left().min(b.left()) - 16.0 - x;
                let t = p.text(Pos2::new(x, head.top() + 15.0 * s), Align2::LEFT_CENTER, title, font_display(25.0 * s), title_col);
                let era = campaign.start_era.unwrap_or(campaign.era);
                let eras = if era == campaign.era {
                    format!("{} era", era.short_label())
                } else {
                    format!("{} to {}", era.short_label(), campaign.era.short_label())
                };
                let when = format!("{theater}, {eras}, {}", format_duration(campaign.sim_days));
                let when = fit_text(ui, &when, font(12.0 * s), (x + room - t.right() - 12.0).max(0.0));
                p.text(Pos2::new(t.right() + 12.0, head.top() + 18.0 * s), Align2::LEFT_CENTER, when, font(12.0 * s), BRASS);
                let story = fit_text(ui, campaign.game_over.as_deref().unwrap_or(""), font(13.0 * s), room);
                p.text(Pos2::new(x, head.top() + 39.0 * s), Align2::LEFT_CENTER, story, font(13.0 * s), TEXT_BODY);
                ui.add_space(8.0);

                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 2.0;
                    for (which, glyph, label) in [
                        (SummaryTab::Overview, icon::TROPHY, "Standings"),
                        (SummaryTab::Timeline, icon::CHART_LINE_UP, "Timeline"),
                        (SummaryTab::Military, icon::SWORD, "War"),
                        (SummaryTab::Economy, icon::COINS, "Economy"),
                        (SummaryTab::Technology, icon::FLASK, "Progress"),
                        (SummaryTab::Chronicle, icon::SCROLL, "Chronicle"),
                    ] {
                        if tab(ui, glyph, label, state.tab == which) {
                            state.tab = which;
                        }
                    }
                });
                ui.add_space(-ui.spacing().item_spacing.y);
                rule(ui);
                ui.add_space(8.0);

                let foot_h = 34.0 * s + 14.0;
                let body_h = (ui.max_rect().bottom() - ui.cursor().top() - foot_h).max(160.0);
                egui::ScrollArea::vertical()
                    .id_source(("campaign_summary_body", state.tab as u8))
                    .min_scrolled_height(body_h)
                    .max_height(body_h)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width() - 4.0);
                        match state.tab {
                            SummaryTab::Overview => render_overview(ui, campaign, &ranked, &scores),
                            SummaryTab::Timeline => render_timeline(ui, campaign, state, &ranked, body_h),
                            SummaryTab::Military => render_military(ui, campaign, &ranked),
                            SummaryTab::Economy => render_economy(ui, campaign, &ranked),
                            SummaryTab::Technology => render_technology(ui, campaign, &ranked),
                            SummaryTab::Chronicle => render_chronicle(ui, campaign, state),
                        }
                    });
                ui.add_space(4.0);
                rule(ui);
                ui.add_space(4.0);

                toolbar(ui, |ui| {
                    if action_button(ui, true, icon::GLOBE_HEMISPHERE_WEST, "Return to the map", "", TEXT_HEAD)
                        .on_hover_text("Look over the final map. A button at the top brings this back.")
                        .clicked()
                    {
                        action = Some(SummaryAction::ReturnToMap);
                    }
                    if action_button(ui, true, icon::FLOPPY_DISK, "Save", "", TEXT_BODY)
                        .on_hover_text("Keep this campaign and its timeline with your saves")
                        .clicked()
                    {
                        action = Some(SummaryAction::SaveArchive);
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.spacing_mut().interact_size.y = 28.0 * s;
                        let label = if observer { "Watch another" } else { "Play again" };
                        if ui.add(primary_button(label).min_size(egui::vec2(120.0 * s, 28.0 * s))).clicked() {
                            action = Some(SummaryAction::StartNewCampaign(state.next_theater));
                        }
                        egui::ComboBox::from_id_source("summary_next_theater").selected_text(state.next_theater).width(136.0 * s).show_ui(ui, |ui| {
                            for &t in &THEATERS {
                                ui.selectable_value(&mut state.next_theater, t, t);
                            }
                        });
                    });
                });
            });
        },
    );

    action
}

fn ordinal(n: usize) -> String {
    let suffix = match (n % 10, n % 100) {
        (1, k) if k != 11 => "st",
        (2, k) if k != 12 => "nd",
        (3, k) if k != 13 => "rd",
        _ => "th",
    };
    format!("{n}{suffix}")
}

// ---- Tables -------------------------------------------------------------------

/// One figure in a ranking table. The best in its column carries a star.
struct Cell {
    text: String,
    col: Color32,
    best: bool,
}

fn cell(text: impl Into<String>) -> Cell {
    Cell { text: text.into(), col: TEXT_BODY, best: false }
}

impl Cell {
    fn tint(mut self, col: Color32) -> Self {
        self.col = col;
        self
    }
    fn best(mut self, best: bool) -> Self {
        self.best = best;
        self
    }
}

/// Zero reads as a quiet dash, so real figures stand out.
fn count(n: u32) -> Cell {
    if n == 0 {
        cell("–").tint(TEXT_DIM)
    } else {
        cell(fmt_int(n))
    }
}

fn gold(v: f32) -> Cell {
    count(v.round().max(0.0) as u32)
}

/// `(figure, how many of them were lost)`.
fn with_losses(n: u32, lost: u32) -> Cell {
    if lost == 0 {
        count(n)
    } else {
        cell(format!("{n} (−{lost})"))
    }
}

/// Ranking table: place, realm, then one right-aligned figure per column.
/// `heads` is `(caption, tooltip, relative width)`.
fn ranking(ui: &mut egui::Ui, c: &Campaign, ranked: &[usize], heads: &[(&str, &str, f32)], row: impl Fn(usize) -> Vec<Cell>) {
    let s = scale_of(ui);
    let mut w = vec![0.4, 2.1];
    w.extend(heads.iter().map(|h| h.2));
    let mut caps = vec![("", true, ""), ("Realm", false, "")];
    caps.extend(heads.iter().map(|h| (h.0, true, h.1)));
    table_head(ui, &w, &caps);
    for (k, &pid) in ranked.iter().enumerate() {
        let p = &c.polities[pid];
        let r = table_row(ui, 29.0 * s, k);
        if p.is_player && !c.is_observer() {
            ui.painter().rect(r, 4.0, with_alpha(BRASS, 18), Stroke::new(1.0_f32, BRASS_DIM));
        }
        let cols = columns(r, &w);
        cell_text(ui, cols[0], &(k + 1).to_string(), font(11.5 * s), if k == 0 { GOLD } else { TEXT_DIM }, true);
        let crest = Pos2::new(cols[1].left() + 7.0 * s, r.center().y);
        paint_crest(
            ui.painter(),
            crest,
            6.5 * s,
            c32(p.color, if p.alive { 1.0 } else { 0.35 }),
            with_alpha(TEXT_HEAD, if p.alive { 190 } else { 60 }),
        );
        let name_r = Rect::from_min_max(Pos2::new(cols[1].left() + 19.0 * s, r.top()), cols[1].max);
        // A fallen realm carries as much of its obituary as the column allows.
        let mut names = vec![p.name.clone()];
        if !p.alive {
            names.insert(0, format!("{} (fallen)", p.name));
            if let Some(d) = p.stats.eliminated_day {
                names.insert(0, format!("{} (fell day {d:.0})", p.name));
            }
        }
        let bold = font_bold(12.0 * s);
        let name = names.iter().find(|n| fit_text(ui, n, bold.clone(), name_r.width()) == **n).unwrap_or(&p.name);
        cell_text(ui, name_r, name, bold, if p.alive { TEXT_HEAD } else { TEXT_DIM }, false);
        for (r, x) in cols[2..].iter().zip(row(pid)) {
            let f = if x.best { font_bold(11.5 * s) } else { font(11.5 * s) };
            let col = if x.best { BRASS_BRIGHT } else { x.col };
            let text = fit_text(ui, &x.text, f.clone(), r.width());
            let t = ui.painter().text(r.right_center(), Align2::RIGHT_CENTER, text, f, col);
            if x.best && t.left() - 13.0 * s > r.left() - 8.0 {
                ui.painter().text(Pos2::new(t.left() - 8.0 * s, r.center().y), Align2::CENTER_CENTER, icon::STAR, font_icon(8.0 * s), BRASS);
            }
        }
    }
}

/// Largest value in a column, unless nobody stands out.
fn leader(vals: impl Iterator<Item = f32>, floor: f32) -> f32 {
    let v: Vec<f32> = vals.collect();
    let max = v.iter().copied().fold(0.0, f32::max);
    if max < floor || (v.len() > 1 && v.iter().all(|x| (x - max).abs() < 1e-2)) {
        f32::INFINITY
    } else {
        max - 1e-2
    }
}

// ---- Standings ----------------------------------------------------------------

fn render_overview(ui: &mut egui::Ui, c: &Campaign, ranked: &[usize], scores: &[PolityScore]) {
    let s = scale_of(ui);
    let lead = |f: fn(&PolityScore) -> u32| leader(scores.iter().map(|x| f(x) as f32), 1.0);
    let (mil, eco, ter, tec) = (lead(|x| x.military), lead(|x| x.economy), lead(|x| x.territory), lead(|x| x.technology));
    let score = |v: u32, top: f32| count(v).best(v as f32 >= top);

    let full_w = ui.available_width();
    ranking(
        ui,
        c,
        ranked,
        &[
            ("War", "Points for enemy losses, captured cities and forces", 1.0),
            ("Economy", "Points for gold, buildings and roads", 1.0),
            ("Territory", "Points for land, sea and cities", 1.0),
            ("Progress", "Points for technologies and eras", 1.0),
            ("Total", "", 1.0),
        ],
        |pid| {
            let x = scores[pid];
            vec![
                score(x.military, mil),
                score(x.economy, eco),
                score(x.territory, ter),
                score(x.technology, tec),
                cell(fmt_int(x.total)).tint(TEXT_HEAD),
            ]
        },
    );

    let awards = compute_awards(c);
    if awards.is_empty() {
        return;
    }
    ui.add_space(14.0);
    ui.label(eyebrow("Honors"));
    ui.add_space(4.0);
    let gap = 8.0;
    let card_w = (full_w - gap * 2.0) / 3.0;
    ui.spacing_mut().item_spacing = egui::vec2(gap, gap);
    for row in awards.chunks(3) {
        ui.horizontal(|ui| {
            for aw in row {
                let (r, _) = ui.allocate_exact_size(egui::vec2(card_w, 58.0 * s), egui::Sense::hover());
                let p = ui.painter().clone();
                p.rect(r, 6.0, WELL_BG, Stroke::new(1.0_f32, EDGE_DIM));
                let glyph = match aw.title {
                    "Greatest Empire" => icon::CROWN,
                    "Mistress of the Seas" => icon::ANCHOR,
                    "Scourge of Armies" => icon::SKULL,
                    "Master of Commerce" => icon::COINS,
                    "Iron Conqueror" => icon::CASTLE_TURRET,
                    _ => icon::GRADUATION_CAP,
                };
                p.text(Pos2::new(r.left() + 24.0 * s, r.center().y), Align2::CENTER_CENTER, glyph, font_icon(22.0 * s), BRASS);
                let x = r.left() + 46.0 * s;
                let room = r.right() - 10.0 - x;
                let title = fit_text(ui, aw.title, font_bold(12.0 * s), room);
                p.text(Pos2::new(x, r.top() + 14.0 * s), Align2::LEFT_CENTER, title, font_bold(12.0 * s), TEXT_HEAD);
                let winner = p.text(
                    Pos2::new(x, r.top() + 29.5 * s),
                    Align2::LEFT_CENTER,
                    &c.polities[aw.polity].name,
                    font_bold(12.0 * s),
                    realm_col(c, aw.polity, 0.3),
                );
                let value = fit_text(ui, &aw.value_text, font(12.0 * s), r.right() - 10.0 - winner.right() - 7.0);
                p.text(Pos2::new(winner.right() + 7.0, r.top() + 29.5 * s), Align2::LEFT_CENTER, value, font(12.0 * s), TEXT_BODY);
                p.text(
                    Pos2::new(x, r.top() + 45.0 * s),
                    Align2::LEFT_CENTER,
                    fit_text(ui, aw.subtitle, font(10.0 * s), room),
                    font(10.0 * s),
                    TEXT_DIM,
                );
            }
        });
    }
}

// ---- Timeline -----------------------------------------------------------------

fn render_timeline(ui: &mut egui::Ui, c: &Campaign, state: &mut SummaryUiState, ranked: &[usize], body_h: f32) {
    let font_scale = scale_of(ui);
    let labels = TimelineMetric::ALL.map(|m| m.label().to_string());
    let on = TimelineMetric::ALL.iter().position(|m| *m == state.metric);
    if let Some(i) = segmented_wide(ui, "timeline_metric", &labels, on) {
        state.metric = TimelineMetric::ALL[i];
    }
    ui.add_space(4.0);

    // Ensure at least 2 points if the campaign ended on Day 0 or loaded from a legacy save.
    let mut samples = c.history.samples.clone();
    if samples.is_empty() {
        samples.push(natural_frontiers::summary::build_history_sample(c));
    }
    if samples.len() == 1 {
        let mut s2 = samples[0].clone();
        s2.day = (s2.day + 1.0).max(1.0);
        samples.push(s2);
    }

    // The chart takes whatever the metric row above and the two legends below leave.
    let plot_h = (body_h - 98.0 * font_scale).max(170.0);

    well_frame(egui::Margin::symmetric(10.0, 6.0)).show(ui, |ui| {
        let (outer, resp) = ui.allocate_exact_size(egui::vec2(ui.available_width(), plot_h), egui::Sense::hover());
        let painter = ui.painter_at(outer);

        let pad_l = (52.0 * font_scale.max(1.0)).min(84.0);
        let pad_r = 16.0;
        let pad_t = (24.0 * font_scale.max(1.0)).min(36.0); // room for milestone pips
        let pad_b = (26.0 * font_scale.max(1.0)).min(38.0); // room for day ticks
        let chart =
            Rect::from_min_max(Pos2::new(outer.left() + pad_l, outer.top() + pad_t), Pos2::new(outer.right() - pad_r, outer.bottom() - pad_b));

        let min_day = samples.first().map_or(0.0, |s| s.day);
        let max_day = samples.last().map_or(1.0, |s| s.day).max(min_day + 1.0);
        let day_to_x = |d: f32| -> f32 {
            let t = ((d - min_day) / (max_day - min_day)).clamp(0.0, 1.0);
            chart.left() + t * chart.width()
        };

        let n_pol = c.polities.len();
        let metric = state.metric;

        if metric == TimelineMetric::TerritoryShare {
            // Stacked shares. Order polities by final rank (bottom = rank #1 so the winner builds a solid foundation).
            let stack_order: Vec<usize> = ranked.to_vec();
            let ns = samples.len();
            let mut cum = vec![vec![0.0f32; ns]; n_pol + 1];

            for si in 0..ns {
                let s = &samples[si];
                let sum: f32 = (0..n_pol).map(|p| metric.value(s, p).max(0.0)).sum();
                let denom = if sum > 1e-4 { sum } else { 1.0 };
                let mut acc = 0.0f32;
                for (layer, &pid) in stack_order.iter().enumerate() {
                    cum[layer][si] = acc;
                    let frac = if sum > 1e-4 {
                        metric.value(s, pid).max(0.0) / denom
                    } else if layer == 0 {
                        1.0
                    } else {
                        0.0
                    };
                    acc = (acc + frac).min(1.0);
                    cum[layer + 1][si] = acc;
                }
            }

            // Draw each stacked ribbon as a single triangle-strip Mesh + crisp top contour.
            for (layer, &pid) in stack_order.iter().enumerate() {
                let pcol = c.polities[pid].color;
                let focused = state.focused_polity;
                let alpha = match focused {
                    Some(f) if f == pid => 0.94,
                    Some(_) => 0.28,
                    None => 0.80,
                };
                let fill = c32(pcol, alpha);
                let mut mesh = egui::Mesh::default();
                let mut top_pts = Vec::with_capacity(ns);
                for si in 0..ns {
                    let x = day_to_x(samples[si].day);
                    let y_bot = chart.bottom() - cum[layer][si] * chart.height();
                    let y_top = chart.bottom() - cum[layer + 1][si] * chart.height();
                    top_pts.push(Pos2::new(x, y_top));
                    let idx = mesh.vertices.len() as u32;
                    mesh.colored_vertex(Pos2::new(x, y_bot), fill);
                    mesh.colored_vertex(Pos2::new(x, y_top), fill);
                    if si > 0 {
                        mesh.add_triangle(idx - 2, idx, idx - 1);
                        mesh.add_triangle(idx, idx + 1, idx - 1);
                    }
                }
                painter.add(egui::Shape::mesh(mesh));
                let stroke_col = c32(lighten(pcol, 0.35), if focused == Some(pid) { 0.95 } else { 0.42 });
                painter.add(egui::Shape::line(top_pts, Stroke::new(1.0_f32, stroke_col)));
            }

            // Horizontal % gridlines drawn lightly over the ribbons.
            for pct in [0, 25, 50, 75, 100] {
                let y = chart.bottom() - (pct as f32 / 100.0) * chart.height();
                painter.line_segment([Pos2::new(chart.left(), y), Pos2::new(chart.right(), y)], Stroke::new(0.8_f32, rgba(255, 244, 220, 30)));
                painter.text(Pos2::new(chart.left() - 6.0, y), Align2::RIGHT_CENTER, format!("{pct}%"), font(10.0 * font_scale), TEXT_DIM);
            }
        } else {
            // Multi-series line chart with horizontal gridlines.
            let mut y_max = 1.0f32;
            for s in &samples {
                for pid in 0..n_pol {
                    y_max = y_max.max(metric.value(s, pid));
                }
            }
            let nice_max = nice_ceil(y_max);
            let val_to_y = |v: f32| -> f32 {
                let t = (v / nice_max).clamp(0.0, 1.0);
                chart.bottom() - t * chart.height()
            };

            for step in 0..=4 {
                let frac = step as f32 / 4.0;
                let y = chart.bottom() - frac * chart.height();
                painter.line_segment([Pos2::new(chart.left(), y), Pos2::new(chart.right(), y)], Stroke::new(0.8_f32, EDGE_DIM));
                painter.text(
                    Pos2::new(chart.left() - 6.0, y),
                    Align2::RIGHT_CENTER,
                    metric.fmt_axis(nice_max * frac),
                    font(10.0 * font_scale),
                    TEXT_DIM,
                );
            }

            // Draw polities (draw focused / player last so it sits cleanly on top).
            let mut draw_order: Vec<usize> = ranked.iter().rev().copied().collect();
            if let Some(f) = state.focused_polity {
                if let Some(pos) = draw_order.iter().position(|&x| x == f) {
                    let p = draw_order.remove(pos);
                    draw_order.push(p);
                }
            }

            let default_highlight = if c.is_observer() { ranked.first().copied() } else { c.polities.iter().position(|p| p.is_player) };
            for &pid in &draw_order {
                let pcol = c.polities[pid].color;
                let is_focus = state.focused_polity == Some(pid);
                let is_spotlight = default_highlight == Some(pid);
                let dimmed = state.focused_polity.is_some() && !is_focus;
                let line_alpha = if dimmed { 0.25 } else { 0.96 };
                let width = if is_focus {
                    2.8
                } else if is_spotlight {
                    2.4
                } else {
                    1.8_f32
                };
                let line_col = c32(lighten(pcol, if is_focus { 0.25 } else { 0.12 }), line_alpha);

                let pts: Vec<Pos2> = samples.iter().map(|s| Pos2::new(day_to_x(s.day), val_to_y(metric.value(s, pid)))).collect();

                // Soft under-fill for the focused or spotlight series.
                if is_focus || (state.focused_polity.is_none() && is_spotlight) {
                    let fill_col = c32(pcol, 0.14);
                    let mut mesh = egui::Mesh::default();
                    for (i, &pt) in pts.iter().enumerate() {
                        let idx = mesh.vertices.len() as u32;
                        mesh.colored_vertex(Pos2::new(pt.x, chart.bottom()), fill_col);
                        mesh.colored_vertex(pt, fill_col);
                        if i > 0 {
                            mesh.add_triangle(idx - 2, idx, idx - 1);
                            mesh.add_triangle(idx, idx + 1, idx - 1);
                        }
                    }
                    painter.add(egui::Shape::mesh(mesh));
                }

                painter.add(egui::Shape::line(pts.clone(), Stroke::new(width, line_col)));
                if let Some(&last_pt) = pts.last() {
                    painter.circle_filled(last_pt, if is_focus { 3.8 } else { 2.8 }, line_col);
                }
            }
        }

        // Day ticks, never closer than a day apart.
        let x_ticks = ((max_day - min_day).floor() as usize).clamp(1, 5);
        for t in 0..=x_ticks {
            let frac = t as f32 / x_ticks as f32;
            let day = min_day + frac * (max_day - min_day);
            let x = chart.left() + frac * chart.width();
            painter.line_segment([Pos2::new(x, chart.bottom()), Pos2::new(x, chart.bottom() + 4.0)], Stroke::new(1.0_f32, EDGE_DIM));
            let align = if t == 0 {
                Align2::LEFT_TOP
            } else if t == x_ticks {
                Align2::RIGHT_TOP
            } else {
                Align2::CENTER_TOP
            };
            painter.text(Pos2::new(x, chart.bottom() + 6.0), align, format!("Day {day:.0}"), font(10.0 * font_scale), TEXT_DIM);
        }

        // ---- Milestone Rail along top of chart ----
        let rail_y = outer.top() + pad_t * 0.46;
        painter.text(Pos2::new(chart.left() - 6.0, rail_y), Align2::RIGHT_CENTER, "Events", font(10.0 * font_scale), TEXT_DIM);
        // Turning points first; routine wars and pacts only where there is room.
        let weight = |k: MilestoneKind| match k {
            MilestoneKind::WarDeclared | MilestoneKind::AllianceFormed => 1,
            MilestoneKind::Revolt | MilestoneKind::CoalitionFormed => 2,
            _ => 3,
        };
        let mut pins: Vec<&TimelineMilestone> = c.history.milestones.iter().collect();
        pins.sort_by_key(|m| std::cmp::Reverse(weight(m.kind)));
        let mut taken: Vec<f32> = Vec::new();
        for m in pins {
            let x = day_to_x(m.day);
            if taken.iter().any(|t| (t - x).abs() < 13.0 * font_scale) {
                continue;
            }
            taken.push(x);
            let (glyph, col, _) = milestone_look(m.kind);
            let at = Pos2::new(x, rail_y);
            painter.vline(x, (rail_y + 7.0 * font_scale)..=chart.bottom(), Stroke::new(1.0_f32, with_alpha(col, 46)));
            painter.text(at, Align2::CENTER_CENTER, glyph, font_icon(11.0 * font_scale), col);
            let hit = Rect::from_center_size(at, Vec2::splat(14.0 * font_scale));
            ui.interact(hit, ui.id().with(("pin", m.day.to_bits(), m.polity, m.kind as u8)), egui::Sense::hover())
                .on_hover_text(format!("Day {:.0}: {}", m.day, m.label));
        }

        // ---- Crosshair and readout ----
        if let Some(pos) = resp.hover_pos() {
            if chart.expand2(egui::vec2(6.0, 2.0)).contains(pos) {
                let frac = ((pos.x - chart.left()) / chart.width()).clamp(0.0, 1.0);
                let hover_day = min_day + frac * (max_day - min_day);
                let nearest_idx = samples
                    .iter()
                    .enumerate()
                    .min_by(|(_, a), (_, b)| (a.day - hover_day).abs().total_cmp(&(b.day - hover_day).abs()))
                    .map_or(0, |(i, _)| i);
                let sample = &samples[nearest_idx];
                let sx = day_to_x(sample.day);

                painter.line_segment([Pos2::new(sx, chart.top()), Pos2::new(sx, chart.bottom())], Stroke::new(1.1_f32, BRASS_BRIGHT));

                // Compute readout rows sorted descending at `sample`.
                let total_raw: f32 = if metric == TimelineMetric::TerritoryShare {
                    (0..n_pol).map(|p| metric.value(sample, p).max(0.0)).sum::<f32>().max(1e-4)
                } else {
                    1.0
                };
                let mut rows: Vec<(usize, f32)> = (0..n_pol)
                    .map(|pid| {
                        let raw = metric.value(sample, pid);
                        let v = if metric == TimelineMetric::TerritoryShare { 100.0 * raw.max(0.0) / total_raw } else { raw };
                        (pid, v)
                    })
                    .collect();
                rows.sort_by(|a, b| b.1.total_cmp(&a.1));

                let window = ((max_day - min_day) * 0.035).max(3.5);
                let nearby: Vec<&TimelineMilestone> = c.history.milestones.iter().filter(|m| (m.day - sample.day).abs() <= window).take(3).collect();

                egui::show_tooltip_at_pointer(ui.ctx(), ui.layer_id(), egui::Id::new("timeline_hover_tip"), |ui| {
                    ui.set_min_width(185.0 * font_scale);
                    ui.label(RichText::new(format!("{}, day {:.0}", metric.label(), sample.day)).small().bold().color(BRASS_BRIGHT));
                    ui.separator();
                    for (pid, val) in rows {
                        let p = &c.polities[pid];
                        let alive_then = sample.polities.get(pid).is_some_and(|ps| ps.alive);
                        ui.horizontal(|ui| {
                            let (r, _) = ui.allocate_exact_size(egui::vec2(8.0, 8.0), egui::Sense::hover());
                            paint_crest(ui.painter(), r.center(), 5.0, c32(p.color, if alive_then { 1.0 } else { 0.35 }), with_alpha(TEXT_HEAD, 120));
                            ui.label(RichText::new(&p.name).small().color(if alive_then { TEXT_HEAD } else { TEXT_DIM }));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                ui.label(RichText::new(metric.fmt_val(val)).small().bold().color(if alive_then { TEXT_BODY } else { TEXT_DIM }));
                            });
                        });
                    }
                    if !nearby.is_empty() {
                        ui.separator();
                        for m in nearby {
                            ui.label(RichText::new(format!("Day {:.0}: {}", m.day, m.label)).small().color(WARN));
                        }
                    }
                });
            }
        }
    });

    ui.add_space(4.0);
    // Click a realm to single it out.
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(4.0, 4.0);
        for &pid in ranked {
            let p = &c.polities[pid];
            let on = state.focused_polity == Some(pid);
            if realm_key(ui, &p.name, c32(p.color, 1.0), on, state.focused_polity.is_some() && !on).clicked() {
                state.focused_polity = if on { None } else { Some(pid) };
            }
        }
        if state.focused_polity.is_some() && ui.add(option_button("Show all", false)).clicked() {
            state.focused_polity = None;
        }
    });
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(4.0, 2.0);
        for kind in [
            MilestoneKind::EpochAdvance,
            MilestoneKind::CapitalFall,
            MilestoneKind::Elimination,
            MilestoneKind::WarDeclared,
            MilestoneKind::AllianceFormed,
            MilestoneKind::CoalitionFormed,
            MilestoneKind::Revolt,
            MilestoneKind::Supremacy,
        ] {
            let (glyph, col, name) = milestone_look(kind);
            ui.label(RichText::new(glyph).font(font_icon(10.5 * font_scale)).color(col));
            ui.label(RichText::new(name).small().color(TEXT_DIM));
            ui.add_space(8.0);
        }
    });
}

/// Legend entry for one realm: shield and name.
fn realm_key(ui: &mut egui::Ui, name: &str, col: Color32, on: bool, faded: bool) -> egui::Response {
    let s = scale_of(ui);
    let g = ui.painter().layout_no_wrap(
        name.to_owned(),
        font_bold(11.0 * s),
        if on {
            TEXT_HEAD
        } else if faded {
            TEXT_DIM
        } else {
            TEXT_BODY
        },
    );
    let (r, resp) = ui.allocate_exact_size(egui::vec2(g.size().x + 30.0 * s, 22.0 * s), egui::Sense::click());
    let p = ui.painter();
    let fill = if on {
        BRASS_WASH
    } else if resp.hovered() {
        PILL_HOVER
    } else {
        PILL_BG
    };
    p.rect(r, 5.0, fill, Stroke::new(1.0_f32, if on { BRASS } else { EDGE_DIM }));
    paint_crest(
        p,
        Pos2::new(r.left() + 13.0 * s, r.center().y),
        5.5 * s,
        if faded { col.gamma_multiply(0.45) } else { col },
        with_alpha(TEXT_HEAD, 150),
    );
    p.galley(Pos2::new(r.left() + 23.0 * s, r.center().y - g.size().y * 0.5), g, TEXT_BODY);
    resp.on_hover_text(if on { "Show every realm" } else { "Single out this realm" })
}

/// Icon, color and plain name of a turning point.
fn milestone_look(kind: MilestoneKind) -> (&'static str, Color32, &'static str) {
    match kind {
        MilestoneKind::EpochAdvance => (icon::HOURGLASS, BRASS_BRIGHT, "New era"),
        MilestoneKind::CapitalFall => (icon::CASTLE_TURRET, WARN, "Capital taken"),
        MilestoneKind::Elimination => (icon::SKULL, BAD, "Realm fallen"),
        MilestoneKind::WarDeclared => (icon::SWORD, BAD, "War"),
        MilestoneKind::AllianceFormed => (icon::HANDSHAKE, GOOD, "Alliance"),
        MilestoneKind::CoalitionFormed => (icon::SHIELD_CHECKERED, GOOD, "Coalition"),
        MilestoneKind::Revolt => (icon::FIRE, WARN, "Revolt"),
        MilestoneKind::Supremacy => (icon::CROWN, BRASS_BRIGHT, "Supremacy"),
    }
}

fn nice_ceil(v: f32) -> f32 {
    if v <= 0.0 || !v.is_finite() {
        return 1.0;
    }
    let exp = v.log10().floor();
    let base = 10.0_f32.powf(exp);
    let frac = v / base;
    let step = if frac <= 1.0 {
        1.0
    } else if frac <= 2.0 {
        2.0
    } else if frac <= 5.0 {
        5.0
    } else {
        10.0
    };
    step * base
}

// ---- War ----------------------------------------------------------------------

fn thousands(v: f32) -> Cell {
    if v < 0.05 {
        count(0)
    } else if v >= 1000.0 {
        cell(format!("{:.2}M", v / 1000.0))
    } else {
        cell(format!("{v:.1}k"))
    }
}

fn render_military(ui: &mut egui::Ui, c: &Campaign, ranked: &[usize]) {
    let stat = |f: fn(&natural_frontiers::summary::PolityStats) -> f32, floor: f32| leader(c.polities.iter().map(|p| f(&p.stats)), floor);
    let top_kills = stat(|x| x.kills_k, 0.1);
    let top_taken = stat(|x| (x.cities_captured + x.ports_captured) as f32, 1.0);
    let top_peak = stat(|x| x.peak_soldiers_k, 1.0);
    ranking(
        ui,
        c,
        ranked,
        &[
            ("Enemy losses", "Enemy soldiers and sailors killed", 1.2),
            ("Own losses", "Dead from battle, attrition and sunken ships", 1.1),
            ("Ratio", "Enemy losses for each of its own", 0.9),
            ("Armies", "Raised (destroyed)", 1.0),
            ("Fleets", "Launched (sunk)", 1.0),
            ("Scouts", "Scouting parties sent out", 0.8),
            ("Cities taken", "Captured (lost)", 1.2),
            ("Largest army", "Most men under arms at one time", 1.2),
        ],
        |pid| {
            let p = &c.polities[pid];
            let x = &p.stats;
            let taken = x.cities_captured + x.ports_captured;
            let ratio = if p.casualties_k < 0.05 { count(0) } else { cell(format!("{:.2}", x.kills_k / p.casualties_k)) };
            vec![
                thousands(x.kills_k).best(x.kills_k >= top_kills),
                thousands(p.casualties_k),
                ratio,
                with_losses(p.armies_raised(), x.armies_lost),
                with_losses(p.fleets_launched(), x.fleets_lost),
                count(p.scouts_raised()),
                with_losses(taken, x.cities_lost + x.ports_lost).best(taken as f32 >= top_taken),
                thousands(x.peak_soldiers_k).best(x.peak_soldiers_k >= top_peak),
            ]
        },
    );
}

// ---- Economy ------------------------------------------------------------------

fn render_economy(ui: &mut egui::Ui, c: &Campaign, ranked: &[usize]) {
    let stat = |f: fn(&natural_frontiers::summary::PolityStats) -> f32| leader(c.polities.iter().map(|p| f(&p.stats)), 1.0);
    let top_total = stat(|x| x.total_gold_earned());
    let top_sea = stat(|x| x.total_sea_trade_gold);
    let top_road = stat(|x| x.total_land_trade_gold);
    ranking(
        ui,
        c,
        ranked,
        &[
            ("Gold earned", "Everything earned over the campaign", 1.2),
            ("Harvest", "From farmland", 1.0),
            ("Sea trade", "From shipping lanes", 1.0),
            ("Road trade", "From roads and railways", 1.0),
            ("Markets", "From grand markets", 1.0),
            ("Best day", "Highest net income in a single day", 1.0),
            ("Treasury", "Gold in hand at the end", 1.0),
            ("Subsidies", "Sent and received", 1.1),
        ],
        |pid| {
            let p = &c.polities[pid];
            let x = &p.stats;
            let total = x.total_gold_earned();
            let aid = if x.subsidies_sent > 0.5 || x.subsidies_received > 0.5 {
                cell(format!("−{:.0} +{:.0}", x.subsidies_sent, x.subsidies_received))
            } else {
                count(0)
            };
            vec![
                gold(total).best(total >= top_total),
                gold(x.total_harvest_gold),
                gold(x.total_sea_trade_gold).best(x.total_sea_trade_gold >= top_sea),
                gold(x.total_land_trade_gold).best(x.total_land_trade_gold >= top_road),
                gold(x.total_market_gold),
                cell(format!("{:+.1}", x.peak_net_income)).tint(if x.peak_net_income >= 0.0 { GOOD } else { BAD }),
                gold(p.treasury).tint(GOLD),
                aid,
            ]
        },
    );
}

// ---- Progress -----------------------------------------------------------------

fn render_technology(ui: &mut egui::Ui, c: &Campaign, ranked: &[usize]) {
    let top_techs = leader(c.polities.iter().map(|p| p.tech.unlocked.len() as f32), 1.0);
    let top_land = leader(c.polities.iter().map(|p| p.stats.peak_land_mass.max(p.land_mass)), 1.0);
    // The first realm into each era gets the star.
    let first = |era: Era| {
        let days = c.polities.iter().filter_map(|p| p.stats.epoch_days[era.index()]);
        days.filter(|d| *d > 0.0).fold(f32::INFINITY, f32::min)
    };
    let entered = |pid: usize, era: Era| match c.polities[pid].stats.epoch_days[era.index()] {
        Some(d) if d <= 0.0 => cell("Start").tint(TEXT_DIM),
        Some(d) => cell(format!("Day {d:.0}")).best(d <= first(era) + 1e-2),
        None => count(0),
    };
    ranking(
        ui,
        c,
        ranked,
        &[
            ("Techs", "Technologies known", 0.9),
            ("Napoleonic", "When the realm entered the Napoleonic era", 1.2),
            ("Rail", "When the realm entered the Rail era", 1.2),
            ("Modern", "When the realm entered the Modern era", 1.2),
            ("Founded", "New cities founded", 0.9),
            ("Buildings", "City buildings completed", 1.0),
            ("Roads", "Roads and railways completed", 0.8),
            ("Largest extent", "Most land held at one time, in km²", 1.4),
            ("Wars", "Wars declared", 0.7),
            ("Pacts", "Alliances and peace treaties", 0.7),
        ],
        |pid| {
            let p = &c.polities[pid];
            let x = &p.stats;
            let techs = p.tech.unlocked.len();
            let land = x.peak_land_mass.max(p.land_mass);
            vec![
                cell(format!("{techs}/{}", TechId::ALL.len())).best(techs as f32 >= top_techs),
                entered(pid, Era::Napoleonic),
                entered(pid, Era::Rail),
                entered(pid, Era::Modern),
                count(x.cities_founded + x.ports_built),
                count(x.upgrades_built),
                count(x.roads_built),
                cell(format!("{}k", fmt_int(land.round() as u32))).best(land >= top_land),
                count(x.wars_declared),
                count(x.alliances_formed + x.peace_treaties),
            ]
        },
    );
}

// ---- Chronicle ----------------------------------------------------------------

fn render_chronicle(ui: &mut egui::Ui, c: &Campaign, state: &mut SummaryUiState) {
    let s = scale_of(ui);
    let labels = ChronicleFilter::ALL.map(|f| f.label().to_string());
    let on = ChronicleFilter::ALL.iter().position(|f| *f == state.chronicle_filter);
    if let Some(i) = segmented_wide(ui, "chronicle_filter", &labels, on) {
        state.chronicle_filter = ChronicleFilter::ALL[i];
    }
    ui.add_space(6.0);

    let everything = state.chronicle_filter == ChronicleFilter::EventLog;
    let entries: Vec<(f32, Option<usize>, &str, Option<MilestoneKind>)> = if everything {
        c.log.iter().map(|e| (e.day as f32, e.polity, e.text.as_str(), None)).collect()
    } else {
        let shown = c.history.milestones.iter().filter(|m| state.chronicle_filter.matches(m.kind));
        shown.map(|m| (m.day, Some(m.polity), m.label.as_str(), Some(m.kind))).collect()
    };
    if entries.is_empty() {
        ui.label(RichText::new("Nothing of this kind happened.").color(TEXT_DIM));
        return;
    }
    let day_w = 62.0 * s;
    let mut last = None;
    for (k, (day, pid, text, kind)) in entries.into_iter().enumerate() {
        let r = table_row(ui, 25.0 * s, k);
        let cy = r.center().y;
        // Each day is written once, beside its first event.
        let whole = day.floor() as i64;
        if last != Some(whole) {
            last = Some(whole);
            ui.painter().text(Pos2::new(r.left() + day_w, cy), Align2::RIGHT_CENTER, format!("Day {whole}"), font_bold(11.0 * s), BRASS);
        }
        let mut x = r.left() + day_w + 16.0 * s;
        if let Some(kind) = kind {
            let (glyph, col, name) = milestone_look(kind);
            ui.painter().text(Pos2::new(x, cy), Align2::CENTER_CENTER, glyph, font_icon(12.0 * s), col);
            let hit = Rect::from_center_size(Pos2::new(x, cy), Vec2::splat(18.0 * s));
            ui.interact(hit, ui.id().with(("kind", k)), egui::Sense::hover()).on_hover_text(name);
            x += 21.0 * s;
        }
        let col = pid.map_or(TEXT_DIM, |p| realm_col(c, p, 0.0));
        paint_crest(ui.painter(), Pos2::new(x, cy), 5.5 * s, col, with_alpha(TEXT_HEAD, 150));
        let text_r = Rect::from_min_max(Pos2::new(x + 13.0 * s, r.top()), r.max);
        cell_text(ui, text_r, text, font(12.0 * s), TEXT_BODY, false);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn places_read_as_ordinals() {
        let got: Vec<String> = [1, 2, 3, 4, 11, 12, 13, 21, 22].into_iter().map(ordinal).collect();
        assert_eq!(got, ["1st", "2nd", "3rd", "4th", "11th", "12th", "13th", "21st", "22nd"]);
    }

    #[test]
    fn nobody_leads_a_tied_or_empty_column() {
        assert!(leader([3.0, 3.0].into_iter(), 1.0).is_infinite());
        assert!(leader([0.0, 0.2].into_iter(), 1.0).is_infinite());
        assert!(7.0 >= leader([2.0, 7.0, 5.0].into_iter(), 1.0));
        assert!(5.0 < leader([2.0, 7.0, 5.0].into_iter(), 1.0));
    }
}
