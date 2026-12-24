//! The start screen: scenario, era and realm on the left, a live preview of the
//! chosen world on the right.

use super::*;

/// Which page of the left panel is open.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Page {
    New,
    Saves,
    Online,
}

/// Width of the start and lobby side panels.
pub(super) fn side_panel_w(ctx: &egui::Context, font_scale: f32) -> f32 {
    let room = ctx.screen_rect().width() * 0.46;
    (400.0 * (1.0 + (font_scale - 1.0) * 0.62)).clamp(360.0, room.clamp(360.0, 560.0))
}

pub(super) fn side_panel_frame() -> egui::Frame {
    egui::Frame::none().fill(PANEL_BG).stroke(Stroke::new(1.0_f32, BRASS_DIM)).inner_margin(egui::Margin::symmetric(18.0, 14.0))
}

/// Full-width call to action with an icon.
pub(super) fn big_button(ui: &mut egui::Ui, glyph: &str, label: &str) -> egui::Response {
    let s = scale_of(ui);
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 40.0 * s), egui::Sense::click());
    let hot = resp.hovered();
    let fill = if resp.is_pointer_button_down_on() {
        with_alpha(BRASS, 255)
    } else if hot {
        BRASS_BRIGHT
    } else {
        BRASS
    };
    let p = ui.painter();
    p.rect(rect, 7.0, fill, Stroke::new(1.0_f32, BRASS_BRIGHT));
    let label = fit_text(ui, label, font_bold(14.5 * s), rect.width() - 50.0 * s);
    let g = ui.painter().layout_no_wrap(label, font_bold(14.5 * s), INK);
    let w = g.size().x + 24.0 * s;
    let x = rect.center().x - w * 0.5;
    ui.painter().text(Pos2::new(x + 7.0 * s, rect.center().y), Align2::CENTER_CENTER, glyph, font_icon(14.0 * s), INK);
    ui.painter().galley(Pos2::new(x + 24.0 * s, rect.center().y - g.size().y * 0.5), g, INK);
    resp
}

/// `icon count` pairs, laid out leftwards from `right`.
fn paint_counts(p: &egui::Painter, right: f32, y: f32, s: f32, counts: &[(&str, usize)], col: Color32) -> f32 {
    let mut x = right;
    for (glyph, n) in counts.iter().rev() {
        p.text(Pos2::new(x, y), Align2::RIGHT_CENTER, n.to_string(), font_bold(11.0 * s), col);
        x -= 15.0 * s;
        p.text(Pos2::new(x, y), Align2::CENTER_CENTER, *glyph, font_icon(10.5 * s), with_alpha(col, 170));
        x -= 13.0 * s;
    }
    x
}

fn era_blurb(era: Era) -> &'static str {
    match era {
        Era::Ancient => "Start at the root of the tech tree and grow through the ages.",
        Era::Napoleonic => "Early doctrines are known. Suez and Panama are still closed.",
        Era::Rail => "Steamships, railways and an open Suez Canal.",
        Era::Modern => "The full tech tree is known. Suez and Panama are open.",
    }
}

fn powers_text(scen: &ScenarioInfo) -> String {
    if scen.is_tutorial {
        format!("{} lessons", 1 + TACTICS_DRILLS.len())
    } else if scen.id == "Global 64" {
        "64 powers".to_string()
    } else if scen.is_custom {
        "start anywhere".to_string()
    } else {
        format!("{} powers", scen.nations.len())
    }
}

fn drill_icon(drill: TacticsDrill) -> &'static str {
    match drill {
        TacticsDrill::FlankAndPocket => icon::SWORD,
        TacticsDrill::RiverCrossing => icon::WAVES,
        TacticsDrill::FortressSiege => icon::CASTLE_TURRET,
        TacticsDrill::AmphibiousAssault => icon::ANCHOR,
        TacticsDrill::DefensiveLine => icon::SHIELD,
    }
}

/// Clickable row inside the Tutorial tile's sub-picker.
fn tutorial_lesson_row(
    ui: &mut egui::Ui,
    glyph: &str,
    title: &str,
    tag: &str,
    hover: &str,
    selected: bool,
    done: bool,
) -> bool {
    let s = scale_of(ui);
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 26.0 * s), egui::Sense::click());
    paint_row_bg(ui.painter(), rect, resp.hovered(), selected);
    let cy = rect.center().y;
    let icon_col = if done {
        GOOD
    } else if selected {
        BRASS_BRIGHT
    } else {
        TEXT_DIM
    };
    ui.painter().text(
        Pos2::new(rect.left() + 14.0 * s, cy),
        Align2::CENTER_CENTER,
        if done { icon::CHECK_CIRCLE } else { glyph },
        font_icon(12.5 * s),
        icon_col,
    );
    let right_col = if done {
        GOOD
    } else if selected {
        BRASS_BRIGHT
    } else {
        TEXT_DIM
    };
    let right = ui.painter().text(
        Pos2::new(rect.right() - 9.0, cy),
        Align2::RIGHT_CENTER,
        tag,
        font(10.0 * s),
        right_col,
    );
    let f = if selected { font_bold(12.0 * s) } else { font(12.0 * s) };
    let label = fit_text(ui, title, f.clone(), (right.left() - rect.left() - 34.0 * s).max(40.0));
    ui.painter().text(
        Pos2::new(rect.left() + 27.0 * s, cy),
        Align2::LEFT_CENTER,
        label,
        f,
        if selected { TEXT_HEAD } else { TEXT_BODY },
    );
    resp.on_hover_text(hover).clicked()
}

fn forces_text(n: &NationPreview) -> String {
    let p = |count: usize, one: &str, many: &str| format!("{count} {}", if count == 1 { one } else { many });
    format!(
        "{} ({} coastal), {} and {}",
        p(n.cities + n.ports, "city", "cities"),
        n.ports,
        p(n.armies, "army", "armies"),
        p(n.fleets, "fleet", "fleets")
    )
}

/// A realm to pick: shield, name, capital and starting forces. `taken` names the
/// player who already claimed it. Returns true when clicked.
pub(super) fn nation_row(ui: &mut egui::Ui, n: &NationPreview, on: bool, taken: Option<&str>) -> bool {
    let s = scale_of(ui);
    let sense = if taken.is_some() { egui::Sense::hover() } else { egui::Sense::click() };
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 28.0 * s), sense);
    let free = taken.is_none();
    paint_row_bg(ui.painter(), rect, resp.hovered() && free, on);
    let cy = rect.center().y;
    let rim = with_alpha(TEXT_HEAD, if on { 230 } else { 130 });
    paint_crest(ui.painter(), Pos2::new(rect.left() + 15.0 * s, cy), 7.0 * s, c32(n.color, if free { 1.0 } else { 0.45 }), rim);
    let f = if on { font_bold(12.5 * s) } else { font(12.5 * s) };
    let name = ui.painter().text(Pos2::new(rect.left() + 29.0 * s, cy), Align2::LEFT_CENTER, n.name, f, if free { TEXT_HEAD } else { TEXT_DIM });
    let left = if let Some(who) = taken {
        ui.painter().text(Pos2::new(rect.right() - 9.0, cy), Align2::RIGHT_CENTER, who, font(10.5 * s), BRASS).left()
    } else {
        let counts = [(icon::CASTLE_TURRET, n.cities + n.ports), (icon::SWORD, n.armies), (icon::SAILBOAT, n.fleets)];
        paint_counts(ui.painter(), rect.right() - 9.0, cy, s, &counts, if on { BRASS_BRIGHT } else { TEXT_DIM })
    };
    let room = left - name.right() - 14.0;
    if room > 30.0 {
        let cap = fit_text(ui, n.capital, font(10.5 * s), room);
        ui.painter().text(Pos2::new(name.right() + 7.0, cy + 0.5 * s), Align2::LEFT_CENTER, cap, font(10.5 * s), TEXT_DIM);
    }
    resp.on_hover_text(format!("{}, capital {}\n{}", n.name, n.capital, forces_text(n))).clicked() && free
}

/// One saved campaign: autosaves, manual saves and bug-report snapshots look different.
pub(super) fn save_row(ui: &mut egui::Ui, path: &Path) -> bool {
    let label = telemetry::save_label(path);
    let (glyph, tint, name) = if let Some(rest) = label.strip_prefix("[Report] ") {
        (icon::BUG, TEXT_DIM, rest)
    } else if let Some(rest) = label.strip_prefix("[Autosave] ") {
        (icon::CLOCK, SEA, rest)
    } else {
        (icon::FLOPPY_DISK, BRASS, label.trim_start_matches("[Save] "))
    };
    let row = ListRow { glyph, tint, name, ..Default::default() };
    row.show(ui).on_hover_text(path.display().to_string()).clicked()
}

impl App {
    pub(super) fn start_screen_panel(&mut self, ctx: &egui::Context) {
        let s = self.settings.ui_font_scale;
        let mut begin = false;
        let page = if self.mp.panel_open {
            Page::Online
        } else if self.start_menu.load_open {
            Page::Saves
        } else {
            Page::New
        };
        let mut go = page;
        egui::SidePanel::left("start_screen_panel").resizable(false).exact_width(side_panel_w(ctx, s)).frame(side_panel_frame()).show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new("Natural Frontiers").font(font_display(27.0 * s)).color(TEXT_HEAD));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if icon_button(ui, icon::SIGN_OUT, "Quit to desktop").clicked() {
                        self.request_leave(ctx, LeaveAction::Quit);
                    }
                    let key = if cfg!(target_os = "macos") { "Cmd ," } else { "Ctrl ," };
                    if icon_button(ui, icon::GEAR, &format!("Settings ({key})")).clicked() {
                        self.hud.settings_open = !self.hud.settings_open;
                    }
                    if icon_button(ui, icon::KEYBOARD, "Keyboard and mouse (F1)").clicked() {
                        self.hud.help_open = !self.hud.help_open;
                    }
                    if icon_button(ui, icon::INFO, "Credits and licenses").clicked() {
                        self.hud.credits_open = !self.hud.credits_open;
                    }
                });
            });
            ui.add_space(2.0);
            rule(ui);
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 0.0;
                for (p, glyph, label) in [
                    (Page::New, icon::FLAG_BANNER, "New game"),
                    (Page::Saves, icon::FLOPPY_DISK, "Saved"),
                    (Page::Online, icon::USERS_THREE, "Multiplayer"),
                ] {
                    if tab(ui, glyph, label, page == p) {
                        go = p;
                    }
                }
            });
            ui.add_space(8.0);
            match page {
                Page::New => begin = self.new_game_page(ui),
                Page::Saves => self.saves_page(ui),
                Page::Online => self.online_page(ui),
            }
        });
        if go != page {
            self.start_menu.load_open = go == Page::Saves;
            self.mp.panel_open = go == Page::Online;
            if go == Page::Saves {
                self.start_menu.cached_saves = telemetry::list_saves();
            }
        }
        if begin {
            self.begin_selected_campaign();
        }
    }

    /// Scenario, era and realm. Returns true when the player wants to begin.
    fn new_game_page(&mut self, ui: &mut egui::Ui) -> bool {
        let s = scale_of(ui);
        let mut pick_scenario = None;
        let mut pick_nation = None;
        let mut pick_era = None;
        let mut pick_lesson: Option<TutorialLesson> = None;
        let mut begin = false;
        let foot_h = 40.0 * s + 34.0 * s;
        let scroll_h = (ui.available_height() - foot_h).max(140.0);
        // Short windows drop the explanations (still on hover) to keep the realms in view.
        let roomy = scroll_h > 440.0 * s;
        egui::ScrollArea::vertical().id_source("start_new_game").max_height(scroll_h).auto_shrink([false, false]).show(ui, |ui| {
            let tut_idx = self.start_menu.scenarios.iter().position(|sc| sc.is_tutorial);
            if let Some(tidx) = tut_idx {
                if self.start_menu.scenario_idx != tidx {
                    let banner = well_frame(egui::Margin::symmetric(10.0, 7.0))
                        .stroke(Stroke::new(1.0_f32, BRASS_DIM))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(RichText::new(icon::BOOK_OPEN_TEXT).font(font_icon(15.0 * s)).color(BRASS_BRIGHT));
                                ui.vertical(|ui| {
                                    ui.spacing_mut().item_spacing.y = 0.0;
                                    ui.label(RichText::new("First time here?").bold().color(TEXT_HEAD));
                                    ui.label(RichText::new("Learn controls & warfighting tactics.").small().color(TEXT_DIM));
                                });
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    if ui.add(tinted_button("Tutorial", BRASS)).clicked() {
                                        pick_scenario = Some(tidx);
                                    }
                                });
                            });
                        });
                    let _ = banner;
                    ui.add_space(7.0);
                }
            }
            // Scenario
            ui.label(eyebrow("Scenario"));
            ui.add_space(1.0);
            let gap = 5.0;
            let w = (ui.available_width() - gap) * 0.5;
            let h = 28.0 * s;
            let count = self.start_menu.scenarios.len();
            let rows = count.div_ceil(2);
            let (area, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), rows as f32 * (h + gap) - gap), egui::Sense::hover());
            for (idx, scen) in self.start_menu.scenarios.iter().enumerate() {
                let at = area.min + egui::vec2((idx % 2) as f32 * (w + gap), (idx / 2) as f32 * (h + gap));
                // An odd one out takes the whole last row.
                let full = idx + 1 == count && idx % 2 == 0;
                let rect = Rect::from_min_size(at, egui::vec2(if full { area.width() } else { w }, h));
                let on = idx == self.start_menu.scenario_idx;
                let resp = ui.interact(rect, ui.id().with(("scenario", idx)), egui::Sense::click()).on_hover_text(scen.description);
                let (fill, edge) = if on {
                    (BRASS_WASH, BRASS)
                } else if resp.hovered() {
                    (PILL_HOVER, BRASS_DIM)
                } else if scen.is_tutorial {
                    (PILL_BG, BRASS_DIM)
                } else {
                    (PILL_BG, EDGE_DIM)
                };
                ui.painter().rect(rect, 5.0, fill, Stroke::new(1.0_f32, edge));
                let note = powers_text(scen);
                let r = ui.painter().text(
                    Pos2::new(rect.right() - 8.0, rect.center().y),
                    Align2::RIGHT_CENTER,
                    note,
                    font(9.8 * s),
                    if on { BRASS_BRIGHT } else { TEXT_DIM },
                );
                let f = if on { font_bold(12.0 * s) } else { font(12.0 * s) };
                let name = fit_text(ui, scen.id, f.clone(), r.left() - rect.left() - 14.0);
                ui.painter().text(Pos2::new(rect.left() + 9.0, rect.center().y), Align2::LEFT_CENTER, name, f, if on { TEXT_HEAD } else { TEXT_BODY });
                if resp.clicked() {
                    pick_scenario = Some(idx);
                }
            }
            ui.add_space(1.0);
            let scen = self.start_menu.current_scenario().clone();
            if roomy && !scen.is_tutorial {
                ui.label(RichText::new(scen.description).small().color(TEXT_DIM));
            }

            // Era, mode & realm — or the extensible Tutorial sub-picker (Fundamentals + Warfighting Tactics drills)
            if scen.is_tutorial {
                let active_lesson = self.start_menu.tutorial_lesson;
                ui.add_space(6.0);
                ui.label(eyebrow("Fundamentals"));
                ui.add_space(2.0);
                if tutorial_lesson_row(
                    ui,
                    icon::GRADUATION_CAP,
                    "Interactive Campaign",
                    "10 stages",
                    "Learn fluid influence, supply, maneuvers, cities, sea lanes, tech, fog of war, alliances, sieges, and peace terms.",
                    active_lesson == TutorialLesson::Fundamentals,
                    self.settings.tutorial_completed,
                ) {
                    pick_lesson = Some(TutorialLesson::Fundamentals);
                }

                ui.add_space(7.0);
                let done_count = TacticsDrill::ALL
                    .iter()
                    .filter(|d| (self.settings.completed_drills & d.bit()) != 0)
                    .count();
                ui.horizontal(|ui| {
                    ui.label(eyebrow("Warfighting tactics"));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let col = if done_count == TacticsDrill::ALL.len() { GOOD } else { TEXT_DIM };
                        ui.label(RichText::new(format!("{done_count}/{}", TacticsDrill::ALL.len())).small().color(col));
                    });
                });
                ui.add_space(2.0);
                ui.spacing_mut().item_spacing.y = 2.0;
                for spec in &TACTICS_DRILLS {
                    let lesson = TutorialLesson::Tactics(spec.drill);
                    let done = (self.settings.completed_drills & spec.drill.bit()) != 0;
                    if tutorial_lesson_row(
                        ui,
                        drill_icon(spec.drill),
                        spec.title,
                        spec.tag,
                        spec.summary,
                        active_lesson == lesson,
                        done,
                    ) {
                        pick_lesson = Some(lesson);
                    }
                }

                ui.add_space(6.0);
                well_frame(egui::Margin::symmetric(11.0, 8.0)).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    match active_lesson {
                        TutorialLesson::Fundamentals => {
                            ui.label(RichText::new("Western Europe · 3 powers (France, Britain, Spain)").bold().color(TEXT_HEAD));
                            ui.add_space(3.0);
                            ui.label(
                                RichText::new(
                                    "Ten guided stages cover controls, supply & rivers, army maneuvers, cities & roads, ports & sea lanes, research, scouts, alliances, sieges, and treaties. Neighbours stay peaceful until Stage 9.",
                                )
                                .small()
                                .color(TEXT_BODY),
                            );
                            ui.add_space(3.0);
                            ui.label(
                                RichText::new("Napoleonic era · Relaxed AI · Pause anytime with Space")
                                    .small()
                                    .color(BRASS_BRIGHT),
                            );
                        }
                        TutorialLesson::Tactics(drill) => {
                            let sp = drill.spec();
                            ui.label(RichText::new(sp.title).bold().color(TEXT_HEAD));
                            ui.add_space(3.0);
                            ui.label(RichText::new(sp.summary).small().color(TEXT_BODY));
                            ui.add_space(3.0);
                            ui.label(
                                RichText::new("Standalone combat drill · Opens at war · Normal AI")
                                    .small()
                                    .color(BRASS_BRIGHT),
                            );
                        }
                    }
                });
            } else {
                // Era
                ui.add_space(8.0);
                ui.label(eyebrow("Era"));
                ui.add_space(1.0);
                let labels: Vec<String> = Era::ALL.iter().map(|e| era_short(*e).to_string()).collect();
                let on = Era::ALL.iter().position(|e| *e == self.start_menu.era);
                if let Some(k) = segmented_wide(ui, "start_era", &labels, on) {
                    pick_era = Some(Era::ALL[k]);
                }
                if roomy {
                    ui.label(RichText::new(era_blurb(self.start_menu.era)).small().color(TEXT_DIM));
                }

                // Realm
                ui.add_space(8.0);
                ui.label(eyebrow("Your part"));
                ui.add_space(1.0);
                let labels = [iconed(icon::CROWN, "Lead a realm"), iconed(icon::EYE, "Watch the AI")];
                if let Some(k) = segmented_wide(ui, "start_mode", &labels, Some(self.start_menu.observer as usize)) {
                    self.start_menu.observer = k == 1;
                    if k == 1 {
                        let cam = scen.camera;
                        self.focus_on_with_dist(cam.0.to_radians(), cam.1.to_radians(), cam.2);
                    }
                }
                if !self.start_menu.observer {
                    ui.add_space(6.0);
                    ui.label(eyebrow("Difficulty"));
                    ui.add_space(1.0);
                    let dlabels: Vec<String> = Difficulty::ALL.iter().map(|d| d.label().to_string()).collect();
                    let don = Difficulty::ALL.iter().position(|d| *d == self.start_menu.difficulty);
                    if let Some(k) = segmented_wide(ui, "start_difficulty", &dlabels, don) {
                        self.start_menu.difficulty = Difficulty::ALL[k];
                    }
                    if roomy {
                        ui.label(RichText::new(self.start_menu.difficulty.description()).small().color(TEXT_DIM));
                    }
                }
                ui.add_space(4.0);
                let brief = |ui: &mut egui::Ui, text: &str| {
                    well_frame(egui::Margin::symmetric(11.0, 8.0)).show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.label(RichText::new(text).color(TEXT_BODY));
                    });
                };
                match (self.start_menu.observer, scen.id == "Global 64", scen.is_custom) {
                    (true, true, _) => brief(ui, "Sixty-four AI empires fight it out across every continent. You see the whole map and can run at up to 16 times speed."),
                    (true, _, true) => brief(ui, "Begin, then click any land on Earth. Six AI powers will rise around that spot and fight for supremacy."),
                    (true, ..) => brief(ui, "The AI leads every realm. You see the whole map, can run at up to 16 times speed, and may take command of any realm along the way."),
                    (_, true, _) => brief(ui, "Begin, then click any land on Earth to found your capital. Sixty-three AI powers will rise across the globe."),
                    (_, _, true) => brief(ui, "Begin, then click any land on Earth to found your capital. Four or five AI powers will rise around you."),
                    _ => {
                        ui.spacing_mut().item_spacing.y = 2.0;
                        for n in &scen.nations {
                            if nation_row(ui, n, n.index == self.start_menu.nation_idx, None) {
                                pick_nation = Some(n.index);
                            }
                        }
                    }
                }
            }
        });

        ui.add_space(6.0);
        let scen = self.start_menu.current_scenario();
        let label = if scen.is_tutorial {
            match self.start_menu.tutorial_lesson {
                TutorialLesson::Fundamentals => "Begin Interactive Tutorial".to_string(),
                TutorialLesson::Tactics(d) => format!("Begin Drill: {}", d.spec().short_title),
            }
        } else if self.start_menu.observer {
            "Watch the world unfold".to_string()
        } else if let Some(n) = self.start_menu.current_nation() {
            format!("Begin as {}", n.name)
        } else {
            "Begin and choose a homeland".to_string()
        };
        if big_button(ui, icon::PLAY, &label).on_hover_text("Enter").clicked() {
            begin = true;
        }
        let sub = if self.start_menu.observer { "Runs at once. Space pauses." } else { "Starts paused. Press Space when you are ready." };
        ui.vertical_centered(|ui| ui.label(RichText::new(sub).small().color(TEXT_DIM)));

        if let Some(idx) = pick_scenario {
            self.select_start_scenario(idx);
        }
        if let Some(lesson) = pick_lesson {
            self.select_tutorial_lesson(lesson);
        }
        if let Some(era) = pick_era {
            self.select_start_era(era);
        }
        if let Some(idx) = pick_nation {
            self.select_start_nation(idx);
        }
        begin
    }

    fn saves_page(&mut self, ui: &mut egui::Ui) {
        let mut load: Option<PathBuf> = None;
        if self.start_menu.cached_saves.is_empty() {
            ui.label(RichText::new("No saved campaigns yet").bold().color(TEXT_HEAD));
            ui.label(RichText::new("Save from the menu during a campaign and it will be listed here.").color(TEXT_DIM));
        }
        egui::ScrollArea::vertical().id_source("start_saves").auto_shrink([false, false]).show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            for p in self.start_menu.cached_saves.iter().take(60) {
                if save_row(ui, p) {
                    load = Some(p.clone());
                }
            }
        });
        if let Some(p) = load {
            if let Err(e) = self.load_from(&p) {
                self.set_toast(format!("Could not load this save: {e}"), false);
            }
        }
    }

    fn online_page(&mut self, ui: &mut egui::Ui) {
        let s = scale_of(ui);
        let (mut host, mut join) = (false, false);
        let mut host_save: Option<PathBuf> = None;
        let field = |ui: &mut egui::Ui, label: &str, value: &mut String, hint: &str| {
            ui.horizontal(|ui| {
                let (r, _) = ui.allocate_exact_size(egui::vec2(66.0 * s, 24.0 * s), egui::Sense::hover());
                ui.painter().text(r.left_center(), Align2::LEFT_CENTER, label, font(11.0 * s), TEXT_DIM);
                let edit = egui::TextEdit::singleline(value).hint_text(placeholder(hint)).desired_width(ui.available_width() - 10.0);
                ui.add(edit.margin(egui::Margin::symmetric(7.0, 4.0)));
            });
        };
        egui::ScrollArea::vertical().id_source("start_online").auto_shrink([false, false]).show(ui, |ui| {
            field(ui, "Your name", &mut self.mp.player_name, "");
            ui.add_space(10.0);

            ui.label(eyebrow("Join a table"));
            field(ui, "Invite", &mut self.mp.join_target, "ticket, room code or address");
            ui.add_space(2.0);
            ui.scope(|ui| {
                let can = !self.mp.join_target.trim().is_empty();
                let b = egui::Button::new(RichText::new("Join table").bold().color(if can { TEXT_HEAD } else { TEXT_DIM }));
                let b = b.fill(PILL_BG).min_size(egui::vec2(ui.available_width(), 30.0 * s));
                join = ui.vertical_centered(|ui| ui.add_enabled(can, b).on_disabled_hover_text("Paste an invite first").clicked()).inner;
            });
            ui.add_space(14.0);

            ui.label(eyebrow("Host a table"));
            let modes = [MpTransportMode::Iroh, MpTransportMode::Relay, MpTransportMode::Direct];
            let labels = ["Peer to peer", "Relay", "Direct"].map(String::from);
            let on = modes.iter().position(|m| *m == self.mp.transport);
            if let Some(k) = segmented_wide(ui, "mp_transport", &labels, on) {
                self.mp.transport = modes[k];
            }
            match self.mp.transport {
                MpTransportMode::Iroh => {
                    ui.label(RichText::new("Encrypted, with nothing to set up on your router.").small().color(TEXT_DIM));
                }
                MpTransportMode::Relay => {
                    field(ui, "Relay", &mut self.mp.relay_addr, "");
                    field(ui, "Room code", &mut self.mp.preferred_code, "optional, such as ALPS-42");
                }
                MpTransportMode::Direct => field(ui, "Port", &mut self.mp.direct_port, ""),
            }
            ui.add_space(4.0);
            let scen = self.start_menu.current_scenario();
            ui.label(
                RichText::new(format!("Plays {}, {} era, as set under New game.", scen.id, self.start_menu.era.short_label()))
                    .small()
                    .color(TEXT_DIM),
            );
            ui.add_space(4.0);
            host = big_button(ui, icon::USERS_THREE, "Host table").clicked();
            ui.add_space(8.0);
            let open = self.mp.host_save_open;
            if group_header(ui, open, icon::FLOPPY_DISK, "Host a saved campaign", "", TEXT_BODY) {
                self.mp.host_save_open = !open;
                if !open {
                    self.mp.host_cached_saves = telemetry::list_saves();
                }
            }
            if open {
                for p in self.mp.host_cached_saves.iter().take(12) {
                    if save_row(ui, p) {
                        host_save = Some(p.clone());
                    }
                }
                if self.mp.host_cached_saves.is_empty() {
                    ui.label(RichText::new("No saved campaigns yet.").small().color(TEXT_DIM));
                }
            }
        });
        if host {
            self.host_multiplayer_table();
        }
        if let Some(p) = host_save {
            self.host_multiplayer_table_from_save(&p);
        }
        if join {
            self.join_multiplayer_table();
        }
    }

    fn start_hint(&self, ctx: &egui::Context) {
        let scen = self.start_menu.current_scenario();
        let pick = !self.start_menu.observer && !scen.is_custom && !scen.is_tutorial;
        let hint = if pick { "Drag to turn the globe, scroll to zoom, click a realm to lead it" } else { "Drag to turn the globe, scroll to zoom" };
        let x = side_panel_w(ctx, self.settings.ui_font_scale) * 0.5;
        let area = egui::Area::new(egui::Id::new("start_globe_hint")).anchor(Align2::CENTER_BOTTOM, [x, -14.0]);
        area.interactable(false).order(egui::Order::Foreground).show(ctx, |ui| {
            card_frame(CARD_BG_SOFT, EDGE_DIM, egui::Margin::symmetric(12.0, 5.0)).show(ui, |ui| {
                ui.label(RichText::new(hint).small().color(TEXT_DIM));
            });
        });
    }

    /// The live globe behind the start screen and lobby.
    pub(super) fn central_start_preview(&mut self, ctx: &egui::Context) {
        let mut clicked_nation: Option<usize> = None;
        let mut hovered_nation: Option<usize> = None;

        egui::CentralPanel::default().frame(egui::Frame::none().fill(Color32::from_rgb(6, 9, 15))).show(ctx, |ui| {
            let (rect, response) = ui.allocate_exact_size(ui.available_size(), egui::Sense::click_and_drag());
            if response.dragged_by(egui::PointerButton::Primary) || response.dragged_by(egui::PointerButton::Middle) {
                self.hud.camera_target = None;
                self.hud.camera_dist_target = None;
                let d = response.drag_delta();
                self.camera.orbit_drag(d.x, d.y, rect.height());
            }
            if response.hovered() {
                let scroll = ui.input(|i| i.smooth_scroll_delta.y);
                if scroll.abs() > 0.01 {
                    self.hud.camera_dist_target = None;
                    self.camera.zoom(scroll);
                }
            }
            let aspect = rect.width() / rect.height().max(1.0);
            self.hover = response.hover_pos().and_then(|pos| {
                let ndc_x = (pos.x - rect.left()) / rect.width() * 2.0 - 1.0;
                let ndc_y = 1.0 - (pos.y - rect.top()) / rect.height() * 2.0;
                self.camera.pick_sphere(ndc_x, ndc_y, aspect)
            });
            if let Some(pos) = response.hover_pos() {
                hovered_nation = self.pick_start_nation_on_globe(pos, self.hover, rect);
            }
            if response.clicked_by(egui::PointerButton::Primary) {
                if let Some(pos) = response.interact_pointer_pos() {
                    clicked_nation = self.pick_start_nation_on_globe(pos, self.hover, rect);
                }
            }

            let p = self.start_menu.era.params();
            let opts = GlobePaintOptions {
                show_coasts: true,
                show_rivers: true,
                show_borders: false,
                land_alpha: 0.78,
                sea_overlay_alpha: 0.50,
                time: self.anim_time(),
                suez_open: p.suez_open,
                panama_open: p.panama_open,
                fog_enabled: false,
                arability_heatmap_alpha: 0.0,
                heatmap_player_id: -1,
            };
            self.show_globe(ui, rect, opts);

            let painter = ui.painter_at(rect);
            self.paint_start_preview_markers(&painter, rect, response.hover_pos(), hovered_nation);
        });

        self.start_hint(ctx);

        if let Some(nidx) = clicked_nation {
            if self.screen == Screen::Lobby {
                let res = match &mut self.net {
                    NetSession::Host(h) => {
                        let next = if h.local_polity() == Some(nidx) { None } else { Some(nidx) };
                        h.local_claim_polity(next)
                    }
                    NetSession::Client(cl) => {
                        let next = if cl.my_polity() == Some(nidx) { None } else { Some(nidx) };
                        cl.claim_polity(next)
                    }
                    NetSession::Offline => Ok(()),
                };
                if let Err(e) = res {
                    self.set_toast(e, false);
                }
            } else if !self.start_menu.current_scenario().is_tutorial {
                self.select_start_nation(nidx);
            }
        }
    }

    /// Capitals and name plates over the start-screen globe.
    fn paint_start_preview_markers(&self, painter: &egui::Painter, rect: Rect, hover_pos: Option<Pos2>, hovered_nation: Option<usize>) {
        let scen = self.start_menu.active_scenario_info();
        if scen.is_custom {
            return;
        }
        let selected = (!self.start_menu.observer).then_some(self.start_menu.nation_idx);
        let t_anim = self.anim_time();
        let c = &self.campaign;
        for ci in c.cities.iter().filter(|ci| !ci.is_capital) {
            let Some(sp) = self.screen(ci.lat, ci.lon, rect) else { continue };
            let col = c.polities.get(ci.owner).map_or(TEXT_BODY, |p| c32(lighten(p.color, 0.2), 1.0));
            let r = if selected == Some(ci.owner) { 4.0 } else { 3.0 };
            painter.circle(sp, r + 1.2, Color32::from_black_alpha(120), Stroke::NONE);
            painter.circle(sp, r, col, Stroke::new(1.2_f32, with_alpha(Color32::WHITE, 220)));
        }

        // The selected realm goes last so its plate sits on top.
        let mut order: Vec<usize> = (0..scen.nations.len()).collect();
        order.sort_by_key(|&i| (selected == Some(i), hovered_nation == Some(i)));
        let mut plates: Vec<Rect> = Vec::new();
        for idx in order {
            let n = &scen.nations[idx];
            let Some(sp) = self.screen(n.capital_lat_deg.to_radians(), n.capital_lon_deg.to_radians(), rect) else { continue };
            let is_sel = selected == Some(idx);
            let is_hov = hovered_nation == Some(idx);
            if is_sel {
                let pulse = 0.5 + 0.5 * (t_anim * 3.0).sin();
                painter.circle_stroke(sp, 13.0 + 4.5 * pulse, Stroke::new(1.6_f32, with_alpha(BRASS_BRIGHT, (190.0 - 80.0 * pulse) as u8)));
            }
            let f = font_icon(if is_sel { 20.0 } else { 16.0 });
            for d in [(-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.4)] {
                painter.text(sp + egui::vec2(d.0, d.1), Align2::CENTER_CENTER, icon::STAR, f.clone(), Color32::from_black_alpha(150));
            }
            painter.text(sp, Align2::CENTER_CENTER, icon::STAR, f, if is_sel { BRASS_BRIGHT } else { Color32::WHITE });

            let px = self.settings.map_pt(if is_sel { 13.0 } else { 12.0 });
            let g = painter.layout_no_wrap(n.name.to_string(), font_bold(px), if is_sel || is_hov { TEXT_HEAD } else { TEXT_BODY });
            let lead = px * 1.15;
            let size = egui::vec2(g.size().x + lead + 14.0, g.size().y + 6.0);
            let mut plate = Rect::from_min_size(Pos2::new(sp.x - size.x * 0.5, sp.y - 14.0 - size.y), size);
            if plates.iter().any(|r| r.intersects(plate)) {
                plate = plate.translate(egui::vec2(0.0, size.y + 28.0));
            }
            for _ in 0..4 {
                let Some(hit) = plates.iter().find(|r| r.intersects(plate)) else { break };
                plate = plate.translate(egui::vec2(0.0, hit.bottom() - plate.top() + 3.0));
            }
            let edge = if is_sel {
                BRASS
            } else if is_hov {
                TEXT_HEAD
            } else {
                EDGE_DIM
            };
            painter.rect(plate, 5.0, CARD_BG, Stroke::new(if is_sel { 1.5 } else { 1.0_f32 }, edge));
            paint_crest(
                painter,
                Pos2::new(plate.left() + 7.0 + lead * 0.4, plate.center().y),
                px * 0.46,
                c32(n.color, 1.0),
                with_alpha(TEXT_HEAD, 170),
            );
            painter.galley(Pos2::new(plate.left() + 7.0 + lead, plate.center().y - g.size().y * 0.5), g, TEXT_BODY);
            plates.push(plate);
        }

        if let (Some(at), Some(n)) = (hover_pos, hovered_nation.and_then(|i| scen.nations.get(i))) {
            let s = self.settings.ui_font_scale;
            let head = if selected == Some(n.index) { format!("You lead {}", n.name) } else { format!("Click to lead {}", n.name) };
            let a = painter.layout_no_wrap(head, font_bold(12.0 * s), TEXT_HEAD);
            let b = painter.layout_no_wrap(forces_text(n), font(10.5 * s), TEXT_DIM);
            let size = egui::vec2(a.size().x.max(b.size().x) + 20.0, a.size().y + b.size().y + 14.0);
            let mut pos = at + egui::vec2(16.0, 16.0);
            if pos.x + size.x > rect.right() - 10.0 {
                pos.x = at.x - size.x - 12.0;
            }
            if pos.y + size.y > rect.bottom() - 10.0 {
                pos.y = at.y - size.y - 12.0;
            }
            let r = Rect::from_min_size(pos, size);
            painter.rect(r, 6.0, CARD_BG, Stroke::new(1.0_f32, BRASS_DIM));
            let y = pos.y + 7.0 + a.size().y;
            painter.galley(pos + egui::vec2(10.0, 6.0), a, TEXT_HEAD);
            painter.galley(Pos2::new(pos.x + 10.0, y), b, TEXT_DIM);
        }
    }
}
