//! Floating interactive tutorial coach card, pulsing HUD callouts, and globe beacons.

use super::*;
use natural_frontiers::tutorial::{TutorialFrameSignals, TutorialTick, TutorialUiTarget};

/// Screen rectangles of key HUD widgets captured each frame so the tutorial
/// can paint a non-blocking brass highlight around the exact button to click.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct TutorialUiAnchors {
    pub play_btn: Option<Rect>,
    pub research_pill: Option<Rect>,
    pub cities_btn: Option<Rect>,
    pub ledger_btn: Option<Rect>,
    pub diplomacy_btn: Option<Rect>,
    pub dock_tools: [Option<Rect>; 6],
}

impl TutorialUiAnchors {
    pub fn clear(&mut self) {
        *self = Self::default();
    }

    pub fn rect_for(&self, target: TutorialUiTarget) -> Option<Rect> {
        match target {
            TutorialUiTarget::None => None,
            TutorialUiTarget::PlayButton => self.play_btn,
            TutorialUiTarget::CitiesButton => self.cities_btn,
            TutorialUiTarget::ResearchPill => self.research_pill,
            TutorialUiTarget::LedgerButton => self.ledger_btn,
            TutorialUiTarget::DiplomacyButton => self.diplomacy_btn,
            TutorialUiTarget::DockTool(i) => self.dock_tools.get(i).copied().flatten(),
        }
    }
}

impl App {
    /// Start the dedicated interactive tutorial campaign (Rome in the Central
    /// Mediterranean, Napoleonic era) and open Step 1.
    pub(super) fn start_tutorial(&mut self) {
        self.era = Era::Napoleonic;
        self.start_campaign_as(TUTORIAL_THEATER, 0);
        // Slightly tighter initial framing showing Italy, the Alps, Sicily, and Greece.
        let cam = natural_frontiers::campaign::scenario_info(TUTORIAL_THEATER).camera;
        self.camera.lat = cam.0.to_radians().clamp(-1.48, 1.48);
        self.camera.lon = cam.1.to_radians();
        self.camera.distance = cam.2;
        self.tutorial = TutorialState::start(
            &self.campaign,
            self.camera.lat,
            self.camera.lon,
            self.camera.distance,
        );
        self.hud.outliner_open = false;
        self.set_toast("Interactive Tutorial started — follow the guide at top left.", true);
    }

    /// Evaluate the active tutorial objective once per frame and enforce guardrails.
    pub(super) fn step_tutorial(&mut self, real_dt: f32) {
        if !self.tutorial.active || self.screen != Screen::Playing || self.is_observer() {
            if self.campaign.tutorial_peace_lock && !self.tutorial.active {
                self.campaign.tutorial_peace_lock = false;
            }
            return;
        }
        let gates = self.tutorial.gates();
        self.campaign.tutorial_peace_lock = !gates.allow_war;
        if !gates.allow_clock {
            self.paused = true;
        }
        let cur_tool_idx = match self.tool {
            Tool::Command => 0,
            Tool::FoundCity => 1,
            Tool::RaiseArmy => 2,
            Tool::BuildFleet => 3,
            Tool::RaiseScout => 4,
            Tool::BuildRoad => 5,
        };
        if cur_tool_idx > 0 && (!gates.show_dock || !gates.dock_tools[cur_tool_idx]) {
            self.tool = Tool::Command;
            self.hud.road_from = None;
        }
        let granted = self.tutorial.ensure_step_gold(&mut self.campaign);
        if granted > 0.0 {
            self.set_toast(format!("Royal Treasury Grant: +{granted:.0} gold for this step."), true);
        }

        let me = self.player();
        let selected_own_city = matches!(
            self.selection,
            Selection::City(id) if self.campaign.city(id).is_some_and(|c| c.owner == me)
        );
        let sig = TutorialFrameSignals {
            paused: self.paused,
            camera_lat: self.camera.lat,
            camera_lon: self.camera.lon,
            camera_dist: self.camera.distance,
            selected_own_city,
            ledger_open: self.hud.ledger_open
                && matches!(self.hud.ledger_tab, LedgerTab::Powers | LedgerTab::Trade | LedgerTab::Chronicle),
            outliner_open: self.hud.outliner_open,
            treaty_window_open: self.hud.treaty_draft.is_some(),
            dt_secs: real_dt,
        };
        match self.tutorial.evaluate(&self.campaign, &sig) {
            TutorialTick::Idle => {}
            TutorialTick::StepCompleted(step) => {
                self.set_toast(format!("Step complete: {} — click Next step when ready.", step.title()), true);
            }
        }
    }

    /// Floating coach card at top-left below the top bar (or compact pill when collapsed).
    pub(super) fn tutorial_panel(&mut self, ctx: &egui::Context) {
        if !self.tutorial.active || self.is_observer() || self.hud.summary.open {
            return;
        }
        let s = self.settings.ui_font_scale.clamp(0.8, 1.8);
        let step = self.tutorial.current_step();
        let step_num = step.index() + 1;
        let total = self.tutorial.total_steps();
        let act = step.act();
        let completed = self.tutorial.is_step_completed(step);
        let top_y = self.top_bar_h() + 10.0;
        let modal_open = self.hud.ledger_open
            || self.hud.tech_open
            || self.hud.settings_open
            || self.hud.help_open
            || self.hud.treaty_draft.is_some();

        // Collapsed state: a tidy brass pill in the top-left corner.
        if self.tutorial.collapsed {
            let mut expand = false;
            egui::Area::new(egui::Id::new("tutorial_pill"))
                .fixed_pos(egui::pos2(14.0, top_y))
                .order(egui::Order::Foreground)
                .show(ctx, |ui| {
                    let resp = card_frame(CARD_BG, BRASS, egui::Margin::symmetric(11.0, 6.0))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(icon::GRADUATION_CAP)
                                        .font(font_icon(14.5 * s))
                                        .color(BRASS_BRIGHT),
                                );
                                ui.label(
                                    RichText::new(format!("Tutorial · {step_num}/{total}"))
                                        .bold()
                                        .color(TEXT_HEAD),
                                );
                                ui.label(RichText::new(step.title()).small().color(TEXT_DIM));
                            });
                        })
                        .response;
                    expand = resp
                        .interact(egui::Sense::click())
                        .on_hover_cursor(egui::CursorIcon::PointingHand)
                        .on_hover_text("Expand tutorial guide")
                        .clicked();
                });
            if expand {
                self.tutorial.collapsed = false;
            }
            return;
        }

        let screen = ctx.screen_rect();
        // When a centered modal (Diplomacy, Cities, Research, Peace Terms) is open,
        // keep a compact objective reminder pinned at top-left on Tooltip order so it
        // stays legible without covering the modal body.
        let compact_for_modal = modal_open && screen.width() < 1380.0 * s.min(1.25);
        let card_w = if compact_for_modal {
            (280.0 * s).min((screen.width() * 0.34).max(240.0))
        } else {
            (324.0 * (1.0 + (s - 1.0) * 0.65)).clamp(290.0, (screen.width() * 0.36).max(290.0))
        };
        let order = if modal_open { egui::Order::Tooltip } else { egui::Order::Foreground };

        let mut do_collapse = false;
        let mut do_dismiss = false;
        let mut do_back = false;
        let mut do_next = false;
        let mut do_show = false;
        let mut do_finish = false;
        let mut do_start_screen = false;

        let me = self.player();
        let objective_text = step.objective(&self.campaign, me);
        let has_focus = self.tutorial.focus_target(&self.campaign).is_some();
        let pulse = 0.5 + 0.5 * (self.start.elapsed().as_secs_f32() * 4.2).sin();

        egui::Area::new(egui::Id::new("tutorial_card"))
            .fixed_pos(egui::pos2(14.0, top_y))
            .order(order)
            .show(ctx, |ui| {
                let border = if completed { GOOD } else { BRASS };
                card_frame(CARD_BG, border, egui::Margin::symmetric(13.0, 10.0)).show(ui, |ui| {
                    ui.set_width(card_w);

                    // Top eyebrow + collapse / close buttons
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(icon::GRADUATION_CAP)
                                .font(font_icon(14.5 * s))
                                .color(BRASS_BRIGHT),
                        );
                        ui.label(eyebrow(format!(
                            "{} · {}  ({step_num}/{total})",
                            act.numeral(),
                            act.title()
                        )));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            do_dismiss = icon_button(ui, icon::X, "Exit tutorial").clicked();
                            do_collapse = icon_button(ui, icon::MINUS, "Minimize guide").clicked();
                        });
                    });

                    // Progress bar across all 14 steps
                    let prog = (step.index() as f32 + if completed { 1.0 } else { 0.35 }) / total as f32;
                    let (bar_r, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 3.5), egui::Sense::hover());
                    paint_meter(ui.painter(), bar_r, prog.clamp(0.0, 1.0), if completed { GOOD } else { BRASS });
                    ui.add_space(4.0);

                    // Step Title
                    ui.label(
                        RichText::new(step.title())
                            .font(font_display(17.0 * s))
                            .color(TEXT_HEAD),
                    );

                    // Body explanation (abbreviated when a modal is open on narrow screens)
                    if !compact_for_modal {
                        ui.add_space(2.0);
                        ui.label(RichText::new(step.body()).color(TEXT_BODY));
                    }

                    // Objective well
                    ui.add_space(5.0);
                    let well_edge = if completed {
                        GOOD
                    } else {
                        with_alpha(BRASS, (150.0 + 95.0 * pulse) as u8)
                    };
                    egui::Frame::none()
                        .fill(WELL_BG)
                        .stroke(Stroke::new(1.0, well_edge))
                        .rounding(egui::Rounding::same(6.0))
                        .inner_margin(egui::Margin::symmetric(9.0, 7.0))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing.x = 6.0;
                                let (glyph, tint) = if completed {
                                    (icon::CHECK_CIRCLE, GOOD)
                                } else {
                                    (icon::TARGET, BRASS_BRIGHT)
                                };
                                ui.label(RichText::new(glyph).font(font_icon(14.0 * s)).color(tint));
                                ui.label(
                                    RichText::new(objective_text)
                                        .bold()
                                        .color(if completed { GOOD } else { TEXT_HEAD }),
                                );
                            });
                        });

                    // Subtle optional tip (only when roomy & not compact)
                    if !compact_for_modal && screen.height() >= 700.0 {
                        if let Some(tip) = step.tip() {
                            ui.add_space(3.0);
                            ui.label(RichText::new(tip).small().color(TEXT_DIM));
                        }
                    }

                    // Action footer
                    ui.add_space(6.0);
                    if self.tutorial.is_final_step() {
                        ui.horizontal(|ui| {
                            if ui.add(tinted_button("Keep playing", GOOD)).clicked() {
                                do_finish = true;
                            }
                            if ui.add(option_button("Start screen", false)).clicked() {
                                do_start_screen = true;
                            }
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui.add(option_button("Back", false)).clicked() {
                                    do_back = true;
                                }
                            });
                        });
                    } else {
                        ui.horizontal(|ui| {
                            if has_focus && !completed {
                                if ui
                                    .add(option_button(iconed(icon::CROSSHAIR_SIMPLE, "Show me"), false))
                                    .on_hover_text("Center the globe on this objective")
                                    .clicked()
                                {
                                    do_show = true;
                                }
                            }
                            if step.index() > 0 {
                                if ui.add(option_button("Back", false)).clicked() {
                                    do_back = true;
                                }
                            }
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if completed {
                                    if ui
                                        .add(tinted_button("Next step →", GOOD))
                                        .on_hover_text("Continue to the next step")
                                        .clicked()
                                    {
                                        do_next = true;
                                    }
                                } else if ui
                                    .add(option_button("Skip", false))
                                    .on_hover_text("Skip to the next step")
                                    .clicked()
                                {
                                    do_next = true;
                                }
                            });
                        });
                    }
                });
            });

        if do_collapse {
            self.tutorial.collapsed = true;
        }
        if do_dismiss {
            self.tutorial.dismiss();
            self.campaign.tutorial_peace_lock = false;
            self.set_toast("Tutorial closed — all controls unlocked. Replay anytime from the Menu.", true);
        }
        if do_back {
            self.tutorial.prev_step();
            self.tool = Tool::Command;
            self.hud.road_from = None;
            self.campaign.tutorial_peace_lock = !self.tutorial.gates().allow_war;
        }
        if do_next {
            self.tutorial.next_step();
            self.tool = Tool::Command;
            self.hud.road_from = None;
            self.campaign.tutorial_peace_lock = self.tutorial.active && !self.tutorial.gates().allow_war;
            let granted = self.tutorial.ensure_step_gold(&mut self.campaign);
            if granted > 0.0 {
                self.set_toast(format!("Royal Treasury Grant: +{granted:.0} gold for this step."), true);
            }
        }
        if do_show {
            if let Some((la, lo, dist)) = self.tutorial.focus_target(&self.campaign) {
                self.focus_on_with_dist(la, lo, dist);
            }
        }
        if do_finish {
            self.tutorial.finish();
            self.campaign.tutorial_peace_lock = false;
            self.set_toast("Tutorial complete! Command Rome freely or start any scenario.", true);
        }
        if do_start_screen {
            self.tutorial.finish();
            self.campaign.tutorial_peace_lock = false;
            self.open_start_screen();
        }
    }

    /// Paint a non-blocking pulsing brass frame around the HUD button targeted by
    /// the current tutorial step.
    pub(super) fn paint_tutorial_ui_callout(&self, ctx: &egui::Context) {
        if !self.tutorial.active || self.tutorial.collapsed || self.is_observer() || self.hud.summary.open {
            return;
        }
        if self.hud.settings_open || self.hud.help_open {
            return;
        }
        let target = self.tutorial.ui_target(&self.campaign);
        if target == TutorialUiTarget::None {
            return;
        }
        // Once the player has opened the modal that the highlighted button opens,
        // stop flashing that button so their eyes go straight into the modal.
        let already_open = match target {
            TutorialUiTarget::ResearchPill => self.hud.tech_open,
            TutorialUiTarget::CitiesButton => self.hud.ledger_open && self.hud.ledger_tab == LedgerTab::Cities,
            TutorialUiTarget::LedgerButton => {
                self.hud.ledger_open
                    && matches!(self.hud.ledger_tab, LedgerTab::Powers | LedgerTab::Trade | LedgerTab::Chronicle)
            }
            TutorialUiTarget::DiplomacyButton => {
                (self.hud.ledger_open && self.hud.ledger_tab == LedgerTab::Diplomacy)
                    || self.hud.treaty_draft.is_some()
            }
            TutorialUiTarget::DockTool(idx) => {
                let want = match idx {
                    1 => Some(Tool::FoundCity),
                    2 => Some(Tool::RaiseArmy),
                    3 => Some(Tool::BuildFleet),
                    4 => Some(Tool::RaiseScout),
                    5 => Some(Tool::BuildRoad),
                    _ => None,
                };
                want == Some(self.tool)
            }
            _ => false,
        };
        if already_open {
            return;
        }
        let Some(rect) = self.hud.tutorial_anchors.rect_for(target) else {
            return;
        };
        if !rect.is_positive() {
            return;
        }
        let t = self.start.elapsed().as_secs_f32();
        let pulse = 0.5 + 0.5 * (t * 5.0).sin();
        let painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Tooltip,
            egui::Id::new("tutorial_ui_callout"),
        ));
        let outer = rect.expand(3.0 + 3.5 * pulse);
        let inner = rect.expand(1.5);
        painter.rect_stroke(
            outer,
            8.0,
            Stroke::new(2.0, with_alpha(BRASS_BRIGHT, (80.0 + 130.0 * (1.0 - pulse)) as u8)),
        );
        painter.rect_stroke(
            inner,
            7.0,
            Stroke::new(2.2, with_alpha(BRASS_BRIGHT, (185.0 + 70.0 * pulse) as u8)),
        );
    }

    /// Paint pulsing brass compass rings + labels directly on the globe for the
    /// current tutorial step's targets.
    pub(super) fn paint_tutorial_globe_beacons(&self, painter: &egui::Painter, proj: &CameraProjector) {
        if !self.tutorial.active || self.tutorial.collapsed || self.is_observer() {
            return;
        }
        let beacons = self.tutorial.globe_beacons(&self.campaign);
        if beacons.is_empty() {
            return;
        }
        let t = self.start.elapsed().as_secs_f32();
        let s = self.settings.map_font_scale.clamp(0.85, 1.4);
        for (i, b) in beacons.iter().enumerate() {
            let Some(sp) = self.screen_with(proj, b.lat_rad, b.lon_rad) else {
                continue;
            };
            let phase = (t * 1.15 + i as f32 * 0.35).fract();
            let ring_r = 12.0 + 24.0 * phase;
            let ring_a = ((1.0 - phase) * 220.0) as u8;
            painter.circle_stroke(sp, ring_r, Stroke::new(2.2, with_alpha(BRASS_BRIGHT, ring_a)));
            painter.circle_stroke(sp, 11.5, Stroke::new(3.2, Color32::from_black_alpha(120)));
            painter.circle_stroke(sp, 11.5, Stroke::new(1.8, BRASS_BRIGHT));

            // Cardinal compass ticks around the beacon ring
            for (dx, dy) in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
                let p0 = sp + egui::vec2(dx * 13.5, dy * 13.5);
                let p1 = sp + egui::vec2(dx * 18.0, dy * 18.0);
                painter.line_segment([p0, p1], Stroke::new(1.6, BRASS_BRIGHT));
            }

            // Engraved pill caption above the beacon
            let g = painter.layout_no_wrap(b.label.clone(), font_bold(11.0 * s), TEXT_HEAD);
            let pad = egui::vec2(8.0, 3.0);
            let size = g.size() + pad * 2.0;
            let pill = Rect::from_center_size(sp + egui::vec2(0.0, -(23.0 + size.y * 0.5)), size);
            painter.rect(pill, 5.0, CARD_BG, Stroke::new(1.1, BRASS));
            painter.galley(pill.min + pad, g, TEXT_HEAD);
        }
    }
}
