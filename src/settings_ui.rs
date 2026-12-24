//! The settings window (`Cmd/Ctrl ,`).

use super::*;

/// Heading and boxed body of one group of settings.
fn group<R>(ui: &mut egui::Ui, glyph: &str, title: &str, add: impl FnOnce(&mut egui::Ui) -> R) -> R {
    ui.label(RichText::new(iconed(glyph, title)).bold().color(BRASS));
    ui.add_space(1.0);
    let out = well_frame(egui::Margin::symmetric(12.0, 9.0))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            add(ui)
        })
        .inner;
    ui.add_space(10.0);
    out
}

/// Slider followed by its value (right-to-left layout), on one center line.
fn plain_slider(ui: &mut egui::Ui, pct: &mut f32, lo: f32, hi: f32, step: f64) -> egui::Response {
    let s = scale_of(ui);
    let (r, _) = ui.allocate_exact_size(egui::vec2(40.0 * s, 20.0 * s), egui::Sense::hover());
    let resp = ui.add(egui::Slider::new(pct, lo..=hi).step_by(step).show_value(false));
    ui.painter().text(r.right_center(), Align2::RIGHT_CENTER, format!("{pct:.0}%"), font_bold(12.0 * s), TEXT_HEAD);
    resp
}

/// Percentage slider that commits on release: resizing the interface under a
/// moving pointer would make the handle run away from it.
fn percent_slider(ui: &mut egui::Ui, id: &str, value: f32, lo: f32, hi: f32) -> Option<f32> {
    let id = ui.id().with(id);
    let held = ui.data(|d| d.get_temp::<f32>(id));
    let mut pct = held.unwrap_or((value * 100.0).round());
    let resp = plain_slider(ui, &mut pct, lo * 100.0, hi * 100.0, 5.0);
    if resp.dragged() {
        ui.data_mut(|d| d.insert_temp(id, pct));
        return None;
    }
    if held.is_some() {
        ui.data_mut(|d| d.remove::<f32>(id));
    }
    (held.is_some() || resp.changed()).then_some((pct / 100.0).clamp(lo, hi))
}

/// A labelled size with named presets and a fine slider.
#[allow(clippy::too_many_arguments)]
fn size_row(ui: &mut egui::Ui, id: &str, label: &str, tip: &str, value: &mut f32, lo: f32, hi: f32, presets: &[(&str, f32)]) -> bool {
    let mut changed = false;
    toolbar(ui, |ui| {
        ui.label(RichText::new(label).color(TEXT_BODY)).on_hover_text(tip);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if let Some(v) = percent_slider(ui, id, *value, lo, hi) {
                *value = v;
                changed = true;
            }
        });
    });
    if !presets.is_empty() {
        let labels: Vec<String> = presets.iter().map(|p| p.0.to_string()).collect();
        let on = presets.iter().position(|p| (*value - p.1).abs() < 0.015);
        if let Some(k) = segmented_wide(ui, &format!("{id}_presets"), &labels, on) {
            *value = presets[k].1;
            changed = true;
        }
        ui.add_space(6.0);
    }
    changed
}

impl App {
    pub(super) fn settings_window(&mut self, ctx: &egui::Context) {
        if !self.hud.settings_open {
            return;
        }
        let screen = ctx.screen_rect();
        let s = self.settings.ui_font_scale.clamp(0.8, 1.8);
        let w = (560.0 * s).min(screen.width() - 80.0);
        let mut draft = self.settings.clone();
        let mut changed = false;
        let mut close = false;
        let score = self.music.as_ref().map(|p| (p.mood().label().to_string(), p.now_playing().unwrap_or_default()));
        let key = if cfg!(target_os = "macos") { "Cmd ," } else { "Ctrl ," };

        modal("settings_window").show(ctx, |ui| {
            ui.set_width(w);
            close = modal_header(ui, icon::GEAR, "Settings", Some(key));
            ui.spacing_mut().slider_width = (w * 0.34).clamp(140.0, 260.0);
            let body = egui::ScrollArea::vertical().id_source("settings_scroll").max_height(screen.height() - 190.0 * s.max(1.0));
            body.auto_shrink([false, true]).show(ui, |ui| {
                group(ui, icon::TEXT_AA, "Display and text", |ui| {
                    let modes: Vec<String> = DisplayMode::ALL.iter().map(|m| m.label().to_string()).collect();
                    let on = DisplayMode::ALL.iter().position(|m| *m == draft.display_mode);
                    toolbar(ui, |ui| {
                        ui.label(RichText::new("Window mode").color(TEXT_BODY));
                    });
                    if let Some(k) = segmented_wide(ui, "display_mode", &modes, on) {
                        draft.display_mode = DisplayMode::ALL[k];
                        changed = true;
                    }
                    ui.add_space(4.0);
                    changed |= ui
                        .checkbox(&mut draft.globe_msaa, "Extra-smooth globe (4× MSAA)")
                        .on_hover_text("Slightly cleaner ridgelines and distant rivers near the horizon, at a lower frame rate")
                        .changed();
                    ui.add_space(6.0);
                    let tip = "Panels, menus and windows";
                    changed |= size_row(ui, "ui_font", "Interface text", tip, &mut draft.ui_font_scale, UI_FONT_MIN, UI_FONT_MAX, UI_FONT_PRESETS);
                    let tip = "Cities, places and unit figures on the globe";
                    changed |= size_row(ui, "map_font", "Map labels", tip, &mut draft.map_font_scale, MAP_FONT_MIN, MAP_FONT_MAX, MAP_FONT_PRESETS);
                    let tip = "Scales the whole interface, spacing included";
                    changed |= size_row(ui, "ui_scale", "Interface scale", tip, &mut draft.ui_scale, UI_SCALE_MIN, UI_SCALE_MAX, &[]);
                    let modk = if cfg!(target_os = "macos") { "Cmd" } else { "Ctrl" };
                    ui.label(
                        RichText::new(format!("{modk} + and {modk} − change the text size anywhere. {modk} 0 resets it.")).small().color(TEXT_DIM),
                    );
                });
                group(ui, icon::MUSIC_NOTES, "Audio", |ui| {
                    toolbar(ui, |ui| {
                        let mut on = !draft.music_muted;
                        if ui.checkbox(&mut on, "Play music").changed() {
                            draft.music_muted = !on;
                            changed = true;
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let mut vol = (draft.music_volume * 100.0).round();
                            if ui.add_enabled_ui(on, |ui| plain_slider(ui, &mut vol, 0.0, 100.0, 1.0)).inner.changed() {
                                draft.music_volume = (vol / 100.0).clamp(0.0, 1.0);
                                changed = true;
                            }
                        });
                    });
                    let line = match &score {
                        Some((mood, cue)) if !cue.is_empty() => format!("Now playing {cue} ({mood})"),
                        Some((mood, _)) => format!("Mood: {mood}"),
                        None => "Music is unavailable on this device.".to_string(),
                    };
                    ui.label(RichText::new(line).small().color(TEXT_DIM));
                    ui.add_space(4.0);
                    toolbar(ui, |ui| {
                        let mut on = !draft.sfx_muted;
                        if ui.checkbox(&mut on, "Sound effects").changed() {
                            draft.sfx_muted = !on;
                            changed = true;
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let mut vol = (draft.sfx_volume * 100.0).round();
                            if ui.add_enabled_ui(on, |ui| plain_slider(ui, &mut vol, 0.0, 100.0, 1.0)).inner.changed() {
                                draft.sfx_volume = (vol / 100.0).clamp(0.0, 1.0);
                                changed = true;
                            }
                        });
                    });
                });
                group(ui, icon::MAP_TRIFOLD, "On the map", |ui| {
                    ui.columns(2, |cols| {
                        let mut boxes = |ui: &mut egui::Ui, list: Vec<(&mut bool, &str)>| {
                            for (v, label) in list {
                                changed |= ui.checkbox(v, label).changed();
                            }
                        };
                        boxes(
                            &mut cols[0],
                            vec![
                                (&mut draft.show_sea_overlay, "Sea control"),
                                (&mut draft.show_shipping_lanes, "Shipping lanes"),
                                (&mut draft.show_roads, "Roads and railways"),
                                (&mut draft.show_rivers, "Rivers"),
                                (&mut draft.show_coasts, "Coastlines"),
                            ],
                        );
                        boxes(
                            &mut cols[1],
                            vec![
                                (&mut draft.show_borders, "Modern borders"),
                                (&mut draft.show_place_names, "Place names"),
                                (&mut draft.show_realm_names, "Realm names"),
                            ],
                        );
                    });
                });
                group(ui, icon::LAYOUT, "Panels", |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing.x = 16.0;
                        changed |= ui.checkbox(&mut draft.show_outliner, "Forces list").changed();
                        changed |= ui.checkbox(&mut draft.show_event_ticker, "Event log").changed();
                        changed |= ui.checkbox(&mut draft.show_threat_board, "Threats").changed();
                    });
                });
                group(ui, icon::BELL_RINGING, "Pause for danger", |ui| {
                    changed |= ui.checkbox(&mut draft.pause_on_siege, "When a siege begins, a city falls or war is declared on you").changed();
                    changed |= ui.checkbox(&mut draft.pause_on_invasion, "When an enemy army marches on your cities").changed();
                });
                group(ui, icon::FLOPPY_DISK, "Autosave and diagnostics", |ui| {
                    toolbar(ui, |ui| {
                        ui.label(RichText::new("Rolling autosave (keeps last 3)").color(TEXT_BODY));
                    });
                    let labels: Vec<String> = AUTOSAVE_PRESETS.iter().map(|(l, _)| (*l).to_string()).collect();
                    let on = AUTOSAVE_PRESETS.iter().position(|(_, d)| *d == draft.autosave_days);
                    if let Some(k) = segmented_wide(ui, "autosave_days", &labels, on) {
                        draft.autosave_days = AUTOSAVE_PRESETS[k].1;
                        changed = true;
                    }
                    ui.add_space(4.0);
                    changed |= ui
                        .checkbox(&mut draft.autosave_on_exit, "Autosave when quitting or leaving an active campaign")
                        .changed();
                    changed |= ui
                        .checkbox(&mut draft.session_telemetry, "Record continuous session logs for debugging")
                        .on_hover_text("Writes events.jsonl and periodic snapshots to the user runs folder. F12 reports always work even when off.")
                        .changed();
                    ui.label(
                        RichText::new(format!("Saves folder: {}", paths::saves_dir().display()))
                            .small()
                            .color(TEXT_DIM),
                    );
                });
            });
            ui.add_space(4.0);
            rule(ui);
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                if ui.button("Reset text sizes").clicked() {
                    draft.reset_typography();
                    changed = true;
                }
                let is_drill = self.campaign.is_tactics_drill();
                let tut_lbl = if self.campaign.is_tutorial() {
                    "Restart tutorial"
                } else if is_drill {
                    "Restart drill"
                } else {
                    "Replay field guide"
                };
                let tut_tip = if self.campaign.is_tutorial() {
                    "Restart the 10-stage interactive tutorial from Stage 1"
                } else if is_drill {
                    "Reset this warfighting tactics drill to its starting positions"
                } else {
                    "Show the 5-step onboarding guide again"
                };
                if ui.button(tut_lbl).on_hover_text(tut_tip).clicked() {
                    if self.campaign.is_tutorial() {
                        self.guided_tutorial.restart();
                        self.campaign.set_tutorial_peace_guard(true);
                    } else if let Some(d) = self.campaign.tactics_drill() {
                        self.hud.settings_open = false;
                        self.start_campaign_as(d.theater_id(), 0);
                        return;
                    } else {
                        draft.tutorial_completed = false;
                        self.tutorial.restart();
                        changed = true;
                    }
                }
                if ui.button("Reset everything").on_hover_text("Restore every setting to its default").clicked() {
                    draft = Settings::default();
                    changed = true;
                }
            });
        });
        if changed {
            self.settings = draft;
            self.apply_all_settings(ctx);
        }
        if close {
            self.hud.settings_open = false;
        }
    }
}
