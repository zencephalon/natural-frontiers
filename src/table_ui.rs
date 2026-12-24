//! Multiplayer panels: the lobby, the table roster, chat and map pings.

use super::start_ui::{big_button, nation_row, side_panel_frame, side_panel_w};
use super::*;

/// Private messages and pings, wherever they appear.
const WHISPER: Color32 = MERGE;

/// Floating panel that is neither modal nor pinned: roster and chat.
fn side_card(id: &str) -> egui::Window<'static> {
    egui::Window::new(id.to_owned()).id(egui::Id::new(id.to_owned())).title_bar(false).collapsible(false).resizable(false).frame(card_frame(
        CARD_BG,
        BRASS_DIM,
        egui::Margin::same(11.0),
    ))
}

fn card_title(ui: &mut egui::Ui, glyph: &str, title: &str) -> bool {
    let s = scale_of(ui);
    let mut close = false;
    ui.horizontal(|ui| {
        ui.label(RichText::new(glyph).font(font_icon(14.0 * s)).color(BRASS));
        ui.label(RichText::new(title).font(font_display(15.0 * s)).color(TEXT_HEAD));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            close = icon_button(ui, icon::X, "Close").clicked();
        });
    });
    rule(ui);
    ui.add_space(3.0);
    close
}

/// Invite text with a copy button. Returns true when it was copied.
fn invite_row(ui: &mut egui::Ui, join_info: &str) -> bool {
    let mut copied = false;
    well_frame(egui::Margin::symmetric(10.0, 6.0)).show(ui, |ui| {
        toolbar(ui, |ui| {
            ui.label(RichText::new("Invite").small().color(TEXT_DIM));
            ui.label(RichText::new(short_join_info(join_info)).bold().color(BRASS_BRIGHT))
                .on_hover_text("Copy gives the full invite to send to friends");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if action_button(ui, true, icon::COPY, "Copy", "", TEXT_HEAD).clicked() {
                    ui.output_mut(|o| o.copied_text = join_info.to_string());
                    copied = true;
                }
            });
        });
    });
    copied
}

impl App {
    /// Left panel while the table gathers: invite, rules, players and realms.
    pub(super) fn lobby_panel(&mut self, ctx: &egui::Context) {
        let s = self.settings.ui_font_scale;
        let is_host = matches!(self.net, NetSession::Host(_));
        let mut copied = false;
        let mut claim_polity: Option<Option<usize>> = None;
        let mut toggle_ready: Option<bool> = None;
        let mut update_rules: Option<LobbyRules> = None;
        let mut start_match = false;
        let mut leave = false;
        let (join_info, lobby, my_pid) = match &self.net {
            NetSession::Host(h) => (h.join_info().to_string(), Some(h.lobby.clone()), Some(HOST_PLAYER_ID)),
            NetSession::Client(cl) => (cl.target_addr.clone(), cl.lobby.clone(), cl.my_player_id),
            NetSession::Offline => (String::new(), None, None),
        };

        let panel = egui::SidePanel::left("mp_lobby_panel").resizable(false).exact_width(side_panel_w(ctx, s));
        panel.frame(side_panel_frame()).show(ctx, |ui| {
            ui.horizontal(|ui| {
                let title = if is_host { "Your table" } else { "The table" };
                ui.label(RichText::new(title).font(font_display(25.0 * s)).color(TEXT_HEAD));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    leave = action_button(ui, true, icon::SIGN_OUT, "Leave", "", BAD).clicked();
                    if action_button(ui, true, icon::CHAT_CIRCLE_TEXT, "Chat", "", TEXT_HEAD).clicked() {
                        self.mp.chat_open = !self.mp.chat_open;
                    }
                });
            });
            ui.add_space(2.0);
            rule(ui);
            ui.add_space(6.0);
            copied = invite_row(ui, &join_info);
            let Some(lobby) = lobby else {
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(RichText::new("Reaching the host").color(TEXT_BODY));
                });
                return;
            };

            let me_ready = lobby.players.iter().find(|p| Some(p.player_id) == my_pid).map(|p| p.ready);
            let scroll_h = (ui.available_height() - 78.0 * s).max(140.0);
            egui::ScrollArea::vertical().id_source("mp_lobby_scroll").max_height(scroll_h).auto_shrink([false, false]).show(ui, |ui| {
                let mut rules = lobby.rules.clone();
                ui.add_space(6.0);
                ui.label(eyebrow("Rules"));
                ui.label(RichText::new(format!("{}, {} era", rules.theater, rules.era.short_label())).bold().color(TEXT_HEAD));
                if is_host {
                    let row = |ui: &mut egui::Ui, id: &str, label: &str, tip: &str, options: [&str; 2], on: usize| {
                        ui.label(RichText::new(label).small().color(TEXT_DIM)).on_hover_text(tip);
                        segmented_wide(ui, id, &options.map(String::from), Some(on))
                    };
                    let modes = [PauseQuorumMode::Majority, PauseQuorumMode::Unanimous];
                    let on = (rules.pause_quorum == modes[1]) as usize;
                    if let Some(k) = row(ui, "mp_pause", "Pausing takes", "How many players must agree", ["Most players", "Everyone"], on) {
                        rules.pause_quorum = modes[k];
                        update_rules = Some(rules.clone());
                    }
                    let speeds = [SpeedRule::LowestRequested, SpeedRule::HostLocked];
                    let on = (rules.speed_rule == speeds[1]) as usize;
                    if let Some(k) = row(ui, "mp_speed", "Game speed follows", "Who decides how fast days pass", ["The slowest vote", "The host"], on)
                    {
                        rules.speed_rule = speeds[k];
                        update_rules = Some(rules.clone());
                    }
                    ui.add_space(2.0);
                    if ui.checkbox(&mut rules.fog_enabled, "Fog of war hides enemy forces").changed() {
                        update_rules = Some(rules);
                    }
                } else {
                    let fog = if rules.fog_enabled { "Fog of war is on" } else { "Fog of war is off" };
                    let pause = if rules.pause_quorum == PauseQuorumMode::Unanimous { "everyone" } else { "most players" };
                    ui.label(RichText::new(format!("{fog}. Pausing takes {pause}.")).small().color(TEXT_DIM));
                }

                ui.add_space(10.0);
                ui.label(eyebrow(format!("Players  {}", lobby.players.len())));
                let scen = natural_frontiers::campaign::scenario_info(&lobby.rules.theater);
                for pl in &lobby.players {
                    let realm = pl.claimed_polity.and_then(|pid| scen.nations.get(pid));
                    let place = realm.map_or(if scen.is_custom { "places in secret" } else { "no realm yet" }, |n| n.name);
                    let (word, col) = if !pl.connected {
                        ("Offline", BAD)
                    } else if pl.ready {
                        ("Ready", GOOD)
                    } else {
                        ("Waiting", TEXT_DIM)
                    };
                    let name = format!("{}, {place}", pl.name);
                    let tint = realm.map_or(TEXT_DIM, |n| c32(n.color, 1.0));
                    ListRow { glyph: icon::SHIELD, tint, name: &name, status: word, status_col: col, ..Default::default() }.show(ui);
                }

                if !scen.is_custom && !scen.nations.is_empty() {
                    ui.add_space(10.0);
                    ui.label(eyebrow("Claim a realm"));
                    ui.spacing_mut().item_spacing.y = 2.0;
                    for n in &scen.nations {
                        let owner = lobby.players.iter().find(|p| p.claimed_polity == Some(n.index));
                        let mine = owner.is_some_and(|p| Some(p.player_id) == my_pid);
                        let taken = owner.filter(|_| !mine).map(|p| p.name.as_str());
                        if nation_row(ui, n, mine, taken) {
                            claim_polity = Some((!mine).then_some(n.index));
                        }
                    }
                }
            });
            ui.add_space(8.0);
            if is_host {
                start_match = big_button(ui, icon::PLAY, "Start the match").clicked();
                ui.vertical_centered(|ui| ui.label(RichText::new("Unclaimed realms go to the AI.").small().color(TEXT_DIM)));
            } else if let Some(ready) = me_ready {
                let (glyph, label) = if ready { (icon::X_CIRCLE, "Not ready after all") } else { (icon::CHECK_CIRCLE, "I am ready") };
                if big_button(ui, glyph, label).clicked() {
                    toggle_ready = Some(!ready);
                }
                ui.vertical_centered(|ui| ui.label(RichText::new("The host starts the match.").small().color(TEXT_DIM)));
            }
        });

        if copied {
            self.set_toast("Invite copied", true);
        }
        if let Some(rules) = update_rules {
            if let NetSession::Host(h) = &mut self.net {
                h.update_rules(rules);
            }
        }
        if let Some(pol) = claim_polity {
            let res = match &mut self.net {
                NetSession::Host(h) => h.local_claim_polity(pol),
                NetSession::Client(cl) => cl.claim_polity(pol),
                NetSession::Offline => Ok(()),
            };
            if let Err(e) = res {
                self.set_toast(e, false);
            }
        }
        if let Some(rdy) = toggle_ready {
            if let NetSession::Client(cl) = &self.net {
                if let Err(e) = cl.set_ready(rdy) {
                    self.set_toast(e, false);
                }
            }
        }
        if start_match {
            let pending_save = self.mp.pending_host_save.take();
            if let NetSession::Host(h) = &mut self.net {
                if let Some((saved_state, saved_snap)) = pending_save {
                    self.era = saved_state.era;
                    self.theater = saved_state.theater;
                    self.campaign = saved_state.campaign;
                    self.snapshot = saved_snap.clone().unwrap_or_default();
                    self.pending_seed = saved_snap;
                } else {
                    let theater = h.lobby.rules.theater.clone();
                    let era = h.lobby.rules.era;
                    self.era = era;
                    self.theater = theater.clone();
                    self.campaign = Campaign::new(&self.world, era, &theater);
                    self.snapshot = FieldSnapshot::new();
                    self.pending_seed = None;
                }
                self.sim_clock.reset();
                self.alert_tracker.reset();
                match h.start_match(&mut self.campaign, &self.world, &self.snapshot) {
                    Ok(SessionPhase::Placement) => {
                        self.screen = Screen::Playing;
                        self.paused = true;
                        self.set_toast("Click the globe to choose your capital in secret", true);
                    }
                    Ok(SessionPhase::Playing) => {
                        self.screen = Screen::Playing;
                        self.paused = h.pause.paused;
                        self.speed = h.lobby.active_speed;
                        self.player_idx = h.local_polity().unwrap_or(0);
                        self.needs_warmup = true;
                        self.ribbons_dirty = true;
                        self.set_toast("The match has begun. Press Space to vote to resume.", true);
                    }
                    Ok(_) => {}
                    Err(e) => self.set_toast(e, false),
                }
            }
        }
        if leave {
            self.leave_multiplayer_table();
        }
    }

    /// Who sits at the table, how they voted, and who the AI stands in for.
    pub(super) fn mp_roster_window(&mut self, ctx: &egui::Context) {
        if !self.mp.roster_open || !self.is_mp() {
            return;
        }
        let is_host = matches!(self.net, NetSession::Host(_));
        let (lobby, pause, join_info) = match &self.net {
            NetSession::Host(h) => (Some(h.lobby.clone()), h.pause.clone(), h.join_info().to_string()),
            NetSession::Client(cl) => (cl.lobby.clone(), cl.pause.clone(), cl.target_addr.clone()),
            NetSession::Offline => return,
        };
        let s = self.settings.ui_font_scale;
        let mut toggle_caretaker: Option<(natural_frontiers::campaign::PlayerId, bool)> = None;
        let (mut close, mut do_leave, mut copied) = (false, false, false);
        // Sit left of the outliner when it is open.
        let screen = ctx.screen_rect();
        let right = if self.hud.outliner_left < screen.right() { screen.right() - self.hud.outliner_left + 10.0 } else { 14.0 };
        let win = side_card("mp_roster").anchor(Align2::RIGHT_TOP, [-right, self.top_bar_h() + 10.0]);
        win.show(ctx, |ui| {
            ui.set_width(270.0 * s);
            close = card_title(ui, icon::USERS_THREE, "Table");
            copied = invite_row(ui, &join_info);
            if let Some(reason) = &pause.reason {
                ui.label(RichText::new(reason).small().color(WARN));
            }
            if let Some(g) = pause.disconnect_grace_secs {
                ui.label(RichText::new(format!("Waiting {:.0} s for a lost player", g.ceil())).small().color(BAD));
            }
            ui.add_space(4.0);
            for pl in lobby.iter().flat_map(|l| &l.players) {
                ui.horizontal(|ui| {
                    let tint = pl.claimed_polity.and_then(|p| self.campaign.polities.get(p)).map_or(TEXT_DIM, |p| c32(p.color, 1.0));
                    crest(ui, 6.5 * s, tint);
                    ui.label(RichText::new(&pl.name).bold().color(TEXT_HEAD));
                    let realm = pl.claimed_polity.map_or("watching", |pid| self.campaign.polity_name(pid));
                    ui.label(RichText::new(realm).small().color(TEXT_DIM));
                    if !pl.connected {
                        chip(ui, "offline", BAD);
                    } else if pl.ai_caretaker {
                        chip(ui, "AI stands in", WARN);
                    }
                    if pause.has_voted(pl.player_id) {
                        chip(ui, if pause.paused { "votes to resume" } else { "votes to pause" }, GOOD);
                    }
                    if is_host && pl.player_id != HOST_PLAYER_ID {
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let (glyph, tip) = if pl.ai_caretaker {
                                (icon::USER, "Give the realm back to this player")
                            } else {
                                (icon::ROBOT, "Let the AI lead this realm for now")
                            };
                            if icon_button(ui, glyph, tip).clicked() {
                                toggle_caretaker = Some((pl.player_id, !pl.ai_caretaker));
                            }
                        });
                    }
                });
            }
            ui.add_space(6.0);
            let id = ui.id().with("leave_table");
            do_leave = confirm_button(ui, id, true, icon::SIGN_OUT, "Leave table", "Confirm leaving", BAD).1;
        });
        if close {
            self.mp.roster_open = false;
        }
        if copied {
            self.set_toast("Invite copied", true);
        }
        if let (Some((pid, en)), NetSession::Host(h)) = (toggle_caretaker, &mut self.net) {
            h.set_ai_caretaker(pid, en, &mut self.campaign);
        }
        if do_leave {
            self.leave_multiplayer_table();
        }
    }

    /// Table chat, private threads and map pings.
    pub(super) fn mp_chat_window(&mut self, ctx: &egui::Context) {
        if !self.mp.chat_open || !self.is_mp() {
            return;
        }
        type Pid = natural_frontiers::campaign::PlayerId;
        let (me, lobby, messages, pings, spectator_all): (Option<Pid>, _, Vec<ChatMessage>, Vec<(MapPing, f32)>, bool) = match &self.net {
            NetSession::Host(h) => (Some(HOST_PLAYER_ID), Some(h.lobby.clone()), h.chat_log.clone(), h.active_pings.clone(), h.spectator_host),
            NetSession::Client(cl) => (cl.my_player_id, cl.lobby.clone(), cl.chat_log.clone(), cl.active_pings.clone(), false),
            NetSession::Offline => return,
        };
        let s = self.settings.ui_font_scale;
        let (mut close, mut send_now) = (false, false);
        let mut jump_to: Option<(f32, f32)> = None;
        let mut new_channel: Option<ChatChannel> = None;
        let private = matches!(self.mp.chat_channel, ChatChannel::Private(_));

        // The inspector owns the bottom-left corner, so stand beside it.
        let (corner, x) = if self.screen == Screen::Lobby {
            (Align2::RIGHT_BOTTOM, -14.0)
        } else if self.selection == Selection::None {
            (Align2::LEFT_BOTTOM, 14.0)
        } else {
            (Align2::LEFT_BOTTOM, self.hud.inspector_right + 10.0)
        };
        side_card("mp_chat").anchor(corner, [x, -14.0]).show(ctx, |ui| {
            ui.set_width((if spectator_all { 420.0 } else { 330.0 }) * s);
            close = card_title(ui, icon::CHAT_CIRCLE_TEXT, if spectator_all { "Diplomacy Feed (All + DMs)" } else { "Chat" });
            ui.horizontal_wrapped(|ui| {
                if ui.add(option_button(if spectator_all { "All + DMs" } else { "Everyone" }, !private)).clicked() {
                    new_channel = Some(ChatChannel::Table);
                }
                let (Some(me), Some(lobby)) = (me, &lobby) else { return };
                for pl in lobby.players.iter().filter(|p| p.player_id != me) {
                    let on = matches!(&self.mp.chat_channel, ChatChannel::Private(ms) if ms.contains(&pl.player_id));
                    let b = ui.add(option_button(iconed(icon::LOCK_SIMPLE, &pl.name), on));
                    if b.on_hover_text("Add to or remove from a private thread").clicked() {
                        let mut ms = match &self.mp.chat_channel {
                            ChatChannel::Private(ms) => ms.clone(),
                            ChatChannel::Table => vec![me],
                        };
                        if on {
                            ms.retain(|&id| id != pl.player_id);
                        } else {
                            ms.push(pl.player_id);
                        }
                        ms.push(me);
                        ms.sort();
                        ms.dedup();
                        new_channel = Some(if ms.len() <= 1 { ChatChannel::Table } else { ChatChannel::Private(ms) });
                    }
                }
            });
            if private {
                ui.label(RichText::new("Only the players picked above can read this thread.").small().color(WHISPER));
            }
            let here: Vec<&MapPing> = pings.iter().map(|(p, _)| p).filter(|p| p.channel == self.mp.chat_channel).collect();
            if !here.is_empty() {
                ui.horizontal_wrapped(|ui| {
                    for p in here {
                        let b = ui.add(tinted_button(
                            iconed(icon::MAP_PIN, format!("{}: {}", p.from_name, p.label)),
                            if private { WHISPER } else { BRASS },
                        ));
                        if b.on_hover_text("Show on the map").clicked() {
                            jump_to = Some((p.lat, p.lon));
                        }
                    }
                });
            }
            ui.add_space(4.0);
            well_frame(egui::Margin::same(8.0)).show(ui, |ui| {
                let h = if spectator_all { 260.0 } else { 170.0 };
                let feed = egui::ScrollArea::vertical().id_source("mp_chat_feed").max_height(h * s).min_scrolled_height(h * s);
                feed.auto_shrink([false, false]).stick_to_bottom(true).show(ui, |ui| {
                    let mut empty = true;
                    let show_all = spectator_all && !private;
                    for m in messages.iter().filter(|m| show_all || m.channel == self.mp.chat_channel) {
                        empty = false;
                        let col =
                            m.from_polity.and_then(|pid| self.campaign.polities.get(pid)).map_or(TEXT_HEAD, |p| c32(lighten(p.color, 0.35), 1.0));
                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new(format!("D{:.0}", m.sim_day)).small().color(TEXT_DIM));
                            if let ChatChannel::Private(members) = &m.channel {
                                let names: Vec<&str> = members
                                    .iter()
                                    .filter(|&&id| id != m.from)
                                    .filter_map(|&id| lobby.as_ref().and_then(|l| l.players.iter().find(|p| p.player_id == id)).map(|p| p.name.as_str()))
                                    .collect();
                                let tag = if names.is_empty() {
                                    "[DM]".to_string()
                                } else {
                                    format!("[DM -> {}]", names.join(", "))
                                };
                                ui.label(RichText::new(tag).small().color(WHISPER));
                            }
                            ui.label(RichText::new(&m.from_name).bold().color(col)).on_hover_text(format!("Day {:.0}", m.sim_day));
                            ui.label(RichText::new(&m.text).color(TEXT_BODY));
                        });
                    }
                    if empty {
                        let text = if private { "Nothing said here yet." } else { "Quiet so far. Alt click the globe to point something out." };
                        ui.label(RichText::new(text).small().color(TEXT_DIM));
                    }
                });
            });
            ui.add_space(4.0);
            toolbar(ui, |ui| {
                let on = self.mp.ping_mode;
                if ui.add(option_button(icon::MAP_PIN, on)).on_hover_text("Point at a place on the globe (or Alt click it)").clicked() {
                    self.mp.ping_mode = !on;
                    if !on {
                        self.set_toast("Click the globe to point out a place", true);
                    }
                }
                let edit = egui::TextEdit::singleline(&mut self.mp.chat_draft)
                    .hint_text(placeholder(if private { "Whisper" } else { "Say something" }))
                    .margin(egui::Margin::symmetric(7.0, 4.0))
                    .desired_width((ui.available_width() - 62.0 * s).max(80.0));
                let resp = ui.add(edit);
                if resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                    send_now = true;
                    resp.request_focus();
                }
                send_now |= ui.button("Send").clicked();
            });
        });

        if close {
            self.mp.chat_open = false;
        } else {
            self.mp.chat_unread = 0;
        }
        if let Some(ch) = new_channel {
            self.mp.chat_channel = ch;
        }
        if let Some((la, lo)) = jump_to {
            self.focus_on(la, lo);
        }
        if send_now && !self.mp.chat_draft.trim().is_empty() {
            let text = std::mem::take(&mut self.mp.chat_draft);
            let ch = self.mp.chat_channel.clone();
            let day = self.campaign.sim_days as f32;
            let res = match &mut self.net {
                NetSession::Host(h) => {
                    h.local_send_chat(ch, text, day);
                    Ok(())
                }
                NetSession::Client(cl) => cl.send_chat(ch, text),
                NetSession::Offline => Ok(()),
            };
            if let Err(e) = res {
                self.set_toast(format!("Message not sent: {e}"), false);
            }
        }
    }

    /// Active pings for this player's channels, as pulsing rings on the globe.
    pub(super) fn paint_mp_pings(&self, painter: &egui::Painter, rect: Rect) {
        let pings: &[(MapPing, f32)] = match &self.net {
            NetSession::Host(h) => &h.active_pings,
            NetSession::Client(cl) => &cl.active_pings,
            NetSession::Offline => return,
        };
        let proj = self.camera.projector(rect);
        for (ping, age) in pings {
            let Some(sp) = self.screen_with(&proj, ping.lat, ping.lon) else { continue };
            let fade = (1.0 - (*age / MAP_PING_TTL_SECS)).clamp(0.0, 1.0);
            let private = matches!(ping.channel, ChatChannel::Private(_));
            let base = if private { WHISPER } else { BRASS_BRIGHT };
            let phase = (*age * 2.4).fract();
            painter.circle_stroke(sp, 10.0 + phase * 26.0, Stroke::new(2.0_f32, with_alpha(base, ((1.0 - phase) * fade * 220.0) as u8)));
            painter.circle_stroke(sp, 6.5, Stroke::new(1.8_f32, with_alpha(base, (fade * 235.0) as u8)));
            painter.circle_filled(sp, 3.0, with_alpha(base, (fade * 235.0) as u8));
            let text = format!("{}: {}", ping.from_name, ping.label);
            let text = if private { iconed(icon::LOCK_SIMPLE, text) } else { text };
            let f = font_bold(self.settings.ui_pt(11.5));
            halo_text(painter, sp + egui::vec2(12.0, -20.0), &text, f, with_alpha(base, (fade * 255.0) as u8), (fade * 150.0) as u8);
        }
    }
}
