//! Authoritative Listen-Server host runtime (`HostSession`).
//!
//! Manages the lobby roster, reconnect tokens, simultaneous blind capital
//! placement, quorum pause/resume voting, speed governance, per-peer fog-filtered
//! `PolityView` / `FogFieldTracker` streams, and scoped Table/DM chat & pings.

use crate::campaign::{Campaign, PlacementPin, PlayerId, PLACEMENT_MIN_SEP_KM};
use crate::continuum::ContinuumWorld;
use crate::gpu_sim::FieldSnapshot;
use crate::net::protocol::{
    ChatChannel, ChatMessage, ClientMsg, LobbyPlayer, LobbyRules, LobbySnapshot, MapPing, PauseTransition,
    PauseVoteState, ServerMsg, SessionPhase, SpeedRule, MAX_CHAT_CHARS, PROTOCOL_VERSION,
};
use crate::net::transport::{HostEndpoint, HostNetEvent, PeerId};
use crate::net::view::{FogFieldTracker, PolityView, StateDelta};
use std::collections::HashMap;
use std::time::{SystemTime, UNIX_EPOCH};

/// Host player always owns `PlayerId(1)`.
pub const HOST_PLAYER_ID: PlayerId = PlayerId(1);
/// Map ping visibility lifetime (real seconds).
pub const MAP_PING_TTL_SECS: f32 = 10.0;

struct PeerRecord {
    player_id: PlayerId,
    peer_id: Option<PeerId>,
    reconnect_token: u64,
    last_view: Option<PolityView>,
    field_tracker: FogFieldTracker,
}

/// Summary returned by [`HostSession::poll`] each frame for the host's local HUD.
#[derive(Default)]
pub struct HostPollResult {
    pub sources_dirty: bool,
    pub ribbons_dirty: bool,
    pub entered_playing: bool,
    pub toasts: Vec<(String, bool)>,
    pub new_chat_count: usize,
}

pub struct HostSession {
    endpoint: HostEndpoint,
    pub lobby: LobbySnapshot,
    pub pause: PauseVoteState,
    pub spectator_host: bool,
    pub resume_countdown_secs: f32,
    peers: Vec<PeerRecord>,
    peer_to_player: HashMap<PeerId, PlayerId>,
    next_player_num: u32,
    next_chat_id: u64,
    next_ping_id: u64,
    token_rng: u64,
    pub chat_log: Vec<ChatMessage>,
    pub active_pings: Vec<(MapPing, f32)>,
    /// Optional `(polity_id, player_name)` map loaded from a saved multiplayer match.
    saved_slots: Vec<(usize, String)>,
}

impl HostSession {
    pub fn new(endpoint: HostEndpoint, host_name: String, rules: LobbyRules, saved_slots: Vec<(usize, String)>) -> Self {
        let seed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0xCAFE_BABEu64, |d| d.as_nanos() as u64);
        let pause = PauseVoteState::new(true, rules.pause_quorum);
        let clean_name = sanitize_name(&host_name, "Host");
        let saved_claim = saved_slots
            .iter()
            .find(|(_, n)| n.eq_ignore_ascii_case(&clean_name))
            .map(|&(pid, _)| pid);

        let host_player = LobbyPlayer {
            player_id: HOST_PLAYER_ID,
            name: clean_name,
            claimed_polity: saved_claim,
            ready: true,
            connected: true,
            ai_caretaker: false,
            requested_speed: 1.0,
        };
        let lobby = LobbySnapshot {
            phase: SessionPhase::Lobby,
            rules,
            players: vec![host_player],
            active_speed: 1.0,
        };
        Self {
            endpoint,
            lobby,
            pause,
            spectator_host: false,
            resume_countdown_secs: crate::net::protocol::RESUME_COUNTDOWN_SECS,
            peers: Vec::new(),
            peer_to_player: HashMap::new(),
            next_player_num: 2,
            next_chat_id: 1,
            next_ping_id: 1,
            token_rng: seed ^ 0x9E37_79B9_7F4A_7C15,
            chat_log: Vec::new(),
            active_pings: Vec::new(),
            saved_slots,
        }
    }

    pub fn join_info(&self) -> &str {
        &self.endpoint.join_info
    }

    pub fn room_code(&self) -> Option<&str> {
        self.endpoint.room_code.as_deref()
    }

    pub fn local_polity(&self) -> Option<usize> {
        self.lobby
            .players
            .iter()
            .find(|p| p.player_id == HOST_PLAYER_ID)
            .and_then(|p| p.claimed_polity)
    }

    /// Snapshot of `(polity_id, player_name)` for persisting in `SaveState`.
    pub fn player_slots(&self) -> Vec<(usize, String)> {
        self.lobby
            .players
            .iter()
            .filter_map(|p| p.claimed_polity.map(|pid| (pid, p.name.clone())))
            .collect()
    }

    /// Configure this host as a pure spectator (no claimed polity, excluded
    /// from agent ready-quorum, omniscient chat log, short resume countdown).
    pub fn enable_spectator_host(&mut self) {
        self.spectator_host = true;
        self.resume_countdown_secs = 0.25;
        if let Some(host_pl) = self.lobby.players.iter_mut().find(|p| p.player_id == HOST_PLAYER_ID) {
            host_pl.claimed_polity = None;
            host_pl.ready = true;
        }
        self.broadcast_lobby();
    }

    /// Number of connected remote players who have claimed a polity and marked ready.
    pub fn ready_remote_count(&self) -> usize {
        self.lobby
            .players
            .iter()
            .filter(|p| p.player_id != HOST_PLAYER_ID && p.connected && p.claimed_polity.is_some() && p.ready)
            .count()
    }

    /// Force-pause the table at a simulation pulse boundary and clear ready votes.
    pub fn force_pause_for_pulse(&mut self, reason: String) {
        self.pause.paused = true;
        self.pause.pause_votes.clear();
        self.pause.resume_votes.clear();
        self.pause.resume_countdown_secs = None;
        self.pause.reason = Some(reason);
        self.broadcast_pause();
    }

    /// Send a fresh `FullSync` (including current fog-masked field snapshot) to all connected peers.
    pub fn broadcast_full_sync_all(&mut self, campaign: &Campaign, snap: &FieldSnapshot) {
        for idx in 0..self.peers.len() {
            self.send_full_sync_to(idx, campaign, snap);
        }
    }

    pub fn active_human_ids(&self) -> Vec<PlayerId> {
        self.lobby
            .players
            .iter()
            .filter(|p| p.connected && !p.ai_caretaker && !(self.spectator_host && p.player_id == HOST_PLAYER_ID))
            .map(|p| p.player_id)
            .collect()
    }

    fn next_token(&mut self) -> u64 {
        let mut x = self.token_rng;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.token_rng = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D) | 1
    }

    pub fn update_rules(&mut self, rules: LobbyRules) {
        if self.lobby.phase != SessionPhase::Lobby {
            return;
        }
        self.pause.quorum_mode = rules.pause_quorum;
        self.lobby.rules = rules;
        self.recompute_speed();
        self.broadcast_lobby();
    }

    pub fn local_claim_polity(&mut self, polity: Option<usize>) -> Result<(), String> {
        self.claim_polity_inner(HOST_PLAYER_ID, polity)?;
        self.broadcast_lobby();
        Ok(())
    }

    pub fn local_toggle_pause(&mut self) -> PauseTransition {
        if self.spectator_host {
            self.pause.paused = !self.pause.paused;
            self.pause.pause_votes.clear();
            self.pause.resume_votes.clear();
            self.pause.resume_countdown_secs = None;
            self.pause.reason = if self.pause.paused {
                Some("Paused by spectator".into())
            } else {
                None
            };
            self.broadcast_pause();
            return if self.pause.paused {
                PauseTransition::PausedByQuorum
            } else {
                PauseTransition::ResumedByQuorum
            };
        }
        let active = self.active_human_ids();
        let tr = self.pause.toggle_vote(HOST_PLAYER_ID, &active);
        self.broadcast_pause();
        tr
    }

    pub fn local_request_speed(&mut self, speed: f32) {
        self.set_requested_speed(HOST_PLAYER_ID, speed);
    }

    pub fn local_submit_pin(&mut self, campaign: &mut Campaign, world: &ContinuumWorld, lat: f32, lon: f32) -> Result<(f32, f32), String> {
        let pos = campaign.submit_placement_pin(world, HOST_PLAYER_ID, lat, lon)?;
        self.broadcast_placement(campaign);
        Ok(pos)
    }

    pub fn local_set_placement_ready(
        &mut self,
        campaign: &mut Campaign,
        world: &ContinuumWorld,
        snap: &FieldSnapshot,
        ready: bool,
    ) -> Result<bool, String> {
        let all_ready = campaign.set_placement_ready(HOST_PLAYER_ID, ready)?;
        if all_ready {
            self.finish_placement(campaign, world, snap)?;
            Ok(true)
        } else {
            self.broadcast_placement(campaign);
            Ok(false)
        }
    }

    /// Toggle AI Caretaker on a human player (useful when a friend drops mid-match).
    pub fn set_ai_caretaker(&mut self, player_id: PlayerId, enabled: bool, campaign: &mut Campaign) {
        if player_id == HOST_PLAYER_ID {
            return;
        }
        let mut polity = None;
        if let Some(pl) = self.lobby.players.iter_mut().find(|p| p.player_id == player_id) {
            pl.ai_caretaker = enabled;
            polity = pl.claimed_polity;
        }
        if let Some(pid) = polity {
            if enabled {
                campaign.set_ai_controller(pid);
            } else {
                let _ = campaign.set_human_controller(pid, player_id);
            }
        }
        let active = self.active_human_ids();
        self.pause.prune_inactive(&active);
        self.recompute_speed();
        self.broadcast_lobby();
        self.broadcast_pause();
    }

    /// Transition from `Lobby` into `Placement` (Custom Start / Global 64) or `Playing`.
    pub fn start_match(
        &mut self,
        campaign: &mut Campaign,
        world: &ContinuumWorld,
        snap: &FieldSnapshot,
    ) -> Result<SessionPhase, String> {
        if self.lobby.phase != SessionPhase::Lobby {
            return Err("Match already started".into());
        }
        campaign.fog_enabled = self.lobby.rules.fog_enabled;

        if campaign.awaiting_capital {
            let players: Vec<(PlayerId, String)> = self
                .lobby
                .players
                .iter()
                .map(|p| (p.player_id, p.name.clone()))
                .collect();
            campaign.begin_multiplayer_placement(&players, PLACEMENT_MIN_SEP_KM);
            self.lobby.phase = SessionPhase::Placement;
            self.pause = PauseVoteState::new(true, self.lobby.rules.pause_quorum);
            self.broadcast_lobby();
            self.broadcast_placement(campaign);
            return Ok(SessionPhase::Placement);
        }

        // Preset or loaded campaign: ensure every human player owns a living polity if available.
        let n = campaign.polities.len();
        let mut taken: Vec<usize> = self
            .lobby
            .players
            .iter()
            .filter_map(|p| p.claimed_polity.filter(|&i| i < n && campaign.polities[i].alive))
            .collect();
        for pl in &mut self.lobby.players {
            if self.spectator_host && pl.player_id == HOST_PLAYER_ID {
                pl.claimed_polity = None;
                continue;
            }
            if pl.claimed_polity.is_none() || pl.claimed_polity.is_some_and(|i| i >= n || !campaign.polities[i].alive) {
                if let Some(free) = (0..n).find(|i| campaign.polities[*i].alive && !taken.contains(i)) {
                    pl.claimed_polity = Some(free);
                    taken.push(free);
                } else {
                    pl.claimed_polity = None;
                }
            }
        }
        campaign.set_observer();
        for pl in &self.lobby.players {
            if let Some(pid) = pl.claimed_polity {
                if !pl.ai_caretaker {
                    let _ = campaign.set_human_controller(pid, pl.player_id);
                }
            }
        }
        if self.spectator_host {
            campaign.set_observer_view();
        } else {
            campaign.refresh_vision();
        }

        self.enter_playing(campaign, snap);
        let _ = world;
        Ok(SessionPhase::Playing)
    }

    fn finish_placement(
        &mut self,
        campaign: &mut Campaign,
        world: &ContinuumWorld,
        snap: &FieldSnapshot,
    ) -> Result<(), String> {
        let assigned = campaign.resolve_multiplayer_placements(world)?;
        for (player_id, pid) in assigned {
            if let Some(pl) = self.lobby.players.iter_mut().find(|p| p.player_id == player_id) {
                pl.claimed_polity = Some(pid);
            }
        }
        self.enter_playing(campaign, snap);
        Ok(())
    }

    fn enter_playing(&mut self, campaign: &Campaign, snap: &FieldSnapshot) {
        self.lobby.phase = SessionPhase::Playing;
        self.pause = PauseVoteState::new(true, self.lobby.rules.pause_quorum);
        self.pause.reason = Some("Press Space to vote Ready/Resume".into());
        self.recompute_speed();
        self.broadcast_lobby();
        for rec in &mut self.peers {
            let viewer_pid = self
                .lobby
                .players
                .iter()
                .find(|p| p.player_id == rec.player_id)
                .and_then(|p| p.claimed_polity);
            rec.field_tracker = FogFieldTracker::new(viewer_pid);
            let initial_field = rec.field_tracker.initialize_from(snap);
            let view = PolityView::from_campaign(campaign, snap, viewer_pid, Some(rec.player_id));
            rec.last_view = Some(view.clone());
            if let Some(peer_id) = rec.peer_id {
                let msg = ServerMsg::FullSync {
                    view,
                    field_bytes: initial_field.to_bytes(),
                    pause: self.pause.clone(),
                    active_speed: self.lobby.active_speed,
                };
                let _ = self.endpoint.send(peer_id, &msg);
            }
        }
    }

    /// Drain incoming network events, validate commands, advance pause timers, and age map pings.
    pub fn poll(
        &mut self,
        campaign: &mut Campaign,
        world: &ContinuumWorld,
        snap: &FieldSnapshot,
        real_dt: f32,
    ) -> HostPollResult {
        let mut out = HostPollResult::default();

        // Age map pings.
        for (_, age) in &mut self.active_pings {
            *age += real_dt.max(0.0);
        }
        self.active_pings.retain(|(_, age)| *age < MAP_PING_TTL_SECS);

        // Advance resume countdown / disconnect grace timers.
        let prev_cd = self.pause.resume_countdown_secs.map(|c| c.ceil() as i32);
        let prev_grace = self.pause.disconnect_grace_secs.map(|c| c.ceil() as i32);
        if self.pause.advance_timers(real_dt) {
            out.toasts.push(("Table resumed by quorum!".into(), true));
            self.broadcast_pause();
        } else if prev_cd != self.pause.resume_countdown_secs.map(|c| c.ceil() as i32)
            || prev_grace != self.pause.disconnect_grace_secs.map(|c| c.ceil() as i32)
        {
            self.broadcast_pause();
        }

        while let Some(ev) = self.endpoint.try_recv() {
            match ev {
                HostNetEvent::PeerConnected(_) => {}
                HostNetEvent::PeerDisconnected(peer_id) => {
                    if let Some(player_id) = self.peer_to_player.remove(&peer_id) {
                        let mut dropped_name = String::new();
                        let mut needs_grace = false;
                        if let Some(pl) = self.lobby.players.iter_mut().find(|p| p.player_id == player_id) {
                            pl.connected = false;
                            dropped_name = pl.name.clone();
                            needs_grace = self.lobby.phase == SessionPhase::Playing && !pl.ai_caretaker;
                        }
                        if let Some(rec) = self.peers.iter_mut().find(|r| r.player_id == player_id) {
                            rec.peer_id = None;
                        }
                        if needs_grace {
                            self.pause.trigger_disconnect_grace(&dropped_name);
                            self.broadcast_pause();
                        }
                        out.toasts.push((format!("{dropped_name} disconnected"), false));
                        self.broadcast_lobby();
                    }
                }
                HostNetEvent::TransportError(err) => {
                    out.toasts.push((format!("Network: {err}"), false));
                }
                HostNetEvent::Message(peer_id, msg) => {
                    self.handle_client_msg(peer_id, msg, campaign, world, snap, &mut out);
                }
            }
        }
        out
    }

    fn handle_client_msg(
        &mut self,
        peer_id: PeerId,
        msg: ClientMsg,
        campaign: &mut Campaign,
        world: &ContinuumWorld,
        snap: &FieldSnapshot,
        out: &mut HostPollResult,
    ) {
        match msg {
            ClientMsg::Hello {
                protocol_version,
                player_name,
                reconnect_token,
            } => {
                if protocol_version != PROTOCOL_VERSION {
                    let _ = self.endpoint.send(
                        peer_id,
                        &ServerMsg::Error(format!(
                            "Protocol mismatch: host v{PROTOCOL_VERSION}, client v{protocol_version}"
                        )),
                    );
                    return;
                }
                // Check reconnect token first.
                if let Some(tok) = reconnect_token {
                    if let Some(idx) = self.peers.iter().position(|r| r.reconnect_token == tok) {
                        let player_id = self.peers[idx].player_id;
                        self.peers[idx].peer_id = Some(peer_id);
                        self.peer_to_player.insert(peer_id, player_id);
                        let mut pname = String::new();
                        if let Some(pl) = self.lobby.players.iter_mut().find(|p| p.player_id == player_id) {
                            pl.connected = true;
                            pname = pl.name.clone();
                            let polity = pl.claimed_polity;
                            if pl.ai_caretaker {
                                pl.ai_caretaker = false;
                                if let Some(pid) = polity {
                                    let _ = campaign.set_human_controller(pid, player_id);
                                }
                            }
                        }
                        let _ = self.endpoint.send(
                            peer_id,
                            &ServerMsg::Welcome {
                                protocol_version: PROTOCOL_VERSION,
                                player_id,
                                reconnect_token: tok,
                                lobby: self.lobby.clone(),
                            },
                        );
                        if self.lobby.phase == SessionPhase::Playing {
                            self.send_full_sync_to(idx, campaign, snap);
                        } else if self.lobby.phase == SessionPhase::Placement {
                            self.broadcast_placement(campaign);
                        }
                        self.broadcast_lobby();
                        out.toasts.push((format!("{pname} reconnected"), true));
                        return;
                    }
                }
                if self.lobby.phase != SessionPhase::Lobby {
                    let _ = self.endpoint.send(
                        peer_id,
                        &ServerMsg::Error("Match already in progress (use reconnect token to rejoin)".into()),
                    );
                    return;
                }
                let player_id = PlayerId(self.next_player_num);
                self.next_player_num += 1;
                let tok = self.next_token();
                let clean = sanitize_name(&player_name, &format!("Player {}", player_id.0));
                let saved_claim = self
                    .saved_slots
                    .iter()
                    .find(|(_, n)| n.eq_ignore_ascii_case(&clean))
                    .map(|&(pid, _)| pid)
                    .filter(|&pid| !self.lobby.players.iter().any(|p| p.claimed_polity == Some(pid)));
                self.lobby.players.push(LobbyPlayer {
                    player_id,
                    name: clean.clone(),
                    claimed_polity: saved_claim,
                    ready: false,
                    connected: true,
                    ai_caretaker: false,
                    requested_speed: 1.0,
                });
                self.peers.push(PeerRecord {
                    player_id,
                    peer_id: Some(peer_id),
                    reconnect_token: tok,
                    last_view: None,
                    field_tracker: FogFieldTracker::new(saved_claim),
                });
                self.peer_to_player.insert(peer_id, player_id);
                let _ = self.endpoint.send(
                    peer_id,
                    &ServerMsg::Welcome {
                        protocol_version: PROTOCOL_VERSION,
                        player_id,
                        reconnect_token: tok,
                        lobby: self.lobby.clone(),
                    },
                );
                self.broadcast_lobby();
                out.toasts.push((format!("{clean} joined the table"), true));
            }

            ClientMsg::ClaimPolity { polity } => {
                let Some(&player_id) = self.peer_to_player.get(&peer_id) else { return };
                match self.claim_polity_inner(player_id, polity) {
                    Ok(()) => self.broadcast_lobby(),
                    Err(e) => {
                        let _ = self.endpoint.send(peer_id, &ServerMsg::Error(e));
                    }
                }
            }

            ClientMsg::SetReady(ready) => {
                let Some(&player_id) = self.peer_to_player.get(&peer_id) else { return };
                if let Some(pl) = self.lobby.players.iter_mut().find(|p| p.player_id == player_id) {
                    pl.ready = ready;
                    self.broadcast_lobby();
                }
            }

            ClientMsg::SubmitPlacementPin { lat, lon } => {
                let Some(&player_id) = self.peer_to_player.get(&peer_id) else { return };
                match campaign.submit_placement_pin(world, player_id, lat, lon) {
                    Ok(_) => self.broadcast_placement(campaign),
                    Err(e) => {
                        let _ = self.endpoint.send(peer_id, &ServerMsg::Error(e));
                    }
                }
            }

            ClientMsg::SetPlacementReady(ready) => {
                let Some(&player_id) = self.peer_to_player.get(&peer_id) else { return };
                match campaign.set_placement_ready(player_id, ready) {
                    Ok(true) => {
                        if let Err(e) = self.finish_placement(campaign, world, snap) {
                            let _ = self.endpoint.send(peer_id, &ServerMsg::Error(e));
                        } else {
                            out.entered_playing = true;
                            out.sources_dirty = true;
                            out.ribbons_dirty = true;
                        }
                    }
                    Ok(false) => self.broadcast_placement(campaign),
                    Err(e) => {
                        let _ = self.endpoint.send(peer_id, &ServerMsg::Error(e));
                    }
                }
            }

            ClientMsg::Command(mut cmd) => {
                let Some(&player_id) = self.peer_to_player.get(&peer_id) else { return };
                let Some(owned_polity) = self
                    .lobby
                    .players
                    .iter()
                    .find(|p| p.player_id == player_id && !p.ai_caretaker)
                    .and_then(|p| p.claimed_polity)
                else {
                    let _ = self.endpoint.send(
                        peer_id,
                        &ServerMsg::CommandResult {
                            seq: cmd.seq,
                            result: Err("You do not control an active realm".into()),
                        },
                    );
                    return;
                };
                // Enforce authoritative actor identity regardless of what the client sent.
                cmd.actor = owned_polity;
                let seq = cmd.seq;
                let result = campaign.apply_command(world, snap, cmd);
                if result.is_ok() {
                    out.sources_dirty = true;
                    out.ribbons_dirty = true;
                }
                let _ = self.endpoint.send(peer_id, &ServerMsg::CommandResult { seq, result });
            }

            ClientMsg::VotePause(v) => {
                let Some(&player_id) = self.peer_to_player.get(&peer_id) else { return };
                let active = self.active_human_ids();
                let tr = self.pause.set_vote(player_id, v, &active);
                if tr == PauseTransition::CountdownStarted {
                    self.pause.resume_countdown_secs = Some(self.resume_countdown_secs);
                } else if tr == PauseTransition::PausedByQuorum {
                    out.toasts.push(("Table paused by quorum".into(), true));
                }
                self.broadcast_pause();
            }

            ClientMsg::TogglePauseVote => {
                let Some(&player_id) = self.peer_to_player.get(&peer_id) else { return };
                let active = self.active_human_ids();
                let tr = self.pause.toggle_vote(player_id, &active);
                if tr == PauseTransition::CountdownStarted {
                    self.pause.resume_countdown_secs = Some(self.resume_countdown_secs);
                } else if tr == PauseTransition::PausedByQuorum {
                    out.toasts.push(("Table paused by quorum".into(), true));
                }
                self.broadcast_pause();
            }

            ClientMsg::RequestSpeed(speed) => {
                let Some(&player_id) = self.peer_to_player.get(&peer_id) else { return };
                self.set_requested_speed(player_id, speed);
            }

            ClientMsg::RequestHistory => {
                let _ = self.endpoint.send(peer_id, &ServerMsg::HistoryResponse(campaign.history.clone()));
            }

            ClientMsg::SendChat { channel, text } => {
                let Some(&player_id) = self.peer_to_player.get(&peer_id) else { return };
                if self.route_chat(player_id, channel, text, campaign.sim_days as f32) {
                    out.new_chat_count += 1;
                }
            }

            ClientMsg::SendMapPing { channel, lat, lon, label } => {
                let Some(&player_id) = self.peer_to_player.get(&peer_id) else { return };
                self.route_ping(player_id, channel, lat, lon, label, campaign.sim_days as f32);
            }

            ClientMsg::Leave => {
                if let Some(player_id) = self.peer_to_player.remove(&peer_id) {
                    if self.lobby.phase == SessionPhase::Lobby {
                        self.lobby.players.retain(|p| p.player_id != player_id);
                        self.peers.retain(|r| r.player_id != player_id);
                    } else if let Some(pl) = self.lobby.players.iter_mut().find(|p| p.player_id == player_id) {
                        pl.connected = false;
                        pl.ai_caretaker = true;
                        if let Some(pid) = pl.claimed_polity {
                            campaign.set_ai_controller(pid);
                        }
                    }
                    let active = self.active_human_ids();
                    self.pause.prune_inactive(&active);
                    self.recompute_speed();
                    self.broadcast_lobby();
                    self.broadcast_pause();
                }
            }
        }
    }

    pub fn local_send_chat(&mut self, channel: ChatChannel, text: String, sim_day: f32) -> bool {
        self.route_chat(HOST_PLAYER_ID, channel, text, sim_day)
    }

    pub fn local_send_ping(&mut self, channel: ChatChannel, lat: f32, lon: f32, label: String, sim_day: f32) -> bool {
        self.route_ping(HOST_PLAYER_ID, channel, lat, lon, label, sim_day)
    }

    fn route_chat(&mut self, sender: PlayerId, raw_channel: ChatChannel, text: String, sim_day: f32) -> bool {
        let clean: String = text.trim().chars().take(MAX_CHAT_CHARS).collect();
        if clean.is_empty() {
            return false;
        }
        let channel = match raw_channel {
            ChatChannel::Table => ChatChannel::Table,
            ChatChannel::Private(mut members) => {
                if !members.contains(&sender) {
                    members.push(sender);
                }
                ChatChannel::private_with(members)
            }
        };
        let (from_name, from_polity) = self
            .lobby
            .players
            .iter()
            .find(|p| p.player_id == sender)
            .map_or_else(|| ("Player".into(), None), |p| (p.name.clone(), p.claimed_polity));
        let id = self.next_chat_id;
        self.next_chat_id += 1;
        let msg = ChatMessage {
            id,
            sim_day,
            from: sender,
            from_name,
            from_polity,
            channel: channel.clone(),
            text: clean,
        };
        let host_visible = self.spectator_host || channel.includes(HOST_PLAYER_ID);
        if host_visible {
            self.chat_log.push(msg.clone());
            let cap = if self.spectator_host { 500 } else { 250 };
            if self.chat_log.len() > cap {
                let drop = self.chat_log.len() - cap;
                self.chat_log.drain(0..drop);
            }
        }
        let wire = ServerMsg::Chat(msg);
        for rec in &self.peers {
            if channel.includes(rec.player_id) {
                if let Some(peer_id) = rec.peer_id {
                    let _ = self.endpoint.send(peer_id, &wire);
                }
            }
        }
        host_visible
    }

    fn route_ping(
        &mut self,
        sender: PlayerId,
        raw_channel: ChatChannel,
        lat: f32,
        lon: f32,
        label: String,
        sim_day: f32,
    ) -> bool {
        if !lat.is_finite() || !lon.is_finite() {
            return false;
        }
        let channel = match raw_channel {
            ChatChannel::Table => ChatChannel::Table,
            ChatChannel::Private(mut members) => {
                if !members.contains(&sender) {
                    members.push(sender);
                }
                ChatChannel::private_with(members)
            }
        };
        let (from_name, from_polity) = self
            .lobby
            .players
            .iter()
            .find(|p| p.player_id == sender)
            .map_or_else(|| ("Player".into(), None), |p| (p.name.clone(), p.claimed_polity));
        let clean: String = label.trim().chars().take(60).collect();
        let id = self.next_ping_id;
        self.next_ping_id += 1;
        let ping = MapPing {
            id,
            sim_day,
            from: sender,
            from_name,
            from_polity,
            channel: channel.clone(),
            lat,
            lon,
            label: clean,
        };
        let host_visible = self.spectator_host || channel.includes(HOST_PLAYER_ID);
        if host_visible {
            self.active_pings.push((ping.clone(), 0.0));
        }
        let wire = ServerMsg::Ping(ping);
        for rec in &self.peers {
            if channel.includes(rec.player_id) {
                if let Some(peer_id) = rec.peer_id {
                    let _ = self.endpoint.send(peer_id, &wire);
                }
            }
        }
        host_visible
    }

    /// Broadcast fog-filtered `TickDelta` (and optional fog-masked `FieldDelta`)
    /// to every connected peer.
    pub fn broadcast_tick(&mut self, campaign: &Campaign, snap: &FieldSnapshot, send_field_delta: bool) {
        if self.lobby.phase != SessionPhase::Playing {
            return;
        }
        let pause = self.pause.clone();
        let active_speed = self.lobby.active_speed;
        for rec in &mut self.peers {
            let Some(peer_id) = rec.peer_id else { continue };
            let viewer_pid = self
                .lobby
                .players
                .iter()
                .find(|p| p.player_id == rec.player_id)
                .and_then(|p| p.claimed_polity);
            let next_view = PolityView::from_campaign(campaign, snap, viewer_pid, Some(rec.player_id));
            match &rec.last_view {
                Some(prev) => {
                    let delta = StateDelta::diff(prev, &next_view);
                    let _ = self.endpoint.send(
                        peer_id,
                        &ServerMsg::TickDelta {
                            delta,
                            pause: pause.clone(),
                            active_speed,
                        },
                    );
                }
                None => {
                    let initial_field = rec.field_tracker.initialize_from(snap);
                    let _ = self.endpoint.send(
                        peer_id,
                        &ServerMsg::FullSync {
                            view: next_view.clone(),
                            field_bytes: initial_field.to_bytes(),
                            pause: pause.clone(),
                            active_speed,
                        },
                    );
                }
            }
            rec.last_view = Some(next_view);
            if send_field_delta {
                let fdelta = rec.field_tracker.step(campaign, snap);
                if !fdelta.is_empty() {
                    let _ = self.endpoint.send(peer_id, &ServerMsg::FieldDelta(fdelta));
                }
            }
        }
    }

    fn send_full_sync_to(&mut self, rec_idx: usize, campaign: &Campaign, snap: &FieldSnapshot) {
        let Some(rec) = self.peers.get_mut(rec_idx) else { return };
        let Some(peer_id) = rec.peer_id else { return };
        let viewer_pid = self
            .lobby
            .players
            .iter()
            .find(|p| p.player_id == rec.player_id)
            .and_then(|p| p.claimed_polity);
        rec.field_tracker = FogFieldTracker::new(viewer_pid);
        let initial_field = rec.field_tracker.initialize_from(snap);
        let view = PolityView::from_campaign(campaign, snap, viewer_pid, Some(rec.player_id));
        rec.last_view = Some(view.clone());
        let _ = self.endpoint.send(
            peer_id,
            &ServerMsg::FullSync {
                view,
                field_bytes: initial_field.to_bytes(),
                pause: self.pause.clone(),
                active_speed: self.lobby.active_speed,
            },
        );
    }

    fn claim_polity_inner(&mut self, player_id: PlayerId, polity: Option<usize>) -> Result<(), String> {
        if self.lobby.phase != SessionPhase::Lobby {
            return Err("Nation selection closed once match started".into());
        }
        if let Some(pid) = polity {
            if self
                .lobby
                .players
                .iter()
                .any(|p| p.player_id != player_id && p.claimed_polity == Some(pid))
            {
                return Err("That realm is already claimed by another player".into());
            }
        }
        if let Some(pl) = self.lobby.players.iter_mut().find(|p| p.player_id == player_id) {
            pl.claimed_polity = polity;
            Ok(())
        } else {
            Err("Player not found in lobby".into())
        }
    }

    fn set_requested_speed(&mut self, player_id: PlayerId, speed: f32) {
        let clamped = speed.clamp(0.5, self.lobby.rules.max_speed.max(0.5));
        if let Some(pl) = self.lobby.players.iter_mut().find(|p| p.player_id == player_id) {
            pl.requested_speed = clamped;
        }
        self.recompute_speed();
        self.broadcast_lobby();
    }

    fn recompute_speed(&mut self) {
        let cap = self.lobby.rules.max_speed.max(0.5);
        self.lobby.active_speed = match self.lobby.rules.speed_rule {
            SpeedRule::HostLocked => self
                .lobby
                .players
                .iter()
                .find(|p| p.player_id == HOST_PLAYER_ID)
                .map_or(1.0, |p| p.requested_speed)
                .clamp(0.5, cap),
            SpeedRule::LowestRequested => self
                .lobby
                .players
                .iter()
                .filter(|p| p.connected && !p.ai_caretaker)
                .map(|p| p.requested_speed)
                .fold(cap, f32::min)
                .clamp(0.5, cap),
        };
    }

    fn broadcast_lobby(&self) {
        let wire = ServerMsg::LobbyUpdate(self.lobby.clone());
        for rec in &self.peers {
            if let Some(peer_id) = rec.peer_id {
                let _ = self.endpoint.send(peer_id, &wire);
            }
        }
    }

    fn broadcast_pause(&self) {
        let wire = ServerMsg::PauseUpdate(self.pause.clone());
        for rec in &self.peers {
            if let Some(peer_id) = rec.peer_id {
                let _ = self.endpoint.send(peer_id, &wire);
            }
        }
    }

    fn broadcast_placement(&self, campaign: &Campaign) {
        let ready_players: Vec<PlayerId> = campaign
            .placement
            .pins
            .iter()
            .filter(|p| p.ready)
            .map(|p| p.player_id)
            .collect();
        let total_players = campaign.placement.pins.len();
        for rec in &self.peers {
            let Some(peer_id) = rec.peer_id else { continue };
            let own_pin: Option<PlacementPin> = campaign
                .placement
                .pins
                .iter()
                .find(|p| p.player_id == rec.player_id)
                .cloned();
            let _ = self.endpoint.send(
                peer_id,
                &ServerMsg::PlacementUpdate {
                    own_pin,
                    ready_players: ready_players.clone(),
                    total_players,
                },
            );
        }
    }
}

fn sanitize_name(raw: &str, fallback: &str) -> String {
    let clean: String = raw.trim().chars().take(24).collect();
    if clean.is_empty() {
        fallback.to_string()
    } else {
        clean
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::command::CommandAction;
    use crate::continuum::{ContinuumWorld, Era};
    use crate::gpu_sim::FieldSnapshot;
    use crate::net::client::ClientSession;
    use crate::net::protocol::{LobbyRules, PauseQuorumMode};
    use crate::net::transport::run_relay_server;
    use std::net::TcpListener;
    use std::path::Path;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::thread;
    use std::time::{Duration, Instant};

    fn load_world() -> ContinuumWorld {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("data");
        ContinuumWorld::load(&root.join("continuum.bin"), &root.join("overlays.bin"))
            .expect("data/continuum.bin and data/overlays.bin required")
    }

    fn pump_until(
        host: &mut HostSession,
        host_c: &mut Campaign,
        clients: &mut [(&mut ClientSession, &mut Campaign)],
        world: &ContinuumWorld,
        snap: &FieldSnapshot,
        cond: impl Fn(&HostSession, &[(&mut ClientSession, &mut Campaign)]) -> bool,
    ) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            host.poll(host_c, world, snap, 0.02);
            for (cl, cc) in clients.iter_mut() {
                cl.poll(cc, world, 0.02);
            }
            if cond(host, clients) {
                return;
            }
            thread::sleep(Duration::from_millis(5));
        }
        panic!("timed out waiting for multiplayer condition");
    }

    #[test]
    fn relay_loopback_multi_client_match_quorum_pause_dm_and_reconnect() {
        let world = load_world();
        let snap = FieldSnapshot::new();

        // Spin up an in-process `nf-relay` on an ephemeral localhost port.
        let relay_listener = TcpListener::bind("127.0.0.1:0").expect("bind relay");
        let relay_addr = relay_listener.local_addr().unwrap().to_string();
        let relay_stop = Arc::new(AtomicBool::new(false));
        let stop_c = Arc::clone(&relay_stop);
        let relay_thread = thread::spawn(move || run_relay_server(relay_listener, stop_c));

        // Host connects outbound to the relay and creates a room.
        let host_ep = HostEndpoint::connect_relay(&relay_addr, Some("TEST-01".into())).expect("host relay");
        assert_eq!(host_ep.room_code.as_deref(), Some("TEST-01"));
        let join_url = host_ep.join_info.clone();

        let rules = LobbyRules {
            theater: "Europe & Med".into(),
            era: Era::Napoleonic,
            fog_enabled: true,
            max_speed: 2.0,
            speed_rule: SpeedRule::LowestRequested,
            pause_quorum: PauseQuorumMode::Majority,
            ai_backfill: true,
        };
        let mut host = HostSession::new(host_ep, "Alice".into(), rules, Vec::new());
        let mut host_c = Campaign::new(&world, Era::Napoleonic, "Europe & Med");
        host.local_claim_polity(Some(0)).unwrap();

        // Two remote friends (Bob, Cara) join via the relay URL.
        let mut bob = ClientSession::connect(&join_url, "Bob".into(), None).expect("bob join");
        let mut cara = ClientSession::connect(&join_url, "Cara".into(), None).expect("cara join");
        let mut bob_c = Campaign::new(&world, Era::Napoleonic, "Europe & Med");
        let mut cara_c = Campaign::new(&world, Era::Napoleonic, "Europe & Med");

        pump_until(&mut host, &mut host_c, &mut [(&mut bob, &mut bob_c), (&mut cara, &mut cara_c)], &world, &snap, |h, cls| {
            h.lobby.players.len() == 3 && cls[0].0.my_player_id.is_some() && cls[1].0.my_player_id.is_some()
        });

        let bob_id = bob.my_player_id.unwrap();
        let bob_tok = bob.reconnect_token.unwrap();
        let cara_id = cara.my_player_id.unwrap();

        // Bob claims Britain (1), Cara claims Austria (2).
        bob.claim_polity(Some(1)).unwrap();
        cara.claim_polity(Some(2)).unwrap();
        pump_until(&mut host, &mut host_c, &mut [(&mut bob, &mut bob_c), (&mut cara, &mut cara_c)], &world, &snap, |h, _| {
            h.lobby.players.iter().any(|p| p.player_id == bob_id && p.claimed_polity == Some(1))
                && h.lobby.players.iter().any(|p| p.player_id == cara_id && p.claimed_polity == Some(2))
        });

        // Host starts the match -> everyone gets FullSync and starts paused at Day 0.
        assert_eq!(host.start_match(&mut host_c, &world, &snap).unwrap(), SessionPhase::Playing);
        pump_until(&mut host, &mut host_c, &mut [(&mut bob, &mut bob_c), (&mut cara, &mut cara_c)], &world, &snap, |_, cls| {
            cls[0].0.view.is_some() && cls[1].0.view.is_some()
        });
        assert!(host.pause.paused);

        // Quorum resume: Alice (1/3) + Bob (2/3) hit majority -> 3s countdown -> unpauses!
        host.local_toggle_pause();
        bob.toggle_pause_vote().unwrap();
        pump_until(&mut host, &mut host_c, &mut [(&mut bob, &mut bob_c), (&mut cara, &mut cara_c)], &world, &snap, |h, _| {
            h.pause.resume_countdown_secs.is_some()
        });
        // Advance timers past the 3s countdown.
        host.poll(&mut host_c, &world, &snap, 3.2);
        assert!(!host.pause.paused, "majority resume countdown should unpause the table");

        // Concurrent commands: Bob declares war on Cara; Bob cannot command Alice's army.
        bob.send_command(CommandAction::DeclareWar { target: 2 }).unwrap();
        let alice_army = host_c.armies.iter().find(|a| a.owner == 0).unwrap().id;
        let bad_seq = bob
            .send_command(CommandAction::DisbandArmy { army_id: alice_army })
            .unwrap();
        let mut saw_bad_err = false;
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline && (!host_c.are_at_war(1, 2) || !saw_bad_err) {
            host.poll(&mut host_c, &world, &snap, 0.02);
            let br = bob.poll(&mut bob_c, &world, 0.02);
            cara.poll(&mut cara_c, &world, 0.02);
            for (seq, res) in br.command_results {
                if seq == bad_seq {
                    assert!(res.is_err(), "Bob must not disband Alice's army");
                    saw_bad_err = true;
                }
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert!(host_c.are_at_war(1, 2));
        assert!(saw_bad_err);

        // Secret 1-on-1 DM between Alice and Bob must NEVER appear in Cara's chat log.
        host.local_send_chat(
            ChatChannel::private_with(vec![HOST_PLAYER_ID, bob_id]),
            "Backstab Cara at Vienna".into(),
            host_c.sim_days as f32,
        );
        pump_until(&mut host, &mut host_c, &mut [(&mut bob, &mut bob_c), (&mut cara, &mut cara_c)], &world, &snap, |_, cls| {
            cls[0].0.chat_log.iter().any(|m| m.text.contains("Backstab"))
        });
        assert!(cara.chat_log.is_empty(), "Cara must never receive Alice-Bob private DM");

        // Advance simulation 20 days and broadcast ticks to all peers.
        for _ in 0..40 {
            host_c.tick(0.5, &world, &snap);
        }
        host.broadcast_tick(&host_c, &snap, true);
        pump_until(&mut host, &mut host_c, &mut [(&mut bob, &mut bob_c), (&mut cara, &mut cara_c)], &world, &snap, |_, cls| {
            cls[0].1.sim_days >= 19.5 && cls[1].1.sim_days >= 19.5
        });

        // Quorum pause while running: Bob + Cara vote -> table pauses immediately.
        bob.toggle_pause_vote().unwrap();
        cara.toggle_pause_vote().unwrap();
        pump_until(&mut host, &mut host_c, &mut [(&mut bob, &mut bob_c), (&mut cara, &mut cara_c)], &world, &snap, |h, _| {
            h.pause.paused
        });

        // Bob drops abruptly -> host shifts Bob to AI Caretaker -> Bob reconnects with token!
        drop(bob);
        pump_until(&mut host, &mut host_c, &mut [(&mut cara, &mut cara_c)], &world, &snap, |h, _| {
            h.lobby.players.iter().any(|p| p.player_id == bob_id && !p.connected)
        });
        host.set_ai_caretaker(bob_id, true, &mut host_c);
        assert!(!host_c.is_human_controlled(1));

        let mut bob_rejoined = ClientSession::connect(&join_url, "Bob".into(), Some(bob_tok)).expect("bob rejoin");
        let mut bob_rejoined_c = Campaign::new(&world, Era::Napoleonic, "Europe & Med");
        pump_until(
            &mut host,
            &mut host_c,
            &mut [(&mut bob_rejoined, &mut bob_rejoined_c), (&mut cara, &mut cara_c)],
            &world,
            &snap,
            |h, cls| {
                h.lobby.players.iter().any(|p| p.player_id == bob_id && p.connected && !p.ai_caretaker)
                    && cls[0].0.view.is_some()
                    && cls[0].1.sim_days >= 19.5
            },
        );
        assert!(host_c.is_human_controlled(1));

        drop(bob_rejoined);
        drop(cara);
        drop(host);
        relay_stop.store(true, Ordering::Relaxed);
        let _ = relay_thread.join();
    }

    #[test]
    fn blind_placement_private_map_pings_and_saved_table_slot_reclaim() {
        let world = load_world();
        let snap = FieldSnapshot::new();

        // Direct loopback host in "Custom Start" for blind placement + private ping test.
        let host_ep = HostEndpoint::bind_direct("127.0.0.1:0").expect("bind direct");
        let addr = host_ep.join_info.clone();
        let rules = LobbyRules {
            theater: "Custom Start".into(),
            era: Era::Napoleonic,
            fog_enabled: true,
            max_speed: 2.0,
            speed_rule: SpeedRule::LowestRequested,
            pause_quorum: PauseQuorumMode::Majority,
            ai_backfill: true,
        };
        let mut host = HostSession::new(host_ep, "Alice".into(), rules, Vec::new());
        let mut host_c = Campaign::new(&world, Era::Napoleonic, "Custom Start");

        let mut bob = ClientSession::connect(&addr, "Bob".into(), None).expect("bob join");
        let mut cara = ClientSession::connect(&addr, "Cara".into(), None).expect("cara join");
        let mut bob_c = Campaign::new(&world, Era::Napoleonic, "Custom Start");
        let mut cara_c = Campaign::new(&world, Era::Napoleonic, "Custom Start");

        pump_until(&mut host, &mut host_c, &mut [(&mut bob, &mut bob_c), (&mut cara, &mut cara_c)], &world, &snap, |h, cls| {
            h.lobby.players.len() == 3 && cls[0].0.my_player_id.is_some() && cls[1].0.my_player_id.is_some()
        });
        let bob_id = bob.my_player_id.unwrap();

        // Start enters Placement phase; all three submit blind pins (Alice + Bob collide at Paris).
        assert_eq!(host.start_match(&mut host_c, &world, &snap).unwrap(), SessionPhase::Placement);
        let paris = (48.86_f32.to_radians(), 2.35_f32.to_radians());
        let rome = (41.90_f32.to_radians(), 12.50_f32.to_radians());
        host.local_submit_pin(&mut host_c, &world, paris.0, paris.1).unwrap();
        bob.submit_placement_pin(paris.0, paris.1).unwrap();
        cara.submit_placement_pin(rome.0, rome.1).unwrap();

        pump_until(&mut host, &mut host_c, &mut [(&mut bob, &mut bob_c), (&mut cara, &mut cara_c)], &world, &snap, |_, cls| {
            cls[0].0.own_placement_pin.as_ref().is_some_and(|p| p.lat.is_finite())
                && cls[1].0.own_placement_pin.as_ref().is_some_and(|p| p.lat.is_finite())
        });

        // Everyone readies up -> host resolves collisions and transitions to Playing!
        host.local_set_placement_ready(&mut host_c, &world, &snap, true).unwrap();
        bob.set_placement_ready(true).unwrap();
        cara.set_placement_ready(true).unwrap();
        pump_until(&mut host, &mut host_c, &mut [(&mut bob, &mut bob_c), (&mut cara, &mut cara_c)], &world, &snap, |h, cls| {
            h.lobby.phase == SessionPhase::Playing && cls[0].0.view.is_some() && cls[1].0.view.is_some()
        });
        assert_eq!(host_c.human_count(), 3);

        // Private map ping between Alice & Bob must arrive at Bob and NEVER at Cara.
        let priv_ch = ChatChannel::private_with(vec![HOST_PLAYER_ID, bob_id]);
        host.local_send_ping(priv_ch, 36.14_f32.to_radians(), -5.35_f32.to_radians(), "Gibraltar".into(), 0.0);
        pump_until(&mut host, &mut host_c, &mut [(&mut bob, &mut bob_c), (&mut cara, &mut cara_c)], &world, &snap, |_, cls| {
            cls[0].0.active_pings.iter().any(|(p, _)| p.label == "Gibraltar")
        });
        assert!(cara.active_pings.is_empty(), "Cara must never see Alice-Bob private map ping");

        // Table-wide ping arrives at everyone.
        host.local_send_ping(ChatChannel::Table, 48.2_f32.to_radians(), 16.3_f32.to_radians(), "Vienna".into(), 0.0);
        pump_until(&mut host, &mut host_c, &mut [(&mut bob, &mut bob_c), (&mut cara, &mut cara_c)], &world, &snap, |_, cls| {
            cls[1].0.active_pings.iter().any(|(p, _)| p.label == "Vienna")
        });

        // Verify player_slots persist & auto-reclaim when hosting from a saved table!
        let saved_slots = host.player_slots();
        assert_eq!(saved_slots.len(), 3);
        let bob_saved_pid = saved_slots.iter().find(|(_, n)| n == "Bob").unwrap().0;
        drop(bob);
        drop(cara);
        drop(host);

        let ep2 = HostEndpoint::bind_direct("127.0.0.1:0").expect("bind direct 2");
        let addr2 = ep2.join_info.clone();
        let mut host2 = HostSession::new(ep2, "Alice".into(), LobbyRules::default(), saved_slots);
        let mut bob2 = ClientSession::connect(&addr2, "Bob".into(), None).expect("bob2 join");
        let mut bob2_c = Campaign::new(&world, Era::Napoleonic, "Europe & Med");
        pump_until(&mut host2, &mut host_c, &mut [(&mut bob2, &mut bob2_c)], &world, &snap, |h, _| {
            h.lobby.players.iter().any(|p| p.name == "Bob" && p.claimed_polity == Some(bob_saved_pid))
        });
    }

    #[test]
    fn iroh_loopback_multi_client_match_commands_ticks_and_reconnect() {
        use crate::net::transport::ClientEndpoint;

        let world = load_world();
        let snap = FieldSnapshot::new();

        let host_ep = HostEndpoint::bind_iroh_local().expect("bind iroh local");
        let ticket = host_ep.join_info.clone();
        assert!(ticket.starts_with("endpoint"));

        let rules = LobbyRules {
            theater: "Europe & Med".into(),
            era: Era::Napoleonic,
            fog_enabled: true,
            max_speed: 2.0,
            speed_rule: SpeedRule::LowestRequested,
            pause_quorum: PauseQuorumMode::Majority,
            ai_backfill: true,
        };
        let mut host = HostSession::new(host_ep, "Alice".into(), rules, Vec::new());
        let mut host_c = Campaign::new(&world, Era::Napoleonic, "Europe & Med");
        host.local_claim_polity(Some(0)).unwrap();

        let bob_ep = ClientEndpoint::connect_iroh_local(&ticket).expect("bob iroh connect");
        let cara_ep = ClientEndpoint::connect_iroh_local(&ticket).expect("cara iroh connect");
        let mut bob = ClientSession::from_endpoint(bob_ep, ticket.clone(), "Bob".into(), None).expect("bob session");
        let mut cara = ClientSession::from_endpoint(cara_ep, ticket.clone(), "Cara".into(), None).expect("cara session");
        let mut bob_c = Campaign::new(&world, Era::Napoleonic, "Europe & Med");
        let mut cara_c = Campaign::new(&world, Era::Napoleonic, "Europe & Med");

        pump_until(
            &mut host,
            &mut host_c,
            &mut [(&mut bob, &mut bob_c), (&mut cara, &mut cara_c)],
            &world,
            &snap,
            |h, cls| h.lobby.players.len() == 3 && cls[0].0.my_player_id.is_some() && cls[1].0.my_player_id.is_some(),
        );

        let bob_id = bob.my_player_id.unwrap();
        let bob_tok = bob.reconnect_token.unwrap();
        let cara_id = cara.my_player_id.unwrap();

        bob.claim_polity(Some(1)).unwrap();
        cara.claim_polity(Some(2)).unwrap();
        pump_until(
            &mut host,
            &mut host_c,
            &mut [(&mut bob, &mut bob_c), (&mut cara, &mut cara_c)],
            &world,
            &snap,
            |h, _| {
                h.lobby.players.iter().any(|p| p.player_id == bob_id && p.claimed_polity == Some(1))
                    && h.lobby.players.iter().any(|p| p.player_id == cara_id && p.claimed_polity == Some(2))
            },
        );

        assert_eq!(host.start_match(&mut host_c, &world, &snap).unwrap(), SessionPhase::Playing);
        pump_until(
            &mut host,
            &mut host_c,
            &mut [(&mut bob, &mut bob_c), (&mut cara, &mut cara_c)],
            &world,
            &snap,
            |_, cls| cls[0].0.view.is_some() && cls[1].0.view.is_some(),
        );

        // Command over encrypted iroh QUIC + tick delta broadcast.
        bob.send_command(CommandAction::DeclareWar { target: 2 }).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline && !host_c.are_at_war(1, 2) {
            host.poll(&mut host_c, &world, &snap, 0.02);
            bob.poll(&mut bob_c, &world, 0.02);
            cara.poll(&mut cara_c, &world, 0.02);
            thread::sleep(Duration::from_millis(5));
        }
        assert!(host_c.are_at_war(1, 2));

        for _ in 0..20 {
            host_c.tick(0.5, &world, &snap);
        }
        host.broadcast_tick(&host_c, &snap, true);
        pump_until(
            &mut host,
            &mut host_c,
            &mut [(&mut bob, &mut bob_c), (&mut cara, &mut cara_c)],
            &world,
            &snap,
            |_, cls| cls[0].1.sim_days >= 9.5 && cls[1].1.sim_days >= 9.5,
        );

        // Drop Bob -> host sees disconnect -> Bob reconnects with token over a fresh iroh Endpoint!
        drop(bob);
        pump_until(
            &mut host,
            &mut host_c,
            &mut [(&mut cara, &mut cara_c)],
            &world,
            &snap,
            |h, _| h.lobby.players.iter().any(|p| p.player_id == bob_id && !p.connected),
        );

        let bob2_ep = ClientEndpoint::connect_iroh_local(&ticket).expect("bob rejoin iroh");
        let mut bob2 =
            ClientSession::from_endpoint(bob2_ep, ticket, "Bob".into(), Some(bob_tok)).expect("bob2 session");
        let mut bob2_c = Campaign::new(&world, Era::Napoleonic, "Europe & Med");
        pump_until(
            &mut host,
            &mut host_c,
            &mut [(&mut bob2, &mut bob2_c), (&mut cara, &mut cara_c)],
            &world,
            &snap,
            |h, cls| {
                h.lobby.players.iter().any(|p| p.player_id == bob_id && p.connected)
                    && cls[0].0.view.is_some()
                    && cls[0].1.sim_days >= 9.5
            },
        );
    }

    #[test]
    fn spectator_host_preserves_observer_and_captures_private_dms() {
        let world = load_world();
        let mut host_c = Campaign::new(&world, Era::Napoleonic, "Europe & Med");
        let snap = FieldSnapshot::new();

        let host_ep = HostEndpoint::bind_direct("127.0.0.1:0").expect("bind host");
        let addr = host_ep.join_info.clone();
        let rules = LobbyRules {
            pause_quorum: PauseQuorumMode::Unanimous,
            ..LobbyRules::default()
        };
        let mut host = HostSession::new(host_ep, "Spectator".into(), rules, Vec::new());
        host.enable_spectator_host();

        let mut france = ClientSession::connect(&addr, "France".into(), None).expect("france");
        let mut britain = ClientSession::connect(&addr, "Britain".into(), None).expect("britain");
        let mut austria = ClientSession::connect(&addr, "Austria".into(), None).expect("austria");
        let mut fc = Campaign::new(&world, Era::Napoleonic, "Europe & Med");
        let mut bc = Campaign::new(&world, Era::Napoleonic, "Europe & Med");
        let mut ac = Campaign::new(&world, Era::Napoleonic, "Europe & Med");

        pump_until(
            &mut host,
            &mut host_c,
            &mut [(&mut france, &mut fc), (&mut britain, &mut bc), (&mut austria, &mut ac)],
            &world,
            &snap,
            |_, cls| cls.iter().all(|(c, _)| c.my_player_id.is_some()),
        );
        france.claim_polity(Some(0)).unwrap();
        france.set_ready(true).unwrap();
        britain.claim_polity(Some(1)).unwrap();
        britain.set_ready(true).unwrap();
        austria.claim_polity(Some(2)).unwrap();
        austria.set_ready(true).unwrap();

        pump_until(
            &mut host,
            &mut host_c,
            &mut [(&mut france, &mut fc), (&mut britain, &mut bc), (&mut austria, &mut ac)],
            &world,
            &snap,
            |h, _| h.ready_remote_count() == 3,
        );

        assert_eq!(host.start_match(&mut host_c, &world, &snap).unwrap(), SessionPhase::Playing);
        // Host stays pure observer with no polity, while France/Britain/Austria are Human-controlled.
        assert_eq!(host.local_polity(), None);
        assert!(host_c.is_observer());
        assert!(!host_c.fog_active());
        assert!(host_c.polities[0].is_human());
        assert!(host_c.polities[1].is_human());
        assert!(host_c.polities[2].is_human());
        assert!(!host_c.polities[3].is_human());

        pump_until(
            &mut host,
            &mut host_c,
            &mut [(&mut france, &mut fc), (&mut britain, &mut bc), (&mut austria, &mut ac)],
            &world,
            &snap,
            |_, cls| cls.iter().all(|(c, _)| c.view.is_some()),
        );
        // Fog of war still strictly applies to polity 0 (France) even when host is observer:
        // distant Russian/Egyptian forces must not leak into France's PolityView.
        assert!(fc.armies.iter().all(|a| a.owner != 5 && a.owner != 6));

        // Private DM between France and Britain is visible to Spectator host, NOT to Austria.
        let fr_id = france.my_player_id.unwrap();
        let br_id = britain.my_player_id.unwrap();
        france
            .send_chat(ChatChannel::private_with(vec![fr_id, br_id]), "Partition Austria?".into())
            .unwrap();
        pump_until(
            &mut host,
            &mut host_c,
            &mut [(&mut france, &mut fc), (&mut britain, &mut bc), (&mut austria, &mut ac)],
            &world,
            &snap,
            |h, cls| {
                h.chat_log.iter().any(|m| m.text.contains("Partition Austria"))
                    && cls[1].0.chat_log.iter().any(|m| m.text.contains("Partition Austria"))
            },
        );
        assert!(austria.chat_log.iter().all(|m| !m.text.contains("Partition Austria")));

        // Unanimous resume excludes spectator host: 3 remote ready votes unpause after short countdown.
        assert!(host.pause.paused);
        france.toggle_pause_vote().unwrap();
        britain.toggle_pause_vote().unwrap();
        austria.toggle_pause_vote().unwrap();
        pump_until(
            &mut host,
            &mut host_c,
            &mut [(&mut france, &mut fc), (&mut britain, &mut bc), (&mut austria, &mut ac)],
            &world,
            &snap,
            |h, _| !h.pause.paused,
        );
    }
}
