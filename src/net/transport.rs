//! Non-blocking framed network transport supporting:
//!
//! 1. **Encrypted P2P + Relay (`iroh`)**: QUIC (`noq`) connections with built-in
//!    TLS, UDP hole-punching, and automatic encrypted relay fallback via
//!    copyable `EndpointTicket` invites—zero port forwarding or server ops.
//! 2. **Room-code Relay (`nf-relay`)**: host and clients connect outbound to a
//!    lightweight relay server using a short 6-char room code (e.g. `ALPS-42`).
//! 3. **Direct TCP (`host:port`)**: direct connection for LAN, localhost, or
//!    Tailscale/VPN tables with no relay hop.
//!
//! All network I/O runs on dedicated background threads / Tokio tasks bridged to
//! the `egui` main loop via non-blocking [`std::sync::mpsc`] channels.

use crate::net::protocol::{decode_frame, encode_frame, ClientMsg, ServerMsg, MAX_FRAME_BYTES};
use iroh::endpoint::presets;
use iroh::{Endpoint, EndpointAddr, EndpointId, RelayMap, RelayMode, RelayUrl};
use iroh_tickets::endpoint::EndpointTicket;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub type PeerId = u32;

/// Default relay port for `nf-relay`.
pub const DEFAULT_RELAY_PORT: u16 = 7878;
/// Default direct listen port when hosting without a relay.
pub const DEFAULT_DIRECT_PORT: u16 = 7879;
/// QUIC ALPN identifier for Natural Frontiers multiplayer tables.
pub const IROH_ALPN: &[u8] = b"natural-frontiers/mp/1";
/// 1-byte stream prologue sent by clients so QUIC's lazy bi-stream wakes `accept_bi` immediately.
const IROH_STREAM_MAGIC: u8 = 0x4E;

fn iroh_runtime() -> Result<&'static tokio::runtime::Runtime, String> {
    static RT: OnceLock<Result<tokio::runtime::Runtime, String>> = OnceLock::new();
    RT.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .thread_name("nf-iroh")
            .enable_all()
            .build()
            .map_err(|e| format!("init tokio runtime: {e}"))
    })
    .as_ref()
    .map_err(Clone::clone)
}

async fn build_iroh_endpoint(local_only: bool, alpns: Vec<Vec<u8>>) -> Result<Endpoint, String> {
    if local_only {
        // Bind loopback explicitly: with unspecified 0.0.0.0/[::], iroh omits
        // 127.0.0.1/::1 whenever any LAN/WAN interface exists, causing host
        // firewalls (e.g. macOS Application Firewall) to drop loopback test traffic.
        let mut b = Endpoint::builder(presets::Minimal)
            .clear_ip_transports()
            .bind_addr((Ipv4Addr::LOCALHOST, 0))
            .map_err(|e| format!("iroh local bind_addr: {e}"))?;
        if !alpns.is_empty() {
            b = b.alpns(alpns);
        }
        return b.bind().await.map_err(|e| format!("iroh local bind: {e}"));
    }

    let mut b = Endpoint::builder(presets::N0);
    if !alpns.is_empty() {
        b = b.alpns(alpns);
    }
    if let Ok(raw) = std::env::var("NF_IROH_RELAY") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let url: RelayUrl = trimmed
                .parse()
                .map_err(|e| format!("invalid NF_IROH_RELAY '{trimmed}': {e}"))?;
            b = b.relay_mode(RelayMode::Custom(RelayMap::from(url)));
        }
    }
    b.bind().await.map_err(|e| format!("iroh bind: {e}"))
}

async fn write_blob_async(send: &mut iroh::endpoint::SendStream, payload: &[u8]) -> Result<(), String> {
    if payload.len() > MAX_FRAME_BYTES {
        return Err(format!("payload exceeds {MAX_FRAME_BYTES} bytes"));
    }
    let len = (payload.len() as u32).to_le_bytes();
    send.write_all(&len).await.map_err(|e| format!("quic write len: {e}"))?;
    send.write_all(payload)
        .await
        .map_err(|e| format!("quic write payload: {e}"))?;
    Ok(())
}

async fn read_blob_async(recv: &mut iroh::endpoint::RecvStream) -> Result<Vec<u8>, String> {
    let mut len_buf = [0u8; 4];
    recv.read_exact(&mut len_buf)
        .await
        .map_err(|e| format!("quic read len: {e}"))?;
    let len = u32::from_le_bytes(len_buf) as usize;
    if len > MAX_FRAME_BYTES {
        return Err(format!("incoming frame length {len} exceeds {MAX_FRAME_BYTES}"));
    }
    let mut buf = vec![0u8; len];
    recv.read_exact(&mut buf)
        .await
        .map_err(|e| format!("quic read payload: {e}"))?;
    Ok(buf)
}

/// Returns `true` when `raw` looks like an `iroh` invite ticket or bare 64-hex `EndpointId`.
pub fn is_iroh_target(raw: &str) -> bool {
    let s = raw.trim();
    if s.starts_with("iroh://") || s.starts_with("IROH://") {
        return true;
    }
    if s.len() >= 24 && s.starts_with("endpoint") && s.bytes().all(|b| b.is_ascii_alphanumeric()) {
        return true;
    }
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Parse an `iroh` ticket (`endpoint...`, `iroh://endpoint...`, or bare 64-hex `EndpointId`).
pub fn parse_iroh_target(raw: &str) -> Result<EndpointAddr, String> {
    let trimmed = raw.trim();
    let body = trimmed
        .strip_prefix("iroh://")
        .or_else(|| trimmed.strip_prefix("IROH://"))
        .unwrap_or(trimmed);
    if let Ok(ticket) = body.parse::<EndpointTicket>() {
        return Ok(ticket.endpoint_addr().clone());
    }
    if let Ok(id) = body.parse::<EndpointId>() {
        return Ok(EndpointAddr::new(id));
    }
    Err("invalid iroh ticket (expected 'endpoint...' ticket or 64-char EndpointId)".into())
}

/// Compact display label for long `iroh` tickets while preserving full copyable strings elsewhere.
pub fn short_join_info(info: &str) -> String {
    let trimmed = info.trim();
    if is_iroh_target(trimmed) && trimmed.len() > 28 {
        let body = trimmed
            .strip_prefix("iroh://")
            .or_else(|| trimmed.strip_prefix("IROH://"))
            .unwrap_or(trimmed);
        if body.len() > 22 {
            let head = &body[..12];
            let tail = &body[body.len() - 6..];
            return format!("iroh:{head}…{tail}");
        }
    }
    trimmed.to_string()
}

// ---------------------------------------------------------------------------
// Length-prefixed frame I/O
// ---------------------------------------------------------------------------

fn write_blob(stream: &mut TcpStream, payload: &[u8]) -> Result<(), String> {
    if payload.len() > MAX_FRAME_BYTES {
        return Err(format!("payload exceeds {MAX_FRAME_BYTES} bytes"));
    }
    let len = (payload.len() as u32).to_le_bytes();
    stream.write_all(&len).map_err(|e| format!("write len: {e}"))?;
    stream.write_all(payload).map_err(|e| format!("write payload: {e}"))?;
    stream.flush().map_err(|e| format!("flush: {e}"))?;
    Ok(())
}

fn read_blob(stream: &mut TcpStream) -> Result<Vec<u8>, String> {
    let mut len_buf = [0u8; 4];
    stream.read_exact(&mut len_buf).map_err(|e| format!("read len: {e}"))?;
    let len = u32::from_le_bytes(len_buf) as usize;
    if len > MAX_FRAME_BYTES {
        return Err(format!("incoming frame length {len} exceeds {MAX_FRAME_BYTES}"));
    }
    let mut buf = vec![0u8; len];
    stream.read_exact(&mut buf).map_err(|e| format!("read payload: {e}"))?;
    Ok(buf)
}

// ---------------------------------------------------------------------------
// Relay wire protocol (opaque packet forwarding keyed by room code)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
enum RelayHandshake {
    Host { preferred_code: Option<String> },
    Join { room_code: String },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
enum RelayHandshakeReply {
    Hosted { room_code: String },
    Joined { peer_id: PeerId },
    Error(String),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
enum RelayFrame {
    PeerConnected(PeerId),
    PeerDisconnected(PeerId),
    Data { peer_id: PeerId, payload: Vec<u8> },
}

fn normalize_room_code(raw: &str) -> String {
    raw.trim().to_ascii_uppercase()
}

fn generate_room_code(existing: &HashMap<String, Arc<Mutex<RelayRoom>>>) -> String {
    const WORDS: &[&str] = &[
        "ALPS", "NILE", "RHINE", "DOVER", "SUEZ", "MALTA", "DANUB", "VOLGA",
        "ELBE", "TAGUS", "LOIRE", "THAME", "TIBER", "BOSPH", "CRIME", "GIBRA",
    ];
    let mut seed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0x5A17_9E37u64, |d| d.as_nanos() as u64);
    for attempt in 0..256u64 {
        seed ^= seed.wrapping_add(attempt * 0x9E37_79B9);
        seed ^= seed >> 12;
        seed ^= seed << 25;
        seed ^= seed >> 27;
        let word = WORDS[(seed as usize) % WORDS.len()];
        let num = ((seed >> 16) % 90 + 10) as u32;
        let code = format!("{word}-{num}");
        if !existing.contains_key(&code) {
            return code;
        }
    }
    format!("NF-{:04}", (seed % 10_000) as u32)
}

struct RelayRoom {
    host_tx: Sender<Vec<u8>>,
    clients: HashMap<PeerId, Sender<Vec<u8>>>,
    next_peer: PeerId,
}

/// Run a lightweight multi-room relay server on `listener` until `stop` is set
/// (used by both `src/bin/nf-relay.rs` and automated integration tests).
pub fn run_relay_server(listener: TcpListener, stop: Arc<AtomicBool>) {
    let _ = listener.set_nonblocking(true);
    let rooms: Arc<Mutex<HashMap<String, Arc<Mutex<RelayRoom>>>>> = Arc::new(Mutex::new(HashMap::new()));

    while !stop.load(Ordering::Relaxed) {
        match listener.accept() {
            Ok((stream, _addr)) => {
                let _ = stream.set_nonblocking(false);
                let _ = stream.set_nodelay(true);
                let rooms_c = Arc::clone(&rooms);
                thread::spawn(move || handle_relay_conn(stream, rooms_c));
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(5));
            }
            Err(_) => {
                thread::sleep(Duration::from_millis(10));
            }
        }
    }
}

fn spawn_writer_thread(mut stream: TcpStream, rx: Receiver<Vec<u8>>) {
    thread::spawn(move || {
        while let Ok(blob) = rx.recv() {
            if write_blob(&mut stream, &blob).is_err() {
                break;
            }
        }
        let _ = stream.shutdown(std::net::Shutdown::Both);
    });
}

fn handle_relay_conn(mut stream: TcpStream, rooms: Arc<Mutex<HashMap<String, Arc<Mutex<RelayRoom>>>>>) {
    let Ok(hs_blob) = read_blob(&mut stream) else { return };
    let Ok(hs) = decode_frame::<RelayHandshake>(&hs_blob) else { return };

    match hs {
        RelayHandshake::Host { preferred_code } => {
            let (host_tx, host_rx) = mpsc::channel::<Vec<u8>>();
            let code = {
                let mut map = rooms.lock().unwrap();
                let chosen = preferred_code
                    .map(|c| normalize_room_code(&c))
                    .filter(|c| !c.is_empty() && !map.contains_key(c))
                    .unwrap_or_else(|| generate_room_code(&map));
                let room = Arc::new(Mutex::new(RelayRoom {
                    host_tx: host_tx.clone(),
                    clients: HashMap::new(),
                    next_peer: 1,
                }));
                map.insert(chosen.clone(), room);
                chosen
            };
            let reply = encode_frame(&RelayHandshakeReply::Hosted { room_code: code.clone() }).unwrap();
            if write_blob(&mut stream, &reply).is_err() {
                rooms.lock().unwrap().remove(&code);
                return;
            }
            let Ok(writer_stream) = stream.try_clone() else {
                rooms.lock().unwrap().remove(&code);
                return;
            };
            spawn_writer_thread(writer_stream, host_rx);

            // Forward host frames to target client peers.
            let room_arc = rooms.lock().unwrap().get(&code).cloned();
            let Some(room_arc) = room_arc else { return };
            while let Ok(blob) = read_blob(&mut stream) {
                let Ok(frame) = decode_frame::<RelayFrame>(&blob) else { break };
                if let RelayFrame::Data { peer_id, payload } = frame {
                    let tx = room_arc.lock().unwrap().clients.get(&peer_id).cloned();
                    if let Some(tx) = tx {
                        let _ = tx.send(payload);
                    }
                }
            }
            // Host disconnected: tear down room and drop all client senders.
            rooms.lock().unwrap().remove(&code);
            room_arc.lock().unwrap().clients.clear();
        }
        RelayHandshake::Join { room_code } => {
            let code = normalize_room_code(&room_code);
            let room_arc = rooms.lock().unwrap().get(&code).cloned();
            let Some(room_arc) = room_arc else {
                if let Ok(err) = encode_frame(&RelayHandshakeReply::Error(format!("Room '{code}' not found"))) {
                    let _ = write_blob(&mut stream, &err);
                }
                return;
            };
            let (client_tx, client_rx) = mpsc::channel::<Vec<u8>>();
            let (peer_id, host_tx) = {
                let mut r = room_arc.lock().unwrap();
                let pid = r.next_peer;
                r.next_peer = r.next_peer.wrapping_add(1).max(1);
                r.clients.insert(pid, client_tx);
                (pid, r.host_tx.clone())
            };
            let reply = encode_frame(&RelayHandshakeReply::Joined { peer_id }).unwrap();
            if write_blob(&mut stream, &reply).is_err() {
                room_arc.lock().unwrap().clients.remove(&peer_id);
                return;
            }
            let Ok(writer_stream) = stream.try_clone() else {
                room_arc.lock().unwrap().clients.remove(&peer_id);
                return;
            };
            spawn_writer_thread(writer_stream, client_rx);

            if let Ok(conn_frame) = encode_frame(&RelayFrame::PeerConnected(peer_id)) {
                let _ = host_tx.send(conn_frame);
            }
            while let Ok(payload) = read_blob(&mut stream) {
                if let Ok(wrapped) = encode_frame(&RelayFrame::Data { peer_id, payload }) {
                    if host_tx.send(wrapped).is_err() {
                        break;
                    }
                }
            }
            room_arc.lock().unwrap().clients.remove(&peer_id);
            if let Ok(disc_frame) = encode_frame(&RelayFrame::PeerDisconnected(peer_id)) {
                let _ = host_tx.send(disc_frame);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// HostEndpoint & ClientEndpoint (unified interface over Direct TCP & Relay)
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub enum HostNetEvent {
    PeerConnected(PeerId),
    PeerDisconnected(PeerId),
    Message(PeerId, ClientMsg),
    TransportError(String),
}

#[derive(Debug)]
pub enum ClientNetEvent {
    Message(ServerMsg),
    Disconnected(String),
}

enum HostBackend {
    Iroh {
        peers: Arc<Mutex<HashMap<PeerId, tokio::sync::mpsc::UnboundedSender<Vec<u8>>>>>,
        endpoint: Endpoint,
        stop: Arc<AtomicBool>,
    },
    Direct {
        peers: Arc<Mutex<HashMap<PeerId, Sender<Vec<u8>>>>>,
        stop: Arc<AtomicBool>,
    },
    Relay {
        relay_tx: Sender<Vec<u8>>,
        stop: Arc<AtomicBool>,
    },
}

/// Non-blocking host networking handle owned by `HostSession`.
pub struct HostEndpoint {
    pub join_info: String,
    pub local_addr: Option<SocketAddr>,
    pub room_code: Option<String>,
    rx: Receiver<HostNetEvent>,
    backend: HostBackend,
}

impl HostEndpoint {
    /// Start hosting over `iroh` encrypted QUIC P2P + automatic relay fallback.
    pub fn bind_iroh() -> Result<Self, String> {
        Self::bind_iroh_inner(false)
    }

    /// Local-only `iroh` endpoint (`presets::Minimal`, no external relay/DNS) for offline loopback tests.
    pub fn bind_iroh_local() -> Result<Self, String> {
        Self::bind_iroh_inner(true)
    }

    fn bind_iroh_inner(local_only: bool) -> Result<Self, String> {
        let rt = iroh_runtime()?;
        let (endpoint, ticket) = rt.block_on(async {
            let endpoint = build_iroh_endpoint(local_only, vec![IROH_ALPN.to_vec()]).await?;
            if !local_only {
                let _ = tokio::time::timeout(Duration::from_secs(4), endpoint.online()).await;
            }
            let addr = endpoint.addr();
            let ticket = EndpointTicket::new(addr).to_string();
            Ok::<_, String>((endpoint, ticket))
        })?;

        let (ev_tx, ev_rx) = mpsc::channel::<HostNetEvent>();
        let peers: Arc<Mutex<HashMap<PeerId, tokio::sync::mpsc::UnboundedSender<Vec<u8>>>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let next_peer = Arc::new(AtomicU32::new(1));

        let ep_accept = endpoint.clone();
        let peers_c = Arc::clone(&peers);
        let stop_c = Arc::clone(&stop);
        rt.spawn(async move {
            while let Some(incoming) = ep_accept.accept().await {
                if stop_c.load(Ordering::Relaxed) {
                    break;
                }
                let ev_tx_p = ev_tx.clone();
                let peers_p = Arc::clone(&peers_c);
                let stop_p = Arc::clone(&stop_c);
                let next_p = Arc::clone(&next_peer);
                tokio::spawn(async move {
                    let Ok(accepting) = incoming.accept() else { return };
                    let Ok(conn) = accepting.await else { return };
                    let Ok((mut send, mut recv)) = conn.accept_bi().await else {
                        conn.close(1u32.into(), b"bi failed");
                        return;
                    };
                    let mut magic = [0u8; 1];
                    if recv.read_exact(&mut magic).await.is_err() || magic[0] != IROH_STREAM_MAGIC {
                        conn.close(1u32.into(), b"bad prologue");
                        return;
                    }

                    let mut pid = next_p.fetch_add(1, Ordering::Relaxed);
                    if pid == 0 {
                        pid = next_p.fetch_add(1, Ordering::Relaxed).max(1);
                    }
                    let (tx, mut write_rx) = tokio::sync::mpsc::unbounded_channel::<Vec<u8>>();
                    peers_p.lock().unwrap().insert(pid, tx);
                    let _ = ev_tx_p.send(HostNetEvent::PeerConnected(pid));

                    let writer = tokio::spawn(async move {
                        while let Some(payload) = write_rx.recv().await {
                            if write_blob_async(&mut send, &payload).await.is_err() {
                                break;
                            }
                        }
                        let _ = send.finish();
                    });

                    while !stop_p.load(Ordering::Relaxed) {
                        match read_blob_async(&mut recv).await {
                            Ok(blob) => match decode_frame::<ClientMsg>(&blob) {
                                Ok(msg) => {
                                    if ev_tx_p.send(HostNetEvent::Message(pid, msg)).is_err() {
                                        break;
                                    }
                                }
                                Err(e) => {
                                    let _ = ev_tx_p.send(HostNetEvent::TransportError(format!(
                                        "peer {pid} decode error: {e}"
                                    )));
                                    break;
                                }
                            },
                            Err(_) => break,
                        }
                    }

                    peers_p.lock().unwrap().remove(&pid);
                    writer.abort();
                    conn.close(0u32.into(), b"closed");
                    let _ = ev_tx_p.send(HostNetEvent::PeerDisconnected(pid));
                });
            }
        });

        Ok(Self {
            join_info: ticket,
            local_addr: None,
            room_code: None,
            rx: ev_rx,
            backend: HostBackend::Iroh { peers, endpoint, stop },
        })
    }
    /// Start hosting directly on `bind_addr` (e.g. `"0.0.0.0:7879"` or `"127.0.0.1:0"`).
    pub fn bind_direct(bind_addr: &str) -> Result<Self, String> {
        let listener = TcpListener::bind(bind_addr).map_err(|e| format!("bind {bind_addr}: {e}"))?;
        let local_addr = listener.local_addr().map_err(|e| format!("local_addr: {e}"))?;
        let _ = listener.set_nonblocking(true);

        let (ev_tx, ev_rx) = mpsc::channel::<HostNetEvent>();
        let peers: Arc<Mutex<HashMap<PeerId, Sender<Vec<u8>>>>> = Arc::new(Mutex::new(HashMap::new()));
        let stop = Arc::new(AtomicBool::new(false));

        let peers_c = Arc::clone(&peers);
        let stop_c = Arc::clone(&stop);
        thread::spawn(move || {
            let mut next_peer: PeerId = 1;
            while !stop_c.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_nodelay(true);
                        let pid = next_peer;
                        next_peer = next_peer.wrapping_add(1).max(1);
                        let (tx, rx) = mpsc::channel::<Vec<u8>>();
                        let Ok(writer_stream) = stream.try_clone() else { continue };
                        spawn_writer_thread(writer_stream, rx);
                        peers_c.lock().unwrap().insert(pid, tx);
                        let _ = ev_tx.send(HostNetEvent::PeerConnected(pid));

                        let ev_tx_c = ev_tx.clone();
                        let peers_r = Arc::clone(&peers_c);
                        let stop_r = Arc::clone(&stop_c);
                        thread::spawn(move || {
                            while !stop_r.load(Ordering::Relaxed) {
                                match read_blob(&mut stream) {
                                    Ok(blob) => match decode_frame::<ClientMsg>(&blob) {
                                        Ok(msg) => {
                                            if ev_tx_c.send(HostNetEvent::Message(pid, msg)).is_err() {
                                                break;
                                            }
                                        }
                                        Err(e) => {
                                            let _ = ev_tx_c.send(HostNetEvent::TransportError(format!(
                                                "peer {pid} decode error: {e}"
                                            )));
                                            break;
                                        }
                                    },
                                    Err(_) => break,
                                }
                            }
                            peers_r.lock().unwrap().remove(&pid);
                            let _ = ev_tx_c.send(HostNetEvent::PeerDisconnected(pid));
                        });
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => {
                        thread::sleep(Duration::from_millis(10));
                    }
                }
            }
        });

        Ok(Self {
            join_info: local_addr.to_string(),
            local_addr: Some(local_addr),
            room_code: None,
            rx: ev_rx,
            backend: HostBackend::Direct { peers, stop },
        })
    }

    /// Connect outbound to an `nf-relay` server and claim a room code.
    pub fn connect_relay(relay_addr: &str, preferred_code: Option<String>) -> Result<Self, String> {
        let mut stream = connect_with_timeout(relay_addr, Duration::from_secs(5))?;
        let hs = encode_frame(&RelayHandshake::Host { preferred_code })?;
        write_blob(&mut stream, &hs)?;
        let reply_blob = read_blob(&mut stream)?;
        let reply: RelayHandshakeReply = decode_frame(&reply_blob)?;
        let room_code = match reply {
            RelayHandshakeReply::Hosted { room_code } => room_code,
            RelayHandshakeReply::Error(e) => return Err(e),
            _ => return Err("unexpected relay handshake reply".into()),
        };

        let (ev_tx, ev_rx) = mpsc::channel::<HostNetEvent>();
        let (relay_tx, relay_rx) = mpsc::channel::<Vec<u8>>();
        let stop = Arc::new(AtomicBool::new(false));

        let writer_stream = stream.try_clone().map_err(|e| format!("clone socket: {e}"))?;
        spawn_writer_thread(writer_stream, relay_rx);

        let stop_c = Arc::clone(&stop);
        thread::spawn(move || {
            while !stop_c.load(Ordering::Relaxed) {
                match read_blob(&mut stream) {
                    Ok(blob) => match decode_frame::<RelayFrame>(&blob) {
                        Ok(RelayFrame::PeerConnected(pid)) => {
                            let _ = ev_tx.send(HostNetEvent::PeerConnected(pid));
                        }
                        Ok(RelayFrame::PeerDisconnected(pid)) => {
                            let _ = ev_tx.send(HostNetEvent::PeerDisconnected(pid));
                        }
                        Ok(RelayFrame::Data { peer_id, payload }) => match decode_frame::<ClientMsg>(&payload) {
                            Ok(msg) => {
                                let _ = ev_tx.send(HostNetEvent::Message(peer_id, msg));
                            }
                            Err(e) => {
                                let _ = ev_tx.send(HostNetEvent::TransportError(format!(
                                    "peer {peer_id} decode: {e}"
                                )));
                            }
                        },
                        Err(e) => {
                            let _ = ev_tx.send(HostNetEvent::TransportError(format!("relay frame decode: {e}")));
                            break;
                        }
                    },
                    Err(e) => {
                        let _ = ev_tx.send(HostNetEvent::TransportError(format!("relay disconnected: {e}")));
                        break;
                    }
                }
            }
        });

        Ok(Self {
            join_info: format!("relay://{relay_addr}/{room_code}"),
            local_addr: None,
            room_code: Some(room_code),
            rx: ev_rx,
            backend: HostBackend::Relay { relay_tx, stop },
        })
    }

    pub fn try_recv(&self) -> Option<HostNetEvent> {
        self.rx.try_recv().ok()
    }

    pub fn send(&self, peer_id: PeerId, msg: &ServerMsg) -> Result<(), String> {
        let payload = encode_frame(msg)?;
        match &self.backend {
            HostBackend::Iroh { peers, .. } => {
                if let Some(tx) = peers.lock().unwrap().get(&peer_id) {
                    tx.send(payload).map_err(|_| format!("peer {peer_id} channel closed"))
                } else {
                    Err(format!("peer {peer_id} not connected"))
                }
            }
            HostBackend::Direct { peers, .. } => {
                if let Some(tx) = peers.lock().unwrap().get(&peer_id) {
                    tx.send(payload).map_err(|_| format!("peer {peer_id} channel closed"))
                } else {
                    Err(format!("peer {peer_id} not connected"))
                }
            }
            HostBackend::Relay { relay_tx, .. } => {
                let wrapped = encode_frame(&RelayFrame::Data { peer_id, payload })?;
                relay_tx.send(wrapped).map_err(|_| "relay channel closed".into())
            }
        }
    }

    pub fn shutdown(&self) {
        match &self.backend {
            HostBackend::Iroh { peers, endpoint, stop } => {
                if !stop.swap(true, Ordering::Relaxed) {
                    peers.lock().unwrap().clear();
                    if let Ok(rt) = iroh_runtime() {
                        let ep = endpoint.clone();
                        rt.spawn(async move {
                            ep.close().await;
                        });
                    }
                }
            }
            HostBackend::Direct { peers, stop } => {
                stop.store(true, Ordering::Relaxed);
                peers.lock().unwrap().clear();
            }
            HostBackend::Relay { stop, .. } => {
                stop.store(true, Ordering::Relaxed);
            }
        }
    }
}

impl Drop for HostEndpoint {
    fn drop(&mut self) {
        self.shutdown();
    }
}

enum ClientBackend {
    Tcp {
        tx: Sender<Vec<u8>>,
        stop: Arc<AtomicBool>,
    },
    Iroh {
        tx: tokio::sync::mpsc::UnboundedSender<Vec<u8>>,
        endpoint: Endpoint,
        conn: iroh::endpoint::Connection,
        stop: Arc<AtomicBool>,
    },
}

/// Non-blocking client networking handle owned by `ClientSession`.
pub struct ClientEndpoint {
    rx: Receiver<ClientNetEvent>,
    backend: ClientBackend,
}

impl ClientEndpoint {
    /// Connect to an `iroh` host via an `EndpointTicket` (or `iroh://...` / bare `EndpointId`).
    pub fn connect_iroh(target: &str) -> Result<Self, String> {
        Self::connect_iroh_inner(target, false)
    }

    /// Local-only `iroh` client (`presets::Minimal`) for deterministic offline loopback tests.
    pub fn connect_iroh_local(target: &str) -> Result<Self, String> {
        Self::connect_iroh_inner(target, true)
    }

    fn connect_iroh_inner(target: &str, local_only: bool) -> Result<Self, String> {
        let addr = parse_iroh_target(target)?;
        let rt = iroh_runtime()?;
        let (endpoint, conn, send, recv) = rt.block_on(async {
            let endpoint = build_iroh_endpoint(local_only, Vec::new()).await?;
            let connect_fut = endpoint.connect(addr, IROH_ALPN);
            let conn = tokio::time::timeout(Duration::from_secs(15), connect_fut)
                .await
                .map_err(|_| "iroh connect timed out".to_string())?
                .map_err(|e| format!("iroh connect: {e}"))?;
            let (mut send, recv) = conn
                .open_bi()
                .await
                .map_err(|e| format!("iroh open_bi: {e}"))?;
            send.write_all(&[IROH_STREAM_MAGIC])
                .await
                .map_err(|e| format!("iroh stream prologue: {e}"))?;
            Ok::<_, String>((endpoint, conn, send, recv))
        })?;

        let (tx, mut write_rx) = tokio::sync::mpsc::unbounded_channel::<Vec<u8>>();
        let (ev_tx, ev_rx) = mpsc::channel::<ClientNetEvent>();
        let stop = Arc::new(AtomicBool::new(false));

        let mut send = send;
        let conn_w = conn.clone();
        rt.spawn(async move {
            while let Some(payload) = write_rx.recv().await {
                if write_blob_async(&mut send, &payload).await.is_err() {
                    break;
                }
            }
            let _ = send.finish();
            drop(conn_w);
        });

        let mut recv = recv;
        let stop_r = Arc::clone(&stop);
        let conn_r = conn.clone();
        rt.spawn(async move {
            while !stop_r.load(Ordering::Relaxed) {
                match read_blob_async(&mut recv).await {
                    Ok(blob) => match decode_frame::<ServerMsg>(&blob) {
                        Ok(msg) => {
                            if ev_tx.send(ClientNetEvent::Message(msg)).is_err() {
                                break;
                            }
                        }
                        Err(e) => {
                            let _ = ev_tx.send(ClientNetEvent::Disconnected(format!("decode error: {e}")));
                            break;
                        }
                    },
                    Err(e) => {
                        if !stop_r.load(Ordering::Relaxed) {
                            let _ = ev_tx.send(ClientNetEvent::Disconnected(format!("disconnected: {e}")));
                        }
                        break;
                    }
                }
            }
            conn_r.close(0u32.into(), b"closed");
        });

        Ok(Self {
            rx: ev_rx,
            backend: ClientBackend::Iroh {
                tx,
                endpoint,
                conn,
                stop,
            },
        })
    }

    /// Connect directly to a host at `host_addr` (e.g. `"127.0.0.1:7879"`).
    pub fn connect_direct(host_addr: &str) -> Result<Self, String> {
        let stream = connect_with_timeout(host_addr, Duration::from_secs(5))?;
        Self::from_stream(stream)
    }

    /// Connect to a hosted room via an `nf-relay` server.
    pub fn connect_relay(relay_addr: &str, room_code: &str) -> Result<Self, String> {
        let mut stream = connect_with_timeout(relay_addr, Duration::from_secs(5))?;
        let hs = encode_frame(&RelayHandshake::Join {
            room_code: normalize_room_code(room_code),
        })?;
        write_blob(&mut stream, &hs)?;
        let reply_blob = read_blob(&mut stream)?;
        let reply: RelayHandshakeReply = decode_frame(&reply_blob)?;
        match reply {
            RelayHandshakeReply::Joined { .. } => Self::from_stream(stream),
            RelayHandshakeReply::Error(e) => Err(e),
            _ => Err("unexpected relay join reply".into()),
        }
    }

    /// Parse an `iroh` ticket, `"relay://host:port/CODE"`, or `"host:port"` and connect.
    pub fn connect_target(target: &str) -> Result<Self, String> {
        let trimmed = target.trim();
        if is_iroh_target(trimmed) {
            Self::connect_iroh(trimmed)
        } else if let Some(rest) = trimmed.strip_prefix("relay://") {
            let (addr, code) = rest
                .rsplit_once('/')
                .ok_or("Relay target must look like relay://host:port/ROOM-CODE")?;
            Self::connect_relay(addr, code)
        } else {
            Self::connect_direct(trimmed)
        }
    }

    fn from_stream(mut stream: TcpStream) -> Result<Self, String> {
        let (tx, write_rx) = mpsc::channel::<Vec<u8>>();
        let (ev_tx, ev_rx) = mpsc::channel::<ClientNetEvent>();
        let stop = Arc::new(AtomicBool::new(false));

        let writer_stream = stream.try_clone().map_err(|e| format!("clone socket: {e}"))?;
        spawn_writer_thread(writer_stream, write_rx);

        let stop_c = Arc::clone(&stop);
        thread::spawn(move || {
            while !stop_c.load(Ordering::Relaxed) {
                match read_blob(&mut stream) {
                    Ok(blob) => match decode_frame::<ServerMsg>(&blob) {
                        Ok(msg) => {
                            if ev_tx.send(ClientNetEvent::Message(msg)).is_err() {
                                break;
                            }
                        }
                        Err(e) => {
                            let _ = ev_tx.send(ClientNetEvent::Disconnected(format!("decode error: {e}")));
                            break;
                        }
                    },
                    Err(e) => {
                        let _ = ev_tx.send(ClientNetEvent::Disconnected(format!("disconnected: {e}")));
                        break;
                    }
                }
            }
        });

        Ok(Self {
            rx: ev_rx,
            backend: ClientBackend::Tcp { tx, stop },
        })
    }

    pub fn send(&self, msg: &ClientMsg) -> Result<(), String> {
        let payload = encode_frame(msg)?;
        match &self.backend {
            ClientBackend::Tcp { tx, .. } => tx.send(payload).map_err(|_| "connection closed".into()),
            ClientBackend::Iroh { tx, .. } => tx.send(payload).map_err(|_| "connection closed".into()),
        }
    }

    pub fn try_recv(&self) -> Option<ClientNetEvent> {
        self.rx.try_recv().ok()
    }

    pub fn disconnect(&self) {
        match &self.backend {
            ClientBackend::Tcp { stop, .. } => {
                stop.store(true, Ordering::Relaxed);
            }
            ClientBackend::Iroh {
                endpoint, conn, stop, ..
            } => {
                if !stop.swap(true, Ordering::Relaxed) {
                    if let Ok(rt) = iroh_runtime() {
                        let ep = endpoint.clone();
                        let c = conn.clone();
                        rt.spawn(async move {
                            // Brief grace window so a preceding `ClientMsg::Leave` flushes before close.
                            tokio::time::sleep(Duration::from_millis(20)).await;
                            c.close(0u32.into(), b"bye");
                            ep.close().await;
                        });
                    }
                }
            }
        }
    }
}

impl Drop for ClientEndpoint {
    fn drop(&mut self) {
        self.disconnect();
    }
}

fn connect_with_timeout(addr: &str, timeout: Duration) -> Result<TcpStream, String> {
    let sock = addr
        .to_socket_addrs()
        .map_err(|e| format!("resolve {addr}: {e}"))?
        .next()
        .ok_or_else(|| format!("no address resolved for {addr}"))?;
    let stream = TcpStream::connect_timeout(&sock, timeout).map_err(|e| format!("connect {addr}: {e}"))?;
    let _ = stream.set_nodelay(true);
    Ok(stream)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::net::protocol::{ChatChannel, ChatMessage, PROTOCOL_VERSION};
    use std::time::Instant;

    #[test]
    fn iroh_target_detection_and_short_label() {
        let host = HostEndpoint::bind_iroh_local().expect("bind local iroh");
        let ticket = host.join_info.clone();
        assert!(ticket.starts_with("endpoint"), "ticket should start with 'endpoint': {ticket}");
        assert!(is_iroh_target(&ticket));
        assert!(is_iroh_target(&format!("iroh://{ticket}")));
        assert!(!is_iroh_target("ALPS-42"));
        assert!(!is_iroh_target("127.0.0.1:7879"));
        assert!(!is_iroh_target("relay://127.0.0.1:7878/ALPS-42"));

        let parsed = parse_iroh_target(&ticket).expect("parse ticket");
        let parsed_prefixed = parse_iroh_target(&format!("iroh://{ticket}")).expect("parse iroh:// ticket");
        assert_eq!(parsed.id, parsed_prefixed.id);
        let local_ips: Vec<_> = parsed.ip_addrs().collect();
        assert!(!local_ips.is_empty(), "local iroh ticket should include a bound address");
        assert!(
            local_ips.iter().all(|addr| addr.ip().is_loopback()),
            "local iroh ticket should bind loopback only, got: {local_ips:?}"
        );

        let short = short_join_info(&ticket);
        assert!(short.starts_with("iroh:endpoint"));
        assert!(short.len() < ticket.len());
        assert_eq!(short_join_info("127.0.0.1:7879"), "127.0.0.1:7879");
    }

    #[test]
    fn iroh_local_roundtrip_connect_exchange_and_disconnect() {
        let host = HostEndpoint::bind_iroh_local().expect("bind local iroh");
        let ticket = host.join_info.clone();
        let client = ClientEndpoint::connect_iroh_local(&ticket).expect("connect local iroh");

        // Host must see PeerConnected immediately from the stream prologue.
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut peer_id = None;
        while Instant::now() < deadline && peer_id.is_none() {
            if let Some(HostNetEvent::PeerConnected(pid)) = host.try_recv() {
                peer_id = Some(pid);
            } else {
                thread::sleep(Duration::from_millis(5));
            }
        }
        let pid = peer_id.expect("host should observe PeerConnected");

        // Client -> Host message.
        client
            .send(&ClientMsg::Hello {
                protocol_version: PROTOCOL_VERSION,
                player_name: "Napoleon".into(),
                reconnect_token: Some(42),
            })
            .expect("client send hello");

        let deadline = Instant::now() + Duration::from_secs(5);
        let mut got_hello = false;
        while Instant::now() < deadline && !got_hello {
            if let Some(HostNetEvent::Message(from, ClientMsg::Hello { player_name, reconnect_token, .. })) =
                host.try_recv()
            {
                assert_eq!(from, pid);
                assert_eq!(player_name, "Napoleon");
                assert_eq!(reconnect_token, Some(42));
                got_hello = true;
            } else {
                thread::sleep(Duration::from_millis(5));
            }
        }
        assert!(got_hello, "host should receive Hello over iroh QUIC");

        // Host -> Client message.
        let sample_chat = ChatMessage {
            id: 7,
            from: crate::campaign::PlayerId(1),
            from_name: "Host".into(),
            from_polity: Some(0),
            channel: ChatChannel::Table,
            text: "Vive la Republique".into(),
            sim_day: 12.5,
        };
        host.send(pid, &ServerMsg::Chat(sample_chat.clone()))
            .expect("host send chat");

        let deadline = Instant::now() + Duration::from_secs(5);
        let mut got_chat = false;
        while Instant::now() < deadline && !got_chat {
            if let Some(ClientNetEvent::Message(ServerMsg::Chat(msg))) = client.try_recv() {
                assert_eq!(msg.id, 7);
                assert_eq!(msg.text, "Vive la Republique");
                got_chat = true;
            } else {
                thread::sleep(Duration::from_millis(5));
            }
        }
        assert!(got_chat, "client should receive Chat over iroh QUIC");

        // Dropping client should promptly trigger PeerDisconnected on the host.
        drop(client);
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut got_disc = false;
        while Instant::now() < deadline && !got_disc {
            if let Some(HostNetEvent::PeerDisconnected(who)) = host.try_recv() {
                assert_eq!(who, pid);
                got_disc = true;
            } else {
                thread::sleep(Duration::from_millis(5));
            }
        }
        assert!(got_disc, "host should observe PeerDisconnected after client drop");
    }
}
