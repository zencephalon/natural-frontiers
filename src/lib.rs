//! Natural Frontiers: a pausable real-time geopolitical campaign on a
//! continuous 0.25 deg Earth, where influence flows as a GPU-simulated fluid
//! shaped by real terrain, rivers, seas and straits.
//!
//! * [`continuum`]: the baked 1440x720 Earth raster + overlays and spherical math.
//! * [`gpu_sim`]: the OpenGL fragment-shader influence PDE (land + sea, 8 polities).
//! * [`continuum_globe`]: the displaced-relief globe renderer, overlays and ribbons.
//! * [`pathfind`]: continuous land / sea / amphibious A* routing on the raster.
//! * [`alerts`]: player-facing danger alerts (invasions, sieges, losses, wars) and the threat board.
//! * [`campaign`]: cities, ports, shipping lanes, armies, fleets, economy and AI.
//! * [`music`]: the adaptive orchestral score (mood director + crossfading playback).
//! * [`settings`]: persistent user settings (font sizes, UI scale, audio, map/HUD defaults).
//! * [`telemetry`]: session logs (`runs/`), save / load (`saves/`) and bug-report bundles.

pub mod alerts;
pub mod campaign;
pub mod command;
pub mod continuum;
pub mod continuum_globe;
pub mod gpu_sim;
pub mod music;
pub mod net;
pub mod pathfind;
pub mod settings;
pub mod summary;
pub mod tech;
pub mod telemetry;
pub mod tutorial;
