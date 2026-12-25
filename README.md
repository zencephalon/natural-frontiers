# Natural Frontiers

A pausable real-time geopolitical campaign on a continuous 0.25° Earth. In this game, **influence is a fluid**: every City, Port, Army and Fleet pumps its power into a GPU-simulated influence field. That field flows across fertile plains, races down great rivers, stalls against the Alps, Himalaya and Sahara, squeezes through Gibraltar and the Bosporus, and collides with rival powers in soft, contested marchlands. There are no hard borders.

Rust + `eframe`/`egui` + OpenGL 3.3 core (runs on macOS' GL 4.1 profile; no compute shaders).

## Quickstart

```bash
# 1. Download & bake real Earth data (NOAA ETOPO 2022 + Natural Earth).
uv run scripts/bake_world.py        # raw datasets in data/raw/ + data/overlays.bin
uv run scripts/bake_continuum.py    # data/continuum.bin (1440x720 sim), data/visual_4k.bin (4K relief), data/places.bin (1,402 places)

# 2. Play.
cargo run --release
```

The prototype that used an H3 hex grid is preserved at the git tag `hex-v1`.

## Controls

| Input | Action |
| --- | --- |
| **Space** | Pause / resume |
| **+ / −** | Faster / slower (1× is 1.5 simulated days per second) |
| **Left-drag** | Turn the globe (a short click never turns it) |
| **Scroll** | Zoom |
| **Left-click** | Select a unit or city (Shift-click, Shift/Cmd-drag a box, or double-click to select several), or use the active build tool |
| **Right-click** (or Control-click on a Mac) | March or sail the selection (snaps to city centers), or pursue a visible enemy unit. Hold **Shift** to queue multi-waypoint routes; hold **Option/Alt** to march overland only |
| **1 – 6** | Command dock: Command, City, Army, Fleet, Scout, Road or railway |
| **S / M / H / P / X** | Split, merge, halt, engage or hold, disband |
| **D / G / B / T / L / O** | Diplomacy, Relations, Cities, Research, Ledger, forces list |
| **F1** | Every key and mouse action on one sheet |
| **Cmd/Ctrl ,** | Settings: text size, map labels, music, map layers, automatic pauses |
| **Cmd/Ctrl + / −** | Text size |
| **F12 / F9** | Save a bug-report bundle to `runs/latest/reports/` (`F12`), live GPU pixel inspector (`F9`) |
| **Esc** | Back to Command, close a window, or clear the selection |

The app opens on a **start screen** beside a live globe. Pick a map (**Europe & Med**, **Eurasia**, **Americas**, **Ancient Med**, **Warring States**, **World Powers**, **Global 64**, **Custom Start**, or the 10-stage interactive **Tutorial**), an era, and a realm (from the list or on the globe), or watch the AI fight it out. Saved campaigns and multiplayer have their own tabs. Playable games begin **paused** at Day 0 so you can survey your frontier and give opening orders. Observer games start live at 2× with full map visibility, speeds up to 16× (keys `1`–`5`), world standings, a jump to the next front, and mid-game **Take command** (or **Switch to Observer Mode** from the menu).

The top bar shows your realm, treasury, manpower, research and forces, with breakdowns on hover, then the clock, the main screens and the menu. Sieges, blockades and treaty offers appear just below it and jump to the trouble when clicked. The strip at the bottom right switches fog, sea control, shipping lanes, roads, place names and the event log. In **Custom Start**, click any land on Earth to found your capital; rival realms rise around it.

Declaring war, breaking an alliance and leaving a multiplayer table each ask for a second click.

## How it plays

- **Cities** radiate land influence according to their size and the arability around them. They grow slowly on fertile, well-held land.
- **Ports** anchor a harbour on land and project naval control into the adjacent waters and straits.
- **Shipping Lanes** link a power's ports by real sea routes (via Suez from the Rail era, Panama in the Modern era). Trade flowing along a lane pumps its ports' land influence and earns maritime income. Where hostile sea control dominates a lane it throttles; the ribbon dims to amber or red and the choke point is reported. Blockading Gibraltar or the Bosporus with a fleet strangles a rival's overseas ports.
- **Armies** are mobile power-projection bubbles. They bend frontiers around themselves and leave a wake as they march. Supply comes from friendly influence where the army stands: **Supplied** (≥ 25%, reinforces), **Strained**, or **Cut off** (starving). Orders automatically choose between marching overland and an amphibious route via a friendly port. Embarked convoys are vulnerable to enemy fleets, and landing on an open beach costs days.
- **Manpower**: every land cell holds levy-eligible men in proportion to its arable area (plus a bonus for cities and harbours). Raising an army drafts up to 25k men from the 350 km basin around the muster City/Port (minimum 8k); replacements come out of the basin around the army. Drained basins farm less (harvest labor falls to 35% when fully drained) and regrow over ~800 days. There is no army or fleet cap: gold and manpower are the limits. Disbanding on friendly land sends 80% of the men home; armies within 110 km can merge (up to 45k).
- **Fleets** crew 4k sailors from the port's 280 km coastal basin, occupy its shipyard for 30–45 days (frozen while the port is heavily blockaded), cost ~0.95/day upkeep, and refit only within 300 km of a friendly port.
- **Combat** is continuous attrition between rival armies within ~130 km and fleets within ~175 km, weighted by men (or hull strength), supply, terrain and nearby cities. Casualties are tallied as war dead.
- **Morale & routs**: fighting wears down an army's morale, faster when it is outnumbered, flanked or cut off. An army that breaks routs for 8 days, ignoring orders and taking heavy losses in the pursuit; one that breaks with no line of retreat surrenders.
- **Capture**: an enemy army that overwhelms local influence, or holds an undefended City or Port for ~4 days, takes it. If a capital falls, the capital moves.
- **Occupation unrest**: captured cities start restless. They pay little, cannot build or recruit, and settle over ~240 days (2.5x faster with a full garrison nearby). Leave one restless and under-garrisoned for 30 days and it rises to rejoin its old realm.
- **City slots**: a Village holds 1 building, a Town 2, a City 3 and a Metropolis 4 (capitals get 1 more, and some techs add slots). Demolish a building to make room.
- **Economy**: harvest is the arable land under your fluid, integrated from the GPU field; add maritime trade, subtract upkeep. Governing costs take a growing share of a large realm's income, buildings and units cost more as your income grows, and graft eats into an idle hoard.
- **Technology (`T`)**: 36 techs in 6 branches, two steps per tier, paid for with universities and research patronage.
- **Peace terms**: a running war score (cities taken, armies routed, losses) decides what a beaten realm will sign away. Offer any mix of cities and gold in either direction from the **Terms** button in Diplomacy.
- **Supremacy**: from day 365, a realm with 45% of world power (30% with more than 12 realms, 60% in a duel) and a clear lead over the next strongest claims supremacy. If it holds on for 240 days it wins. Everyone sees the countdown, rivals turn on the claimant, and it runs backwards while the claimant is below the mark. Conquering every rival still wins outright.
- **Military Fog of War & Scouts**: relief and coastlines stay legible like an atlas, while enemy armies, fleets, scouts, sieges, and blockades hide outside live vision until spotted (leaving fading 45-day last-seen intel ghosts). Sight scales with elevation (+35% horizon at 2,000 m) and shadows behind mountain ridges. AI realms obey the exact same per-polity LOS fog and intel memory. Fast Scouts (`[5]`) ride overland or launch dispatch boats from any coast.
- **Diplomacy & Alliances (`D`)**: campaigns open at Peace (`Peace`, `War`, `Alliance`), with border friction, decaying goodwill, defensive/coalition calls to arms, shared allied vision/supply/trade lanes, Allied War Target beacons, proactive gold subsidies, graduated subsidy demands from strained allies, and endgame balance-of-power pact breaks.
- **Adaptive score**: a timeless orchestral soundtrack follows your strategic situation, crossfading between Atlas (start screen), Peacetime (two rotating cues), Tension (hostile borders or a quiet war), War (combat near your cities or forces, sieges, fresh declarations), Crisis (multi-front pressure or your cities besieged), Supremacy (≥ 40% of all cities), and Victory / Defeat stings. It escalates after ~5 s of sustained fighting, relaxes only after ~35 s of calm, and ducks while paused. Volume and mute live under the speaker in the top bar and in Settings.
- **Sounds of the age**: orders and news sound like your realm's own era, and change as it advances. War is a cornu, a signal gun and bugle, a troop train or an air-raid siren; dispatches arrive by runner, by post, by telegraph or by radio. The interface stays a map room of pins, parchment, clockwork and sealing wax. Battles come from their side of the map and fade as you zoom out.
- **Regional AI**: multi-order theater turns (up to 6 routes/turn) with tactical retreats, siege defense, frontier staging, rally-merging, wartime mobilization, naval wolfpacks, convoy hunting, and symmetric fog-of-war scouting.

## Code map

| File | Role |
| --- | --- |
| `src/continuum.rs` | Loads `NFRC0001` (`continuum.bin`) + overlays; era parameters; spherical math; cached land / sea connectivity |
| `src/gpu_sim.rs` | Influence PDE as a 4-attachment MRT fragment-shader ping-pong (fp32 fields) over the tiles in use, source splatting, 240x120 readback |
| `src/view_cull.rs` | View culling and level of detail for the globe's geometry |
| `src/bench.rs` | Frame-time benchmark (`NF_BENCH`) |
| `src/film.rs` | Films scripted shots to video files (`NF_FILM`) |
| `trailer/` | The trailer: `shoot.py` films it, `cut.py` edits it, `score.py` holds the score's plan |
| `src/continuum_globe.rs` | Displaced-relief globe, live influence wash, sea-control sheen, coast / river / border lines, lane and route ribbons |
| `src/pathfind.rs` | 8-connected A* on the raster (antimeridian wrap, great-circle heuristic), string pulling + Chaikin smoothing, amphibious army routes |
| `src/campaign.rs` | Entities, GPU source construction, sea lanes & trade trunks, movement, supply, combat, fog/LOS & scouts, diplomacy, economy, AI, theater presets |
| `src/stakes.rs` | Supremacy, peace terms & war score, occupation unrest, morale & routs, governing costs & graft, building slots |
| `src/tech.rs` | The 36-tech tree and its effects |
| `src/music.rs` | Mood signals, hysteresis director and the crossfading `rodio` playback thread for `assets/music/` (generated by `scripts/gen_music.py`) |
| `src/sfx.rs` | Sound effects from `assets/sfx/` (generated by `scripts/gen_sfx.py`): era-specific cues, rotating takes, positional battles |
| `src/telemetry.rs` | Session event log (`runs/latest/events.jsonl`), periodic snapshots, save/load with `.field` sidecars, F12 bug-report bundles |
| `src/main.rs` | The `egui` application: real-time loop, input, top bar, dock, inspector, forces list, map markers and labels |
| `src/theme.rs` | The design system: palette, typefaces, icons, frames and shared widgets. Style new UI from here |
| `src/start_ui.rs` | Start screen: new game, saved campaigns, multiplayer |
| `src/ledger_ui.rs` | Diplomacy, relations, cities, powers, trade and chronicle, plus peace terms |
| `src/tech_ui.rs` | Research window |
| `src/table_ui.rs` | Multiplayer lobby, player list, chat and map pings |
| `src/settings_ui.rs` | Settings window |
| `src/summary_ui.rs` | End-of-campaign summary |
| `src/tutorial.rs` | 5-step quick field guide and the 10-stage interactive Tutorial scenario curriculum |

## Development

```bash
cargo test --release                                # unit & integration tests
cargo run --release --example soak_sim -- --days 500 # headless multi-power balance soak (~125 days/s)
cargo run --release --example continuum_smoke       # real-GPU PDE calibration + geography checks + screenshot
cargo run --release --example gpu_bench -- save.json [out_dir]  # GPU time of the fluid step and the globe
cargo run --release --example tick_bench -- save.json [days]    # CPU time of the campaign tick
```

`continuum_smoke` measures how far influence blooms on open plains in every era, down the Nile, Danube and Mississippi, and against the Alps, Himalaya and Sahara. It then runs the Europe & Med preset for 200 days, checks who holds which capital and sea, and writes `continuum_smoke.ppm`.

To measure frame times in the app itself, run it with `NF_BENCH=<frames>`: it plays with vsync off at a fixed 1/60 s step, prints a breakdown and exits. Combine it with `--load save.json` and `NF_SPEED=16`; `NF_BENCH_ORBIT=1` turns the globe, `NF_BENCH_PAUSED=1` stays paused, and `NF_BENCH_SYNC=1` waits for the GPU after each section, which slows the frame but shows where GPU time goes. Both benchmark examples also print a hash of their final state, so a speedup can be checked for identical results. `cargo build --profile fast` gives quick optimized builds for trying things out.

To film the app, set `NF_FILM=shot.json`: it renders at a fixed step, follows a keyed camera, clock and pointer, and writes a video plus a log of sound cues and news. `src/film.rs` documents the fields. The trailer is made this way (it needs `ffmpeg` and `uv`, about 5 GB in `target/trailer/`, and macOS for the ProRes encoder):

```bash
cargo build --profile fast
python3 trailer/shoot.py                         # film every shot from the real game
trailer/cut.py                                   # dist/trailer/natural-frontiers-trailer.mp4
trailer/cut.py --line "Wishlist now on Steam" -o dist/trailer/steam.mp4
```

To capture the running app headlessly, set `NF_SCREENSHOT=out.png`. Optional companions: `NF_SCREENSHOT_AFTER=<seconds>` (default 8), `NF_START_SCREEN=1`, `NF_OBSERVER=1`, `NF_SPEED=8`, `NF_THEATER=Eurasia`, `NF_NATION=Ottomans`, `NF_ERA=rail`, `NF_CAMERA=lat,lon,dist`, `NF_SELECT_ARMY=1`, `NF_SELECT_CITY=1`, `NF_TOOL=1..6`, `NF_OPEN_TECH=1`, `NF_LEDGER=diplomacy|relations|cities|powers|trade|chronicle`, `NF_SETTINGS=1`, `NF_HELP=1`, `NF_HOVER=x,y` (fractions of the map), `NF_START_PAGE=saves|online`, `NF_DEMO_TABLE=lobby|play`, `NF_DEMO_SUMMARY=overview|timeline|military|economy|tech|chronicle`, `NF_DEMO_STAKES=treaty|city|army|claim` (stages a war, an occupied city and a supremacy bid), `NF_DEMO_SCOUT=lat,lon`, and `NF_TUTORIAL_STAGE=1..10`. Check layouts at `NF_FONT_SCALE=1.0` and `1.4`, and at the smallest window with `NF_WINDOW=1024x660`. Set `NF_MUSIC=0` to start without music or sound effects, or `NF_SFX=0` for no sound effects (automated captures are always silent). See `PLAN.md` for the full living roadmap and phase notes.

## License

MIT — see [LICENSE](LICENSE). The bundled typefaces, Alegreya Sans and Marcellus, are under the SIL Open Font License; their licenses sit beside them in `assets/fonts/`, and `scripts/bake_fonts.py` rebuilds the subsets.
