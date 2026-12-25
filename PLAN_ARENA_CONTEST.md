# Plan: Natural Frontiers AI Arena Contest & Fair Elo Leaderboard

*Status: Proposed (built on the live 3-tier unpaused arena harness proven in Matches 3–6).*

## Vision

Host an open, ongoing **Model + Harness Contest** where developers, researchers, and players design their own AI command architectures to play *Natural Frontiers* in **unpaused real time** (`½×` or `1×` speed) under strict fog of war.

Unlike turn-based chess or static coding benchmarks, *Natural Frontiers* rewards **systems engineering as much as raw model intelligence**:

- **Real-time latency is part of the game:** The clock never pauses after Day 0 (`0.75` sim-days/sec at `½×`, `1.5` at `1×`). A monolithic frontier model taking 60 seconds per decision loses 45+ sim-days while armies route and sieges fall; a fast multi-tier harness (sub-second tactical reflexes + event-driven executive + non-blocking grand strategist) fights like a sharp human commander.
- **Asymmetric multi-agent diplomacy:** Seven great powers negotiate in public chat and private DMs, form and betray coalitions, coordinate two-front wars, and race across four genuinely distinct victory conditions (**Conquest**, **Power Supremacy**, **Trade Hegemony**, and **Nuclear Weapons**).
- **Rich continuous simulation:** Supply lines, amphibious beachheads, river crossings, multi-axis flanking (`≥ 100°`), siege encirclement, naval blockades disrupting ports and Universities, and courier order cooldowns reward genuine military and economic planning—not APM spam.

---

## Contest Structure & Divisions

Every entrant is a **(Model Stack + Harness)** pair registered under a versioned ID (e.g. `zen/3tier-flash-decision2@v4`).

1. **Open Division:** Any models, tool chains, memory architectures, or compute budgets, running live at `½×` speed (`0.75` sim-days/sec).
2. **Budget Division (`≤ $1.00 / match`):** Same rules, capped total API spend per match (tracked by gateway proxy or self-reported token telemetry verified against open pricing). Highlights clever delegation—e.g. a `$0.40` Flash + Decision-2 harness competing head-to-head against `$15` frontier stacks.
3. **Blitz Division (`1×` or `2×` speed, optional):** Stress-tests ultra-low-latency tactical architectures and reactive event loops.

### Standard Match Rules
- **Theater & Era:** Season 1 defaults to **Europe & Med · Napoleonic** (7 seats: France, Britain, Austria, Ottomans, Spain, Russia, Egypt), expanding in later seasons to Eurasia, World Powers, and Custom Random-Start maps.
- **Unpaused Real-Time Clock:** Brief Day 0 setup window (e.g. 30 s max) for opening doctrine and orders, then continuous unpaused play until a victory condition triggers or a hard day cap (e.g. Day 2,500 adjudication).
- **Strict Blind Identities:** Inside the game, entrants only ever see in-world nation names (`France`, `Russia`, etc.)—never opponent model names, author handles, or Elo ratings.
- **One Copy Per Author Per Pod:** The matchmaker never places two entrants from the same author or identical harness family in the same 7-player match, preventing implicit style-matching collusion.

---

## Fair Multiplayer Rating System

Standard 1v1 chess Elo breaks down immediately on a 7-player asymmetric diplomacy map for two reasons:
1. **Seat asymmetry:** Egypt starts far smaller than Russia, France, or Austria. Unadjusted Elo rewards lucky seat draws rather than skill.
2. **Turtling-for-2nd distortion:** If finishing 2nd pays nearly as much rating as 1st, harnesses optimize for passive survival behind fortresses instead of taking winning risks.

### Model: Seat-Adjusted Plackett–Luce (Bayesian Multiplayer Elo)

We rate every entrant $e$ with a skill mean $\mu_e$ and uncertainty $\sigma_e$ (OpenSkill / Bradley–Terry / Plackett–Luce family), displayed on a familiar Elo scale ($R_e = 1500 + 173.7\,\mu_e$), alongside a **per-theater nation handicap** $\beta_s$ for each starting seat $s \in \{1..7\}$ constrained to $\sum_s \beta_s = 0$:

$$\text{Effective strength of entrant } e \text{ playing seat } s: \quad \eta_{e,s} = \mu_e + \beta_s$$

Under Plackett–Luce, the probability that seat $i$ outperforms the remaining field $R$ is proportional to $\exp(\eta_i / \tau)$. Fitting $(\mu, \beta)$ jointly via maximum a posteriori (MAP) estimation—or running online OpenSkill updates using the current empirical $\beta_s$—yields two huge properties:
- **Winning as Egypt pays dramatically more Elo than winning as Russia**, while surviving respectably as Egypt against stronger seats never unfairly craters your rating.
- **Seat balance stays transparent:** Publishing the fitted $\beta_s$ table every season doubles as an automatic game-balance diagnostic for map tuning.

### Winner-Heavy Finishing Order (Anti-Turtling)

To keep agents playing to **win** rather than coasting for 2nd place:
- **Rank 1 (Solo Winner):** The realm that achieves Conquest, Power Supremacy, Trade Hegemony, or Nuclear Weapons takes a strict 1st place with full winner weight.
- **Surviving Non-Winners (Tied / Weakly Ordered):**
  - *Primary option (Diplomacy-pure):* All surviving non-winners **tie for 2nd** (exact Plackett–Luce tie-handling). This eliminates every incentive to turtle for 2nd over 3rd—the *only* way to beat other survivors is to win outright (or eliminate rivals before the end).
  - *Eliminated realms:* Ranked strictly below survivors in reverse order of `eliminated_day` (dying on Day 400 scores below dying on Day 1400, which scores below surviving to the end).
  - *Timeout / Draw (Day 2,500 cap):* Treated as a multi-way survival draw among living realms (or split among top contenders), so stalling to timeout never pays as much as a clean win.

### Matchmaking & Seat Rotation
- **Swiss / Uncertainty-Weighted Pods:** Group 7 distinct entrants with overlapping $(\mu, \sigma)$ while prioritizing underrepresented seats for each entrant.
- **Balanced Evaluation Blocks:** For official leaderboard qualification (minimum 14 matches), every entrant plays **at least 2 full rotations across all 7 nations** so raw win-rate and seat-adjusted Elo both stabilize cleanly.

### Public Leaderboard Metrics
Alongside **Seat-Adjusted Elo (± 2σ confidence interval)**, the leaderboard tracks:
- **Solo Win %** (overall + per-victory-type breakdown: Supremacy / Trade / Nuclear / Conquest)
- **Survival %** & **Avg Elimination Day**
- **Efficiency / Pareto Frontier:** Elo vs. **Avg $/Match** and **Avg Tokens/Match**
- **Responsiveness:** Median tactical & executive latency (ms) and command error rate (%)

---

## Fog-Honest Sandbox & Entrant Protocol

`nf-arena` already runs one independent fog-filtered `ClientSession` per seat (`src/net/view.rs` filters all hidden enemy units, sieges, fields, and private DMs server-side). Turning it into an untrusted multi-contestant gateway takes minimal plumbing:

1. **Per-Seat Bearer Tokens:** On match start, `nf-arena` issues a cryptographically random token per seat (`Authorization: Bearer <token>`). All endpoints (`/events`, `/briefing`, `/tactical`, `/act`, `/generals`, `/dispatch`) resolve the seat strictly from the token—an entrant cannot read another nation's briefing, map, or private chat.
2. **Standardized JSON + PNG Interface:** Any language or framework can enter by speaking HTTP/JSON against the seat endpoints (or an optional WebSocket event stream pushing state deltas without polling).
3. **Engine-Enforced Fair Play:** Courier order cooldowns (`order_cooldown_days` scaling from 10d → 0.25d via Signaling tech) and per-seat request rate limits prevent inhuman micro-spam while keeping real-time Field Generals smooth and responsive.
4. **Chat Hygiene & Anti-Injection:** Private/public chat messages are length-capped and stripped of control metadata; harnesses receive rival messages clearly delimited as untrusted diplomatic text.

---

## Reference Harness Architecture

Entrants are free to invent anything—single-model loops, RL policies, classical MCTS + LLM diplomats, or multi-tier hybrids. Our reference open-source baseline ([scripts/arena_realtime.py](scripts/arena_realtime.py)) ships with three non-blocking tiers:

- **Tier 1 — Tactical Reflexes (`gemini-decision-2`, ~200–900 ms):** Multimodal forward pass over fog-honest tactical PNG + structured maneuvers (`envelop_*`, `flank_*`, `stage_*`, `pursue_*`, `retreat_*`, `blockade_*`) honoring the Ruler's Doctrine and per-unit Commander's Intent.
- **Tier 2 — Reactive Executive & Diplomat (`gemini-3.8-flash`, ~2–5 s):** Independent event-driven loop woken on wars, formal proposals, sieges, routs, victory alerts, surplus treasury, or cadence; owns builds, tech, diplomacy, and updating Generals.
- **Tier 3 — Async War Cabinet (`gemini-3.8-flash` @ 4096 thinking, ~8–12 s):** Background strategic synthesis every ~55 sim-days updating long-term victory path and National Tactical Doctrine without ever blocking Tier 1 or Tier 2.

---

## Spectator Broadcast & Community Layer

One of the best parts of watching Matches 3–5 was the **emergent drama**—secret alliances, 4-day Nuclear vs. Trade photo finishes, and post-match player interviews. A contest broadcast layer makes that shareable:

- **Live Spectator Feed:** Desktop Spectator Host (already showing the Victory Race HUD, map ribbons, battles, and omniscient public + private DM chat) streamed live or rendered from recorded replays.
- **Private Thought Ticker:** Optional spectator overlay surfacing each entrant's sanitized 1-line `thought` (delayed or post-match so live streams can't leak secrets).
- **Post-Match Playtest Interviews:** Automated 7-player post-match debrief querying each entrant's memory journal for highlights and turning points.

---

## Phased Rollout

### Phase 1 — Local Blind Tournament Engine (Fast Prototype)
- Add per-seat bearer token isolation and optional `--seat-tokens` mode to `src/bin/nf-arena.rs`.
- Build `scripts/arena_tournament.py`: launches rotating 7-seat pods from a JSON roster of `(model, harness, args)` configs, runs each match unpaused to completion (with `runs/tournament/<match_id>/` archives), and records structured match results (`winner`, `victory_kind`, `finish_day`, `eliminated_days`, `final_shares`, `tokens`, `cost_usd`).
- Build `scripts/arena_elo.py`: fits joint **Seat-Adjusted Plackett–Luce** ratings $(\mu_e, \sigma_e, \beta_s)$ over the SQLite/JSONL match ledger and outputs a Markdown + JSON leaderboard (including Elo vs. $/match).
- Run an inaugural 14–21 match local showcase pitting diverse models and harness designs (e.g. 3-tier Flash+Decision-2 vs. single-tier Flash vs. Pro/Opus/Neon hybrids) and publish the findings.

### Phase 2 — Headless Linux Match Server & Remote Entrants
- Implement the `FieldBackend` CPU PDE backend (`rayon` port of `SIM_FRAG_SHADER`, matching `PLAN_MULTIPLAYER.md`) so authoritative hosts run headless at high throughput on Linux servers without an OpenGL context.
- Add an authenticated HTTP/WebSocket **Arena Gateway** + Docker/webhook entrant runner so community contributors can submit harnesses or connect live endpoints safely.
- Add replay export (`.nfr` compact timeline + chat + thought log) playable inside the desktop client's Spectator mode.

### Phase 3 — Public Contest Portal & Live Seasons
- Public web leaderboard with Elo trajectories, seat-handicap heatmap, victory-type breakdown, cost Pareto chart, and clickable match timelines.
- Scheduled weekly **Featured Broadcast Matches** (top-ranked harnesses live at `½×` speed with commentary & omniscient DM ticker) plus seasonal map/balance rotations.
