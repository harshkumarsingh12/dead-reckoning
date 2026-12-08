# Roadmap

The SIH 2026 hackathon is over. The demo didn't work on the day, and this roadmap is
the plan for making the system actually work, releasing it as open source, and keeping a
research write-up possible. There is no deadline; the order is chosen so that each phase
produces something measurable before the next one depends on it.

Every deliverable is a GitHub issue in the matching **P0–P8 milestone**. This page is
the map; the issues are the source of truth for status.

---

## Why the demo didn't work

Each component exists and is unit-tested. **The full system has never run as one.**

| | Live gateway (`services/gateway/hub.py`) | Offline eval (`dr_core/eval/cli.py`) |
|---|---|---|
| Learned velocity (`Eskf.update_velocity`) | not called | not called |
| ZUPT / ZARU | yes | **no** |
| Yaw rate | raw `w_body[2]` | raw `w_body[2]` |
| Magnetometer gate + heading | no | no |
| Reorder buffer | no | yes |
| Baselines | no | no |
| Ground truth | — | **the filter's own estimate** (#93) |

So the trained model (0.57% drift model-only on OxIOD) has never been measured *inside
the filter* on a real recording, and every dr-eval number so far compares the filter
with itself. With GPS off, the live dot coasts on a constant-velocity model and is
corrected only while the walker stands still.

The root-cause fix is one wiring used by both callers: `dr_core.pipeline.DeadReckoner`
(#92, spec in [BUILD_PLAN.md §15](BUILD_PLAN.md)).

---

## Decisions

- **Product:** laptop pipeline first (phone → gateway → web), proven accurate. Then a
  standalone Android app running the same model and filter on the phone.
- **Research:** the evaluation is built to paper standard (public benchmarks, surveyed
  ground truth, ablations, reproducible commands). Whether to write the paper is decided
  on P4's measured results (#116), not before.
- **Data:** our recordings are released **location-shifted** (geometry kept, real place
  hidden) under CC-BY-4.0, after written consent from every walker (#90, #99).
- **Open source:** MIT code. The weights' and tiles' licenses get audited before v1.0
  (#114).

## Accuracy targets

"Complete accuracy" written down as numbers. Dead reckoning always drifts; the goal is
a stated drift per distance, with uncertainty that can be shown to be honest.

| Metric | Target |
|---|---|
| Drift on surveyed indoor loops | **< 2%** of distance, hand *and* pocket |
| RTE over 60 s | ≤ 1.5 m |
| Coverage @ 1σ | 0.68 ± 0.05, per carry position |
| NIS / NEES | within chi-square bounds, every channel |
| Public benchmarks (OxIOD, RoNIN) | competitive with published RoNIN/TLIO ATE |
| Inference | < 10 ms laptop; measured on-device in P6 |

Definitions and truth-source rules: [EVALUATION.md](EVALUATION.md).

---

## Phases

| Phase | Goal | Exit criterion | Issues |
|---|---|---|---|
| **P0 Reset** | Truthful repo, privacy fix, known bugs | Docs match code; golden run location-shifted; GPS course update gated; one ENU origin | #87 #88 #89 #90 #91 |
| **P1 One pipeline** | `DeadReckoner` used by eval and gateway; real truth in eval | Golden run → report with all baselines; offline == replay parity test green | #92 #93 #94 #95 #96 #97 #37 |
| **P2 Ground truth & data** | Surveyed loops, dataset loaders, recording campaign | ≥ 10 h own data, 6 walkers × hand/pocket/bag; ≥ 3 surveyed loops; RoNIN loader real | #98 #99 #100 #101 #9 #14 #15 #17 #22 |
| **P3 Model accuracy** | Fine-tune on own data + RoNIN; calibrated σ | Coverage 0.68 ± 0.05 per carry on held-out data; beats PDR on every held-out set | #26 #102 #103 #104 |
| **P4 Fusion accuracy** | Tune on validation data; mag and AHRS heading live | Fused beats model-only on ATE and RTE; NIS/NEES in bounds; drift < 2% on loops; last strict xfail closed | #105 #106 #19 #59 #66 |
| **P5 Live system (laptop)** | Gateway and web show the real thing | GPS-off walk on a surveyed loop, live drift < 2%, auto post-run report | #107 #108 #109 |
| **P6 On-device** | Standalone Android app | ONNX Runtime Android + Kotlin ESKF matching Python on shared fixtures; no laptop | #110 #111 #112 |
| **P7 Open-source v1.0** | Release for outside users | Contributor docs, license audit, model card, dataset DOI, tagged v1.0 | #113 #114 #115 |
| **P8 Research (optional)** | Paper go/no-go after P4 | Benchmark tables, ablations, arXiv preprint → IPIN / MDPI Sensors | #116 |

P0 and P2's data collection can start in parallel; P1 blocks P4 and P5. P6 starts only
once P4 has numbers worth putting on a phone.

## Owners

Unchanged from the hackathon (see [CONTRIBUTING.md](../CONTRIBUTING.md)). The heaviest
load per phase:

| Phase | Lead |
|---|---|
| P0, P5 (gateway), P6 (Android), P7 | Harsh |
| P1, P4 | Sikruti, with Sristee |
| P2, P3, P8 | Sumedha |
| P5 (web), P6 (map) | Tanmay, Akshit |

---

## Tracking

- **GitHub milestones P0–P8** mirror the table above; every issue carries one.
- **The xfail ledger is still the burndown.** Every unimplemented acceptance criterion
  is a `strict=True` xfail test naming its owner. Implementing it makes the test XPASS,
  which turns CI red until the marker is deleted, so "done" can't be claimed without
  the test agreeing.
- **Results go in [EVALUATION.md](EVALUATION.md)'s results log**, with their config.
  Never delete a row.

---

## History (SIH 2026 hackathon, 27–29 Aug 2026)

The original milestones, kept as they stood at the end of the hackathon. GitHub
milestones M0–M5 are closed; their still-open issues moved into P0–P8. Some statuses
below were already stale at the time (for example, golden-run replay landed in #72), and
the "why the demo didn't work" table above supersedes the M3/M4 "done" claims for the
integrated system.

### M0 — Harness and time

**Target: the harness and the clocks are trusted.**

| Deliverable | Owner | Status |
|---|---|---|
| Eval harness: ATE / RTE / drift | Sikruti | ✅ Done |
| NIS / NEES logger | Sikruti | ✅ Done |
| Clock-offset mapper, sharp-motion verification | Sristee | ✅ Done |
| ~300 ms reorder buffer | Sristee | ✅ Done |
| Session record format (read + write + replay) | Sristee | In progress |
| Frame unit tests including rotation-in-place | Sristee | In progress |
| **RoNIN / OxIOD access requested** | Sumedha | In progress |
| Repo, CI/CD, governance docs | Harsh | ✅ Done |

**Done when:** one command turns a recording into a trajectory plot, error numbers, and
a timing-alignment check, all passing.

> The dataset access request is the single longest lead time in the project — approval
> can take days. It goes out on day one, in parallel with everything else. No amount of
> clever modelling recovers a week lost waiting for an email.

---

### M1 — Baselines and AHRS

**Target: PDR under 10% drift; the magnetometer gate demonstrably fires.**

| Deliverable | Owner | Status |
|---|---|---|
| Shared preprocessing (gravity alignment) and calibration module | Sristee | ✅ Done — resample/window still open for M2 |
| AHRS orientation (imufusion) | Sristee | ✅ Done — settings were silently never applied (swallowed exception), fixed for real in #58 with a test proving it |
| Magnetometer hard-iron fit + magnitude/dip/innovation triple gate | Sristee | In progress — gate logic is correct, but default calibration (`expected_dip_rad=0`) makes it reject even a clean field, leaving heading to gyro-only; tracked as #59 |
| Raw double-integration baseline | Sristee | ✅ Done (code) — the one remaining frame test needs a learned-velocity or ESKF estimate to close a loop starting at nonzero speed, which is M2/M3 scope, not a raw-integration bug (#20 open pending Sristee's confirmation of that read) |
| PDR baseline | Sristee | Not started |
| First own recordings: outdoor GPS walks + one surveyed indoor loop | Sumedha | Not started |
| Web UI shell against mock frames | Tanmay, Akshit | ✅ Done — real socket + real Leaflet map, verified against a live gateway |

**Done when:** end to end on a test loop, and the magnet test visibly trips the gate
without corrupting heading.

> M1 is Sristee-heavy by design — it is one coherent chain (calibrate → orient → gate →
> baseline) and splitting it across people would mean negotiating three interfaces to
> save nothing. Everyone else is on M0 and M2 work in parallel.

---

### M2 — Learned velocity

**Target: drift under 5%, calibrated sigma, inference under 10 ms.**

| Deliverable | Owner | Status |
|---|---|---|
| Causal TCN with a Gaussian-NLL covariance head | Sumedha | ✅ Done — trained (epoch 113, seed 26168, OxIOD handheld+pocket) |
| Random-yaw augmentation | Sumedha | ✅ Done — used throughout the real training run |
| ONNX export, int8, benchmarked | Sumedha | ✅ Done — real checkpoint exported, `models/tcn.onnx` (LFS), median 9.4–9.7 ms over 5 runs, under the 10 ms budget |
| Calibration coverage test wired into the harness | Sumedha, Sikruti | ✅ Done (code), verified on real predictions — 0.53/0.56 (OxIOD), 0.29/0.42 (campus), below the ~0.68 target on both, see `docs/EVALUATION.md` |
| Model-only trajectory baseline (`ModelOnlyIntegrator`) | Sumedha | ✅ Done (code), exercised for real by `scripts/evaluate_model.py` — not yet wired into `dr-eval`/`scripts/run_eval.py` (Sikruti's area) |
| `prepare_window` / `resample_uniform` (shared training+live preprocessing) | Sumedha | ✅ Done — closes the "still open for M2" note above |
| Training on OxIOD, fine-tuning on our own walks | Sumedha | ✅ Trained on real OxIOD (8.55 h). Our own campus recordings (20 sessions, Sensor Logger) are evaluated held-out but **not yet folded into training** — a resume attempt hit a validation-set-mismatch bug (fixed in #80, unreviewed) before it could be re-run; RoNIN remains untried (`load_ronin` is still an access-check-only stub, #14) |

**Done when:** model-only integration beats PDR on held-out data **and** coverage is
calibrated at roughly 68% within 1σ **and** inference is under budget.

> Export to ONNX on the first checkpoint that trains at all, not at the end. It de-risks
> on-device inference and turns the latency claim into a measured number.

> **Real, measured results (2026-08-29, checkpoint epoch 113):** on OxIOD's own held-out
> trials, model-only integration clearly beats PDR — 0.57% mean drift vs PDR's 9.21%,
> winning 6/6 recordings. On our own held-out campus recordings (a domain the model never
> trained on), it beats PDR on 6/9, with the one recording long enough for drift-% to be a
> meaningful metric (`block_C`, 330.8 m) won clearly: 28.0% vs PDR's 70.9%. Inference is
> under the 10 ms budget for real, on the target laptop. Calibration coverage is measured
> but under the ~0.68 target on both domains (overconfident, more so out-of-domain). Full
> numbers, config, and honesty notes: `docs/EVALUATION.md`. Not claimed: single-digit
> drift on our own real-world data, or calibration at target on either domain — see that
> doc's "Not claimed" line (AGENTS.md: "do not invent numbers").

---

### M3 — ESKF fusion

**Target: drift 3–5%, NIS consistent on every channel.**

| Deliverable | Owner | Status |
|---|---|---|
| 2D ESKF: predict + inject/reset | Sikruti | ✅ Done |
| Device-frame velocity update, with the `dh/dpsi` heading term | Sikruti | ✅ Done |
| ZUPT and ZARU, driven by the stationary detector | Sikruti | ✅ Done |
| Per-session velocity scale `s`, frozen when GPS drops | Sikruti | ✅ Done |
| Chi-square gating on every channel, NIS logged | Sikruti | ✅ Done |
| Reorder buffer wired into the live path | Sikruti, Sristee | ✅ Done |

**Done when:** fused beats model-only on ATE and RTE, NIS is in bounds on all channels,
and a 10 s stop produces zero position creep.

---

### M4 — Hardened live demo

**Target: the headline number holds live, offline.**

| Deliverable | Owner | Status |
|---|---|---|
| Android IMU streamer, capture-time stamping, WS uplink | Harsh | ✅ Done — verified on a real device over USB (`adb reverse`): stable `/ingest` socket, no reconnect churn. Found and fixed two real bugs the code review missed: `HIGH_SAMPLING_RATE_SENSORS` permission (Android 12+ needs it for `SENSOR_DELAY_FASTEST`) and a network-security-config that only ever matched literal addresses, never a real LAN IP |
| Gateway: ingest, broadcast, control | Harsh | ✅ Done — `/live` is a GPS-passthrough placeholder pending the live ESKF |
| Golden-run replay through the identical pipeline | Harsh | Blocked — needs `dr_core.io.SessionReader` (Sristee, M0); deliberately waiting rather than duplicating her schema |
| Offline MBTiles built and verified with Wi-Fi off | Harsh | ✅ Done for the KIIT practice loop — 582 real tiles, zero non-localhost requests observed while rendering; needs the actual SIH venue's bbox once announced |
| Map, dot, ellipse, GPS toggle, diverging baseline dot | Tanmay | ✅ Done — real Leaflet, verified against a live gateway (dot's screen position confirmed moving across two screenshots of the same page) |
| Telemetry strip: NIS, ZUPT/ZARU lamp, mag gate, σ, heading source | Akshit | ✅ Done — verified against a mock frame, screenshots reviewed |
| Auto post-run report panel | Akshit, Sikruti | Presenter + serving ✅ done; live auto-trigger blocked on the ESKF + a surveyed loop |
| Scripted 3-minute arc, rehearsed | Tanmay, Sumedha | Not started |

**Done when:** the full demo executes with venue internet unplugged and the dot does not
visibly lag turns.

---

### M5 — Stretch, in priority order

Gated on the core chain hitting its metrics. These are demo enhancers, **not
dependencies** — that gating is what stops the project ending with six half-built
features instead of one that works.

1. Map matching against an OSM path graph (the urban route-snapping story)
2. Full on-device ONNX inference — no laptop in the loop
3. Multiple carry positions demoed back to back
4. Ellipse snap-on-reacquire when GPS is toggled back on at the end
