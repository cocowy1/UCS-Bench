# DirectMe / UCS-Bench Diagnostics Report (v0.6)

Date: 2026-11-27
Scope: reproduction-gap diagnosis for issue #4, DA3 long-video geometry
diagnostics, retrieval reliability improvements, causality completion, and
the processed scene-graph release for issue #3.

---

## 0. Summary

- **Issue #4 reproduced locally end-to-end.** The released retrieval layer
  retrieves **zero keyframes for ~20% of questions** (19.6% over the full
  532-video set; the external report saw 22.1%), and the public evaluation
  script had drifted from the internal evaluator used for the paper numbers.
  Root causes are code-level and fixed in
  [`7d0aeb1`](https://github.com/cocowy1/UCS-Bench/commit/7d0aeb1).
- **Zero-retrieval root causes**: (1) the question parser's alias table does
  not match the Objects365 detector vocabulary ("couch" vs node label
  "Couch"; "fruit" vs "Apple/Banana"; plural forms failed to parse at all);
  (2) hard zero-score gates on label/color mismatch; (3) graphs stored
  machine-specific absolute keyframe paths, silently dropped by
  `os.path.exists` on any other machine.
- **Geometry**: chunks are stitched rigidly with no overlap, no scale
  calibration, and no loop closure. On long videos this accumulates
  meter-level drift (quantified below). Global alignment is planned work.
- **Fixes shipped**: soft scoring + composite reliability, original-frame
  fallback, full question-timestamp causality, portable keyframe paths, and
  realignment of the public evaluation script with the internal evaluator.

---

## 1. Geometry diagnostics (DA3 chunk stitching)

Tool: `directme/eval/geometry_diagnostics.py` (replays DA3 per-chunk
inference and reproduces the production rigid chain-stitching).

Chunk poses are chained rigidly:
`T_world(t) = T_prev_end · inv(T_local(start)) · T_local(t)` — no overlap
frames, no Umeyama, no loop closure, no global BA (see
`geometry/poses.py`, `pose_propagation.py`).

Quantitative results (chunk size 60):

| Video | Frames/chunks | Boundary misalign. med (worst) | Per-chunk scale ratio | Revisit consistency med (Δt) | Static-node MAD med | Chunks rejected |
|---|---|---|---|---|---|---|
| D3-P3-am-museum_part001 | 1200 / 20 | 0.149 m (**2.13 m** at 3→4) | 0.55 – 1.42 | 0.10 – **2.80 m** (60–111 s) | 0.068 m | 0/20 |
| D2-P3-am-shopping_part001 | 1200 / 20 | 0.224 m | worst-boundary P95 2.0 m | 0.21 – **18.8 m** (63–188 s) | 0.074 m | 2/20 |
| egolife_A1_D2_001 | 696 / 12 | 0.139 m | — | 0.06 – 0.21 m (61–300 s) | 0.080 m | 0/12 |
| D2-P2-am-reception-2_part001 | 1200 / 20 | 0.177 m | — | (no long-gap revisit pairs) | 0.076 m | 0/20 |

Key findings:

1. Every chunk boundary injects decimeter-level pose error (median
   0.14–0.22 m across videos); individual boundaries reach meter level.
2. Per-chunk metric scale is inconsistent (0.55–1.42×): SE(3) chaining
   never calibrates scale, which also breaks static-node merge radii.
3. Accumulated drift is worst in walk-around + revisit scenarios
   (shopping: revisit misalignment up to 18.8 m median; museum 2–3 m;
   mostly-stationary egolife < 0.25 m).
4. Static objects are locally consistent within a single chunk build
   (world-position MAD ≈ 0.07–0.08 m): the problem is cross-chunk
   stitching, not per-chunk geometry.
5. Increasing chunk size 60 → 300 reduces stitching points from 19 to 3
   and revisit misalignment to < 0.2 m after 20 minutes — drift is driven
   by the number of chained boundaries. Boundary alignment (especially
   scale) remains an independent problem at any chunk size.

Implication: world-frame static-object stability and node association
(0.5 m merge radius vs multi-meter revisit drift → duplicate nodes on
revisit) are drift-limited. Next step: global alignment across chunks
(overlap frames + Umeyama/Sim(3)), or a sliding-window backend with loop
closure (the SCAL3R adapter is integrated; its scale handling needs
fixing before use as a drop-in).

---

## 2. Causality: old vs. v0.6

The old retrieval layer only filtered **node existence**; everything else
could leak post-question information:

| Information | Old behaviour | v0.6 (`strict_causal=True`, default) |
|---|---|---|
| Node existence | filtered (wrong for >128-observation nodes: `observations[0]` was not the true first sighting) | persisted `first_seen_timestamp` |
| Node position | full-history EMA final value (may include post-t_q) | `position_as_of`: confidence-weighted, with optional recency decay |
| Attributes/color | frozen at first sight | unchanged (causally safe) |
| Keyframe candidates | whole-history diversity pick, no timestamps | `keyframes_as_of`: pre-question keyframes only |
| Ego/place timeline | full copy | truncated at t_q |
| Current pose | nearest-absolute (could be after t_q) | **nearest-before** |

`--no_strict_causal` restores the old semantics for ablation. In the old
behaviour, 62.6% of questions received at least one keyframe from *after*
the question timestamp (avg 14.8% of input frames) — reported numbers
under the old semantics benefit from that leakage, which is why we
recommend reporting both settings explicitly going forward.

---

## 3. Changes in this release

| Area | Files | What |
|---|---|---|
| Reliability | `retrieval/reliability.py` (new) | composite node score: detector confidence, track stability, temporal persistence, world-position consistency, label agreement, SAM2 mask score; `position_as_of` / `keyframes_as_of` |
| Soft retrieval | `retrieval/retriever.py` | label/color mismatch down-weights (×0.15/×0.40) instead of zeroing; reliability multiplier; weak-evidence items returned when nothing matches positively |
| Plural parsing | `retrieval/query_parser.py` | English plural forms parse ("sofas" → sofa intent) |
| Causality | `scene_graph.py`, `egocentric.py`, `pose_lookup.py`, `retriever.py` | see §2 |
| Schema | `perception/base.py`, adapters | `ObservationRecord.label` / `mask_score` (backward compatible); SAM2 scores captured end-to-end |
| Keyframe fallback | `eval/eval_ucsbench.py` | CLIP rerank; when fewer than 8 graph keyframes survive, CLIP-selected pre-question original frames fill up to 32 |
| Prompt | `eval/eval_ucsbench.py`, `qa/prompts.py` | graph presented as auxiliary evidence from a noisy automatic pipeline, to be verified against frames; per-item reliability flags |
| Path portability | `datasets/frame_paths.py` (new) | keyframe paths relative to a frames root, re-located via `--frames_root` everywhere |
| Public script | `examples/evaluate_ucsbench_vlm.py` | realigned with internal evaluator: 32-frame CLIP rerank, t_q filtering, spatial-memory prior, radius 10 |
| Tooling | `eval/geometry_diagnostics.py`, `eval/retrieval_stats.py`, `tools/package_scene_graphs.py` | diagnostics, retrieval statistics, release packaging |
| Tests | `tests/` (32 cases) | reliability, soft scoring, strict-causal no-leak, path relocation, plural parsing, schema round-trip |

---

## 4. Results

### 4.1 Retrieval layer (full 532-video set, 8114 questions)

| Metric | legacy (old behaviour) | v0.6 default |
|---|---|---|
| **Zero-retrieval rate** (0 items → blind guess) | 19.6% | **5.1%** |
| Avg. items / keyframe candidates | 20.9 / 48.8 | 25.4 / 133.2 |

Per-category zero-retrieval under v0.6: position/orientation 4.0%,
trajectory/motion 6.9%, object recall/counting 5.6%, proximity/reachability
3.5%. The remaining 5.1% are questions whose causal pool is genuinely
empty (t_q predates every observation in the graph, or pose-backend
failures on a handful of videos).

### 4.2 End-to-end (Qwen3-VL-8B, 32 frames, radius 10)

Full-set re-measurement (2026-11-27/28, UCS-Bench v20, 532 videos / 8114
questions). Each config answered a disjoint round-robin half of the
question set under an identical VLM setup; combined coverage is 8114/8114
with zero per-question errors:

| Config | n | Overall | zero-frame questions |
|---|---|---|---|
| legacy retrieval semantics (`--no_strict_causal --no_soft_scoring --no_frame_fallback`) | 4080 | **37.9%** | 46.3% |
| v0.6 defaults | 4034 | **42.0%** | 0% (frame fallback) |

Per-category (legacy → v0.6):

| Category | legacy | v0.6 | Δ |
|---|---|---|---|
| Object Recall & Quantity Tracking | 34.3% | 38.0% | +3.7pp |
| Ego-centric Position & Orientation | 37.5% | 41.2% | +3.7pp |
| Embodied Trajectory & Movement | 40.9% | 44.6% | +3.7pp |
| Perceived Proximity & Reachability | 41.5% | 47.8% | +6.3pp |

Notes:
- The legacy half happens to be egolife-heavy, which amplifies its
  zero-frame rate (46%) relative to the full-set retrieval statistic
  (19.6%, §4.1); v0.6 answers every question with visual evidence.
- On a stratified 101-video subset joined by qid (1671 questions),
  object recall & quantity tracking gained +3.5pp and fallback-engaged
  previously-blind questions +3.6pp.
- Removing future leakage makes timestamped questions strictly causal;
  the position/orientation trade-off observed on that subset (-4.2pp)
  does **not** persist at full-set scale (+3.7pp for v0.6 overall on the
  disjoint halves).

---

## 5. Known limitations

- 1 of 532 videos (`c1fca588-…-001`) has an empty graph: the DA3 pose
  backend produced unstable poses on this clip at every inference-window
  size tried; its questions fall back to frame-only answering.
- Graphs are chunk-stitched rigidly without global alignment (see §1);
  world-frame drift accumulates on long videos.
- The fixed alias table still limits COUNT questions (~55% of them have no
  in-graph counting evidence under both old and new scoring); matching
  intent labels against the graph's own label vocabulary is planned.
