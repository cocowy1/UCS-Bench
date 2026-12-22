

# UCS-Bench / DirectMe

# 🧠 Keep It in Mind: User-Centric Continual Spatial Intelligence Reasoning in Egocentric Video Streams

### 📍 ICML 2026


[![Paper](https://img.shields.io/badge/Paper-ICML%202026-blue)](https://icml.cc/virtual/2026/poster/63682)
[![Dataset](https://img.shields.io/badge/Dataset-Hugging%20Face-yellow)](https://huggingface.co/datasets/cocowy1/UCS-Bench)
[![Code](https://img.shields.io/badge/Code-GitHub-black)](https://github.com/cocowy1/UCS-Bench)

UCS-Bench is a benchmark and codebase for evaluating **user-centric continual spatial intelligence** in long egocentric video streams. The goal is to test whether models can perceive, remember, and reason about spatial environments from a user's first-person viewpoint over time.

<img width="5197" height="2598" alt="ucsbench" src="https://github.com/user-attachments/assets/9530fd91-7f43-458c-b900-25cbe7374290" />


This repository contains **DirectMe**, a spatial-memory-based video understanding framework that builds metric 3D scene graphs from egocentric videos and performs spatial question answering through structured retrieval.

## Live mapping and replay

Run `python -m directme.demo.online_web --toy` from the checkout and open
http://127.0.0.1:18766/. See the [viewer guide](directme/demo/online_web/README.md)
for streaming, question playback and map settings. For evaluation files containing
a details array, launch `python -m directme.demo.debug_server` and open
http://127.0.0.1:8788/workbench.html.

## News

* **One-command reproduction:** `bash reproduce_ucsbench.sh --smoke` verifies the
  full evaluation stack in minutes; drop `--smoke` for the 532-video benchmark
  — 49.21% with the default configuration including count-letter debias
  (see [Evaluating on UCS-Bench](#1-one-command-reproduction)).
* **Dataset released:** [cocowy1/UCS-Bench on Hugging Face](https://huggingface.co/datasets/cocowy1/UCS-Bench)
* **Paper page:** [ICML 2026 poster](https://icml.cc/virtual/2026/poster/63682)
* **Code released:** DirectMe pipeline, evaluation scripts, third-party perception adapters, and demo videos.

## Demo Videos

GitHub should render the following uploaded videos directly in the README.

### Indoor Demo

https://github.com/user-attachments/assets/2a0cf554-4a35-46db-98be-e0e8c6f411f6

### Outdoor Demo

https://github.com/user-attachments/assets/01d55770-abed-45de-ae98-2ef60cbc6c9b

## Overview

**UCS-Bench** focuses on long-horizon spatial reasoning in continuous egocentric video streams. Unlike standard video QA benchmarks that mainly test short clips or offline reasoning, UCS-Bench asks models to answer timestamped questions while respecting the user's current viewpoint and previously observed spatial memory.

**DirectMe** tackles this setting with a structured pipeline:
<img width="3458" height="1258" alt="method" src="https://github.com/user-attachments/assets/bc692f50-06d3-47ef-951e-a0ce662fd007" />


```text
Egocentric Video
      ↓
Perception Modules
Depth Anything 3 / Scal3R / YOLO-World / SAM2
      ↓
Metric 3D Scene Graph
objects, places, 3D positions, temporal observations
      ↓
Spatial Retrieval
causal retrieval at the query timestamp
      ↓
Question Answering
rule-based or VLM-based answer generation
```

## Key Features

* **Continual egocentric spatial memory:** builds a scene graph over time instead of answering from isolated frames.
* **Metric 3D reasoning:** stores object positions, camera poses, distances, and egocentric directions.
* **Timestamp-aware QA:** retrieves only the information available before the question timestamp.
* **Open-vocabulary perception:** supports YOLO-World detection and optional SAM2 mask refinement.
* **Third-party perception backbones:** integrates Depth Anything 3, Scal3R, and SAM2 through Git submodules.
* **Benchmark evaluation:** includes scripts for evaluating DirectMe + VLM models on UCS-Bench.

## Repository Structure

```text
UCS-Bench/
├── configs/                     # Runtime configs, including SAM2 and Scal3R configs
├── directme/                    # Core DirectMe package
│   ├── demo/                    # Demo utilities and web visualization helpers
│   ├── eval/                    # Evaluation utilities
│   ├── geometry/                # SE3 poses and geometric utilities
│   ├── mapping/                 # 3D scene graph and offline mapping engine
│   ├── perception/              # Perception adapters and runtime builder
│   ├── qa/                      # QA prompt and answer generation
│   ├── retrieval/               # Spatial retrieval and query parsing
│   ├── storage/                 # JSON / SQLite storage helpers
│   └── viz/                     # Visualization utilities
├── examples/
│   ├── run_real_pipeline.py     # End-to-end DirectMe pipeline
│   ├── evaluate_ucsbench_vlm.py # DirectMe + VLM evaluation on UCS-Bench
│   ├── run_vlm_pipeline.py      # VLM pipeline example
│   ├── visualize_graph.py       # Static top-down map of a scene graph
│   └── visualize_scene_report.py # Interactive HTML inspector + sanity checks
├── third_party/
│   ├── Depth-Anything-3/        # Submodule
│   ├── Scal3R/                  # Submodule, adapted fork
│   └── sam2/                    # Submodule
├── video/                       # Demo videos
├── reproduce_ucsbench.sh        # One-command UCS-Bench reproduction
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Installation

### 1. Clone the repository with submodules

Recommended:

```bash
git clone --recursive https://github.com/cocowy1/UCS-Bench.git
cd UCS-Bench
```

If you already cloned without `--recursive`, initialize third-party libraries manually:

```bash
git submodule update --init --recursive
```

The third-party libraries are managed as Git submodules:

```text
third_party/Depth-Anything-3
third_party/Scal3R
third_party/sam2
```

### 2. Create a conda environment

```bash
conda create -n ucsbench python=3.10 -y
conda activate ucsbench
pip install --upgrade pip
```

### 3. Install PyTorch

Install the PyTorch version matching your CUDA environment. For example, for CUDA 12.1:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

If your CUDA version is different, please follow the official PyTorch installation selector.

### 4. Install DirectMe

```bash
pip install -e ".[video,perception,viz,api,vlm]"
```

### 5. Install third-party libraries from local submodules

This step is important. The perception backbones are not ordinary Python dependencies only; they live under `third_party/` and should be installed locally:

```bash
pip install -e third_party/Depth-Anything-3
pip install -e third_party/Scal3R
pip install -e third_party/sam2
```

If you want to reproduce the full development environment, you can additionally install:

```bash
pip install -r requirements.txt
```

If `requirements.txt` reinstalls a remote version of a third-party library, simply reinstall the local submodule afterwards:

```bash
pip install -e third_party/Depth-Anything-3
pip install -e third_party/Scal3R
pip install -e third_party/sam2
pip install -e .
```

## Checkpoints and Large Files

Model checkpoints are **not included** in this repository. Please download them separately and place them under `ckpts/`.

A recommended layout is:

```text
ckpts/
├── sam2/
│   └── sam2.1_hiera_tiny.pt
├── yolo/
│   └── yolov8s-worldv2.pt
├── scal3r/
│   └── scal3r.pt
├── clip/
│   └── clip-vit-base-patch32/     # keyframe reranking on UCS-Bench
└── depth_anything_3/
```

Typical checkpoints include:

* Depth Anything 3 model weights
* Scal3R checkpoint for depth and camera pose estimation
* YOLO-World weights for open-vocabulary object detection
* SAM2 checkpoint for optional mask refinement
* CLIP checkpoint (`clip-vit-base-patch32`) for keyframe reranking in the UCS-Bench evaluation

Large files such as datasets, checkpoints, output videos, and experiment logs should not be committed to GitHub.

## UCS-Bench Dataset

The UCS-Bench dataset is available on Hugging Face:

```text
https://huggingface.co/datasets/cocowy1/UCS-Bench
```

You can download it with:

```bash
pip install -U huggingface_hub

huggingface-cli download cocowy1/UCS-Bench \
  --repo-type dataset \
  --local-dir data/UCS-Bench
```

After downloading, inspect the dataset layout:

```bash
find data/UCS-Bench -maxdepth 3 -type f | head -50
```

The dataset contains egocentric videos and timestamped QA annotations. Depending on your local layout, you may organize the data as:

```text
data/UCS-Bench/
├── videos/
├── metadata.jsonl
├── questions.jsonl
└── ...
```

For evaluation, the script expects a question annotation file and pre-built scene graphs. If your downloaded annotation file has a different name or schema, please adapt the path or convert it to the expected JSONL format.

## Quick Start

### Option A: Smoke test without heavy GPU perception

Run the toy pipeline:

```bash
python examples/run_real_pipeline.py \
  --toy \
  --out runs/toy
```

### Option B: Run DirectMe on your own video

First extract frames from a video:

```bash
mkdir -p frames/demo

ffmpeg -i video/indoor_demo.mp4 \
  -vf fps=1 \
  frames/demo/frame_%06d.jpg
```

Then run the real perception pipeline:

```bash
python examples/run_real_pipeline.py \
  --frames frames/demo \
  --out runs/demo \
  --classes "cup,phone,bottle,laptop,chair,table,sink,fridge,door,bag,book" \
  --question "What objects are around me? Where are they?" \
  --language zh \
  --device cuda \
  --yolo-weights ckpts/yolo/yolov8s-worldv2.pt \
  --sam2-checkpoint ckpts/sam2/sam2.1_hiera_tiny.pt \
  --sam2-config configs/sam2.1/sam2.1_hiera_t.yaml
```

If you do not want to use SAM2, omit the SAM2 arguments:

```bash
python examples/run_real_pipeline.py \
  --frames frames/demo \
  --out runs/demo_no_sam2 \
  --classes "cup,phone,bottle,laptop,chair,table,sink,fridge,door,bag,book" \
  --question "What objects are around me?" \
  --language en \
  --device cuda \
  --yolo-weights ckpts/yolo/yolov8s-worldv2.pt
```

The output directory will contain the generated spatial memory and debugging files, such as retrieved objects and scene graph information.

## Running the Full Demo Pipeline

You can also run the packaged pipeline script:

```bash
bash run_pipeline.sh
```

Before running it, please edit the script to match your local paths, GPU ID, video path, checkpoints, and output directory.

## Evaluating on UCS-Bench

The public evaluation script is:

```text
examples/evaluate_ucsbench_vlm.py
```

It evaluates DirectMe + VLM on UCS-Bench by:

1. loading the pre-built scene graphs (one video at a time),
2. retrieving the relevant spatial context at each question timestamp, causally
   (only observations at or before the question time),
3. assembling a multiple-choice prompt from the spatial memory and a
   chronological set of frames,
4. calling a VLM backend (local Transformers or an OpenAI-compatible endpoint),
5. computing overall and per-category accuracy.

Steps 2 and 3 are `prepare_question_evidence` in
`directme/eval/eval_ucsbench.py`, the function the internal evaluator uses as
well, so both entrypoints show the VLM the same prompt and the same frames.

### 1. One-command reproduction

[`reproduce_ucsbench.sh`](reproduce_ucsbench.sh) runs the whole evaluation with
the reported configuration. It downloads the questions, the **v2** scene graphs
(checksum-verified) and the CLIP checkpoint itself, extracts 1-fps frames from
the dataset videos where needed, and prints the exact evaluator command before
running it. Prerequisites: the [Installation](#installation) steps, `ffmpeg`,
and `pip install -U huggingface_hub`.

```bash
# end-to-end check on 5 small videos (~50 questions); minutes on one GPU
bash reproduce_ucsbench.sh --smoke

# full benchmark: 532 videos / 8,114 questions
bash reproduce_ucsbench.sh
```

The smoke run needs ~15 MB of video plus the graphs tarball (1.1 GB). The full
run needs the 1-fps frame dump of all videos (~1.5 TB unpacked); the script
never downloads the ~200 GB video set unless you explicitly pass
`--download-videos`. Existing artifacts are used as-is:

```bash
bash reproduce_ucsbench.sh --frames-root /path/to/data_frames_1fps   # existing dump
bash reproduce_ucsbench.sh --videos-root /path/to/videos             # extract from videos
```

The configuration it launches is the default one of
[`examples/evaluate_ucsbench_vlm.py`](examples/evaluate_ucsbench_vlm.py):
enhanced retrieval, clean prior, the 128-frame hybrid set, strict causal
retrieval and the count-letter debias — the 49.21% row of the
[reproduction table](#reproduction-status) (48.02% with
`--no-count-letter-debias`). Further flags:
`--backend openai --base-url http://localhost:8000/v1` evaluates against a
vLLM server instead of a local Transformers copy (the count-letter debias is
then disabled automatically — an API endpoint does not expose option logits);
`--shard I/N` and `--resume`
parallelise over several GPUs (the full run takes about 8 hours on 4 GPUs);
`--limit N`, `--out FILE` and `--dry-run` are self-explanatory;
`bash reproduce_ucsbench.sh --help` lists everything.

If your number lands far from the table below, check the two classic pitfalls
before opening an issue: **v1 graphs instead of v2** (v1 predates a
depth-sampling bug fix and scores several points lower), and the **legacy
flag set** (`--no-enhanced-retrieval --no-clean-prior --max-keyframes 32`,
worth about 7 pp on the same graphs).

### 2. Scene graphs

**Option A: use the released graphs (recommended).** Graphs for all 532 videos
are in [`binbin2025/UCS-Bench-Graphs`](https://huggingface.co/datasets/binbin2025/UCS-Bench-Graphs).
Use **v2**: v1 was built before a depth-sampling bug was fixed and scores
lower with the same code (see [Reproduction status](#reproduction-status)).

```bash
huggingface-cli download binbin2025/UCS-Bench-Graphs \
  ucsbench_scene_graphs_v2.tar.gz ucsbench_scene_graphs_v2.tar.gz.sha256 \
  --repo-type dataset --local-dir data/UCS-Bench/graphs_release
cd data/UCS-Bench/graphs_release
sha256sum -c ucsbench_scene_graphs_v2.tar.gz.sha256
tar -xzf ucsbench_scene_graphs_v2.tar.gz   # -> ucsbench_scene_graphs_v2/<uid>/scene_graph.json
```

The dataset card documents the schema, the differences from v1 and the known
limitations (no global alignment across chunks; partial coverage on
pose-unstable clips).

**Option B: build them from frames.** Extract 1-fps frames
(`<frames-root>/<uid>/frame_XXXXXX.png`) and run the perception + mapping
pipeline (Depth Anything 3, YOLO-World, SAM2, tracker). It needs
`ckpts/yolo/yolov8m-worldv2.pt` and `ckpts/sam2/sam2.1_hiera_base_plus.pt`.

```bash
# one or a few videos (uids.txt: one video uid per line)
python tools/build_missing_graphs.py \
  --qa_dir data/UCS-Bench/MC_QAs_v20 --graph_root data/UCS-Bench/graphs \
  --frames_root data/UCS-Bench/data_frames_1fps --uids_file uids.txt

# all videos in parallel: several build processes per GPU, resumable, OOM-safe
python tools/rebuild_graphs_driver.py plan   --graph_root data/UCS-Bench/graphs --uids_file uids.txt \
  --frames_root data/UCS-Bench/data_frames_1fps --gpus 0,1,2,3
python tools/rebuild_graphs_driver.py launch --graph_root data/UCS-Bench/graphs
python tools/rebuild_graphs_driver.py status --graph_root data/UCS-Bench/graphs
```

The output is `<graph_root>/<uid>/directme_mapping_run/scene_graph.json`; the
evaluators accept this layout and the released one. A camera-pose jump makes
the pose validator drop a whole 300-frame chunk, so pose-unstable clips need a
smaller `--perception_chunk_size` (the value used for each such clip is
`chunk_size` in the release's `manifest_v2.json`).

Depth backends run on a down-scaled copy of each frame (DA3: 504 px on the long side), so their depth maps and intrinsics live on a different pixel grid than the detector boxes. The backends carry that grid mapping (`FramePerception.image_to_depth`) through to the unprojection; the intrinsics actually used are persisted in `graph.metadata["geometry"]` so the scene-graph inspector can reproject every stored point exactly.

### 3. Questions

Either the UCS-Bench annotation directory (the input of the internal evaluator)
or a JSONL file:

```text
--qa_dir data/UCS-Bench/MC_QAs_v20
--questions data/UCS-Bench/questions.jsonl
```

Each JSONL line: `{"video_uid", "query_timestamp" (seconds), "question",
"options" (list), "answer_idx", "dimension"}`.

### 4. Evaluate

With local Transformers:

```bash
python examples/evaluate_ucsbench_vlm.py \
  --qa_dir data/UCS-Bench/MC_QAs_v20 \
  --graphs-dir data/UCS-Bench/graphs_release/ucsbench_scene_graphs_v2 \
  --frames-root data/UCS-Bench/data_frames_1fps \
  --clip-model ckpts/clip-vit-base-patch32 \
  --backend transformers \
  --model Qwen/Qwen3-VL-8B-Instruct \
  --out results/directme_qwen3vl.json
```

With an OpenAI-compatible endpoint (for example vLLM serving Qwen3-VL), keep
the first five lines and use:

```bash
  --backend openai \
  --model qwen3-vl-8b-instruct \
  --base-url http://localhost:8000/v1 \
  --api-key EMPTY \
  --out results/directme_qwen3vl.json
```

A question takes a few seconds on a short clip and up to about half a minute
on the longest ones; the full benchmark took about 8 hours on 4 GPUs.
`--shard I/N` spreads the videos over N processes, `--resume` continues an
interrupted run from its output file, and `--limit 20` is a smoke test.

The internal evaluator gives the same answers:

```bash
python directme/eval/eval_ucsbench.py \
  --qa_dir data/UCS-Bench/MC_QAs_v20 \
  --perception_work_root data/UCS-Bench/graphs_release/ucsbench_scene_graphs_v2 \
  --frames_root data/UCS-Bench/data_frames_1fps \
  --enhanced_retrieval --clean_prior --max_keyframes 128 --temporal_backbone_ratio 0.65 \
  --count_letter_debias \
  --output results/directme_qwen3vl_internal.json
```

#### Cross-video count calibration

Add `--count-logit-center` to the public Transformers command or
`reproduce_ucsbench.sh` to replace the legacy count correction. The internal
Qwen evaluator accepts `--count_logit_center` for a single complete run.
The retrieval switch `--clip-label-queries` is independent.

For each numeric count question, the evaluator centers its five first-step
logits by their row mean. It averages those vectors across eligible questions
from all other videos, subtracts the resulting A–E offsets from this video's
logits and chooses the largest score. The fit sees no answer keys. This is a
transductive evaluation using unlabeled model outputs across videos. It needs
at least 50 eligible answers outside each scored video and unique question IDs.
For a fixed calibration split use `python -m tools.calibrate_count_logits`
with `--fit-videos` on the raw shards, which excludes those videos from scoring.

On UCS-Bench v20 (532 videos, v2 graphs, Qwen3-VL-8B-Instruct, greedy,
512 px, up to 128 frames, label queries enabled), the same 8,114 predictions
scored 48.20% raw (3,911), 49.49% with legacy correction (4,016), and
**50.57% with cross-video centering (4,103)**. Of 2,382 COUNT questions,
2,177 met the calibration gate. Relative to legacy correction, 182 errors
were fixed and 95 correct answers became errors. Other question types
were unchanged. This opt-in result uses the original option order and is
only five correct answers above the 50.5% threshold. Generalization to
unseen videos or reordered options is unverified.

For multiple GPUs, give each shard its own output path. Shard accuracy is raw.
Run the merge once with the same input and inference flags. This example uses
two GPUs and existing local data. The merge checks question coverage, duplicate
IDs and settings, then writes calibrated predictions and the raw summary.

```bash
args=(--qa_dir "$QA_DIR" --graphs-dir "$GRAPHS_DIR" --frames-root "$FRAMES_ROOT"
      --backend transformers --model "$MODEL" --clip-model ckpts/clip-vit-base-patch32
      --count-logit-center --clip-label-queries --max-image-size 512 --max-keyframes 128)
for i in 0 1; do
    CUDA_VISIBLE_DEVICES=$i python examples/evaluate_ucsbench_vlm.py "${args[@]}" \
        --shard "$i/2" --out "results/center_$i.json" &
done
wait
python examples/evaluate_ucsbench_vlm.py "${args[@]}" \
    --merge-shards results/center_0.json results/center_1.json --out results/center_all.json
```

With the shell wrapper, repeat `--merge-shard FILE` once per input shard.
For a failed shard, resume only that shard with unchanged inputs and settings.
Keep the raw shards so different calibration schemes can use identical predictions.

### Reproduction status

UCS-Bench v20, 532 videos / 8,114 questions, Qwen3-VL-8B with greedy decoding.
"Uniform128" is the baseline that samples 128 frames uniformly.

| Configuration | Graphs | Questions | Accuracy |
|---|---|---:|---:|
| Uniform128 baseline, our run | – | 8,114 | 46.38% |
| Uniform128, as reported in the paper | – | 8,114 | 45.96% |
| DirectMe, first public version of this code, our rerun | v1 | 4,080 | 37.87% |
| DirectMe, first public version of this code, our rerun | v2 | 8,114 | 40.77% |
| DirectMe, this version (default flags) | v2 | 8,114 | 48.02% |
| DirectMe, this version (default flags + count-letter debias) | v2 | 8,114 | **49.21%** |
| DirectMe, as reported in the paper | – | 8,114 | 50.5% |

With the v2 graphs and the default configuration, DirectMe is 1.64pp above
Uniform128 on the same questions (McNemar p = 6e-4), and none of the
per-category gaps reported in the issues remains (Position & Orientation
+2.6pp, Object Recall & Quantity Tracking +1.7pp, Trajectory & Movement
+1.3pp, Proximity & Reachability +0.5pp). Questions that retrieved no keyframe
with the first version (19.7%) are now always answered with frames.

**Count-letter debias** (the bold row; on by default in the public script and
in `reproduce_ucsbench.sh`): on five-option number-word counting questions the
options are textually near-identical and the VLM answers largely by letter
position, although the answer keys are position-uniform by construction. The
run captures the first generation step's option-letter logits and subtracts
letter utilities fitted to the model's **own predicted letters** — answer keys
never enter the fit — before the argmax (COUNT 36.66% → 40.87%, benchmark
48.02% → 49.21%; fitting on disjoint videos only gives the same gain, so it is
not overfitting). It needs the local Transformers backend; an OpenAI-compatible
endpoint does not expose option logits.

The paper's 50.5% is **not reproduced**: the remaining ~1.3pp gap (against
49.21%) is under
investigation (issue #4). The stricter causality of this version is not the
cause: rerunning the full set with frames from after the question time allowed
(`--no_strict_causal`) gives 47.51% against 47.99% for the default run on the
same 7,903 questions. The paper-period baseline file we could find (45.96%)
was run on an earlier question set of 7,404 questions, 4,499 of which are in
v20, so the paper's two numbers may not be on the same questions as this
table.

**What the default configuration does.** Flags are off in the internal
evaluator and on by default in the public script:

* **Causal retrieval at the question timestamp**: only nodes, observations,
  positions, keyframes and timeline entries recorded at or before the question
  time are used (`--no-strict-causal` / `--no_strict_causal` restores the
  legacy existence-only filter).
* **Soft scoring**: label and colour mismatches down-weight a candidate instead
  of hard-zeroing it, so question/detector vocabulary mismatches no longer
  produce zero retrieval; every candidate carries a reliability score
  (`--no-soft-scoring` restores the legacy hard gates).
* **Enhanced retrieval** (`--enhanced_retrieval`): node matching is aware of
  the question's vocabulary and of the option texts, and a CLIP text-to-label
  fallback runs when lexical matching finds no positive node.
* **Hybrid frame set**: up to 128 frames per question (`--max_keyframes`),
  combined from recent anchors up to the question time, a uniform temporal
  backbone over the clip so far (`--temporal_backbone_ratio`) and
  CLIP-reranked keyframes of the matched nodes, in chronological order. When
  the graph has no positive match, CLIP-selected frames from before the
  question time fill the budget, so the VLM always sees visual evidence.
* **Clean prior** (`--clean_prior`): the prior text no longer emits "within
  reach" flags derived from a 10 m radius or one-sided distance comparisons,
  and the prompt asks the VLM to verify the spatial memory against the frames
  ("visual-first" template).
* **Count-letter debias** (`--count_letter_debias`): the letter-position
  correction for number-word counting questions described above
  (`--no-count-letter-debias` in the public script disables it).
* **Portable keyframe paths**: graphs may store keyframe paths relative to the
  frames root (`<uid>/frame_XXXXXX.png`); pass `--frames-root`
  (`--frames_root` for the internal evaluator) and paths are re-located
  automatically.

The behaviour of the first version (32 CLIP-reranked graph keyframes with an
original-frame fallback, prior-first prompt) is
`--no-enhanced-retrieval --no-clean-prior --max-keyframes 32
--no-count-letter-debias`.

### Tested environment

The reproduction numbers above were obtained on a single machine:

| Component | Version |
|---|---|
| GPU | 4× NVIDIA A100-SXM4-80GB |
| NVIDIA driver | 535.216.01 |
| OS | Ubuntu 20.04.6 LTS (kernel 5.15.0-139-generic) |
| CUDA (PyTorch build) | 12.1 |

We used two conda environments, both Python 3.10 with PyTorch 2.5.1+cu121
and torchvision 0.20.1:

* **Scene-graph building** (Depth Anything 3, YOLO-World, SAM2, mapping):
  ultralytics 8.4.46, transformers 5.9.0, numpy 1.26.4, opencv-python
  4.11.0.86, with `directme`, `depth-anything-3` and `sam2` installed from
  the local repository / submodules (`pip install -e`).
* **VLM evaluation** (Qwen3-VL-8B via Transformers, CLIP reranking):
  transformers 4.57.5, accelerate 1.12.0, qwen-vl-utils 0.0.14. Environment
  exports for the VLM runs are in
  [`directme/eval/baselines/envs/`](directme/eval/baselines/envs/).

For scale: the v2 graphs cover 633,568 frames, and the full build ran for
about four days on the four GPUs above (four lanes per GPU via
`rebuild_graphs_driver.py`); the 8,114-question evaluation took about 8 hours.

### 5. VLM baselines (uniform / stream frame sampling)

The baseline rows (Qwen2.5-VL / Qwen3-VL / InternVL3 / InternVL3.5 /
Cambrian-S / VG-LLM with uniformly sampled or most-recent K=64 frames, plus
the proprietary API models GPT-5 / DeepSeek-V3 / Doubao-seed-1.6V /
Gemini-3-Flash with up to 50 images) use separate per-model scripts:

```text
directme/eval/baselines/
```

See [`directme/eval/baselines/README.md`](directme/eval/baselines/README.md)
for data preparation, environments, and the exact launch commands.

## Output Files

Typical output files include:

```text
runs/
├── demo/
│   ├── scene_graph.json
│   ├── last_query.json
│   ├── keyframes/
│   └── ...
results/
└── directme_qwen3vl.json
```

`scene_graph.json` stores the spatial memory built from the video. `last_query.json` stores the most recent retrieved objects and egocentric spatial relations for debugging.

## Inspecting a Scene Graph

To check whether a built scene graph is reasonable, generate an interactive report next to it:

```bash
python examples/visualize_scene_report.py \
  --graph data/UCS-Bench/graphs/video_001/scene_graph.json \
  --frames-root data/UCS-Bench/data_frames_1fps \
  --out vis_output/video_001
```

This writes a self-contained `scene_graph_report.html` (no server needed) and an `overview.png`. The HTML has four panels: **Map** (top-down XZ canvas with the ego trajectory, camera FOV wedge, object nodes, time scrubbing, pan/zoom), **Labels** (keyframe crops grouped by semantic label), **Frames** (every keyframe with its detection boxes and an overlay of where the stored `p_cam` reprojects) and **Checks** (automatic sanity checks such as intrinsics / pixel-coordinate consistency, node fragmentation, observation spread and trajectory jumps; offending nodes are one click away).

For a whole directory of graphs, `--graphs-dir <dir>` runs the image-free checks for every `<scene>/scene_graph.json` and writes `summary.csv` plus a sortable `index.html` with one thumbnail per scene (`--workers N` parallelises it).

## Third-Party Libraries

This project uses the following third-party components:

* [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) for depth estimation
* [Scal3R](https://github.com/cocowy1/Scal3R) for depth and camera pose estimation
* [SAM2](https://github.com/facebookresearch/sam2) for segmentation mask refinement
* YOLO-World / Ultralytics for open-vocabulary object detection

They are included as submodules where applicable. To update them:

```bash
git submodule update --init --recursive
```

To check submodule status:

```bash
git submodule status
```

## Paper

Please refer to the ICML 2026 paper page:

```text
https://icml.cc/virtual/2026/poster/63682
```

## Dataset

Please refer to the Hugging Face dataset page:

```text
https://huggingface.co/datasets/cocowy1/UCS-Bench
```

## Citation

If you find UCS-Bench or DirectMe useful, please cite our work:

```bibtex
@article{wang2026keep,
  title={Keep It in Mind: User Centric Continual Spatial Intelligence Reasoning in Egocentric Video Streams},
  author={Wang, Yun and Xiao, Junbin and Lyu, Han and Wang, Yifan and Zuo, Jing and Zhang, Zhanjie and Huang, Hong and Wu, Dapeng and Yao, Angela},
  journal={arXiv preprint arXiv:2606.15200},
  year={2026}
}
```

The full BibTeX will be updated after the official proceedings metadata is available.

## Acknowledgements

We thank the authors and maintainers of Depth Anything 3, Scal3R, SAM2, Grounding_DINO, YOLO-World, and the open-source egocentric video datasets that support research in spatial intelligence.

## License

This repository is released under the license specified in `LICENSE`. Please also follow the licenses and terms of use of the third-party libraries, pretrained models, and source datasets.
