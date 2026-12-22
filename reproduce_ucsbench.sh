#!/usr/bin/env bash
#
# One-command UCS-Bench reproduction: DirectMe + Qwen3-VL-8B.
#
#   bash reproduce_ucsbench.sh --smoke   # 5 small videos (~50 questions): verifies the
#                                        # whole stack end to end in minutes
#   bash reproduce_ucsbench.sh           # full 532 videos / 8,114 questions
#
# The script stops with a readable error whenever a prerequisite is missing. In
# order it:
#
#   1. checks the python environment (directme, torch + CUDA, VLM extras);
#   2. downloads the questions (QAs/) from the UCS-Bench Hugging Face dataset;
#   3. downloads the released scene graphs (v2) and verifies their sha256;
#   4. downloads the CLIP checkpoint used for keyframe reranking;
#   5. prepares the 1-fps frames: --smoke downloads 5 small (~15 MB total)
#      videos and extracts them. The full run needs the frame dump of all 532
#      videos; either point --frames-root at an existing dump, or pass
#      --download-videos (the full video set is ~200 GB, the extracted frames
#      ~1.5 TB — the script asks for the flag so nothing that big is ever
#      downloaded by accident);
#   6. runs examples/evaluate_ucsbench_vlm.py with the reported configuration
#      (enhanced retrieval, clean prior, 128-frame hybrid set, strict causal
#      retrieval, count-letter debias — the script's defaults; see README
#      "Reproduction status").
#
# Expected outcome on the full set (this repository, v2 graphs, greedy
# decoding): ~49.2% overall accuracy (48.02% with --no-count-letter-debias,
# i.e. without the counting-question letter-position correction). Numbers far
# below that almost always mean v1 graphs or the legacy flags were used; see
# README "Reproduction status" before opening an issue.
#
# Options:
#   --time-view-prior     elapsed time and reference frame guidance for spatial questions
#   --smoke               small end-to-end check (5 scene videos, ~50 questions)
#   --data-dir DIR        root for downloads (default: data/UCS-Bench)
#   --qa-dir DIR          existing UCS-Bench annotation directory (skip download)
#   --graphs-dir DIR      existing scene-graph root (skip download; the released
#                         layout <dir>/<uid>/scene_graph.json is expected)
#   --frames-root DIR     existing 1-fps frame dump <dir>/<uid>/frame_XXXXXX.png
#   --videos-root DIR     directory with <uid>.mp4 files to extract frames from
#   --download-videos     full mode only: download all videos (~200 GB) first
#   --clip-model PATH     CLIP checkpoint (default: ckpts/clip-vit-base-patch32,
#                         downloaded from openai/clip-vit-base-patch32 if missing)
#   --model ID_OR_PATH    VLM (default: Qwen/Qwen3-VL-8B-Instruct)
#   --backend NAME        transformers (default) or openai
#   --base-url URL        OpenAI-compatible endpoint for --backend openai
#   --api-key KEY         API key for --backend openai (default: EMPTY)
#   --out FILE            result JSON (default: results/directme_qwen3vl.json,
#                         ..._smoke.json for --smoke)
#   --limit N             stop after N questions (smoke test of the smoke test)
#   --resume              continue an interrupted run from its output file
#   --count-logit-center  use cross-video logit centering for numeric counting
#   --clip-label-queries  enable multi-query CLIP retrieval
#   --merge-shard FILE    repeat for each raw centered-mode shard to finalize
#   --shard I/N           evaluate only shard I of N (run N copies for N GPUs)
#   --dry-run             resolve everything, print the plan, execute nothing
#
# PYTHON=/path/to/python overrides the interpreter; CUDA_VISIBLE_DEVICES,
# HF_HOME and HF_ENDPOINT are passed through untouched.

set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$REPO"

PYTHON=${PYTHON:-python3}
DATA_DIR=$REPO/data/UCS-Bench
SMOKE=0
DRY_RUN=0
DOWNLOAD_VIDEOS=0
QA_DIR=""
GRAPHS_DIR=""
FRAMES=""
VIDEOS_ROOT=""
CLIP=$REPO/ckpts/clip-vit-base-patch32
MODEL=Qwen/Qwen3-VL-8B-Instruct
BACKEND=transformers
BASE_URL=""
API_KEY=""
OUT=""
LIMIT=""
RESUME=0
SHARD=""
CENTER=0
LABEL_QUERIES=0
MERGE_INPUTS=()
MAX_KEYFRAMES=128
TEMPORAL_BACKBONE_RATIO=0.65

# Five released scene clips: ~15 MB of video, ~50 questions, and a scene graph
# each — enough to exercise retrieval, frame selection, prompting and scoring.
SMOKE_UIDS=(scene0749_00-0 scene0759_00-0 scene0710_00-0 scene0715_00-0 scene0804_00-0)

die() { echo "[reproduce] ERROR: $*" >&2; exit 1; }
note() { echo "[reproduce] $*"; }

# Bash's set -e exits on "[ ] && cmd" when the test is false; use if/then everywhere.

while [ $# -gt 0 ]; do
    case "$1" in
        --smoke) SMOKE=1 ;;
        --dry-run) DRY_RUN=1 ;;
        --data-dir) DATA_DIR=$2; shift ;;
        --qa-dir) QA_DIR=$2; shift ;;
        --graphs-dir) GRAPHS_DIR=$2; shift ;;
        --frames-root) FRAMES=$2; shift ;;
        --videos-root) VIDEOS_ROOT=$2; shift ;;
        --download-videos) DOWNLOAD_VIDEOS=1 ;;
        --clip-model) CLIP=$2; shift ;;
        --model) MODEL=$2; shift ;;
        --backend) BACKEND=$2; shift ;;
        --base-url) BASE_URL=$2; shift ;;
        --api-key) API_KEY=$2; shift ;;
        --out) OUT=$2; shift ;;
        --limit) LIMIT=$2; shift ;;
        --resume) RESUME=1 ;;
        --shard) SHARD=$2; shift ;;
        --time-view-prior) TIME_VIEW=1 ;;
        --count-logit-center) CENTER=1 ;;
        --clip-label-queries) LABEL_QUERIES=1 ;;
        --merge-shard) MERGE_INPUTS+=("$2"); shift ;;
        -h|--help) grep '^#' "$0" | tail -n +2 | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) die "unknown option: $1 (see --help)" ;;
    esac
    shift
done

[ "$BACKEND" = transformers ] || [ "$BACKEND" = openai ] || die "--backend must be transformers or openai"
[ "$BACKEND" = transformers ] || [ -n "$BASE_URL" ] || die "--backend openai needs --base-url (e.g. http://localhost:8000/v1)"

EXTRA_FLAGS=()
if [[ "${TIME_VIEW:-0}" == 1 ]]; then EXTRA_FLAGS+=(--time-view-prior); fi
if (( CENTER )); then
    [ "$BACKEND" = transformers ] || die "--count-logit-center requires transformers"
    EXTRA_FLAGS+=(--count-logit-center)
fi
if (( LABEL_QUERIES )); then EXTRA_FLAGS+=(--clip-label-queries); fi
if (( ${#MERGE_INPUTS[@]} )); then
    (( CENTER )) || die "--merge-shard requires --count-logit-center"
    EXTRA_FLAGS+=(--merge-shards "${MERGE_INPUTS[@]}")
fi

hf_download() {
    if command -v huggingface-cli >/dev/null 2>&1; then
        huggingface-cli download "$@"
    elif command -v hf >/dev/null 2>&1; then
        hf download "$@"
    else
        die "huggingface-cli not found — pip install -U huggingface_hub (README, 'UCS-Bench Dataset')"
    fi
}

sha256_check() {  # sha256_check <dir> <file>.sha256 (the tarball must be in <dir>)
    ( cd "$1" \
      && { sha256sum -c "$2" 2>/dev/null || shasum -a 256 -c "$2"; } )
}

extract_missing() {  # extract_missing <uid>... : 1-fps frames for uids whose dump is empty
    local todo=() u tmp
    for u in "$@"; do
        if [ -z "$(ls "$FRAMES/$u"/frame_*.png 2>/dev/null)" ]; then
            if [ ! -f "$VIDEOS_ROOT/$u.mp4" ]; then
                die "video $VIDEOS_ROOT/$u.mp4 not found (incomplete download?)"
            fi
            todo+=("$u")
        fi
    done
    if [ ${#todo[@]} -eq 0 ]; then
        return 0
    fi
    tmp=$(mktemp -d)
    for u in "${todo[@]}"; do ln -s "$VIDEOS_ROOT/$u.mp4" "$tmp/$u.mp4"; done
    note "extracting 1-fps frames for ${#todo[@]} video(s) ..."
    if ! "$PYTHON" directme/eval/baselines/extract_frames_1fps.py --video_root "$tmp" --out_dir "$FRAMES"; then
        rm -rf "$tmp"
        die "frame extraction failed (is ffmpeg installed?)"
    fi
    rm -rf "$tmp"
}

# ---------------------------------------------------------------- 1. python env
# The import check runs from / so the repository's own ./directme directory is
# not on sys.path by accident — the evaluator needs the pip-installed package.
( cd / && "$PYTHON" - <<'PY'
missing = []
try:
    import directme  # noqa: F401
except ImportError:
    missing.append('directme        -> pip install -e ".[video,perception,viz,api,vlm]"')
try:
    import torch  # noqa: F401
except ImportError:
    missing.append('torch           -> see README step 3 (PyTorch for your CUDA)')
try:
    from directme.pipeline import QwenVLGenerator  # noqa: F401  (VLM extras)
except Exception:
    missing.append('VLM extras      -> pip install -e ".[vlm]" (transformers, accelerate, qwen-vl-utils)')
if missing:
    print("Missing dependencies:")
    print("  " + "\n  ".join(missing))
    raise SystemExit(1)
if not torch.cuda.is_available():
    print("[warn] no CUDA device visible to torch; the transformers backend needs one")
PY
) || die "python environment check failed (README, 'Installation')"

command -v ffmpeg >/dev/null 2>&1 || note "ffmpeg not found — needed only when frames must be extracted"

# ------------------------------------------------------------------- 2. paths
QA_DIR=${QA_DIR:-$DATA_DIR/dataset/QAs}
GRAPHS_DIR=${GRAPHS_DIR:-$DATA_DIR/ucsbench_scene_graphs_v2}
FRAMES=${FRAMES:-$DATA_DIR/data_frames_1fps}
VIDEOS_ROOT=${VIDEOS_ROOT:-$DATA_DIR/dataset}
EVAL_QA_DIR=$QA_DIR
if [ $SMOKE = 1 ]; then EVAL_QA_DIR=$DATA_DIR/qa_smoke; fi
OUT=${OUT:-}
if [ -z "$OUT" ]; then
    OUT=results/directme_qwen3vl.json
    if [ $SMOKE = 1 ]; then OUT=results/directme_qwen3vl_smoke.json; fi
fi

if [ $DRY_RUN = 1 ]; then
    note "dry run — nothing is downloaded or executed"
    for spec in "questions:$QA_DIR" "scene graphs:$GRAPHS_DIR" "frames:$FRAMES" \
                "videos:$VIDEOS_ROOT" "CLIP:$CLIP" "results:$OUT"; do
        p=${spec#*:}
        if [ -e "$p" ]; then mark="exists"; else mark="MISSING (would be prepared)"; fi
        printf '  %-13s %-60s %s\n' "${spec%%:*}" "$p" "$mark"
    done
    echo
    echo "  eval command:"
    if [ "$BACKEND" = openai ]; then debias_flag="--no-count-letter-debias"; else debias_flag="--count-letter-debias"; fi
    debias_flag="$debias_flag ${EXTRA_FLAGS[*]}"
    echo "    $PYTHON examples/evaluate_ucsbench_vlm.py --qa_dir '$EVAL_QA_DIR' \\"
    echo "        --graphs-dir '$GRAPHS_DIR' --frames-root '$FRAMES' --clip-model '$CLIP' \\"
    echo "        --backend $BACKEND --model '$MODEL' $debias_flag \\"
    echo "        --max-keyframes $MAX_KEYFRAMES --temporal-backbone-ratio $TEMPORAL_BACKBONE_RATIO --out '$OUT'"
    exit 0
fi

# ---------------------------------------------------------------- 3. questions
if [ ! -d "$QA_DIR" ] || [ -z "$(ls "$QA_DIR"/*.json 2>/dev/null)" ]; then
    note "downloading UCS-Bench questions (QAs/) ..."
    hf_download cocowy1/UCS-Bench --repo-type dataset --include "QAs/*" --local-dir "$DATA_DIR/dataset"
fi
[ -n "$(ls "$QA_DIR"/*.json 2>/dev/null)" ] || die "no question files under $QA_DIR"

# -------------------------------------------------------------- 4. scene graphs
if [ ! -d "$GRAPHS_DIR" ]; then
    note "downloading released scene graphs (v2, 1.1 GB) ..."
    hf_download binbin2025/UCS-Bench-Graphs \
        ucsbench_scene_graphs_v2.tar.gz ucsbench_scene_graphs_v2.tar.gz.sha256 \
        --repo-type dataset --local-dir "$DATA_DIR/graphs_release"
    note "verifying checksum ..."
    sha256_check "$DATA_DIR/graphs_release" ucsbench_scene_graphs_v2.tar.gz.sha256
    note "extracting ..."
    tar -xzf "$DATA_DIR/graphs_release/ucsbench_scene_graphs_v2.tar.gz" -C "$DATA_DIR"
fi
n_graphs=$(find "$GRAPHS_DIR" -name scene_graph.json | wc -l)
[ "$n_graphs" -gt 0 ] || die "no scene graphs under $GRAPHS_DIR"
[ "$n_graphs" = 532 ] || note "warning: found $n_graphs scene graphs (the v2 release has 532)"

# ----------------------------------------------------------------------- 5. CLIP
if [ ! -f "$CLIP/config.json" ]; then
    note "downloading CLIP (openai/clip-vit-base-patch32) -> $CLIP ..."
    hf_download openai/clip-vit-base-patch32 --local-dir "$CLIP"
fi

# -------------------------------------------------------------------- 6. frames
if [ $SMOKE = 1 ]; then
    smoke_extract=0
    for u in "${SMOKE_UIDS[@]}"; do
        if [ -z "$(ls "$FRAMES/$u"/frame_*.png 2>/dev/null)" ]; then smoke_extract=1; fi
    done
    if [ $smoke_extract = 1 ]; then
        need_dl=()
        for u in "${SMOKE_UIDS[@]}"; do
            if [ -z "$(ls "$FRAMES/$u"/frame_*.png 2>/dev/null)" ] && [ ! -f "$VIDEOS_ROOT/$u.mp4" ]; then
                need_dl+=("$u.mp4")
            fi
        done
        if [ ${#need_dl[@]} -gt 0 ]; then
            note "downloading ${#need_dl[@]} small smoke video(s) (~15 MB) ..."
            dl_args=()
            for f in "${need_dl[@]}"; do dl_args+=(--include "$f"); done
            hf_download cocowy1/UCS-Bench --repo-type dataset "${dl_args[@]}" --local-dir "$VIDEOS_ROOT"
        fi
        command -v ffmpeg >/dev/null 2>&1 || die "ffmpeg is required to extract smoke frames (apt install ffmpeg)"
        extract_missing "${SMOKE_UIDS[@]}"
    fi
    mkdir -p "$DATA_DIR/qa_smoke"
    for u in "${SMOKE_UIDS[@]}"; do
        src=$(ls "$QA_DIR/$u"-mcq.json 2>/dev/null || true)
        [ -n "$src" ] || die "no question file for smoke video $u under $QA_DIR"
        cp "$src" "$DATA_DIR/qa_smoke/"
    done
else
    missing_uids=()
    for d in "$GRAPHS_DIR"/*/; do
        u=$(basename "$d")
        [ -n "$(find "$d" -name scene_graph.json | head -1)" ] || continue
        [ -n "$(ls "$FRAMES/$u"/frame_*.png 2>/dev/null)" ] || missing_uids+=("$u")
    done
    if [ ${#missing_uids[@]} -gt 0 ]; then
        note "${#missing_uids[@]} video(s) have a graph but no extracted frames"
        if [ ! -d "$VIDEOS_ROOT" ] && [ $DOWNLOAD_VIDEOS = 0 ]; then
            die "frames for ${#missing_uids[@]} video(s) are missing.
  Either pass --frames-root DIR with an existing 1-fps dump,
  or     pass --videos-root DIR with the <uid>.mp4 files,
  or     rerun with --download-videos (~200 GB download, ~1.5 TB extracted;
         the flag exists so this is never downloaded by accident)."
        fi
        if [ $DOWNLOAD_VIDEOS = 1 ] && [ -z "$(ls "$VIDEOS_ROOT"/*.mp4 2>/dev/null)" ]; then
            note "downloading all UCS-Bench videos (~200 GB) — go get coffee ..."
            hf_download cocowy1/UCS-Bench --repo-type dataset --include "*.mp4" --local-dir "$VIDEOS_ROOT"
        fi
        command -v ffmpeg >/dev/null 2>&1 || die "ffmpeg is required to extract frames (apt install ffmpeg)"
        extract_missing "${missing_uids[@]}"
    fi
fi

# ----------------------------------------------------------------------- 7. run
EVAL_CMD=("$PYTHON" examples/evaluate_ucsbench_vlm.py
    --qa_dir "$EVAL_QA_DIR"
    --graphs-dir "$GRAPHS_DIR"
    --frames-root "$FRAMES"
    --clip-model "$CLIP"
    --backend "$BACKEND"
    --model "$MODEL"
    --max-keyframes "$MAX_KEYFRAMES"
    --temporal-backbone-ratio "$TEMPORAL_BACKBONE_RATIO"
    --out "$OUT")
if [ "$BACKEND" = openai ]; then
    # The count-letter debias needs the generator's first-step option logits,
    # which an OpenAI-compatible endpoint does not expose.
    EVAL_CMD+=(--no-count-letter-debias --base-url "$BASE_URL" --api-key "${API_KEY:-EMPTY}")
    note "openai backend: --no-count-letter-debias added (no option logits over the API)"
else
    EVAL_CMD+=(--count-letter-debias)
fi
if [ -n "$LIMIT" ]; then EVAL_CMD+=(--limit "$LIMIT"); fi
if [ $RESUME = 1 ]; then EVAL_CMD+=(--resume); fi
if [ -n "$SHARD" ]; then EVAL_CMD+=(--shard "$SHARD"); fi
EVAL_CMD+=("${EXTRA_FLAGS[@]}")

note "frames/model caches are downloaded by the VLM library on first use (HF_HOME/HF_ENDPOINT apply)"
note "running: ${EVAL_CMD[*]}"
"${EVAL_CMD[@]}"

note "done — results: $OUT"
if (( CENTER )); then
    if [ -n "$SHARD" ]; then
        note "Raw shard saved. Finalize once with --count-logit-center and one --merge-shard FILE per shard."
    fi
elif [ $SMOKE = 0 ]; then
    note "full-run reference (this code, v2 graphs, Qwen3-VL-8B, greedy, count-letter
      debias on): 49.21% overall (48.02% with --no-count-letter-debias). Much lower
      usually means v1 graphs or legacy flags (README, 'Reproduction status').
      Multi-GPU: rerun with --shard I/N (I = 0..N-1) and merge nothing — each shard
      writes its own file; --resume continues an interrupted run."
fi
