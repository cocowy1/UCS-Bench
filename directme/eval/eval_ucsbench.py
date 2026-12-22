#!/usr/bin/env python3
import json
import os
# Respect an externally-set CUDA_VISIBLE_DEVICES (e.g. for multi-GPU sharding);
# only pin GPU 0 when nothing is set.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
import sys
import re
from tqdm.auto import tqdm
import argparse
from pathlib import Path
from collections import defaultdict
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple
from PIL import Image
import torch
from transformers import CLIPModel, CLIPProcessor
from directme.perception.test_perception_stack import (
    _extract_video_frames,
    _list_images,
    _make_video_frames,
    _load_classes_from_yaml,
    _resolve_scal3r_result_dir,
    CachedBackend,
)


# ===================== Data structures =====================
@dataclass
class QAItem:
    video_uid: str
    qid: str
    question: str
    options: Dict[str, str]
    answer_label: str
    qtype: str
    category: str
    subcategory: str
    question_timestamp: float


@dataclass
class EvalResult:
    total: int = 0
    correct: int = 0

    def add(self, is_correct: bool):
        self.total += 1
        if is_correct:
            self.correct += 1

    @property
    def acc(self) -> float:
        return self.correct / self.total if self.total > 0 else 0.0



def build_graph_from_perception_for_uid(args, video_uid: str):
    from directme.config import DirectMeConfig
    from directme.mapping.offline_engine import OfflineMappingEngine
    from directme.perception.adapters.open_vocab_tracking import (
        OpenVocabularyTrackingAdapter,
        Sam2MaskRefiner,
        SimpleIoUAppearanceTracker,
        YoloWorldDetector,
    )
    from directme.perception.adapters.composed import build_unified_perception_backend

    work_dir = Path(args.perception_work_root) / video_uid
    mapping_run_dir = work_dir / "directme_mapping_run"
    # Built graphs sit in directme_mapping_run/; the released UCS-Bench graphs
    # are packaged one level up (<uid>/scene_graph.json). Both are accepted,
    # otherwise a released layout would silently trigger a rebuild from frames.
    if not args.rebuild_perception_graph:
        for scene_graph_json in (mapping_run_dir / "scene_graph.json", work_dir / "scene_graph.json"):
            if scene_graph_json.exists():
                return load_graph(str(scene_graph_json), None), str(scene_graph_json)

    scene_graph_json = mapping_run_dir / "scene_graph.json"

    work_dir.mkdir(parents=True, exist_ok=True)

    if args.video_root:
        video_path = Path(args.video_root) / f"{video_uid}.mp4"
        image_paths = _extract_video_frames(
            video_path,
            work_dir / "extracted_frames",
            fps=args.input_fps,
            max_frames=args.max_perception_frames or None,
        )
    else:
        image_paths = _list_images(
            Path(args.frames_root) / video_uid,
            max_images=args.max_perception_frames or None,
        )

    frames = _make_video_frames(image_paths)

    classes = _load_classes_from_yaml(
        args.classes_file,
        class_limit=args.class_limit,
    )

    detector = YoloWorldDetector(
        weights=args.yolo_weights,
        classes=classes,
        score_threshold=args.score_threshold,
        device=args.perception_device,
    )

    segmenter = None
    if args.use_sam2:
        segmenter = Sam2MaskRefiner(
            checkpoint=args.sam2_checkpoint,
            config=args.sam2_config,
            device=args.perception_device,
        )

    tracker = OpenVocabularyTrackingAdapter(
        detector=detector,
        segmenter=segmenter,
        tracker=SimpleIoUAppearanceTracker(),
        detection_stride=args.detection_stride,
    )

    precomputed_root = _resolve_scal3r_result_dir(args.precomputed_scal3r_root)

    backend = build_unified_perception_backend(
        depth_backend=args.depth_backend,
        tracker=tracker,
        device=args.perception_device,

        da3_model_id=args.da3_model_id,
        da3_process_res=args.da3_process_res,

        scal3r_config=args.scal3r_config,
        scal3r_checkpoint=args.scal3r_checkpoint,
        scal3r_work_dir=str(work_dir / "scal3r_work"),
        precomputed_scal3r_root=str(precomputed_root) if precomputed_root else None,

        enable_scene_tag=not args.disable_scene_tag,
    )

    config = DirectMeConfig(run_dir=str(mapping_run_dir))
    engine = OfflineMappingEngine(
        backend=backend,
        config=config,
    )

    chunk_size = max(1, int(args.perception_chunk_size))

    for chunk_id, start in enumerate(range(0, len(frames), chunk_size)):
        sub_frames = frames[start:start + chunk_size]

        print(
            f"[PERCEPTION] video={video_uid} "
            f"chunk={chunk_id} frames={start}:{start + len(sub_frames)}"
        )

        engine.process_chunk(sub_frames, chunk_id=chunk_id)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return load_graph(str(scene_graph_json), None), str(scene_graph_json)


def load_clip(model_name, device="cuda"):
    clip_model = CLIPModel.from_pretrained(
        model_name,
        local_files_only=True,
        use_safetensors=True,
    ).to(device).eval()

    clip_processor = CLIPProcessor.from_pretrained(
        model_name,
        local_files_only=True,
    )
    return clip_model, clip_processor

def collect_keyframe_paths(
    ctx,
    frames_root: str | None = None,
    *,
    positive_only: bool = False,
) -> list[str]:
    from directme.datasets.frame_paths import resolve_frame_path

    paths = []
    for it in ctx.items:
        if positive_only and getattr(it, "match_type", "matched") == "fallback":
            continue
        # Prefer the item's causal keyframe list (strict-causal retrieval);
        # fall back to the node's persisted diversity-selected keyframes.
        kf_sources = list(getattr(it, "keyframes", []) or []) or list(getattr(it.node, "keyframes", []) or [])
        for kf in kf_sources:
            if isinstance(kf, str):
                p = kf
            elif isinstance(kf, dict):
                p = kf.get("path") or kf.get("image_path") or kf.get("frame_path")
            else:
                p = getattr(kf, "path", None) or getattr(kf, "image_path", None)

            resolved = resolve_frame_path(p, frames_root=frames_root)
            if resolved:
                paths.append(resolved)

    # Deduplicate while preserving order
    seen = set()
    out = []
    for p in paths:
        if p not in seen:
            out.append(p)
            seen.add(p)
    return out


def _clip_encode_text(texts: list[str], clip_model, clip_processor, device: str) -> torch.Tensor:
    text_inputs = clip_processor(
        text=texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
    ).to(device)
    feats = clip_model.get_text_features(**text_inputs)
    if not torch.is_tensor(feats):
        feats = feats.pooler_output
    return feats / (feats.norm(dim=-1, keepdim=True) + 1e-6)


@torch.no_grad()
def clip_match_graph_labels(
    query: str,
    unique_labels: list[str],
    clip_model,
    clip_processor,
    device: str = "cuda",
    top_k: int = 3,
    min_sim: float = 0.80,
    label_feat_cache: dict[str, torch.Tensor] | None = None,
) -> list[str]:
    """Match a question against the graph's unique detector labels via CLIP text features."""
    if not unique_labels or clip_model is None or clip_processor is None:
        return []
    labels = [l for l in unique_labels if l and str(l).strip()]
    if not labels:
        return []

    q_feat = _clip_encode_text([query], clip_model, clip_processor, device)

    missing = [l for l in labels if label_feat_cache is None or l not in label_feat_cache]
    if missing:
        prompts = [f"a photo of a {l.lower()}" for l in missing]
        feats = _clip_encode_text(prompts, clip_model, clip_processor, device)
        if label_feat_cache is not None:
            for l, f in zip(missing, feats):
                label_feat_cache[l] = f.detach().cpu()
        else:
            local_map = {l: f for l, f in zip(missing, feats)}
            lbl_feats = torch.stack([local_map[l] for l in labels], dim=0).to(device)
            sims = (lbl_feats @ q_feat.T).squeeze(-1).tolist()
            if isinstance(sims, float):
                sims = [sims]
            ranked = sorted(zip(sims, labels), key=lambda x: x[0], reverse=True)
            return [l for s, l in ranked[:top_k] if s >= min_sim]

    lbl_feats = torch.stack([label_feat_cache[l] for l in labels], dim=0).to(device)
    sims = (lbl_feats @ q_feat.T).squeeze(-1).tolist()
    if isinstance(sims, float):
        sims = [sims]
    ranked = sorted(zip(sims, labels), key=lambda x: x[0], reverse=True)
    med = sorted(sims)[len(sims) // 2] if sims else 0.0
    return [l for s, l in ranked[:top_k] if s >= min_sim and (s - med) >= 0.05]


@torch.no_grad()
def clip_score_paths(
    question: str | list[str],
    keyframe_paths: list[str],
    clip_model,
    clip_processor,
    device: str = "cuda",
    batch_size: int = 32,
    image_feat_cache: dict[str, torch.Tensor] | None = None,
) -> tuple[list[str], list[float]]:
    """Return ``(valid_paths, clip_cosine_scores)`` in input order (batched + cached).

    ``question`` may be a list of query texts (e.g. the question plus one
    "a photo of <label>" per parsed object label); a frame is then scored by its
    best query, which keeps every option/label reachable instead of truncating
    one concatenated string at CLIP's 77-token limit.
    """
    if not keyframe_paths or clip_model is None or clip_processor is None:
        return [], []

    queries = [question] if isinstance(question, str) else [q for q in question if str(q).strip()]
    if not queries:
        return [], []
    text_feat = _clip_encode_text(queries, clip_model, clip_processor, device)

    valid_paths: list[str] = []
    cached_feats: dict[str, torch.Tensor] = {}
    to_encode_paths: list[str] = []
    to_encode_imgs: list[Image.Image] = []

    for p in keyframe_paths:
        if image_feat_cache is not None and p in image_feat_cache:
            valid_paths.append(p)
            cached_feats[p] = image_feat_cache[p]
            continue
        try:
            img = Image.open(p).convert("RGB")
            valid_paths.append(p)
            to_encode_paths.append(p)
            to_encode_imgs.append(img)
        except Exception:
            continue

    if not valid_paths:
        return [], []

    for start in range(0, len(to_encode_imgs), batch_size):
        batch_imgs = to_encode_imgs[start : start + batch_size]
        batch_paths = to_encode_paths[start : start + batch_size]
        image_inputs = clip_processor(images=batch_imgs, return_tensors="pt").to(device)
        feats = clip_model.get_image_features(**image_inputs)
        if not torch.is_tensor(feats):
            feats = feats.pooler_output
        feats = feats / (feats.norm(dim=-1, keepdim=True) + 1e-6)
        feats_cpu = feats.detach().cpu()
        for p, f in zip(batch_paths, feats_cpu):
            cached_feats[p] = f
            if image_feat_cache is not None:
                image_feat_cache[p] = f

    all_feats = torch.stack([cached_feats[p] for p in valid_paths], dim=0).to(device)
    scores = (all_feats @ text_feat.T).max(dim=1).values.squeeze(-1).tolist()
    if isinstance(scores, float):
        scores = [scores]
    return valid_paths, [float(s) for s in scores]


@torch.no_grad()
def clip_rerank_paths(
    question: str | list[str],
    keyframe_paths: list[str],
    clip_model,
    clip_processor,
    top_k: int = 8,
    device: str = "cuda",
    batch_size: int = 32,
    image_feat_cache: dict[str, torch.Tensor] | None = None,
) -> list[str]:
    """CLIP-score ``keyframe_paths`` against ``question``; return top-k paths."""
    if not keyframe_paths or top_k <= 0:
        return []
    valid_paths, scores = clip_score_paths(
        question=question,
        keyframe_paths=keyframe_paths,
        clip_model=clip_model,
        clip_processor=clip_processor,
        device=device,
        batch_size=batch_size,
        image_feat_cache=image_feat_cache,
    )
    if not valid_paths:
        return []
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    order = order[:top_k]
    return [valid_paths[i] for i in order]


@torch.no_grad()
def clip_rerank_keyframes(
    question: str,
    keyframe_paths: list[str],
    clip_model,
    clip_processor,
    top_k: int = 8,
    device: str = "cuda",
    image_feat_cache: dict[str, torch.Tensor] | None = None,
) -> list[Image.Image]:
    ranked = clip_rerank_paths(
        question=question,
        keyframe_paths=keyframe_paths,
        clip_model=clip_model,
        clip_processor=clip_processor,
        top_k=top_k,
        device=device,
        image_feat_cache=image_feat_cache,
    )
    images: list[Image.Image] = []
    for p in ranked:
        try:
            images.append(Image.open(p).convert("RGB"))
        except Exception:
            continue
    return images


def _sort_paths_chronologically(paths: list[str]) -> list[str]:
    """Sort frame paths by integer frame index (ascending) while deduplicating."""
    seen: set[str] = set()
    uniq: list[str] = []
    for p in paths:
        if p and p not in seen:
            seen.add(p)
            uniq.append(p)
    uniq.sort(key=lambda p: (_frame_index_from_path(p) if _frame_index_from_path(p) is not None else 10**9, p))
    return uniq


def _select_recent_anchor_paths(causal_frames: list[str], n_recent: int) -> list[str]:
    """Select ``t_q`` and a dense logarithmic tail immediately preceding ``t_q``."""
    if not causal_frames or n_recent <= 0:
        return []
    n = len(causal_frames)
    if n <= n_recent:
        return list(causal_frames)
    # Offsets from the end: 0 (t_q), 2, 5, 9, 15, 23, 35, 50 ...
    offsets = [0, 2, 5, 10, 18, 30, 45, 65]
    picked_idx: list[int] = []
    for off in offsets:
        idx = n - 1 - off
        if idx >= 0 and idx not in picked_idx:
            picked_idx.append(idx)
        if len(picked_idx) >= n_recent:
            break
    # Fill remaining from the very end if video is short
    for idx in range(n - 1, -1, -1):
        if len(picked_idx) >= n_recent:
            break
        if idx not in picked_idx:
            picked_idx.append(idx)
    return [causal_frames[i] for i in sorted(picked_idx)]


def _uniform_sample_inclusive(items: list, limit: int) -> list:
    """Uniformly sample up to ``limit`` items including both start and end."""
    n = len(items)
    if limit <= 0 or n <= limit:
        return list(items)
    if limit == 1:
        return [items[-1]]
    idxs = [int(round(i * (n - 1) / float(limit - 1))) for i in range(limit)]
    out = []
    seen = set()
    for idx in idxs:
        if idx not in seen:
            seen.add(idx)
            out.append(items[idx])
    return out

def _frame_index_from_path(path: str) -> int | None:
    """Extract the integer frame index from a ``frame_000123.png`` filename."""
    m = re.search(r"frame[_-]?(\d+)\.", os.path.basename(path))
    return int(m.group(1)) if m else None


def _uniform_sample(items: list, limit: int) -> list:
    """Keep at most ``limit`` items spread evenly over the list."""
    if limit <= 0 or len(items) <= limit:
        return list(items)
    step = len(items) / float(limit)
    return [items[int(i * step)] for i in range(limit)]


def qa_to_item(
    qa: QAItem,
    clip_model,
    clip_processor,
    clip_device,
    *,
    clip_top_k: int = 32,
    image_feat_cache: dict | None = None,
    label_feat_cache: dict | None = None,
):
    return {
        "qid": qa.qid,
        "q_id": qa.qid,
        "video_uid": qa.video_uid,
        "question": qa.question,
        "question_timestamps": qa.question_timestamp,
        "options": qa.options,
        "answer_label": qa.answer_label,
        "category": qa.category,
        "subcategory": qa.subcategory,
        "qtype": qa.qtype,

        "_clip_model": clip_model,
        "_clip_processor": clip_processor,
        "_clip_device": clip_device,
        "_clip_top_k": clip_top_k,
        "_clip_img_cache": image_feat_cache,
        "_clip_lbl_cache": label_feat_cache,
    }

def _is_reachability_question(question: str) -> bool:
    q = (question or "").lower()
    return bool(re.search(r"\b(reach|touch|grab|pick up|get .* now|within reach|arm'?s reach)\b", q))


def _is_distance_comparison_question(question: str) -> bool:
    q = (question or "").lower()
    return bool(re.search(r"\b(closer|farther|further|nearest|farthest|distance between)\b", q))


def _is_relative_position_question(question: str) -> bool:
    """Object-to-object relative position ("Where is X relative to the Y?")."""
    q = (question or "").lower()
    return bool(re.search(
        r"\b(relative to (the|my|a|an)|next to|beside|between the|left of|right of|in front of the|behind the)\b", q))


def _is_order_question(question: str) -> bool:
    """Ordering of past events/landmarks ("Which did I pass first?")."""
    q = (question or "").lower()
    return bool(re.search(
        r"\b(which .{0,40}(first|before|after)|did (i|you) (pass|see|walk|visit|reach) .{0,40}(first|before|after)|"
        r"what order|in what sequence|first .{0,30} then)\b", q))


# P7 event-time anchoring. Past-moment questions ("When I put down the level
# ruler, which direction was it relative to me?") ask about the scene at the
# event moment, but the prior renders bearings projected into the camera frame
# at t_q — which matches the answer key on only 19-25% of them (§8). The
# anchors below resolve the event moment from the graph itself, so the rendered
# numbers can be swapped (not decorated — same template, same length) to the
# observation nearest that moment.
_EVENT_CLAUSE_RE = re.compile(
    r"\b(?:when|while) i\b(?P<clause>[^?]*?)(?=,|$|\?)", re.IGNORECASE)
_INTERACTION_VERB_RE = re.compile(
    r"\b(?:put|placed?|set|dropp?ed|left|picked|took|grabbed|collected|sat|sit|used|"
    r"opened|closed|held|carried|wore|wearing)\b", re.IGNORECASE)
_PERCEPTION_VERB_RE = re.compile(
    r"\b(?:saw|seen|noticed|spotted|found|passed|walked|entered|reached|turned|stopped|stood)\b",
    re.IGNORECASE)
_LABEL_STOPWORDS = {
    "the", "a", "an", "my", "me", "i", "it", "its", "was", "were", "is", "are",
    "when", "while", "and", "or", "of", "to", "in", "on", "at", "for", "with",
    "down", "up", "first", "last", "there", "here", "that", "this",
}


def _label_words(label: str) -> list[str]:
    """Content words of a graph label ("spirit/level" -> ["spirit", "level"])."""
    words = re.split(r"[/\s_\-]+", str(label or "").lower())
    return [w for w in words if len(w) >= 4 and w not in _LABEL_STOPWORDS]


def _words_in_text(words: list[str], text: str) -> int:
    """How many of the label's content words appear in ``text`` (plural-tolerant)."""
    n = 0
    for w in words:
        if re.search(rf"\b{re.escape(w)}(?:s|es)?\b", text):
            n += 1
    return n


def _extract_event_anchor(
    question: str,
    place_tags: list[str],
) -> tuple[str, str, str] | None:
    """Parse a past-event question into an event anchor.

    Returns ``("place", tag, "mid")`` for "when I was in the kitchen"-style
    questions (resolved against the graph's own scene tags), or
    ``("object", label, mode)`` where mode is "interact" (handling verbs; the
    event is the closest camera approach) or "first" (perception verbs; the
    first sighting). ``None`` when no "when/while I ..." clause is present or
    nothing resolves.
    """
    q = str(question or "")
    m = _EVENT_CLAUSE_RE.search(q)
    if not m:
        return None
    clause = m.group("clause").lower()
    if not clause.strip():
        return None

    # Place anchor first: "when I was in/at the kitchen".
    for tag in place_tags:
        tag_words = [w for w in re.split(r"[/\s_\-]+", tag.lower()) if len(w) >= 4]
        if tag_words and _words_in_text(tag_words, clause) == len(tag_words):
            return ("place", tag, "mid")

    # Object anchor: the graph label whose words appear in the event clause
    # ("when I put down the spirit level"). Callers pass every causal label.
    return ("object", clause, "interact" if _INTERACTION_VERB_RE.search(clause)
            else ("first" if _PERCEPTION_VERB_RE.search(clause) else "interact"))


def _match_event_label(clause: str, labels: list[str]) -> str | None:
    """Pick the graph label best matching the event clause, if any."""
    candidates = []
    for lbl in labels:
        words = _label_words(lbl)
        if not words:
            continue
        hits = _words_in_text(words, clause)
        # every content word of the label must appear in the clause, so a
        # two-word label only matches when both words do (more specific wins)
        if hits == len(words):
            candidates.append((hits, -len(str(lbl)), lbl))
    if not candidates:
        return None
    return max(candidates)[2]


def _strip_reach_clause(nl: str) -> str:
    """Remove misleading '(within reach)' / '(out of reach)' suffixes from natural_language."""
    return re.sub(r"\s*\((?:within|out of) reach\)\s*", "", str(nl or "")).strip()


_BEARING_QUESTION = re.compile(
    r"\brelative to me\b|\bfrom me\b|\bwhich direction\b|\bin which direction\b|\bwhich side\b"
    r"|\bon my (?:left|right)\b|\bto my (?:left|right|front|back)\b|\bwhere am i\b|\bfacing\b"
    r"|\blooking at\b|\bbehind me\b|\bin front of me\b|\bwhere is my\b|\bwhere did i\b|\bwhere was i\b"
    r"|\bpassing\b|\bpassed by\b",
    re.IGNORECASE,
)


def _is_bearing_question(question: str) -> bool:
    """Egocentric bearing/direction question ("Where is X relative to me?").

    These are answered better from the prior-first spatial memory (the VLM's own
    left/right/front judgement from frames is unreliable), whereas reachability,
    distance-comparison and counting questions need the opposite, visual-first
    stance, so they are excluded here.
    """
    if _is_reachability_question(question) or _is_distance_comparison_question(question):
        return False
    if re.search(r"\bhow many\b|\bcount\b", (question or "").lower()):
        return False
    return bool(_BEARING_QUESTION.search(question or ""))


def _is_past_event_question(question: str) -> bool:
    """A question about a past moment ("Where was X when I ...?"), not the current state.

    The t_q-projected bearing matches the answer key on only 19-25% of these
    questions versus 40% for current-state ones, so the prior for them should
    carry observation-time bearings (see retrieve_spatial_context's history).
    """
    q = f" {str(question).lower()} "
    patterns = (
        " when i ", " while i ", " after i ", " before i ", " did i ", " was i ", " were i ",
        " last time", " earlier", " previously", " went ", " turned ", " came back", " returned",
        " did you ", " were you ", " when you ", " while you ",
    )
    return any(p in q for p in patterns)


def build_directme_prior_text(
    spatial_items: list[dict],
    max_items: int = 12,
    *,
    enhanced: bool = False,
    clean_prior: bool = False,
    question: str = "",
    wants_count: bool = False,
    ego_summary: str = "",
    temporal_history: bool = False,
    object_relations: bool = False,
    discovery_order: bool = False,
    node_ids: bool = False,
    query_time_s: float | None = None,
) -> str:
    def observation_age(item):
        last = item.get("last_seen_s")
        if query_time_s is None or last is None or last > query_time_s:
            return ""
        return f", last observed at {last:g}s, last seen {query_time_s - last:g}s before the question"

    def _relations_section() -> str | None:
        """P4: object-to-object distances from the graph's co-observation edges."""
        if not object_relations or wants_count:
            return None
        if not (_is_relative_position_question(question) or _is_distance_comparison_question(question)):
            return None
        rels = None
        for it in spatial_items:
            rels = it.get("graph_relations")
            if rels:
                break
        if not rels:
            return None
        lines = [f"{i}. {a} — {b}: ~{d:.1f} m apart" for i, (a, b, d) in enumerate(rels[:6], 1)]
        return ("Relations between the matched objects, from scene-graph edges measured where the "
                "objects were observed together (verify in the frames):\n" + "\n".join(lines))

    def _order_section() -> str | None:
        """P5: when each matched landmark class was first seen, as an order line."""
        if not discovery_order:
            return None
        if not _is_order_question(question):
            return None
        first: dict[str, float] = {}
        for it in spatial_items:
            if it.get("match_type") == "fallback" or it.get("first_seen_s") is None:
                continue
            lbl = str(it.get("label") or "object")
            t = float(it["first_seen_s"])
            if lbl not in first or t < first[lbl]:
                first[lbl] = t
        if len(first) < 2:
            return None
        ordered = sorted(first.items(), key=lambda kv: kv[1])[:8]
        chain = " -> ".join(f"{lbl} ({t:.0f}s)" for lbl, t in ordered)
        return ("Discovery order of the matched landmarks up to the question time (when each was "
                "first seen; distances between them may have changed since):\n" + chain)

    def _history_section() -> str | None:
        """P0: observation-time bearings for past-moment questions."""
        if not (temporal_history and _is_past_event_question(question)):
            return None
        items = [it for it in spatial_items if it.get("match_type") != "fallback"] or list(spatial_items)
        hist_lines = []
        seen_labels: set[str] = set()
        for it in items:
            lbl = str(it.get("label") or "object")
            if lbl in seen_labels:
                continue
            h = it.get("label_history") or []
            if h:
                seen_labels.add(lbl)
                chain = " -> ".join(f"{t}s {rel} (~{d}m)" for t, rel, d in h)
                hist_lines.append(f"{len(hist_lines) + 1}. {lbl}: {chain}")
            if len(hist_lines) >= 6:
                break
        if not hist_lines:
            return None
        return ("Position history of matched objects at their observation times "
                "(for questions about a past moment, use the entry closest to that "
                "moment, not the current position):\n" + "\n".join(hist_lines))

    sections: list[str] = []
    if (enhanced or clean_prior) and ego_summary:
        sections.append(ego_summary)

    # P7: when the items were re-anchored to the event moment, the headers that
    # say "at t_q" would be lying about the numbers below them.
    anchor_t = next((it.get("anchor_t_s") for it in spatial_items if it.get("anchor_t_s") is not None), None)
    moment_txt = f"the remembered moment (~{float(anchor_t):.0f}s)" if anchor_t is not None else "t_q"

    if clean_prior:
        # v0.8b precision-gated spatial memory:
        #   - Never emit misleading "reachable=True / (within reach)" from a 10m radius
        #   - Never bias two-object distance comparisons with one-sided detections
        #   - Never flood counting questions with fragmented track IDs
        #   - Preserve natural-language egocentric bearings & nearby orientation
        #     landmarks (which drove +14pp on Position & Orientation)
        pos = [it for it in spatial_items if it.get("match_type") != "fallback"]
        is_reach = _is_reachability_question(question)
        is_comp = _is_distance_comparison_question(question)

        # Keep reliable multi-frame detections first, without overly strict cutoff
        reliable_pos = [
            it for it in pos
            if int(it.get("obs_count") or 0) >= 2 and float(it.get("reliability") or 0.0) >= 0.45
        ]
        if not reliable_pos:
            reliable_pos = [it for it in pos if float(it.get("reliability") or 0.0) >= 0.40][:10]

        if wants_count:
            if reliable_pos:
                by_lbl: dict[str, list[tuple[float, float]]] = {}
                for it in reliable_pos[:12]:
                    lbl = str(it.get("label") or "object")
                    t0 = float(it.get("first_seen_s") or 0.0)
                    t1 = float(it.get("last_seen_s") or t0)
                    by_lbl.setdefault(lbl, []).append((t0, t1))
                hints = []
                for lbl, spans in list(by_lbl.items())[:4]:
                    spans.sort()
                    span_txt = ", ".join(f"{a:.0f}-{b:.0f}s" for a, b in spans[:5])
                    hints.append(f"{lbl} seen around [{span_txt}]")
                sections.append(
                    "Detected appearance windows (verify true distinct count directly in the frames): "
                    + "; ".join(hints) + "."
                )
        elif is_comp:
            # Only show distances if >= 2 distinct object labels were matched;
            # otherwise a one-sided detection systematically biases the VLM.
            uniq_lbls = {str(it.get("label") or "").lower() for it in reliable_pos}
            if len(uniq_lbls) >= 2:
                best_per_lbl: dict[str, dict] = {}
                for it in reliable_pos:
                    lk = str(it.get("label") or "").lower()
                    if lk not in best_per_lbl:
                        best_per_lbl[lk] = it
                lines = [f"Egocentric positions of matched objects at {moment_txt} (verify relative distances in the frames):"]
                for i, it in enumerate(list(best_per_lbl.values())[:6], 1):
                    seen_txt = ""
                    if it.get("first_seen_s") is not None and it.get("last_seen_s") is not None:
                        seen_txt = f", seen {it['first_seen_s']:.0f}-{it['last_seen_s']:.0f}s"
                    nl = _strip_reach_clause(it.get("natural_language", ""))
                    lines.append(
                        f"{i}. {it.get('label')}: {nl} (relation={it.get('relation')}, "
                        f"approx_dist~{it.get('distance_m'):.1f}m{seen_txt})"
                    )
                sections.append("\n".join(lines))
        elif reliable_pos:
            ordered_pos = reliable_pos
            if anchor_t is not None:
                header = f"Egocentric spatial memory relative to your camera at {moment_txt}:"
            else:
                header = "Egocentric spatial memory relative to current camera orientation at t_q:"
            if node_ids:
                # P6: node ids are assigned in first-detection order (verified
                # 100% concordant with first-seen times), so listing the items
                # sorted by id makes discovery order readable to any question
                # that needs it — without a lexical gate.
                ordered_pos = sorted(reliable_pos, key=lambda it: float(it.get("first_seen_s") or 1e18))
                header += (" Items are listed in first-seen order; entity ids increase with first "
                           "detection time (a lower id = seen earlier).")
            lines = [header]
            for i, it in enumerate(ordered_pos[:12], 1):
                color = it.get("color")
                color_txt = f" [{color}]" if color and color != "unknown" else ""
                seen_txt = ""
                if it.get("first_seen_s") is not None and it.get("last_seen_s") is not None:
                    seen_txt = f", seen {it['first_seen_s']:.0f}-{it['last_seen_s']:.0f}s ({it.get('obs_count', 1)} obs)"
                seen_txt += observation_age(it)
                nl = _strip_reach_clause(it.get("natural_language", ""))
                reach_note = " — judge arm's-reach directly from the final visual frames" if is_reach else ""
                id_txt = ""
                if node_ids and it.get("node_id"):
                    t0 = it.get("first_seen_s")
                    id_txt = f"[{it['node_id']}" + (f" @{t0:.0f}s" if t0 is not None else "") + "] "
                lines.append(
                    f"{i}. {id_txt}{it.get('label')}{color_txt}: {nl} (relation={it.get('relation')}{seen_txt}){reach_note}"
                )
            sections.append("\n".join(lines))
            rels = _relations_section()
            if rels:
                sections.append(rels)
            order = _order_section()
            if order:
                sections.append(order)
            hist = _history_section()
            if hist:
                sections.append(hist)
        else:
            # No direct object match: keep up to 4 persistent nearby landmarks
            # for camera-orientation context (without misleading within-reach flags).
            nearby = [
                it for it in spatial_items
                if float(it.get("distance_m") or 999.0) <= 5.5 and int(it.get("obs_count") or 0) >= 2
            ][:4]
            if nearby:
                lines = ["Nearby persistent landmarks for current camera orientation at t_q:"]
                for i, it in enumerate(nearby, 1):
                    nl = _strip_reach_clause(it.get("natural_language", ""))
                    lines.append(
                        f"{i}. {it.get('label')}: {nl} "
                        f"(seen {it.get('first_seen_s', 0):.0f}-{it.get('last_seen_s', 0):.0f}s)"
                    )
                sections.append("\n".join(lines))

        return "\n".join(sections) if sections else ""

    if enhanced:
        pos = [it for it in spatial_items if it.get("match_type") != "fallback"]
        if pos:
            if wants_count:
                # Prefer persistent multi-observation tracks first so noisy
                # 1-frame fragments do not overwhelm the prompt on count Qs.
                persistent = [it for it in pos if int(it.get("obs_count") or 0) >= 2]
                ordered = persistent + [it for it in pos if int(it.get("obs_count") or 0) < 2]
                cap = min(max_items, 12)
                sections.append(
                    f"Matched candidate tracks: {len(pos)} total ({len(persistent)} multi-frame tracks). "
                    "Note: automatic tracking may split one physical object across multiple tracks or miss "
                    "occluded instances; verify the true distinct count visually in the chronological frames."
                )
            else:
                ordered = pos
                cap = min(max_items, 16)
                if node_ids:
                    # P6: first-seen ordering with entity ids (see clean branch).
                    ordered = sorted(pos, key=lambda it: float(it.get("first_seen_s") or 1e18))
            lines = []
            if node_ids and not wants_count:
                lines.append("(items in first-seen order; entity ids increase with first detection time)")
            for i, it in enumerate(ordered[:cap], 1):
                color = it.get("color")
                color_txt = f", color={color}" if color and color != "unknown" else ""
                rel = it.get("reliability")
                rel_txt = f", rel={rel:.2f}" if isinstance(rel, float) else ""
                seen_txt = ""
                if it.get("first_seen_s") is not None and it.get("last_seen_s") is not None:
                    seen_txt = f", seen={it['first_seen_s']:.0f}-{it['last_seen_s']:.0f}s ({it.get('obs_count', 1)} obs)"
                tag = ""
                if it.get("match_type") == "option_match":
                    tag = " [option match]"
                elif it.get("match_type") == "semantic_match":
                    tag = " [semantic match]"
                id_txt = ""
                if node_ids and it.get("node_id"):
                    t0 = it.get("first_seen_s")
                    id_txt = f"node={it['node_id']}" + (f" (first @{t0:.0f}s), " if t0 is not None else ", ")
                lines.append(
                    f"{i}. {id_txt}object={it.get('label')}{color_txt}, "
                    f"relation={it.get('relation')}, "
                    f"distance={it.get('distance_m'):.2f}m, "
                    f"reachable={it.get('reachable')}"
                    f"{seen_txt}{observation_age(it)}{rel_txt}{tag}, "
                    f"description={it.get('natural_language')}"
                )
            sections.append("\n".join(lines))
        else:
            # No positive object match: keep only a compact nearby-landmark
            # summary rather than 32 distracting weak-match lines.
            nearby = [
                it for it in spatial_items
                if float(it.get("distance_m") or 999.0) <= 5.0 and int(it.get("obs_count") or 0) >= 2
            ][:4]
            if nearby:
                lines = ["No direct target object match in the graph. Nearby persistent landmarks for orientation context:"]
                for i, it in enumerate(nearby, 1):
                    lines.append(
                        f"{i}. {it.get('label')}: {it.get('natural_language')} "
                        f"(seen {it.get('first_seen_s', 0):.0f}-{it.get('last_seen_s', 0):.0f}s)"
                    )
                sections.append("\n".join(lines))
            elif not sections:
                sections.append("No direct target object match in the scene graph; rely on the chronological video frames.")
        rels = _relations_section()
        if rels:
            sections.append(rels)
        order = _order_section()
        if order:
            sections.append(order)
        hist = _history_section()
        if hist:
            sections.append(hist)
        return "\n".join(sections)

    if not spatial_items:
        return "No relevant DirectMe spatial memory was retrieved."

    lines = []
    for i, it in enumerate(spatial_items[:max_items], 1):
        color = it.get("color")
        color_txt = f", color={color}" if color and color != "unknown" else ""
        rel = it.get("reliability")
        rel_txt = f", reliability={rel:.2f}" if isinstance(rel, float) else ""
        weak_txt = " [weak match]" if it.get("match_type") == "fallback" else ""
        lines.append(
            f"{i}. object={it.get('label')}{color_txt}, "
            f"relation={it.get('relation')}, "
            f"distance={it.get('distance_m'):.2f}m, "
            f"reachable={it.get('reachable')}"
            f"{rel_txt}{weak_txt}, "
            f"description={it.get('natural_language')}"
        )

    return "\n".join(lines)

# ---------------------------------------------------------------------------
# QA JSON loading (UCS-Bench format)
# ---------------------------------------------------------------------------
def _load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))

def load_qa(qa_json: str | Path) -> list[dict[str, Any]]:
    """Load a UCS-Bench format QA file and return the raw list of entries.

    Required fields: question, question_timestamps, options, answer_label
    Optional fields: question_chinese, answer, answer_chinese, evidence, ...
    """
    items = _load_json(qa_json)
    if not isinstance(items, list):
        raise ValueError(f"{qa_json} should be a list, got {type(items)}")
    print(f"[qa]    loaded {qa_json}  {len(items)} QA items")
    return items

# ---------------------------------------------------------------------------
# Scene graph loading
# ---------------------------------------------------------------------------

def load_graph(graph_json: str | None, pipeline_summary: str | None):
    """Load a SceneGraph from a JSON file. Prefer graph_json; otherwise locate it via the summary."""
    from directme.mapping.scene_graph import SceneGraph

    def _from_path(p: Path):
        if not p.exists():
            raise FileNotFoundError(p)
        graph = SceneGraph.load_json(p)
        print(f"[graph] loaded {p}  nodes={len(graph.nodes)}  edges={len(graph.edges)}")
        return graph

    if graph_json:
        return _from_path(Path(graph_json))

    if pipeline_summary:
        summary = _load_json(pipeline_summary)
        run_dir = Path(summary.get("mapping", {}).get("run_dir", ""))
        for name in ("scene_graph.json", "graph.json"):
            for base in (run_dir, Path(pipeline_summary).parent):
                p = base / name
                if p.exists():
                    return _from_path(p)

    for p in (
        Path("directme_mapping_run/scene_graph.json"),
        Path("runs/default/scene_graph.json"),
        Path("scene_graph.json"),
    ):
        if p.exists():
            print(f"[graph] using default path {p}")
            return _from_path(p)

    raise FileNotFoundError(
        "Scene graph JSON not found; specify it via --graph-json or --pipeline-summary."
    )


# ---------------------------------------------------------------------------
# Per-question evidence preparation
#
# The stages below are shared by run_query (internal evaluator) and by
# examples/evaluate_ucsbench_vlm.py (public entrypoint), so the two always
# retrieve, select frames and build the prompt the same way.
# ---------------------------------------------------------------------------

def causal_video_frames(frames_root, video_uid, ts_s: float, input_fps: float = 1.0) -> list[str]:
    """Frame paths of one video from its start up to and including the question time."""
    from directme.datasets.frame_paths import iter_video_frames

    if not frames_root or not video_uid:
        return []
    fps = max(float(input_fps), 1e-6)
    return [
        p for p in iter_video_frames(frames_root, str(video_uid))
        if (idx := _frame_index_from_path(p)) is not None and idx / fps <= ts_s
    ]


def has_positive_match(ctx) -> bool:
    """Whether at least one retrieved node matched the question (not a fallback node)."""
    return any(getattr(it, "match_type", "matched") != "fallback" for it in ctx.items)


def retrieve_spatial_context(
    graph,
    question: str,
    options_plain: str,
    ts_s: float,
    current_pose,
    *,
    lang: str = "en",
    top_k: int = 32,
    reachable_radius_m: float = 10.0,
    strict_causal: bool = True,
    soft_scoring: bool = True,
    enhanced_retrieval: bool = False,
    semantic_label_sim: float = 0.85,
    clip_model=None,
    clip_processor=None,
    clip_device: str = "cuda",
    label_feat_cache: dict | None = None,
    temporal_history: bool = False,
    object_relations: bool = False,
    event_time_anchor: bool = False,
):
    """Retrieve the subgraph for one question and render it as egocentric items.

    Returns ``(ctx, spatial_items)``: the retrieved context and the per-node
    display fields the prior text is built from. Under ``enhanced_retrieval``
    node matching is vocabulary- and option-aware, and a CLIP text-to-label
    fallback runs when lexical matching still finds no positive node.
    """
    from directme.retrieval.retriever import GraphRetriever

    retriever = GraphRetriever(
        graph,
        reachable_radius_m=reachable_radius_m,
        strict_causal=strict_causal,
        soft_scoring=soft_scoring,
        vocab_match=enhanced_retrieval,
    )
    ctx = retriever.retrieve(
        question, current_pose,
        top_k=top_k,
        language=lang,
        as_of_timestamp=ts_s,                # use only observations before ts_s
        options_text=options_plain if enhanced_retrieval else None,
    )

    if enhanced_retrieval and not has_positive_match(ctx) and clip_model is not None and semantic_label_sim > 0:
        causal_labels = sorted({
            n.semantic_label for n in graph.nodes.values()
            if n.semantic_label and (
                not strict_causal
                or (n.first_seen is not None and float(n.first_seen) <= ts_s)
            )
        })
        sem_hits = clip_match_graph_labels(
            query=question,
            unique_labels=causal_labels,
            clip_model=clip_model,
            clip_processor=clip_processor,
            device=clip_device,
            top_k=3,
            min_sim=semantic_label_sim,
            label_feat_cache=label_feat_cache,
        )
        if sem_hits:
            ctx = retriever.retrieve(
                question, current_pose,
                top_k=top_k,
                language=lang,
                as_of_timestamp=ts_s,
                options_text=options_plain,
                semantic_labels=sem_hits,
            )

    # render_egocentric is already called internally by GraphRetriever.
    # relation   = classify_egocentric_relation(T_cam_from_world @ p_world)
    # distance_m = ||p_cam||₂ (rigid transforms preserve Euclidean distance)
    # reachable  = distance_m ≤ reachable_radius_m
    spatial_items = []
    for it in ctx.items:
        causal_obs = [
            o for o in it.node.observations
            if (not strict_causal) or float(o.timestamp) <= ts_s
        ]
        obs_ts = [float(o.timestamp) for o in causal_obs]
        # Use the very same query-time anchor that was projected for this item.
        world_point = current_pose.transform_points(it.egocentric["p_cam"])
        spatial_items.append(
            {
                "node_id":          it.node.node_id,
                "label":            it.node.semantic_label,
                "color":            it.node.attributes.get("color"),
                "p_world":          [round(v, 3) for v in world_point.tolist()],
                "relation":         it.egocentric["relation"],
                "distance_m":       it.egocentric["distance_m"],
                "reachable":        it.egocentric["reachable"],
                "natural_language": it.egocentric["natural_language"],
                "match_type":       it.match_type,
                "reliability":      it.reliability.get("reliability") if it.reliability else None,
                "obs_count":        len(causal_obs),
                "first_seen_s":     round(min(obs_ts), 1) if obs_ts else None,
                "last_seen_s":      round(max(obs_ts), 1) if obs_ts else None,
                # Under strict causality never fall back to the node's
                # full-history keyframes: they can postdate t_q.
                "keyframes":        it.keyframes or ([] if strict_causal else it.node.keyframes),
            }
        )

    # P7 event-time anchoring: for past-event questions whose event moment the
    # graph itself can pin down (a visited place, or an object's own
    # observations), swap each item's t_q-projected bearing/distance for the
    # one measured at the observation nearest that moment. Same template, same
    # fields — only the numbers change; added temporal text was repeatedly
    # null-to-negative (P0/P5/P6, NOTES §12/§13).
    if event_time_anchor and question:
        place_tags: list[str] = []
        for rec in ctx.place_visit_timeline:
            tag = str(rec.get("scene_tag") or "").strip()
            if tag and tag.lower() != "unknown" and tag not in place_tags:
                place_tags.append(tag)
        anchor = _extract_event_anchor(question, place_tags)
        event_anchor_t: float | None = None
        if anchor:
            kind, value, mode = anchor
            if kind == "place":
                # contiguous runs of the tag, clipped causally; the last run
                # before t_q is the visit the question is about
                rows = sorted(
                    (float(r.get("timestamp", 0.0)), str(r.get("scene_tag") or "").strip().lower())
                    for r in ctx.place_visit_timeline
                    if float(r.get("timestamp", 0.0)) <= ts_s
                )
                runs, cur = [], []
                for t, tag in rows:
                    if tag == value.lower():
                        cur.append(t)
                    elif cur:
                        runs.append(cur)
                        cur = []
                if cur:
                    runs.append(cur)
                if runs:
                    run = runs[-1]
                    event_anchor_t = 0.5 * (run[0] + run[-1])
            else:
                causal_labels = sorted({
                    n.semantic_label for n in graph.nodes.values()
                    if n.semantic_label and (
                        not strict_causal
                        or (n.first_seen is not None and float(n.first_seen) <= ts_s)
                    )
                })
                lbl = _match_event_label(value, causal_labels)
                if lbl is None and mode == "interact" and has_positive_match(ctx):
                    # v20 names objects loosely ("spirit level" vs the graph's
                    # "Tape Measure/Ruler"), so lexical anchoring misses most
                    # targets. Retrieval already resolved the target through
                    # option- and CLIP-matching — borrow its best positive
                    # label; the anchor only needs to supply the *when*.
                    # Interaction verbs only: "when I put down / was stirring
                    # the X" ties the event to X's handling time, while a
                    # perception verb ("when I walked out of the room") names
                    # no object — the retrieved label would be a guess.
                    for it in ctx.items:
                        if it.match_type != "fallback" and it.node.semantic_label:
                            lbl = str(it.node.semantic_label)
                            break
                if lbl:
                    obs_pts: list[tuple[float, float]] = []
                    for n in graph.nodes.values():
                        if n.semantic_label != lbl:
                            continue
                        for o in n.observations:
                            t_o = float(o.timestamp)
                            if strict_causal and t_o > ts_s:
                                continue
                            pc = getattr(o, "p_cam", None)
                            if pc is not None:
                                obs_pts.append((t_o, (pc[0] ** 2 + pc[1] ** 2 + pc[2] ** 2) ** 0.5))
                    if obs_pts:
                        if mode == "first":
                            event_anchor_t = min(t for t, _ in obs_pts)
                        else:  # interact: handling moment = closest camera approach
                            event_anchor_t = min(obs_pts, key=lambda p: p[1])[0]
        if event_anchor_t is not None:
            from directme.retrieval.egocentric import compute_ego_relation

            node_by_id = {it.node.node_id: it.node for it in ctx.items}
            for s in spatial_items:
                node = node_by_id.get(s.get("node_id"))
                best = None
                if node is not None:
                    for o in node.observations:
                        t_o = float(o.timestamp)
                        if strict_causal and t_o > ts_s:
                            continue
                        pc = getattr(o, "p_cam", None)
                        if pc is None:
                            continue
                        if best is None or abs(t_o - event_anchor_t) < abs(best[0] - event_anchor_t):
                            best = (t_o, pc)
                if best is not None:
                    ego = compute_ego_relation(
                        best[1], reachable_radius_m=reachable_radius_m, language=lang)
                    s["relation"] = ego.relation
                    s["distance_m"] = ego.distance_m
                    s["reachable"] = ego.reachable
                    s["natural_language"] = ego.natural_language
                s["anchor_t_s"] = round(event_anchor_t, 1)

    # P0 temporal history: the class's bearing at up to 4 of its observation
    # times, aggregated over every retrieved track of that label (tracking
    # fragments one physical object into many 1-observation nodes, so a
    # per-node history would almost never have two points). Bearings come from
    # the per-observation p_cam, which is stored in that observation's own
    # camera frame. The t_q-projected bearing matches the answer key on only
    # 19-25% of past-moment questions (40% for current-state ones), so those
    # questions need the observation-time bearings instead.
    if temporal_history:
        from directme.retrieval.egocentric import classify_egocentric_relation

        by_label: dict[str, list[tuple[float, Any]]] = {}
        for it in ctx.items:
            lbl = str(it.node.semantic_label or "object")
            for o in it.node.observations:
                if (not strict_causal) or float(o.timestamp) <= ts_s:
                    pc = getattr(o, "p_cam", None)
                    if pc:
                        by_label.setdefault(lbl, []).append((float(o.timestamp), pc))
        for lbl, pts in by_label.items():
            pts.sort(key=lambda x: x[0])
            if len(pts) < 2:
                continue
            idxs = sorted({round(j * (len(pts) - 1) / 3) for j in range(4)})
            picks: list[tuple[float, str, float]] = []
            for i in idxs:
                t, pc = pts[i]
                if picks and t - picks[-1][0] < 5.0:   # merge near-duplicate times
                    continue
                dist = (pc[0] ** 2 + pc[1] ** 2 + pc[2] ** 2) ** 0.5
                picks.append((t, classify_egocentric_relation(pc), dist))
            if len(picks) >= 2:
                hist = [(round(t), rel, round(d, 1)) for t, rel, d in picks[:4]]
                for s in spatial_items:
                    if str(s.get("label") or "object") == lbl:
                        s["label_history"] = hist

    # P4 object relations: the graph's `near` edges were measured where both
    # endpoints were observed together (same chunk anchor), so their distances
    # are directly comparable — unlike distances between nodes anchored in
    # different chunks. Restrict to labels of the (causal) retrieved items.
    if object_relations and ctx.items:
        id2label = {it.node.node_id: str(it.node.semantic_label or "object") for it in ctx.items}
        pair_best: dict[tuple[str, str], float] = {}
        for e in graph.edges:
            if e.get("relation") != "near":
                continue
            a = id2label.get(e.get("source"))
            b = id2label.get(e.get("target"))
            if not a or not b or a == b:
                continue
            key = tuple(sorted((a, b)))
            d = float(e.get("distance_m") or 0.0)
            if key not in pair_best or d < pair_best[key]:
                pair_best[key] = d
        if pair_best:
            graph_relations = [
                (a, b, round(d, 2))
                for (a, b), d in sorted(pair_best.items(), key=lambda kv: kv[1])[:6]
            ]
            for s in spatial_items:
                s["graph_relations"] = graph_relations
    return ctx, spatial_items


def empty_spatial_context(
    graph,
    question: str,
    intent,
    current_pose,
    ts_s: float,
    *,
    strict_causal: bool = True,
):
    """No object retrieval: ``(ctx, [])`` holding only the causal ego/place timelines.

    The counting bypass (``count_retrieval_bypass``) answers a counting question
    from the chronological frames. The prior therefore keeps the ego trajectory
    summary and has no object lines, and the frame budget has no graph
    keyframes — ``select_hybrid_frames`` fills it with CLIP-reranked causal
    frames, as it already does for a zero-retrieval question.
    """
    from directme.retrieval.retriever import GraphRetriever

    retriever = GraphRetriever(graph, strict_causal=strict_causal)
    return retriever.empty_context(question, current_pose, intent, as_of_timestamp=ts_s), []


def build_question_prior(
    question: str,
    spatial_items: list[dict[str, Any]],
    ctx,
    *,
    wants_count: bool = False,
    enhanced_retrieval: bool = False,
    clean_prior: bool = False,
    typed_prior: bool = False,
    temporal_history: bool = False,
    object_relations: bool = False,
    discovery_order: bool = False,
    node_ids: bool = False,
    query_time_s: float | None = None,
) -> tuple[str, bool]:
    """Prior text for the MC prompt, and whether the bearing-question exception applied."""
    from directme.retrieval.retriever import summarize_ego_trajectory

    ego_summary = (
        summarize_ego_trajectory(ctx.ego_pose_timeline, ctx.place_visit_timeline)
        if enhanced_retrieval
        else ""
    )
    # Bearing questions keep the v0.7 prior + prior-first template under
    # --clean_prior; every other question type gets the v0.8 treatment.
    bearing_first = typed_prior and clean_prior and _is_bearing_question(question) and not wants_count
    use_time = query_time_s is not None and not wants_count and (
        _is_bearing_question(question) or _is_relative_position_question(question)
        or bool(re.search(r"\b(where|direction|relative|location|find|left|right)\b|哪里|在哪|方位|方向", question, re.I))
    )
    prior_text = build_directme_prior_text(
        spatial_items,
        query_time_s=query_time_s if use_time else None,
        max_items=32,
        enhanced=enhanced_retrieval,
        clean_prior=clean_prior and not bearing_first,
        question=question,
        wants_count=wants_count,
        ego_summary=ego_summary,
        temporal_history=temporal_history,
        object_relations=object_relations,
        discovery_order=discovery_order,
        node_ids=node_ids,
    )
    if use_time and prior_text.strip():
        prior_text = (
            f"Current time (question): {query_time_s:g}s. Observation intervals do not imply continuous visibility. "
            "Use the final viewpoint at question time for current directions, the requested moment for past events, "
            "and the named reference object for object-relative directions. "
            "Do not copy an earlier image direction into the final view.\n" + prior_text
        )
    return prior_text, bearing_first


def clip_query_text(question: str, options: dict[str, str]) -> str:
    """Text the frames are CLIP-reranked against: the question plus its options."""
    return question + "\n" + "\n".join(f"{k}. {v}" for k, v in sorted(options.items()))


def clip_label_query_texts(
    question: str,
    labels: list[str] | None,
    intent_labels: list[str] | None = None,
    max_labels: int = 8,
) -> list[str]:
    """Multi-query CLIP text: the question plus one short "a photo of <label>" per label.

    The concatenated question + options routinely exceeds CLIP's 77-token text
    limit (48.3% of UCS-Bench v20), silently dropping the trailing options; the
    parsed question labels and the option-matched graph labels name the same
    objects in a few tokens each. Frames are scored by their best query.
    """
    seen: dict[str, None] = {}
    for label in list(intent_labels or []) + list(labels or []):
        if label and str(label).strip():
            seen.setdefault(str(label).strip(), None)
    out = [question] + [f"a photo of {label.lower()}" for label in list(seen)[:max_labels]]
    return out


def select_hybrid_frames(
    ctx,
    clip_query: str | list[str],
    *,
    budget: int,
    causal_frames: list[str],
    temporal_backbone_ratio: float,
    frames_root: str | None = None,
    clip_model=None,
    clip_processor=None,
    clip_device: str = "cuda",
    image_feat_cache: dict | None = None,
) -> tuple[list[str], int, int]:
    """v0.7 hybrid strictly-causal frame assembly.

    A. Recent / current-moment anchor frames up to t_q
    B. Uniform temporal backbone over [0, t_q]
    C. Positively-matched graph keyframes, CLIP-reranked
    D. Any remaining slots filled with CLIP-reranked causal frames
    Returns ``(paths in chronological order, n_graph_keyframes, n_fallback_keyframes)``.
    """
    picked: list[str] = []
    picked_set: set[str] = set()

    def _add_paths(ps: list[str]) -> int:
        added = 0
        for p in ps:
            if p and p not in picked_set and len(picked) < budget:
                picked.append(p)
                picked_set.add(p)
                added += 1
        return added

    # A. Recent / current-time anchor frames (always includes t_q)
    n_recent = min(8, max(3, budget // 8))
    _add_paths(_select_recent_anchor_paths(causal_frames, n_recent))

    # B. Uniform temporal backbone across [0, t_q]
    n_backbone = min(
        budget - len(picked),
        max(0, int(round(budget * float(temporal_backbone_ratio)))),
    )
    _add_paths(_uniform_sample_inclusive(causal_frames, n_backbone))

    # C. Positively-matched graph keyframes (CLIP-reranked). Restricted to the
    # causal frame set: a node whose stored observation window holds nothing at
    # or before t_q falls back to its full-history keyframes, which would leak
    # post-question frames (714 items on 348 of the 8,114 v20 questions).
    remaining = budget - len(picked)
    n_graph_keyframes = 0
    causal_set = set(causal_frames)
    pos_graph_paths = [
        p for p in collect_keyframe_paths(ctx, frames_root=frames_root, positive_only=True)
        if p not in picked_set and p in causal_set
    ]
    if remaining > 0 and pos_graph_paths:
        ranked_graph = clip_rerank_paths(
            question=clip_query,
            keyframe_paths=pos_graph_paths,
            clip_model=clip_model,
            clip_processor=clip_processor,
            top_k=remaining,
            device=clip_device,
            image_feat_cache=image_feat_cache,
        )
        n_graph_keyframes = _add_paths(ranked_graph)

    # D. Fill any remaining slots (incl. zero-retrieval cases) from
    # CLIP-reranked original causal frames.
    remaining = budget - len(picked)
    if remaining > 0 and causal_frames:
        pool = [p for p in _uniform_sample_inclusive(causal_frames, 256) if p not in picked_set]
        if pool:
            ranked_orig = clip_rerank_paths(
                question=clip_query,
                keyframe_paths=pool,
                clip_model=clip_model,
                clip_processor=clip_processor,
                top_k=remaining,
                device=clip_device,
                image_feat_cache=image_feat_cache,
            )
            _add_paths(ranked_orig)

    # E. Strict chronological ordering
    return _sort_paths_chronologically(picked), n_graph_keyframes, len(picked) - n_graph_keyframes


def select_graph_keyframes(
    ctx,
    clip_query: str | list[str],
    *,
    frames_root: str | None,
    video_uid: str | None,
    ts_s: float,
    input_fps: float = 1.0,
    clip_top_k: int = 32,
    min_keyframes: int = 8,
    clip_model=None,
    clip_processor=None,
    clip_device: str = "cuda",
    image_feat_cache: dict | None = None,
) -> tuple[list[str], int, int]:
    """v0.6 selection: CLIP-reranked graph keyframes.

    When fewer than ``min_keyframes`` survive, they are topped up with
    CLIP-selected original frames from before the question time so the VLM
    always has visual evidence. Returns ``(paths, n_graph_keyframes, n_fallback_keyframes)``.
    """
    keyframe_paths = collect_keyframe_paths(ctx, frames_root=frames_root)
    ranked = clip_rerank_paths(
        question=clip_query,
        keyframe_paths=keyframe_paths,
        clip_model=clip_model,
        clip_processor=clip_processor,
        top_k=clip_top_k,
        device=clip_device,
        image_feat_cache=image_feat_cache,
    )
    n_graph_keyframes = len(ranked)
    n_fallback_keyframes = 0

    if n_graph_keyframes < min_keyframes and frames_root:
        already = set(keyframe_paths)
        causal_frames = [
            p for p in causal_video_frames(frames_root, video_uid, ts_s, input_fps)
            if p not in already
        ]
        causal_frames = _uniform_sample(causal_frames, 256)
        if causal_frames:
            filler = clip_rerank_paths(
                question=clip_query,
                keyframe_paths=causal_frames,
                clip_model=clip_model,
                clip_processor=clip_processor,
                top_k=max(0, min(min_keyframes, clip_top_k) - n_graph_keyframes),
                device=clip_device,
                image_feat_cache=image_feat_cache,
            )
            ranked = ranked + filler
            n_fallback_keyframes = len(filler)

    return ranked, n_graph_keyframes, n_fallback_keyframes


def prepare_question_evidence(
    graph,
    item: dict[str, Any],
    *,
    language: str | None = None,
    top_k: int = 32,
    reachable_radius_m: float = 10.0,
    frames_root: str | None = None,
    input_fps: float = 1.0,
    min_keyframes: int = 8,
    strict_causal: bool = True,
    soft_scoring: bool = True,
    enhanced_retrieval: bool = False,
    temporal_backbone_ratio: float = 0.50,
    semantic_label_sim: float = 0.85,
    clean_prior: bool = False,
    typed_prior: bool = False,
    clip_label_queries: bool = False,
    max_keyframes: int = 32,
    clip_model=None,
    clip_processor=None,
    clip_device: str = "cuda",
    image_feat_cache: dict | None = None,
    label_feat_cache: dict | None = None,
    temporal_history: bool = False,
    count_extrapolate: bool = False,
    object_relations: bool = False,
    discovery_order: bool = False,
    node_ids: bool = False,
    event_time_anchor: bool = False,
    time_view_prior: bool = False,
    count_retrieval_bypass: bool = False,
    paired_prompt: bool = False,
) -> dict[str, Any]:
    """Everything the VLM needs for one multiple-choice question except generation.

    ``run_query`` (internal evaluator) and ``examples/evaluate_ucsbench_vlm.py``
    (public entrypoint) both go through this for retrieval, prior text, frame
    selection and the prompt, so the two cannot drift apart. ``item`` needs
    ``question``, ``options`` (letter -> text), ``question_timestamps`` and
    ``video_uid``. Returns the prompt, the frame paths in the order they must
    be shown, and the retrieval telemetry. With ``count_retrieval_bypass`` a
    counting question skips the object retrieval (see ``empty_spatial_context``).
    """
    from directme.retrieval.pose_lookup import pose_from_graph_timeline
    from directme.retrieval.query_parser import parse_query

    question = str(item["question"])
    options: dict[str, str] = dict(item.get("options", {}))
    if not options:
        raise ValueError("prepare_question_evidence needs a multiple-choice item with options")
    lang = language or ("zh" if re.search(r"[\u4e00-\u9fff]", question) else "en")
    options_plain = " ".join(str(v) for v in options.values())
    ts_s = _ts_sec(item["question_timestamps"])

    current_pose = pose_from_graph_timeline(graph, timestamp=ts_s)
    intent = parse_query(question, language=lang)
    # Counting bypass: answer from the chronological frames alone. Only the
    # object retrieval is skipped; see empty_spatial_context.
    count_bypass = count_retrieval_bypass and intent.wants_count
    if count_bypass:
        ctx, spatial_items = empty_spatial_context(
            graph, question, intent, current_pose, ts_s, strict_causal=strict_causal)
    else:
        ctx, spatial_items = retrieve_spatial_context(
            graph, question, options_plain, ts_s, current_pose,
            lang=lang, top_k=top_k, reachable_radius_m=reachable_radius_m,
            strict_causal=strict_causal, soft_scoring=soft_scoring,
            enhanced_retrieval=enhanced_retrieval, semantic_label_sim=semantic_label_sim,
            clip_model=clip_model, clip_processor=clip_processor, clip_device=clip_device,
            label_feat_cache=label_feat_cache,
            temporal_history=temporal_history,
            object_relations=object_relations,
            # counting questions render appearance windows, not bearings — no swap
            event_time_anchor=event_time_anchor and not intent.wants_count,
        )

    prior_text, bearing_first = build_question_prior(
        question, spatial_items, ctx,
        query_time_s=ts_s if time_view_prior else None,
        wants_count=intent.wants_count, enhanced_retrieval=enhanced_retrieval,
        clean_prior=clean_prior, typed_prior=typed_prior,
        temporal_history=temporal_history,
        object_relations=object_relations,
        discovery_order=discovery_order,
        node_ids=node_ids,
    )
    if clip_label_queries:
        option_labels = [it.get("label") for it in spatial_items if it.get("match_type") in ("semantic_match", "option_match")]
        clip_query = clip_label_query_texts(question, option_labels, intent_labels=intent.labels)
    else:
        clip_query = clip_query_text(question, options)

    if enhanced_retrieval:
        selected_paths, n_graph_keyframes, n_fallback_keyframes = select_hybrid_frames(
            ctx, clip_query,
            budget=max(1, int(max_keyframes)),
            causal_frames=causal_video_frames(frames_root, item.get("video_uid"), ts_s, input_fps),
            temporal_backbone_ratio=temporal_backbone_ratio,
            frames_root=frames_root,
            clip_model=clip_model, clip_processor=clip_processor, clip_device=clip_device,
            image_feat_cache=image_feat_cache,
        )
        fps = max(float(input_fps), 1e-6)
        frame_ts_list = [round((_frame_index_from_path(p) or 0) / fps, 1) for p in selected_paths]
    else:
        selected_paths, n_graph_keyframes, n_fallback_keyframes = select_graph_keyframes(
            ctx, clip_query,
            frames_root=frames_root, video_uid=item.get("video_uid"), ts_s=ts_s, input_fps=input_fps,
            clip_top_k=max_keyframes, min_keyframes=min_keyframes,
            clip_model=clip_model, clip_processor=clip_processor, clip_device=clip_device,
            image_feat_cache=image_feat_cache,
        )
        frame_ts_list = None

    # P1 counting coverage: the model under-counts because events between the
    # sampled frames are invisible; state the actual sparsity and allow a
    # rhythm-based extrapolation instead of the bare "do not under-count".
    extra_rule = ""
    if count_extrapolate and intent.wants_count and frame_ts_list and len(frame_ts_list) >= 2:
        span = float(frame_ts_list[-1] - frame_ts_list[0])
        gap = span / max(len(frame_ts_list) - 1, 1)
        extra_rule = (
            f"- Frame coverage: the {len(frame_ts_list)} frames span ~{span:.0f} s at ~{gap:.0f} s spacing, "
            "so events between frames are invisible and what you can directly count is a LOWER BOUND. "
            "If the action or sighting recurs with a regular rhythm across the frames, estimate the "
            "total count by extrapolating that rhythm."
        )

    # A bypassed question is not a zero-retrieval failure: nothing was retrieved
    # on purpose, so it is reported under its own flag.
    zero_retrieval = False
    if not count_bypass:
        zero_retrieval = (not has_positive_match(ctx)) if enhanced_retrieval else (ctx.count == 0)

    prompt = build_mc_prompt_with_prior(
        question=question,
        options=options,
        prior_text=prior_text,
        timestamp_s=ts_s,
        frame_timestamps_s=frame_ts_list,
        visual_first=clean_prior and not bearing_first,
        extra_rule=extra_rule,
    )
    if paired_prompt:
        if not time_view_prior:
            raise ValueError("paired_prompt requires time_view_prior")
        baseline_prior, _ = build_question_prior(
            question, spatial_items, ctx,
            wants_count=intent.wants_count, enhanced_retrieval=enhanced_retrieval,
            clean_prior=clean_prior, typed_prior=typed_prior,
            temporal_history=temporal_history,
            object_relations=object_relations,
            discovery_order=discovery_order,
            node_ids=node_ids,
        )
        baseline_prompt = build_mc_prompt_with_prior(
            question=question,
            options=options,
            prior_text=baseline_prior,
            timestamp_s=ts_s,
            frame_timestamps_s=frame_ts_list,
            visual_first=clean_prior and not bearing_first,
            extra_rule=extra_rule,
        )
    return {
        "question":            question,
        "options":             options,
        "language":            lang,
        "timestamp_s":         ts_s,
        "prompt":              prompt,
        **({"baseline_prompt": baseline_prompt} if paired_prompt else {}),
        "frame_paths":         selected_paths,
        "frame_timestamps_s":  frame_ts_list,
        "prior_text":          prior_text,
        "spatial_items":       spatial_items,
        "num_keyframes":       len(selected_paths),
        "num_graph_keyframes": n_graph_keyframes,
        "num_fallback_keyframes": n_fallback_keyframes,
        "zero_retrieval":      zero_retrieval,
        "count_bypass":        count_bypass,
        "matched_count":       ctx.count,
        "reachable_count":     ctx.reachable_count,
        "intent": {
            "labels":             intent.labels,
            "colors":             intent.colors,
            "rooms":              intent.rooms,
            "wants_location":     intent.wants_location,
            "wants_count":        intent.wants_count,
            "wants_reachability": intent.wants_reachability,
            "wants_trajectory":   intent.wants_trajectory,
        },
    }


# ---------------------------------------------------------------------------
# Core query function
# ---------------------------------------------------------------------------

def run_query(
    dm,
    item: dict[str, Any],
    *,
    language: str | None = None,
    top_k: int = 32,
    reachable_radius_m: float = 10.0,
    frames_root: str | None = None,
    input_fps: float = 1.0,
    min_keyframes: int = 8,
    strict_causal: bool = True,
    soft_scoring: bool = True,
    enhanced_retrieval: bool = False,
    temporal_backbone_ratio: float = 0.50,
    semantic_label_sim: float = 0.85,
    clean_prior: bool = False,
    prior_first_prompt: bool = False,
    typed_prior: bool = False,
    clip_label_queries: bool = False,
    cot: bool = False,
    qct_specialist: bool = False,
    qct_visual_marks: bool = False,
    qct_image_size: int = 896,
    qct_max_keyframes: int = 36,
    qct_cluster_radius: float = 1.2,
    count_letter_debias: bool = False,
    temporal_history: bool = False,
    count_extrapolate: bool = False,
    object_relations: bool = False,
    discovery_order: bool = False,
    node_ids: bool = False,
    event_time_anchor: bool = False,
    time_view_prior: bool = False,
    count_retrieval_bypass: bool = False,
) -> dict[str, Any]:
    """Run the full retrieve-render-generate flow for a single UCS-Bench QA entry.

    Flow
    ----
    1. Parse question_timestamps → seconds
    2. Interpolate the nearest ego pose from the ego_pose_timeline
    3. GraphRetriever fetches top-k nodes; render_egocentric computes the
       8-way egocentric bearing
    4. Keyframe assembly: CLIP-reranked graph keyframes; if too few survive
       (< ``min_keyframes``), fill up with CLIP-selected *original video
       frames* from before the question time so the VLM always has visual
       evidence (fixes the zero-keyframe blind-guess failure mode).
       Under ``enhanced_retrieval`` (v0.7), vocabulary-aware + option-aware +
       CLIP-semantic graph matching reduces zero-retrieval, weak fallback
       nodes never block original-frame search, and keyframes combine
       recent ``t_q`` anchors + uniform temporal backbone + graph/CLIP
       evidence sorted strictly chronologically.
    5. Generate the answer:
       - With options → MC prompt + keyframe PIL images → local VLM → letter
       - Without options → dm.answer() (free text)
    6. Return a result dict with the predicted label and a correctness flag

    Steps 2-4 are the shared helpers above (``retrieve_spatial_context``,
    ``build_question_prior``, ``select_hybrid_frames`` / ``select_graph_keyframes``);
    ``prepare_question_evidence`` runs the same ones for the public entrypoint.
    """
    from directme.datasets.frame_paths import iter_video_frames
    from directme.eval.count_debias import five_number_options
    from directme.retrieval.pose_lookup import pose_from_graph_timeline
    from directme.retrieval.query_parser import parse_query

    dm.config.retrieval.top_k = top_k
    dm.config.retrieval.reachable_radius_m = reachable_radius_m

    # ── Language & question text ──────────────────────────────────────────────
    lang = language or ("zh" if re.search(r"[\u4e00-\u9fff]", item.get("question", "")) else "en")
    if lang == "zh" and item.get("question_chinese"):
        question = item["question_chinese"]
        ref_answer = item.get("answer_chinese", item.get("answer", ""))
    else:
        question = item["question"]
        ref_answer = item.get("answer", "")

    options: dict[str, str] = item.get("options", {})
    options_plain = " ".join(str(v) for v in options.values()) if options else ""

    # ── Timestamp → ego pose ───────────────────────────────────────────────────
    ts_s = _ts_sec(item["question_timestamps"])
    current_pose = pose_from_graph_timeline(dm.graph, timestamp=ts_s)

    # ── Scene graph retrieval (feeds the spatial_items display fields) ────────
    intent = parse_query(question, language=lang)
    clip_model = item.get("_clip_model")
    clip_processor = item.get("_clip_processor")
    clip_device = item.get("_clip_device", "cuda")
    clip_top_k = item.get("_clip_top_k", 32)
    img_cache = item.get("_clip_img_cache")
    lbl_cache = item.get("_clip_lbl_cache")

    # Counting bypass: answer from the chronological frames alone (same branch
    # as prepare_question_evidence); see empty_spatial_context.
    count_bypass = count_retrieval_bypass and intent.wants_count
    if count_bypass:
        ctx, spatial_items = empty_spatial_context(
            dm.graph, question, intent, current_pose, ts_s, strict_causal=strict_causal)
    else:
        ctx, spatial_items = retrieve_spatial_context(
            dm.graph, question, options_plain, ts_s, current_pose,
            lang=lang, top_k=top_k, reachable_radius_m=reachable_radius_m,
            strict_causal=strict_causal, soft_scoring=soft_scoring,
            enhanced_retrieval=enhanced_retrieval, semantic_label_sim=semantic_label_sim,
            clip_model=clip_model, clip_processor=clip_processor, clip_device=clip_device,
            label_feat_cache=lbl_cache,
            temporal_history=temporal_history,
            object_relations=object_relations,
            event_time_anchor=event_time_anchor and not intent.wants_count,
        )
    # Zero positive graph nodes after lexical and CLIP-semantic matching.
    has_positive = has_positive_match(ctx)

    # ── Answer generation ─────────────────────────────────────────────────────
    predicted_label: str | None = None
    raw_answer: str = ""
    keyframe_images: list = []
    n_graph_keyframes = 0
    n_fallback_keyframes = 0
    selected_paths: list[str] = []

    if options:
        prior_text, bearing_first = build_question_prior(
            question, spatial_items, ctx,
            query_time_s=ts_s if time_view_prior else None,
            wants_count=intent.wants_count, enhanced_retrieval=enhanced_retrieval,
            clean_prior=clean_prior, typed_prior=typed_prior,
            temporal_history=temporal_history,
            object_relations=object_relations,
            discovery_order=discovery_order,
            node_ids=node_ids,
        )
        if clip_label_queries:
            option_labels = [it.get("label") for it in spatial_items if it.get("match_type") in ("semantic_match", "option_match")]
            clip_query = clip_label_query_texts(question, option_labels, intent_labels=intent.labels)
        else:
            clip_query = clip_query_text(question, options)
        image_size_override: int | None = None
        counting_extra_rule: str = ""

        if qct_specialist and intent.wants_count and not count_bypass:
            from directme.retrieval.counting import (
                annotate_image_with_cluster_boxes,
                classify_count_question,
                cluster_matched_nodes_3d,
                select_temporal_peak_indices,
            )

            qct_sub = classify_count_question(question)
            budget = max(8, int(qct_max_keyframes))
            image_size_override = int(qct_image_size) if qct_image_size > 0 else None
            video_uid = item.get("video_uid")
            fps = max(float(input_fps), 1e-6)
            causal_frames: list[str] = []
            if frames_root and video_uid:
                all_frames = iter_video_frames(frames_root, str(video_uid))
                causal_frames = [
                    p for p in all_frames
                    if (idx := _frame_index_from_path(p)) is not None and idx / fps <= ts_s
                ]

            clusters, frame_to_marks = ([], {})
            if qct_sub in ("scoped_now", "cumulative"):
                clusters, frame_to_marks = cluster_matched_nodes_3d(
                    ctx,
                    as_of_timestamp=ts_s,
                    strict_causal=strict_causal,
                    frames_root=frames_root,
                    radius_m=float(qct_cluster_radius),
                    max_clusters=16,
                )

            picked: list[str] = []
            picked_set: set[str] = set()

            def _add_qct(ps: list[str]) -> int:
                added = 0
                for p in ps:
                    if p and p not in picked_set and len(picked) < budget:
                        picked.append(p)
                        picked_set.add(p)
                        added += 1
                return added

            peak_ts_summary: list[float] = []
            if qct_sub == "scoped_now":
                # Dense 1-fps tail right up to t_q so small current-state objects are crisp.
                n_tail = min(10, max(4, budget // 3))
                if causal_frames:
                    _add_qct(causal_frames[-n_tail:])
                # Representative keyframes from matched 3D clusters near camera
                rep_paths = [cl.rep_keyframe_path for cl in clusters if cl.rep_keyframe_path][:6]
                n_graph_keyframes = _add_qct(rep_paths)
                # CLIP-reranked evidence from causal video (in case container was shown earlier)
                rem = budget - len(picked)
                n_clip = max(0, int(round(rem * 0.55)))
                if n_clip > 0 and causal_frames:
                    pool = [p for p in _uniform_sample_inclusive(causal_frames, 320) if p not in picked_set]
                    if pool:
                        _add_qct(clip_rerank_paths(
                            question=clip_query, keyframe_paths=pool,
                            clip_model=clip_model, clip_processor=clip_processor,
                            top_k=n_clip, device=clip_device, image_feat_cache=img_cache,
                        ))
                # Fill remainder with uniform temporal backbone
                if len(picked) < budget and causal_frames:
                    _add_qct(_uniform_sample_inclusive(causal_frames, budget))
            elif qct_sub == "times":
                # Temporal peak detection over causal 1-fps frames to capture every repetition.
                if causal_frames:
                    _add_qct(causal_frames[-3:])
                    pool = _uniform_sample_inclusive(causal_frames, 384)
                    v_paths, scores = clip_score_paths(
                        question=question, keyframe_paths=pool,
                        clip_model=clip_model, clip_processor=clip_processor,
                        device=clip_device, image_feat_cache=img_cache,
                    )
                    if v_paths:
                        step_sec = max(1.0, len(causal_frames) / float(len(v_paths)))
                        min_gap = max(2, int(round(4.0 / step_sec)))
                        peak_idxs = select_temporal_peak_indices(
                            scores, n_peaks=min(10, max(4, budget // 3)),
                            min_gap=min_gap, window=1,
                        )
                        peak_paths = [v_paths[i] for i in peak_idxs]
                        _add_qct(peak_paths)
                        # Record centers only (every ~3rd index or top peaks)
                        center_idxs = select_temporal_peak_indices(
                            scores, n_peaks=8, min_gap=min_gap, window=0,
                        )
                        peak_ts_summary = [
                            round((_frame_index_from_path(v_paths[i]) or 0) / fps, 0)
                            for i in center_idxs
                        ]
                if len(picked) < budget and causal_frames:
                    _add_qct(_uniform_sample_inclusive(causal_frames, budget))
            else:
                # "cumulative" or other counting:
                #   1) 1 clean representative frame per 3D-clustered instance (#1..#M)
                #   2) Recent anchor at t_q
                #   3) CLIP temporal peaks across [0, t_q] to catch unboxed/missed encounters
                #   4) Uniform temporal backbone
                rep_paths = [cl.rep_keyframe_path for cl in clusters if cl.rep_keyframe_path]
                n_graph_keyframes = _add_qct(rep_paths)
                if causal_frames:
                    _add_qct(causal_frames[-2:])
                    rem = budget - len(picked)
                    if rem > 0:
                        pool = _uniform_sample_inclusive(causal_frames, 384)
                        v_paths, scores = clip_score_paths(
                            question=question, keyframe_paths=pool,
                            clip_model=clip_model, clip_processor=clip_processor,
                            device=clip_device, image_feat_cache=img_cache,
                        )
                        if v_paths:
                            step_sec = max(1.0, len(causal_frames) / float(len(v_paths)))
                            min_gap = max(2, int(round(4.0 / step_sec)))
                            peak_idxs = select_temporal_peak_indices(
                                scores, n_peaks=min(10, max(4, rem // 2)),
                                min_gap=min_gap, window=0,
                            )
                            _add_qct([v_paths[i] for i in peak_idxs])
                if len(picked) < budget and causal_frames:
                    _add_qct(_uniform_sample_inclusive(causal_frames, budget))

            n_fallback_keyframes = len(picked) - n_graph_keyframes
            selected_paths = _sort_paths_chronologically(picked)
            for p in selected_paths:
                try:
                    img = Image.open(p).convert("RGB")
                    if qct_visual_marks and frame_to_marks.get(p):
                        img = annotate_image_with_cluster_boxes(img, frame_to_marks[p])
                    keyframe_images.append(img)
                except Exception:
                    continue
            frame_ts_list = [
                round((_frame_index_from_path(p) or 0) / fps, 1)
                for p in selected_paths
            ]

            # Build focused counting prior text
            qct_lines: list[str] = []
            if clusters:
                mark_note = (
                    " Numbered boxes (#1, #2, ...) are drawn directly on the frames for these 3D clusters."
                    if qct_visual_marks
                    else ""
                )
                qct_lines.append(
                    f"3D-deduplicated candidate instances in world space (r={qct_cluster_radius:.1f}m): "
                    f"{len(clusters)} distinct clusters.{mark_note}"
                )
                for cl in clusters[:12]:
                    qct_lines.append(
                        f"- #{cl.cluster_id} {cl.label}: seen {cl.first_seen_s:.0f}-{cl.last_seen_s:.0f}s "
                        f"({cl.total_obs} obs, rel={cl.max_reliability:.2f}, {cl.distance_m:.1f}m {cl.relation})"
                    )
            elif peak_ts_summary:
                qct_lines.append(
                    "High-relevance temporal event peaks detected around timestamps: "
                    + ", ".join(f"{t:.0f}s" for t in peak_ts_summary) + "."
                )
            prior_text = "\n".join(qct_lines)
            if qct_sub == "scoped_now":
                counting_extra_rule = (
                    "- Counting rule: focus carefully on the current/final state shown in the latest frames "
                    "(and relevant container view); count every distinct visible item carefully without under-counting."
                )
            elif qct_sub == "times":
                counting_extra_rule = (
                    "- Counting rule: scan ALL frames in chronological order and count EVERY distinct occurrence/repetition "
                    "of the action across different timestamps; do not under-count."
                )
            else:
                counting_extra_rule = (
                    "- Counting rule: scan ALL frames in chronological order and count EVERY distinct physical instance "
                    "seen across different locations/timestamps; verify 3D candidate clusters visually (merge duplicates, "
                    "ignore false detections, and include any unboxed real instances); do not under-count."
                )

        elif enhanced_retrieval:
            # v0.7 hybrid strictly-causal frame assembly: recent anchors up to
            # t_q, a uniform temporal backbone, CLIP-reranked positively matched
            # graph keyframes, then a CLIP-reranked fill; chronological order.
            selected_paths, n_graph_keyframes, n_fallback_keyframes = select_hybrid_frames(
                ctx, clip_query,
                budget=max(1, int(clip_top_k)),
                causal_frames=causal_video_frames(frames_root, item.get("video_uid"), ts_s, input_fps),
                temporal_backbone_ratio=temporal_backbone_ratio,
                frames_root=frames_root,
                clip_model=clip_model, clip_processor=clip_processor, clip_device=clip_device,
                image_feat_cache=img_cache,
            )
            for p in selected_paths:
                try:
                    keyframe_images.append(Image.open(p).convert("RGB"))
                except Exception:
                    continue
            fps = max(float(input_fps), 1e-6)
            frame_ts_list = [
                round((_frame_index_from_path(p) or 0) / fps, 1)
                for p in selected_paths
            ]
        else:
            selected_paths, n_graph_keyframes, n_fallback_keyframes = select_graph_keyframes(
                ctx, clip_query,
                frames_root=frames_root, video_uid=item.get("video_uid"), ts_s=ts_s, input_fps=input_fps,
                clip_top_k=clip_top_k, min_keyframes=min_keyframes,
                clip_model=clip_model, clip_processor=clip_processor, clip_device=clip_device,
                image_feat_cache=img_cache,
            )
            for p in selected_paths:
                try:
                    keyframe_images.append(Image.open(p).convert("RGB"))
                except Exception:
                    continue
            frame_ts_list = None

        # P1 counting coverage (same rationale as in prepare_question_evidence).
        if count_extrapolate and intent.wants_count and frame_ts_list and len(frame_ts_list) >= 2:
            span = float(frame_ts_list[-1] - frame_ts_list[0])
            gap = span / max(len(frame_ts_list) - 1, 1)
            counting_extra_rule += (
                f" Frame coverage: the {len(frame_ts_list)} frames span ~{span:.0f} s at ~{gap:.0f} s spacing, "
                "so events between frames are invisible and what you can directly count is a LOWER BOUND; "
                "if the action or sighting recurs with a regular rhythm, extrapolate the total count."
            )

        prompt = build_mc_prompt_with_prior(
            question=question,
            options=options,
            prior_text=prior_text,
            timestamp_s=ts_s,
            frame_timestamps_s=frame_ts_list,
            visual_first=(
                (clean_prior or (qct_specialist and intent.wants_count))
                and not prior_first_prompt
                and not bearing_first
            ),
            cot=cot,
            extra_rule=counting_extra_rule,
        )

        gen_kwargs: dict[str, Any] = dict(system_prompt="", text=prompt, images=keyframe_images)
        if image_size_override is not None and hasattr(dm.generator, "max_image_size"):
            gen_kwargs["max_image_size"] = image_size_override

        # Letter-position debiasing (see directme/eval/count_debias.py): on
        # number-word counting questions capture the first-step option-letter
        # logits; the fitted-bias correction itself runs after the whole batch,
        # when enough of the model's own answers exist to fit the five letter
        # utilities.
        letter_logits: dict[str, float] | None = None
        if (
            count_letter_debias
            and intent.wants_count
            and five_number_options(options) is not None
            and callable(getattr(dm.generator, "_letter_token_ids", None))
            and dm.generator._letter_token_ids() is not None
        ):
            raw_answer, letter_logits = dm.generator.answer_multimodal(
                return_letter_scores=True, **gen_kwargs
            )
        else:
            raw_answer = dm.generator.answer_multimodal(**gen_kwargs)

        predicted_label = parse_option_from_answer(raw_answer)

    else:
        raw_answer = dm.answer(
            question,
            current_pose,
            language=lang,
            as_of_timestamp=ts_s,
        )

    answer_label: str | None = item.get("answer_label")
    is_correct: bool | None = (
        predicted_label == answer_label if (predicted_label and answer_label) else None
    )
    # A bypassed question is not a zero-retrieval failure: nothing was retrieved
    # on purpose, so it is reported under its own flag.
    zero_retrieval = False
    if not count_bypass:
        zero_retrieval = (not has_positive) if enhanced_retrieval else (ctx.count == 0)

    return {
        "qid":             item.get("qid") or item.get("q_id"),
        "video_uid":       item.get("video_uid"),
        "question":        question,
        "language":        lang,
        "timestamp_s":     ts_s,
        "category":        item.get("category"),
        "subcategory":     item.get("subcategory"),
        "qtype":           item.get("qtype"),
        "task_difficulty": item.get("task_difficulty"),
        "num_keyframes": len(keyframe_images) if options else 0,
        "num_graph_keyframes": n_graph_keyframes if options else 0,
        "num_fallback_keyframes": n_fallback_keyframes if options else 0,
        "zero_retrieval":   zero_retrieval,
        "count_bypass":     count_bypass if options else False,

        "intent": {
            "labels":             intent.labels,
            "colors":             intent.colors,
            "rooms":              intent.rooms,
            "wants_location":     intent.wants_location,
            "wants_count":        intent.wants_count,
            "wants_reachability": intent.wants_reachability,
            "wants_trajectory":   intent.wants_trajectory,
        },
        "matched_count":   ctx.count,
        "reachable_count": ctx.reachable_count,
        "spatial_items":   spatial_items,
        "raw_answer":       raw_answer,
        "predicted_label":  predicted_label,
        "answer_label":     answer_label,
        "is_correct":       is_correct,
        "reference_answer": ref_answer,
        "letter_logits":    letter_logits,
    }



# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------
def _ts_sec(ts) -> float:
    if isinstance(ts, (int, float)):
        return float(ts)

    parts = [float(p) for p in str(ts).strip().split(":")]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    return float(parts[0])



def _load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _options_list(options: dict[str, str]) -> list[str]:
    return [options[k] for k in sorted(options.keys())]


def _options_labels(options: dict[str, str]) -> str:
    return "".join(sorted(options.keys()))

def _print_result(result: dict, verbose: bool = False) -> None:
    print(f"\n{'─'*60}")
    print(f"Question [{result['language']}]: {result['question']}")
    print(f"Timestamp: {result['timestamp_s']:.1f}s  |  "
        f"{result['matched_count']} candidate graph nodes, "
        f"of which {result['reachable_count']} are reachable")


    if result["spatial_items"]:
        print("Spatial relations:")
        for it in result["spatial_items"]:
            color = (f"[{it['color']}] "
                     if it.get("color") and it["color"] not in ("unknown", None, "")
                     else "")
            reach = "✔" if it["reachable"] else "✘"
            print(f"  {it['node_id']:12s}  {color}{it['label']:16s}  "
                  f"{it['natural_language']}  {reach}")

    print(f"Answer: {result['raw_answer'][:200]}")
    if verbose and result.get("reference_answer"):
        print(f"Reference: {result['reference_answer']}")

# ---------------------------------------------------------------------------
# Batch evaluation
# ---------------------------------------------------------------------------

def run_batch(
    dm,
    qa_items: list[dict],
    *,
    language: str | None,
    top_k: int,
    reachable_radius_m: float,
    verbose: bool,
    frames_root: str | None = None,
    input_fps: float = 1.0,
    min_keyframes: int = 8,
    strict_causal: bool = True,
    soft_scoring: bool = True,
    enhanced_retrieval: bool = False,
    temporal_backbone_ratio: float = 0.50,
    semantic_label_sim: float = 0.85,
    clean_prior: bool = False,
    prior_first_prompt: bool = False,
    typed_prior: bool = False,
    clip_label_queries: bool = False,
    cot: bool = False,
    qct_specialist: bool = False,
    qct_visual_marks: bool = False,
    qct_image_size: int = 896,
    qct_max_keyframes: int = 36,
    qct_cluster_radius: float = 1.2,
    count_letter_debias: bool = False,
    temporal_history: bool = False,
    count_extrapolate: bool = False,
    object_relations: bool = False,
    discovery_order: bool = False,
    node_ids: bool = False,
    event_time_anchor: bool = False,
    time_view_prior: bool = False,
    count_retrieval_bypass: bool = False,
) -> list[dict[str, Any]]:
    from collections import defaultdict

    results: list[dict] = []
    n = len(qa_items)

    for i, item in enumerate(qa_items):
        qid = item.get("qid") or item.get("q_id") or f"#{i+1}"
        try:
            result = run_query(
                dm, item,
                language=language,
                top_k=top_k,
                reachable_radius_m=reachable_radius_m,
                frames_root=frames_root,
                input_fps=input_fps,
                min_keyframes=min_keyframes,
                strict_causal=strict_causal,
                soft_scoring=soft_scoring,
                enhanced_retrieval=enhanced_retrieval,
                temporal_backbone_ratio=temporal_backbone_ratio,
                semantic_label_sim=semantic_label_sim,
                clean_prior=clean_prior,
                prior_first_prompt=prior_first_prompt,
                typed_prior=typed_prior,
                clip_label_queries=clip_label_queries,
                cot=cot,
                qct_specialist=qct_specialist,
                qct_visual_marks=qct_visual_marks,
                qct_image_size=qct_image_size,
                qct_max_keyframes=qct_max_keyframes,
                qct_cluster_radius=qct_cluster_radius,
                count_letter_debias=count_letter_debias,
                temporal_history=temporal_history,
                count_extrapolate=count_extrapolate,
                object_relations=object_relations,
                discovery_order=discovery_order,
                node_ids=node_ids,
                event_time_anchor=event_time_anchor,
                time_view_prior=time_view_prior,
                count_retrieval_bypass=count_retrieval_bypass,
            )
            results.append(result)
            _print_result(result, verbose=verbose)
            print(f"  [{i+1}/{n}] {qid}  "
                  f"correct={result['is_correct']}  "
                  f"pred={result['predicted_label']}  "
                  f"gt={result['answer_label']}")
        except Exception as exc:
            print(f"  [{i+1}/{n}] {qid}  ERROR: {exc}", file=sys.stderr)
            import traceback; traceback.print_exc()

    judged = [r for r in results if r["is_correct"] is not None]
    if judged:
        acc = sum(r["is_correct"] for r in judged) / len(judged)
        print(f"\n[stats] {len(results)} total  {len(judged)} judged  accuracy {acc:.1%}")

        cat_stats: dict[str, list[bool]] = defaultdict(list)
        for r in judged:
            if r.get("category"):
                cat_stats[r["category"]].append(r["is_correct"])
        if cat_stats:
            print("[stats] accuracy by category:")
            for cat, bools in sorted(cat_stats.items()):
                print(f"  {cat:45s}  {sum(bools)}/{len(bools)} = {sum(bools)/len(bools):.1%}")

    return results



def build_directme(
    mode: str,
    model_path: str,
    device_map: str,
    graph=None,
    config=None,
    max_new_tokens: int = 32,
    max_image_size: int = 512,
    internvl_image_size: int = 448,
):
    """Build a DirectMe instance and inject the prebuilt SceneGraph.

    mode=rule     → RuleBasedAnswerGenerator (no GPU; MC falls back to Jaccard)
    mode=qwen     → QwenVLGenerator (local Qwen3-VL inference; MC + keyframe images)
    mode=internvl → InternVLGenerator (local InternVL3 inference; MC + keyframe images)
    """
    from directme.pipeline import DirectMe as _DirectMe

    if mode == "rule":
        dm = _DirectMe.with_empty_graph(config=config)
    elif mode == "qwen":
        dm = _DirectMe.with_qwen(
            model_path=model_path,
            device_map=device_map,
            max_new_tokens=max_new_tokens,
            max_image_size=max_image_size,
            config=config,
        )
    elif mode == "internvl":
        dm = _DirectMe.with_internvl(
            model_path=model_path,
            device_map=device_map,
            max_new_tokens=max_new_tokens,
            image_size=internvl_image_size,
            config=config,
        )
    else:
        raise ValueError(f"Unknown mode: {mode}; supported: rule / qwen / internvl")

    if graph is not None:
        dm.graph = graph
    return dm

def strip_mcq_uid(video_uid: str) -> str:
    """
    Map xxxx-mcq / xxxx__mcq / xxxx___--mcq uniformly back to xxxx.
    """
    video_uid = (video_uid or "").strip()
    if not video_uid:
        return ""

    matches = list(re.finditer(r"mcq", video_uid, flags=re.IGNORECASE))
    if not matches:
        return video_uid

    m = matches[-1]
    i = m.start() - 1
    while i >= 0 and video_uid[i] in "-_":
        i -= 1
    return video_uid[: i + 1]

# ===================== Data loading helpers =====================
def timestamp_to_seconds(ts: str) -> float:
    try:
        parts = ts.split(":")
        if len(parts) == 3:
            h, m, s = parts
            return int(h) * 3600 + int(m) * 60 + float(s)
        elif len(parts) == 2:
            m, s = parts
            return int(m) * 60 + float(s)
        else:
            return float(ts)
    except Exception:
        return 0.0

def load_qa_items_from_dir(qa_dir: str) -> Dict[str, List[QAItem]]:
    """
    Change notes:
    - The uid read from item["video_uid"] may be xxxx-mcq
    - Strip it here uniformly down to the real video name xxxx
    - video2qas is keyed by the stripped uid so it matches frames_dir
    """
    video2qas = {}
    uid2files = {}

    if not os.path.exists(qa_dir):
        # A wrong --qa_dir must not end as a "successful" empty result.
        raise FileNotFoundError(f"QA directory does not exist: {qa_dir}")

    json_files = sorted(
        [os.path.join(qa_dir, f) for f in os.listdir(qa_dir) if f.lower().endswith(".json")]
    )

    for qa_path in tqdm(json_files, desc="Loading QA files"):
        base = os.path.basename(qa_path)
        with open(qa_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        for item in data:
            raw_uid = str(item.get("video_uid", "")).strip()
            uid = strip_mcq_uid(raw_uid)  # ✅ key change

            if not uid:
                continue


            ans_label = item.get("answer_label", "")
            if not ans_label and "answer" in item:
                ans_label = item["answer"]

            qa = QAItem(
                video_uid=uid,  # ✅ use the stripped uid
                qid=str(item["qid"]),
                question=str(item["question"]),
                options=item["options"],
                answer_label=str(ans_label),
                qtype=str(item.get("qtype", "general")),
                category=str(item.get("category", "general")),
                subcategory=str(item.get("subcategory", "unknown")),
                question_timestamp=timestamp_to_seconds(item.get("question_timestamps", "00:00:00")),
            )

            # (Optional) keep the original uid for debugging: attach it as a dynamic field on qa
            # qa.raw_video_uid = raw_uid

            uid2files.setdefault(uid, set()).add(base)
            video2qas.setdefault(uid, []).append(qa)

    # ✅ Print which uids come from multiple files (the root cause of the merging)
    merged = {u: sorted(list(fs)) for u, fs in uid2files.items() if len(fs) > 1}
    print(f"[INFO] Unique videos (uids): {len(uid2files)}")
    print(f"[INFO] UIDs merged from multiple JSON files: {len(merged)}")

    for uid in video2qas:
        video2qas[uid].sort(key=lambda x: x.question_timestamp)

    return video2qas

def parse_option_from_answer(raw: str) -> str:
    raw = (raw or "").strip()
    if not raw:
        return ""

    # Explicit "Final Answer: X" / "Answer: X" (prefer the LAST match for CoT).
    ms = re.findall(
        r"\b(?:final\s+answer|answer)\s*(?:is\s*)?[:：]?\s*\*{0,2}\(?([A-E])\)?\*{0,2}\b",
        raw,
        flags=re.IGNORECASE,
    )
    if ms:
        return ms[-1].upper()

    # Exact single letter or leading "X." / "X)"
    if len(raw) == 1 and raw.upper() in "ABCDE":
        return raw.upper()
    if len(raw) >= 2 and raw[0].upper() in "ABCDE" and raw[1] in ".):, \n":
        return raw[0].upper()

    # Last standalone option letter on the final line (handles CoT without explicit prefix)
    last_line = raw.splitlines()[-1].strip()
    ms_line = re.findall(r"\b([A-E])\b", last_line)
    if ms_line:
        return ms_line[-1].upper()

    m = re.search(r"\b([A-E])\b", raw)
    if m:
        return m.group(1).upper()

    m = re.search(r"\(([A-E])\)", raw)
    if m:
        return m.group(1).upper()

    return ""

def build_mc_prompt_with_prior(
    question,
    options,
    prior_text,
    timestamp_s=None,
    frame_timestamps_s: list[float] | None = None,
    *,
    visual_first: bool = False,
    cot: bool = False,
    extra_rule: str = "",
):
    options_text = "\n".join(f"{k}. {v}" for k, v in sorted(options.items()))

    ts_text = f"The question timestamp is {timestamp_s:.1f} seconds.\n" if timestamp_s is not None else ""
    order_text = ""
    if frame_timestamps_s:
        ts_preview = ", ".join(f"{t:.0f}s" for t in frame_timestamps_s)
        order_text = (
            f"There are {len(frame_timestamps_s)} frames in chronological order up to the question time "
            f"(last frame = current view at ~{frame_timestamps_s[-1]:.0f}s). "
            f"Frame timestamps: [{ts_preview}].\n"
        )

    if visual_first:
        prior_block = (
            f"DirectMe pose-anchored spatial memory (3D bearings projected into your current camera frame at t_q; verify against the frames):\n{prior_text}\n\n"
            if (prior_text or "").strip()
            else ""
        )
        if cot:
            output_rule = (
                "- Reason concisely (2-4 short sentences): trace the relevant frames/timestamps, "
                "verify object positions/counts/turns visually, then eliminate wrong options.\n"
                "- End your response with a single final line: Final Answer: X (where X is A, B, C, D, or E)."
            )
            ending = "Reasoning:"
        else:
            output_rule = (
                "- There is exactly one best answer.\n"
                "- Output ONLY a single uppercase letter (A, B, C, D, or E) with no explanation."
            )
            ending = "Answer:"
        return (
            "You are an egocentric spatial video QA assistant.\n"
            "This is a multiple-choice question answering task based on visual frames in chronological order and pose-anchored 3D spatial memory.\n"
            f"{ts_text}"
            f"{order_text}\n"
            "Rules:\n"
            "- Rely on both the chronological visual frames and the pose-anchored spatial memory; when they clearly disagree on what is visible, trust the frames.\n"
            "- Pay close attention to egocentric relations (left, right, front, behind, near, far) relative to the wearer's orientation in the final frame.\n"
            "- Do not hallucinate unseen objects or actions.\n"
            "- Use temporal reasoning to track motion, turns, and object appearances up to the final frame.\n"
            f"{extra_rule + chr(10) if extra_rule else ''}"
            f"{output_rule}\n\n"
            f"{prior_block}"
            f"Question:\n{question}\n\n"
            f"Options:\n{options_text}\n\n"
            f"{ending}"
        )

    return (
        "You are answering a five-choice egocentric video question.\n"
        f"{ts_text}"
        f"{order_text}"
        "You are given:\n"
        "1. Visual keyframes retrieved from the video.\n"
        "2. DirectMe spatial memory retrieved from the scene graph.\n\n"

        "The spatial memory was built automatically by a perception and tracking "
        "pipeline (open-vocabulary detection, mask segmentation, tracking, and "
        "depth-based localization) running over the video. It may contain a small "
        "amount of detection, tracking, or localization noise; entries marked with "
        "lower reliability or 'weak match' are less certain.\n"
        "Treat it as auxiliary evidence that helps narrow down candidates and "
        "provides spatial context. Always verify its claims against the visual "
        "keyframes, which are original frames from the video. If the two disagree, "
        "trust what you can see in the frames.\n\n"

        "Reasoning rules:\n"
        "- Compare every option A, B, C, D, and E against the visual keyframes and spatial memory.\n"
        "- Pay attention to egocentric relations such as left, right, front, behind, near, far, and reachable.\n"
        "- Use the timestamp context: answer according to what is visible/known at the question time.\n"
        "- Select the single best option.\n"
        "- Output only one uppercase letter: A, B, C, D, or E.\n\n"

        "DirectMe spatial memory:\n"
        f"{prior_text}\n\n"

        "Question:\n"
        f"{question}\n\n"

        "Options:\n"
        f"{options_text}\n\n"

        "Answer:"
    )

def find_graph_for_uid(graph_root: str, uid: str) -> str | None:
    uid = strip_mcq_uid(uid)
    candidates = [
        Path(graph_root) / uid / "scene_graph.json",
        Path(graph_root) / uid / "graph.json",
        Path(graph_root) / uid / "directme_mapping_run" / "scene_graph.json",
        Path(graph_root) / f"{uid}.json",
    ]
    for p in candidates:
        if p.exists():
            return str(p)
    return None


def stat_dict(x: EvalResult):
    return {
        "correct": x.correct,
        "total": x.total,
        "acc": x.acc,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qa_dir", default="/data/ywang/dataset/SpatialMemory/MC_QAs_v20/")
    parser.add_argument("--graph_root", default="")
    parser.add_argument("--output", default="/data/ywang/my_projects/VideoUnderstanding/Directme/ucsbench_output/results_qwen.json")

    parser.add_argument("--mode", choices=["qwen", "internvl"], default="qwen")
    parser.add_argument("--model_path", default="/data/ywang/my_projects/VideoUnderstanding/Qwen3-VL-8B-Instruct", help="local model path (used when mode=qwen or mode=internvl)")
    parser.add_argument("--device_map", default="cuda")
    parser.add_argument("--perception_chunk_size", type=int, default=300)

    parser.add_argument("--top_k", type=int, default=32)
    parser.add_argument("--reachable_radius", type=float, default=10.0)
    parser.add_argument("--language", choices=["en", "zh"], default="en")

    # v0.6 retrieval behaviour switches (see directme/retrieval/retriever.py)
    parser.add_argument("--no_strict_causal", action="store_true",
                        help="legacy mode: only node existence is filtered by the question timestamp")
    parser.add_argument("--no_soft_scoring", action="store_true",
                        help="legacy mode: label/color mismatches hard-zero a node's score")
    parser.add_argument("--min_keyframes", type=int, default=8,
                        help="fill up with CLIP-selected original frames (<= t_q) when fewer graph keyframes survive")
    parser.add_argument("--no_frame_fallback", action="store_true",
                        help="disable the original-frame fallback for sparse/empty keyframes")
    parser.add_argument("--input_fps_for_fallback", type=float, default=None,
                        help="fps used to map frame indices to timestamps for the fallback (default: --input_fps)")
    parser.add_argument("--max_keyframes", type=int, default=32,
                        help="maximum visual keyframes passed to the VLM per question")
    parser.add_argument("--enhanced_retrieval", action="store_true",
                        help="v0.7 retrieval: vocab+option+CLIP label matching, unblocked zero-retrieval fallback, chronological t_q-anchored hybrid frames, ego trajectory summary")
    parser.add_argument("--temporal_backbone_ratio", type=float, default=0.50,
                        help="fraction of --max_keyframes reserved for uniform temporal backbone over [0, t_q] under --enhanced_retrieval")
    parser.add_argument("--semantic_label_sim", type=float, default=0.85,
                        help="minimum CLIP text-to-label cosine similarity for semantic label fallback under --enhanced_retrieval (<=0 disables)")
    parser.add_argument("--clean_prior", action="store_true",
                        help="v0.8 de-poisoned visual-first prior: remove misleading 10m within-reach flags, suppress one-sided distance biases, compact counting hints")
    parser.add_argument("--prior_first_prompt", action="store_true",
                        help="ablation only: keep the v0.7 prior-first MC template while using --clean_prior prior content "
                             "(isolates the template from the prior content)")
    parser.add_argument("--typed_prior", action="store_true",
                        help="ablation only, NOT part of the evaluated configuration: under --clean_prior, bearing/direction "
                             "questions keep the v0.7 prior-first treatment. It looked better on the 521-question dev subset "
                             "but was worse than plain v0.8 on 478 held-out questions (-1.98pp on the 303 bearing questions), "
                             "so it is off by default")
    parser.add_argument("--cot", action="store_true",
                        help="allow concise greedy step-by-step reasoning before Final Answer: X (use with --max_new_tokens >= 256)")
    parser.add_argument("--qct_specialist", action="store_true",
                        help="ablation only, NOT part of the evaluated configuration: 3D-clustered counting specialist "
                             "(36 frames @ 896 px, temporal peaks, 3D instance deduplication) on counting questions. "
                             "It was +2.2pp (not significant) over the general path on the 461 counting questions it was "
                             "tuned on and level with it (-0.7pp, p = 0.87) on the 288 counting questions of four full-set "
                             "shards, so it is off by default")
    parser.add_argument("--qct_visual_marks", action="store_true",
                        help="draw numbered 3D-cluster bounding boxes (#1, #2, ...) on counting keyframes under --qct_specialist")
    parser.add_argument("--qct_image_size", type=int, default=896,
                        help="image longest-side resolution for counting questions under --qct_specialist")
    parser.add_argument("--qct_max_keyframes", type=int, default=36,
                        help="frame budget for counting questions under --qct_specialist")
    parser.add_argument("--qct_cluster_radius", type=float, default=1.2,
                        help="3D world-space merge radius (m) for counting instance clustering")
    parser.add_argument("--prompt_temporal_history", action="store_true",
                        help="P0 (experimental): for past-moment questions, append the matched objects' "
                             "bearings at their own observation times (from per-observation p_cam) to the "
                             "prior, so the answer can be anchored at the event time instead of t_q. "
                             "Untested on the full set; off by default.")
    parser.add_argument("--count_extrapolate", action="store_true",
                        help="P1 (experimental): on counting questions, state the frame set's actual time "
                             "coverage/spacing and allow a rhythm-based extrapolation (what is directly "
                             "countable is a lower bound; events between frames are invisible). "
                             "Untested on the full set; off by default.")
    parser.add_argument("--prompt_object_relations", action="store_true",
                        help="P4 (experimental): on relative-position / distance-comparison questions, add "
                             "the matched objects' pairwise distances from the graph's co-observation "
                             "'near' edges. Untested; off by default.")
    parser.add_argument("--prompt_discovery_order", action="store_true",
                        help="P5 (experimental): on landmark/event ordering questions, add a line with "
                             "when each matched class was first seen. Untested; off by default.")
    parser.add_argument("--prompt_node_ids", action="store_true",
                        help="P6 (experimental): list prior items in first-seen order with their entity "
                             "node ids (ids are assigned in first-detection order, verified concordant "
                             "with first-seen times), so any ordering question can read discovery order "
                             "directly. Untested; off by default.")
    parser.add_argument("--time_view_prior", action=argparse.BooleanOptionalAction, default=False,
                        help="Include elapsed time and reference-view instructions for spatial questions.")
    parser.add_argument("--event_time_anchor", action="store_true",
                        help="P7 (experimental): on past-event questions whose moment the graph can pin "
                             "down (a visited place, or an object's own observations), render the prior's "
                             "bearings/distances from the observation nearest that moment instead of the "
                             "t_q projection. Same template, only the numbers change. Untested; off by "
                             "default.")
    parser.add_argument("--clip_label_queries", action="store_true",
                        help="Score CLIP frame reranking against the question plus one short 'a photo of "
                             "<label>' query per parsed/option-matched label (best query wins) instead of "
                             "one concatenated question+options string, 48.3%% of which exceeds CLIP's "
                             "77-token limit. Measured (Qwen3-VL-8B, 512 px, debias on): sample64 +0.55 "
                             "pp, held-out 100 videos +0.46 pp, pooled +0.49 pp (+40/-28, p=0.18). Off "
                             "by default; not part of the reported configuration.")
    parser.add_argument("--count_logit_center", action="store_true",
                        help="use leave-one-video-out mean logit calibration on the complete Qwen "
                             "evaluation. For sharding use the public --merge-shards workflow.")
    parser.add_argument("--count_letter_debias", action="store_true",
                        help="Correct the VLM's letter-position bias on five-option number-word counting "
                             "questions via the first-step option logits (A..E). The five letter utilities "
                             "are fitted on this run's own predicted letters; answer keys never enter the "
                             "fit, and only number-word counting questions are touched. Measured effect on "
                             "UCS-Bench v20 full set: COUNT 36.66%% -> 41.08%% (+4.4pp, +194/-92, McNemar "
                             "p<1e-4, every row corrected with parameters fitted on videos it does not "
                             "belong to), benchmark 48.02%% -> 49.25%%. Zero extra forward passes. Needs a "
                             "generator with single-token A..E (Qwen3-VL); off by default.")
    parser.add_argument("--count_retrieval_bypass", action="store_true",
                        help="Counting questions (the parser's wants_count gate) skip the object retrieval and are "
                             "answered from the chronological frames: recent anchors + temporal backbone + "
                             "CLIP-reranked fill, no graph keyframes and no appearance windows; the prior keeps "
                             "the ego trajectory summary. Measured on UCS-Bench v20 (Qwen3-VL-8B, the 2245 "
                             "counting questions, debias refitted over the whole run on both sides): COUNT "
                             "40.85%% -> 40.45%% (-0.40pp, 74/65, McNemar p=0.50), benchmark 49.26%% -> "
                             "49.15%%; before any debias 36.26%% -> 35.68%% (-0.58pp, p=0.27). The graph "
                             "keyframes are what helps: without them the 1162 questions that were shown them "
                             "lose 1.46pp, the Object Category Recall counting questions 5.16pp (p=0.008). "
                             "Zero-retrieval counting questions scoring above matched ones is a property of "
                             "those questions, not a gain this switch unlocks. Exclusive with "
                             "--qct_specialist, which clusters the retrieved nodes. Off by default; not part "
                             "of the reported configuration.")

    parser.add_argument("--max_new_tokens", type=int, default=32)
    parser.add_argument("--max_image_size", type=int, default=512)
    parser.add_argument("--internvl_image_size", type=int, default=448)

    parser.add_argument("--from_perception", action="store_true", default=True)
    parser.add_argument("--frames_root", default="/data/ywang/dataset/SpatialMemory/data_frames_1fps")
    parser.add_argument("--video_root", default="")
    parser.add_argument("--perception_work_root", default="runs/ucsbench_perception_graphs")
    parser.add_argument("--rebuild_perception_graph", action="store_true")

    parser.add_argument("--perception_device", default="cuda")
    parser.add_argument("--max_perception_frames", type=int, default=0)

    parser.add_argument("--depth_backend", choices=["da3", "scal3r"], default="da3")
    parser.add_argument("--da3_model_id", default="depth-anything/DA3NESTED-GIANT-LARGE-1.1")
    parser.add_argument("--da3_process_res", type=int, default=504)

    parser.add_argument("--scal3r_config", default="")
    parser.add_argument("--scal3r_checkpoint", default="")
    parser.add_argument("--precomputed_scal3r_root", default="")

    parser.add_argument("--yolo_weights", default="/data/ywang/my_projects/VideoUnderstanding/Directme/ckpts/yolo/yolov8m-worldv2.pt")
    parser.add_argument("--classes_file", default="/data/ywang/my_projects/VideoUnderstanding/Directme/directme/perception/adapters/Object.yaml")
    parser.add_argument("--class_limit", type=int, default=300)
    parser.add_argument("--score_threshold", type=float, default=0.15)
    parser.add_argument("--detection_stride", type=int, default=1)

    parser.add_argument("--use_sam2", action="store_true", default=True)
    parser.add_argument("--sam2_checkpoint", default="/data/ywang/my_projects/VideoUnderstanding/Directme/ckpts/sam2/sam2.1_hiera_base_plus.pt")

    parser.add_argument("--sam2_config", default="configs/sam2.1/sam2.1_hiera_b+.yaml")
    parser.add_argument("--disable_scene_tag", action="store_true")
    parser.add_argument("--input_fps", type=float, default=1.0)

    args = parser.parse_args()
    if args.count_logit_center:
        if args.mode != "qwen":
            parser.error("--count_logit_center requires --mode qwen")
        args.count_letter_debias = True
    if args.count_retrieval_bypass and args.qct_specialist:
        parser.error("--count_retrieval_bypass skips the retrieval that --qct_specialist clusters; pass one of the two")
    clip_device = "cuda" if torch.cuda.is_available() else "cpu"
    clip_model, clip_processor = load_clip(
        "/data/ywang/my_projects/VideoUnderstanding/Directme/ckpts/clip-vit-base-patch32",
        device=clip_device,
    )

    video2qas = load_qa_items_from_dir(args.qa_dir)

    overall = EvalResult()
    by_qtype = defaultdict(EvalResult)
    by_category = defaultdict(EvalResult)
    by_subcategory = defaultdict(EvalResult)
    by_category_subcategory = defaultdict(EvalResult)

    details = []

    # Build the VLM/generator ONCE and swap the graph per video. Rebuilding
    # DirectMe inside the loop re-loaded the full VLM weights for every video,
    # which dominated wall-clock time on multi-video runs.
    dm = build_directme(
        mode=args.mode,
        model_path=args.model_path,
        device_map=args.device_map,
        graph=None,
        max_new_tokens=args.max_new_tokens,
        max_image_size=args.max_image_size,
        internvl_image_size=args.internvl_image_size,
    )

    for video_uid, qa_items in video2qas.items():
        if args.from_perception:
            try:
                graph, graph_json = build_graph_from_perception_for_uid(args, video_uid)
            except Exception as e:
                print(f"[WARN] perception graph failed for video_uid={video_uid}: {e}")
                continue
        else:
            graph_json = find_graph_for_uid(args.graph_root, video_uid)

            if graph_json is None:
                print(f"[WARN] graph not found for video_uid={video_uid}")
                continue

            graph = load_graph(graph_json, None)

            print(f"\n[VIDEO] {video_uid}")
            print(f"[GRAPH] {graph_json}")

        if graph_json is None:
            print(f"[WARN] graph not found for video_uid={video_uid}")
            continue

        print(f"\n[VIDEO] {video_uid}")
        print(f"[GRAPH] {graph_json}")


        dm.graph = graph

        # Per-video CLIP feature caches so repeated queries on the same video
        # encode each frame / label at most once.
        video_img_cache: dict[str, torch.Tensor] = {}
        video_lbl_cache: dict[str, torch.Tensor] = {}

        items = [
            qa_to_item(
                qa,
                clip_model,
                clip_processor,
                clip_device,
                clip_top_k=args.max_keyframes,
                image_feat_cache=video_img_cache,
                label_feat_cache=video_lbl_cache,
            )
            for qa in qa_items
        ]

        batch_results = run_batch(
            dm,
            items,
            language=args.language,
            top_k=args.top_k,
            reachable_radius_m=args.reachable_radius,
            verbose=False,
            frames_root=None if args.no_frame_fallback else args.frames_root,
            input_fps=args.input_fps_for_fallback or args.input_fps,
            min_keyframes=args.min_keyframes,
            strict_causal=not args.no_strict_causal,
            soft_scoring=not args.no_soft_scoring,
            enhanced_retrieval=args.enhanced_retrieval,
            temporal_backbone_ratio=args.temporal_backbone_ratio,
            semantic_label_sim=args.semantic_label_sim,
            clean_prior=args.clean_prior,
            prior_first_prompt=args.prior_first_prompt,
            typed_prior=args.typed_prior,
            clip_label_queries=args.clip_label_queries,
            cot=args.cot,
            qct_specialist=args.qct_specialist,
            qct_visual_marks=args.qct_visual_marks,
            qct_image_size=args.qct_image_size,
            qct_max_keyframes=args.qct_max_keyframes,
            qct_cluster_radius=args.qct_cluster_radius,
            count_letter_debias=args.count_letter_debias,
            temporal_history=args.prompt_temporal_history,
            count_extrapolate=args.count_extrapolate,
            object_relations=args.prompt_object_relations,
            discovery_order=args.prompt_discovery_order,
            node_ids=args.prompt_node_ids,
            event_time_anchor=args.event_time_anchor,
            time_view_prior=args.time_view_prior,
            count_retrieval_bypass=args.count_retrieval_bypass,
        )

        qa_by_qid = {qa.qid: qa for qa in qa_items}

        for result in batch_results:
            qid = result.get("qid")
            qa = qa_by_qid.get(str(qid))
            if qa is None:
                continue

            pred = result.get("predicted_label")
            gt = qa.answer_label
            ok = pred == gt

            overall.add(ok)
            by_qtype[qa.qtype].add(ok)
            by_category[qa.category].add(ok)
            by_subcategory[qa.subcategory].add(ok)
            by_category_subcategory[f"{qa.category} || {qa.subcategory}"].add(ok)

            details.append({
                "video_uid": qa.video_uid,
                "qid": qa.qid,
                "question": qa.question,
                "options": qa.options,
                "answer_label": gt,
                "predicted_label": pred,
                "is_correct": ok,
                "raw_answer": result.get("raw_answer"),
                "num_keyframes": result.get("num_keyframes", 0),
                "qtype": qa.qtype,
                "category": qa.category,
                "subcategory": qa.subcategory,
                "matched_count": result.get("matched_count"),
                "reachable_count": result.get("reachable_count"),
                "num_graph_keyframes": result.get("num_graph_keyframes", 0),
                "num_fallback_keyframes": result.get("num_fallback_keyframes", 0),
                "zero_retrieval": result.get("zero_retrieval", False),
                "count_bypass": result.get("count_bypass", False),
                "spatial_items": result.get("spatial_items", []),
                "graph_json": graph_json,
                "letter_logits": result.get("letter_logits"),
            })

            print(
                f"[{qa.qid}] pred={pred} gt={gt} "
                f"correct={ok} overall={overall.acc:.2%}"
            )

    # Letter-position debiasing of number-word counting answers: fitted on this
    # run's own predicted letters (answer keys never enter the fit) and applied
    # once the whole run is available. Rewrites predicted_label/is_correct on
    # scored rows (originals kept as *_nodebias) and recomputes the summaries.
    debias_meta = None
    if args.count_letter_debias:
        from directme.eval.count_debias import apply_count_letter_debias

        if args.count_logit_center:
            from directme.eval.count_center import apply_count_center
            from directme.eval.count_debias import five_number_options
            from directme.retrieval.query_parser import parse_query

            if len(details) != sum(map(len, video2qas.values())):
                raise ValueError("Refusing to calibrate an incomplete evaluation")
            for row in details:
                eligible = (five_number_options(row["options"]) is not None
                            and parse_query(row["question"]).wants_count)
                if eligible != (row.get("letter_logits") is not None):
                    raise ValueError(f"Unexpected count score coverage: {row['qid']}")
            debias_meta = apply_count_center(details)
        else:
            debias_meta = apply_count_letter_debias(details)
        overall = EvalResult()
        by_qtype = defaultdict(EvalResult)
        by_category = defaultdict(EvalResult)
        by_subcategory = defaultdict(EvalResult)
        by_category_subcategory = defaultdict(EvalResult)
        for r in details:
            if r.get("is_correct") is None:
                continue
            ok = bool(r["is_correct"])
            overall.add(ok)
            by_qtype[r["qtype"]].add(ok)
            by_category[r["category"]].add(ok)
            by_subcategory[r["subcategory"]].add(ok)
            by_category_subcategory[f"{r['category']} || {r['subcategory']}"].add(ok)
        if args.count_logit_center:
            print(f"[center] {debias_meta['n_changed']} of {debias_meta['n_scored']} answers changed")
        elif debias_meta.get("applied"):
            print(f"[debias] letter utilities {debias_meta['beta']} on {debias_meta['n_scored']} "
                  f"count answers; {debias_meta['n_changed']} answers changed")
        else:
            print(f"[debias] not applied: {debias_meta.get('reason')}")

    output = {
        "overall": stat_dict(overall),
        "by_qtype": {k: stat_dict(v) for k, v in by_qtype.items()},
        "by_category": {k: stat_dict(v) for k, v in by_category.items()},
        "by_subcategory": {k: stat_dict(v) for k, v in by_subcategory.items()},
        "by_category_subcategory": {
            k: stat_dict(v) for k, v in by_category_subcategory.items()
        },
        "details": details,
        "count_letter_debias": debias_meta,

        "config": {
            "qa_dir": args.qa_dir,
            "graph_root": args.graph_root,
            "mode": args.mode,
            "model_path": args.model_path,
            "top_k": args.top_k,
            "reachable_radius": args.reachable_radius,
            "strict_causal": not args.no_strict_causal,
            "soft_scoring": not args.no_soft_scoring,
            "min_keyframes": args.min_keyframes,
            "frame_fallback": not args.no_frame_fallback,
            "count_retrieval_bypass": args.count_retrieval_bypass,
            "count_letter_debias": args.count_letter_debias,
            "count_logit_center": args.count_logit_center,
        },
    }

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"\n[FINAL] acc={overall.correct}/{overall.total} = {overall.acc:.2%}")
    print(f"[SAVE] {args.output}")


if __name__ == "__main__":
    main()
