from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from directme.geometry.poses import SE3
from directme.mapping.scene_graph import EntityNode, SceneGraph
from directme.perception.color_attributes import normalize_color_name
from directme.retrieval.egocentric import (
    DEFAULT_LATERAL_TOLERANCE_RATIO,
    DEFAULT_REACHABLE_RADIUS_M,
    render_egocentric,
)
from directme.retrieval.query_parser import (
    EXTRA_QUERY_SYNONYMS,
    QueryIntent,
    _contains_term,
    expand_intent_labels,
    label_tokens_from_node_label,
    parse_query,
)
from directme.retrieval.reliability import keyframes_as_of, node_reliability, position_as_of


EGO_NODE_ID: str = "ego"

# Soft-scoring weights (v0.6). Instead of zeroing a node when its label/color
# does not match the parsed intent, we down-weight it by these factors and let
# it stay in the ranked candidate list. This is what fixes the "22.1% of
# questions retrieve zero keyframes" failure mode: an alias-table vocabulary
# mismatch (query "sofa" vs detector label "Couch") now yields weak-but-usable
# candidates rather than nothing at all.
LABEL_MISMATCH_WEIGHT: float = 0.15
COLOR_MISMATCH_WEIGHT: float = 0.40


@dataclass
class RetrievedItem:
    node: EntityNode
    score: float
    egocentric: dict[str, Any]
    # "matched" → label/color gates agree with the parsed question intent.
    # "fallback" → no node matched the intent; this is a weak generic
    # candidate returned so the MLLM still has *some* graph evidence. Fallback
    # items are excluded from ``total_matched_count`` (COUNT semantics).
    match_type: str = "matched"
    reliability: dict[str, Any] = field(default_factory=dict)
    # Causal keyframe candidates for this item (see RetrievedContext.keyframes).
    keyframes: list[str] = field(default_factory=list)


@dataclass
class RetrievedContext:
    """The minimal subgraph + supporting keyframes returned to online QA."""

    question: str
    intent: QueryIntent
    current_pose: SE3
    items: list[RetrievedItem] = field(default_factory=list)
    ego_edges: list[dict[str, Any]] = field(default_factory=list)
    reachable_radius_m: float = DEFAULT_REACHABLE_RADIUS_M

    total_matched_count: int = 0
    total_matched_node_ids: list[str] = field(default_factory=list)
    total_matched_labels: list[str] = field(default_factory=list)
    ego_pose_timeline: list[dict[str, Any]] = field(default_factory=list)
    place_visit_timeline: list[dict[str, Any]] = field(default_factory=list)

    @property
    def count(self) -> int:
        if self.total_matched_count:
            return self.total_matched_count
        return sum(
            1 for item in self.items if item.match_type == "matched"
        )

    @property
    def reachable_count(self) -> int:
        return sum(1 for item in self.items if item.egocentric.get("reachable"))

    @property
    def keyframes(self) -> list[str]:
        paths: list[str] = []
        for item in self.items:
            item_paths = item.keyframes or item.node.keyframes
            for path in item_paths:
                if path and path not in paths:
                    paths.append(path)
        return paths


def _contains_label_token(text: str, label: str) -> bool:
    label_norm = label.lower().strip()
    if not label_norm:
        return False
    if re.search(r"[一-鿿]", label_norm):
        return label_norm in text
    pieces = [re.escape(p) for p in re.split(r"\s+", label_norm) if p]
    if not pieces:
        return False
    pattern = r"(?<![a-z0-9])" + r"\s+".join(pieces) + r"(?![a-z0-9])"
    return re.search(pattern, text) is not None


def _normalize_room_token(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip().lower().replace(" ", "_").replace("-", "_")


def _truncate_timeline(timeline: list[dict[str, Any]], as_of_timestamp: float) -> list[dict[str, Any]]:
    """Keep only records at/before the question time (causal semantics)."""
    out = []
    for rec in timeline:
        if not isinstance(rec, dict):
            continue
        try:
            ts = float(rec.get("timestamp", 0.0))
        except (TypeError, ValueError):
            continue
        if ts <= as_of_timestamp:
            out.append(rec)
    return out


def summarize_ego_trajectory(
    ego_pose_timeline: list[dict[str, Any]],
    place_visit_timeline: list[dict[str, Any]] | None = None,
    max_segments: int = 5,
) -> str:
    """Build a compact causal summary of the camera wearer's 3D motion up to t_q.

    Uses only the already-truncated ``ego_pose_timeline`` (each entry has
    ``timestamp`` and ``T_world_from_camera`` or ``translation``). Camera
    convention: +x right, +y down, +z forward in the camera frame.
    """
    if not ego_pose_timeline or len(ego_pose_timeline) < 2:
        return ""

    pts: list[tuple[float, np.ndarray, np.ndarray | None]] = []
    for rec in ego_pose_timeline:
        try:
            ts = float(rec.get("timestamp", 0.0))
        except (TypeError, ValueError):
            continue
        T = rec.get("T_world_from_camera")
        if T is not None and len(T) == 4:
            M = np.asarray(T, dtype=np.float64)
            pos = M[:3, 3]
            fwd = M[:3, 2]  # camera +z in world coordinates
            pts.append((ts, pos, fwd))
        elif rec.get("translation") is not None:
            pos = np.asarray(rec["translation"], dtype=np.float64)
            pts.append((ts, pos, None))

    if len(pts) < 2:
        return ""

    pts.sort(key=lambda x: x[0])
    total_path = 0.0
    for i in range(1, len(pts)):
        step = float(np.linalg.norm(pts[i][1] - pts[i - 1][1]))
        if step < 10.0:  # ignore single-frame glitch jumps
            total_path += step

    t0, p0, f0 = pts[0]
    t1, p1, f1 = pts[-1]
    net_disp = float(np.linalg.norm(p1 - p0))

    lines = [
        f"Ego trajectory (0..{t1:.0f}s): total path ~{total_path:.1f}m, "
        f"net displacement from start ~{net_disp:.1f}m."
    ]

    # Segment-level motion & yaw-turn summary (in XZ horizontal plane: +x right, +z forward).
    n_seg = min(max_segments, max(1, len(pts) // 8))
    if n_seg >= 2:
        seg_edges = [int(round(i * (len(pts) - 1) / n_seg)) for i in range(n_seg + 1)]
        seg_descs: list[str] = []
        for s_i in range(n_seg):
            a = pts[seg_edges[s_i]]
            b = pts[seg_edges[s_i + 1]]
            dt_a, pa, fa = a
            dt_b, pb, fb = b
            dist = float(np.linalg.norm(pb - pa))
            turn_txt = ""
            if fa is not None and fb is not None:
                # Project forward vectors onto XZ plane (y is down).
                # Right-handed rotation around +y (down): turning right rotates
                # +z toward +x, so cross_y = fa_z*fb_x - fa_x*fb_z > 0 is RIGHT.
                a_xz = np.array([fa[0], fa[2]], dtype=np.float64)
                b_xz = np.array([fb[0], fb[2]], dtype=np.float64)
                na, nb = np.linalg.norm(a_xz), np.linalg.norm(b_xz)
                if na > 1e-4 and nb > 1e-4:
                    a_xz /= na
                    b_xz /= nb
                    dot = float(np.clip(a_xz[0] * b_xz[0] + a_xz[1] * b_xz[1], -1.0, 1.0))
                    cross_y = float(a_xz[1] * b_xz[0] - a_xz[0] * b_xz[1])
                    deg = math.degrees(math.atan2(cross_y, dot))
                    if abs(deg) >= 25.0:
                        turn_txt = f", turned {'right' if deg > 0 else 'left'} ~{abs(deg):.0f} deg"
                    else:
                        turn_txt = ", kept heading"
            seg_descs.append(f"{dt_a:.0f}-{dt_b:.0f}s: moved {dist:.1f}m{turn_txt}")
        lines.append("Motion segments: " + "; ".join(seg_descs) + ".")

    if place_visit_timeline:
        places: list[str] = []
        for rec in place_visit_timeline:
            tag = str(rec.get("scene_tag") or rec.get("place_id") or "").strip()
            if tag and tag.lower() != "unknown" and (not places or places[-1] != tag):
                places.append(tag)
        if places:
            lines.append("Visited areas: " + " -> ".join(places[-8:]) + ".")

    return "\n".join(lines)


class GraphRetriever:
    def __init__(
        self,
        graph: SceneGraph,
        reachable_radius_m: float = DEFAULT_REACHABLE_RADIUS_M,
        lateral_tolerance_ratio: float = DEFAULT_LATERAL_TOLERANCE_RATIO,
        count_all_matches: bool = True,
        allow_unlabeled_fallback: bool = False,   # Change A: whole-graph fallback disabled by default
        strict_causal: bool = True,
        soft_scoring: bool = True,
        vocab_match: bool = False,
    ):
        self.graph = graph
        self.reachable_radius_m = reachable_radius_m
        self.lateral_tolerance_ratio = lateral_tolerance_ratio
        self.count_all_matches = count_all_matches
        self.allow_unlabeled_fallback = allow_unlabeled_fallback
        # strict_causal=True (v0.6 default): the question timestamp filters
        # *everything* — node existence, the position used for egocentric
        # rendering, keyframe candidates, and the ego/place timelines. The
        # legacy mode only filtered node existence and rendered the node's
        # final (post-t_q) anchor, leaking future observations.
        self.strict_causal = strict_causal
        # soft_scoring=True (v0.6 default): label/color mismatches down-weight
        # instead of zeroing candidates (see LABEL_MISMATCH_WEIGHT).
        self.soft_scoring = soft_scoring
        # vocab_match=True (v0.7): match directly against the graph's actual
        # Objects365 label vocabulary + expanded aliases + optional option/CLIP
        # semantic labels to eliminate false zero-retrieval.
        self.vocab_match = vocab_match

    def retrieve(
        self,
        question: str,
        current_pose: SE3,
        top_k: int = 8,
        language: str | None = None,
        as_of_timestamp: float | None = None,     # Change A: timestamp filtering for online QA
        options_text: str | None = None,
        semantic_labels: list[str] | None = None,
    ) -> RetrievedContext:
        """Retrieve from the scene graph.

        Parameters
        ----------
        as_of_timestamp : float | None
            If provided, only information observed at/before this time is
            used. Under ``strict_causal`` this covers node existence
            (``first_seen``), positions, keyframes, and timelines; otherwise
            (legacy) it only filters node existence. ``None`` degrades to
            offline retrieval (all nodes, full history).
        allow_unlabeled_fallback : bool
            Whether to fall back to all candidate nodes when both
            ``intent.labels`` and ``intent.colors`` are empty. Defaults to
            False: an empty intent yields an empty match, instead of treating
            all 128 graph nodes as "matched".
        options_text : str | None
            Optional concatenated multiple-choice options text. When
            ``vocab_match=True``, candidate objects named in the options are
            also matched (tagged ``option_match``) so recall questions whose
            question stem names no objects still retrieve relevant graph nodes.
        semantic_labels : list[str] | None
            Optional list of graph ``semantic_label`` strings matched
            semantically (e.g. via CLIP text-to-label similarity) when lexical
            matching finds nothing; tagged ``semantic_match``.
        """
        intent = parse_query(question, language=language)

        # ── Change A: filter the candidate node pool by timestamp ──
        if as_of_timestamp is not None:
            t_q = float(as_of_timestamp)
            if self.strict_causal:
                candidate_nodes = [
                    n for n in self.graph.nodes.values()
                    if n.first_seen is not None and float(n.first_seen) <= t_q
                ]
            else:
                candidate_nodes = [
                    n for n in self.graph.nodes.values()
                    if n.observations and float(n.observations[0].timestamp) <= t_q
                ]
        else:
            t_q = None
            candidate_nodes = list(self.graph.nodes.values())
        # ─────────────────────────────────────────────────────────────────────

        # Precompute per-query vocabulary match sets once (O(|unique_labels|)).
        q_lower = question.lower()
        opt_lower = (options_text or "").lower()
        sem_set = {s.lower().strip() for s in (semantic_labels or []) if s}
        expanded_intent_tokens = (
            expand_intent_labels(intent.labels) if self.vocab_match else []
        )
        # Also detect extra synonyms (man/woman/worker->person, plant->potted plant, ...)
        extra_q_targets: set[str] = set()
        extra_opt_targets: set[str] = set()
        if self.vocab_match:
            for target_cls, syns in EXTRA_QUERY_SYNONYMS.items():
                if any(_contains_term(q_lower, s) for s in syns):
                    extra_q_targets.add(target_cls)
                elif opt_lower and any(_contains_term(opt_lower, s) for s in syns):
                    extra_opt_targets.add(target_cls)

        # Cache per unique semantic_label so scoring 2,000+ nodes stays instant.
        label_match_cache: dict[str, str | None] = {}
        if self.vocab_match:
            opt_intent = parse_query(options_text, language=language) if options_text else None
            opt_expanded = expand_intent_labels(opt_intent.labels) if opt_intent else []
            for raw_lbl in {n.semantic_label for n in candidate_nodes}:
                lbl_l = (raw_lbl or "").lower().strip()
                node_toks = label_tokens_from_node_label(raw_lbl)
                # 1. Direct question match: expanded intent, extra synonyms, or node label token in question.
                hit_q = (
                    any(_contains_label_token(lbl_l, tok) for tok in expanded_intent_tokens)
                    or any(_contains_label_token(lbl_l, tgt) for tgt in extra_q_targets)
                    or any(_contains_term(q_lower, tok) for tok in node_toks)
                )
                if hit_q:
                    label_match_cache[raw_lbl] = "matched"
                    continue
                # 2. Option-text match (for Object Category Recall etc.)
                if opt_lower:
                    hit_opt = (
                        any(_contains_label_token(lbl_l, tok) for tok in opt_expanded)
                        or any(_contains_label_token(lbl_l, tgt) for tgt in extra_opt_targets)
                        or any(_contains_term(opt_lower, tok) for tok in node_toks)
                    )
                    if hit_opt:
                        label_match_cache[raw_lbl] = "option_match"
                        continue
                # 3. External semantic match (e.g. CLIP text-to-label)
                if lbl_l in sem_set:
                    label_match_cache[raw_lbl] = "semantic_match"
                    continue
                label_match_cache[raw_lbl] = None

        has_query_label_target = bool(
            intent.labels
            or extra_q_targets
            or any(v == "matched" for v in label_match_cache.values())
        )

        scored: list[tuple[float, EntityNode, str]] = []  # (score, node, match_kind)
        for node in candidate_nodes:
            score, match_kind = self._score_node(
                node,
                intent,
                as_of_timestamp=t_q,
                vocab_hit=label_match_cache.get(node.semantic_label) if self.vocab_match else None,
                has_query_label_target=has_query_label_target,
            )
            if score > 0:
                scored.append((score, node, match_kind))

        # ── Change A: disable whole-graph fallback (the old code returned every node, breaking COUNT) ──
        if not scored and not intent.labels and not intent.colors and self.allow_unlabeled_fallback:
            scored = [(0.1, node, "fallback") for node in candidate_nodes]
        # ─────────────────────────────────────────────────────────────────────

        scored_sorted = sorted(scored, key=lambda x: x[0], reverse=True)
        matched = [(s, n, mk) for s, n, mk in scored_sorted if mk == "matched"]
        aux_matched = [(s, n, mk) for s, n, mk in scored_sorted if mk in ("option_match", "semantic_match")]
        weak = [(s, n, mk) for s, n, mk in scored_sorted if mk == "fallback"]

        positive = matched if matched else aux_matched
        # When both direct question matches and option matches exist, prefer
        # direct matches first, then fill remaining top_k slots with option matches.
        if matched and aux_matched:
            positive_pool = matched + aux_matched
        else:
            positive_pool = positive

        if self.count_all_matches:
            # For COUNT semantics only count direct question matches (or
            # option/semantic matches when not a counting question).
            count_pool = matched if (matched or intent.wants_count) else aux_matched
            total_matched_count = len(count_pool)
            total_matched_node_ids = [node.node_id for _s, node, _mk in count_pool]
            total_matched_labels = sorted({node.semantic_label.lower() for _s, node, _mk in count_pool})
        else:
            total_matched_count = 0
            total_matched_node_ids = []
            total_matched_labels = []

        # Ranked selection: prefer positive matches; fall back to weak candidates
        # when nothing matched positively.
        selected = positive_pool[:top_k] if positive_pool else weak[:top_k]

        items: list[RetrievedItem] = []
        ego_edges: list[dict[str, Any]] = []
        for score, node, match_type in selected:
            reliability = node_reliability(node, as_of_timestamp=t_q)

            if t_q is not None and self.strict_causal:
                p_override = position_as_of(node, t_q)
                item_keyframes = keyframes_as_of(node, t_q)
            else:
                p_override = None
                item_keyframes = list(node.keyframes)

            ego = render_egocentric(
                node,
                current_pose,
                language=intent.language,
                reachable_radius_m=self.reachable_radius_m,
                lateral_tolerance_ratio=self.lateral_tolerance_ratio,
                p_world_override=p_override,
            )
            items.append(
                RetrievedItem(
                    node=node,
                    score=score,
                    egocentric=ego,
                    match_type=match_type,
                    reliability=reliability,
                    keyframes=item_keyframes,
                )
            )
            ego_edges.append(
                {
                    "source": EGO_NODE_ID,
                    "target": node.node_id,
                    "relation": ego["relation"],
                    "distance_m": ego["distance_m"],
                    "reachable": ego["reachable"],
                    "reference_frame": "Current_Camera",
                }
            )

        ego_pose_timeline = list(self.graph.metadata.get("ego_pose_timeline", []))
        place_visit_timeline = list(self.graph.metadata.get("place_visit_timeline", []))
        if t_q is not None and self.strict_causal:
            ego_pose_timeline = _truncate_timeline(ego_pose_timeline, t_q)
            place_visit_timeline = _truncate_timeline(place_visit_timeline, t_q)

        return RetrievedContext(
            question=question,
            intent=intent,
            current_pose=current_pose,
            items=items,
            ego_edges=ego_edges,
            reachable_radius_m=self.reachable_radius_m,
            total_matched_count=total_matched_count,
            total_matched_node_ids=total_matched_node_ids,
            total_matched_labels=total_matched_labels,
            ego_pose_timeline=ego_pose_timeline,
            place_visit_timeline=place_visit_timeline,
        )

    def empty_context(
        self,
        question: str,
        current_pose: SE3,
        intent: QueryIntent,
        as_of_timestamp: float | None = None,
    ) -> RetrievedContext:
        """A context with nothing retrieved: the ego/place timelines only.

        For a question that is answered from the chronological frames alone (the
        counting bypass). The timelines are cut at ``as_of_timestamp`` exactly
        as ``retrieve`` cuts them, so the ego trajectory summary is unchanged.
        """
        t_q = float(as_of_timestamp) if as_of_timestamp is not None else None
        ego_pose_timeline = list(self.graph.metadata.get("ego_pose_timeline", []))
        place_visit_timeline = list(self.graph.metadata.get("place_visit_timeline", []))
        if t_q is not None and self.strict_causal:
            ego_pose_timeline = _truncate_timeline(ego_pose_timeline, t_q)
            place_visit_timeline = _truncate_timeline(place_visit_timeline, t_q)

        return RetrievedContext(
            question=question,
            intent=intent,
            current_pose=current_pose,
            ego_pose_timeline=ego_pose_timeline,
            place_visit_timeline=place_visit_timeline,
        )

    def _score_node(
        self,
        node: EntityNode,
        intent: QueryIntent,
        as_of_timestamp: float | None = None,
        vocab_hit: str | None = None,
        has_query_label_target: bool = False,
    ) -> tuple[float, str]:
        """Score one node against the parsed intent.

        Returns ``(score, match_kind)`` where ``match_kind`` is one of
        ``"matched"``, ``"option_match"``, ``"semantic_match"``, or
        ``"fallback"``.
        """
        label_text = f"{node.semantic_label} {' '.join(node.aliases)}".lower()
        score = 0.0

        label_ok = True
        match_kind = "fallback"

        if self.vocab_match:
            if vocab_hit == "matched":
                score += 2.5
                match_kind = "matched"
            elif vocab_hit == "option_match":
                score += 1.6
                match_kind = "option_match"
            elif vocab_hit == "semantic_match":
                score += 1.4
                match_kind = "semantic_match"
            elif intent.labels:
                if any(_contains_label_token(label_text, label) for label in intent.labels):
                    score += 2.0
                    match_kind = "matched"
                else:
                    label_ok = False
                    if self.soft_scoring:
                        score += 0.1
                    else:
                        return 0.0, "fallback"
            else:
                label_ok = False
                if self.soft_scoring:
                    score += 0.1
        else:
            if intent.labels:
                if any(_contains_label_token(label_text, label) for label in intent.labels):
                    score += 2.0
                else:
                    label_ok = False
                    if self.soft_scoring:
                        score += 0.1  # weak base; multiplied down below
                    else:
                        return 0.0, "fallback"

        color_ok = True
        if intent.colors:
            node_color = (
                normalize_color_name(str(node.attributes.get("color")))
                if node.attributes.get("color")
                else None
            )
            if node_color in intent.colors:
                score += 1.5
                if self.vocab_match and match_kind == "fallback" and not has_query_label_target:
                    match_kind = "matched"
            else:
                color_ok = False
                if self.soft_scoring:
                    pass  # no bonus; multiplied down below
                else:
                    return 0.0, "fallback"

        if not self.vocab_match and not intent.labels and not intent.colors:
            score += 0.1

        if intent.rooms:
            node_scene_tag = _normalize_room_token(node.attributes.get("scene_tag"))
            node_place_id = _normalize_room_token(node.place_id)
            wanted = {_normalize_room_token(r) for r in intent.rooms}
            wanted.discard("")
            if wanted and (
                (node_scene_tag and node_scene_tag in wanted)
                or (node_place_id and node_place_id in wanted)
            ):
                score += 1.0
                if self.vocab_match and match_kind == "fallback":
                    match_kind = "matched"

        if as_of_timestamp is not None:
            n_obs = sum(
                1 for o in node.observations if float(o.timestamp) <= float(as_of_timestamp)
            )
        else:
            n_obs = len(node.observations)
        score += min(n_obs, 5) * 0.05

        # Soft down-weighting (v0.6): mismatches stay rankable but sink below
        # every positively-matched node; reliability further reorders within
        # each tier (down-weight only — never a hard filter).
        if self.soft_scoring:
            if not label_ok and match_kind == "fallback":
                score *= LABEL_MISMATCH_WEIGHT
            if not color_ok:
                # Under vocab_match, a noisy HSV color tag on a label-matched
                # object only softly down-weights it instead of turning it into
                # zero-retrieval.
                score *= 0.75 if (self.vocab_match and match_kind != "fallback") else COLOR_MISMATCH_WEIGHT
            rel = node_reliability(node, as_of_timestamp=as_of_timestamp)["reliability"]
            score *= 0.5 + 0.5 * float(rel)

        if not self.vocab_match:
            is_match = (
                label_ok
                and color_ok
                and bool(intent.labels or intent.colors or intent.rooms)
            )
            match_kind = "matched" if is_match else "fallback"

        return score, match_kind

    @staticmethod
    def render_summary(context: RetrievedContext) -> str:
        lines = [
            "[Graph Summary]",
            f"Question: {context.question}",
            f"Matched physical count: {context.count} (reachable: {context.reachable_count})",
            f"Reachable radius: {context.reachable_radius_m:.1f} m",
        ]
        for item in context.items:
            node = item.node
            ego = item.egocentric
            color = node.attributes.get("color", "unknown")
            rel = item.reliability.get("reliability") if item.reliability else None
            rel_txt = f"{rel:.2f}" if isinstance(rel, float) else "n/a"
            match_txt = "" if item.match_type == "matched" else " [weak match]"
            lines.append(
                "obj={node_id} | label={label} | color={color} | rel={rel} | dist={dist:.2f}m | "
                "reachable={reach} | reliability={relia}{weak} | where={where}".format(
                    node_id=node.node_id,
                    label=node.semantic_label,
                    color=color,
                    rel=ego["relation"],
                    dist=float(ego["distance_m"]),
                    reach=ego["reachable"],
                    relia=rel_txt,
                    weak=match_txt,
                    where=ego["natural_language"],
                )
            )
        if context.ego_edges:
            lines.append("[Ego edges]")
            for e in context.ego_edges:
                lines.append(
                    "  ({src}) --[{rel}, {d:.2f}m, reachable={r}]--> ({tgt})".format(
                        src=e["source"], rel=e["relation"], d=e["distance_m"],
                        r=e["reachable"], tgt=e["target"],
                    )
                )
        return "\n".join(lines)
