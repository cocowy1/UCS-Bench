"""Single-frame online registration. Never bridge a failed seam with a guessed pose."""
from copy import copy
from pathlib import Path
from statistics import median

from directme.mapping.offline_engine import OfflineMappingEngine
from directme.perception.base import ChunkPerception


class LiveRegistration:
    def __init__(self, backend, config):
        self.backend = backend
        self.config = config
        self.segment = 0
        self.start = 0
        self.engine = self._new_engine()
        self.diagnostics = {}

    def _new_engine(self):
        cfg = copy(self.config)
        cfg.run_dir = str(Path(cfg.run_dir) / f"segment_{self.segment}")
        return OfflineMappingEngine(backend=self.backend, config=cfg)

    @property
    def chunk_reports(self):
        return self.engine.chunk_reports

    @property
    def store(self):
        return self.engine.store

    def process_chunk(self, frames, chunk_id):
        engine = self.engine
        # A large isolated step relative to recent motion requires a second fit.
        # Keep a floor for start/stop motion and respect stricter user limits.
        steps = [d for _, d in engine.pose_propagator.per_chunk_jump_m[-8:]]
        limit = min(self.config.mapping.max_per_frame_jump_m,
                    max(.9, min(2., 5 * median(steps))) if len(steps) >= 4 else 2.)
        engine.pose_propagator.max_per_frame_jump_m = limit
        self.diagnostics = dict(limit=round(limit, 3), attempts=0)
        frames = engine.prepare_frames(frames)
        shared = engine._frames_to_share(frames)
        initial = self.backend.process_chunk(frames, chunk_id, overlap_frames=shared)
        events = engine.commit_perception(frames, chunk_id, shared, initial)
        report = engine.chunk_reports[-1]
        if report.accepted or not (report.rejection_reason or "").startswith("translation_jump_"):
            return events

        # Re-estimate with a shorter baseline, using DA3's geometry-only path.
        # Never consume the current frame in the tracker twice.
        original = initial.frames[-1]
        self.diagnostics["rejected_step"] = report.rejection_reason
        tail = engine._shared_tail
        for size in (2, 1):
            if size >= len(tail):
                continue
            self.diagnostics["attempts"] += 1
            subset = tail[-size:]
            retry = self.backend.process_chunk([], chunk_id,
                overlap_frames=[t.frame for t in subset] + frames)
            current = retry.frames[-1]
            current.objects, current.scene_tag = original.objects, original.scene_tag
            current.frame.metadata = {**original.frame.metadata, **current.frame.metadata}
            engine._shared_tail = subset
            events = engine.commit_perception(frames, chunk_id, [t.frame for t in subset], retry)
            if engine.chunk_reports[-1].accepted:
                self.diagnostics["recovered"] = True
                return events
            engine._shared_tail = tail

        # No verified connection. Keep the RGB, depth and detections, but start
        # a separate coordinate system and graph, including for live questions.
        self.segment += 1
        self.start = frames[0].index
        self.engine = self._new_engine()
        self.diagnostics["split"] = True
        return self.engine.commit_perception(frames, chunk_id, [], ChunkPerception(chunk_id, [original]))
