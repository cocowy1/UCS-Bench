"""Causal surface fusion in the coordinate system of one registration segment."""
import numpy as np

from directme.perception.artifacts import _load_frame_rgb


STATIC_LABELS = {"wall", "floor", "ceiling", "window", "sink", "cabinet", "door", "desk",
                 "table", "sofa", "couch", "bed", "shelf", "oven", "refrigerator"}


class VoxelMap:
    def __init__(self, size):
        if not np.isfinite(size) or size <= 0:
            raise ValueError("voxel_size_m must be positive")
        self.size = size
        self.samples = np.empty((0, 6), np.float32)  # xyz, RGB
        self.keys = np.empty(0, np.int64)
        self.weights = np.empty(0, np.float32)
        self.misses = np.empty(0, np.uint8)
        self.removed = 0
        self.stats = {}
        self.free_nodes = set()

    def free_space(self, xyz, pose, K, depth):
        """Require the whole local depth neighborhood to see past a surface."""
        camera = (xyz - pose.translation) @ pose.rotation
        z = camera[:, 2]
        idx = np.flatnonzero(z > 1e-5)
        uv = camera[idx] @ K.T
        x, y = np.rint(uv[:, :2] / z[idx, None]).astype(np.int64).T
        h, w = depth.shape
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        idx, x, y = idx[inside], x[inside], y[inside]
        margin = np.maximum(2 * self.size, .05 * z[idx])
        free = np.zeros(len(xyz), bool)
        free[idx] = True
        for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
            d = depth[(y + dy).clip(0, h-1), (x + dx).clip(0, w-1)]
            free[idx] &= np.isfinite(d) & (d > z[idx] + margin)
        return free

    def integrate(self, fp, pose, scale, confidence, graph):
        self.free_nodes = set()
        self.stats = dict(merged=0, added=0, removed=0)
        nodes = list(graph.nodes.values())
        if fp.depth is None or fp.intrinsics is None or not confidence >= .5:
            self.misses.fill(0)
            return
        depth = fp.depth * scale
        K = np.asarray(fp.intrinsics)
        y, x = np.nonzero(np.isfinite(depth) & (depth > 0))
        uv = np.stack((x, y, np.ones(len(x))))
        camera = np.linalg.solve(K, uv) * depth[y, x]
        xyz = pose.transform_points(camera.T)
        if fp.frame.image_path or fp.frame.image is not None:
            rgb = np.asarray(_load_frame_rgb(fp.frame))
            pixels = uv if fp.image_to_depth is None else np.linalg.solve(fp.image_to_depth, uv)
            u, v = np.rint(pixels[:2]).astype(int)
            ok = (u >= 0) & (v >= 0) & (v < len(rgb)) & (u < rgb.shape[1])
            xyz, colors = xyz[ok], rgb[v[ok], u[ok]]
        else:
            colors = np.full(xyz.shape, 128, np.uint8)

        if nodes:
            empty = self.free_space(np.stack([n.p_world for n in nodes]), pose, K, depth)
            self.free_nodes = {n.node_id for n, vacant in zip(nodes, empty) if vacant}
        empty = self.free_space(self.samples[:, :3], pose, K, depth)
        misses = np.where(empty, self.misses + 1, 0)
        keep = misses < 2
        removed = int((~keep).sum())
        self.removed += removed
        old = self.samples[keep]
        # One vote per frame per cell, independent of distance and pixel density.
        cells = np.floor(xyz / self.size)
        # Pack signed grid coordinates for fast sorting without modulo collisions.
        valid = (np.abs(cells) < 2**20).all(axis=1)
        values = np.vstack((old, np.column_stack((xyz[valid], colors[valid])))).astype(np.float32)
        cells = cells[valid].astype(np.int64) + 2**20
        keys = (cells[:, 0] << 42) | (cells[:, 1] << 21) | cells[:, 2]
        unique, inv = np.unique(np.concatenate((self.keys[keep], keys)), return_inverse=True)
        self.keys = unique
        inv = inv.ravel()
        before, now = inv[:len(old)], inv[len(old):]
        count = np.bincount(now, minlength=len(unique))
        weights = np.zeros(len(unique), np.float32)
        weights[before] = self.weights[keep]
        self.misses = np.zeros(len(unique), np.uint8)
        self.misses[before] = misses[keep]
        self.misses[now] = 0
        votes = np.concatenate((self.weights[keep], 1. / count[now]))
        weights += count > 0
        self.samples = np.empty((len(unique), 6), np.float32)
        for i in range(6):
            self.samples[:, i] = np.bincount(inv, votes * values[:, i]) / weights
        self.weights = np.minimum(weights, 16)
        added = len(unique) - len(old)
        self.stats = dict(merged=int(np.count_nonzero(count))-added, added=added, removed=removed)

    def motion_candidate(self, graph, obj, point, index):
        if not obj.track_id or obj.score < .25 or obj.attributes.get("is_movable") is False:
            return None
        if obj.label.lower() in STATIC_LABELS and not obj.attributes.get("is_movable"):
            return None
        for node in graph.nodes.values():
            if node.node_id not in self.free_nodes or node.semantic_label != obj.label or not node.observations:
                continue
            last = node.observations[-1]
            gap = index - last.frame_index
            if last.track_id != obj.track_id or not 0 < gap <= graph.track_match_max_gap_frames:
                continue
            distance = np.linalg.norm(node.p_world - point)
            threshold = max(.15, 5*self.size)
            if last.pose_confidence < .5 or last.confidence < .25:
                continue
            if np.linalg.norm(point - last.p_world) <= threshold:
                continue
            if threshold < distance <= graph.track_match_max_jump_m * gap:
                return node
        return None

    def finish_frame(self, graph, index):
        for node in graph.nodes.values():
            if not node.observations:
                continue
            attr = node.attributes
            if node.observations[-1].frame_index == index:
                attr["free_views"] = 0
                attr["map_state"] = "moved" if attr.get("last_motion_frame") == index else "observed"
            elif node.semantic_label.lower() in STATIC_LABELS and not attr.get("is_movable"):
                attr["map_state"] = "unseen"
            elif attr.get("map_state") != "vacated":
                attr["free_views"] = attr.get("free_views", 0)+1 if node.node_id in self.free_nodes else 0
                attr["map_state"] = "vacated" if attr["free_views"] >= 2 else "unseen"
        graph.metadata["fusion"] = dict(self.stats, count=len(self.samples), size=self.size,
                                        removed_total=self.removed)
