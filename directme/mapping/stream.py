"""Produce committed analysis frames for an asynchronous consumer."""
import asyncio
from pathlib import Path


def live_backend(args):
    from examples.run_real_pipeline import build_real_backend
    from directme.perception.adapters.composed import ComposedRealBackend, UnifiedPerceptionBackend

    backend = build_real_backend(args)
    if not isinstance(backend, ComposedRealBackend):
        return backend
    # The basic backend pins each new chunk to the previous endpoint.
    # Reobserve the overlap for geometry only, keeping tracking strictly forward.
    return UnifiedPerceptionBackend(
        depth_backend="da3", depth=backend.depth, tracker=backend.tracker,
        min_pose_confidence=backend.min_pose_confidence,
        color_hist_bins=backend.color_hist_bins, scene_classifier=backend.scene_classifier)


async def map_stream(args, feed, folder):
    from directme.config import DirectMeConfig
    from directme.mapping.async_engine import AsyncIncrementalMapper
    from directme.mapping.offline_engine import OfflineMappingEngine
    from directme.mapping.analysis import analysis_frame
    from directme.perception.base import VideoFrame
    from examples.run_real_pipeline import build_toy_backend

    cfg = DirectMeConfig.from_yaml(args.config) if args.config else DirectMeConfig()
    cfg.run_dir = str(folder)
    if getattr(args, "seam_pnp", None) is not None:
        cfg.mapping.seam_pnp = args.seam_pnp
    if not args.config:
        cfg.mapping.retry_geometry = True
        cfg.mapping.valid_region_mask = not args.toy
        if not args.toy:
            cfg.mapping.voxel_size_m = .03
    if args.toy:
        frames, backend = build_toy_backend(folder)
    else:
        backend = live_backend(args)
    registration = None
    if args.chunk_size == 1 and getattr(backend, "sees_overlap_frames", False) and not args.toy:
        from directme.mapping.live_registration import LiveRegistration
        registration = LiveRegistration(backend, cfg)
        engine = registration
    else:
        engine = OfflineMappingEngine(backend=backend, config=cfg)

    sources = {}

    async def rejected(chunk, reason):
        feed.status = f"Rejected chunk {chunk}: {reason}"

    async def commit(chunk, events):
        active = registration.engine if registration else engine
        graph = active.graph.to_dict()
        fp, pose = active.committed_frames[-1]
        data = analysis_frame(graph, graph["metadata"]["ego_pose_timeline"][-1],
                              fp, pose, scale=active.committed_scale, synthetic=args.toy, dense=bool(registration))
        # Declare the policy even when disabled so new clients do not mask a
        # second time during raw A/B runs. Older snapshots use the JS fallback.
        data["quality"]["valid_region_mask"] = cfg.mapping.valid_region_mask
        if active.voxel_map is not None:
            from directme.mapping.analysis import fusion_snapshot
            data.update(fusion_snapshot(active.voxel_map, graph))
        if registration:
            data.update(segment=registration.segment, segmentTime=(fp.frame.index-registration.start)/args.fps)
            data["quality"]["registration"] = registration.diagnostics
        packed = None
        if feed.questions:
            packed = feed.questions.freeze(graph, sources)
        feed.publish(data, packed)

    async def publish_commit(chunk, events):
        try:
            await commit(chunk, events)
        except Exception as exc:
            feed.status = f"Error: {exc}"
            raise

    mapper = AsyncIncrementalMapper(engine, chunk_size=args.chunk_size,
                                    on_chunk_committed=publish_commit, on_chunk_rejected=rejected,
                                    swallow_chunk_failures=False)

    async def produce():
        if args.toy:
            for frame in frames:
                await mapper.submit(frame)
                await asyncio.sleep(0.5)
        else:
            root = Path(args.frames)
            if not root.is_dir():
                raise ValueError("Missing frames directory")
            feed.status = "Waiting for images"
            last = ""
            index = 0
            while True:
                files = sorted(p for p in root.iterdir() if p.name > last and
                               p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
                for path in files:
                    sources[index] = str(path.resolve())
                    await mapper.submit(VideoFrame(index, index / args.fps, str(path)))
                    last = path.name
                    index += 1
                if not args.watch:
                    break
                await asyncio.sleep(0.3)
        await mapper.close()

    await asyncio.gather(produce(), mapper.run())
