# DirectMe live map

From a source checkout with the video dependencies installed, run
`python -m directme.demo.online_web --toy --port 18766` and visit
http://127.0.0.1:18766/. For a remote machine forward that loopback port
over SSH. The toy feed needs no weights. For recorded replay, pass
`--replay-root PATH` containing an aligned.jsonl.gz file.

## Map an image folder

Use `python -m directme.demo.online_web --frames PATH --fps 1 --chunk-size 1`
with local depth and tracking checkpoints. Add `--watch` to follow new files.
Only run one mapping job per available GPU. Live registration can start
a new local segment when alignment fails. The map, surface and automatic
floor estimate then restart together. Leveling changes the display only.
Use the frame slider to inspect observations and switch between raw points
and the fused surface. The feed retains at most 120 commits.

For local questions add `--qwen MODEL_PATH`. For dataset questions also
pass `--qa-file PATH` with a matching video and timestamps, and use
1 fps frames named VIDEO/frame_NNNNNN.png. Optional `--library ROOT` expects
data_frames_1fps and either MC_QAs_v20 or data_v20 in ROOT. It builds up to
24 frames through the selected question and caches up to eight clips.
The viewer's clip answers are for inspection, not benchmark scores.

## Rebuild graphs

New mapping jobs keep disjoint detections with different IDs in the same
frame separate by default. To reproduce earlier association behavior set
`mapping.reject_disjoint_tracks: false`. The live viewer enables valid-region
masking for real input unless a config is supplied. Offline masking is
opt-in. Neither change rewrites existing v2 graphs.
