"""Create a frozen count calibration file using only synthetic prompts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from directme.eval.eval_ucsbench import build_mc_prompt_with_prior
from directme.eval.stream_count import FrozenCount, synthetic_questions


def generate(model, seed=17):
    groups = {}
    for mode, frames in (("text", []), ("gray", [Image.new("RGB", (512, 384), (127,) * 3)])):
        rows = []
        for question, options in synthetic_questions(seed):
            prompt = build_mc_prompt_with_prior(
                question, options, "", timestamp_s=3,
                frame_timestamps_s=list(range(len(frames))), visual_first=True,
            )
            answer, scores = model.answer_multimodal("", prompt, frames, return_letter_scores=True)
            rows.append(dict(question=question, options=options, answer=answer, scores=scores))
        groups[mode] = rows
    prior = FrozenCount.from_probes(groups["text"], groups["gray"], seed)
    return dict(seed=seed, bias=prior.bias, **groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device-map", default="cuda")
    parser.add_argument("--seed", default=17, type=int)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    from directme.pipeline import QwenVLGenerator

    model = QwenVLGenerator(args.model, device_map=args.device_map, max_new_tokens=1, max_image_size=512)
    data = generate(model, args.seed)
    with args.out.open("x") as f:
        json.dump(data, f, allow_nan=False)
    print("Frozen A-E offsets", data["bias"])


if __name__ == "__main__":
    main()
