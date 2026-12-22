"""Answer from one immutable mapping commit and its observed source images."""
import json
import re
import threading
import time
import zlib
from pathlib import Path

from PIL import Image

from directme.demo.demo import DemoQwenVLGenerator
from directme.geometry.poses import SE3
from directme.mapping.scene_graph import SceneGraph
from directme.qa.prompts import DirectMePromptBuilder
from directme.retrieval.retriever import GraphRetriever


def freeze(graph, sources):
    paths = {p["frame_index"]: sources[p["frame_index"]]
             for p in graph["metadata"]["ego_pose_timeline"]}
    return zlib.compress(json.dumps([graph, paths], allow_nan=False).encode(), level=1)


def split_choice(text, options):
    """Keep the original output when a prediction cannot be parsed safely."""
    clean = text.strip().replace("**", "")
    match = re.match(r"^(?:(?:choice|answer|选项|答案)\s*[:：]\s*)?[(（]?([A-Z])(?=[\s.。:：)）、-]|$)",
                     clean, flags=re.I)
    if not match or match[1].upper() not in options:
        return None, clean
    rest = clean[match.end():].lstrip(" \n.。:：)）、-")
    return match[1].upper(), re.sub(r"^(?:evidence|reason|explanation|解释|依据|理由)\s*[:：]\s*",
                                     "", rest, flags=re.I).strip()


class Questions:
    freeze = staticmethod(freeze)

    def __init__(self, model_path):
        self.model_path = model_path
        self.model = None
        self.lock = threading.Lock()

    def answer(self, packed, question, options=None):
        with self.lock:
            start = time.monotonic()
            raw, paths = json.loads(zlib.decompress(packed))
            timeline = raw["metadata"]["ego_pose_timeline"]
            pose = timeline[-1]
            graph = SceneGraph.from_dict(raw)
            context = GraphRetriever(graph, strict_causal=True, vocab_match=True).retrieve(
                question, SE3.from_list(pose["T_world_from_camera"]),
                as_of_timestamp=pose["timestamp"], language="en")
            system, parts = DirectMePromptBuilder().build(context)
            system += "\nAlways respond in English, regardless of the question language. Use English for all explanations."
            allowed = {Path(path).resolve(): int(i) for i, path in paths.items()}
            selected = {pose["frame_index"]}
            for path in context.keyframes:
                index = allowed.get(Path(path).resolve())
                if index is not None:
                    selected.add(index)
                if len(selected) >= 6:
                    break
            for entry in reversed(timeline):
                if len(selected) >= 4:
                    break
                selected.add(entry["frame_index"])
            indices = sorted(selected)
            images = []
            for index in indices:
                with Image.open(paths[str(index)]) as image:
                    images.append(image.convert("RGB"))
            prompt = (f"Images in temporal order: frames {indices}. The last is the current view. "
                      "Do not invent missing evidence.\n" + parts[0]["text"])
            if options:
                prompt += ("\nRespond in two lines. First line: Choice: <one option letter>. "
                           "Second line: Evidence: <one or two short sentences in English>. "
                           "Explain the choice using specific visible objects or spatial relations in the supplied "
                           "images. Cite only supplied frame numbers. If evidence is insufficient, say so explicitly.")
            else:
                prompt += "\nAnswer in English only."
            if self.model is None:
                self.model = DemoQwenVLGenerator(
                    self.model_path, device_map="cuda:0", frame_budget=6,
                    max_new_tokens=160, max_image_size=512, load_in_4bit=False)
            def generate(text):
                response = self.model.answer_multimodal(system, text, images)
                if re.search(r"[\u3400-\u9fff\uf900-\ufaff]", response):
                    text += "\nUse English only. Translate any non-English wording into English."
                    response = self.model.answer_multimodal(system, text, images)
                    if re.search(r"[\u3400-\u9fff\uf900-\ufaff]", response):
                        raise RuntimeError("The model could not produce an English response.")
                return response, text

            answer, prompt = generate(prompt)
            extra = {}
            if options:
                choice, explanation = split_choice(answer, options)
                if choice and not explanation:
                    followup = (prompt.split("\nRespond in two lines.")[0] +
                                f"\nYour previous selection was {choice}. In English give only a brief "
                                "explanation based on visible evidence. State if the images are insufficient.")
                    explanation, followup = generate(followup)
                    extra["followup"] = followup
                extra.update(choice=choice, explanation=explanation)
            return dict(system=system, prompt=prompt, answer=answer, frames=indices, index=pose["frame_index"], **extra,
                        nodes=[item.node.node_id for item in context.items],
                        seconds=round(time.monotonic() - start, 2))
