"""Score a local Grounding DINO checkpoint on the pole boxes using a text prompt."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import torch
from torchvision.ops import nms

from color_pole_replay import score_boxes


def load_grounded_detector(model_dir, prompt="pole. padded column.", threshold=.25):
    from transformers import GroundingDinoForObjectDetection, GroundingDinoProcessor

    torch.set_num_threads(2)
    processor = GroundingDinoProcessor.from_pretrained(model_dir, local_files_only=True, use_fast=True)
    model = GroundingDinoForObjectDetection.from_pretrained(
        model_dir, local_files_only=True, use_safetensors=True,
    ).eval()

    @torch.inference_mode()
    def detect(image):
        h, w = image.shape[:2]
        inputs = processor(images=cv2.cvtColor(image, cv2.COLOR_BGR2RGB), text=prompt,
                           size={"shortest_edge": 448, "longest_edge": 768}, return_tensors="pt")
        result = processor.post_process_grounded_object_detection(
            model(**inputs), input_ids=inputs.input_ids, threshold=threshold,
            text_threshold=.20, target_sizes=[(h, w)],
        )[0]
        boxes = result["boxes"]
        boxes[:, 0::2].clamp_(0, w)
        boxes[:, 1::2].clamp_(0, h)
        indices = nms(boxes, result["scores"], .40)
        proposals = []
        for (x1, y1, x2, y2), score in zip(boxes[indices].round().int().tolist(),
                                         result["scores"][indices].tolist()):
            if x2 > x1 and y2 > y1:
                proposals.append({"bbox": [x1, y1, x2-x1, y2-y1], "score": round(score, 4)})
        return proposals, None

    return detect


def run(args):
    detect = load_grounded_detector(args.model_dir, args.prompt, args.threshold)
    timings = []

    def measure(image):
        start = perf_counter()
        proposals = detect(image)
        timings.append((perf_counter() - start) * 1000)
        return proposals

    scores = score_boxes(args.data, args.labels, measure)
    report = {"prompt": args.prompt, "threshold": args.threshold, "boxes": scores,
              "cpu_median_ms": round(median(timings[1:] or timings), 1)}
    text = json.dumps(report, indent=2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("il_dataset"))
    parser.add_argument("--labels", type=Path, default=Path("pole_labels/validation.json"))
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt", default="pole. padded column.")
    parser.add_argument("--threshold", type=float, default=.25)
    args = parser.parse_args()
    if not 0 < args.threshold < 1:
        parser.error("--threshold must be between zero and one")
    run(args)
