"""Inspect ADE20K segmentation on Crazyflie recordings without a radio connection."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter

import cv2
import numpy as np
import torch

# BGR colors for the overlay. Grass is grouped with floor for visualization.
COLORS = {
    "pole": (55, 55, 255),
    "column": (30, 160, 255),
    "floor": (90, 230, 65),
    "fence": (210, 70, 185),
}


def read_samples(data_dir, worksheets):
    samples = {}
    for worksheet in worksheets:
        with worksheet.open(newline="") as source:
            for row in csv.DictReader(source):
                trial = f"trial_{int(row['trial']):02d}"
                image = data_dir / trial / "images" / Path(row["image"]).name
                context = samples.setdefault(image, {})
                if row.get("scene"):
                    context["scene"] = row["scene"]
                if row.get("notes"):
                    context["notes"] = row["notes"]
    return samples


@torch.inference_mode()
def segment(image, processor, model, size):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    encoded = processor(images=rgb, size=size, return_tensors="pt")
    classes = model(**encoded).logits.argmax(dim=1)[0].numpy().astype(np.uint8)
    return cv2.resize(classes, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)


def load_segformer(model_dir):
    from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

    torch.set_num_threads(2)
    processor = AutoImageProcessor.from_pretrained(model_dir, local_files_only=True, use_fast=False)
    model = SegformerForSemanticSegmentation.from_pretrained(
        model_dir, local_files_only=True, use_safetensors=True,
    ).eval()
    return processor, model


def run(args):
    samples = read_samples(args.data, args.worksheets)
    if not samples:
        raise ValueError("No images listed in the worksheets")
    processor, model = load_segformer(args.model_dir)
    ids = model.config.label2id
    groups = {
        "pole": [ids["pole"]],
        "column": [ids["column"]],
        "floor": [ids["floor"], ids["grass"]],
        "fence": [ids["fence"]],
    }
    args.out.mkdir(parents=True, exist_ok=True)
    size = dict(zip(("height", "width"), args.size))
    results = []
    timings = []
    for path, context in samples.items():
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Could not open {path}")
        if not timings:
            segment(image, processor, model, size)  # warm up before timing
        start = perf_counter()
        labels = segment(image, processor, model, size)
        timings.append(1000 * (perf_counter() - start))

        overlay = image.copy()
        coverage = {}
        for name, group in groups.items():
            mask = np.isin(labels, group)
            coverage[name] = round(float(mask.mean()) * 100, 3)
            overlay[mask] = (0.55 * image[mask] + 0.45 * np.asarray(COLORS[name])).astype(np.uint8)
        output = args.out / f"{path.parent.parent.name}_{path.name}"
        if not cv2.imwrite(str(output), np.hstack((image, overlay))):
            raise OSError(f"Could not write {output}")
        mask_path = output.with_name(f"{output.stem}_labels.png")
        if not cv2.imwrite(str(mask_path), labels):
            raise OSError(f"Could not write {mask_path}")
        results.append({
            "image": str(path), **context, "overlay": str(output),
            "ade20k_mask": str(mask_path),
            "pixel_coverage_percent": coverage,
        })
    report = {
        "input_size": list(args.size), "frames": len(results), "label_groups": groups,
        "median_ms": round(median(timings), 1),
        "p95_ms": round(quantiles(timings, n=20)[18] if len(timings) > 1 else timings[0], 1),
        "results": results,
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "results"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path, help="Local NVIDIA SegFormer checkpoint")
    parser.add_argument("--data", type=Path, default=Path("il_dataset"))
    parser.add_argument("--out", required=True, type=Path, help="Local output folder for original frame overlays")
    parser.add_argument("--size", nargs=2, type=int, default=(512, 512), metavar=("HEIGHT", "WIDTH"))
    parser.add_argument(
        "worksheets", type=Path, nargs="*",
        default=[Path("staff_onset_review.csv"), Path("staff_action_replay_worksheet.csv")],
    )
    args = parser.parse_args()
    if any(dimension < 32 for dimension in args.size):
        parser.error("each input dimension must be at least 32")
    run(args)
