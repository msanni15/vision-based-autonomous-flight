"""Fine-tune a COCO-pretrained SSDLite MobileNet detector on original pole boxes."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights, ssdlite320_mobilenet_v3_large,
)

from color_pole_replay import recolor


def build_detector(pretrained=False):
    if not pretrained:
        return ssdlite320_mobilenet_v3_large(
            weights=None, weights_backbone=None, num_classes=2, score_thresh=.05,
            detections_per_img=30,
        )
    model = ssdlite320_mobilenet_v3_large(
        weights=SSDLite320_MobileNet_V3_Large_Weights.COCO_V1,
        score_thresh=.05, detections_per_img=30,
    )
    head = model.head.classification_head
    for branch, anchors in zip(head.module_list, model.anchor_generator.num_anchors_per_location()):
        old = branch[-1]
        new = nn.Conv2d(old.in_channels, anchors * 2, kernel_size=1)
        nn.init.normal_(new.weight, std=.03)
        nn.init.zeros_(new.bias)
        with torch.no_grad():
            new.weight[::2].copy_(old.weight[::head.num_columns])
            new.bias[::2].copy_(old.bias[::head.num_columns])
            new.bias[1::2].fill_(-2)
        branch[-1] = new
    head.num_columns = 2
    return model


def image_tensor(image):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255)


def load_examples(data, labels):
    source = json.loads(labels.read_text())
    examples = []
    for item in source["images"]:
        path = data / item["file_name"]
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Could not open {path}")
        boxes = [a["bbox"] for a in source["annotations"] if a["image_id"] == item["id"]]
        corners = np.array([[x, y, x + w, y + h] for x, y, w, h in boxes], dtype="float32").reshape(-1, 4)
        variants = [image] * 3 + [recolor(image, boxes, hue) for hue in (10, 35, 60, 83, 155)]
        examples.append((variants, corners))
    return examples


def augment(example, rng):
    variants, corners = example
    image = variants[rng.integers(len(variants))]
    boxes = corners.copy()
    if rng.random() < .5:
        image = cv2.flip(image, 1)
        boxes[:, [0, 2]] = image.shape[1] - boxes[:, [2, 0]]
    image = np.clip(image.astype(np.float32) * rng.uniform(.72, 1.26)
                    + rng.uniform(-18, 18), 0, 255).astype(np.uint8)
    return image_tensor(image), {"boxes": torch.from_numpy(boxes),
                                 "labels": torch.ones(len(boxes), dtype=torch.long)}


def train(args):
    torch.set_num_threads(2)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model = build_detector(pretrained=True)
    model.backbone.requires_grad_(False)
    model.train()
    model.backbone.eval()
    # Keep pretrained batch-normalization stats with the small training batch.
    for layer in model.head.modules():
        if isinstance(layer, nn.BatchNorm2d):
            layer.eval()
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=.001)
    examples = load_examples(args.data, args.labels)
    if not examples:
        raise ValueError("The labels must contain training images")
    for step in range(args.steps):
        images, targets = zip(*(augment(examples[i], rng) for i in rng.integers(len(examples), size=4)))
        losses = model(list(images), list(targets))
        loss = sum(losses.values())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if (step + 1) % 25 == 0 or step + 1 == args.steps:
            print(f"step={step + 1} loss={loss.item():.3f}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.output)


def load_detector(path, threshold=.25):
    model = build_detector().eval()
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))

    @torch.inference_mode()
    def detect(image):
        result = model([image_tensor(image)])[0]
        proposals = []
        h, w = image.shape[:2]
        mask = np.zeros((h, w), np.uint8)
        for box, score in zip(result["boxes"], result["scores"]):
            if score < threshold:
                continue
            x1, y1, x2, y2 = box.round().int().tolist()
            if x2 <= x1 or y2 <= y1:
                continue
            base = ((x1+x2)//2, y2-1) if y2 < .97*h and x1 > 0 and x2 < w else None
            proposals.append({"bbox": [x1, y1, x2-x1, y2-y1], "base": base})
            mask[y1:y2, x1:x2] = 1
        return proposals, mask

    return detect


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("il_dataset"))
    parser.add_argument("--labels", type=Path, default=Path("pole_labels/train.json"))
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    train(args)
