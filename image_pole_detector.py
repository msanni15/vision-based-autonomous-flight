"""Small grayscale pole detector with visible-base prediction."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HEIGHT, WIDTH, STRIDE = 160, 288, 4


class PoleDetector(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Conv2d(1, 16, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=2, dilation=2), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=4, dilation=4), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=8, dilation=8), nn.ReLU(),
            nn.Conv2d(32, 8, 1),
        )


def preprocess(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def sample(item, rng):
    variants, annotations = item
    image = variants[rng.integers(len(variants))] if len(variants) > 1 else variants[0]
    scale_x, scale_y = rng.uniform(.88, 1.08, 2)
    flip = rng.choice((-1, 1))
    sx = scale_x * flip
    dx = WIDTH * (1 - sx) / 2 + rng.uniform(-12, 12)
    dy = HEIGHT * (1 - scale_y) / 2 + rng.uniform(-7, 7)
    image = cv2.warpAffine(image, np.array([[sx, 0, dx], [0, scale_y, dy]], dtype=np.float32),
                           (WIDTH, HEIGHT), borderMode=cv2.BORDER_REFLECT_101)
    image = np.clip(image * rng.uniform(.65, 1.35) + rng.uniform(-.09, .09), 0, 1)
    target = np.zeros((8, HEIGHT // STRIDE, WIDTH // STRIDE), np.float32)
    yy, xx = np.ogrid[:HEIGHT // STRIDE, :WIDTH // STRIDE]
    for x, y, w, h, base_x, base_y, visible in annotations:
        left, right = sorted((x * sx + dx, (x + w) * sx + dx))
        left, right = np.clip([left, right], 0, WIDTH - 1)
        top, bottom = np.clip([y * scale_y + dy, (y + h) * scale_y + dy], 0, HEIGHT - 1)
        if right - left < 4 or bottom - top < 10:
            continue
        u, v = (left + right) / 2 / STRIDE, (top + bottom) / 2 / STRIDE
        col, row = int(u), int(v)
        heat = np.exp(-((xx-col)**2 + (yy-row)**2) / 3.0)
        if target[0, row, col] == 1:
            continue
        np.maximum(target[0], heat, out=target[0])
        target[1:5, row, col] = u-col, v-row, np.log((right-left)/STRIDE), np.log((bottom-top)/STRIDE)
        foot_x, foot_y = base_x * sx + dx, base_y * scale_y + dy
        if visible and 0 <= foot_x < WIDTH and 0 <= foot_y < HEIGHT:
            target[5, row, col] = 1
            target[6:8, row, col] = (foot_x / STRIDE - u) / (WIDTH / STRIDE), (foot_y / STRIDE - v) / (HEIGHT / STRIDE)
    return image, target


def load_examples(data, path, recolor_aug):
    from color_pole_replay import recolor

    labeled = json.loads(path.read_text())
    examples = []
    for item in labeled["images"]:
        image = cv2.imread(str(data / item["file_name"]))
        if image is None:
            raise ValueError(f"Could not read {item['file_name']}")
        factors = [WIDTH / image.shape[1], HEIGHT / image.shape[0]]
        annotations, boxes = [], []
        for a in labeled["annotations"]:
            if a["image_id"] != item["id"]:
                continue
            coords = a["bbox"] + a["keypoints"][:2]
            boxes.append(a["bbox"])
            annotations.append([value * factors[i % 2] for i, value in enumerate(coords)]
                               + [bool(a["num_keypoints"])])
        variants = [preprocess(image)]
        if recolor_aug and boxes:
            variants.extend(preprocess(recolor(image, boxes, hue)) for hue in (10, 27, 60, 82, 110, 165))
        examples.append((variants, annotations))
    return examples


def train(args):
    if args.steps < 1:
        raise ValueError("--steps must be positive")
    torch.manual_seed(0)
    torch.set_num_threads(2)
    rng = np.random.default_rng(0)
    examples = load_examples(args.data, args.labels, args.recolor_aug)
    model = PoleDetector()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    for step in range(args.steps):
        inputs, targets = zip(*(sample(examples[i], rng) for i in rng.integers(0, len(examples), size=8)))
        predictions = model(torch.from_numpy(np.stack(inputs))[:, None])
        target = torch.from_numpy(np.stack(targets))
        peaks = target[:, 0] == 1
        p = predictions[:, 0].sigmoid()
        focal = torch.where(peaks, (1-p)**2, p**2 * (1-target[:, 0])**4)
        heat = (F.binary_cross_entropy_with_logits(
            predictions[:, 0], peaks.float(), reduction="none") * focal).sum() / peaks.sum().clamp_min(1)
        pred, truth = predictions.permute(0, 2, 3, 1)[peaks], target.permute(0, 2, 3, 1)[peaks]
        loss = heat
        if len(pred):
            loss = loss + F.smooth_l1_loss(pred[:, 1:5], truth[:, 1:5])
            loss = loss + .2 * F.binary_cross_entropy_with_logits(pred[:, 5], truth[:, 5])
            known = truth[:, 5] > 0
            if known.any():
                loss = loss + F.smooth_l1_loss(pred[known, 6:8], truth[known, 6:8])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if (step+1) % 100 == 0 or step+1 == args.steps:
            print(f"steps={step+1} loss={loss.item():.3f}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.output)


def load_detector(path, threshold=.25):
    from color_pole_replay import overlap

    model = PoleDetector().eval()
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))

    @torch.inference_mode()
    def detect(image):
        h, w = image.shape[:2]
        output = model(torch.from_numpy(preprocess(image))[None, None])[0]
        scores = output[0].sigmoid()
        local_max = F.max_pool2d(scores[None, None], 3, stride=1, padding=1)[0, 0]
        scores = scores.masked_fill(scores != local_max, 0)
        mask = np.zeros((h, w), np.uint8)
        proposals = []
        for score, flat in zip(*scores.flatten().topk(12)):
            if score < threshold:
                break
            row, col = divmod(flat.item(), scores.shape[1])
            dx, dy, logw, logh, visible, bx, by = output[:, row, col][1:].tolist()
            u = (col + dx) * STRIDE / WIDTH
            v = (row + dy) * STRIDE / HEIGHT
            bw = np.exp(np.clip(logw, -4, 6)) * STRIDE / WIDTH
            bh = np.exp(np.clip(logh, -4, 6)) * STRIDE / HEIGHT
            x1, x2 = np.clip(np.rint((np.array([u - bw/2, u + bw/2])) * w), 0, w).astype(int)
            y1, y2 = np.clip(np.rint((np.array([v - bh/2, v + bh/2])) * h), 0, h).astype(int)
            box = [int(x1), int(y1), int(x2-x1), int(y2-y1)]
            if x2-x1 < 4 or y2-y1 < 12 or any(overlap(box, p["bbox"]) > .35 for p in proposals):
                continue
            base = None
            foot_x, foot_y = round((u+bx)*w), round((v+by)*h)
            if visible > 0 and y2 < .97*h and x1 <= foot_x <= x2 and y1 <= foot_y < h:
                base = (foot_x, foot_y)
            proposals.append({"bbox": box, "base": base})
            mask[y1:y2, x1:x2] = 1
        return proposals, mask
    return detect


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("il_dataset"))
    parser.add_argument("--labels", type=Path, default=Path("pole_labels/train.json"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--recolor-aug", action="store_true",
                        help="Vary the hue of labeled training poles before grayscale conversion")
    train(parser.parse_args())
