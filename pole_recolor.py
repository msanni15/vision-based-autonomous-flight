"""Recolour the course poles in a recorded frame, leaving the rest of the room alone.

Evaluation includes a flight whose poles are a colour the dataset has never shown.
`--color-aug strong` tried to solve that by rotating the hue of the WHOLE image,
and lost decisively (balanced accuracy 0.234 against 0.283; see TRAINING.md):
rotating everything also destroys the floor and wall colour, which carry real
signal.

This does the narrower thing instead. The poles are the only strongly coloured,
tall, vertical objects in frame, so an HSV mask finds them and only their hue is
changed. The green floor, the white wall and the lighting are left exactly as
recorded, so the policy keeps every cue except the one that will actually differ
on the day.

Masking by colour cannot be perfect -- in the high-gain trials, sensor noise
pushes stray background pixels past the threshold -- so blobs that are not tall,
vertical and reasonably large are discarded.
"""
import cv2
import numpy as np

# The course poles are blue and pink/red. OpenCV hue runs 0-179.
POLE_HUE_BANDS = ((90, 145), (0, 12), (148, 179))
SAT_MIN, VAL_MIN = 72, 55

MIN_AREA = 250          # px; smaller blobs are noise speckle
MIN_HEIGHT_FRAC = 0.12  # of frame height; poles are tall
MIN_ASPECT = 1.2        # height / width; poles are vertical

# Target hue (OpenCV 0-179), or a named mode for the achromatic ones.
TARGETS = {
    "purple": 140,
    "orange": 11,
    "yellow": 27,
    "pink": 165,
    "green": 60,
    "black": "dark",
    "white": "light",
    # Wrapping paper is not a hue change: it is low-saturation and specular.
    # The 16 December attempt used silver paper that filled frames with glare.
    "silver": "metallic",
    "grey": "flat_grey",
}


def pole_mask(rgb):
    """Boolean-ish uint8 mask of the pole pixels in an RGB frame."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for low, high in POLE_HUE_BANDS:
        mask |= cv2.inRange(hsv, (low, SAT_MIN, VAL_MIN), (high, 255, 255))

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # The course's horizontal rail crosses in front of the poles and cuts each
    # into segments that individually look too short to be a pole. Close along a
    # tall, narrow kernel first so a pole stays one component.
    bridge = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 25))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, bridge)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    keep = np.zeros_like(mask)
    frame_height = mask.shape[0]
    for index in range(1, count):
        _, _, width, height, area = stats[index]
        if area < MIN_AREA or height < MIN_HEIGHT_FRAC * frame_height:
            continue
        if height < MIN_ASPECT * width:
            continue
        keep[labels == index] = 255
    return keep


def recolor(rgb, target):
    """Return `rgb` with its poles recoloured to `target` (a key of TARGETS)."""
    mask = pole_mask(rgb)
    if not mask.any():
        return rgb
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.int16)
    selected = mask > 0
    spec = TARGETS[target]
    if spec == "dark":
        hsv[..., 1][selected] = (hsv[..., 1][selected] * 0.15).astype(np.int16)
        hsv[..., 2][selected] = (hsv[..., 2][selected] * 0.22).astype(np.int16)
    elif spec == "metallic":
        # Near-grey, with the bright parts blown out into glare the way foil behaves.
        hsv[..., 1][selected] = (hsv[..., 1][selected] * 0.08).astype(np.int16)
        value = hsv[..., 2][selected].astype(np.float32)
        value = np.where(value > 150, np.clip(value * 1.35, 0, 255), value * 0.85)
        hsv[..., 2][selected] = value.astype(np.int16)
    elif spec == "flat_grey":
        hsv[..., 1][selected] = (hsv[..., 1][selected] * 0.10).astype(np.int16)
        hsv[..., 2][selected] = np.clip(
            hsv[..., 2][selected] * 0.45 + 70, 0, 255).astype(np.int16)
    elif spec == "light":
        hsv[..., 1][selected] = (hsv[..., 1][selected] * 0.12).astype(np.int16)
        hsv[..., 2][selected] = np.clip(
            hsv[..., 2][selected] * 0.55 + 112, 0, 255).astype(np.int16)
    else:
        hsv[..., 0][selected] = spec
        # Scale saturation rather than flattening it, so the pole keeps its shading.
        hsv[..., 1][selected] = np.clip(
            hsv[..., 1][selected] * 0.95 + 12, 0, 255).astype(np.int16)
    return cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB)


class RandomPoleRecolor:
    """Training-only transform: recolour the poles to a random target, `p` of the time.

    Left at its default the frame is passed through unchanged 30% of the time, so
    the policy still sees the real course colours as well as the invented ones.
    """

    def __init__(self, p=0.7, targets=None):
        self.p = float(p)
        self.targets = tuple(targets or TARGETS)

    def __call__(self, rgb):
        import random
        if random.random() >= self.p:
            return rgb
        return recolor(rgb, random.choice(self.targets))

    def __repr__(self):
        return f"RandomPoleRecolor(p={self.p}, targets={self.targets})"
