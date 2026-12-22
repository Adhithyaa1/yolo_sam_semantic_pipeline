#!/usr/bin/env python3
"""Self-contained YOLO-World + MobileSAM semantic segmentation.

    image (BGR, HxWx3 uint8)  ->  semantic mask (HxW int16, class id per pixel, -1 = unlabelled)

Pipeline (extracted from lobby_sem/lobby_rgb_sem.py, the detector that labelled the semantic splat):
    1. YOLO-World (yolov8l-world-lobby49.pt, the 49 lobby class names are baked into the weights) -> boxes
    2. MobileSAM (mobile_sam.pt) prompted with those boxes                                         -> instance masks
    3. paint_class_map: stuff classes (wall/floor/ceiling) first, then objects big -> small        -> one class id / pixel

Library use (works from any directory, no installation besides the pip requirements):

    import sys; sys.path.insert(0, "path/to/semantic_pipeline")      # or just put the folder in your repo and import it
    from semantic_pipeline import SemanticSegmenter
    seg = SemanticSegmenter()                       # loads weights from ./weights next to this file
    mask = seg.segment(bgr_image)                   # (H, W) int16, -1 = no label, else index into seg.classes
    mask = seg("photo.jpg")                         # a file path / RGB-ordered PIL image also works via segment(...)

CLI:
    python semantic_pipeline.py IMG [IMG ...] [--out DIR] [--device cpu|cuda|auto]
"""
from __future__ import annotations

import argparse
import sys
import time
import types
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
WEIGHTS_DIR = HERE / "weights"
YOLO_WEIGHTS = "yolov8l-world-lobby49.pt"
SAM_WEIGHTS = "mobile_sam.pt"
CLASSES_FILE = HERE / "classes.txt"

# ---- painting rules (identical to the ones used to label the splat) ---------------------------------------------------
BG = {"wall", "floor", "ceiling"}          # "stuff" classes: painted first, so objects overwrite them
SKIP = {"person"}                          # never painted
MIN_CONF_BG, MIN_CONF_OBJ = 0.10, 0.15
ERODE_PX = 2
DET_CONF = 0.1                             # YOLO-World detection threshold


def load_classes(path: Path = CLASSES_FILE) -> list[str]:
    return [l.strip() for l in open(path) if l.strip()]


def _stub_clip_if_missing():
    """ultralytics imports the `clip` package at import time for YOLO-World, even though inference never uses it
    (the 49 class text-embeddings are stored in the weights, and the CLIP text encoder was stripped from the shipped
    checkpoint). Without this stub ultralytics would try to `pip install git+https://github.com/ultralytics/CLIP.git`
    (needs git + network). If the real CLIP is installed it is used instead."""
    try:
        from clip import clip  # noqa: F401
    except Exception:
        m = types.ModuleType("clip")
        m.clip = types.ModuleType("clip.clip")
        sys.modules["clip"] = m
        sys.modules["clip.clip"] = m.clip


def paint_class_map(cid, conf, mask, classes):
    """cid (n,) class ids, conf (n,), mask (n, H, W) bool  ->  (H, W) int16 class id per pixel (-1 = nothing)."""
    n, H, W = mask.shape
    area = mask.reshape(n, -1).sum(1)
    isbg = np.array([classes[c] in BG for c in cid])
    order = sorted(range(n), key=lambda i: (not isbg[i], -area[i]))      # stuff first, then big -> small (small wins)
    L = np.full((H, W), -1, np.int16)
    k = np.ones((3, 3), np.uint8)
    for i in order:
        if classes[cid[i]] in SKIP or conf[i] < (MIN_CONF_BG if isbg[i] else MIN_CONF_OBJ):
            continue
        if not isbg[i] and area[i] > 0.6 * H * W:                           # an "object" covering the frame is a false positive
            continue
        m = mask[i].astype(np.uint8)
        if ERODE_PX:
            m = cv2.erode(m, k, iterations=ERODE_PX)
        L[m > 0] = cid[i]
    return L


class SemanticSegmenter:
    """YOLO-World (49 lobby classes) + MobileSAM. ~1-2 s / frame on CPU, far faster on a GPU."""

    def __init__(self, weights_dir: str | Path = WEIGHTS_DIR, classes_file: str | Path = CLASSES_FILE, device: str = "auto"):
        _stub_clip_if_missing()
        import torch
        from ultralytics import SAM, YOLO

        weights_dir = Path(weights_dir)
        self.classes = load_classes(Path(classes_file))
        self.device = ("cuda:0" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.det = YOLO(str(weights_dir / YOLO_WEIGHTS))
        self.sam = SAM(str(weights_dir / SAM_WEIGHTS))
        names = [self.det.names[i] for i in range(len(self.det.names))]
        if names != self.classes:
            raise RuntimeError("classes file does not match the class names baked into the YOLO weights:\n"
                               f"  weights: {names}\n  file:    {self.classes}")

    @staticmethod
    def _to_bgr(image) -> np.ndarray:
        if isinstance(image, (str, Path)):
            bgr = cv2.imread(str(image), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(f"cannot read image: {image}")
            return bgr
        a = np.asarray(image)                        # PIL images arrive as RGB; ndarrays are assumed BGR (OpenCV convention)
        if not isinstance(image, np.ndarray):
            a = a[..., ::-1]
        if a.ndim == 2:
            a = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
        if a.shape[2] == 4:
            a = a[..., :3]
        return np.ascontiguousarray(a, dtype=np.uint8)

    def segment(self, image) -> np.ndarray:
        """image: BGR ndarray (OpenCV convention), file path, or PIL image.  Returns (H, W) int16 mask, -1 = unlabelled."""
        bgr = self._to_bgr(image)
        H, W = bgr.shape[:2]
        r = self.det.predict(bgr, conf=DET_CONF, verbose=False, device=self.device)[0]
        if len(r.boxes) == 0:
            return np.full((H, W), -1, np.int16)
        xy = r.boxes.xyxy.cpu().numpy()
        m = self.sam.predict(bgr, bboxes=xy, verbose=False, device=self.device)[0].masks.data.cpu().numpy().astype(bool)
        if m.shape[1:] != (H, W):                    # SAM may return masks at a different resolution
            m = np.stack([cv2.resize(x.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) for x in m]).astype(bool)
        return paint_class_map(r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy(), m, self.classes)

    __call__ = segment

    # ---- helpers ------------------------------------------------------------------------------------------------------
    def palette(self) -> np.ndarray:
        """(n_classes + 1, 3) uint8 BGR colours; row 0 = unlabelled (black), row i+1 = class i."""
        rng = np.random.RandomState(3)
        pal = rng.randint(40, 255, (len(self.classes) + 1, 3)).astype(np.uint8)
        pal[0] = 0
        return pal

    def colorize(self, mask: np.ndarray) -> np.ndarray:
        return self.palette()[mask.astype(int) + 1]

    def present(self, mask: np.ndarray) -> dict[str, int]:
        """{class name: pixel count} for classes found in the mask."""
        u, n = np.unique(mask[mask >= 0], return_counts=True)
        return {self.classes[i]: int(c) for i, c in zip(u, n)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+")
    ap.add_argument("--out", default=".", help="output directory (default: cwd)")
    ap.add_argument("--device", default="auto", help="cpu | cuda | cuda:0 | auto (default)")
    a = ap.parse_args()

    seg = SemanticSegmenter(device=a.device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in a.images:
        t = time.time()
        bgr = cv2.imread(f, cv2.IMREAD_COLOR)
        if bgr is None:
            print(f"skip (unreadable): {f}")
            continue
        mask = seg.segment(bgr)
        dt = time.time() - t
        stem = out / Path(f).stem
        np.save(f"{stem}_mask.npy", mask)                                          # int16, -1 = unlabelled, else class id
        cv2.imwrite(f"{stem}_mask.png", (mask + 1).astype(np.uint8))              # 0 = unlabelled, else class id + 1
        vis = seg.colorize(mask)
        cv2.imwrite(f"{stem}_vis.png", np.hstack([bgr, vis, cv2.addWeighted(bgr, 0.5, vis, 0.5, 0)]))
        print(f"{f}: {dt:.1f}s -> {stem}_mask.npy / _mask.png / _vis.png  {seg.present(mask)}")


if __name__ == "__main__":
    main()
