# semantic_pipeline — image in, semantic mask out

YOLO-World (49 lobby classes) + MobileSAM. Extracted from `src/lobby_sem/lobby_rgb_sem.py` (`Segmenter` +
`paint_class_map`), which is the detector that labelled the semantic splat.

```
BGR image -> YOLO-World boxes -> MobileSAM masks -> paint (stuff first, objects big->small) -> (H, W) int16 class-id mask
```

## Contents
```
semantic_pipeline.py   the whole pipeline (library + CLI)
__init__.py            lets you `import semantic_pipeline` when the folder sits inside a repo
classes.txt            49 class names; line i = class id i
weights/
  yolov8l-world-lobby49.pt   YOLO-World, class text embeddings baked in (CLIP text encoder stripped, see below)
  mobile_sam.pt              MobileSAM
examples/              3 test images
requirements.txt
```

## Use
```bash
pip install -r requirements.txt            # torch, torchvision, ultralytics, opencv, numpy (no CLIP / git / network needed)
python semantic_pipeline.py examples/live1_full.png --out out/     # CLI: writes *_mask.npy, *_mask.png, *_vis.png
```
```python
# copy this folder anywhere in your repo, then:
from semantic_pipeline import SemanticSegmenter    # (or sys.path.insert(0, ".../semantic_pipeline") first)
seg = SemanticSegmenter()                          # device="auto" (CUDA if available, else CPU); weights found relative to the file
mask = seg.segment(bgr_image)                      # also accepts a file path or PIL image
# mask: (H, W) int16. -1 = unlabelled, otherwise an index into seg.classes (e.g. seg.classes[mask[y, x]])
seg.colorize(mask)   # (H, W, 3) BGR visualisation
seg.present(mask)    # {class name: pixel count}
```
Saved files: `_mask.npy` = int16 (-1 = none); `_mask.png` = uint8 (0 = none, else class id + 1).

## Notes
- Speed: ~1-2 s/frame on a decent CPU, much faster on GPU.
- `person` is deliberately never painted; objects covering >60% of the frame are dropped; thresholds: detect 0.1, stuff 0.10, object 0.15.
- The shipped YOLO checkpoint is the repo's `yolov8l-world-lobby49.pt` with the embedded CLIP text encoder (and optimizer state) removed:
  398 MB -> 96 MB, and no `clip` dependency. The 49 text embeddings (`txt_feats`) are kept, so detections are unchanged.
  The classes are fixed; changing them would need the original checkpoint plus CLIP.
