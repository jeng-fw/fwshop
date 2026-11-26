"""Class-agnostic product detector built on a zero-shot OWL model.

It answers "where are the items?" only. Identity comes from recognizer.py.

Pipeline position: photo -> Detector.detect() -> boxes -> crops -> embedder.py -> recognizer.py.
OWL is zero-shot: it is prompted with generic text queries (config.DETECT_QUERIES) such as
"a drink can", so no training on our products is needed.
"""
import torch
from PIL import Image
from torchvision.ops import nms
from transformers import AutoProcessor, Owlv2ForObjectDetection, OwlViTForObjectDetection

from . import config


class Detector:
    """Loads the OWL model once and finds product-like boxes in photos."""

    def __init__(self, model_name: str = config.DETECTOR_MODEL):
        """Load processor + model (downloaded on first use). OWLv2 and OWL-ViT need different classes."""
        self.processor = AutoProcessor.from_pretrained(model_name)
        cls = Owlv2ForObjectDetection if "owlv2" in model_name else OwlViTForObjectDetection
        self.model = cls.from_pretrained(model_name).eval()
        self.is_v2 = "owlv2" in model_name

    @torch.inference_mode()
    def detect(self, image: Image.Image, threshold: float = config.DETECT_THRESHOLD,
               max_area: float = 0.6):
        """Return a list of {"box": [x0, y0, x1, y1], "score": float} in image pixels.

        Boxes covering more than `max_area` of the photo are dropped (usually the table). Raise
        it for close-up shots of a single product, where the product itself fills the frame.
        """
        inputs = self.processor(text=[config.DETECT_QUERIES], images=image, return_tensors="pt")
        outputs = self.model(**inputs)

        w, h = image.size
        # OWLv2 pads the image to a square before resizing, so boxes are relative to the
        # padded square; post-process against that square, then clip to the real image.
        side = max(w, h) if self.is_v2 else None
        target = torch.tensor([[side, side]] if side else [[h, w]])
        res = self.processor.post_process_grounded_object_detection(
            outputs, threshold=threshold, target_sizes=target
        )[0]

        boxes, scores = res["boxes"], res["scores"]
        if len(boxes) == 0:
            return []
        boxes[:, 0::2] = boxes[:, 0::2].clamp(0, w)
        boxes[:, 1::2] = boxes[:, 1::2].clamp(0, h)

        # Different prompts fire on the same item ("bottle" + "drink can"); merge them.
        keep = nms(boxes, scores, config.NMS_IOU)
        boxes, scores = boxes[keep], scores[keep]

        out = []
        img_area = w * h
        for b, s in zip(boxes.tolist(), scores.tolist()):
            bw, bh = b[2] - b[0], b[3] - b[1]
            area = bw * bh
            # Drop slivers and boxes that swallow most of the photo (usually the table).
            if bw < 16 or bh < 16 or area > max_area * img_area:
                continue
            out.append({"box": [round(v, 1) for v in b], "score": round(s, 3)})
        return _drop_contained(out)


def _drop_contained(dets, ratio: float = 0.85):
    """Remove a box that mostly lies inside a bigger box (e.g. the label on a bottle).

    The label often scores higher than the whole bottle, so compare by size, not score.
    Items in the photo are laid out side by side, so a box inside another is almost never
    a separate product.
    """
    dets = sorted(dets, key=lambda d: (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]),
                  reverse=True)
    kept = []
    for d in dets:
        x0, y0, x1, y1 = d["box"]
        area = (x1 - x0) * (y1 - y0)
        inside = False
        for k in kept:
            kx0, ky0, kx1, ky1 = k["box"]
            iw = max(0.0, min(x1, kx1) - max(x0, kx0))
            ih = max(0.0, min(y1, ky1) - max(y0, ky0))
            if area > 0 and iw * ih / area > ratio:
                inside = True
                break
        if not inside:
            kept.append(d)
    return kept
