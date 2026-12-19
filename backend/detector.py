"""
Two-stage offline controlled-blade detection & elongated-confuser suppression engine.

Stage 1: Ultralytics YOLOv11n high-recall candidate proposal + OpenCV elongated-contour fallback
         (covers exposed/handheld knives, cleavers, machetes, prop blades, and elongated confusers).
Stage 2: OpenCLIP ViT-B/32 fine-grained semantic verification on local crops with pre-encoded
         text prompts + geometric aspect-ratio & person-proximity context filtering.

Compliance guarantees:
- 100% local offline execution; zero cloud uploads.
- Zero face recognition / zero identity comparison / zero personal identity output.
- All outputs are strictly human-review prompts ("疑似长刀类物品提示（待人工复核）").
"""

from __future__ import annotations

import os
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import open_clip
import torch
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
CROPS_DIR = DATA_DIR / "crops"
ANNOTATED_DIR = DATA_DIR / "annotated"

YOLO_WEIGHTS = MODELS_DIR / "yolo11n.pt"
CLIP_WEIGHTS = MODELS_DIR / "vit_b_32_local.pt"
CLIP_TEXT_CACHE = MODELS_DIR / "clip_text_cache.pt"
PROMPT_VERSION = "v1.2"

# COCO class IDs relevant to Stage 1
COCO_PERSON = 0
COCO_BLADE_CLASSES = {43: "knife", 76: "scissors"}
COCO_CONFUSER_CLASSES = {
    25: ("umbrella", "雨伞"),
    34: ("baseball bat", "球棒/长棍"),
    38: ("tennis racket", "球拍"),
    39: ("bottle", "瓶状物"),
    67: ("cell phone", "手机/自拍设备"),
    79: ("toothbrush", "细长日用品"),
}

# Fine-grained semantic prompts for OpenCLIP ViT-B/32
BLADE_PROMPTS: List[Tuple[str, str]] = [
    ("长刀/厨刀", "a photo of a sharp stainless steel chef knife or long kitchen knife blade"),
    ("砍刀/长刃", "a photo of a long metal machete blade or prop sword blade"),
    ("菜刀/剁骨刀", "a photo of a large rectangular stainless steel kitchen cleaver knife"),
    ("匕首/直刀", "a photo of a fixed-blade hunting knife, tactical knife, or sharp metal dagger"),
    ("手持刀具", "a close-up photo of a hand holding a sharp metallic knife blade"),
    ("露刃刀具", "a photo of a sharp metal knife blade protruding from a bag or pocket"),
]

CONFUSER_PROMPTS: List[Tuple[str, str]] = [
    ("雨伞", "a photo of a folded black umbrella with curved handle"),
    ("雨伞", "a photo of a person carrying a closed or open rain umbrella"),
    ("自拍杆", "a photo of an extendable metal selfie stick monopod with a phone holder"),
    ("自拍杆", "a photo of a person holding a selfie stick with smartphone outdoors"),
    ("长面包/法棍", "a photo of a long crusty golden brown French baguette bread loaf"),
    ("长面包/法棍", "a photo of a person carrying a baguette loaf of bread in kraft paper"),
    ("折扇/扇子", "a photo of a traditional Chinese wooden folding hand fan"),
    ("折扇/扇子", "a photo of a person holding a decorative hand fan"),
    ("球棒/木棍", "a photo of a wooden baseball bat, cane, or walking stick"),
    ("日常随身物", "a photo of a plastic water bottle, backpack, smartphone, or ruler"),
    ("普通行人背景", "a photo of ordinary pedestrians walking on a street with no knife or weapon"),
]


def _load_font(size: int = 16) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


def _clamp_box(x1: float, y1: float, x2: float, y2: float, w: int, h: int) -> Tuple[int, int, int, int]:
    ix1 = max(0, min(w - 1, int(round(x1))))
    iy1 = max(0, min(h - 1, int(round(y1))))
    ix2 = max(ix1 + 1, min(w, int(round(x2))))
    iy2 = max(iy1 + 1, min(h, int(round(y2))))
    return (ix1, iy1, ix2, iy2)


def _pad_box(box: Tuple[int, int, int, int], w: int, h: int, pad_ratio: float = 0.22) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    bw = max(16, x2 - x1)
    bh = max(16, y2 - y1)
    px = int(bw * pad_ratio) + 12
    py = int(bh * pad_ratio) + 12
    return _clamp_box(x1 - px, y1 - py, x2 + px, y2 + py, w, h)


def _box_near_person(box: Tuple[int, int, int, int], person_boxes: List[Tuple[int, int, int, int]]) -> bool:
    if not person_boxes:
        return False
    bx1, by1, bx2, by2 = box
    bw = bx2 - bx1
    bh = by2 - by1
    expanded = (bx1 - bw * 0.4, by1 - bh * 0.4, bx2 + bw * 0.4, by2 + bh * 0.4)
    for px1, py1, px2, py2 in person_boxes:
        ix1 = max(expanded[0], px1)
        iy1 = max(expanded[1], py1)
        ix2 = min(expanded[2], px2)
        iy2 = min(expanded[3], py2)
        if ix2 > ix1 and iy2 > iy1:
            return True
    return False


class ControlledBladeDetector:
    """Offline two-stage detector combining YOLOv11n + OpenCLIP ViT-B/32."""

    def __init__(self) -> None:
        self.device = "cpu"
        self.yolo: Optional[YOLO] = None
        self.clip_model: Optional[torch.nn.Module] = None
        self.clip_preprocess: Any = None
        self.text_features: Optional[torch.Tensor] = None
        self.n_blade_prompts = len(BLADE_PROMPTS)
        self.loaded = False
        self.load_ms = 0.0

    def load(self) -> None:
        if self.loaded:
            return
        t0 = time.perf_counter()
        if not YOLO_WEIGHTS.exists():
            raise FileNotFoundError(f"Offline YOLOv11n weights not found: {YOLO_WEIGHTS}")
        if not CLIP_WEIGHTS.exists():
            raise FileNotFoundError(f"Offline OpenCLIP weights not found: {CLIP_WEIGHTS}")

        # Tune CPU threading for low latency
        cpu_count = os.cpu_count() or 4
        torch.set_num_threads(min(8, max(2, cpu_count // 2)))

        self.yolo = YOLO(str(YOLO_WEIGHTS))
        model, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32",
            pretrained=str(CLIP_WEIGHTS),
            device=self.device,
        )
        model.eval()
        self.clip_model = model
        self.clip_preprocess = preprocess
        self.text_features = self._load_or_build_text_features()

        # Warmup once on dummy image for deterministic latency
        dummy = np.zeros((320, 320, 3), dtype=np.uint8)
        self.yolo.predict(dummy, imgsz=320, conf=0.25, verbose=False)
        with torch.no_grad():
            x = self.clip_preprocess(Image.fromarray(dummy)).unsqueeze(0)
            self.clip_model.encode_image(x)

        self.load_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        self.loaded = True

    def _load_or_build_text_features(self) -> torch.Tensor:
        all_prompts = [p for _, p in BLADE_PROMPTS] + [p for _, p in CONFUSER_PROMPTS]
        if CLIP_TEXT_CACHE.exists():
            try:
                cached = torch.load(str(CLIP_TEXT_CACHE), map_location="cpu", weights_only=False)
                if (
                    isinstance(cached, dict)
                    and cached.get("version") == PROMPT_VERSION
                    and cached.get("prompts") == all_prompts
                ):
                    return cached["features"]
            except Exception:
                pass

        tokenizer = open_clip.get_tokenizer("ViT-B-32")
        tokens = tokenizer(all_prompts)
        with torch.no_grad():
            feats = self.clip_model.encode_text(tokens)  # type: ignore[union-attr]
            feats = feats / feats.norm(dim=-1, keepdim=True)
        try:
            torch.save(
                {"version": PROMPT_VERSION, "prompts": all_prompts, "features": feats.cpu()},
                str(CLIP_TEXT_CACHE),
            )
        except Exception:
            pass
        return feats

    def _propose_fallback_regions(
        self,
        bgr: np.ndarray,
        person_boxes: List[Tuple[int, int, int, int]],
        existing_boxes: List[Tuple[int, int, int, int]],
    ) -> List[Dict[str, Any]]:
        """
        Lightweight OpenCV elongated-edge & foreground proposal to catch exposed/prop blades
        that COCO YOLOv11n might miss (e.g., long machete, cleaver, partially protruding blade).
        """
        h, w = bgr.shape[:2]
        proposals: List[Dict[str, Any]] = []

        # Downscale for fast contour analysis
        scale = min(1.0, 480.0 / max(h, w))
        small = cv2.resize(bgr, (max(32, int(w * scale)), max(32, int(h * scale))))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 55, 165)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        sh, sw = small.shape[:2]
        min_area = sw * sh * 0.008
        max_area = sw * sh * 0.55

        scored_contours: List[Tuple[float, Tuple[int, int, int, int]]] = []
        for cnt in contours:
            x, y, cw, ch = cv2.boundingRect(cnt)
            box_area = cw * ch
            if box_area < min_area or box_area > max_area:
                continue
            aspect = max(cw, ch) / max(1.0, min(cw, ch))
            # Check elongated minAreaRect as well (diagonal blades!)
            rect = cv2.minAreaRect(cnt)
            rw, rh = rect[1]
            rot_aspect = max(rw, rh) / max(1.0, min(rw, rh)) if min(rw, rh) > 2 else aspect
            if max(aspect, rot_aspect) < 1.75:
                continue
            full_box = _clamp_box(x / scale, y / scale, (x + cw) / scale, (y + ch) / scale, w, h)
            if any(_iou(full_box, eb) > 0.45 for eb in existing_boxes):
                continue
            # Score by compactness & diagonal elongation
            score = min(rot_aspect, 6.0) * (box_area / float(sw * sh))
            scored_contours.append((score, full_box))

        scored_contours.sort(key=lambda t: t[0], reverse=True)
        for _, box in scored_contours[:2]:
            proposals.append(
                {
                    "bbox": box,
                    "yolo_class": "elongated_roi",
                    "yolo_conf": 0.0,
                    "prior": "fallback",
                    "yolo_confuser_hint": "",
                }
            )

        # Also add a centered foreground / hand-zone ROI if no YOLO blade/confuser was proposed
        if not existing_boxes:
            if person_boxes:
                px1, py1, px2, py2 = person_boxes[0]
                # Focus on mid-lower torso / hand zone (strictly avoiding head/face region)
                hy1 = py1 + int((py2 - py1) * 0.22)
                hy2 = min(h, py2)
                hand_box = _clamp_box(px1, hy1, px2, hy2, w, h)
                proposals.append(
                    {
                        "bbox": hand_box,
                        "yolo_class": "hand_zone_roi",
                        "yolo_conf": 0.0,
                        "prior": "fallback",
                        "yolo_confuser_hint": "",
                    }
                )
            else:
                cx1, cy1 = int(w * 0.12), int(h * 0.12)
                cx2, cy2 = int(w * 0.88), int(h * 0.88)
                proposals.append(
                    {
                        "bbox": (cx1, cy1, cx2, cy2),
                        "yolo_class": "center_roi",
                        "yolo_conf": 0.0,
                        "prior": "fallback",
                        "yolo_confuser_hint": "",
                    }
                )

        return proposals

    def _classify_crops_clip(self, rgb: np.ndarray, boxes: List[Tuple[int, int, int, int]]) -> List[Dict[str, Any]]:
        if not boxes:
            return []
        h, w = rgb.shape[:2]
        tensors = []
        for box in boxes:
            px1, py1, px2, py2 = _pad_box(box, w, h, pad_ratio=0.18)
            crop_pil = Image.fromarray(rgb[py1:py2, px1:px2])
            tensors.append(self.clip_preprocess(crop_pil))

        batch = torch.stack(tensors, dim=0)
        with torch.no_grad():
            img_feats = self.clip_model.encode_image(batch)  # type: ignore[union-attr]
            img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)
            sims = img_feats @ self.text_features.T  # type: ignore[union-attr]
            # Standard CLIP logit scaling (temp ~ 0.01 -> scale 100, moderated to 28 for calibrated probabilities)
            probs = torch.softmax(sims * 28.0, dim=-1)

        results: List[Dict[str, Any]] = []
        n_b = self.n_blade_prompts
        for idx in range(len(boxes)):
            sim_row = sims[idx].cpu().numpy()
            prob_row = probs[idx].cpu().numpy()

            blade_sims = sim_row[:n_b]
            conf_sims = sim_row[n_b:]
            blade_probs = prob_row[:n_b]
            conf_probs = prob_row[n_b:]

            blade_prob_sum = float(np.sum(blade_probs))
            best_b_idx = int(np.argmax(blade_sims))
            best_c_idx = int(np.argmax(conf_sims))

            blade_max_sim = float(blade_sims[best_b_idx])
            conf_max_sim = float(conf_sims[best_c_idx])

            # Aggregate confuser probabilities by category name
            conf_by_cat: Dict[str, float] = {}
            for c_i, (cat_name, _) in enumerate(CONFUSER_PROMPTS):
                conf_by_cat[cat_name] = conf_by_cat.get(cat_name, 0.0) + float(conf_probs[c_i])
            top_conf_cat, top_conf_prob = max(conf_by_cat.items(), key=lambda kv: kv[1])

            results.append(
                {
                    "blade_prob": blade_prob_sum,
                    "blade_max_sim": blade_max_sim,
                    "best_blade_cat": BLADE_PROMPTS[best_b_idx][0],
                    "confuser_prob": top_conf_prob,
                    "confuser_max_sim": conf_max_sim,
                    "best_confuser_cat": top_conf_cat,
                    "margin": blade_max_sim - conf_max_sim,
                }
            )
        return results

    def _save_crop_zoom(
        self,
        rgb: np.ndarray,
        box: Tuple[int, int, int, int],
        is_alert: bool,
        run_tag: str,
        idx: int,
    ) -> str:
        CROPS_DIR.mkdir(parents=True, exist_ok=True)
        h, w = rgb.shape[:2]
        px1, py1, px2, py2 = _pad_box(box, w, h, pad_ratio=0.25)
        crop = rgb[py1:py2, px1:px2].copy()

        # Inner box coordinates relative to crop
        ix1, iy1 = box[0] - px1, box[1] - py1
        ix2, iy2 = box[2] - px1, box[3] - py1

        ch, cw = crop.shape[:2]
        # Upscale small crops so human reviewer gets a clear local zoom
        target_min = 320
        scale = 1.0
        if max(cw, ch) < target_min:
            scale = target_min / float(max(cw, ch))
            crop = cv2.resize(crop, (int(cw * scale), int(ch * scale)), interpolation=cv2.INTER_CUBIC)
            ix1, iy1, ix2, iy2 = int(ix1 * scale), int(iy1 * scale), int(ix2 * scale), int(iy2 * scale)

        pil_crop = Image.fromarray(crop)
        draw = ImageDraw.Draw(pil_crop)
        color = (245, 158, 11) if is_alert else (16, 185, 129)
        draw.rectangle([ix1, iy1, ix2, iy2], outline=color, width=3)

        fname = f"crop_{run_tag}_{idx}.jpg"
        out_path = CROPS_DIR / fname
        pil_crop.save(str(out_path), quality=92)
        return f"/media/crops/{fname}"

    def _save_annotated(
        self,
        rgb: np.ndarray,
        items: List[Dict[str, Any]],
        run_tag: str,
    ) -> str:
        ANNOTATED_DIR.mkdir(parents=True, exist_ok=True)
        pil_img = Image.fromarray(rgb.copy())
        draw = ImageDraw.Draw(pil_img)
        font = _load_font(size=max(14, min(22, rgb.shape[1] // 40)))

        for item in items:
            x1, y1, x2, y2 = item["bbox"]
            is_alert = item["item_type"] == "alert"
            color = (239, 68, 68) if is_alert else (16, 185, 129)
            draw.rectangle([x1, y1, x2, y2], outline=color, width=3 if is_alert else 2)

            if is_alert:
                tag = f"刀类提示 {int(round(item['confidence'] * 100))}% (待复核)"
            else:
                tag = f"已过滤: {item.get('confuser_label') or item['category']}"

            tb = draw.textbbox((0, 0), tag, font=font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            ty = max(0, y1 - th - 8)
            draw.rectangle([x1, ty, x1 + tw + 12, ty + th + 6], fill=color)
            draw.text((x1 + 6, ty + 2), tag, fill=(255, 255, 255), font=font)

        fname = f"ann_{run_tag}.jpg"
        out_path = ANNOTATED_DIR / fname
        pil_img.save(str(out_path), quality=92)
        return f"/media/annotated/{fname}"

    def detect_image(
        self,
        image_path: str | Path,
        settings: Optional[Dict[str, Any]] = None,
        save_artifacts: bool = True,
    ) -> Dict[str, Any]:
        """
        Run full two-stage offline detection on a single image.
        Returns timing, image metadata, alerts, and suppressed confuser records.
        """
        if not self.loaded:
            self.load()

        cfg = {
            "detection_threshold": 0.52,
            "clip_margin_threshold": 0.01,
            "suppress_confuser_threshold": 0.35,
            "enable_geometry_filter": True,
            "enable_person_context": True,
        }
        if settings:
            cfg.update(settings)

        t0 = time.perf_counter()
        bgr = cv2.imdecode(np.fromfile(str(image_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Unable to read image: {image_path}")

        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        # Stage 1: YOLOv11n detection
        yolo_res = self.yolo.predict(bgr, imgsz=640, conf=0.14, iou=0.5, verbose=False)[0]  # type: ignore[union-attr]
        person_boxes: List[Tuple[int, int, int, int]] = []
        candidates: List[Dict[str, Any]] = []

        if yolo_res.boxes is not None and len(yolo_res.boxes) > 0:
            xyxy = yolo_res.boxes.xyxy.cpu().numpy()
            confs = yolo_res.boxes.conf.cpu().numpy()
            clss = yolo_res.boxes.cls.cpu().numpy().astype(int)

            for box_arr, conf, cls_id in zip(xyxy, confs, clss):
                box = _clamp_box(box_arr[0], box_arr[1], box_arr[2], box_arr[3], w, h)
                if cls_id == COCO_PERSON and conf >= 0.30:
                    person_boxes.append(box)
                elif cls_id in COCO_BLADE_CLASSES:
                    candidates.append(
                        {
                            "bbox": box,
                            "yolo_class": COCO_BLADE_CLASSES[cls_id],
                            "yolo_conf": float(conf),
                            "prior": "blade",
                            "yolo_confuser_hint": "",
                        }
                    )
                elif cls_id in COCO_CONFUSER_CLASSES and conf >= 0.22:
                    en_name, zh_name = COCO_CONFUSER_CLASSES[cls_id]
                    candidates.append(
                        {
                            "bbox": box,
                            "yolo_class": en_name,
                            "yolo_conf": float(conf),
                            "prior": "confuser",
                            "yolo_confuser_hint": zh_name,
                        }
                    )

        # Supplement with fast elongated fallback proposals if no strong blade was found
        existing_boxes = [c["bbox"] for c in candidates]
        has_strong_blade = any(c["prior"] == "blade" and c["yolo_conf"] >= 0.35 for c in candidates)
        if not has_strong_blade:
            fallbacks = self._propose_fallback_regions(bgr, person_boxes, existing_boxes)
            candidates.extend(fallbacks)

        # Deduplicate overlapping proposals (keep higher YOLO conf / blade prior first)
        candidates.sort(
            key=lambda c: (1 if c["prior"] == "blade" else 0, c["yolo_conf"]),
            reverse=True,
        )
        deduped: List[Dict[str, Any]] = []
        for cand in candidates:
            if any(_iou(cand["bbox"], d["bbox"]) > 0.55 for d in deduped):
                continue
            deduped.append(cand)
            if len(deduped) >= 6:
                break

        # Stage 2: OpenCLIP ViT-B/32 semantic verification
        clip_scores = self._classify_crops_clip(rgb, [c["bbox"] for c in deduped])

        items: List[Dict[str, Any]] = []
        run_tag = uuid.uuid4().hex[:10]
        det_thresh = float(cfg["detection_threshold"])
        margin_thresh = float(cfg["clip_margin_threshold"])
        confuser_thresh = float(cfg["suppress_confuser_threshold"])

        for idx, (cand, cscore) in enumerate(zip(deduped, clip_scores)):
            x1, y1, x2, y2 = cand["bbox"]
            bw = max(1, x2 - x1)
            bh = max(1, y2 - y1)
            aspect = max(bw, bh) / float(min(bw, bh))
            near_person = _box_near_person(cand["bbox"], person_boxes)

            blade_prob = float(cscore["blade_prob"])
            confuser_prob = float(cscore["confuser_prob"])
            margin = float(cscore["margin"])
            best_conf_cat = cscore["best_confuser_cat"]
            best_blade_cat = cscore["best_blade_cat"]

            # Geometry / context bonus (gentle, never overriding strong semantic evidence)
            context_bonus = 0.0
            if cfg["enable_person_context"] and near_person:
                context_bonus += 0.03
            if cfg["enable_geometry_filter"] and aspect >= 1.4:
                context_bonus += 0.02

            # Decision logic: separate true exposed blades vs elongated confusers
            is_alert = False
            is_suppressed_confuser = False
            reason = ""
            final_conf = blade_prob

            if cand["prior"] == "blade":
                # YOLO saw knife/scissors -> verify with CLIP so confusers aren't false alarms
                blended = min(0.99, 0.30 * cand["yolo_conf"] + 0.70 * blade_prob + context_bonus)
                final_conf = blended
                if (
                    blade_prob >= max(0.42, det_thresh - 0.08)
                    and margin >= margin_thresh
                    and not (best_conf_cat != "普通行人背景" and confuser_prob >= 0.55 and blade_prob < 0.55)
                ):
                    is_alert = True
                    reason = (
                        f"YOLOv11n({cand['yolo_class']} {cand['yolo_conf']:.2f}) + "
                        f"OpenCLIP 细粒度复核通过({best_blade_cat} 语义分 {blade_prob:.2f}，边际 +{margin:.3f})"
                    )
                else:
                    is_suppressed_confuser = True
                    final_conf = max(confuser_prob, 1.0 - blade_prob)
                    reason = (
                        f"二阶段语义复核拦截误报：疑似「{best_conf_cat}」"
                        f"(干扰分 {confuser_prob:.2f} vs 刀刃分 {blade_prob:.2f})"
                    )
            elif cand["prior"] == "confuser":
                # YOLO explicitly saw umbrella / bat / bottle / phone
                if (
                    cand["yolo_class"] != "umbrella"
                    and blade_prob >= max(0.75, det_thresh + 0.20)
                    and margin >= margin_thresh + 0.035
                ):
                    is_alert = True
                    final_conf = min(0.95, blade_prob)
                    reason = f"OpenCLIP 强语义复核提示刀刃特征({best_blade_cat} {blade_prob:.2f})，建议人工核查"
                else:
                    is_suppressed_confuser = True
                    final_conf = max(cand["yolo_conf"], confuser_prob)
                    shown_cat = cand["yolo_confuser_hint"] or best_conf_cat
                    if best_conf_cat in ("雨伞", "自拍杆", "长面包/法棍", "折扇/扇子", "球棒/木棍") and confuser_prob >= 0.35:
                        shown_cat = best_conf_cat
                    best_conf_cat = shown_cat
                    reason = (
                        f"精准拦截常见长条物误报：{shown_cat}"
                        f"(YOLO {cand['yolo_class']} {cand['yolo_conf']:.2f}，CLIP 干扰分 {confuser_prob:.2f})"
                    )
            else:
                # Fallback ROI proposal (elongated contour or hand/center ROI)
                strict_thresh = max(det_thresh + 0.06, 0.58)
                if blade_prob >= strict_thresh and margin >= margin_thresh + 0.015:
                    is_alert = True
                    final_conf = min(0.96, blade_prob + context_bonus)
                    reason = (
                        f"长条特征提议 + OpenCLIP 语义复核命中({best_blade_cat} {blade_prob:.2f}，"
                        f"边际 +{margin:.3f})"
                    )
                elif (
                    best_conf_cat in ("雨伞", "自拍杆", "长面包/法棍", "折扇/扇子", "球棒/木棍")
                    and confuser_prob >= confuser_thresh
                ):
                    is_suppressed_confuser = True
                    final_conf = confuser_prob
                    reason = f"长条物二次复核已拦截：{best_conf_cat}(语义分 {confuser_prob:.2f}，未触发刀具提示)"

            if not is_alert and not is_suppressed_confuser:
                continue

            crop_url = ""
            if save_artifacts:
                crop_url = self._save_crop_zoom(rgb, cand["bbox"], is_alert, run_tag, idx)

            items.append(
                {
                    "item_type": "alert" if is_alert else "suppressed",
                    "label": "疑似长刀类物品提示（待人工复核）" if is_alert else f"已拦截误报：{best_conf_cat}",
                    "category": best_blade_cat if is_alert else best_conf_cat,
                    "confidence": round(float(final_conf), 4),
                    "yolo_confidence": round(float(cand["yolo_conf"]), 4),
                    "clip_blade_score": round(blade_prob, 4),
                    "clip_confuser_score": round(confuser_prob, 4),
                    "confuser_label": "" if is_alert else best_conf_cat,
                    "bbox": [x1, y1, x2, y2],
                    "crop_path": crop_url,
                    "aspect_ratio": round(aspect, 2),
                    "near_person": near_person,
                    "reason": reason,
                }
            )

        # If multiple alerts exist on overlapping regions, keep the strongest non-overlapping ones
        alerts_only = [i for i in items if i["item_type"] == "alert"]
        suppressed_only = [i for i in items if i["item_type"] == "suppressed"]
        # If there is a confirmed alert, drop fallback suppressed noise that overlaps it
        filtered_suppressed = [
            s
            for s in suppressed_only
            if not any(_iou(tuple(s["bbox"]), tuple(a["bbox"])) > 0.35 for a in alerts_only)
        ]
        # Keep at most 3 suppressed items per image so UI stays clean
        filtered_suppressed.sort(key=lambda x: x["confidence"], reverse=True)
        final_items = alerts_only + filtered_suppressed[:3]

        annotated_url = ""
        if save_artifacts:
            annotated_url = self._save_annotated(rgb, final_items, run_tag)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "width": w,
            "height": h,
            "inference_ms": round(elapsed_ms, 2),
            "annotated_path": annotated_url,
            "items": final_items,
            "alert_count": len(alerts_only),
            "suppressed_count": len(filtered_suppressed[:3]),
        }


# Singleton instance used by FastAPI
detector_engine = ControlledBladeDetector()
