"""
Complete Offline Product Back-Label Block Annotation Pipeline (v3)
- 100% Local & Offline (OpenCV + RapidOCR + Paddle PP-DocLayout via ONNX Runtime)
- Zero Cloud APIs / Zero Ollama / Zero Class Names (Outputs Boxes + Content Only)
- Modes:
    * Full inference:        python run_complete_pipeline.py --inputs 01 02 03 --force
    * Instant JSON rectify:  python run_complete_pipeline.py --rectify-only
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from rapid_layout import RapidLayout
from rapidocr import RapidOCR

try:
    from rapid_layout import EngineType, ModelType, RapidLayoutInput
except ImportError:
    EngineType = None  # type: ignore
    ModelType = None  # type: ignore
    RapidLayoutInput = None  # type: ignore

IMAGE_EXTS = {".jpg", ".jpeg", ".jfif", ".png", ".webp", ".bmp", ".tif", ".tiff"}

PALETTE = [
    "#e6194b", "#1f77b4", "#ff7f0e", "#911eb4", "#008080",
    "#d62728", "#8c564b", "#e377c2", "#17becf", "#2ca02c",
    "#000075", "#f032e6", "#800000", "#808000", "#3cb44b",
]

PREFERRED_LAYOUT_MODELS = [
    "PP_DOCLAYOUT_PLUS_L",
    "PP_DOCLAYOUT_L",
    "PP_DOCLAYOUT_M",
    "DOCLAYOUT_DOCSTRUCTBENCH",
    "PP_DOCLAYOUT_S",
]

HEADING_HINTS = {"title", "paragraph_title", "doc_title", "section_header", "header"}
SKIP_NON_TEXT_HINTS = {"image", "figure", "chart", "seal", "formula_number"}

SECTION_START_RE = re.compile(
    r"^\s*(?:"
    r"(?:active\s+|other\s+|inactive\s+|key\s+)?ingredients?\s*[:\-]?|"
    r"composition\s*[:\-]?|"
    r"dosage\s*[:\-]|"
    r"recommended\s+(?:dosage|use|usage|intake)\s*[:\-]?|"
    r"directions?\s*(?:for\s+use)?\s*[:\-]?|"
    r"how\s+to\s+(?:use|prepare|cook|take)\s*[:\-]?|"
    r"preparation\s*[:\-]|"
    r"usage\s*[:\-]|"
    r"suitable\s+for\s*[:\-]|"
    r"storage(?:\s+instructions?)?\s*[:\-]?|"
    r"store\s+in\b|"
    r"warnings?\s*[:\-]?|"
    r"caution\s*[:\-]?|"
    r"safety(?:\s+information)?\s*[:\-]?|"
    r"allergen(?:\s+(?:info|information|advice|warning))?\s*[:\-]?|"
    r"allergy\s+advice\s*[:\-]?|"
    r"important\s+information\b|"
    r"before\s+taking\b|"
    r"reporting\s+of\s+side\s+effects\b|"
    r"(?:manufactured|mfg\.?|marketed|mk?td\.?|packed|imported|distributed|dist\.?|sold)(?:\s+exclusively)?\s+by\b|"
    r"dist\.?\s*(?:&|and)\s*sold(?:\s+exclusively)?\s+by\b|"
    r"country\s+of\s+origin\s*[:\-]?|"
    r"made\s+in\b|"
    r"(?:consumer|customer)\s+care\s*[:\-]?|"
    r"helpline\s*[:\-]?|"
    r"nutritional?\s*(?:facts?|information|value|profile)\b|"
    r"supplement\s+facts\b|"
    r"specifications?\s*[:\-]?|"
    r"m\.?r\.?p\.?\s*[:\-]|"
    r"net\s*(?:wt|weight|vol|volume|qty|quantity|content)\.?\s*[:\-]|"
    r"batch\s*no\.?\s*[:\-]|"
    r"best\s+before\b|"
    r"fssai\b"
    r")",
    re.I,
)

TABLE_ANCHOR_RE = re.compile(
    r"(?:nutritional?\s*(?:facts?|information|value|profile)|supplement\s+facts|typical\s+values?|amount\s+per\s+(?:serving|100\s*[gml]))",
    re.I,
)

TABLE_STOP_RE = re.compile(
    r"^\s*(?:"
    r"(?:active\s+|other\s+|inactive\s+|key\s+)?ingredients?\s*[:\-]?|"
    r"composition\s*[:\-]?|"
    r"allergen(?:\s+(?:info|information|advice|warning))?\s*[:\-]?|"
    r"allergy\s+advice\s*[:\-]?|"
    r"dosage\s*[:\-]|"
    r"directions?\s*(?:for\s+use)?\s*[:\-]?|"
    r"how\s+to\s+(?:use|prepare|cook|take)\s*[:\-]?|"
    r"storage(?:\s+instructions?)?\s*[:\-]?|"
    r"warnings?\s*[:\-]?|"
    r"caution\s*[:\-]?|"
    r"(?:manufactured|mfg\.?|marketed|packed|imported|distributed|dist\.?|sold)\s+by\b|"
    r"(?:consumer|customer)\s+care\s*[:\-]?|"
    r"www\."
    r")",
    re.I,
)

INLINE_KV_LEAD_RE = re.compile(
    r"^\s*([A-Z][A-Za-z/\-]+(?:\s+[A-Za-z/\-]+){0,3})\s*:\s*\S"
)

ADDRESS_SUBKEY_RE = re.compile(
    r"^(?:plot|door|flat|house|floor|room|wing|block|sector|phase|stage|street|road|lane|village|post|dist|district|taluk|pin|pincode|zip|adults|children)\b",
    re.I,
)

TABLE_VAL_RE = re.compile(
    r"^(?:[<>~]?\d+(?:[.,]\d+)?\s*(?:%|kcal|kj|mg|mcg|ug|g|gm|ml|l|iu|cfu|billion|million|v|w|hz|mah)?\b|"
    r"per\s+(?:serving|serve|100\s*[gml]|cap|tab)|amount|daily\s+value|%?\s*dv|%?\s*rda|%?\s*nrv|%?\s*ri\*?|typical\s+values?)",
    re.I,
)

PROTECTED_TEXT_RE = re.compile(
    r"(?:m\.?r\.?p|rs\.?|₹|inr|\$|batch|lot|mfg|pkd|exp|best\s+before|net\s*(?:wt|vol|qty)|fssai|lic|www\.|@|\b\d{3,}\b)",
    re.I,
)


# ---------------------------------------------------------------------------
# 1. Model Initialization & Geometry Helpers
# ---------------------------------------------------------------------------


def build_ocr_engine() -> RapidOCR:
    try:
        return RapidOCR(
            params={
                "Det.box_thresh": 0.30,
                "Det.thresh": 0.22,
                "Det.unclip_ratio": 1.75,
                "Det.limit_side_len": 1280,
                "Global.text_score": 0.25,
            }
        )
    except Exception:
        return RapidOCR()


def build_layout_engine(requested_model: Optional[str] = None) -> tuple[RapidLayout, str]:
    if ModelType is not None:
        candidates = ([requested_model] if requested_model else []) + PREFERRED_LAYOUT_MODELS
        for name in candidates:
            if not name or not hasattr(ModelType, name):
                continue
            m_enum = getattr(ModelType, name)
            if RapidLayoutInput is not None and EngineType is not None:
                try:
                    cfg = RapidLayoutInput(
                        model_type=m_enum,
                        engine_type=EngineType.ONNXRUNTIME,
                        conf_thresh=0.25,
                    )
                    return RapidLayout(cfg=cfg), name
                except TypeError:
                    try:
                        cfg = RapidLayoutInput(model_type=m_enum)
                        return RapidLayout(cfg=cfg), name
                    except Exception:
                        pass
                except Exception:
                    pass
            try:
                return RapidLayout(model_type=m_enum), name
            except Exception:
                pass
    return RapidLayout(), "default"


def clamp(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, v))


def load_upright_image(image_path: Path) -> Image.Image:
    with Image.open(image_path) as im:
        im = ImageOps.exif_transpose(im)
        return im.convert("RGB")


def poly_to_box(polygon: list[list[float]], width: int, height: int) -> tuple[list[int], list[int]]:
    xs = [float(p[0]) for p in polygon]
    ys = [float(p[1]) for p in polygon]
    x0 = clamp(int(round(min(xs))), 0, width)
    y0 = clamp(int(round(min(ys))), 0, height)
    x1 = clamp(int(round(max(xs))), 0, width)
    y1 = clamp(int(round(max(ys))), 0, height)
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    box_px = [x0, y0, x1, y1]
    box_1000 = [
        clamp(int(round(x0 * 1000.0 / max(1, width))), 0, 1000),
        clamp(int(round(y0 * 1000.0 / max(1, height))), 0, 1000),
        clamp(int(round(x1 * 1000.0 / max(1, width))), 0, 1000),
        clamp(int(round(y1 * 1000.0 / max(1, height))), 0, 1000),
    ]
    return box_px, box_1000


def box_area(b: list[int]) -> float:
    return float(max(0, b[2] - b[0]) * max(0, b[3] - b[1]))


def box_inter(a: list[int], b: list[int]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    return float(max(0, ix1 - ix0) * max(0, iy1 - iy0))


def box_iou(a: list[int], b: list[int]) -> float:
    inter = box_inter(a, b)
    union = box_area(a) + box_area(b) - inter
    return inter / union if union > 0 else 0.0


def is_vertical_line(ln: dict[str, Any]) -> bool:
    b = ln["bbox_px"]
    bw = max(1, b[2] - b[0])
    bh = max(1, b[3] - b[1])
    return bh > bw * 1.85 and len(ln["text"].strip()) >= 4


def order_quad_clockwise(pts: np.ndarray) -> list[list[int]]:
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    tl = pts[int(np.argmin(s))]
    br = pts[int(np.argmax(s))]
    tr = pts[int(np.argmin(diff))]
    bl = pts[int(np.argmax(diff))]
    return [
        [int(round(float(tl[0]))), int(round(float(tl[1])))],
        [int(round(float(tr[0]))), int(round(float(tr[1])))],
        [int(round(float(br[0]))), int(round(float(br[1])))],
        [int(round(float(bl[0]))), int(round(float(bl[1])))],
    ]


def compute_oriented_box(
    lines: list[dict[str, Any]], fallback_bbox: list[int], width: int, height: int
) -> tuple[list[list[int]], float]:
    x0, y0, x1, y1 = fallback_bbox
    axis_quad = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    if not lines:
        return axis_quad, 0.0

    all_pts = []
    for ln in lines:
        for p in ln.get("polygon_px", []):
            all_pts.append([float(p[0]), float(p[1])])
    if len(all_pts) < 4:
        return axis_quad, 0.0

    pts_arr = np.array(all_pts, dtype=np.float32)
    rect = cv2.minAreaRect(pts_arr)
    rw, rh = rect[1]
    if rw < 3.0 or rh < 3.0:
        return axis_quad, 0.0

    box_pts = cv2.boxPoints(rect)
    box_pts[:, 0] = np.clip(box_pts[:, 0], 0, width)
    box_pts[:, 1] = np.clip(box_pts[:, 1], 0, height)
    quad = order_quad_clockwise(box_pts)

    dx = float(quad[1][0] - quad[0][0])
    dy = float(quad[1][1] - quad[0][1])
    angle_deg = round(math.degrees(math.atan2(dy, dx)), 2) if abs(dx) > 1e-3 else 0.0
    if abs(angle_deg) < 1.2:
        return axis_quad, 0.0
    return quad, angle_deg


# ---------------------------------------------------------------------------
# 2. OpenCV Table/Divider Detection & Curved-Bar Cylindrical Dewarping
# ---------------------------------------------------------------------------


def detect_cv_structures(
    crop_bgr: np.ndarray, offset_x: int, offset_y: int, orig_w: int, orig_h: int
) -> tuple[list[list[int]], list[tuple[int, int, int]]]:
    ch, cw = crop_bgr.shape[:2]
    if cw < 60 or ch < 60:
        return [], []

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    bw = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 11
    )

    h_len = max(28, int(cw * 0.22))
    v_len = max(28, int(ch * 0.09))
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len))

    h_mask = cv2.morphologyEx(bw, cv2.MORPH_OPEN, h_kernel)
    v_mask = cv2.morphologyEx(bw, cv2.MORPH_OPEN, v_kernel)

    horiz_rules: list[tuple[int, int, int]] = []
    n_h, _, stats_h, _ = cv2.connectedComponentsWithStats(h_mask)
    for idx in range(1, n_h):
        x, y, w, h, _ = stats_h[idx]
        if w >= max(35, int(cw * 0.24)) and h <= max(8, int(ch * 0.025)):
            horiz_rules.append(
                (
                    clamp(y + h // 2 + offset_y, 0, orig_h),
                    clamp(x + offset_x, 0, orig_w),
                    clamp(x + w + offset_x, 0, orig_w),
                )
            )

    grid = cv2.bitwise_or(h_mask, v_mask)
    grid = cv2.morphologyEx(grid, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
    contours, _ = cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    cv_tables: list[list[int]] = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w < max(90, int(cw * 0.28)) or h < max(55, int(ch * 0.08)):
            continue
        if w * h > (cw * ch * 0.85):
            continue

        sub_h = h_mask[y : y + h, x : x + w]
        sub_v = v_mask[y : y + h, x : x + w]
        h_rows = np.where(sub_h.sum(axis=1) > (w * 255 * 0.45))[0]
        v_cols = np.where(sub_v.sum(axis=0) > (h * 255 * 0.35))[0]
        if len(h_rows) >= 2 and len(v_cols) >= 2:
            if (int(h_rows.max()) - int(h_rows.min())) >= h * 0.35 and (int(v_cols.max()) - int(v_cols.min())) >= w * 0.45:
                cv_tables.append(
                    [
                        clamp(x + offset_x, 0, orig_w),
                        clamp(y + offset_y, 0, orig_h),
                        clamp(x + w + offset_x, 0, orig_w),
                        clamp(y + h + offset_y, 0, orig_h),
                    ]
                )

    return cv_tables, horiz_rules


def estimate_and_dewarp_crop(crop_bgr: np.ndarray) -> tuple[np.ndarray, float, float]:
    ch, cw = crop_bgr.shape[:2]
    x_mid = cw * 0.5
    if cw < 140 or ch < 140:
        return crop_bgr, 0.0, x_mid

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 40, 120)
    bridge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 3))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, bridge)
    v_suppress = cv2.morphologyEx(closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 12)))
    horiz_curves = cv2.subtract(closed, v_suppress)

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(horiz_curves)
    coeffs: list[float] = []
    for i in range(1, n_labels):
        x, y, w, h, area = stats[i]
        if w < cw * 0.45 or h < 4 or h > ch * 0.10 or area < w * 1.2:
            continue
        ys, xs = np.where(labels[y : y + h, x : x + w] == i)
        if len(xs) < 40:
            continue
        xs_abs = xs.astype(np.float64) + x
        ys_abs = ys.astype(np.float64) + y

        bins = (xs_abs // 4).astype(np.int32)
        bx, by = [], []
        for b_id in np.unique(bins):
            mask = bins == b_id
            if mask.sum() >= 1:
                bx.append(float(np.mean(xs_abs[mask])))
                by.append(float(np.median(ys_abs[mask])))
        if len(bx) < 12:
            continue

        u = np.array(bx, dtype=np.float64) - x_mid
        yv = np.array(by, dtype=np.float64)
        A = np.column_stack([u * u, u, np.ones_like(u)])
        sol, _, _, _ = np.linalg.lstsq(A, yv, rcond=None)
        rmse = float(np.sqrt(np.mean((yv - (A @ sol)) ** 2)))
        if rmse <= 2.2:
            coeffs.append(float(sol[0]))

    if len(coeffs) < 2:
        return crop_bgr, 0.0, x_mid

    a_med = float(np.median(coeffs))
    same_sign = sum(1 for c in coeffs if (c * a_med) > 0)
    max_deflection = abs(a_med) * (x_mid ** 2)

    if same_sign < max(2, int(len(coeffs) * 0.65)) or not (4.0 <= max_deflection <= 34.0):
        return crop_bgr, 0.0, x_mid

    grid_y, grid_x = np.indices((ch, cw), dtype=np.float32)
    map_x = grid_x
    map_y = grid_y + np.float32(a_med) * ((grid_x - np.float32(x_mid)) ** 2)
    dewarped = cv2.remap(
        crop_bgr, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )
    return dewarped, a_med, x_mid


def unwarp_poly_points(poly: list[list[float]], quad_a: float, x_mid: float) -> list[list[float]]:
    if quad_a == 0.0:
        return poly
    return [[px, py + quad_a * ((px - x_mid) ** 2)] for px, py in poly]


# ---------------------------------------------------------------------------
# 3. 2-Stage Zoomed + Dewarped RapidOCR & Zoomed PP-DocLayout
# ---------------------------------------------------------------------------


def _run_ocr_on_bgr(
    engine: RapidOCR,
    crop_bgr: np.ndarray,
    offset_x: int,
    offset_y: int,
    orig_w: int,
    orig_h: int,
    min_target_side: int,
    max_scale: float,
    min_conf: float,
    quad_a: float = 0.0,
    x_mid: float = 0.0,
    clahe_boost: bool = False,
) -> list[dict[str, Any]]:
    ch, cw = crop_bgr.shape[:2]
    min_side = min(cw, ch)
    scale = 1.0
    work_bgr = crop_bgr

    if 0 < min_side < min_target_side:
        scale = min(max_scale, float(min_target_side) / float(min_side))
        work_bgr = cv2.resize(
            crop_bgr,
            (max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))),
            interpolation=cv2.INTER_CUBIC,
        )

    if clahe_boost:
        lab = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.6, tileGridSize=(8, 8))
        l_ch = clahe.apply(l_ch)
        work_bgr = cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    res = engine(np.ascontiguousarray(work_bgr))

    items: list[tuple[Any, str, float]] = []
    if res is None:
        return []
    if hasattr(res, "boxes") and hasattr(res, "txts"):
        if res.boxes is not None and res.txts is not None:
            scores = res.scores if getattr(res, "scores", None) is not None else [1.0] * len(res.txts)
            for box, txt, sc in zip(res.boxes, res.txts, scores):
                items.append((box, str(txt), float(sc)))
    elif isinstance(res, tuple) and res[0]:
        for row in res[0]:
            items.append((row[0], str(row[1]), float(row[2])))

    lines: list[dict[str, Any]] = []
    for box, text, score in items:
        cleaned = text.strip()
        if not cleaned or score < min_conf:
            continue
        local_poly = [[float(pt[0]) / scale, float(pt[1]) / scale] for pt in box]
        unwarped_local = unwarp_poly_points(local_poly, quad_a=quad_a, x_mid=x_mid)
        full_poly = [[p[0] + offset_x, p[1] + offset_y] for p in unwarped_local]
        box_px, box_1000 = poly_to_box(full_poly, orig_w, orig_h)
        lines.append(
            {
                "text": cleaned,
                "confidence": round(score, 4),
                "polygon_px": [
                    [clamp(int(round(p[0])), 0, orig_w), clamp(int(round(p[1])), 0, orig_h)]
                    for p in full_poly
                ],
                "bbox_px": box_px,
                "bbox_1000": box_1000,
            }
        )
    return lines


def deduplicate_ocr_lines(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if len(lines) <= 1:
        return lines
    ranked = sorted(
        lines,
        key=lambda l: (len(l["text"]) * 0.1 + l["confidence"]),
        reverse=True,
    )
    kept: list[dict[str, Any]] = []
    for ln in ranked:
        lb = ln["bbox_px"]
        la = max(1.0, box_area(lb))
        is_dup = False
        for u in kept:
            ub = u["bbox_px"]
            inter = box_inter(lb, ub)
            if box_iou(lb, ub) > 0.50 or (inter / min(la, max(1.0, box_area(ub)))) > 0.65:
                is_dup = True
                break
        if not is_dup:
            kept.append(ln)
    return kept


def run_rapidocr_two_stage(
    engine: RapidOCR, full_bgr: np.ndarray, min_conf: float
) -> tuple[list[dict[str, Any]], tuple[int, int, int, int], np.ndarray, float, float]:
    orig_h, orig_w = full_bgr.shape[:2]
    pass1 = _run_ocr_on_bgr(
        engine, full_bgr, 0, 0, orig_w, orig_h, min_target_side=720, max_scale=2.0, min_conf=min_conf
    )
    if not pass1:
        return [], (0, 0, orig_w, orig_h), full_bgr, 0.0, orig_w * 0.5

    tx0 = min(l["bbox_px"][0] for l in pass1)
    ty0 = min(l["bbox_px"][1] for l in pass1)
    tx1 = max(l["bbox_px"][2] for l in pass1)
    ty1 = max(l["bbox_px"][3] for l in pass1)

    pad_x = max(32, int((tx1 - tx0) * 0.18))
    pad_y = max(36, int((ty1 - ty0) * 0.24))
    cx0 = clamp(tx0 - pad_x, 0, orig_w)
    cy0 = clamp(ty0 - pad_y, 0, orig_h)
    cx1 = clamp(tx1 + pad_x, 0, orig_w)
    cy1 = clamp(ty1 + pad_y, 0, orig_h)

    crop_bgr = np.ascontiguousarray(full_bgr[cy0:cy1, cx0:cx1])
    dewarped_crop, quad_a, x_mid = estimate_and_dewarp_crop(crop_bgr)

    crop_area = (cx1 - cx0) * (cy1 - cy0)
    use_crop = (cx0, cy0, cx1, cy1) if crop_area < (orig_w * orig_h * 0.85) else (0, 0, orig_w, orig_h)

    if quad_a != 0.0 or crop_area < (orig_w * orig_h * 0.72) or min(orig_w, orig_h) < 900:
        pass2 = _run_ocr_on_bgr(
            engine,
            dewarped_crop,
            cx0,
            cy0,
            orig_w,
            orig_h,
            min_target_side=960,
            max_scale=2.4,
            min_conf=max(0.24, min_conf - 0.04),
            quad_a=quad_a,
            x_mid=x_mid,
            clahe_boost=True,
        )
        return deduplicate_ocr_lines(pass2 + pass1), use_crop, dewarped_crop, quad_a, x_mid

    return pass1, use_crop, dewarped_crop, quad_a, x_mid


def parse_box_xyxy(raw_box: Any, max_w: int, max_h: int) -> Optional[list[int]]:
    arr = np.asarray(raw_box, dtype=np.float32)
    if arr.size == 4:
        x0, y0, x1, y1 = arr.reshape(-1).tolist()
    elif arr.ndim == 2 and arr.shape[1] == 2:
        x0, y0 = float(arr[:, 0].min()), float(arr[:, 1].min())
        x1, y1 = float(arr[:, 0].max()), float(arr[:, 1].max())
    else:
        return None
    bx0 = clamp(int(round(min(x0, x1))), 0, max_w)
    by0 = clamp(int(round(min(y0, y1))), 0, max_h)
    bx1 = clamp(int(round(max(x0, x1))), 0, max_w)
    by1 = clamp(int(round(max(y0, y1))), 0, max_h)
    if (bx1 - bx0) < 4 or (by1 - by0) < 4:
        return None
    return [bx0, by0, bx1, by1]


def run_rapidlayout_zoomed(
    layout_engine: RapidLayout,
    dewarped_crop: np.ndarray,
    crop_box: tuple[int, int, int, int],
    quad_a: float,
    x_mid: float,
    orig_w: int,
    orig_h: int,
    min_score: float,
) -> list[dict[str, Any]]:
    cx0, cy0, _, _ = crop_box
    ch, cw = dewarped_crop.shape[:2]

    scale = 1.0
    work_bgr = dewarped_crop
    if 0 < min(cw, ch) < 760:
        scale = min(2.2, 860.0 / float(min(cw, ch)))
        work_bgr = cv2.resize(
            dewarped_crop,
            (max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))),
            interpolation=cv2.INTER_CUBIC,
        )

    sh, sw = work_bgr.shape[:2]
    res = layout_engine(np.ascontiguousarray(work_bgr))
    if res is None:
        return []

    raw_boxes, raw_scores, raw_names = [], [], []
    if hasattr(res, "boxes"):
        raw_boxes = [] if res.boxes is None else list(res.boxes)
        raw_scores = [1.0] * len(raw_boxes) if getattr(res, "scores", None) is None else list(res.scores)
        raw_names = ["text"] * len(raw_boxes) if getattr(res, "class_names", None) is None else list(res.class_names)
    elif isinstance(res, tuple) and len(res) >= 3:
        raw_boxes = [] if res[0] is None else list(res[0])
        raw_scores = [1.0] * len(raw_boxes) if res[1] is None else list(res[1])
        raw_names = ["text"] * len(raw_boxes) if res[2] is None else list(res[2])

    regions: list[dict[str, Any]] = []
    for rb, sc, name in zip(raw_boxes, raw_scores, raw_names):
        score = float(sc)
        if score < min_score:
            continue
        box = parse_box_xyxy(rb, sw, sh)
        if box is None:
            continue
        lx0, ly0 = box[0] / scale, box[1] / scale
        lx1, ly1 = box[2] / scale, box[3] / scale
        quad = unwarp_poly_points(
            [[lx0, ly0], [lx1, ly0], [lx1, ly1], [lx0, ly1]], quad_a=quad_a, x_mid=x_mid
        )
        full_poly = [[p[0] + cx0, p[1] + cy0] for p in quad]
        full_box, _ = poly_to_box(full_poly, orig_w, orig_h)
        kind = str(name).strip().lower().replace("-", "_").replace(" ", "_")
        regions.append({"bbox_px": full_box, "score": score, "_kind": kind})
    return regions


# ---------------------------------------------------------------------------
# 4. Layout Cleanup, Table-Grid Locking, 2-Bottle Split & Section Refinement
# ---------------------------------------------------------------------------


def clean_and_pair_layout_regions(
    regions: list[dict[str, Any]],
    cv_table_boxes: list[list[int]],
    med_h: float,
) -> list[dict[str, Any]]:
    combined = list(regions)
    for tb in cv_table_boxes:
        combined.append({"bbox_px": tb, "score": 0.92, "_kind": "cv_table"})

    if not combined:
        return []

    kept = [r for r in combined if r["_kind"] not in SKIP_NON_TEXT_HINTS]
    if not kept:
        return []

    kept.sort(key=lambda r: (1 if r["_kind"] == "cv_table" else 0, r["score"]), reverse=True)
    dedup: list[dict[str, Any]] = []
    for r in kept:
        if not any(box_iou(r["bbox_px"], u["bbox_px"]) > 0.72 for u in dedup):
            dedup.append(r)

    ux0 = min(r["bbox_px"][0] for r in dedup)
    uy0 = min(r["bbox_px"][1] for r in dedup)
    ux1 = max(r["bbox_px"][2] for r in dedup)
    uy1 = max(r["bbox_px"][3] for r in dedup)
    total_union_area = max(1.0, float((ux1 - ux0) * (uy1 - uy0)))

    no_wrappers: list[dict[str, Any]] = []
    for i, r in enumerate(dedup):
        a_r = box_area(r["bbox_px"])
        enclosed = 0
        for j, o in enumerate(dedup):
            if i == j:
                continue
            a_o = box_area(o["bbox_px"])
            if 0 < a_o < a_r * 0.80 and (box_inter(r["bbox_px"], o["bbox_px"]) / a_o) >= 0.75:
                enclosed += 1
        is_oversized_wrapper = (enclosed >= 1) and (a_r > total_union_area * 0.58)
        if (enclosed >= 2 or is_oversized_wrapper) and "table" not in r["_kind"]:
            continue
        no_wrappers.append(r)

    table_boxes = [r["bbox_px"] for r in no_wrappers if "table" in r["_kind"]]
    refined: list[dict[str, Any]] = []
    for r in no_wrappers:
        if "table" not in r["_kind"]:
            a_r = max(1.0, box_area(r["bbox_px"]))
            if any((box_inter(r["bbox_px"], tb) / a_r) >= 0.68 for tb in table_boxes):
                continue
        refined.append(r)

    refined.sort(key=lambda r: (r["bbox_px"][1], r["bbox_px"][0]))
    merged_flags = [False] * len(refined)
    paired: list[dict[str, Any]] = []

    for i, r in enumerate(refined):
        if merged_flags[i]:
            continue
        b = list(r["bbox_px"])
        bh = b[3] - b[1]
        is_small_heading = (r["_kind"] in HEADING_HINTS) and (bh <= med_h * 3.2)

        if is_small_heading:
            best_j = -1
            best_dy = max(med_h * 1.4, 12.0)
            for j, cand in enumerate(refined):
                if j == i or merged_flags[j]:
                    continue
                if cand["_kind"] in HEADING_HINTS or "table" in cand["_kind"]:
                    continue
                cb = cand["bbox_px"]
                dy = cb[1] - b[3]
                if -med_h * 0.4 <= dy <= best_dy:
                    h_ov = min(b[2], cb[2]) - max(b[0], cb[0])
                    min_w = max(1, min(b[2] - b[0], cb[2] - cb[0]))
                    same_col = (h_ov / min_w >= 0.35) or (abs(b[0] - cb[0]) <= med_h * 1.8)
                    if same_col:
                        best_dy = dy
                        best_j = j
            if best_j != -1:
                cb = refined[best_j]["bbox_px"]
                b = [min(b[0], cb[0]), min(b[1], cb[1]), max(b[2], cb[2]), max(b[3], cb[3])]
                merged_flags[best_j] = True

        merged_flags[i] = True
        paired.append({"bbox_px": b, "score": r["score"], "_kind": r["_kind"]})

    return paired


def group_into_visual_rows(lines: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    if not lines:
        return []
    heights = [max(1, l["bbox_px"][3] - l["bbox_px"][1]) for l in lines]
    med_h = float(np.median(heights))
    sorted_lines = sorted(
        lines,
        key=lambda l: ((l["bbox_px"][1] + l["bbox_px"][3]) * 0.5, l["bbox_px"][0]),
    )
    rows: list[list[dict[str, Any]]] = []
    for ln in sorted_lines:
        ly0, ly1 = ln["bbox_px"][1], ln["bbox_px"][3]
        lh = max(1, ly1 - ly0)
        lcy = 0.5 * (ly0 + ly1)
        if rows:
            prev_row = rows[-1]
            py0 = min(p["bbox_px"][1] for p in prev_row)
            py1 = max(p["bbox_px"][3] for p in prev_row)
            pcy = 0.5 * (py0 + py1)
            ov = min(ly1, py1) - max(ly0, py0)
            if ov > 0.42 * min(lh, max(1, py1 - py0)) or abs(lcy - pcy) <= med_h * 0.38:
                prev_row.append(ln)
                continue
        rows.append([ln])
    for r in rows:
        r.sort(key=lambda l: l["bbox_px"][0])
    return rows


def row_has_table_column_gap(row: list[dict[str, Any]], med_h: float) -> bool:
    if len(row) < 2:
        return False
    right_txt = row[-1]["text"].strip()
    if not (TABLE_VAL_RE.search(right_txt) is not None or re.search(r"\d", right_txt) is not None):
        return False
    if len(right_txt.split()) > 5:
        return False
    max_gap = max(row[k]["bbox_px"][0] - row[k - 1]["bbox_px"][2] for k in range(1, len(row)))
    return max_gap >= max(4.0, med_h * 0.75)


def is_table_value_split(left_lines: list[dict[str, Any]], right_lines: list[dict[str, Any]]) -> bool:
    if not left_lines or not right_lines:
        return False

    right_rows = group_into_visual_rows(right_lines)
    multi_cell_right = sum(1 for r in right_rows if len(r) >= 2)
    if len(right_rows) >= 3 and (multi_cell_right / len(right_rows)) >= 0.35:
        return False

    aligned = 0
    val_like = 0
    word_counts = []
    for r in right_lines:
        ry0, ry1 = r["bbox_px"][1], r["bbox_px"][3]
        rh = max(1, ry1 - ry0)
        words = r["text"].split()
        word_counts.append(len(words))
        if len(words) <= 4 and (TABLE_VAL_RE.search(r["text"]) or re.search(r"\d", r["text"])):
            val_like += 1
        for l in left_lines:
            ly0, ly1 = l["bbox_px"][1], l["bbox_px"][3]
            lh = max(1, ly1 - ly0)
            if (min(ry1, ly1) - max(ry0, ly0)) > 0.35 * min(rh, lh):
                aligned += 1
                break
    n_r = len(right_lines)
    return (aligned / n_r) >= 0.55 and ((val_like / n_r) >= 0.55 or (sum(word_counts) / n_r) <= 2.8)


def _find_vertical_gutter_with_peel(
    lines: list[dict[str, Any]], med_h: float
) -> Optional[tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]]:
    if len(lines) < 4:
        return None
    rx0 = min(l["bbox_px"][0] for l in lines)
    rx1 = max(l["bbox_px"][2] for l in lines)
    ry0 = min(l["bbox_px"][1] for l in lines)
    ry1 = max(l["bbox_px"][3] for l in lines)
    rw = rx1 - rx0
    rh = max(1, ry1 - ry0)
    if rw < med_h * 8:
        return None

    cov = np.zeros(rw + 1, dtype=np.int32)
    eroded_spans: list[tuple[int, int]] = []
    for l in lines:
        lh = max(1, l["bbox_px"][3] - l["bbox_px"][1])
        pad = min(3, max(1, int(lh * 0.14)))
        ex0 = l["bbox_px"][0] + pad
        ex1 = l["bbox_px"][2] - pad
        eroded_spans.append((ex0, ex1))
        sx0 = max(0, ex0 - rx0)
        sx1 = min(rw, ex1 - rx0)
        if sx1 > sx0:
            cov[sx0:sx1] += 1

    lo_x, hi_x = int(rw * 0.20), int(rw * 0.80)
    min_gutter = max(4, int(med_h * 0.35))

    candidates: list[tuple[int, int]] = []
    run_start = None
    for x in range(lo_x, hi_x):
        if cov[x] == 0:
            if run_start is None:
                run_start = x
        else:
            if run_start is not None:
                if x - run_start >= min_gutter:
                    candidates.append((x - run_start, rx0 + (run_start + x) // 2))
                run_start = None
    if run_start is not None and hi_x - run_start >= min_gutter:
        candidates.append((hi_x - run_start, rx0 + (run_start + hi_x) // 2))

    candidates.sort(key=lambda c: c[0], reverse=True)
    for _, cut_x in candidates:
        left = [l for l in lines if (l["bbox_px"][0] + l["bbox_px"][2]) * 0.5 < cut_x]
        right = [l for l in lines if (l["bbox_px"][0] + l["bbox_px"][2]) * 0.5 >= cut_x]
        if len(left) >= 2 and len(right) >= 2 and not is_table_value_split(left, right):
            return [], left, right

    if len(lines) >= 6 and hi_x > lo_x:
        min_cov = int(cov[lo_x:hi_x].min())
        if 1 <= min_cov <= 3:
            peel_cands: list[tuple[int, int]] = []
            run_start = None
            for x in range(lo_x, hi_x):
                if cov[x] <= min_cov:
                    if run_start is None:
                        run_start = x
                else:
                    if run_start is not None:
                        if x - run_start >= min_gutter:
                            peel_cands.append((x - run_start, rx0 + (run_start + x) // 2))
                        run_start = None
            if run_start is not None and hi_x - run_start >= min_gutter:
                peel_cands.append((hi_x - run_start, rx0 + (run_start + hi_x) // 2))

            peel_cands.sort(key=lambda c: c[0], reverse=True)
            for _, cut_x in peel_cands:
                straddlers: list[dict[str, Any]] = []
                rest: list[dict[str, Any]] = []
                for l, (ex0, ex1) in zip(lines, eroded_spans):
                    if ex0 < cut_x < ex1:
                        straddlers.append(l)
                    else:
                        rest.append(l)
                if not (1 <= len(straddlers) <= 3):
                    continue
                near_top = all(l["bbox_px"][3] <= ry0 + rh * 0.34 for l in straddlers)
                near_bot = all(l["bbox_px"][1] >= ry0 + rh * 0.70 for l in straddlers)
                if not (near_top or near_bot):
                    continue
                left = [l for l in rest if (l["bbox_px"][0] + l["bbox_px"][2]) * 0.5 < cut_x]
                right = [l for l in rest if (l["bbox_px"][0] + l["bbox_px"][2]) * 0.5 >= cut_x]
                if len(left) >= 3 and len(right) >= 3 and not is_table_value_split(left, right):
                    return straddlers, left, right

    return None


def split_side_by_side_columns(
    lines: list[dict[str, Any]], med_h: float, depth: int = 0
) -> list[list[dict[str, Any]]]:
    if depth >= 4:
        return [lines]
    res = _find_vertical_gutter_with_peel(lines, med_h)
    if res is None:
        return [lines]
    straddlers, left, right = res
    parts: list[list[dict[str, Any]]] = []
    if straddlers:
        parts.append(straddlers)
    parts.extend(split_side_by_side_columns(left, med_h, depth + 1))
    parts.extend(split_side_by_side_columns(right, med_h, depth + 1))
    return parts


def has_cv_horizontal_divider(
    prev_box: list[int],
    curr_box: list[int],
    col_x0: int,
    col_x1: int,
    horiz_rules: list[tuple[int, int, int]],
) -> bool:
    y_top = prev_box[3] - 2
    y_bot = curr_box[1] + 2
    col_w = max(1, col_x1 - col_x0)
    for ry, rx0, rx1 in horiz_rules:
        if y_top <= ry <= y_bot:
            ov = min(col_x1, rx1) - max(col_x0, rx0)
            if ov >= col_w * 0.35:
                return True
    return False


def refine_split_block(
    lines: list[dict[str, Any]],
    kind: str,
    horiz_rules: list[tuple[int, int, int]],
    med_h: float,
) -> list[list[dict[str, Any]]]:
    if kind == "cv_table":
        return [[l for r in group_into_visual_rows(lines) for l in r]]

    col_chunks = split_side_by_side_columns(lines, med_h)
    out_blocks: list[list[dict[str, Any]]] = []

    for chunk in col_chunks:
        rows = group_into_visual_rows(chunk)
        if len(rows) <= 1:
            out_blocks.append([l for r in rows for l in r])
            continue

        row_boxes = [
            [
                min(l["bbox_px"][0] for l in r),
                min(l["bbox_px"][1] for l in r),
                max(l["bbox_px"][2] for l in r),
                max(l["bbox_px"][3] for l in r),
            ]
            for r in rows
        ]

        is_tbl_row = [row_has_table_column_gap(r, med_h) for r in rows]

        if ("table" in kind and len(col_chunks) == 1) and sum(is_tbl_row) >= max(2, int(len(rows) * 0.45)):
            out_blocks.append([l for r in rows for l in r])
            continue
        if sum(is_tbl_row) >= max(3, int(len(rows) * 0.70)):
            out_blocks.append([l for r in rows for l in r])
            continue

        col_x0 = min(b[0] for b in row_boxes)
        col_x1 = max(b[2] for b in row_boxes)

        pos_gaps = []
        for i in range(1, len(row_boxes)):
            dy = row_boxes[i][1] - row_boxes[i - 1][3]
            if -med_h * 0.3 <= dy <= med_h * 2.2:
                pos_gaps.append(max(0.0, float(dy)))
        med_vgap = float(np.median(pos_gaps)) if pos_gaps else med_h * 0.25

        split_indices = [0]
        for i in range(1, len(rows)):
            row_text = " ".join(l["text"] for l in rows[i]).strip()
            prev_text = " ".join(l["text"] for l in rows[i - 1]).strip()
            dy = float(row_boxes[i][1] - row_boxes[i - 1][3])
            prev_end = prev_text[-1:] if prev_text else ""

            if is_tbl_row[i] and is_tbl_row[i - 1] and dy <= med_h * 1.6:
                continue

            kv_match = INLINE_KV_LEAD_RE.match(row_text)
            is_general_kv = (
                kv_match is not None
                and ADDRESS_SUBKEY_RE.match(kv_match.group(1)) is None
                and dy > med_vgap * 1.25
            )

            is_section_lead = (
                (SECTION_START_RE.search(row_text) is not None or is_general_kv)
                and row_boxes[i][0] <= col_x0 + med_h * 2.5
                and prev_end not in ",-"
            )
            has_div = (not is_tbl_row[i]) and has_cv_horizontal_divider(
                row_boxes[i - 1], row_boxes[i], col_x0, col_x1, horiz_rules
            )
            big_gap = (not is_tbl_row[i]) and (dy > max(med_h * 1.35, med_vgap * 3.2))

            if is_section_lead or has_div or big_gap:
                split_indices.append(i)

        for k, s_i in enumerate(split_indices):
            e_i = split_indices[k + 1] if k + 1 < len(split_indices) else len(rows)
            grp = [l for r in rows[s_i:e_i] for l in r]
            if grp:
                out_blocks.append(grp)

    return out_blocks


def cluster_uncovered_lines(lines: list[dict[str, Any]], med_h: float) -> list[list[dict[str, Any]]]:
    if len(lines) <= 1:
        return [lines] if lines else []

    vert_lines = [l for l in lines if is_vertical_line(l)]
    horiz_lines = [l for l in lines if not is_vertical_line(l)]

    groups: list[list[dict[str, Any]]] = [[v] for v in vert_lines]
    sorted_ln = [l for r in group_into_visual_rows(horiz_lines) for l in r]
    h_groups: list[list[dict[str, Any]]] = []
    for ln in sorted_ln:
        lx0, ly0, lx1, ly1 = ln["bbox_px"]
        placed = False
        for grp in reversed(h_groups):
            gx0 = min(g["bbox_px"][0] for g in grp)
            gy0 = min(g["bbox_px"][1] for g in grp)
            gx1 = max(g["bbox_px"][2] for g in grp)
            gy1 = max(g["bbox_px"][3] for g in grp)
            dx = max(0, max(lx0 - gx1, gx0 - lx1))
            dy = max(0, max(ly0 - gy1, gy0 - ly1))
            v_ov = min(ly1, gy1) - max(ly0, gy0)
            same_row = v_ov > 0.4 * med_h and dx <= med_h * 2.2
            stacked = dy <= med_h * 1.25 and (min(lx1, gx1) - max(lx0, gx0) > 0 or abs(lx0 - gx0) <= med_h * 1.8)
            if same_row or stacked:
                grp.append(ln)
                placed = True
                break
        if not placed:
            h_groups.append([ln])

    groups.extend([[l for r in group_into_visual_rows(g) for l in r] for g in h_groups])
    return groups


# ---------------------------------------------------------------------------
# 5. Noise Filters, Borderless Table Unifier & XY-Cut Order
# ---------------------------------------------------------------------------


def filter_icon_and_edge_noise(
    groups: list[list[dict[str, Any]]], med_h: float
) -> list[list[dict[str, Any]]]:
    if len(groups) <= 1:
        return groups

    boxes = [
        [
            min(l["bbox_px"][0] for l in g),
            min(l["bbox_px"][1] for l in g),
            max(l["bbox_px"][2] for l in g),
            max(l["bbox_px"][3] for l in g),
        ]
        for g in groups
    ]
    areas = [box_area(b) for b in boxes]
    main_idx = int(np.argmax(areas))
    mx0, _, mx1, _ = boxes[main_idx]
    main_w = mx1 - mx0

    header_y0 = None
    for grp, b in zip(groups, boxes):
        txt = " ".join(l["text"] for l in grp).strip()
        if TABLE_ANCHOR_RE.search(txt) or SECTION_START_RE.search(txt):
            if header_y0 is None or b[1] < header_y0:
                header_y0 = b[1]

    cleaned: list[list[dict[str, Any]]] = []
    for idx, (grp, b) in enumerate(zip(groups, boxes)):
        if idx == main_idx:
            cleaned.append(grp)
            continue

        bw = b[2] - b[0]
        bh = b[3] - b[1]
        full_txt = " ".join(l["text"] for l in grp).strip()
        alnum = re.sub(r"[^A-Za-z0-9]", "", full_txt)
        has_digits = any(ch.isdigit() for ch in alnum)
        avg_conf = float(np.mean([l["confidence"] for l in grp]))

        if PROTECTED_TEXT_RE.search(full_txt) or has_digits:
            cleaned.append(grp)
            continue

        # 1. Bottle-shoulder glare / capsule ghost above the top label header
        if header_y0 is not None and b[3] <= header_y0 + 4:
            real_words = re.findall(r"[A-Za-z]{4,}", full_txt)
            if avg_conf < 0.78 and len(real_words) <= 1 and len(grp) <= 2:
                continue

        # 2. Tiny 1-4 character icon/flag/logo hallucinations
        if len(grp) <= 2 and len(alnum) <= 4 and bw < med_h * 4.5 and bh < med_h * 3.0:
            continue

        # 3. Clipped horizontal fragments on extreme curved left/right flanks of round bottles
        if main_w >= med_h * 6 and not any(is_vertical_line(l) for l in grp):
            on_extreme_flank = (b[2] <= mx0 + 12) or (b[0] >= mx1 - 12)
            is_narrow_strip = (bw < main_w * 0.20) and (bw < med_h * 4.2)
            lowercase_starts = sum(1 for l in grp if l["text"] and l["text"][0].islower())
            if (
                on_extreme_flank
                and is_narrow_strip
                and (avg_conf < 0.85 or lowercase_starts >= max(1, int(len(grp) * 0.34)) or len(alnum) <= 12)
            ):
                continue

        cleaned.append(grp)
    return cleaned if cleaned else groups


def consolidate_borderless_tables(
    groups: list[list[dict[str, Any]]], med_h: float
) -> list[list[dict[str, Any]]]:
    """
    Unifies borderless Nutrition / Supplement Facts tables whose sub-rows, right-column
    numeric values (e.g. '25 mg', '10 mg', '%RI*'), or *Reference Intake footnotes got
    fragmented into separate mini-boxes, while stopping cleanly before Ingredients/Directions.
    """
    if len(groups) <= 1:
        return groups

    def _box(g: list[dict[str, Any]]) -> list[int]:
        return [
            min(l["bbox_px"][0] for l in g),
            min(l["bbox_px"][1] for l in g),
            max(l["bbox_px"][2] for l in g),
            max(l["bbox_px"][3] for l in g),
        ]

    boxes = [_box(g) for g in groups]
    n = len(groups)
    consumed = [False] * n
    merged_out: list[list[dict[str, Any]]] = []
    order = sorted(range(n), key=lambda i: (boxes[i][1], boxes[i][0]))

    for idx in order:
        if consumed[idx]:
            continue
        grp = groups[idx]
        b = list(boxes[idx])
        txt = " ".join(l["text"] for l in grp).strip()

        if not TABLE_ANCHOR_RE.search(txt):
            continue

        tbl_x0, tbl_y0, tbl_x1, tbl_y1 = b
        for j in order:
            if j == idx or consumed[j]:
                continue
            jb = boxes[j]
            jtxt = " ".join(l["text"] for l in groups[j]).strip()
            if TABLE_STOP_RE.search(jtxt):
                continue
            v_ov = min(tbl_y1, jb[3]) - max(tbl_y0, jb[1])
            if v_ov > 0 and jb[0] >= tbl_x0 - med_h * 2 and (jb[0] - tbl_x1) <= (tbl_x1 - tbl_x0) * 0.9:
                tbl_x0 = min(tbl_x0, jb[0])
                tbl_x1 = max(tbl_x1, jb[2])

        combined_lines = list(grp)
        consumed[idx] = True
        changed = True
        while changed:
            changed = False
            for j in order:
                if consumed[j]:
                    continue
                jb = boxes[j]
                jtxt = " ".join(l["text"] for l in groups[j]).strip()
                if TABLE_STOP_RE.search(jtxt):
                    continue

                h_ov = min(tbl_x1, jb[2]) - max(tbl_x0, jb[0])
                jw = max(1, jb[2] - jb[0])
                if h_ov < jw * 0.45:
                    continue

                dy = jb[1] - tbl_y1
                if jb[1] >= tbl_y0 - med_h * 0.5 and dy <= med_h * 2.0:
                    combined_lines.extend(groups[j])
                    consumed[j] = True
                    tbl_x0 = min(tbl_x0, jb[0])
                    tbl_y0 = min(tbl_y0, jb[1])
                    tbl_x1 = max(tbl_x1, jb[2])
                    tbl_y1 = max(tbl_y1, jb[3])
                    changed = True

        ordered_tbl = [l for r in group_into_visual_rows(combined_lines) for l in r]
        merged_out.append(ordered_tbl)

    for i in range(n):
        if not consumed[i]:
            merged_out.append(groups[i])

    return merged_out


def xy_cut_order_groups(groups: list[list[dict[str, Any]]]) -> list[list[dict[str, Any]]]:
    if len(groups) <= 1:
        return groups

    items = []
    for g in groups:
        b = [
            min(l["bbox_px"][0] for l in g),
            min(l["bbox_px"][1] for l in g),
            max(l["bbox_px"][2] for l in g),
            max(l["bbox_px"][3] for l in g),
        ]
        items.append((b, g))

    def _order(sub: list[tuple[list[int], list[dict[str, Any]]]]) -> list[list[dict[str, Any]]]:
        if len(sub) <= 1:
            return [s[1] for s in sub]

        sub_y = sorted(sub, key=lambda x: (x[0][1], x[0][0]))
        max_y1 = sub_y[0][0][3]
        for k in range(1, len(sub_y)):
            if sub_y[k][0][1] > max_y1 + 4:
                return _order(sub_y[:k]) + _order(sub_y[k:])
            max_y1 = max(max_y1, sub_y[k][0][3])

        sub_x = sorted(sub, key=lambda x: (x[0][0], x[0][1]))
        max_x1 = sub_x[0][0][2]
        for k in range(1, len(sub_x)):
            if sub_x[k][0][0] > max_x1 + 2:
                return _order(sub_x[:k]) + _order(sub_x[k:])
            max_x1 = max(max_x1, sub_x[k][0][2])

        return [s[1] for s in sub_y]

    return _order(items)


def finalize_blocks_from_groups(
    raw_groups: list[list[dict[str, Any]]],
    med_h: float,
    width: int,
    height: int,
    extra_empty_boxes: Optional[list[list[int]]] = None,
) -> list[dict[str, Any]]:
    if raw_groups:
        raw_groups = filter_icon_and_edge_noise(raw_groups, med_h=med_h)
        raw_groups = consolidate_borderless_tables(raw_groups, med_h=med_h)
    ordered_groups = xy_cut_order_groups(raw_groups)

    blocks_out: list[dict[str, Any]] = []
    for grp in ordered_groups:
        x0 = min(l["bbox_px"][0] for l in grp)
        y0 = min(l["bbox_px"][1] for l in grp)
        x1 = max(l["bbox_px"][2] for l in grp)
        y1 = max(l["bbox_px"][3] for l in grp)
        axis_box = [x0, y0, x1, y1]
        rot_box, angle_deg = compute_oriented_box(grp, axis_box, width, height)
        blocks_out.append(
            {
                "block_id": 0,
                "bbox_px": axis_box,
                "bbox_1000": [
                    clamp(int(round(x0 * 1000.0 / max(1, width))), 0, 1000),
                    clamp(int(round(y0 * 1000.0 / max(1, height))), 0, 1000),
                    clamp(int(round(x1 * 1000.0 / max(1, width))), 0, 1000),
                    clamp(int(round(y1 * 1000.0 / max(1, height))), 0, 1000),
                ],
                "rotated_box_px": rot_box,
                "rotation_angle_deg": angle_deg,
                "content": " ".join(l["text"] for l in grp),
                "lines": [
                    {
                        "text": l["text"],
                        "bbox_px": l["bbox_px"],
                        "bbox_1000": l["bbox_1000"],
                        "polygon_px": l.get("polygon_px", [[l["bbox_px"][0], l["bbox_px"][1]], [l["bbox_px"][2], l["bbox_px"][1]], [l["bbox_px"][2], l["bbox_px"][3]], [l["bbox_px"][0], l["bbox_px"][3]]]),
                        "confidence": l["confidence"],
                    }
                    for l in grp
                ],
            }
        )

    for eb in extra_empty_boxes or []:
        blocks_out.append(
            {
                "block_id": 0,
                "bbox_px": eb,
                "bbox_1000": [
                    clamp(int(round(eb[0] * 1000.0 / max(1, width))), 0, 1000),
                    clamp(int(round(eb[1] * 1000.0 / max(1, height))), 0, 1000),
                    clamp(int(round(eb[2] * 1000.0 / max(1, width))), 0, 1000),
                    clamp(int(round(eb[3] * 1000.0 / max(1, height))), 0, 1000),
                ],
                "rotated_box_px": [[eb[0], eb[1]], [eb[2], eb[1]], [eb[2], eb[3]], [eb[0], eb[3]]],
                "rotation_angle_deg": 0.0,
                "content": "",
                "lines": [],
            }
        )

    for idx, b in enumerate(blocks_out, start=1):
        b["block_id"] = idx
    return blocks_out


def snap_ocr_to_blocks(
    ocr_engine: RapidOCR,
    full_bgr: np.ndarray,
    ocr_lines: list[dict[str, Any]],
    layout_regions: list[dict[str, Any]],
    horiz_rules: list[tuple[int, int, int]],
    width: int,
    height: int,
) -> list[dict[str, Any]]:
    heights = [max(1, l["bbox_px"][3] - l["bbox_px"][1]) for l in ocr_lines] if ocr_lines else []
    med_h = float(np.median(heights)) if heights else max(12.0, height * 0.02)

    assigned: dict[int, list[dict[str, Any]]] = {i: [] for i in range(len(layout_regions))}
    uncovered: list[dict[str, Any]] = []

    for ln in ocr_lines:
        lb = ln["bbox_px"]
        l_area = max(1.0, box_area(lb))
        cx = 0.5 * (lb[0] + lb[2])
        cy = 0.5 * (lb[1] + lb[3])

        best_k = -1
        best_key = (-1.0, 0.0)
        for k, reg in enumerate(layout_regions):
            vb = reg["bbox_px"]
            cov = box_inter(lb, vb) / l_area
            center_in = (vb[0] - 2 <= cx <= vb[2] + 2) and (vb[1] - 2 <= cy <= vb[3] + 2)
            bonus = 0.35 if (reg["_kind"] == "cv_table" and center_in) else (0.25 if center_in else 0.0)
            score = cov + bonus
            if cov >= 0.25 or center_in:
                key = (round(score, 2), -box_area(vb))
                if key > best_key:
                    best_key = key
                    best_k = k

        if best_k != -1:
            assigned[best_k].append(ln)
        else:
            uncovered.append(ln)

    extra_empty_boxes: list[list[int]] = []
    for k, reg in enumerate(layout_regions):
        if assigned[k]:
            continue
        rx0, ry0, rx1, ry1 = reg["bbox_px"]
        pad = 12
        ex0, ey0 = clamp(rx0 - pad, 0, width), clamp(ry0 - pad, 0, height)
        ex1, ey1 = clamp(rx1 + pad, 0, width), clamp(ry1 + pad, 0, height)
        if (ex1 - ex0) < 12 or (ey1 - ey0) < 10:
            continue
        recovered = _run_ocr_on_bgr(
            ocr_engine,
            np.ascontiguousarray(full_bgr[ey0:ey1, ex0:ex1]),
            ex0,
            ey0,
            width,
            height,
            min_target_side=640,
            max_scale=2.5,
            min_conf=0.16,
            clahe_boost=True,
        )
        if recovered:
            assigned[k].extend(recovered)
        elif reg.get("score", 0.0) >= 0.45:
            extra_empty_boxes.append(reg["bbox_px"])

    raw_groups: list[list[dict[str, Any]]] = []
    for k, grp in assigned.items():
        if grp:
            raw_groups.extend(refine_split_block(grp, layout_regions[k]["_kind"], horiz_rules, med_h))

    if uncovered:
        for u_grp in cluster_uncovered_lines(uncovered, med_h=med_h):
            raw_groups.extend(refine_split_block(u_grp, "text", horiz_rules, med_h))

    return finalize_blocks_from_groups(raw_groups, med_h, width, height, extra_empty_boxes)


def rectify_record_in_place(rec: dict[str, Any]) -> dict[str, Any]:
    """Re-clusters & cleans an existing JSON record using its stored OCR lines (~5ms/image)."""
    width = max(1, int(rec.get("width", 1)))
    height = max(1, int(rec.get("height", 1)))
    existing_blocks = rec.get("blocks", [])

    raw_groups: list[list[dict[str, Any]]] = []
    all_lines: list[dict[str, Any]] = []
    for b in existing_blocks:
        lns = b.get("lines", [])
        if lns:
            all_lines.extend(lns)
            raw_groups.append(list(lns))

    if not all_lines:
        return rec

    heights = [max(1, l["bbox_px"][3] - l["bbox_px"][1]) for l in all_lines]
    med_h = float(np.median(heights)) if heights else max(12.0, height * 0.02)

    refined_groups: list[list[dict[str, Any]]] = []
    for grp in raw_groups:
        refined_groups.extend(refine_split_block(grp, "text", [], med_h))

    rec["blocks"] = finalize_blocks_from_groups(refined_groups, med_h, width, height)
    rec["num_blocks"] = len(rec["blocks"])
    return rec


# ---------------------------------------------------------------------------
# 6. Visualization, Atomic Save, Dataset Summary & Runner
# ---------------------------------------------------------------------------


def draw_numbered_boxes(img: Image.Image, blocks: list[dict[str, Any]], out_path: Path) -> None:
    vis = img.copy()
    draw = ImageDraw.Draw(vis)
    w, h = vis.size
    line_w = max(2, int(min(w, h) * 0.0045))
    font_sz = max(12, int(min(w, h) * 0.025))
    try:
        font = ImageFont.truetype("arial.ttf", font_sz)
    except OSError:
        font = ImageFont.load_default()

    for idx, blk in enumerate(blocks):
        color = PALETTE[idx % len(PALETTE)]
        rot = blk.get("rotated_box_px")
        if rot and len(rot) == 4 and abs(float(blk.get("rotation_angle_deg", 0.0))) >= 1.2:
            pts = [(int(p[0]), int(p[1])) for p in rot]
            draw.polygon(pts, outline=color, width=line_w)
            anchor_x, anchor_y = pts[0]
        else:
            x0, y0, x1, y1 = blk["bbox_px"]
            draw.rectangle([x0, y0, x1, y1], outline=color, width=line_w)
            anchor_x, anchor_y = x0, y0

        tag = f"#{blk['block_id']}"
        tb = draw.textbbox((anchor_x, anchor_y), tag, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ty = max(0, anchor_y - th - 4)
        draw.rectangle([anchor_x, ty, anchor_x + tw + 6, ty + th + 4], fill=color)
        draw.text((anchor_x + 3, ty + 1), tag, fill="#ffffff", font=font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.jpg")
    vis.save(tmp, format="JPEG", quality=90)
    os.replace(tmp, out_path)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def discover_images(input_dirs: list[Path], workspace_root: Path) -> list[tuple[Path, Path]]:
    found: list[tuple[Path, Path]] = []
    for d in input_dirs:
        if not d.exists():
            logging.warning("Input folder missing, skipping: %s", d)
            continue
        for root, _, files in os.walk(d):
            for fname in sorted(files):
                p = Path(root) / fname
                if p.suffix.lower() in IMAGE_EXTS:
                    try:
                        rel = p.relative_to(workspace_root)
                    except ValueError:
                        rel = Path(d.name) / p.relative_to(d)
                    found.append((p, rel))
    return found


def process_image(
    ocr_engine: RapidOCR,
    layout_engine: RapidLayout,
    img_path: Path,
    rel_path: Path,
    out_json: Path,
    vis_out: Optional[Path],
    args: argparse.Namespace,
) -> dict[str, Any]:
    img = load_upright_image(img_path)
    width, height = img.size
    full_bgr = np.ascontiguousarray(np.array(img)[:, :, ::-1])

    ocr_lines, label_crop, dewarped_crop, quad_a, x_mid = run_rapidocr_two_stage(
        ocr_engine, full_bgr, min_conf=args.min_ocr_conf
    )
    med_h = (
        float(np.median([max(1, l["bbox_px"][3] - l["bbox_px"][1]) for l in ocr_lines]))
        if ocr_lines
        else max(12.0, height * 0.02)
    )

    cx0, cy0, cx1, cy1 = label_crop
    cv_tables, horiz_rules = detect_cv_structures(
        np.ascontiguousarray(full_bgr[cy0:cy1, cx0:cx1]), cx0, cy0, width, height
    )

    raw_regions = run_rapidlayout_zoomed(
        layout_engine,
        dewarped_crop,
        label_crop,
        quad_a=quad_a,
        x_mid=x_mid,
        orig_w=width,
        orig_h=height,
        min_score=args.min_layout_conf,
    )
    layout_regions = clean_and_pair_layout_regions(raw_regions, cv_tables, med_h=med_h)
    blocks_out = snap_ocr_to_blocks(
        ocr_engine, full_bgr, ocr_lines, layout_regions, horiz_rules, width=width, height=height
    )

    record = {
        "image_file": rel_path.as_posix(),
        "width": width,
        "height": height,
        "dewarped": bool(quad_a != 0.0),
        "cv_tables_detected": len(cv_tables),
        "num_blocks": len(blocks_out),
        "blocks": blocks_out,
    }

    atomic_write_json(out_json, record)
    if vis_out is not None:
        draw_numbered_boxes(img, blocks_out, vis_out)
    return record


def write_dataset_summary(json_root: Path, log_root: Path) -> None:
    total_imgs = 0
    total_blocks = 0
    zero_block_imgs = 0
    dewarped_imgs = 0
    review_items: list[dict[str, Any]] = []

    for root, _, files in os.walk(json_root):
        for fn in sorted(files):
            if not fn.endswith(".json"):
                continue
            jp = Path(root) / fn
            try:
                with open(jp, "r", encoding="utf-8") as f:
                    rec = json.load(f)
            except Exception:
                continue

            total_imgs += 1
            if rec.get("dewarped"):
                dewarped_imgs += 1
            nb = int(rec.get("num_blocks", 0))
            total_blocks += nb
            blocks = rec.get("blocks", [])

            reasons = []
            if nb == 0:
                zero_block_imgs += 1
                reasons.append("zero_blocks_detected")
            else:
                confs = [
                    float(l.get("confidence", 1.0))
                    for b in blocks
                    for l in b.get("lines", [])
                ]
                avg_conf = float(np.mean(confs)) if confs else 1.0
                if avg_conf < 0.65:
                    reasons.append(f"low_avg_ocr_conf={avg_conf:.2f}")

                max_lines_in_one = max(len(b.get("lines", [])) for b in blocks)
                if nb == 1 and max_lines_in_one >= 12:
                    reasons.append(f"single_large_block_lines={max_lines_in_one}")

            if reasons:
                review_items.append(
                    {
                        "image_file": rec.get("image_file"),
                        "num_blocks": nb,
                        "reasons": reasons,
                    }
                )

    review_path = log_root / "review_queue.jsonl"
    with open(review_path, "w", encoding="utf-8") as rf:
        for item in review_items:
            rf.write(json.dumps(item, ensure_ascii=False) + "\n")

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_annotated_images": total_imgs,
        "total_blocks_extracted": total_blocks,
        "avg_blocks_per_image": round(total_blocks / max(1, total_imgs), 2),
        "dewarped_images_count": dewarped_imgs,
        "zero_block_images": zero_block_imgs,
        "flagged_for_review_count": len(review_items),
        "review_queue_file": str(review_path),
    }
    atomic_write_json(log_root / "dataset_summary.json", summary)
    logging.info("Dataset Summary: %s", summary)


def run_rectify_existing(workspace_root: Path, json_root: Path, vis_root: Optional[Path], log_root: Path, only: Optional[str]) -> None:
    """Fast (~5-10s) post-rectification of already-generated JSONs in final_blocks_json/."""
    count = 0
    for root, _, files in os.walk(json_root):
        for fn in sorted(files):
            if not fn.endswith(".json"):
                continue
            jp = Path(root) / fn
            if only and only.lower() not in jp.as_posix().lower():
                continue
            with open(jp, "r", encoding="utf-8") as f:
                rec = json.load(f)
            if rec.get("manually_verified"):
                continue
            rec = rectify_record_in_place(rec)
            atomic_write_json(jp, rec)
            if vis_root is not None and rec.get("image_file"):
                img_p = (workspace_root / rec["image_file"]).resolve()
                if img_p.exists():
                    out_vis = (vis_root / rec["image_file"]).with_name(f"{Path(rec['image_file']).stem}_blocks.jpg")
                    draw_numbered_boxes(load_upright_image(img_p), rec["blocks"], out_vis)
            count += 1
    write_dataset_summary(json_root, log_root)
    logging.info("Rectified %d existing JSON records.", count)


def main() -> None:
    parser = argparse.ArgumentParser(description="Complete Offline Product Back-Label Block Pipeline (v3)")
    parser.add_argument("--inputs", nargs="+", default=["01", "02", "03"])
    parser.add_argument("--json-dir", default="final_blocks_json")
    parser.add_argument("--vis-dir", default="final_blocks_images")
    parser.add_argument("--no-vis", action="store_true")
    parser.add_argument("--log-dir", default="pipeline_logs")
    parser.add_argument("--layout-model", default=None)
    parser.add_argument("--min-ocr-conf", type=float, default=0.28)
    parser.add_argument("--min-layout-conf", type=float, default=0.25)
    parser.add_argument("--only", default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--rectify-only", action="store_true", help="Fast-rectify existing JSONs without re-running OCR")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--poll-seconds", type=int, default=20)
    args = parser.parse_args()

    workspace_root = Path.cwd().resolve()
    json_root = Path(args.json_dir).resolve()
    vis_root = None if args.no_vis else Path(args.vis_dir).resolve()
    log_root = Path(args.log_dir).resolve()
    log_root.mkdir(parents=True, exist_ok=True)
    failed_log = log_root / "complete_pipeline_failed.jsonl"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(log_root / "complete_pipeline.log", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )

    if args.rectify_only:
        run_rectify_existing(workspace_root, json_root, vis_root, log_root, args.only)
        return

    logging.info("Initializing OpenCV + RapidOCR + RapidLayout (v3)...")
    ocr_engine = build_ocr_engine()
    layout_engine, model_used = build_layout_engine(args.layout_model)
    logging.info("Layout model active: %s", model_used)

    def run_once() -> int:
        input_dirs = [Path(x).resolve() for x in args.inputs]
        items = discover_images(input_dirs, workspace_root)
        if args.only:
            items = [(p, r) for p, r in items if args.only.lower() in r.as_posix().lower()]

        all_pending = []
        for img_path, rel_path in items:
            out_json = (json_root / rel_path).with_suffix(".json")
            if args.force or not out_json.exists():
                out_vis = (
                    (vis_root / rel_path).with_name(f"{rel_path.stem}_blocks.jpg")
                    if vis_root is not None
                    else None
                )
                all_pending.append((img_path, rel_path, out_json, out_vis))

        already_done = len(items) - len(all_pending)
        pending = all_pending[: args.limit] if args.limit > 0 else all_pending
        if not pending:
            logging.info("All %d images already processed.", len(items))
            write_dataset_summary(json_root, log_root)
            return 0

        logging.info("Total=%d | Done=%d | Running=%d", len(items), already_done, len(pending))
        ok = 0
        for idx, (img_path, rel_path, out_json, out_vis) in enumerate(pending, start=1):
            t0 = time.perf_counter()
            try:
                rec = process_image(ocr_engine, layout_engine, img_path, rel_path, out_json, out_vis, args)
                ok += 1
                logging.info(
                    "[%d/%d] DONE (%.2fs) | blocks=%d | dewarp=%s | tables=%d | %s",
                    idx,
                    len(pending),
                    time.perf_counter() - t0,
                    rec["num_blocks"],
                    rec["dewarped"],
                    rec["cv_tables_detected"],
                    rel_path,
                )
            except Exception as e:
                logging.error("[%d/%d] FAILED %s | %s", idx, len(pending), rel_path, e)
                with open(failed_log, "a", encoding="utf-8") as ff:
                    ff.write(
                        json.dumps(
                            {
                                "time": datetime.now(timezone.utc).isoformat(),
                                "image": str(rel_path),
                                "error": str(e),
                            }
                        )
                        + "\n"
                    )
        write_dataset_summary(json_root, log_root)
        return ok

    if not args.watch:
        run_once()
    else:
        while True:
            try:
                run_once()
            except Exception as e:
                logging.exception("Watch loop error: %s", e)
            time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()