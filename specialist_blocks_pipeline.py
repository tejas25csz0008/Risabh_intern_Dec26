"""
specialist_blocks_pipeline.py — 5-Specialist Product Label Block Annotator
==========================================================================
100% Native Python (PyTorch + HuggingFace Transformers + OpenCV).
Zero Qwen | Zero Ollama | Zero llama-server | Zero Cloud API | Zero Class Names in Output.

Specialists:
  1. OpenCV Structural Panelizer (2-bottle splits, watermark peel, banners, vertical/horizontal dividers)
  2. Existing RapidOCR lines (final_blocks_json/ — old flawed boxes discarded)
  3. microsoft/table-transformer-detection (PubTables-1M, revision="no_timm")
  4. IBM Docling Dual Layout Ensemble:
       - docling-project/docling-layout-heron-101  (RT-DETRv2 ResNet-101)
       - docling-project/docling-layout-egret-xlarge (D-FINE)
  5. MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7 (FP32, 100 languages)

Runs in 2 sequential GPU-safe phases (Vision Phase -> NLI Phase) so peak VRAM stays
under ~1.2 GB on a 4 GB RTX 2050.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from transformers import (
    AutoImageProcessor,
    AutoModelForObjectDetection,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    TableTransformerForObjectDetection,
)

PALETTE = [
    "#e6194b", "#1f77b4", "#ff7f0e", "#911eb4", "#008080",
    "#d62728", "#8c564b", "#e377c2", "#17becf", "#2ca02c",
    "#000075", "#f032e6", "#800000", "#808000", "#3cb44b",
]

NLI_ROLES = [
    "list of ingredients, composition, or active ingredients",
    "dosage, directions for use, preparation, or who the product is suitable for",
    "safety warning, caution, side effects, or allergy advice",
    "storage instructions or how to store the product",
    "manufacturer, importer, packer, distributor, or company postal address",
    "website URL, email, phone number, or customer care contact",
    "product name, brand slogan, marketing claim, or charity note",
]

TABLE_ANCHOR_RE = re.compile(
    r"(?:nutritional?\s*(?:facts?|information|value|profile)|supplement\s+facts|"
    r"nährwert\w*|typical\s+values?|product\s+information|amount\s+per\s+(?:serving|100\s*[gml])|"
    r"serving\s+size\s*[:\-]|per\s+serving|pro\s+portion)",
    re.I,
)

TABLE_STOP_RE = re.compile(
    r"^\s*(?:"
    r"(?:active\s+|other\s+|inactive\s+|key\s+)?ingredients?\s*[:\-]?|"
    r"zutaten\s*[:\-]?|inhaltsstoffe\s*[:\-]?|ingrédients?\s*[:\-]?|composition\s*[:\-]?|"
    r"allergen(?:\s+(?:info|information|advice|warning))?\s*[:\-]?|allergy\s+advice\s*[:\-]?|"
    r"dosage\s*[:\-]|verzehrempfehlung\s*[:\-]?|directions?\s*(?:for\s+use)?\s*[:\-]?|"
    r"how\s+to\s+(?:use|prepare|cook|take)\s*[:\-]?|storage(?:\s+instructions?)?\s*[:\-]?|"
    r"warnings?\s*[:\-]?|caution\s*[:\-]?|safety\s*[:\-]?|wichtige\s+hinweise\s*[:\-]?|hinweise\s*[:\-]?|"
    r"suitable\s+for\s*[:\-]|free\s+from\b|proud\s+to\s+support\b|"
    r"(?:manufactured|mfg\.?|marketed|packed|imported|distributed|dist\.?|sold)(?:\s+exclusively)?\s+by\b|"
    r"dist\.?\s*(?:&|and)\s*sold(?:\s+exclusively)?\s+by\b|hergestellt\s+f[üu]r\b|vertrieb\b|"
    r"(?:consumer|customer)\s+care\s*[:\-]?|www\."
    r")",
    re.I,
)

TABLE_FOOTNOTE_RE = re.compile(
    r"(?:^[\*†‡]|reference\s+intake|referenzmenge|daily\s+value\s+not|nrv\s*=|rda\b|%?\s*ri\*?\s*=|"
    r"not\s+established|2[,.]?000\s*kcal|kj\s*/\s*2[,.]?000)",
    re.I,
)

TABLE_VAL_RE = re.compile(
    r"^(?:[<>~±]?\s*\d+(?:[.,]\d+)?\s*(?:%|kcal|kj|mg|mcg|µg|ug|g|gm|ml|l|iu|cfu|billion|million|v|w|hz|mah)?\s*\*?|"
    r"[\(\[]?\d+(?:[.,]\d+)?\s*(?:mg|mcg|µg|ug|g|%|iu)[\)\]]?\s*\*?|"
    r"per\s+(?:serving|serve|100\s*[gml]|cap|tab)|amount|daily\s+value|%?\s*dv\*?|%?\s*rda\*?|%?\s*nrv\*?|%?\s*ri\*?|"
    r"trace|nil|n/?a|—|-|\*+|†+)$",
    re.I,
)

PROTECTED_TEXT_RE = re.compile(
    r"(?:m\.?r\.?p|rs\.?|₹|\binr\b|\$|£|€|batch|lot|mfg|pkd|exp|best\s+before|net\s*(?:wt|vol|qty)|"
    r"fssai|lic\.?|www\.|https?://|@|\b\d{3,}\b|\b\d+(?:[.,]\d+)?\s*(?:mg|mcg|µg|ug|g|ml|kg|kcal|kj|iu|%)\b)",
    re.I,
)

ADDRESS_SUBKEY_RE = re.compile(
    r"^(?:plot|door|flat|house|floor|room|wing|block|sector|phase|stage|street|road|lane|"
    r"village|post|dist|district|taluk|pin|pincode|zip|adults|children|email|tel|ph|phone|fax|note)\b",
    re.I,
)


def clamp(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, v))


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


def lab_delta_e(c1: np.ndarray, c2: np.ndarray) -> float:
    return float(np.linalg.norm(c1.astype(np.float32) - c2.astype(np.float32)))


def is_vertical(ln: dict[str, Any]) -> bool:
    b = ln["bbox_px"]
    return (b[3] - b[1]) > max(1, b[2] - b[0]) * 1.85 and len(ln["text"].strip()) >= 4


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def load_upright_image(img_path: Path) -> Image.Image:
    with Image.open(img_path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def compute_oriented_box(
    lines: list[dict[str, Any]], fallback_bbox: list[int], width: int, height: int
) -> tuple[list[list[int]], float]:
    x0, y0, x1, y1 = fallback_bbox
    axis_quad = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    if not lines:
        return axis_quad, 0.0
    pts = [[float(p[0]), float(p[1])] for ln in lines for p in ln.get("polygon_px", [])]
    if len(pts) < 4:
        return axis_quad, 0.0
    rect = cv2.minAreaRect(np.array(pts, dtype=np.float32))
    if rect[1][0] < 3.0 or rect[1][1] < 3.0:
        return axis_quad, 0.0
    bp = cv2.boxPoints(rect)
    bp[:, 0] = np.clip(bp[:, 0], 0, width)
    bp[:, 1] = np.clip(bp[:, 1], 0, height)
    s = bp.sum(axis=1)
    d = np.diff(bp, axis=1).reshape(-1)
    ordered = [bp[int(np.argmin(s))], bp[int(np.argmin(d))], bp[int(np.argmax(s))], bp[int(np.argmax(d))]]
    quad = [[int(round(float(p[0]))), int(round(float(p[1])))] for p in ordered]
    dx, dy = float(quad[1][0] - quad[0][0]), float(quad[1][1] - quad[0][1])
    ang = round(math.degrees(math.atan2(dy, dx)), 2) if abs(dx) > 1e-3 else 0.0
    if abs(ang) < 1.2:
        return axis_quad, 0.0
    return quad, ang


def collect_source_jsons(src_dir: Path) -> list[tuple[str, Path]]:
    found: list[tuple[str, Path]] = []
    for root, _, files in os.walk(src_dir):
        for fn in sorted(files):
            if not fn.endswith(".json"):
                continue
            jp = Path(root) / fn
            try:
                with open(jp, "r", encoding="utf-8") as f:
                    rec = json.load(f)
                rel = rec.get("image_file") or jp.relative_to(src_dir).with_suffix(".jpg").as_posix()
                found.append((rel, jp))
            except Exception:
                continue
    return sorted(found, key=lambda x: x[0])


def extract_dedup_lines(rec: dict[str, Any]) -> list[dict[str, Any]]:
    w = max(1, int(rec.get("width", 1)))
    h = max(1, int(rec.get("height", 1)))
    raw: list[dict[str, Any]] = []
    for blk in rec.get("blocks", []):
        for ln in blk.get("lines", []):
            txt = str(ln.get("text", "")).strip()
            if not txt or "bbox_px" not in ln:
                continue
            bx0, by0, bx1, by1 = [int(round(v)) for v in ln["bbox_px"]]
            bx0, bx1 = clamp(min(bx0, bx1), 0, w), clamp(max(bx0, bx1), 0, w)
            by0, by1 = clamp(min(by0, by1), 0, h), clamp(max(by0, by1), 0, h)
            poly = ln.get("polygon_px") or [[bx0, by0], [bx1, by0], [bx1, by1], [bx0, by1]]
            raw.append(
                {
                    "text": txt,
                    "confidence": round(float(ln.get("confidence", 0.9)), 4),
                    "bbox_px": [bx0, by0, bx1, by1],
                    "bbox_1000": [
                        clamp(int(round(bx0 * 1000.0 / w)), 0, 1000),
                        clamp(int(round(by0 * 1000.0 / h)), 0, 1000),
                        clamp(int(round(bx1 * 1000.0 / w)), 0, 1000),
                        clamp(int(round(by1 * 1000.0 / h)), 0, 1000),
                    ],
                    "polygon_px": poly,
                }
            )
    raw.sort(key=lambda l: (l["confidence"], len(l["text"])), reverse=True)
    kept: list[dict[str, Any]] = []
    for ln in raw:
        if not any(box_iou(ln["bbox_px"], u["bbox_px"]) > 0.70 for u in kept):
            kept.append(ln)
    return kept


def group_into_visual_rows(lines: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    if not lines:
        return []
    med_h = float(np.median([max(1, l["bbox_px"][3] - l["bbox_px"][1]) for l in lines]))
    sorted_l = sorted(lines, key=lambda l: (0.5 * (l["bbox_px"][1] + l["bbox_px"][3]), l["bbox_px"][0]))
    rows: list[list[dict[str, Any]]] = []
    for ln in sorted_l:
        ly0, ly1 = ln["bbox_px"][1], ln["bbox_px"][3]
        lh = max(1, ly1 - ly0)
        lcy = 0.5 * (ly0 + ly1)
        if rows:
            prev = rows[-1]
            py0 = min(p["bbox_px"][1] for p in prev)
            py1 = max(p["bbox_px"][3] for p in prev)
            pcy = 0.5 * (py0 + py1)
            ov = min(ly1, py1) - max(ly0, py0)
            if ov > 0.42 * min(lh, max(1, py1 - py0)) or abs(lcy - pcy) <= med_h * 0.38:
                prev.append(ln)
                continue
        rows.append([ln])
    for r in rows:
        r.sort(key=lambda l: l["bbox_px"][0])
    return rows


def attach_pixel_features(full_bgr: np.ndarray, lines: list[dict[str, Any]]) -> None:
    h, w = full_bgr.shape[:2]
    lab = cv2.cvtColor(full_bgr, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(full_bgr, cv2.COLOR_BGR2HSV)
    for ln in lines:
        x0, y0, x1, y1 = ln["bbox_px"]
        bw, bh = max(1, x1 - x0), max(1, y1 - y0)
        pad = max(3, min(8, int(bh * 0.30)))
        hx0, hy0 = clamp(x0 - pad, 0, w), clamp(y0 - pad, 0, h)
        hx1, hy1 = clamp(x1 + pad, 0, w), clamp(y1 + pad, 0, h)
        inner_lab = lab[y0:y1, x0:x1]
        halo_lab = lab[hy0:hy1, hx0:hx1]
        mask = np.ones(halo_lab.shape[:2], dtype=bool)
        mask[y0 - hy0 : y1 - hy0, x0 - hx0 : x1 - hx0] = False
        ring = halo_lab[mask]
        bg_lab = np.median(ring, axis=0) if ring.size >= 6 else np.median(inner_lab.reshape(-1, 3), axis=0)

        diff = np.linalg.norm(inner_lab.astype(np.float32) - bg_lab.astype(np.float32), axis=2)
        thr = max(14.0, float(np.percentile(diff, 78))) if diff.size else 20.0
        ink = (diff >= thr).astype(np.uint8)
        fg_px = inner_lab[ink > 0]
        fg_lab = np.median(fg_px, axis=0) if fg_px.size >= 6 else bg_lab

        prefix_bold = 1.0
        if bw >= bh * 4 and ink.shape[1] >= 20:
            p_end = max(5, int(ink.shape[1] * 0.25))
            r_start = int(ink.shape[1] * 0.35)
            prefix_bold = float(ink[:, :p_end].mean()) / max(0.02, float(ink[:, r_start:].mean()))

        mid = ink[ink.shape[0] // 2, :] if ink.shape[0] > 0 else np.zeros(1)
        xings = int(np.sum(np.abs(np.diff(mid.astype(np.int8)))))
        ln["_feat"] = {
            "bg_lab": bg_lab.astype(np.float32),
            "fg_lab": fg_lab.astype(np.float32),
            "prefix_bold": prefix_bold,
            "sat": float(np.mean(hsv[y0:y1, x0:x1, 1])) if inner_lab.size else 0.0,
            "xings": xings,
            "h": float(bh),
        }


def detect_cv_dividers(full_bgr: np.ndarray, roi: tuple[int, int, int, int]) -> tuple[list[tuple[int, int, int]], list[tuple[int, int, int]]]:
    oh, ow = full_bgr.shape[:2]
    cx0, cy0, cx1, cy1 = roi
    crop = np.ascontiguousarray(full_bgr[cy0:cy1, cx0:cx1])
    ch, cw = crop.shape[:2]
    if cw < 50 or ch < 50:
        return [], []

    l_ch = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)[:, :, 0]
    blur = cv2.GaussianBlur(l_ch, (3, 3), 0)
    bw = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 9)

    h_mask = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(24, int(cw * 0.18)), 1)))
    v_mask = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(36, int(ch * 0.20)))))

    sy = np.abs(cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3))
    _, sy_bw = cv2.threshold(np.clip(sy, 0, 255).astype(np.uint8), 32, 255, cv2.THRESH_BINARY)
    soft_h = cv2.morphologyEx(sy_bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(28, int(cw * 0.22)), 1)))
    h_all = cv2.bitwise_or(h_mask, soft_h)

    horiz_rules: list[tuple[int, int, int]] = []
    nh, _, sh, _ = cv2.connectedComponentsWithStats(h_all)
    for i in range(1, nh):
        x, y, w, h, _ = sh[i]
        if w >= max(30, int(cw * 0.18)) and h <= max(10, int(ch * 0.03)):
            horiz_rules.append((clamp(y + h // 2 + cy0, 0, oh), clamp(x + cx0, 0, ow), clamp(x + w + cx0, 0, ow)))

    vert_rules: list[tuple[int, int, int]] = []
    nv, _, sv, _ = cv2.connectedComponentsWithStats(v_mask)
    for i in range(1, nv):
        x, y, w, h, _ = sv[i]
        if h >= max(45, int(ch * 0.24)) and w <= max(10, int(cw * 0.03)):
            vert_rules.append((clamp(x + w // 2 + cx0, 0, ow), clamp(y + cy0, 0, oh), clamp(y + h + cy0, 0, oh)))

    return horiz_rules, vert_rules


def is_table_value_column(left_lines: list[dict[str, Any]], right_lines: list[dict[str, Any]]) -> bool:
    if not left_lines or not right_lines:
        return False
    r_rows = group_into_visual_rows(right_lines)
    avg_row_words = float(np.mean([len(" ".join(l["text"] for l in r).split()) for r in r_rows]))
    if avg_row_words >= 4.2:
        return False

    val_like, aligned = 0, 0
    for r in right_lines:
        txt = r["text"].strip()
        if len(txt.split()) <= 4 and (TABLE_VAL_RE.search(txt) or re.search(r"\d", txt)):
            val_like += 1
        ry0, ry1 = r["bbox_px"][1], r["bbox_px"][3]
        rh = max(1, ry1 - ry0)
        for l in left_lines:
            ly0, ly1 = l["bbox_px"][1], l["bbox_px"][3]
            if (min(ry1, ly1) - max(ry0, ly0)) > 0.35 * min(rh, max(1, ly1 - ly0)):
                aligned += 1
                break
    nr = len(right_lines)
    return (aligned / nr) >= 0.50 and (val_like / nr) >= 0.55


def split_panels_2d(
    lines: list[dict[str, Any]],
    horiz_rules: list[tuple[int, int, int]],
    vert_rules: list[tuple[int, int, int]],
    med_h: float,
    depth: int = 0,
) -> list[list[dict[str, Any]]]:
    if len(lines) < 4 or depth >= 5:
        return [lines]

    rx0 = min(l["bbox_px"][0] for l in lines)
    rx1 = max(l["bbox_px"][2] for l in lines)
    ry0 = min(l["bbox_px"][1] for l in lines)
    ry1 = max(l["bbox_px"][3] for l in lines)
    rw, rh = max(1, rx1 - rx0), max(1, ry1 - ry0)

    # 1. Horizontal banner/card color split
    rows = group_into_visual_rows(lines)
    if len(rows) >= 4:
        row_bgs = [np.median(np.stack([l["_feat"]["bg_lab"] for l in r]), axis=0) for r in rows]
        for k in range(1, len(rows)):
            top_l = [l for r in rows[:k] for l in r]
            bot_l = [l for r in rows[k:] for l in r]
            if len(top_l) < 1 or len(bot_l) < 3:
                continue
            top_y1 = max(l["bbox_px"][3] for l in top_l)
            bot_y0 = min(l["bbox_px"][1] for l in bot_l)
            if bot_y0 < top_y1 - 2:
                continue
            bg_jump = lab_delta_e(row_bgs[k - 1], row_bgs[k])
            if bg_jump >= 24.0 and (bot_y0 - top_y1) >= max(4.0, med_h * 0.45):
                if k <= 4 or (len(rows) - k) <= 4:
                    return (
                        split_panels_2d(top_l, horiz_rules, vert_rules, med_h, depth + 1)
                        + split_panels_2d(bot_l, horiz_rules, vert_rules, med_h, depth + 1)
                    )

    # 2. Printed vertical divider line
    if rw >= med_h * 8:
        v_cands = []
        for vx, vy0, vy1 in vert_rules:
            if rx0 + rw * 0.18 <= vx <= rx0 + rw * 0.82:
                v_ov = min(ry1, vy1) - max(ry0, vy0)
                if v_ov >= rh * 0.45:
                    v_cands.append((v_ov, vx))
        v_cands.sort(reverse=True)
        for _, cut_x in v_cands:
            left = [l for l in lines if 0.5 * (l["bbox_px"][0] + l["bbox_px"][2]) < cut_x]
            right = [l for l in lines if 0.5 * (l["bbox_px"][0] + l["bbox_px"][2]) >= cut_x]
            crossers = sum(1 for l in lines if l["bbox_px"][0] + 4 < cut_x < l["bbox_px"][2] - 4)
            if crossers <= 1 and len(left) >= 2 and len(right) >= 2 and not is_table_value_column(left, right):
                return (
                    split_panels_2d(left, horiz_rules, vert_rules, med_h, depth + 1)
                    + split_panels_2d(right, horiz_rules, vert_rules, med_h, depth + 1)
                )

    # 3. Vertical gutter OR 2-bottle gutter with 1-3 straddling watermark lines
    if rw >= med_h * 8:
        cov = np.zeros(rw + 1, dtype=np.int32)
        spans = []
        for l in lines:
            pad = min(3, max(1, int(max(1, l["bbox_px"][3] - l["bbox_px"][1]) * 0.14)))
            ex0, ex1 = l["bbox_px"][0] + pad, l["bbox_px"][2] - pad
            spans.append((ex0, ex1))
            sx0, sx1 = max(0, ex0 - rx0), min(rw, ex1 - rx0)
            if sx1 > sx0:
                cov[sx0:sx1] += 1

        lo_x, hi_x = int(rw * 0.16), int(rw * 0.84)
        min_g = max(4, int(med_h * 0.35))
        if hi_x > lo_x:
            cands, rs = [], None
            for x in range(lo_x, hi_x):
                if cov[x] == 0:
                    if rs is None:
                        rs = x
                elif rs is not None:
                    if x - rs >= min_g:
                        cands.append((x - rs, rx0 + (rs + x) // 2))
                    rs = None
            if rs is not None and hi_x - rs >= min_g:
                cands.append((hi_x - rs, rx0 + (rs + hi_x) // 2))
            cands.sort(reverse=True)
            for _, cut_x in cands:
                left = [l for l in lines if 0.5 * (l["bbox_px"][0] + l["bbox_px"][2]) < cut_x]
                right = [l for l in lines if 0.5 * (l["bbox_px"][0] + l["bbox_px"][2]) >= cut_x]
                if len(left) >= 2 and len(right) >= 2 and not is_table_value_column(left, right):
                    return (
                        split_panels_2d(left, horiz_rules, vert_rules, med_h, depth + 1)
                        + split_panels_2d(right, horiz_rules, vert_rules, med_h, depth + 1)
                    )

            min_cov = int(cov[lo_x:hi_x].min())
            if len(lines) >= 6 and 1 <= min_cov <= 3:
                peel_cands, rs = [], None
                for x in range(lo_x, hi_x):
                    if cov[x] <= min_cov:
                        if rs is None:
                            rs = x
                    elif rs is not None:
                        if x - rs >= min_g:
                            peel_cands.append((x - rs, rx0 + (rs + x) // 2))
                        rs = None
                if rs is not None and hi_x - rs >= min_g:
                    peel_cands.append((hi_x - rs, rx0 + (rs + hi_x) // 2))
                peel_cands.sort(reverse=True)
                for _, cut_x in peel_cands:
                    strad = [l for l, (ex0, ex1) in zip(lines, spans) if ex0 < cut_x < ex1]
                    rest = [l for l, (ex0, ex1) in zip(lines, spans) if not (ex0 < cut_x < ex1)]
                    if not (1 <= len(strad) <= 3):
                        continue
                    near_top = all(l["bbox_px"][3] <= ry0 + rh * 0.36 for l in strad)
                    near_bot = all(l["bbox_px"][1] >= ry0 + rh * 0.68 for l in strad)
                    if not (near_top or near_bot):
                        continue
                    left = [l for l in rest if 0.5 * (l["bbox_px"][0] + l["bbox_px"][2]) < cut_x]
                    right = [l for l in rest if 0.5 * (l["bbox_px"][0] + l["bbox_px"][2]) >= cut_x]
                    if len(left) >= 3 and len(right) >= 3 and not is_table_value_column(left, right):
                        return (
                            [strad]
                            + split_panels_2d(left, horiz_rules, vert_rules, med_h, depth + 1)
                            + split_panels_2d(right, horiz_rules, vert_rules, med_h, depth + 1)
                        )

    return [lines]


class VisionSpecialistSuite:
    def __init__(self, device: torch.device):
        self.device = device
        self.detectors: list[tuple[str, Any, Any]] = []

        try:
            logging.info("Loading Specialist 3: microsoft/table-transformer-detection (no_timm)...")
            proc = AutoImageProcessor.from_pretrained("microsoft/table-transformer-detection", revision="no_timm")
            mdl = TableTransformerForObjectDetection.from_pretrained("microsoft/table-transformer-detection", revision="no_timm")
            mdl.to(self.device).eval()
            self.detectors.append(("tatr", proc, mdl))
        except Exception as e:
            logging.warning("Table-Transformer unavailable: %s", e)

        try:
            logging.info("Loading Specialist 4A: docling-project/docling-layout-heron-101...")
            proc = AutoImageProcessor.from_pretrained("docling-project/docling-layout-heron-101")
            mdl = AutoModelForObjectDetection.from_pretrained("docling-project/docling-layout-heron-101")
            mdl.to(self.device).eval()
            self.detectors.append(("heron", proc, mdl))
        except Exception as e:
            logging.warning("Docling Heron-101 unavailable: %s", e)

        try:
            logging.info("Loading Specialist 4B: docling-project/docling-layout-egret-xlarge...")
            proc = AutoImageProcessor.from_pretrained("docling-project/docling-layout-egret-xlarge")
            mdl = AutoModelForObjectDetection.from_pretrained("docling-project/docling-layout-egret-xlarge")
            mdl.to(self.device).eval()
            self.detectors.append(("egret", proc, mdl))
        except Exception as e:
            logging.warning("Docling Egret-XLarge unavailable: %s", e)

        logging.info("Active Vision Specialists: %s on %s", [n for n, _, _ in self.detectors], self.device)

    @torch.inference_mode()
    def predict_crop(
        self, img: Image.Image, crop_box: tuple[int, int, int, int]
    ) -> dict[str, list[dict[str, Any]]]:
        cx0, cy0, cx1, cy1 = crop_box
        crop = img.crop((cx0, cy0, cx1, cy1))
        cw, ch = crop.size
        ow, oh = img.size
        if cw < 24 or ch < 24:
            return {}

        out: dict[str, list[dict[str, Any]]] = {}
        for name, proc, mdl in self.detectors:
            try:
                inputs = proc(images=crop, return_tensors="pt").to(self.device)
                outputs = mdl(**inputs)
                thresh = 0.55 if name == "tatr" else 0.30
                res = proc.post_process_object_detection(
                    outputs, target_sizes=torch.tensor([[ch, cw]], device=self.device), threshold=thresh
                )[0]
                id2label = getattr(mdl.config, "id2label", {})
                dets = []
                for sc, lid, bx in zip(res["scores"].tolist(), res["labels"].tolist(), res["boxes"].tolist()):
                    x0 = clamp(int(round(bx[0])) + cx0, 0, ow)
                    y0 = clamp(int(round(bx[1])) + cy0, 0, oh)
                    x1 = clamp(int(round(bx[2])) + cx0, 0, ow)
                    y1 = clamp(int(round(bx[3])) + cy0, 0, oh)
                    if (x1 - x0) < 6 or (y1 - y0) < 6:
                        continue
                    lbl = str(id2label.get(int(lid), id2label.get(str(int(lid)), "text"))).lower().replace("-", "_").replace(" ", "_")
                    dets.append({"bbox_px": [x0, y0, x1, y1], "score": float(sc), "label": lbl})
                out[name] = dets
            except Exception as e:
                logging.debug("Detector %s failed on crop: %s", name, e)
                out[name] = []
        return out

    def unload(self) -> None:
        self.detectors.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class MultilingualNLISplitter:
    MODEL_ID = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"

    def __init__(self, device: torch.device):
        self.device = device
        logging.info("Loading Specialist 5: %s (FP32, 100 languages)...", self.MODEL_ID)
        self.tokenizer = AutoTokenizer.from_pretrained(self.MODEL_ID)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.MODEL_ID, dtype=torch.float32)
        self.model.to(self.device).eval()

        l2i = {k.lower(): int(v) for k, v in self.model.config.label2id.items()}
        self.ent_idx = l2i.get("entailment", 0)
        self.con_idx = l2i.get("contradiction", 2)
        self.hypotheses = [f"This product label text is {r}." for r in NLI_ROLES]
        self._cache: dict[str, tuple[int, float]] = {}

    @torch.inference_mode()
    def classify_snippets(self, texts: list[str], batch_size: int = 28) -> list[tuple[int, float]]:
        uncached = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if uncached:
            premises: list[str] = []
            hyps: list[str] = []
            for t in uncached:
                for h in self.hypotheses:
                    premises.append(t)
                    hyps.append(h)

            all_probs: list[float] = []
            for start in range(0, len(premises), batch_size):
                enc = self.tokenizer(
                    premises[start : start + batch_size],
                    hyps[start : start + batch_size],
                    padding=True,
                    truncation=True,
                    max_length=192,
                    return_tensors="pt",
                ).to(self.device)
                logits = self.model(**enc).logits
                pair_logits = logits[:, [self.con_idx, self.ent_idx]]
                probs = torch.softmax(pair_logits, dim=-1)[:, 1].detach().cpu().tolist()
                all_probs.extend(probs)

            n_roles = len(self.hypotheses)
            for idx, t in enumerate(uncached):
                scores = all_probs[idx * n_roles : (idx + 1) * n_roles]
                best_r = int(np.argmax(scores))
                self._cache[t] = (best_r, float(scores[best_r]))

        return [self._cache[t] for t in texts]

    def unload(self) -> None:
        del self.model
        del self.tokenizer
        self._cache.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def prune_noise_with_pictures(
    lines: list[dict[str, Any]],
    picture_boxes: list[list[int]],
    width: int,
) -> tuple[list[dict[str, Any]], int]:
    if len(lines) <= 2:
        return lines, 0

    confident = [l for l in lines if l["confidence"] >= 0.72 and len(l["text"]) >= 5]
    if len(confident) >= 3:
        main_bg = np.median(np.stack([l["_feat"]["bg_lab"] for l in confident]), axis=0)
        xs = [l["bbox_px"][0] for l in confident] + [l["bbox_px"][2] for l in confident]
        core_x0, core_x1 = float(np.percentile(xs, 8)), float(np.percentile(xs, 92))
        core_w = max(1.0, core_x1 - core_x0)
    else:
        main_bg = None
        core_x0, core_x1, core_w = 0.0, float(width), 0.0

    med_h = float(np.median([max(1, l["bbox_px"][3] - l["bbox_px"][1]) for l in lines]))
    header_y0 = None
    for l in lines:
        if (TABLE_ANCHOR_RE.search(l["text"]) or TABLE_STOP_RE.search(l["text"])) and l["confidence"] >= 0.55:
            if header_y0 is None or l["bbox_px"][1] < header_y0:
                header_y0 = l["bbox_px"][1]

    kept: list[dict[str, Any]] = []
    dropped = 0
    for ln in lines:
        txt = ln["text"].strip()
        alnum = re.sub(r"[^A-Za-z0-9]", "", txt)
        has_digits = any(c.isdigit() for c in alnum)
        conf = ln["confidence"]
        b = ln["bbox_px"]
        bw = b[2] - b[0]
        feat = ln["_feat"]

        if PROTECTED_TEXT_RE.search(txt) or (has_digits and len(alnum) >= 2 and conf >= 0.45):
            kept.append(ln)
            continue

        in_pic = any(box_inter(b, pb) / max(1.0, box_area(b)) >= 0.55 for pb in picture_boxes)
        if in_pic and len(alnum) <= 4 and not has_digits:
            dropped += 1
            continue
        if len(alnum) <= 3 and not has_digits and (feat["sat"] > 90 or conf < 0.80):
            dropped += 1
            continue

        if header_y0 is not None and b[3] <= header_y0 + 3:
            real_words = re.findall(r"[A-Za-z\u00C0-\u024F]{4,}", txt)
            bg_diff = lab_delta_e(feat["bg_lab"], main_bg) if main_bg is not None else 0.0
            if (conf < 0.80 and len(real_words) <= 1) or (bg_diff > 22.0 and conf < 0.72 and len(real_words) <= 1):
                dropped += 1
                continue

        if core_w >= med_h * 6 and not is_vertical(ln):
            on_flank = (b[2] <= core_x0 + 6) or (b[0] >= core_x1 - 6)
            narrow = bw < min(core_w * 0.22, med_h * 4.5)
            cut_word = bool(txt and txt[0].islower()) or len(alnum) <= 6
            if on_flank and narrow and (conf < 0.84 or cut_word):
                dropped += 1
                continue

        kept.append(ln)
    return (kept, dropped) if kept else (lines, 0)


def extract_locked_tables(
    panel_lines: list[dict[str, Any]],
    vision_dets: dict[str, list[dict[str, Any]]],
    med_h: float,
) -> tuple[list[list[dict[str, Any]]], list[dict[str, Any]]]:
    if len(panel_lines) < 3:
        return [], panel_lines

    cand_tables: list[tuple[float, list[int]]] = []
    for d in vision_dets.get("tatr", []):
        if "table" in d["label"] and d["score"] >= 0.58:
            cand_tables.append((d["score"] + 0.15, d["bbox_px"]))
    for m in ("heron", "egret"):
        for d in vision_dets.get(m, []):
            if d["label"] == "table" and d["score"] >= 0.52:
                cand_tables.append((d["score"], d["bbox_px"]))

    cand_tables.sort(key=lambda x: x[0], reverse=True)
    merged_tbl_boxes: list[list[int]] = []
    for _, tb in cand_tables:
        merged = False
        for i, ub in enumerate(merged_tbl_boxes):
            inter = box_inter(tb, ub)
            min_a = max(1.0, min(box_area(tb), box_area(ub)))
            if box_iou(tb, ub) > 0.35 or (inter / min_a) > 0.55:
                merged_tbl_boxes[i] = [min(tb[0], ub[0]), min(tb[1], ub[1]), max(tb[2], ub[2]), max(tb[3], ub[3])]
                merged = True
                break
        if not merged:
            merged_tbl_boxes.append(list(tb))

    used_ids: set[int] = set()
    locked_tables: list[list[dict[str, Any]]] = []

    for tb in merged_tbl_boxes:
        inside = []
        for ln in panel_lines:
            if id(ln) in used_ids:
                continue
            lb = ln["bbox_px"]
            cx, cy = 0.5 * (lb[0] + lb[2]), 0.5 * (lb[1] + lb[3])
            cov = box_inter(lb, tb) / max(1.0, box_area(lb))
            if cov >= 0.40 or (tb[0] - 4 <= cx <= tb[2] + 4 and tb[1] - 4 <= cy <= tb[3] + 4):
                inside.append(ln)

        if len(inside) < 3:
            continue

        rows = group_into_visual_rows(inside)
        clean_rows = []
        for r_idx, r in enumerate(rows):
            rtxt = " ".join(l["text"] for l in r).strip()
            if r_idx >= 2 and TABLE_STOP_RE.search(rtxt):
                break
            clean_rows.append(r)
        inside = [l for r in clean_rows for l in r]
        if len(inside) < 3:
            continue

        full_txt = " ".join(l["text"] for l in inside)
        num_lines = sum(1 for l in inside if re.search(r"\d", l["text"]))
        if not (TABLE_ANCHOR_RE.search(full_txt) or num_lines >= max(3, int(len(inside) * 0.35))):
            continue

        tx0 = min(l["bbox_px"][0] for l in inside)
        ty0 = min(l["bbox_px"][1] for l in inside)
        tx1 = max(l["bbox_px"][2] for l in inside)
        ty1 = max(l["bbox_px"][3] for l in inside)
        t_bg = np.median(np.stack([l["_feat"]["bg_lab"] for l in inside]), axis=0)
        inside_ids = {id(l) for l in inside}

        changed = True
        while changed:
            changed = False
            for ln in panel_lines:
                if id(ln) in used_ids or id(ln) in inside_ids:
                    continue
                lb = ln["bbox_px"]
                ltxt = ln["text"].strip()
                if TABLE_STOP_RE.search(ltxt):
                    continue
                if lab_delta_e(t_bg, ln["_feat"]["bg_lab"]) > 24.0:
                    continue

                if TABLE_ANCHOR_RE.search(ltxt) and 0 <= (ty0 - lb[3]) <= med_h * 2.0 and (min(tx1, lb[2]) - max(tx0, lb[0])) > 0:
                    inside.append(ln)
                    inside_ids.add(id(ln))
                    tx0, ty0, tx1, ty1 = min(tx0, lb[0]), min(ty0, lb[1]), max(tx1, lb[2]), max(ty1, lb[3])
                    changed = True
                    continue

                v_ov = min(ty1, lb[3]) - max(ty0, lb[1])
                if v_ov > 0 and lb[0] >= tx0 - med_h and (lb[0] - tx1) <= max(110.0, (tx1 - tx0) * 0.85):
                    if TABLE_VAL_RE.search(ltxt) or (len(ltxt.split()) <= 3 and re.search(r"\d", ltxt)):
                        inside.append(ln)
                        inside_ids.add(id(ln))
                        tx0, ty0, tx1, ty1 = min(tx0, lb[0]), min(ty0, lb[1]), max(tx1, lb[2]), max(ty1, lb[3])
                        changed = True
                        continue

                dy = lb[1] - ty1
                if -med_h * 0.4 <= dy <= med_h * 2.2 and (min(tx1, lb[2]) - max(tx0, lb[0])) >= (lb[2] - lb[0]) * 0.35:
                    if TABLE_FOOTNOTE_RE.search(ltxt):
                        inside.append(ln)
                        inside_ids.add(id(ln))
                        tx0, ty0, tx1, ty1 = min(tx0, lb[0]), min(ty0, lb[1]), max(tx1, lb[2]), max(ty1, lb[3])
                        changed = True

        for l in inside:
            used_ids.add(id(l))
        locked_tables.append([l for r in group_into_visual_rows(inside) for l in r])

    remaining = [l for l in panel_lines if id(l) not in used_ids]
    return locked_tables, remaining


def layout_same_prob(
    lines_a: list[dict[str, Any]],
    lines_b: list[dict[str, Any]],
    vision_dets: dict[str, list[dict[str, Any]]],
) -> tuple[float, int]:
    votes_same, voters = 0, 0
    for m in ("heron", "egret"):
        dets = [d for d in vision_dets.get(m, []) if d["label"] not in {"picture", "table", "page_header", "page_footer"}]
        if not dets:
            continue

        def _assign(ls: list[dict[str, Any]]) -> int:
            bx = [min(l["bbox_px"][0] for l in ls), min(l["bbox_px"][1] for l in ls), max(l["bbox_px"][2] for l in ls), max(l["bbox_px"][3] for l in ls)]
            cx, cy = 0.5 * (bx[0] + bx[2]), 0.5 * (bx[1] + bx[3])
            ba = max(1.0, box_area(bx))
            best_k, best_key = -1, (-1.0, 0.0)
            for k, d in enumerate(dets):
                db = d["bbox_px"]
                cov = box_inter(bx, db) / ba
                cin = (db[0] <= cx <= db[2]) and (db[1] <= cy <= db[3])
                if cov >= 0.35 or cin:
                    key = (round(cov + (0.2 if cin else 0.0), 2), -box_area(db))
                    if key > best_key:
                        best_key, best_k = key, k
            return best_k

        ka, kb = _assign(lines_a), _assign(lines_b)
        if ka != -1 and kb != -1:
            voters += 1
            if ka == kb:
                votes_same += 1
    return (votes_same / voters if voters else 0.5), voters


def has_horiz_rule_between(b1: list[int], b2: list[int], col_x0: int, col_x1: int, rules: list[tuple[int, int, int]]) -> bool:
    yt, yb = b1[3] - 2, b2[1] + 2
    cw = max(1, col_x1 - col_x0)
    for ry, rx0, rx1 in rules:
        if yt <= ry <= yb and (min(col_x1, rx1) - max(col_x0, rx0)) >= cw * 0.30:
            return True
    return False


def segment_prose_with_vision_and_nli(
    lines: list[dict[str, Any]],
    vision_dets: dict[str, list[dict[str, Any]]],
    horiz_rules: list[tuple[int, int, int]],
    nli: MultilingualNLISplitter,
    med_h: float,
) -> list[list[dict[str, Any]]]:
    rows = group_into_visual_rows(lines)
    if len(rows) <= 1:
        return [lines]

    row_boxes = [
        [min(l["bbox_px"][0] for l in r), min(l["bbox_px"][1] for l in r), max(l["bbox_px"][2] for l in r), max(l["bbox_px"][3] for l in r)]
        for r in rows
    ]
    row_texts = [" ".join(l["text"] for l in r).strip() for r in rows]
    row_bgs = [np.median(np.stack([l["_feat"]["bg_lab"] for l in r]), axis=0) for r in rows]
    col_x0 = min(b[0] for b in row_boxes)
    col_x1 = max(b[2] for b in row_boxes)

    gaps = [float(row_boxes[i][1] - row_boxes[i - 1][3]) for i in range(1, len(rows)) if -med_h * 0.3 <= (row_boxes[i][1] - row_boxes[i - 1][3]) <= med_h * 2.2]
    med_vgap = max(1.0, float(np.median(gaps))) if gaps else max(2.0, med_h * 0.25)

    split_flags = [False] * len(rows)
    nli_candidates: list[tuple[int, str, str]] = []

    for i in range(1, len(rows)):
        ptxt, ctxt = row_texts[i - 1], row_texts[i]
        dy = float(row_boxes[i][1] - row_boxes[i - 1][3])
        left_aligned = row_boxes[i][0] <= col_x0 + med_h * 2.6
        prev_end = ptxt[-1:] if ptxt else ""
        is_cont = (prev_end in ",-;") or (bool(ctxt) and ctxt[0].islower() and not TABLE_FOOTNOTE_RE.search(ctxt))

        bg_jump = lab_delta_e(row_bgs[i - 1], row_bgs[i]) >= 19.0
        rule_hit = has_horiz_rule_between(row_boxes[i - 1], row_boxes[i], col_x0, col_x1, horiz_rules)
        big_gap = dy > max(med_h * 1.35, med_vgap * 3.1)
        same_p, voters = layout_same_prob(rows[i - 1], rows[i], vision_dets)
        layout_split = (voters >= 1 and same_p == 0.0 and dy > med_vgap * 1.15 and not is_cont)

        if bg_jump or rule_hit or big_gap or layout_split:
            split_flags[i] = True
            continue

        if left_aligned and not is_cont and len(ctxt) >= 4:
            kv_m = re.match(r"^\s*([A-Za-z\u00C0-\u024F0-9/\-]+(?:\s+[A-Za-z\u00C0-\u024F0-9/\-]+){0,3})\s*:", ctxt)
            if kv_m and ADDRESS_SUBKEY_RE.match(kv_m.group(1)):
                continue
            prev_snip = " ".join(row_texts[max(0, i - 2) : i]).strip()
            curr_snip = " ".join(row_texts[i : min(len(rows), i + 2)]).strip()
            nli_candidates.append((i, prev_snip, curr_snip))

    if nli_candidates:
        all_snips = []
        for _, ps, cs in nli_candidates:
            all_snips.append(ps)
            all_snips.append(cs)
        preds = nli.classify_snippets(all_snips)
        for idx, (row_i, _, _) in enumerate(nli_candidates):
            r_prev, c_prev = preds[2 * idx]
            r_curr, c_curr = preds[2 * idx + 1]
            ptxt = row_texts[row_i - 1]
            ctxt = row_texts[row_i]
            bare_heading = (
                (row_i == 1 or split_flags[row_i - 1])
                and len(ptxt.split()) <= 3
                and not ptxt.endswith(".")
                and ":" not in ptxt
            )
            if bare_heading and r_prev == r_curr:
                continue

            has_bold_or_colon = (":" in ctxt[:32]) or (rows[row_i][0]["_feat"]["prefix_bold"] >= 1.18)
            explicit_section = bool(TABLE_STOP_RE.search(ctxt))

            if r_curr != r_prev and c_curr >= 0.58 and (c_prev >= 0.45 or has_bold_or_colon or explicit_section):
                split_flags[row_i] = True
            elif explicit_section and not bare_heading and c_curr >= 0.45:
                split_flags[row_i] = True

    split_indices = [0] + [i for i in range(1, len(rows)) if split_flags[i]]
    groups: list[list[dict[str, Any]]] = []
    for k, si in enumerate(split_indices):
        ei = split_indices[k + 1] if k + 1 < len(split_indices) else len(rows)
        grp = [l for r in rows[si:ei] for l in r]
        if grp:
            groups.append(grp)

    if len(groups) > 1:
        paired: list[list[dict[str, Any]]] = []
        i = 0
        while i < len(groups):
            g = groups[i]
            if i + 1 < len(groups) and len(g) == 1:
                gtxt = g[0]["text"].strip()
                nxt = groups[i + 1]
                ntxt = " ".join(l["text"] for l in nxt).strip()
                gb = g[0]["bbox_px"]
                nb = [min(l["bbox_px"][0] for l in nxt), min(l["bbox_px"][1] for l in nxt), max(l["bbox_px"][2] for l in nxt), max(l["bbox_px"][3] for l in nxt)]
                dy = nb[1] - gb[3]
                if (
                    len(gtxt.split()) <= 4
                    and not gtxt.endswith(".")
                    and ":" not in gtxt
                    and not TABLE_STOP_RE.search(ntxt)
                    and -med_h * 0.3 <= dy <= med_h * 1.15
                    and lab_delta_e(g[0]["_feat"]["bg_lab"], nxt[0]["_feat"]["bg_lab"]) < 16.0
                    and not has_horiz_rule_between(gb, nb, col_x0, col_x1, horiz_rules)
                ):
                    paired.append(g + nxt)
                    i += 2
                    continue
            paired.append(g)
            i += 1
        groups = paired

    return groups


def xy_cut_order_blocks(blocks_lines: list[list[dict[str, Any]]]) -> list[list[dict[str, Any]]]:
    if len(blocks_lines) <= 1:
        return blocks_lines
    items = [
        (
            [min(l["bbox_px"][0] for l in g), min(l["bbox_px"][1] for l in g), max(l["bbox_px"][2] for l in g), max(l["bbox_px"][3] for l in g)],
            g,
        )
        for g in blocks_lines
    ]

    def _order(sub: list[tuple[list[int], list[dict[str, Any]]]]) -> list[list[dict[str, Any]]]:
        if len(sub) <= 1:
            return [s[1] for s in sub]
        sy = sorted(sub, key=lambda x: (x[0][1], x[0][0]))
        max_y1 = sy[0][0][3]
        for k in range(1, len(sy)):
            if sy[k][0][1] > max_y1 + 5:
                return _order(sy[:k]) + _order(sy[k:])
            max_y1 = max(max_y1, sy[k][0][3])
        sx = sorted(sub, key=lambda x: (x[0][0], x[0][1]))
        max_x1 = sx[0][0][2]
        for k in range(1, len(sx)):
            if sx[k][0][0] > max_x1 + 3:
                return _order(sx[:k]) + _order(sx[k:])
            max_x1 = max(max_x1, sx[k][0][2])
        return [s[1] for s in sy]

    return _order(items)


def draw_numbered_boxes(img: Image.Image, blocks: list[dict[str, Any]]) -> Image.Image:
    vis = img.copy()
    draw = ImageDraw.Draw(vis)
    w, h = vis.size
    lw = max(2, int(min(w, h) * 0.0045))
    fsz = max(12, int(min(w, h) * 0.025))
    try:
        font = ImageFont.truetype("arial.ttf", fsz)
    except OSError:
        font = ImageFont.load_default()

    for idx, blk in enumerate(blocks):
        color = PALETTE[idx % len(PALETTE)]
        rot = blk.get("rotated_box_px")
        if rot and len(rot) == 4 and abs(float(blk.get("rotation_angle_deg", 0.0))) >= 1.2:
            pts = [(int(p[0]), int(p[1])) for p in rot]
            draw.polygon(pts, outline=color, width=lw)
            ax, ay = pts[0]
        else:
            x0, y0, x1, y1 = blk["bbox_px"]
            draw.rectangle([x0, y0, x1, y1], outline=color, width=lw)
            ax, ay = x0, y0
        tag = f"#{blk['block_id']}"
        tb = draw.textbbox((ax, ay), tag, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ty = max(0, ay - th - 4)
        draw.rectangle([ax, ty, ax + tw + 6, ty + th + 4], fill=color)
        draw.text((ax + 3, ty + 1), tag, fill="#ffffff", font=font)
    return vis


def save_compare_strip(old_vis_path: Path, new_vis: Image.Image, out_cmp: Path, old_nb: int, new_nb: int, noise_n: int) -> None:
    if not old_vis_path.exists():
        return
    with Image.open(old_vis_path) as im:
        old_im = im.convert("RGB")
    target_h = max(600, min(1080, new_vis.height))

    def _rsz(im: Image.Image) -> Image.Image:
        return im.resize((max(1, int(round(im.width * (target_h / max(1, im.height))))), target_h), Image.Resampling.LANCZOS)

    o_im, n_im = _rsz(old_im), _rsz(new_vis)
    banner_h = 34
    canvas = Image.new("RGB", (o_im.width + n_im.width + 12, target_h + banner_h), (24, 26, 30))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    draw.text((12, 7), f"OLD (blocks={old_nb})", fill=(255, 160, 140), font=font)
    draw.text((o_im.width + 24, 7), f"5-SPECIALIST (blocks={new_nb} | noise={noise_n})", fill=(134, 239, 172), font=font)
    canvas.paste(o_im, (0, banner_h))
    canvas.paste(n_im, (o_im.width + 12, banner_h))
    out_cmp.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_cmp, format="JPEG", quality=88)


def run_chunk_two_phase(
    chunk: list[tuple[str, Path, Path]],
    ws: Path,
    out_vis_root: Optional[Path],
    old_vis_root: Path,
    cmp_root: Path,
    device: torch.device,
    args: argparse.Namespace,
) -> None:
    vision = VisionSpecialistSuite(device)
    staged: list[dict[str, Any]] = []

    logging.info("=== PHASE 1/2 (Vision Specialists) on %d images ===", len(chunk))
    for i, (rel, src_jp, out_jp) in enumerate(chunk, start=1):
        t0 = time.perf_counter()
        try:
            with open(src_jp, "r", encoding="utf-8") as f:
                src_rec = json.load(f)
            img_p = (ws / rel).resolve()
            if not img_p.exists():
                continue
            img = load_upright_image(img_p)
            w, h = img.size
            full_bgr = np.ascontiguousarray(np.array(img)[:, :, ::-1])
            lines = extract_dedup_lines(src_rec)
            old_nb = int(src_rec.get("num_blocks", 0))
            if not lines:
                staged.append({"rel": rel, "img_p": img_p, "out_jp": out_jp, "w": w, "h": h, "old_nb": old_nb, "empty": True})
                continue

            attach_pixel_features(full_bgr, lines)
            med_h = float(np.median([max(1, l["bbox_px"][3] - l["bbox_px"][1]) for l in lines]))

            tx0 = min(l["bbox_px"][0] for l in lines)
            ty0 = min(l["bbox_px"][1] for l in lines)
            tx1 = max(l["bbox_px"][2] for l in lines)
            ty1 = max(l["bbox_px"][3] for l in lines)
            pad_x, pad_y = max(24, int((tx1 - tx0) * 0.08)), max(24, int((ty1 - ty0) * 0.08))
            roi = (clamp(tx0 - pad_x, 0, w), clamp(ty0 - pad_y, 0, h), clamp(tx1 + pad_x, 0, w), clamp(ty1 + pad_y, 0, h))

            horiz_rules, vert_rules = detect_cv_dividers(full_bgr, roi)
            global_dets = vision.predict_crop(img, roi)
            picture_boxes = [
                d["bbox_px"]
                for m in ("heron", "egret")
                for d in global_dets.get(m, [])
                if d["label"] == "picture" and d["score"] >= 0.45
            ]

            clean_lines, dropped = prune_noise_with_pictures(lines, picture_boxes, w)
            med_h = float(np.median([max(1, l["bbox_px"][3] - l["bbox_px"][1]) for l in clean_lines]))
            vert_lines = [l for l in clean_lines if is_vertical(l)]
            horiz_lines = [l for l in clean_lines if not is_vertical(l)]

            panels = split_panels_2d(horiz_lines, horiz_rules, vert_rules, med_h) if horiz_lines else []
            panel_payloads = []
            for p_lines in panels:
                if len(panels) > 1 and len(p_lines) >= 3:
                    px0 = min(l["bbox_px"][0] for l in p_lines)
                    py0 = min(l["bbox_px"][1] for l in p_lines)
                    px1 = max(l["bbox_px"][2] for l in p_lines)
                    py1 = max(l["bbox_px"][3] for l in p_lines)
                    p_roi = (clamp(px0 - 18, 0, w), clamp(py0 - 18, 0, h), clamp(px1 + 18, 0, w), clamp(py1 + 18, 0, h))
                    p_dets = vision.predict_crop(img, p_roi)
                else:
                    p_dets = global_dets

                locked_tables, prose_lines = extract_locked_tables(p_lines, p_dets, med_h)
                panel_payloads.append(
                    {
                        "locked_tables": locked_tables,
                        "prose_lines": prose_lines,
                        "dets": p_dets,
                    }
                )

            staged.append(
                {
                    "rel": rel,
                    "img_p": img_p,
                    "out_jp": out_jp,
                    "w": w,
                    "h": h,
                    "old_nb": old_nb,
                    "med_h": med_h,
                    "dropped": dropped,
                    "vert_lines": vert_lines,
                    "horiz_rules": horiz_rules,
                    "panels": panel_payloads,
                    "empty": False,
                }
            )
            logging.info("[Vision %d/%d] %.2fs | panels=%d | tables=%d | %s", i, len(chunk), time.perf_counter() - t0, len(panels), sum(len(p["locked_tables"]) for p in panel_payloads), rel)
        except Exception as e:
            logging.error("[Vision %d/%d] FAILED %s | %s", i, len(chunk), rel, e)

    vision.unload()

    nli = MultilingualNLISplitter(device)
    logging.info("=== PHASE 2/2 (Multilingual mDeBERTa-v3 NLI) on %d images ===", len(staged))
    for i, st in enumerate(staged, start=1):
        t0 = time.perf_counter()
        rel = st["rel"]
        try:
            w, h = st["w"], st["h"]
            if st["empty"]:
                blocks_out: list[dict[str, Any]] = []
                dropped = 0
            else:
                dropped = st["dropped"]
                med_h = st["med_h"]
                raw_groups: list[list[dict[str, Any]]] = [[v] for v in st["vert_lines"]]
                for p in st["panels"]:
                    raw_groups.extend(p["locked_tables"])
                    if p["prose_lines"]:
                        raw_groups.extend(
                            segment_prose_with_vision_and_nli(
                                p["prose_lines"], p["dets"], st["horiz_rules"], nli, med_h
                            )
                        )

                ordered_groups = xy_cut_order_blocks(raw_groups)
                blocks_out = []
                for b_idx, grp in enumerate(ordered_groups, start=1):
                    ord_lines = [l for r in group_into_visual_rows(grp) for l in r]
                    x0 = min(l["bbox_px"][0] for l in ord_lines)
                    y0 = min(l["bbox_px"][1] for l in ord_lines)
                    x1 = max(l["bbox_px"][2] for l in ord_lines)
                    y1 = max(l["bbox_px"][3] for l in ord_lines)
                    axis_box = [x0, y0, x1, y1]
                    rot_box, angle = compute_oriented_box(ord_lines, axis_box, w, h)
                    blocks_out.append(
                        {
                            "block_id": b_idx,
                            "bbox_px": axis_box,
                            "bbox_1000": [
                                clamp(int(round(x0 * 1000.0 / max(1, w))), 0, 1000),
                                clamp(int(round(y0 * 1000.0 / max(1, h))), 0, 1000),
                                clamp(int(round(x1 * 1000.0 / max(1, w))), 0, 1000),
                                clamp(int(round(y1 * 1000.0 / max(1, h))), 0, 1000),
                            ],
                            "rotated_box_px": rot_box,
                            "rotation_angle_deg": angle,
                            "content": " ".join(l["text"] for l in ord_lines),
                            "lines": [
                                {
                                    "text": l["text"],
                                    "bbox_px": l["bbox_px"],
                                    "bbox_1000": l["bbox_1000"],
                                    "polygon_px": l["polygon_px"],
                                    "confidence": l["confidence"],
                                }
                                for l in ord_lines
                            ],
                        }
                    )

            record = {
                "image_file": rel,
                "width": w,
                "height": h,
                "num_blocks": len(blocks_out),
                "noise_lines_dropped": dropped,
                "blocks": blocks_out,
            }
            atomic_write_json(st["out_jp"], record)

            if out_vis_root is not None:
                img = load_upright_image(st["img_p"])
                vis = draw_numbered_boxes(img, blocks_out)
                out_v = (out_vis_root / rel).with_name(f"{Path(rel).stem}_blocks.jpg")
                out_v.parent.mkdir(parents=True, exist_ok=True)
                tmp = out_v.with_suffix(".tmp.jpg")
                vis.save(tmp, format="JPEG", quality=90)
                os.replace(tmp, out_v)
                if args.save_compare:
                    old_v = (old_vis_root / rel).with_name(f"{Path(rel).stem}_blocks.jpg")
                    save_compare_strip(old_v, vis, (cmp_root / rel).with_name(f"{Path(rel).stem}_compare.jpg"), st["old_nb"], len(blocks_out), dropped)

            logging.info(
                "[NLI %d/%d] DONE (%.2fs) | old=%d -> new=%d | noise=%d | %s",
                i, len(staged), time.perf_counter() - t0, st["old_nb"], len(blocks_out), dropped, rel,
            )
        except Exception as e:
            logging.error("[NLI %d/%d] FAILED %s | %s", i, len(staged), rel, e)

    nli.unload()


def main() -> None:
    parser = argparse.ArgumentParser(description="5-Specialist Product Back-Label Block Pipeline")
    parser.add_argument("--src-json-dir", default="final_blocks_json")
    parser.add_argument("--out-json-dir", default="specialist_blocks_json")
    parser.add_argument("--out-vis-dir", default="specialist_blocks_images")
    parser.add_argument("--old-vis-dir", default="final_blocks_images")
    parser.add_argument("--compare-dir", default="compare_specialist")
    parser.add_argument("--save-compare", action="store_true")
    parser.add_argument("--chunk-size", type=int, default=150, help="Images per 2-phase Vision->NLI cycle")
    parser.add_argument("--only", nargs="*", default=None, help="Exact filename stems (e.g. Amazon_1 Amazon_101)")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-vis", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    ws = Path.cwd().resolve()
    src_root = Path(args.src_json_dir).resolve()
    out_json_root = Path(args.out_json_dir).resolve()
    out_vis_root = None if args.no_vis else Path(args.out_vis_dir).resolve()
    old_vis_root = Path(args.old_vis_dir).resolve()
    cmp_root = Path(args.compare_dir).resolve()
    log_dir = ws / "pipeline_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(log_dir / "specialist_pipeline.log", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )

    device = torch.device("cpu" if (args.cpu or not torch.cuda.is_available()) else "cuda")
    logging.info("Device: %s", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU")

    items = collect_source_jsons(src_root)
    if args.only:
        stems = {Path(s).stem.lower() for s in args.only}
        items = [(rel, jp) for rel, jp in items if Path(rel).stem.lower() in stems]

    pending = []
    for rel, jp in items:
        out_jp = (out_json_root / rel).with_suffix(".json")
        if args.force or not out_jp.exists():
            pending.append((rel, jp, out_jp))
    if args.limit > 0:
        pending = pending[: args.limit]

    logging.info("Total matched=%d | Pending=%d | AlreadyDone=%d", len(items), len(pending), len(items) - len(pending))
    if not pending:
        return

    t_all = time.perf_counter()
    for start in range(0, len(pending), args.chunk_size):
        chunk = pending[start : start + args.chunk_size]
        logging.info("--- Chunk %d..%d / %d ---", start + 1, start + len(chunk), len(pending))
        run_chunk_two_phase(chunk, ws, out_vis_root, old_vis_root, cmp_root, device, args)

    logging.info("All %d images finished in %.1fs.", len(pending), time.perf_counter() - t_all)


if __name__ == "__main__":
    main()
