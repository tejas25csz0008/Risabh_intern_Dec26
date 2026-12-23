"""
block_editor.py — Local Web Studio for Reviewing & Rectifying Specialist Block Annotations
==========================================================================================
Runs 100% locally at http://127.0.0.1:8765 (built-in http.server + Pillow + OpenCV + NumPy).
Wired directly to specialist_blocks_json/ & specialist_blocks_images/, while also reading
raw OCR lines from final_blocks_json/ so any mistakenly pruned line can be recovered in 1 drag.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import urllib.parse
import webbrowser
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

try:
    import cv2
except ImportError:
    cv2 = None  # type: ignore

PALETTE = [
    "#e6194b", "#1f77b4", "#ff7f0e", "#911eb4", "#008080",
    "#d62728", "#8c564b", "#e377c2", "#17becf", "#2ca02c",
    "#000075", "#f032e6", "#800000", "#808000", "#3cb44b",
]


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


def compute_oriented_box(
    lines: list[dict[str, Any]], fallback_bbox: list[int], width: int, height: int
) -> tuple[list[list[int]], float]:
    x0, y0, x1, y1 = fallback_bbox
    axis_quad = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    if cv2 is None or not lines:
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


def redraw_preview(img_path: Path, blocks: list[dict[str, Any]], vis_path: Path) -> None:
    if not img_path.exists():
        return
    with Image.open(img_path) as im:
        vis = ImageOps.exif_transpose(im).convert("RGB")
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
            ax, ay = pts[0]
        else:
            x0, y0, x1, y1 = blk["bbox_px"]
            draw.rectangle([x0, y0, x1, y1], outline=color, width=line_w)
            ax, ay = x0, y0
        tag = f"#{blk['block_id']}"
        tb = draw.textbbox((ax, ay), tag, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ty = max(0, ay - th - 4)
        draw.rectangle([ax, ty, ax + tw + 6, ty + th + 4], fill=color)
        draw.text((ax + 3, ty + 1), tag, fill="#ffffff", font=font)

    vis_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = vis_path.with_suffix(".tmp.jpg")
    vis.save(tmp, format="JPEG", quality=90)
    os.replace(tmp, vis_path)


def compute_anomaly_score(rec: dict[str, Any]) -> tuple[int, list[str]]:
    blocks = rec.get("blocks", [])
    nb = len(blocks)
    score = 0
    reasons: list[str] = []
    if nb == 0:
        return 100, ["0 blocks"]
    total_lines = sum(len(b.get("lines", [])) for b in blocks)
    if nb == 1 and total_lines >= 12:
        score += 45
        reasons.append("single large block")
    if nb >= 14:
        score += min(40, (nb - 12) * 5)
        reasons.append(f"many blocks ({nb})")
    overlaps = 0
    for i in range(nb):
        for j in range(i + 1, nb):
            if box_iou(blocks[i]["bbox_px"], blocks[j]["bbox_px"]) > 0.25:
                overlaps += 1
    if overlaps > 0:
        score += min(35, overlaps * 12)
        reasons.append(f"overlaps ({overlaps})")
    dropped = int(rec.get("noise_lines_dropped", 0))
    if dropped >= 6:
        score += 15
        reasons.append(f"dropped={dropped}")
    return score, reasons


def export_downstream_datasets(json_root: Path, export_dir: Path) -> dict[str, Any]:
    export_dir.mkdir(parents=True, exist_ok=True)
    ls_tasks: list[dict[str, Any]] = []
    dkie_rows: list[dict[str, Any]] = []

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

            rel = rec.get("image_file", "")
            w = max(1, int(rec.get("width", 1)))
            h = max(1, int(rec.get("height", 1)))
            blocks = rec.get("blocks", [])
            verified = bool(rec.get("manually_verified", False))

            results = []
            for b in blocks:
                x0, y0, x1, y1 = b["bbox_px"]
                results.append(
                    {
                        "from_name": "blocks",
                        "to_name": "image",
                        "type": "rectanglelabels",
                        "value": {
                            "x": round(x0 * 100.0 / w, 3),
                            "y": round(y0 * 100.0 / h, 3),
                            "width": round((x1 - x0) * 100.0 / w, 3),
                            "height": round((y1 - y0) * 100.0 / h, 3),
                            "rectanglelabels": ["BLOCK"],
                        },
                        "meta": {"text": [b.get("content", "")]},
                    }
                )
            ls_tasks.append(
                {
                    "data": {"image": rel, "manually_verified": verified},
                    "predictions": [{"model_version": "specialist_v1", "result": results}],
                }
            )

            for b in blocks:
                bx0, by0, bx1, by1 = b["bbox_px"]
                bw = max(1, bx1 - bx0)
                bh = max(1, by1 - by0)
                words, local_bboxes, page_bboxes = [], [], []
                for ln in b.get("lines", []):
                    lx0, ly0, lx1, ly1 = ln["bbox_px"]
                    tokens = str(ln.get("text", "")).split()
                    if not tokens:
                        continue
                    span_w = max(1, lx1 - lx0)
                    for t_idx, tok in enumerate(tokens):
                        tx0 = lx0 + int(round(span_w * (t_idx / len(tokens))))
                        tx1 = lx0 + int(round(span_w * ((t_idx + 1) / len(tokens))))
                        words.append(tok)
                        page_bboxes.append(
                            [
                                clamp(int(round(tx0 * 1000.0 / w)), 0, 1000),
                                clamp(int(round(ly0 * 1000.0 / h)), 0, 1000),
                                clamp(int(round(tx1 * 1000.0 / w)), 0, 1000),
                                clamp(int(round(ly1 * 1000.0 / h)), 0, 1000),
                            ]
                        )
                        local_bboxes.append(
                            [
                                clamp(int(round((tx0 - bx0) * 1000.0 / bw)), 0, 1000),
                                clamp(int(round((ly0 - by0) * 1000.0 / bh)), 0, 1000),
                                clamp(int(round((tx1 - bx0) * 1000.0 / bw)), 0, 1000),
                                clamp(int(round((ly1 - by0) * 1000.0 / bh)), 0, 1000),
                            ]
                        )
                if words:
                    dkie_rows.append(
                        {
                            "id": f"{Path(rel).stem}_blk{b['block_id']}",
                            "image_file": rel,
                            "block_id": b["block_id"],
                            "block_bbox_px": b["bbox_px"],
                            "block_bbox_1000": b["bbox_1000"],
                            "rotated_box_px": b.get("rotated_box_px"),
                            "manually_verified": verified,
                            "words": words,
                            "bboxes": local_bboxes,
                            "page_bboxes": page_bboxes,
                        }
                    )

    with open(export_dir / "label_studio_stage1.json", "w", encoding="utf-8") as f:
        json.dump(ls_tasks, f, indent=2, ensure_ascii=False)
    with open(export_dir / "dkie_blocks_layoutlm.jsonl", "w", encoding="utf-8") as f:
        for row in dkie_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {"images": len(ls_tasks), "blocks": len(dkie_rows), "export_dir": str(export_dir)}


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>Specialist Block Review & Correction Studio</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: #12151a; color: #e6e8ec; display: flex; flex-direction: column; height: 100vh; overflow: hidden; }
  header { display: flex; align-items: center; gap: 6px; padding: 8px 12px; background: #1b2028; border-bottom: 1px solid #2d3442; flex-wrap: wrap; }
  select, input, button { background: #262c37; color: #f0f2f5; border: 1px solid #3a4252; border-radius: 5px; padding: 5px 9px; font-size: 12.5px; }
  button { cursor: pointer; font-weight: 500; }
  button:hover { background: #333b4a; }
  button.active { background: #2563eb; border-color: #3b82f6; color: #fff; }
  button.primary { background: #16a34a; border-color: #22c55e; color: #fff; }
  button.primary:hover { background: #15803d; }
  button.danger { background: #b91c1c; border-color: #dc2626; color: #fff; }
  .sep { width: 1px; height: 22px; background: #333a47; margin: 0 2px; }
  .badge { font-size: 12px; padding: 3px 9px; border-radius: 12px; background: #2a3140; white-space: nowrap; }
  .badge.verified { background: #14532d; color: #86efac; }
  .badge.review { background: #78350f; color: #fde68a; }
  main { display: flex; flex: 1; overflow: hidden; }
  #canvas-wrap { flex: 1; overflow: auto; display: flex; justify-content: center; align-items: flex-start; padding: 18px; background: #0d1014; position: relative; }
  canvas { box-shadow: 0 8px 32px rgba(0,0,0,0.7); }
  aside { width: 410px; background: #181c23; border-left: 1px solid #2d3442; display: flex; flex-direction: column; }
  .aside-head { padding: 10px 12px; border-bottom: 1px solid #2d3442; display: flex; justify-content: space-between; align-items: center; font-size: 13px; gap: 8px; }
  #reason-bar { padding: 6px 12px; background: #2a2115; color: #fde68a; font-size: 12px; display: none; border-bottom: 1px solid #3f311c; }
  #block-list { flex: 1; overflow-y: auto; padding: 8px; display: flex; flex-direction: column; gap: 8px; }
  .blk-card { background: #222732; border: 2px solid #2f3646; border-radius: 6px; padding: 8px; cursor: pointer; }
  .blk-card.selected { border-color: #3b82f6; background: #1c283b; }
  .blk-top { display: flex; align-items: center; gap: 6px; margin-bottom: 5px; font-size: 12px; }
  .swatch { width: 12px; height: 12px; border-radius: 3px; display: inline-block; }
  .blk-card textarea { width: 100%; background: #141820; color: #e6e8ec; border: 1px solid #323947; border-radius: 4px; padding: 5px; font-size: 12px; resize: vertical; min-height: 44px; font-family: inherit; }
  .shortcuts { padding: 8px 12px; border-top: 1px solid #2d3442; font-size: 11px; color: #9ca3af; line-height: 1.5; }
  #toast { position: fixed; bottom: 16px; left: 50%; transform: translateX(-50%); background: #16a34a; color: #fff; padding: 8px 16px; border-radius: 6px; font-size: 13px; display: none; z-index: 99; }
</style>
</head>
<body>
<header>
  <select id="filter-sel">
    <option value="all">All Images</option>
    <option value="review">Needs Review (Outliers First)</option>
    <option value="unverified">Unverified Only</option>
    <option value="verified">Manually Verified</option>
  </select>
  <input id="search-inp" type="text" placeholder="Search (e.g. Amazon_229)..." style="width:155px" />
  <button id="refresh-btn" title="Reload list to see newly completed background images">↻</button>
  <button id="prev-btn" title="Previous (A)">◀</button>
  <select id="file-sel" style="max-width:210px"></select>
  <button id="next-btn" title="Next (D)">▶</button>
  <span id="status-badge" class="badge">0 / 0</span>
  <span id="progress-badge" class="badge verified">Verified: 0</span>
  <div class="sep"></div>
  <button id="zoom-out" title="Zoom Out (-)">−</button>
  <button id="zoom-reset" title="Fit to Screen">Fit</button>
  <button id="zoom-in" title="Zoom In (+)">+</button>
  <button id="ocr-toggle" title="Show/hide raw OCR lines including pruned noise (L)">OCR Lines (L)</button>
  <div class="sep"></div>
  <button id="mode-select" class="active" title="Select / Move / Resize (V)">Select (V)</button>
  <button id="mode-draw" title="Draw New Box (B)">+ Draw (B)</button>
  <button id="mode-hsplit" title="Slice block horizontally (S)">H-Split (S)</button>
  <button id="mode-vsplit" title="Slice block vertically (C)">V-Split (C)</button>
  <button id="merge-btn" title="Merge 2+ selected boxes (M)">Merge (M)</button>
  <button id="undo-btn" title="Undo (Ctrl+Z)">Undo</button>
  <button id="del-btn" class="danger" title="Delete selected (Del)">Del</button>
  <div class="sep"></div>
  <button id="save-btn" class="primary" title="Save & Mark Verified (Ctrl+S)">Save</button>
  <button id="save-next-btn" class="primary" title="Save, Verify & Next (Enter)">Verify & Next ⏭</button>
  <button id="export-btn" title="Export LayoutLMv3/PLBR/SRE JSONL & Label Studio JSON">Export DKIE</button>
</header>
<main>
  <div id="canvas-wrap"><canvas id="cv"></canvas></div>
  <aside>
    <div class="aside-head">
      <strong id="blk-count">Blocks: 0</strong>
      <span id="img-dims" style="color:#9ca3af"></span>
    </div>
    <div id="reason-bar"></div>
    <div id="block-list"></div>
    <div class="shortcuts">
      <b>Keys:</b> <b>V</b> Select/Resize &bull; <b>B</b> Draw Box &bull; <b>S</b> H-Split &bull; <b>C</b> V-Split &bull;
      <b>Shift+Click</b> Multi-select &bull; <b>M</b> Merge &bull; <b>L</b> Toggle Raw OCR &bull;
      <b>Ctrl+Z</b> Undo &bull; <b>Del</b> Delete &bull; <b>Enter</b> Verify &amp; Next &bull; <b>A / D</b> Prev / Next
    </div>
  </aside>
</main>
<div id="toast">Saved!</div>

<script>
const PALETTE = ["#e6194b","#1f77b4","#ff7f0e","#911eb4","#008080","#d62728","#8c564b","#e377c2","#17becf","#2ca02c","#000075","#f032e6","#800000","#808000","#3cb44b"];
let allItems = [];
let filteredItems = [];
let curIdx = 0;
let curRecord = null;
let allOcrLines = [];
let undoStack = [];
let imgObj = new Image();
let scale = 1.0;
let mode = "select";
let showRawOcr = false;
let selected = new Set();
let dragState = null;
let hoverPos = null;

const cv = document.getElementById("cv");
const ctx = cv.getContext("2d");

function showToast(msg, isErr=false) {
  const t = document.getElementById("toast");
  t.textContent = msg;
  t.style.background = isErr ? "#b91c1c" : "#16a34a";
  t.style.display = "block";
  clearTimeout(t._timer);
  t._timer = setTimeout(() => t.style.display = "none", 2200);
}

function pushUndo() {
  if (!curRecord) return;
  undoStack.push(JSON.stringify(curRecord.blocks));
  if (undoStack.length > 40) undoStack.shift();
}

function undoEdit() {
  if (!curRecord || undoStack.length === 0) return;
  curRecord.blocks = JSON.parse(undoStack.pop());
  renumberBlocks();
  selected.clear();
  render();
  renderSidebar();
  showToast("Undid last change");
}

function updateProgressBadge() {
  const vCount = allItems.filter(it => it.verified).length;
  document.getElementById("progress-badge").textContent = `Verified: ${vCount} / ${allItems.length}`;
}

async function init(keepPath=null) {
  const res = await fetch("/api/list");
  allItems = await res.json();
  updateProgressBadge();
  applyFilter(keepPath);
}

function applyFilter(keepPath=null) {
  const f = document.getElementById("filter-sel").value;
  const q = document.getElementById("search-inp").value.trim().toLowerCase();
  filteredItems = allItems.filter(it => {
    if (f === "review" && !it.needs_review) return false;
    if (f === "verified" && !it.verified) return false;
    if (f === "unverified" && it.verified) return false;
    if (q && !it.rel_path.toLowerCase().includes(q)) return false;
    return true;
  });
  if (f === "review") {
    filteredItems.sort((a, b) => (b.anomaly_score - a.anomaly_score) || a.rel_path.localeCompare(b.rel_path));
  }
  const sel = document.getElementById("file-sel");
  sel.innerHTML = "";
  filteredItems.forEach((it, i) => {
    const opt = document.createElement("option");
    opt.value = i;
    const icon = it.verified ? "✓ " : (it.needs_review ? "⚠ " : "");
    opt.textContent = `${icon}${it.rel_path} (${it.num_blocks})`;
    sel.appendChild(opt);
  });

  let startIdx = 0;
  if (keepPath) {
    const found = filteredItems.findIndex(it => it.rel_path === keepPath);
    if (found !== -1) startIdx = found;
  }
  if (filteredItems.length > 0) loadImage(startIdx);
  else {
    ctx.clearRect(0, 0, cv.width, cv.height);
    document.getElementById("block-list").innerHTML = "<div style='padding:12px;color:#9ca3af'>No matching images.</div>";
    document.getElementById("status-badge").textContent = "0 / 0";
  }
}

function fitCanvas() {
  if (!imgObj.complete || !imgObj.width) return;
  const wrap = document.getElementById("canvas-wrap");
  const maxW = wrap.clientWidth - 36;
  const maxH = wrap.clientHeight - 36;
  scale = Math.min(1.4, maxW / imgObj.width, maxH / imgObj.height);
  if (scale <= 0) scale = 1.0;
  cv.width = Math.round(imgObj.width * scale);
  cv.height = Math.round(imgObj.height * scale);
  render();
}

function setZoom(factor) {
  if (!imgObj.complete || !imgObj.width) return;
  scale = Math.max(0.2, Math.min(3.5, scale * factor));
  cv.width = Math.round(imgObj.width * scale);
  cv.height = Math.round(imgObj.height * scale);
  render();
}

async function loadImage(idx) {
  if (idx < 0 || idx >= filteredItems.length) return;
  curIdx = idx;
  document.getElementById("file-sel").value = idx;
  const item = filteredItems[idx];
  const res = await fetch("/api/item?path=" + encodeURIComponent(item.rel_path));
  const payload = await res.json();
  curRecord = payload.record;
  allOcrLines = payload.raw_ocr_lines || [];
  undoStack = [];

  selected.clear();
  if (curRecord.blocks && curRecord.blocks.length > 0) selected.add(0);

  imgObj = new Image();
  imgObj.onload = () => { fitCanvas(); renderSidebar(); };
  imgObj.src = "/image?path=" + encodeURIComponent(item.rel_path) + "&t=" + Date.now();

  const badge = document.getElementById("status-badge");
  badge.textContent = `${idx + 1} / ${filteredItems.length}` + (curRecord.manually_verified ? " • Verified" : "");
  badge.className = "badge" + (curRecord.manually_verified ? " verified" : (item.needs_review ? " review" : ""));
  document.getElementById("img-dims").textContent = `${curRecord.width}×${curRecord.height}`;

  const rb = document.getElementById("reason-bar");
  if (item.reasons && item.reasons.length > 0 && !curRecord.manually_verified) {
    rb.textContent = "Flagged: " + item.reasons.join(" • ");
    rb.style.display = "block";
  } else {
    rb.style.display = "none";
  }
}

function sortLinesReadingOrder(lines) {
  return [...lines].sort((a, b) => {
    const ay = (a.bbox_px[1] + a.bbox_px[3]) * 0.5;
    const by = (b.bbox_px[1] + b.bbox_px[3]) * 0.5;
    const h = Math.max(8, a.bbox_px[3] - a.bbox_px[1]);
    if (Math.abs(ay - by) > h * 0.45) return ay - by;
    return a.bbox_px[0] - b.bbox_px[0];
  });
}

function getLinesInsideBox(box) {
  const [x0, y0, x1, y1] = box;
  const matched = allOcrLines.filter(l => {
    const [lx0, ly0, lx1, ly1] = l.bbox_px;
    const cx = (lx0 + lx1) * 0.5, cy = (ly0 + ly1) * 0.5;
    return cx >= x0 - 3 && cx <= x1 + 3 && cy >= y0 - 3 && cy <= y1 + 3;
  });
  return sortLinesReadingOrder(matched);
}

function renumberBlocks() {
  curRecord.blocks.sort((a, b) => (a.bbox_px[1] - b.bbox_px[1]) || (a.bbox_px[0] - b.bbox_px[0]));
  curRecord.blocks.forEach((b, i) => b.block_id = i + 1);
  curRecord.num_blocks = curRecord.blocks.length;
}

function render() {
  if (!curRecord || !imgObj.complete) return;
  ctx.clearRect(0, 0, cv.width, cv.height);
  ctx.drawImage(imgObj, 0, 0, cv.width, cv.height);

  if (showRawOcr) {
    ctx.strokeStyle = "rgba(56, 189, 248, 0.75)";
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 2]);
    allOcrLines.forEach(l => {
      const [x0, y0, x1, y1] = l.bbox_px.map(v => v * scale);
      ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
    });
    ctx.setLineDash([]);
  }

  (curRecord.blocks || []).forEach((b, idx) => {
    const color = PALETTE[idx % PALETTE.length];
    const [x0, y0, x1, y1] = b.bbox_px.map(v => v * scale);
    const isSel = selected.has(idx);

    ctx.lineWidth = isSel ? 3 : 2;
    ctx.strokeStyle = color;
    ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);

    if (isSel) {
      ctx.fillStyle = "rgba(59, 130, 246, 0.14)";
      ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
      const pts = [
        [x0, y0], [(x0+x1)/2, y0], [x1, y0],
        [x0, (y0+y1)/2], [x1, (y0+y1)/2],
        [x0, y1], [(x0+x1)/2, y1], [x1, y1]
      ];
      ctx.fillStyle = "#ffffff";
      ctx.strokeStyle = "#1d4ed8";
      ctx.lineWidth = 1.5;
      pts.forEach(([hx, hy]) => {
        ctx.fillRect(hx - 4, hy - 4, 8, 8);
        ctx.strokeRect(hx - 4, hy - 4, 8, 8);
      });
    }

    const tag = "#" + (idx + 1);
    ctx.font = "bold 12px sans-serif";
    const tw = ctx.measureText(tag).width;
    const ty = Math.max(0, y0 - 17);
    ctx.fillStyle = color;
    ctx.fillRect(x0, ty, tw + 8, 17);
    ctx.fillStyle = "#fff";
    ctx.fillText(tag, x0 + 4, ty + 13);
  });

  if (dragState && dragState.type === "draw") {
    const [x0, y0, x1, y1] = dragState.curBox.map(v => v * scale);
    ctx.strokeStyle = "#22c55e";
    ctx.lineWidth = 2;
    ctx.setLineDash([5, 4]);
    ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
    ctx.setLineDash([]);
  }

  if (mode === "hsplit" && hoverPos) {
    ctx.strokeStyle = "#facc15";
    ctx.lineWidth = 2;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(0, hoverPos.y * scale);
    ctx.lineTo(cv.width, hoverPos.y * scale);
    ctx.stroke();
    ctx.setLineDash([]);
  }
  if (mode === "vsplit" && hoverPos) {
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(hoverPos.x * scale, 0);
    ctx.lineTo(hoverPos.x * scale, cv.height);
    ctx.stroke();
    ctx.setLineDash([]);
  }
}

function renderSidebar() {
  const list = document.getElementById("block-list");
  list.innerHTML = "";
  document.getElementById("blk-count").textContent = `Blocks: ${curRecord.blocks.length}`;
  curRecord.blocks.forEach((b, idx) => {
    const card = document.createElement("div");
    card.className = "blk-card" + (selected.has(idx) ? " selected" : "");
    card.onclick = (e) => {
      if (e.target.tagName === "TEXTAREA" || e.target.tagName === "INPUT") return;
      if (e.shiftKey) {
        if (selected.has(idx)) selected.delete(idx); else selected.add(idx);
      } else {
        selected = new Set([idx]);
      }
      render();
      renderSidebar();
    };

    const top = document.createElement("div");
    top.className = "blk-top";
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = selected.has(idx);
    cb.onchange = () => {
      if (cb.checked) selected.add(idx); else selected.delete(idx);
      render();
      renderSidebar();
    };
    const sw = document.createElement("span");
    sw.className = "swatch";
    sw.style.background = PALETTE[idx % PALETTE.length];
    const lbl = document.createElement("strong");
    lbl.textContent = `Block #${idx + 1}`;
    const coords = document.createElement("span");
    coords.style.color = "#9ca3af";
    coords.style.marginLeft = "auto";
    coords.textContent = `[${b.bbox_px.join(", ")}]`;
    top.append(cb, sw, lbl, coords);

    const ta = document.createElement("textarea");
    ta.value = b.content || "";
    ta.oninput = () => { b.content = ta.value; };
    card.append(top, ta);
    list.appendChild(card);
  });
}

function getHandleAt(mx, my, b) {
  const [x0, y0, x1, y1] = b.bbox_px;
  const tol = 8 / scale;
  const handles = {
    nw: [x0, y0], n: [(x0+x1)/2, y0], ne: [x1, y0],
    w: [x0, (y0+y1)/2], e: [x1, (y0+y1)/2],
    sw: [x0, y1], s: [(x0+x1)/2, y1], se: [x1, y1]
  };
  for (const [name, [hx, hy]] of Object.entries(handles)) {
    if (Math.abs(mx - hx) <= tol && Math.abs(my - hy) <= tol) return name;
  }
  return null;
}

cv.addEventListener("mousedown", (e) => {
  if (!curRecord) return;
  const rect = cv.getBoundingClientRect();
  const mx = (e.clientX - rect.left) / scale;
  const my = (e.clientY - rect.top) / scale;

  if (mode === "hsplit" || mode === "vsplit") {
    for (let i = curRecord.blocks.length - 1; i >= 0; i--) {
      const [x0, y0, x1, y1] = curRecord.blocks[i].bbox_px;
      if (mx >= x0 && mx <= x1 && my >= y0 && my <= y1) {
        const orig = curRecord.blocks[i];
        const srcLines = (orig.lines && orig.lines.length) ? orig.lines : getLinesInsideBox(orig.bbox_px);
        let l1, l2, b1, b2;
        if (mode === "hsplit" && my > y0 + 6 && my < y1 - 6) {
          const cutY = Math.round(my);
          l1 = srcLines.filter(l => ((l.bbox_px[1] + l.bbox_px[3]) * 0.5) < cutY);
          l2 = srcLines.filter(l => ((l.bbox_px[1] + l.bbox_px[3]) * 0.5) >= cutY);
          b1 = l1.length ? [Math.min(...l1.map(l=>l.bbox_px[0])), Math.min(...l1.map(l=>l.bbox_px[1])), Math.max(...l1.map(l=>l.bbox_px[2])), Math.max(...l1.map(l=>l.bbox_px[3]))] : [x0, y0, x1, cutY - 1];
          b2 = l2.length ? [Math.min(...l2.map(l=>l.bbox_px[0])), Math.min(...l2.map(l=>l.bbox_px[1])), Math.max(...l2.map(l=>l.bbox_px[2])), Math.max(...l2.map(l=>l.bbox_px[3]))] : [x0, cutY + 1, x1, y1];
        } else if (mode === "vsplit" && mx > x0 + 6 && mx < x1 - 6) {
          const cutX = Math.round(mx);
          l1 = srcLines.filter(l => ((l.bbox_px[0] + l.bbox_px[2]) * 0.5) < cutX);
          l2 = srcLines.filter(l => ((l.bbox_px[0] + l.bbox_px[2]) * 0.5) >= cutX);
          b1 = l1.length ? [Math.min(...l1.map(l=>l.bbox_px[0])), Math.min(...l1.map(l=>l.bbox_px[1])), Math.max(...l1.map(l=>l.bbox_px[2])), Math.max(...l1.map(l=>l.bbox_px[3]))] : [x0, y0, cutX - 1, y1];
          b2 = l2.length ? [Math.min(...l2.map(l=>l.bbox_px[0])), Math.min(...l2.map(l=>l.bbox_px[1])), Math.max(...l2.map(l=>l.bbox_px[2])), Math.max(...l2.map(l=>l.bbox_px[3]))] : [cutX + 1, y0, x1, y1];
        } else {
          return;
        }
        pushUndo();
        const blk1 = { bbox_px: b1, content: sortLinesReadingOrder(l1).map(l => l.text).join(" "), lines: sortLinesReadingOrder(l1) };
        const blk2 = { bbox_px: b2, content: sortLinesReadingOrder(l2).map(l => l.text).join(" "), lines: sortLinesReadingOrder(l2) };
        curRecord.blocks.splice(i, 1, blk1, blk2);
        renumberBlocks();
        selected = new Set([curRecord.blocks.indexOf(blk1), curRecord.blocks.indexOf(blk2)]);
        setMode("select");
        render();
        renderSidebar();
        showToast("Split block into 2!");
        return;
      }
    }
    return;
  }

  if (mode === "draw") {
    dragState = { type: "draw", startX: mx, startY: my, curBox: [mx, my, mx, my] };
    return;
  }

  if (selected.size === 1) {
    const sIdx = [...selected][0];
    const h = getHandleAt(mx, my, curRecord.blocks[sIdx]);
    if (h) {
      pushUndo();
      dragState = { type: "resize", idx: sIdx, handle: h, origBox: [...curRecord.blocks[sIdx].bbox_px] };
      return;
    }
  }

  let hit = -1, bestArea = Infinity;
  curRecord.blocks.forEach((b, i) => {
    const [x0, y0, x1, y1] = b.bbox_px;
    if (mx >= x0 && mx <= x1 && my >= y0 && my <= y1) {
      const a = (x1 - x0) * (y1 - y0);
      if (a < bestArea) { bestArea = a; hit = i; }
    }
  });

  if (hit !== -1) {
    if (e.shiftKey) {
      if (selected.has(hit)) selected.delete(hit); else selected.add(hit);
    } else {
      if (!selected.has(hit)) selected = new Set([hit]);
      pushUndo();
      dragState = { type: "move", idx: hit, startX: mx, startY: my, origBox: [...curRecord.blocks[hit].bbox_px] };
    }
  } else {
    selected.clear();
  }
  render();
  renderSidebar();
});

cv.addEventListener("mousemove", (e) => {
  if (!curRecord) return;
  const rect = cv.getBoundingClientRect();
  const mx = Math.max(0, Math.min(curRecord.width, (e.clientX - rect.left) / scale));
  const my = Math.max(0, Math.min(curRecord.height, (e.clientY - rect.top) / scale));

  if (mode === "hsplit" || mode === "vsplit") {
    hoverPos = { x: mx, y: my };
    render();
    return;
  }
  if (!dragState) return;

  if (dragState.type === "draw") {
    dragState.curBox = [
      Math.round(Math.min(dragState.startX, mx)),
      Math.round(Math.min(dragState.startY, my)),
      Math.round(Math.max(dragState.startX, mx)),
      Math.round(Math.max(dragState.startY, my))
    ];
    render();
  } else if (dragState.type === "move") {
    const dx = Math.round(mx - dragState.startX);
    const dy = Math.round(my - dragState.startY);
    const [ox0, oy0, ox1, oy1] = dragState.origBox;
    const w = ox1 - ox0, h = oy1 - oy0;
    const nx0 = Math.max(0, Math.min(curRecord.width - w, ox0 + dx));
    const ny0 = Math.max(0, Math.min(curRecord.height - h, oy0 + dy));
    curRecord.blocks[dragState.idx].bbox_px = [nx0, ny0, nx0 + w, ny0 + h];
    render();
  } else if (dragState.type === "resize") {
    let [x0, y0, x1, y1] = dragState.origBox;
    const h = dragState.handle;
    if (h.includes("w")) x0 = Math.min(x1 - 5, Math.round(mx));
    if (h.includes("e")) x1 = Math.max(x0 + 5, Math.round(mx));
    if (h.includes("n")) y0 = Math.min(y1 - 5, Math.round(my));
    if (h.includes("s")) y1 = Math.max(y0 + 5, Math.round(my));
    curRecord.blocks[dragState.idx].bbox_px = [x0, y0, x1, y1];
    render();
  }
});

window.addEventListener("mouseup", () => {
  if (!dragState || !curRecord) return;
  if (dragState.type === "draw") {
    const box = dragState.curBox;
    if ((box[2] - box[0]) >= 8 && (box[3] - box[1]) >= 8) {
      pushUndo();
      const lines = getLinesInsideBox(box);
      const newBlk = { bbox_px: box, content: lines.map(l => l.text).join(" "), lines };
      curRecord.blocks.push(newBlk);
      renumberBlocks();
      selected = new Set([curRecord.blocks.indexOf(newBlk)]);
      setMode("select");
      renderSidebar();
    }
  } else if (dragState.type === "move" || dragState.type === "resize") {
    const blk = curRecord.blocks[dragState.idx];
    const lines = getLinesInsideBox(blk.bbox_px);
    if (lines.length > 0) {
      blk.lines = lines;
      blk.content = lines.map(l => l.text).join(" ");
    }
    renderSidebar();
  }
  dragState = null;
  render();
});

function setMode(m) {
  mode = m;
  hoverPos = null;
  document.getElementById("mode-select").classList.toggle("active", m === "select");
  document.getElementById("mode-draw").classList.toggle("active", m === "draw");
  document.getElementById("mode-hsplit").classList.toggle("active", m === "hsplit");
  document.getElementById("mode-vsplit").classList.toggle("active", m === "vsplit");
  cv.style.cursor = (m === "draw") ? "crosshair" : (m === "hsplit" ? "row-resize" : (m === "vsplit" ? "col-resize" : "default"));
  render();
}

function mergeSelected() {
  if (selected.size < 2) { showToast("Shift+Click 2+ boxes first", true); return; }
  pushUndo();
  const idxs = [...selected].sort((a, b) => a - b);
  const chosen = idxs.map(i => curRecord.blocks[i]);
  const mergedBox = [
    Math.min(...chosen.map(b => b.bbox_px[0])),
    Math.min(...chosen.map(b => b.bbox_px[1])),
    Math.max(...chosen.map(b => b.bbox_px[2])),
    Math.max(...chosen.map(b => b.bbox_px[3]))
  ];
  let mergedLines = [];
  chosen.forEach(b => mergedLines.push(...(b.lines || [])));
  mergedLines = sortLinesReadingOrder(mergedLines);
  const content = mergedLines.length ? mergedLines.map(l => l.text).join(" ") : chosen.map(b => b.content).join(" ");
  const newBlk = { bbox_px: mergedBox, content, lines: mergedLines };
  curRecord.blocks = curRecord.blocks.filter((_, i) => !selected.has(i));
  curRecord.blocks.push(newBlk);
  renumberBlocks();
  selected = new Set([curRecord.blocks.indexOf(newBlk)]);
  render();
  renderSidebar();
  showToast(`Merged ${idxs.length} blocks!`);
}

function deleteSelected() {
  if (selected.size === 0) return;
  pushUndo();
  curRecord.blocks = curRecord.blocks.filter((_, i) => !selected.has(i));
  renumberBlocks();
  selected.clear();
  render();
  renderSidebar();
  showToast("Deleted selected block(s)");
}

async function saveCurrent(goNext=false) {
  if (!curRecord) return;
  renumberBlocks();
  const item = filteredItems[curIdx];
  const res = await fetch("/api/save", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ rel_path: item.rel_path, record: curRecord })
  });
  if (res.ok) {
    curRecord.manually_verified = true;
    item.verified = true;
    item.num_blocks = curRecord.blocks.length;
    const allMatch = allItems.find(x => x.rel_path === item.rel_path);
    if (allMatch) { allMatch.verified = true; allMatch.num_blocks = item.num_blocks; }
    updateProgressBadge();
    const selOpt = document.getElementById("file-sel").options[curIdx];
    if (selOpt) selOpt.textContent = `✓ ${item.rel_path} (${item.num_blocks})`;
    showToast("Saved & Verified!");
    if (goNext && curIdx + 1 < filteredItems.length) loadImage(curIdx + 1);
    else loadImage(curIdx);
  } else {
    showToast("Error saving!", true);
  }
}

async function exportAll() {
  const res = await fetch("/api/export", { method: "POST" });
  if (res.ok) {
    const info = await res.json();
    showToast(`Exported ${info.images} images (${info.blocks} blocks) to exports/`);
  }
}

function toggleOcr() {
  showRawOcr = !showRawOcr;
  document.getElementById("ocr-toggle").classList.toggle("active", showRawOcr);
  render();
}

document.getElementById("filter-sel").onchange = () => applyFilter();
document.getElementById("search-inp").oninput = () => applyFilter();
document.getElementById("refresh-btn").onclick = () => init(filteredItems[curIdx]?.rel_path || null);
document.getElementById("file-sel").onchange = (e) => loadImage(parseInt(e.target.value, 10));
document.getElementById("prev-btn").onclick = () => loadImage(curIdx - 1);
document.getElementById("next-btn").onclick = () => loadImage(curIdx + 1);
document.getElementById("zoom-in").onclick = () => setZoom(1.2);
document.getElementById("zoom-out").onclick = () => setZoom(1 / 1.2);
document.getElementById("zoom-reset").onclick = fitCanvas;
document.getElementById("ocr-toggle").onclick = toggleOcr;
document.getElementById("mode-select").onclick = () => setMode("select");
document.getElementById("mode-draw").onclick = () => setMode("draw");
document.getElementById("mode-hsplit").onclick = () => setMode("hsplit");
document.getElementById("mode-vsplit").onclick = () => setMode("vsplit");
document.getElementById("merge-btn").onclick = mergeSelected;
document.getElementById("undo-btn").onclick = undoEdit;
document.getElementById("del-btn").onclick = deleteSelected;
document.getElementById("save-btn").onclick = () => saveCurrent(false);
document.getElementById("save-next-btn").onclick = () => saveCurrent(true);
document.getElementById("export-btn").onclick = exportAll;

document.getElementById("canvas-wrap").addEventListener("wheel", (e) => {
  if (e.ctrlKey) { e.preventDefault(); setZoom(e.deltaY < 0 ? 1.12 : 1 / 1.12); }
}, { passive: false });

window.addEventListener("keydown", (e) => {
  if (e.target.tagName === "TEXTAREA" || e.target.tagName === "INPUT") {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") { e.preventDefault(); saveCurrent(false); }
    return;
  }
  const k = e.key.toLowerCase();
  if ((e.ctrlKey || e.metaKey) && k === "s") { e.preventDefault(); saveCurrent(false); }
  else if ((e.ctrlKey || e.metaKey) && k === "z") { e.preventDefault(); undoEdit(); }
  else if (k === "enter") { e.preventDefault(); saveCurrent(true); }
  else if (k === "v") setMode("select");
  else if (k === "b") setMode("draw");
  else if (k === "s") setMode("hsplit");
  else if (k === "c") setMode("vsplit");
  else if (k === "m") mergeSelected();
  else if (k === "l") toggleOcr();
  else if (k === "delete" || k === "backspace") { e.preventDefault(); deleteSelected(); }
  else if (k === "a" || e.key === "ArrowLeft") loadImage(curIdx - 1);
  else if (k === "d" || e.key === "ArrowRight") loadImage(curIdx + 1);
});

init();
</script>
</body>
</html>
"""


class BlockEditorHandler(BaseHTTPRequestHandler):
    def __init__(
        self,
        *args: Any,
        workspace: Path,
        json_root: Path,
        vis_root: Path,
        raw_ocr_root: Path,
        export_dir: Path,
        **kwargs: Any,
    ):
        self.workspace = workspace
        self.json_root = json_root
        self.vis_root = vis_root
        self.raw_ocr_root = raw_ocr_root
        self.export_dir = export_dir
        super().__init__(*args, **kwargs)

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def _send_json(self, data: Any, status: int = 200) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _collect_raw_lines(self, rel: str, rec: dict[str, Any]) -> list[dict[str, Any]]:
        pool: list[dict[str, Any]] = []
        for b in rec.get("blocks", []):
            pool.extend(b.get("lines", []))
        raw_jp = (self.raw_ocr_root / rel).with_suffix(".json")
        if raw_jp.exists():
            try:
                with open(raw_jp, "r", encoding="utf-8") as rf:
                    raw_rec = json.load(rf)
                for b in raw_rec.get("blocks", []):
                    pool.extend(b.get("lines", []))
            except Exception:
                pass
        dedup: list[dict[str, Any]] = []
        for ln in pool:
            if "bbox_px" not in ln:
                continue
            if not any(box_iou(ln["bbox_px"], u["bbox_px"]) > 0.72 for u in dedup):
                dedup.append(ln)
        return dedup

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        qs = urllib.parse.parse_qs(parsed.query)

        if parsed.path == "/":
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if parsed.path == "/api/list":
            items = []
            if self.json_root.exists():
                for root, _, files in os.walk(self.json_root):
                    for fn in sorted(files):
                        if not fn.endswith(".json"):
                            continue
                        jp = Path(root) / fn
                        try:
                            with open(jp, "r", encoding="utf-8") as f:
                                rec = json.load(f)
                            rel = rec.get("image_file") or jp.relative_to(self.json_root).with_suffix(".jpg").as_posix()
                            anom, reasons = compute_anomaly_score(rec)
                            items.append(
                                {
                                    "rel_path": rel,
                                    "num_blocks": int(rec.get("num_blocks", 0)),
                                    "verified": bool(rec.get("manually_verified", False)),
                                    "needs_review": anom >= 15,
                                    "anomaly_score": anom,
                                    "reasons": reasons,
                                }
                            )
                        except Exception:
                            continue
            items.sort(key=lambda x: x["rel_path"])
            self._send_json(items)
            return

        if parsed.path == "/api/item":
            rel = qs.get("path", [""])[0]
            jp = (self.json_root / rel).with_suffix(".json")
            if not jp.exists():
                self._send_json({"error": "not found"}, 404)
                return
            with open(jp, "r", encoding="utf-8") as f:
                rec = json.load(f)
            self._send_json({"record": rec, "raw_ocr_lines": self._collect_raw_lines(rel, rec)})
            return

        if parsed.path == "/image":
            rel = qs.get("path", [""])[0]
            img_p = (self.workspace / rel).resolve()
            if not img_p.exists():
                self.send_response(404)
                self.end_headers()
                return
            with Image.open(img_p) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=92)
            data = buf.getvalue()
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        self.send_response(404)
        self.end_headers()

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)

        if parsed.path == "/api/export":
            self._send_json(export_downstream_datasets(self.json_root, self.export_dir))
            return

        if parsed.path != "/api/save":
            self.send_response(404)
            self.end_headers()
            return

        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        rel = payload["rel_path"]
        rec = payload["record"]

        w = max(1, int(rec.get("width", 1)))
        h = max(1, int(rec.get("height", 1)))
        clean_blocks = []
        for idx, b in enumerate(rec.get("blocks", []), start=1):
            x0, y0, x1, y1 = [int(round(v)) for v in b["bbox_px"]]
            x0, y0 = clamp(min(x0, x1), 0, w), clamp(min(y0, y1), 0, h)
            x1, y1 = clamp(max(x0, x1), 0, w), clamp(max(y0, y1), 0, h)
            axis_box = [x0, y0, x1, y1]
            lns = b.get("lines", [])
            rot_box, angle_deg = compute_oriented_box(lns, axis_box, w, h)
            clean_blocks.append(
                {
                    "block_id": idx,
                    "bbox_px": axis_box,
                    "bbox_1000": [
                        clamp(int(round(x0 * 1000.0 / w)), 0, 1000),
                        clamp(int(round(y0 * 1000.0 / h)), 0, 1000),
                        clamp(int(round(x1 * 1000.0 / w)), 0, 1000),
                        clamp(int(round(y1 * 1000.0 / h)), 0, 1000),
                    ],
                    "rotated_box_px": rot_box,
                    "rotation_angle_deg": angle_deg,
                    "content": str(b.get("content", "")).strip(),
                    "lines": lns,
                }
            )

        rec["blocks"] = clean_blocks
        rec["num_blocks"] = len(clean_blocks)
        rec["manually_verified"] = True

        jp = (self.json_root / rel).with_suffix(".json")
        jp.parent.mkdir(parents=True, exist_ok=True)
        tmp = jp.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=2, ensure_ascii=False)
        os.replace(tmp, jp)

        img_p = (self.workspace / rel).resolve()
        vis_p = (self.vis_root / rel).with_name(f"{Path(rel).stem}_blocks.jpg")
        redraw_preview(img_p, clean_blocks, vis_p)

        self._send_json({"ok": True})


def main() -> None:
    parser = argparse.ArgumentParser(description="Local Web Studio for Reviewing Specialist Block Annotations")
    parser.add_argument("--json-dir", default="specialist_blocks_json")
    parser.add_argument("--vis-dir", default="specialist_blocks_images")
    parser.add_argument("--raw-ocr-dir", default="final_blocks_json")
    parser.add_argument("--export-dir", default="exports")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    workspace = Path.cwd().resolve()
    handler = partial(
        BlockEditorHandler,
        workspace=workspace,
        json_root=Path(args.json_dir).resolve(),
        vis_root=Path(args.vis_dir).resolve(),
        raw_ocr_root=Path(args.raw_ocr_dir).resolve(),
        export_dir=Path(args.export_dir).resolve(),
    )
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    url = f"http://127.0.0.1:{args.port}"
    print(f"Specialist Block Review Studio running at {url}  (Press Ctrl+C to stop)")
    webbrowser.open(url)
    server.serve_forever()


if __name__ == "__main__":
    main()
