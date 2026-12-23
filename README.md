# Product Back-Label DKIE & Image Verification Pipeline

Local, GPU-safe (**NVIDIA RTX 2050, 4 GB VRAM**) pipeline for verifying source URLs and extracting clean, class-agnostic text blocks from product back-label images for **Class-Missing Semi-Supervised (CMSS) DKIE** research (**PLBR**, *IEEE TKDE 2024* & **SRE**, *Information Processing & Management 2026*).

- **Full Technical Handbook (theory, algorithms, schemas & audit notes):** [DOCUMENTATION.md](DOCUMENTATION.md)
- **Active Pipeline Scripts:** `autocheck.py` · `run_complete_pipeline.py` · `specialist_blocks_pipeline.py` · `block_editor.py`

---

## End-to-End Pipeline Architecture

Every stage communicates through **immutable, schema-validated JSON contracts** so later stages never re-run OCR or invent text.

```mermaid
flowchart TD
    RAW["Raw Product Photos (03/ — 923 images)"]

    subgraph TrackA["Track A: Image-to-URL Provenance Verification"]
        XLSX["Dataset_Image_URL_.xlsx (919 rows)"] --> AC["autocheck.py (Full-Res RGB Pixel Diff)"]
        RAW --> AC
        AC --> XOUT["Dataset_final_Results.xlsx (693 TRUE / 226 FALSE)"]
    end

    subgraph TrackB["Track B: Two-Phase Local DKIE Block Pipeline"]
        RAW --> S0["Stage 0: run_complete_pipeline.py (EXIF + CLAHE + RapidOCR + PP-DocLayout)"]
        S0 --> C0["MITM Contract 1: final_blocks_json/ (Immutable OCR Line Pool + 4-pt Polygons)"]
        C0 --> P1["Stage 1 Phase 1 — Vision Specialists (~1.2 GB Peak VRAM)"]
        RAW --> P1
        P1 --> V["OpenCV Panelizer · Table-Transformer (no_timm) · Docling Heron-101 + Egret-XLarge"]
        V --> UN["Unload Vision Models + gc.collect() + torch.cuda.empty_cache()"]
        UN --> P2["Stage 1 Phase 2 — mDeBERTa-v3 XNLI (FP32, 100 languages)"]
        P2 --> ASM["XY-Cut Reading Order + cv2.minAreaRect + Atomic JSON Write"]
        ASM --> C1["MITM Contract 2: specialist_blocks_json/ + previews"]
        C1 --> S15["Stage 1.5: block_editor.py (Local Web Studio at 127.0.0.1:8765)"]
        C0 -. "Dual-pool raw OCR recovery (L)" .-> S15
        S15 --> C2["MITM Contract 3: manually_verified JSONs"]
        C2 --> E1["exports/label_studio_stage1.json (Stage 2 BIO tagging)"]
        C2 --> E2["exports/dkie_blocks_layoutlm.jsonl (Crop-local + Page-level [0-1000] boxes)"]
        E2 --> BM1["Benchmark A: PLBR (Closed-Set SSL)"]
        E2 --> BM2["Benchmark B: SRE (Class-Missing SSL)"]
    end
```

### Why This Stage Order Is Mandatory
1. **OCR first (`Stage 0`)** → locks verbatim strings and 4-point polygons once.
2. **OpenCV panelizer + Table lock before NLI (`Phase 1`)** → stops sentence-level NLI from slicing nutrition tables, dual-bottle photos, or 2-column layouts.
3. **Vision unload → FP32 NLI (`Phase 2`)** → prevents OOM on 4 GB VRAM under Windows WDDM and avoids DeBERTa-v3 FP16 `NaN` overflow.
4. **Human outlier triage (`Stage 1.5`)** → fixes statistical outliers (`0`, `1` huge, `14+` blocks, overlaps) in one local UI before Stage 2 export.

---

## Visual Walkthrough: Raw Image → Final Outcome

### 1. `Amazon_1.jpg` (Dense UK Pharma Label: `22 → 12 → 7` Verified Blocks · `96.56%` URL Match)

| 1. Raw Image (`03/Amazon_1.jpg`) | 2. Stage 0 OCR (`22` blocks) | 3. Final Verified (`7` blocks) |
| :---: | :---: | :---: |
| ![Raw Amazon_1](docs/images/01_raw_Amazon_1.jpg) | ![Stage 0 Amazon_1](docs/images/02_stage0_Amazon_1_blocks.jpg) | ![Verified Amazon_1](docs/images/03_stage1_Amazon_1_blocks.jpg) |

**Stage 0 (`22` blocks) vs. Stage 1 Auto (`12` blocks) comparison:**

![Amazon_1 Stage 0 vs Stage 1 Compare](docs/images/04_compare_Amazon_1.jpg)

### 2. `Amazon_100.jpg` (Multilingual DE/EN/FR/IT/ES Label: `26 → 18` Blocks · `74.58%` URL Match)

![Amazon_100 Stage 0 vs Stage 1 Compare](docs/images/04_compare_Amazon_100.jpg)

### 3. Additional Real Case Studies
- **Tilted booklet + rotated boxes (`Amazon_101.jpg`, `3 → 6` blocks):** [case_Amazon_101_compare.jpg](docs/images/case_Amazon_101_compare.jpg)
- **Curved bottle + flags + watermarks (`Ebay_170.jpg`, `7 → 6` blocks, `noise=4`):** [case_Ebay_170_compare.jpg](docs/images/case_Ebay_170_compare.jpg)
- **Dual-bottle straddling seller watermark peeling (`Ebid_156.jpg`, `6 → 14` blocks):** [case_Ebid_156_compare.jpg](docs/images/case_Ebid_156_compare.jpg)

---

## Prerequisites & Environment Setup (Windows PowerShell 5.1)

- **OS / Shell:** Windows 10/11, PowerShell 5.1
- **Python:** Python 3.13 inside a local virtual environment (`.venv_local`)
- **GPU (recommended for Stage 1):** CUDA-capable GPU (tested on NVIDIA GeForce RTX 2050, 4 GB VRAM); CPU fallback available via `--cpu`

```powershell
cd "C:\Users\Asus\OneDrive\Desktop\iit ropar internship"

# 1. Create and activate virtual environment (skip if .venv_local already exists)
python -m venv .venv_local
.\.venv_local\Scripts\Activate.ps1

# 2. Install Track A (URL verification) dependencies
.\.venv_local\Scripts\python.exe -m pip install openpyxl opencv-python numpy pandas requests tqdm

# 3. Install Track B (Stage 0 / Stage 1 / Stage 1.5) dependencies
#    Install the CUDA build of PyTorch matching your driver if using GPU
.\.venv_local\Scripts\python.exe -m pip install torch transformers pillow rapidocr rapid-layout
```

> **Note:** `microsoft/table-transformer-detection` is pinned to `revision="no_timm"` inside `specialist_blocks_pipeline.py` so you do **not** need `timm`, avoiding dependency conflicts on Python 3.13.

---

## Step-by-Step CLI Implementation Guide

Run all commands from the repository root (`C:\Users\Asus\OneDrive\Desktop\iit ropar internship`).

### Step 1 — Track A: Verify Local Images Against Excel URLs (`autocheck.py`)

Compares every local `.jpg` in `./03` against its `Source URL` in `Dataset_Image_URL_.xlsx` (sheet `Dataset`) using full-resolution RGB pixel comparison (bicubic-upscales the smaller image when dimensions differ, never downscales), with `THRESHOLD = 50.0`, `MAX_WORKERS = 10`, and `TIMEOUT = 20`.

```powershell
.\.venv_local\Scripts\python.exe autocheck.py
```

- **Output:** `Dataset_final_Results.xlsx` with added columns `Similarity (%)`, `Match (>=50%)`, and `Status`.
- **Tip:** Close `Dataset_final_Results.xlsx` in Excel (and pause OneDrive if syncing) before running to avoid `PermissionError: [Errno 13]`.

---

### Step 2 — Stage 0: Extract Immutable OCR Line Pool (`run_complete_pipeline.py`)

Fixes EXIF orientation, runs 2-stage zoomed CLAHE RapidOCR + PP-DocLayout (ONNX Runtime), deduplicates lines, and writes atomic JSONs (`*.json.tmp → os.replace`).

> **Important CLI flag name:** `run_complete_pipeline.py` uses **`--json-dir`**, **`--vis-dir`**, and **`--log-dir`** (not `--out-json-dir` / `--out-vis-dir`).

**Check all available flags:**
```powershell
.\.venv_local\Scripts\python.exe run_complete_pipeline.py --help
```

**Full dataset run (`01`, `02`, `03` → `final_blocks_json/`):**
```powershell
.\.venv_local\Scripts\python.exe run_complete_pipeline.py `
  --inputs 01 02 03 `
  --json-dir final_blocks_json `
  --vis-dir final_blocks_images `
  --log-dir pipeline_logs `
  --force
```

**Isolated test run on the first 100 images (`03_first100/`):**
```powershell
# 1. Stage first 100 images without modifying 03\
$src100 = "03_first100"
New-Item -ItemType Directory -Force -Path $src100 | Out-Null
Get-ChildItem .\03 -File | Sort-Object Name | Select-Object -First 100 | ForEach-Object {
  Copy-Item $_.FullName -Destination (Join-Path $src100 $_.Name) -Force
}

# 2. Run Stage 0 into isolated folders
.\.venv_local\Scripts\python.exe run_complete_pipeline.py `
  --inputs 03_first100 `
  --json-dir raw_ocr_100_json `
  --vis-dir raw_ocr_100_images `
  --log-dir pipeline_logs_100 `
  --force
```

**Other useful modes:**
```powershell
# Fast-rectify existing JSONs without re-running OCR
.\.venv_local\Scripts\python.exe run_complete_pipeline.py --rectify-only

# Continuously watch folders for newly added images
.\.venv_local\Scripts\python.exe run_complete_pipeline.py --inputs 03 --watch --poll-seconds 20
```

| Key Flag | Default | Description |
| --- | --- | --- |
| `--inputs` | `01 02 03` | One or more input image directories |
| `--json-dir` | `final_blocks_json` | Output OCR JSON root |
| `--vis-dir` | `final_blocks_images` | Output visualization JPEG root (`--no-vis` skips) |
| `--log-dir` | `pipeline_logs` | Writes `complete_pipeline.log`, `dataset_summary.json`, `review_queue.jsonl` |
| `--layout-model` | `None` | Override PP-DocLayout model (defaults to `PP_DOCLAYOUT_PLUS_L` fallback list) |
| `--min-ocr-conf` / `--min-layout-conf` | `0.28` / `0.25` | Detection confidence thresholds |
| `--only` / `--limit` / `--force` | `None` / `0` / `False` | Filter substring, cap count, or overwrite existing JSONs |

---

### Step 3 — Stage 1: 5-Specialist 2-Phase Block Grouping (`specialist_blocks_pipeline.py`)

Discards Stage 0's flawed block boxes and re-groups the immutable deduplicated OCR lines using:
1. **OpenCV Structural Panelizer** (CIELAB halos, horizontal/vertical dividers, 2-bottle watermark peeling)
2. **RapidOCR Line Pool** (read from `--src-json-dir`)
3. **`microsoft/table-transformer-detection`** (`revision="no_timm"`, PubTables-1M)
4. **IBM Docling Dual Layout Ensemble:** `docling-project/docling-layout-heron-101` + `docling-project/docling-layout-egret-xlarge`
5. **`MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`** (FP32, 100 languages, Phase 2 only)

**Full run consuming `final_blocks_json/`:**
```powershell
.\.venv_local\Scripts\python.exe specialist_blocks_pipeline.py `
  --src-json-dir final_blocks_json `
  --out-json-dir specialist_blocks_json `
  --out-vis-dir specialist_blocks_images `
  --old-vis-dir final_blocks_images `
  --compare-dir compare_specialist `
  --chunk-size 120 `
  --save-compare
```

**Isolated 100-image slice consuming `raw_ocr_100_json/`:**
```powershell
.\.venv_local\Scripts\python.exe specialist_blocks_pipeline.py `
  --src-json-dir raw_ocr_100_json `
  --out-json-dir specialist_blocks_100_json `
  --out-vis-dir specialist_blocks_100_images `
  --compare-dir compare_specialist_100 `
  --limit 100 `
  --chunk-size 100 `
  --save-compare `
  --force
```

**Target specific images or run on CPU:**
```powershell
# Specific filename stems only
.\.venv_local\Scripts\python.exe specialist_blocks_pipeline.py --only Amazon_1 Amazon_100 --save-compare --force

# Force CPU execution
.\.venv_local\Scripts\python.exe specialist_blocks_pipeline.py --limit 10 --cpu
```

| Key Flag | Default | Description |
| --- | --- | --- |
| `--src-json-dir` | `final_blocks_json` | Stage 0 OCR JSON directory |
| `--out-json-dir` | `specialist_blocks_json` | Stage 1 output JSON directory |
| `--out-vis-dir` | `specialist_blocks_images` | Stage 1 preview JPEG directory (`--no-vis` skips) |
| `--old-vis-dir` / `--compare-dir` | `final_blocks_images` / `compare_specialist` | Baseline previews and side-by-side comparison strips |
| `--save-compare` | `False` | Generate `OLD` vs. `5-SPECIALIST` comparison images |
| `--chunk-size` | `150` | Images per Vision → unload → NLI cycle (lower to `100` on 4 GB GPUs) |
| `--only` / `--limit` / `--force` / `--cpu` | `None` / `0` / `False` / `False` | Stem filter, image cap, overwrite flag, CPU override |

> **Background tip:** To run detached from a terminal, swap `python.exe` for `pythonw.exe` via `Start-Process` and monitor `.\pipeline_logs\specialist_pipeline.log` (log path is always `pipeline_logs/specialist_pipeline.log`).

---

### Step 4 — Stage 1.5: Human-in-the-Loop Outlier Review (`block_editor.py`)

Launches a local zero-framework web studio at **`http://127.0.0.1:8765`** that ranks statistical outliers first (`0` blocks, `1` huge block with `>=12` lines, `>=14` blocks, overlaps `IoU > 0.25`, `>=6` dropped noise lines) and lets you recover any pruned OCR line from Stage 0 in one drag (`L`).

**Full dataset (defaults):**
```powershell
.\.venv_local\Scripts\python.exe block_editor.py
```

**Isolated 100-image slice:**
```powershell
.\.venv_local\Scripts\python.exe block_editor.py `
  --json-dir specialist_blocks_100_json `
  --vis-dir specialist_blocks_100_images `
  --raw-ocr-dir raw_ocr_100_json `
  --export-dir exports_100 `
  --port 8765
```

| Shortcut | Action | Shortcut | Action |
| --- | --- | --- | --- |
| `V` | Select / Move / Resize | `M` | Merge 2+ selected boxes |
| `B` | Draw new box | `L` | Toggle raw OCR lines overlay (recover pruned lines) |
| `S` / `C` | Horizontal / Vertical split | `Ctrl+Z` | Undo last edit |
| `Del` / `Backspace` | Delete selected box | `Ctrl+S` | Save & mark `manually_verified: true` |
| `A` / `←` · `D` / `→` | Previous / Next image | `Enter` | Save, verify & jump to next image |

---

### Step 5 — Stage 2: Export for Label Studio, LayoutLMv3, PLBR & SRE

Inside `block_editor.py`, click **Export DKIE** (calls `POST /api/export`) to write into `--export-dir` (default `exports/`):

1. **`label_studio_stage1.json`** — Label Studio pre-annotations with percentage `rectanglelabels` (`["BLOCK"]`), `data.image`, `data.manually_verified`, and `meta.text` for Stage 2 fine-grained BIO tagging.
2. **`dkie_blocks_layoutlm.jsonl`** — One JSON object per non-empty block containing `id`, `image_file`, `block_id`, `block_bbox_px`, `block_bbox_1000`, `rotated_box_px`, `manually_verified`, `words`, plus **dual `[0, 1000]` coordinate frames**:
   - `bboxes`: block-local coordinates (cropped-block models)
   - `page_bboxes`: full-page coordinates (relational/page-context ablations)

---

### Step 6 — Utility: Copy First 100 Outputs (PowerShell 5.1-Safe)

Windows PowerShell 5.1 does not support `[System.IO.Path]::GetRelativePath`. Use `.Substring($rootJson.Length)` to copy the first 100 specialist JSONs and matching previews into `final_100\`:

```powershell
$srcJson = "specialist_blocks_json"
$srcImg  = "specialist_blocks_images"
$dstJson = "final_100\json"
$dstImg  = "final_100\images"

New-Item -ItemType Directory -Force -Path $dstJson, $dstImg | Out-Null
$rootJson  = (Resolve-Path $srcJson).Path.TrimEnd('\') + '\'
$jsonFiles = Get-ChildItem -Path $srcJson -Recurse -File -Filter *.json | Sort-Object FullName | Select-Object -First 100

foreach ($jf in $jsonFiles) {
  $relJson = $jf.FullName.Substring($rootJson.Length)
  $outJson = Join-Path $dstJson $relJson
  New-Item -ItemType Directory -Force -Path (Split-Path $outJson -Parent) | Out-Null
  Copy-Item -Path $jf.FullName -Destination $outJson -Force

  $relDir    = Split-Path $relJson -Parent
  $stem      = [System.IO.Path]::GetFileNameWithoutExtension($jf.Name)
  $imgDir    = if ($relDir) { Join-Path $srcImg $relDir } else { $srcImg }
  $outImgDir = if ($relDir) { Join-Path $dstImg $relDir } else { $dstImg }

  if (Test-Path $imgDir) {
    $matches = Get-ChildItem -Path $imgDir -File | Where-Object {
      $_.Extension -in '.jpg', '.jpeg', '.png' -and (
        $_.BaseName -eq $stem -or $_.BaseName -eq "$($stem)_blocks" -or $_.BaseName -like "$($stem)_blocks*"
      )
    }
    if ($matches) {
      New-Item -ItemType Directory -Force -Path $outImgDir | Out-Null
      foreach ($m in $matches) { Copy-Item -Path $m.FullName -Destination (Join-Path $outImgDir $m.Name) -Force }
    }
  }
}

"JSON copied  : $((Get-ChildItem $dstJson -Recurse -File -Filter *.json).Count)"
"Image copied : $((Get-ChildItem $dstImg  -Recurse -File).Count)"
```

---

## Verified Benchmarks & Metrics

- **Track A (`autocheck.py` → `Dataset_final_Results.xlsx`):** 919 rows (`Amazon`: 469, `Ebay`: 321, `Ebid`: 129) · **697** downloaded `OK` · **693** matched ≥50% (**99.43%** of `OK`, median `86.68%`, mean `84.98%`).
- **Track B (`specialist_blocks_pipeline.py` on RTX 2050):** **923** images processed — 912-image run finished in **1,819.1 s (~1.99 s/image)**, **~26× faster** than the abandoned `granite-vision-4.1-4b-GGUF` VLM Set-of-Mark test (81 HTTP 500 errors, 15.87–84.00 s/image, wiped all 59 lines on `Amazon_100.jpg`).
- **Stage 0 `03_first100` summary ([pipeline_logs_100/dataset_summary.json](pipeline_logs_100/dataset_summary.json)):** 100 images, **928** blocks (**9.28** avg/image), 13 dewarped, 0 zero-block, 3 outliers flagged in [pipeline_logs_100/review_queue.jsonl](pipeline_logs_100/review_queue.jsonl).

---

## Repository Contents

| Path | Purpose |
| --- | --- |
| [DOCUMENTATION.md](DOCUMENTATION.md) | Complete technical handbook (PLBR/SRE theory, internal mechanics, schemas, audit notes) |
| [autocheck.py](autocheck.py) | Track A: Full-resolution RGB pixel similarity verification against Excel URLs |
| [run_complete_pipeline.py](run_complete_pipeline.py) | Stage 0: EXIF fix, 2-stage zoomed CLAHE RapidOCR & PP-DocLayout |
| [specialist_blocks_pipeline.py](specialist_blocks_pipeline.py) | Stage 1: 5-specialist 2-phase GPU-safe block grouping |
| [block_editor.py](block_editor.py) | Stage 1.5: Local web review studio (`http://127.0.0.1:8765`) & Stage 2 exporter |
| `docs/images/` | Curated progression & case-study images (`Amazon_1`, `Amazon_100`, `Amazon_101`, `Ebay_170`, `Ebid_156`) |
| `Dataset_Image_URL_.xlsx`, `Dataset_final_Results.xlsx` | Track A input sheet and final verified output workbook |
| `pipeline_logs_100/` | `03_first100` Stage 0 summary & outlier review queue |

*Bulk datasets, generated JSON/image outputs, `exports/`, `*.zip` archives, `.venv_local/`, `*.pptx`, copyrighted IEEE/Elsevier `*.pdf` papers, obsolete intermediate `.xlsx` files, and personal files are excluded via [.gitignore](.gitignore).*
