# Product Back-Label DKIE & Image Verification Pipeline

Local, GPU-safe (**4 GB VRAM**) pipeline for verifying source URLs and extracting clean, class-agnostic text blocks from product back-label images for **Class-Missing Semi-Supervised (CMSS) DKIE** research (**PLBR**, *IEEE TKDE 2024* & **SRE**, *Information Processing & Management 2026*).

For full research theory, schemas, benchmarks, and audit notes, see [DOCUMENTATION.md](DOCUMENTATION.md).

---

## End-to-End Pipeline Architecture

Every stage communicates through **immutable, schema-validated JSON contracts** so downstream grouping, review, and export stages never re-run OCR or invent text.

```mermaid
flowchart TD
    RAW["Raw Product Photos"]

    subgraph TrackA["Track A: Image-to-URL Verification"]
        XLSX["Dataset_Image_URL_.xlsx"] --> AC["autocheck.py (Full-Res RGB Pixel Diff)"]
        RAW --> AC
        AC --> XOUT["Dataset_final_Results.xlsx"]
    end

    subgraph TrackB["Track B: Two-Phase Local DKIE Block Pipeline"]
        RAW --> S0["Stage 0: run_complete_pipeline.py (EXIF → Pass 1 → ROI → Dewarp → CLAHE Pass 2 → Dedup)"]
        S0 --> C0["Contract 1: Immutable OCR Line Pool + 4-pt Polygons"]
        C0 --> P1["Stage 1 · Phase 1: Vision Specialists (~1.2 GB Peak VRAM)"]
        RAW --> P1
        P1 --> V["1. OpenCV Panelizer · 3. Table-Transformer · 4. Docling Heron-101 & Egret-XLarge"]
        V --> UN["VRAM Handoff: unload() → gc.collect() → empty_cache()"]
        UN --> P2["Stage 1 · Phase 2: 5. mDeBERTa-v3 XNLI (FP32, 100 languages)"]
        P2 --> ASM["XY-Cut Reading Order + cv2.minAreaRect + Atomic JSON Write"]
        ASM --> C1["Contract 2: Block Topology JSON + Previews"]
        C1 --> S15["Stage 1.5: block_editor.py (Human Outlier Review)"]
        C0 -. "Dual-pool raw OCR recovery (L)" .-> S15
        S15 --> E["Stage 2 Exports: Label Studio JSON + LayoutLMv3 JSONL"]
    end
```

---

## Deep Dive: Track A — Inside `autocheck.py`

Track A runs **independently** of the OCR/DKIE pipeline to verify that each local product photo matches its recorded online `Source URL` in `Dataset_Image_URL_.xlsx`.

```mermaid
flowchart LR
    ROW["Excel Row (Filename, Source URL)"] --> CHK{"URL & local file exist?"}
    CHK -- No --> MISS["Log Missing URL / Missing Local File"]
    CHK -- Yes --> LOAD["Load local + HTTP bytes into RAM (OpenCV full-res color)"]
    LOAD --> RES["If sizes differ: upscale smaller (cv2.INTER_CUBIC)"]
    RES --> DIFF["float32 mean |img1 - img2| across RGB channels"]
    DIFF --> SCORE["Similarity (%) >= 50.0 -> Match + Status"]
```

1. **Load & Slice (`main`):** Reads sheet `Dataset` from `Dataset_Image_URL_.xlsx`, locates `START_FILENAME` (`"Amazon_1.jpg"`), and slices from that row onward (`df.loc[matches[0]:]`).
2. **Pre-Download Validation (`compare_row`):** Immediately returns `Missing URL` if `Source URL` is blank/`NaN`, or `Missing Local File` if the `.jpg` is absent in `IMAGES_FOLDER` (`./03`)—avoiding wasted network calls.
3. **Full-Resolution In-Memory Loading:**
   - Local file: `cv2.imread(..., cv2.IMREAD_COLOR)` at native resolution.
   - Online image: `requests.get()` with a desktop Chrome `User-Agent` header and `TIMEOUT = 20` s, streamed straight into RAM via `np.frombuffer(..., np.uint8)` + `cv2.imdecode(..., cv2.IMREAD_COLOR)` (no temp files written to disk).
   - Unreadable images are logged cleanly as `Unreadable Local Image` or `Unreadable Online Image`.
4. **Full-Res RGB Pixel Comparison (`compare_pixels_full_res`):**
   - **Never downscales:** When dimensions differ, the smaller image is bicubic-upscaled (`cv2.INTER_CUBIC`) to `(max(w1, w2), max(h1, h2))`.
   - Converts both images to `np.float32` (preventing `uint8` wrap-around on subtraction) and scores mean absolute difference across all 3 color channels:
     $$\text{Similarity (\%)} = \left(1 - \frac{\text{mean}(|\text{img}_1 - \text{img}_2|)}{255.0}\right) \times 100$$
   - Marks `Match (>=50%) = True` when `Similarity (%) >= THRESHOLD` (`50.0`).
5. **Parallel Execution & Export:** Runs `MAX_WORKERS = 10` threads via `ThreadPoolExecutor` with a `tqdm` progress bar. Per-row `try/except` catches network failures (`Download Error: <Type>`) and processing errors (`Processing Error: <Type>`) without crashing the batch, appends `Similarity (%)`, `Match (>=50%)`, and `Status`, saves `Dataset_final_Results.xlsx`, and prints status counts.
6. **Why full-res pixel diff over SHA-256 or `phash`?** E-commerce sites re-encode/resize images (breaking exact SHA-256 byte matches), while `phash` shrinks images to `32×32` (losing fine text/label edits and clustering unrelated images near 45%–55%). Close the output Excel file before running to avoid `PermissionError` file locks.

**Verified `Dataset_final_Results.xlsx` breakdown (919 rows):** `OK`: **697** (**693 `TRUE`** ≥50%, **4 `FALSE`** <50% · min `36.73%`, median `86.68%`, mean `84.98%`, max `100.00%`) · `Missing URL`: **193** · `HTTPError`: **13** · `InvalidSchema`: **9** · `Unreadable Online Image`: **4** · `MissingSchema`: **2** · `ConnectionError`: **1**.

---

## Deep Dive: Stage 0 — Multi-Phase OCR Internals (`run_complete_pipeline.py`)

Stage 0 produces the **immutable OCR pool** using **OpenCV + RapidOCR (DBNet + SVTR via ONNX Runtime) + Paddle PP-DocLayout**. Every photo passes through six internal phases:

1. **Orientation Normalization (`load_upright_image`):**
   Bakes EXIF camera rotation with `ImageOps.exif_transpose()` and converts to RGB before any geometry math so phone-captured back labels are strictly upright.
2. **Pass 1 — Full-Frame RapidOCR:**
   Runs RapidOCR (`Det.box_thresh=0.30`, `Det.thresh=0.22`, `Det.unclip_ratio=1.75`, `Det.limit_side_len=1280`, `Global.text_score=0.25`) across the full image. Small images (`min_side < 720`) are bicubic-upscaled up to `2.0×`. Lines below `min_ocr_conf` (`0.28`) are discarded.
3. **Dynamic Text-ROI Cropping:**
   Computes the bounding envelope of all Pass 1 detections and expands it with padding (`pad_x = max(32, 18% width)`, `pad_y = max(36, 24% height)`), isolating the label text from empty backgrounds.
4. **Cylindrical Bottle Curve Dewarping (`estimate_and_dewarp_crop`):**
   - Extracts edges via `GaussianBlur(5×5)` → `Canny(40, 120)`, bridges characters horizontally with an elliptical `(17, 3)` morphological close, and subtracts vertical strokes (`(1, 12)` open) to isolate text baselines.
   - Fits a quadratic curve $y = a(x - x_{\text{mid}})^2 + b(x - x_{\text{mid}}) + c$ to each wide horizontal component (`w >= 0.45 × crop_w`, `RMSE <= 2.2`).
   - When at least 2 curves agree on curvature sign (`>= 65%`) with peak deflection in `4–34 px`, flattens the crop with `cv2.remap(..., INTER_CUBIC, BORDER_REPLICATE)`.
5. **Pass 2 — Zoomed + CLAHE-Enhanced RapidOCR:**
   Triggered whenever the crop was dewarped, covers `< 72%` of the frame, or `min(width, height) < 900`:
   - Bicubic-upscales the dewarped crop up to `2.4×` (`min_target_side = 960`).
   - Applies **CLAHE** (`clipLimit=2.6`, `tileGridSize=(8, 8)`) strictly on the CIELAB **L** luminance channel to rescue faded, glossy, or glare-washed print without shifting color hues.
   - Re-runs RapidOCR at a slightly relaxed threshold (`max(0.24, min_ocr_conf - 0.04)`) and inverse-maps every 4-point polygon back to the original unwarped full-image pixel frame (`unwarp_poly_points`).
6. **Deduplication & Baseline Layout (`deduplicate_ocr_lines` + `run_rapidlayout_zoomed`):**
   Merges `Pass 2 + Pass 1`, ranks detections by `len(text) × 0.1 + confidence`, and removes duplicates with `IoU > 0.50` or minor-box overlap `> 0.65`. Baseline layout regions are detected via `PP-DocLayout` (`PP_DOCLAYOUT_PLUS_L` fallback order) and saved atomically (`*.json.tmp → os.replace`). Stage 1 discards these initial block boxes and re-groups **only** the raw deduplicated OCR lines.

---

## Deep Dive: Stage 1 — The 5 Specialists (`specialist_blocks_pipeline.py`)

To fit on a **4 GB VRAM** GPU, Stage 1 runs in **two sequential phases per chunk** (`--chunk-size 150` default): all vision models load, predict, and completely unload before the language model enters VRAM.

### Phase 1 — Vision Specialists (~1.2 GB Peak VRAM)

#### Specialist 1: OpenCV Structural Panelizer (CPU)
Extracts physical layout cues before any neural model runs:
- **Halo-based CIELAB sampling (`attach_pixel_features`):** Sampling *inside* a tight OCR box biases background color toward ink. Instead, it masks out `[x0, y0, x1, y1]` and takes the median color of a surrounding halo ring (`pad = clamp(0.30 × bh, 3, 8)`) to measure true `bg_lab`, plus `fg_lab`, HSV saturation (`sat`), left-prefix ink density ratio (`prefix_bold`, proxying bold lead-ins like `Dosage:`/`Zutaten:`), and midline ink crossings (`xings`, distinguishing real text from flat glare streaks).
- **Solid & soft divider detection (`detect_cv_dividers`):** Combines adaptive-thresholded morphological horizontal/vertical opens with `Sobel-Y` edge gradients to catch both printed rules and borderless color-card transitions.
- **2D Panelizer & Guardrails (`split_panels_2d`):**
  - Splits horizontal banners/cards when row background shifts by `ΔE >= 24.0` across a clean gap (`>= max(4 px, 0.45 × med_h)`).
  - Splits printed vertical dividers (`crossers <= 1`) and zero-coverage vertical gutters.
  - **Dual-bottle watermark peeling:** On side-by-side bottle photos joined by a seller badge, when `1 <= min_cov <= 3` with `1–3` bridging lines near the top (`<= 36%`) or bottom (`>= 68%`), peels those lines out before recursing into left/right bottles.
  - **`is_table_value_column` veto:** Blocks vertical cuts that would slice nutrition tables into `[labels]` and `[numbers]` (checks `avg_row_words < 4.2`, row alignment `>= 50%`, numeric/unit ratio `>= 55%`).

#### Specialist 2: RapidOCR Immutable Line Pool (Input)
Reads verbatim text strings, confidences, and 4-point pixel polygons from Stage 0 JSONs while discarding Stage 0's block boxes. Deduplicates at `IoU > 0.70` (preferring higher confidence, then longer text) so downstream geometry never double-counts lines.

#### Specialist 3: Microsoft Table-Transformer (`microsoft/table-transformer-detection`)
- **Checkpoint:** PubTables-1M table detector pinned with **`revision="no_timm"`** to avoid `timm` dependency/version conflicts on Python 3.13 + `transformers`.
- **Role:** Detects bordered and borderless Nutrition/Supplement tables (`score >= 0.55` on crop detection; `>= 0.58` with a `+0.15` priority boost when fusing with Docling detections).

#### Specialist 4: IBM Docling Dual Layout Ensemble
Combines two decorrelated object-detection architectures to stabilize layout boundaries on noisy packaging:
- **4A — `docling-project/docling-layout-heron-101`** (RT-DETRv2, ResNet-101 backbone)
- **4B — `docling-project/docling-layout-egret-xlarge`** (D-FINE architecture)

Key operations inside Phase 1:
- **Global ROI `picture` noise pruning (`prune_noise_with_pictures`):** Uses Docling `picture` boxes (`score >= 0.45`, overlap `>= 0.55`) to drop icon/flag/glare noise (`<= 4` alnum chars, no digits) and narrow flank slivers, while protecting digits, units, prices, dates, batch codes, licenses, and URLs via `PROTECTED_TEXT_RE`.
- **Multi-scale panel re-querying:** Whenever `split_panels_2d()` yields multiple panels (`>= 3` lines each), Heron-101, Egret-XLarge, and Table-Transformer re-run on each panel crop (`18 px` padding) to boost effective resolution for fine print.
- **3-way locked table sweep (`extract_locked_tables`):** Merges Table-Transformer + Docling table boxes (`IoU > 0.35` or min-area overlap `> 0.55`) and iteratively absorbs same-background (`ΔE <= 24.0`) table anchors above (`<= 2.0 × med_h`), detached right-hand numeric/unit cells, and footnotes below (`*Reference Intake`, `NRV`, `RDA`, `<= 2.2 × med_h`), stopping immediately at prose headers (`TABLE_STOP_RE`).

#### VRAM Handoff
After Phase 1 finishes a chunk, `vision.unload()` clears all detector references and invokes `gc.collect()` + `torch.cuda.empty_cache()` so Phase 2 starts with clean GPU memory (essential under Windows WDDM compositing).

### Phase 2 — Language Specialist (FP32) & Assembly

#### Specialist 5: Multilingual mDeBERTa-v3 NLI (`MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`)
Splits tightly stacked, zero-gap prose sections across **100 languages** without committing to semantic labels:
- **Hard structural pre-splits first:** Background shift `ΔE >= 19.0`, horizontal rule hit, large vertical gap (`> max(1.35 × med_h, 3.1 × med_vgap)`), or Docling box disagreement (`same_p == 0.0` with non-continuation line). Address sub-keys (`ADDRESS_SUBKEY_RE`) and continuation lines (`,-;` or lowercase start) suppress false splits.
- **Forced FP32 precision:** DeBERTa-v3's disentangled attention overflows/underflows in FP16, causing silent `NaN` splits.
- **Asymmetric 2-line windows:** Scores 2-line lookbehind vs. 2-line lookahead (`max_length=192`, `batch_size=28`) against **7 packaging hypotheses** (ingredients, dosage/directions, warning/allergy, storage, manufacturer/address, contact/URL, brand/marketing).
- **2-class `[contradiction, entailment]` softmax:** Drops the `neutral` logit so neutral mass cannot dilute directional shifts. Splits when roles differ and `c_curr >= 0.58` (backed by `c_prev >= 0.45`, bold/colon prefix `prefix_bold >= 1.18`, or `TABLE_STOP_RE`), or on explicit `TABLE_STOP_RE` with `c_curr >= 0.45`.
- **Ephemeral roles:** Role predictions are **strictly split triggers** and are never written to output JSON, keeping Stage 1 class-agnostic.

#### Reading Order, Oriented Boxes & Atomic Writes
Orphan single-line headings (`<= 4` words, matching background `ΔE < 16.0`) re-pair onto the paragraph below. Remaining blocks are clustered into visual rows (`group_into_visual_rows`), sorted via recursive **XY-Cut** (`xy_cut_order_blocks`), fitted with a `cv2.minAreaRect` rotated quadrilateral (axis-aligned when `|angle| < 1.2°`), and saved atomically via `*.json.tmp → os.replace`.

---

## Visual Walkthrough: Raw Image → Final Outcome

### `Amazon_1.jpg` (`22 → 12 → 7` Verified Blocks · `96.56%` URL Match)

| 1. Raw Image | 2. Stage 0 OCR (`22` blocks) | 3. Final Verified (`7` blocks) |
| :---: | :---: | :---: |
| ![Raw Amazon_1](docs/images/01_raw_Amazon_1.jpg) | ![Stage 0 Amazon_1](docs/images/02_stage0_Amazon_1_blocks.jpg) | ![Verified Amazon_1](docs/images/03_stage1_Amazon_1_blocks.jpg) |

![Amazon_1 Stage 0 vs Stage 1 Compare](docs/images/04_compare_Amazon_1.jpg)

### `Amazon_100.jpg` (Multilingual Label: `26 → 18` Blocks · `74.58%` URL Match)

![Amazon_100 Stage 0 vs Stage 1 Compare](docs/images/04_compare_Amazon_100.jpg)

Additional case studies: [Amazon_101 (tilted rotated boxes)](docs/images/case_Amazon_101_compare.jpg) · [Ebay_170 (curved bottle & watermark pruning)](docs/images/case_Ebay_170_compare.jpg) · [Ebid_156 (dual-bottle watermark peeling)](docs/images/case_Ebid_156_compare.jpg)

---

## Quick Setup & Universal CLI

Requires **Python 3.10+** (tested on 3.13) and optionally a CUDA GPU for Stage 1 (CPU works with `--cpu`).

```bash
# 1. Clone and enter the repository
git clone https://github.com/tejas25csz0008/Risabh_intern_Dec26.git
cd Risabh_intern_Dec26

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\Activate.ps1     # Windows PowerShell

# 3. Install dependencies
pip install torch transformers pillow opencv-python numpy pandas openpyxl requests tqdm rapidocr rapid-layout
```

*(Install the CUDA build of `torch` from pytorch.org if using an NVIDIA GPU. No `timm` package is required.)*

### Run the Pipeline

```bash
# Track A — Image-to-URL similarity check
python autocheck.py

# Stage 0 — Extract immutable OCR line pool
python run_complete_pipeline.py --inputs 03

# Stage 1 — 5-specialist 2-phase block grouping
python specialist_blocks_pipeline.py --save-compare

# Stage 1.5 — Launch local human review studio (http://127.0.0.1:8765) & export Stage 2 datasets
python block_editor.py
```

Inside `block_editor.py`, click **Export DKIE** to write `exports/label_studio_stage1.json` and `exports/dkie_blocks_layoutlm.jsonl` (with both block-local `bboxes` and full-page `page_bboxes`). Run `--help` on any Stage 0/1/1.5 script for custom directory flags.

---

## Verified Metrics

- **Track A (`Dataset_final_Results.xlsx`):** 919 rows · **697** downloaded `OK` · **693** matched ≥50% (**99.43%** of `OK`, median `86.68%`).
- **Track B (RTX 2050, 4 GB VRAM):** **923** images processed at **~1.99 s/image** (**~26× faster** than the abandoned `granite-vision-4.1-4b-GGUF` VLM Set-of-Mark baseline, which threw 81 HTTP 500 errors and wiped all 59 lines on `Amazon_100.jpg`).
- **Stage 0 `03_first100` summary:** [dataset_summary.json](pipeline_logs_100/dataset_summary.json) (100 images, 928 blocks, 13 dewarped, 3 outliers in [review_queue.jsonl](pipeline_logs_100/review_queue.jsonl)).

---

## Repository Contents

| Path | Purpose |
| --- | --- |
| [DOCUMENTATION.md](DOCUMENTATION.md) | Full handbook: PLBR/SRE theory, schemas, benchmarks & audit notes |
| [autocheck.py](autocheck.py) | Track A: Full-resolution RGB pixel URL verification |
| [run_complete_pipeline.py](run_complete_pipeline.py) | Stage 0: EXIF fix, dewarp, 2-stage CLAHE RapidOCR & PP-DocLayout |
| [specialist_blocks_pipeline.py](specialist_blocks_pipeline.py) | Stage 1: 5-specialist 2-phase GPU-safe block grouping |
| [block_editor.py](block_editor.py) | Stage 1.5: Local review studio & Stage 2 exporter |
| `docs/images/` | Curated progression & case-study images |
| `Dataset_Image_URL_.xlsx`, `Dataset_final_Results.xlsx` | Track A input sheet & final verified output workbook |
| `pipeline_logs_100/` | `03_first100` summary & outlier queue |

*Bulk images, generated JSONs, `exports/`, `*.zip`, `.venv_local/`, `*.pptx`, copyrighted `*.pdf` papers, obsolete intermediate `.xlsx` files, and personal files are excluded via [.gitignore](.gitignore).*
