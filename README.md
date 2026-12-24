# Product Back-Label DKIE & Image Verification Pipeline

Local pipeline for verifying product image URLs and extracting class-agnostic text blocks from back-label photos for semi-supervised DKIE experiments (PLBR, *IEEE TKDE 2024* and SRE, *Information Processing & Management 2026*). Designed to stay within 4 GB VRAM (tested on an RTX 2050).

For full background, schemas, benchmarks, and notes, see [DOCUMENTATION.md](DOCUMENTATION.md).

---

## Pipeline Overview

The project has two separate tracks: Track A checks whether local images match their source URLs, and Track B extracts and reviews text blocks before exporting training data. Stage outputs are saved as JSON so later stages never re-run OCR or alter recognized text.

![Product Back-Label DKIE & URL Verification Pipeline](docs/images/pipeline_overview.png)

---

## Track A: Image-to-URL Check (`autocheck.py`)

Runs independently of the OCR/DKIE pipeline to check local product photos against the `Source URL` column in `Dataset_Image_URL_.xlsx`.

![Track A autocheck.py Flowchart](docs/images/autocheck_flow.png)

1. **Load & Slice (`main`):** Reads sheet `Dataset` from `Dataset_Image_URL_.xlsx`, finds `START_FILENAME` (`"Amazon_1.jpg"`), and slices from that row onward.
2. **Pre-check (`compare_row`):** Returns `Missing URL` if `Source URL` is blank, or `Missing Local File` if the file is not in `IMAGES_FOLDER` (`./03`), skipping any HTTP call.
3. **Full-resolution loading in RAM:** Reads the local file with `cv2.imread(..., cv2.IMREAD_COLOR)` and fetches the online image with `requests.get()` (Chrome `User-Agent`, `TIMEOUT = 20` s), decoding bytes directly with `np.frombuffer` + `cv2.imdecode`. Unreadable files are recorded as `Unreadable Local Image` or `Unreadable Online Image`.
4. **RGB pixel comparison (`compare_pixels_full_res`):** If the two images have different dimensions, the smaller one is upscaled with `cv2.INTER_CUBIC` to match `(max(w1, w2), max(h1, h2))` so nothing is downscaled. Both images are cast to `np.float32` and compared across RGB channels:

   $$\text{Similarity (\%)} = \left(1 - \frac{\text{mean}(|\text{img}_1 - \text{img}_2|)}{255.0}\right) \times 100$$

   Rows scoring `>= 50.0` (`THRESHOLD`) are marked `Match (>=50%) = True`.
5. **Parallel execution & output:** Uses `ThreadPoolExecutor(max_workers=10)` with a `tqdm` progress bar. Per-row `try/except` logs download/processing errors without stopping the run, then writes `Dataset_final_Results.xlsx`.
6. **Why full-res RGB diff:** Exact byte hashing (SHA-256) fails whenever websites resize or re-encode an image, while `phash` shrinks images to `32x32` and loses small label text (unrelated images often score 45–55%). Close the output Excel file before running to avoid `PermissionError` locks.

Verified results in `Dataset_final_Results.xlsx` (919 rows): `OK`: 697 (693 `TRUE` >=50%, 4 `FALSE` <50%; min 36.73%, median 86.68%, mean 84.98%, max 100.00%), `Missing URL`: 193, `HTTPError`: 13, `InvalidSchema`: 9, `Unreadable Online Image`: 4, `MissingSchema`: 2, `ConnectionError`: 1.

---

## Stage 0 OCR Phases & Stage 1 Five Specialists

![Stage 0 OCR Phases & Stage 1 Five-Specialist Architecture](docs/images/ocr_specialists_detail.png)

### Stage 0: OCR Internals (`run_complete_pipeline.py`)

Uses OpenCV + RapidOCR (DBNet + SVTR via ONNX Runtime) + Paddle PP-DocLayout to build the raw OCR pool:

1. **Orientation fix (`load_upright_image`):** Applies `ImageOps.exif_transpose()` and converts to RGB so rotated phone photos are upright before any coordinate math.
2. **Pass 1 — full-frame RapidOCR:** Runs RapidOCR (`Det.box_thresh=0.30`, `Det.thresh=0.22`, `Det.unclip_ratio=1.75`, `Det.limit_side_len=1280`, `Global.text_score=0.25`). Images with `min_side < 720` are bicubic-upscaled up to `2.0x`. Lines under `min_ocr_conf` (`0.28`) are dropped.
3. **Text-ROI crop:** Wraps Pass 1 boxes with padding (`pad_x = max(32, 18% width)`, `pad_y = max(36, 24% height)`) to cut out empty background.
4. **Curve dewarping (`estimate_and_dewarp_crop`):** Runs `GaussianBlur(5x5)` -> `Canny(40, 120)`, closes horizontally with an elliptical `(17, 3)` kernel, removes vertical strokes with a `(1, 12)` open, and fits quadratic baselines ($y = a(x - x_{\text{mid}})^2 + b(x - x_{\text{mid}}) + c$) to wide horizontal components (`w >= 0.45 * crop_w`, `RMSE <= 2.2`). If at least 2 curves share curvature sign (`>= 65%`) with deflection between `4` and `34` px, `cv2.remap` (`INTER_CUBIC`, `BORDER_REPLICATE`) flattens the crop.
5. **Pass 2 — zoomed + CLAHE OCR:** Runs when the crop was dewarped, covers `< 72%` of the frame, or `min(width, height) < 900`. Upscales up to `2.4x` (`min_target_side = 960`), applies CLAHE (`clipLimit=2.6`, `tileGridSize=(8, 8)`) on the CIELAB `L` channel to boost faded/glare-washed print without shifting colors, re-runs RapidOCR at `max(0.24, min_ocr_conf - 0.04)`, and projects polygons back to raw image coordinates (`unwarp_poly_points`).
6. **Deduplication & baseline layout (`deduplicate_ocr_lines` + `run_rapidlayout_zoomed`):** Merges Pass 2 + Pass 1, ranks by `len(text) * 0.1 + confidence`, removes duplicates with `IoU > 0.50` or minor-box overlap `> 0.65`, runs PP-DocLayout (`PP_DOCLAYOUT_PLUS_L` fallback order), and writes JSON atomically (`*.json.tmp -> os.replace`). Stage 1 discards these baseline block boxes and re-groups only the raw OCR lines.

### Stage 1: Five Specialists (`specialist_blocks_pipeline.py`)

Runs in two sequential GPU phases per chunk (`--chunk-size 150` default) so vision models unload completely before the language model loads.

#### Phase 1 — Vision Specialists (~1.2 GB peak VRAM)

1. **OpenCV Structural Panelizer (CPU):**
   - *Halo CIELAB sampling (`attach_pixel_features`):* Masks out `[x0, y0, x1, y1]` and takes the median color of an outer ring (`pad = clamp(0.30 * bh, 3, 8)`) for `bg_lab`, plus `fg_lab`, HSV saturation, left-prefix ink ratio (`prefix_bold` for bold lead-ins like `Dosage:`/`Zutaten:`), and midline ink crossings (`xings` to separate text from glare streaks).
   - *Dividers (`detect_cv_dividers`):* Combines adaptive-thresholded morph opens with `Sobel-Y` edges for both printed lines and color-card boundaries.
   - *2D splitting (`split_panels_2d`):* Splits horizontal color jumps (`delta E >= 24.0`, gap `>= max(4 px, 0.45 * med_h)`), vertical dividers (`crossers <= 1`), and gutters. For two-bottle photos with a bridging seller watermark (`1 <= min_cov <= 3` and `1-3` lines near top `<= 36%` or bottom `>= 68%`), it peels those bridging lines first before recursing. `is_table_value_column` vetoes vertical cuts that would split nutrition labels from numbers (`avg_row_words < 4.2`, row alignment `>= 50%`, numeric/unit ratio `>= 55%`).
2. **RapidOCR Immutable Line Pool (Input):** Reads verbatim strings, confidences, and 4-point pixel polygons from Stage 0 JSONs (old block boxes discarded) and deduplicates at `IoU > 0.70`.
3. **Microsoft Table-Transformer (`microsoft/table-transformer-detection`):** PubTables-1M table detector pinned with `revision="no_timm"` to avoid `timm` dependency issues on Python 3.13. Thresholded at `0.55` on crops and `0.58` (`+0.15` priority) when merged with Docling boxes.
4. **IBM Docling Dual Layout Ensemble:** `docling-project/docling-layout-heron-101` (RT-DETRv2, ResNet-101) and `docling-project/docling-layout-egret-xlarge` (D-FINE). Handles global ROI `picture` noise pruning (`>= 0.45`, overlap `>= 0.55`, protecting digits/units/prices/dates/URLs via `PROTECTED_TEXT_RE`), re-queries multi-panel crops (`18 px` padding) for better resolution on small text, and runs a 3-way table sweep (`extract_locked_tables`, `delta E <= 24.0`) pulling in headers above (`<= 2.0 * med_h`), detached right-side values, and footnotes below (`*Reference Intake`, `NRV`, `RDA`, `<= 2.2 * med_h`) while stopping at `TABLE_STOP_RE`.

After Phase 1 completes a chunk, `vision.unload()` frees detector references and runs `gc.collect()` + `torch.cuda.empty_cache()`.

#### Phase 2 — Language Specialist (FP32) & Assembly

5. **Multilingual mDeBERTa-v3 NLI (`MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`):** Covers 100 languages to split stacked prose blocks with zero gap:
   - Hard pre-splits run first on background shift (`delta E >= 19.0`), horizontal rules, large vertical gaps (`> max(1.35 * med_h, 3.1 * med_vgap)`), and Docling box disagreement (`same_p == 0.0`). Address sub-keys and continuation lines suppress false splits.
   - Loaded in **FP32** because DeBERTa-v3 disentangled attention can overflow/underflow into `NaN` in FP16.
   - Compares 2-line lookbehind vs. 2-line lookahead windows (`max_length=192`, `batch_size=28`) against 7 packaging role hypotheses using a 2-class `[contradiction, entailment]` softmax (omitting `neutral`). Splits when roles differ and `c_curr >= 0.58` (with `c_prev >= 0.45`, colon/bold prefix `>= 1.18`, or `TABLE_STOP_RE`), or on explicit `TABLE_STOP_RE` with `c_curr >= 0.45`.
   - Internal roles are used only as split triggers and are never saved to JSON.

Orphan headings (`<= 4` words, `delta E < 16.0`) re-pair with the block below. Blocks are grouped into visual rows, sorted via recursive XY-Cut (`xy_cut_order_blocks`), fitted with `cv2.minAreaRect` quads (axis-aligned when `|angle| < 1.2°`), and saved atomically (`*.json.tmp -> os.replace`).

---

## Sample Outputs (Raw Image to Final Blocks)

### `Amazon_1.jpg` (22 -> 12 -> 7 verified blocks, 96.56% URL match)

| Raw Image | Stage 0 OCR (22 blocks) | Final Verified (7 blocks) |
| :---: | :---: | :---: |
| ![Raw Amazon_1](docs/images/01_raw_Amazon_1.jpg) | ![Stage 0 Amazon_1](docs/images/02_stage0_Amazon_1_blocks.jpg) | ![Verified Amazon_1](docs/images/03_stage1_Amazon_1_blocks.jpg) |

![Amazon_1 Stage 0 vs Stage 1 Compare](docs/images/04_compare_Amazon_1.jpg)

### `Amazon_100.jpg` (Multilingual label: 26 -> 18 blocks, 74.58% URL match)

![Amazon_100 Stage 0 vs Stage 1 Compare](docs/images/04_compare_Amazon_100.jpg)

More examples: [Amazon_101 (tilted rotated boxes)](docs/images/case_Amazon_101_compare.jpg) | [Ebay_170 (curved bottle & watermark pruning)](docs/images/case_Ebay_170_compare.jpg) | [Ebid_156 (dual-bottle watermark peeling)](docs/images/case_Ebid_156_compare.jpg)

---

## Setup & Basic Usage

Requires Python 3.10+ (tested on 3.13). A CUDA GPU is recommended for Stage 1 (CPU works with `--cpu`).

```bash
git clone https://github.com/tejas25csz0008/Risabh_intern_Dec26.git
cd Risabh_intern_Dec26

python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\Activate.ps1     # Windows PowerShell

pip install torch transformers pillow opencv-python numpy pandas openpyxl requests tqdm rapidocr rapid-layout
```

*(Install the CUDA build of `torch` from pytorch.org if using an NVIDIA GPU. No `timm` package is needed.)*

```bash
# Track A — check local images against URLs in Dataset_Image_URL_.xlsx
python autocheck.py

# Stage 0 — extract raw OCR line JSONs
python run_complete_pipeline.py --inputs 03

# Stage 1 — 5-specialist two-phase block grouping
python specialist_blocks_pipeline.py --save-compare

# Stage 1.5 — local review UI (http://127.0.0.1:8765) and Stage 2 exporter
python block_editor.py
```

Inside `block_editor.py`, click **Export DKIE** to generate `exports/label_studio_stage1.json` and `exports/dkie_blocks_layoutlm.jsonl` (block-local `bboxes` and full-page `page_bboxes`). Pass `--help` to any Stage 0/1/1.5 script for custom paths.

---

## Results Summary

- **Track A (`Dataset_final_Results.xlsx`):** 919 rows, 697 `OK`, 693 matched >=50% (99.43% of `OK`, median 86.68%).
- **Track B (RTX 2050, 4 GB VRAM):** 923 images processed at ~1.99 s/image (~26x faster than an earlier `granite-vision-4.1-4b-GGUF` VLM Set-of-Mark attempt that hit 81 HTTP 500 errors and dropped all 59 lines on `Amazon_100.jpg`).
- **Stage 0 `03_first100` log:** [dataset_summary.json](pipeline_logs_100/dataset_summary.json) (100 images, 928 blocks, 13 dewarped, 3 outliers in [review_queue.jsonl](pipeline_logs_100/review_queue.jsonl)).

---

## Repository Contents

| Path | Description |
| --- | --- |
| [DOCUMENTATION.md](DOCUMENTATION.md) | Full notes: PLBR/SRE theory, internal details, schemas, and audit log |
| [autocheck.py](autocheck.py) | Track A: RGB pixel URL comparison |
| [run_complete_pipeline.py](run_complete_pipeline.py) | Stage 0: EXIF fix, dewarp, 2-stage CLAHE RapidOCR, PP-DocLayout |
| [specialist_blocks_pipeline.py](specialist_blocks_pipeline.py) | Stage 1: 5-specialist two-phase block grouping |
| [block_editor.py](block_editor.py) | Stage 1.5: local web review tool and Stage 2 exporter |
| `docs/images/` | Diagrams and sample pipeline images |
| `Dataset_Image_URL_.xlsx`, `Dataset_final_Results.xlsx` | Track A input and final output Excel files |
| `pipeline_logs_100/` | Sample Stage 0 summary and review queue |

Raw image folders, generated JSONs, `exports/`, `*.zip`, `.venv_local/`, `*.pptx`, copyrighted `*.pdf` papers, obsolete intermediate `.xlsx` files, and personal files are excluded via [.gitignore](.gitignore).
