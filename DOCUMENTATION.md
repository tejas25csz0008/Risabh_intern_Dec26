# Product Back-Label DKIE & Image Verification Documentation

**Workspace:** `iit ropar internship`  
**Last Updated:** December 23, 2026  
**Scope:** End-to-end documentation unifying two project workstreams:
1. **Track A — Dataset Image-to-URL Verification (`autocheck.py`)** *(from Gemini conversation "Comparing Image Files")*
2. **Track B — Semi-Supervised DKIE Research Architecture & Local Two-Phase Block Extraction Pipeline** *(from "Product Back Label Annotation Guide")*

All file counts, CLI flags, thresholds, metrics, and schemas below have been cross-checked directly against the live workspace scripts, logs, Excel spreadsheets, exported datasets, and bundled research papers.

---

## Table of Contents

1. [Project Overview & Architecture](#1-project-overview--architecture)
2. [Why Pipeline Ordering Is Mandatory](#2-why-pipeline-ordering-is-mandatory)
3. [Research Foundation: PLBR & SRE for CMSS DKIE](#3-research-foundation-plbr--sre-for-cmss-dkie)
4. [Track A: Image-to-URL Verification (`autocheck.py`)](#4-track-a-image-to-url-verification-autocheckpy)
5. [Track B: Local Block Extraction & Review Pipeline](#5-track-b-local-block-extraction--review-pipeline)
   - [5.1 Design Philosophy: Immutable OCR & MITM Contracts](#51-design-philosophy-immutable-ocr--mitm-contracts)
   - [5.2 Stage 0: High-Res OCR Pool (`run_complete_pipeline.py`)](#52-stage-0-high-res-ocr-pool-run_complete_pipelinepy)
   - [5.3 Stage 1: 5-Specialist Block Grouping (`specialist_blocks_pipeline.py`)](#53-stage-1-5-specialist-block-grouping-specialist_blocks_pipelinepy)
   - [5.4 Stage 1.5: Human-in-the-Loop Outlier Review (`block_editor.py`)](#54-stage-15-human-in-the-loop-outlier-review-block_editorpy)
   - [5.5 Stage 2: Downstream DKIE Exports (`exports/`)](#55-stage-2-downstream-dkie-exports-exports)
   - [5.6 Visual End-to-End Pipeline Walkthrough (Raw Image → Final Outcome)](#56-visual-end-to-end-pipeline-walkthrough-raw-image--final-outcome)
6. [Operational Runbooks (Windows PowerShell 5.1)](#6-operational-runbooks-windows-powershell-51)
7. [Data Schemas & Workspace Inventory](#7-data-schemas--workspace-inventory)
8. [Troubleshooting, Gotchas & Known Workspace State](#8-troubleshooting-gotchas--known-workspace-state)
9. [Standalone / Auxiliary Scripts](#9-standalone--auxiliary-scripts)
10. [Sources & References](#10-sources--references)

---

## 1. Project Overview & Architecture

This project builds and verifies a **product back-label dataset** (Amazon, eBay, and Ebid product photos) for **semi-supervised Document Key Information Extraction (DKIE)** research, designed to benchmark **PLBR** (*IEEE TKDE*, 2024) and **SRE** (*Information Processing & Management*, 2026) under resource-constrained local hardware (**NVIDIA RTX 2050, 4 GB VRAM**, Windows PowerShell 5.1).

```mermaid
flowchart TD
    subgraph TrackA["Track A: Source Provenance Verification"]
        XLSX["Dataset_Image_URL_.xlsx (919 rows)"] --> AC["autocheck.py (Full-Res RGB Pixel Diff)"]
        IMG03["03/ (923 product photos)"] --> AC
        AC --> RES["Dataset_final_Results.xlsx (693 TRUE / 226 FALSE)"]
    end

    subgraph TrackB["Track B: Local Two-Phase DKIE Block Pipeline"]
        IMG03 --> S0["Stage 0: run_complete_pipeline.py (EXIF + CLAHE + RapidOCR)"]
        S0 --> C0["MITM Contract 1: final_blocks_json/ (Immutable OCR Line Pool)"]
        C0 --> P1["Stage 1 Phase 1: Vision Specialists (~1.2 GB VRAM)"]
        IMG03 --> P1
        P1 --> UH["Unload Vision Models + gc.collect() + empty_cache()"]
        UH --> P2["Stage 1 Phase 2: mDeBERTa-v3 XNLI (FP32, 100 languages)"]
        P2 --> ASM["XY-Cut Ordering + cv2.minAreaRect + Atomic JSON Write"]
        ASM --> C1["MITM Contract 2: specialist_blocks_json/ + previews"]
        C1 --> S15["Stage 1.5: block_editor.py (http://127.0.0.1:8765)"]
        C0 -. "Dual-pool raw OCR recovery (L)" .-> S15
        S15 --> C2["MITM Contract 3: manually_verified JSONs"]
        C2 --> E1["exports/label_studio_stage1.json (Stage 2 BIO tagging)"]
        C2 --> E2["exports/dkie_blocks_layoutlm.jsonl (8,627 blocks)"]
        E2 --> BM1["Benchmark A: PLBR (Closed-Set SSL)"]
        E2 --> BM2["Benchmark B: SRE (Class-Missing SSL)"]
    end
```

---

## 2. Why Pipeline Ordering Is Mandatory

Product back labels combine dense multi-column layouts, borderless nutrition tables, curved bottles, glare, dual-bottle eBay shots, and tightly stacked prose with zero vertical gap. Running stages out of order causes systematic failure modes:

| Out-of-Order Anti-Pattern | Failure Mode | How the Mandated Order Prevents It |
| --- | --- | --- |
| **NLI before Table Lock** | Sentence-level NLI splits borderless nutrition/supplement table rows into fragmented prose blocks and detaches footnotes. | OpenCV panelizer + Table-Transformer + Docling lock tables atomically in Phase 1 before NLI ever sees remaining prose. |
| **Unpaneled Neural Layout** | Feeding a full 2-column or 2-bottle photo into layout detectors merges left/right prose across vertical dividers or shrinks small print. | `split_panels_2d()` separates banners, columns, and dual bottles first; Vision specialists re-query each panel crop at higher effective resolution. |
| **Skipping Stage 1 (512-token overflow)** | Feeding an entire densely packed back label straight into LayoutLMv3/BROS exceeds the 512-token context limit and truncates bottom text (warnings, footnotes, addresses). | Two-stage granularity splits pages into clean blocks/panels first (Stage 1), keeping Stage 2 entity/relation extraction inside token budgets. |
| **Re-running OCR inside grouping/UI** | Mutating OCR strings or polygons across experiments breaks provenance and silently invents text. | Stage 0 writes immutable OCR lines and 4-point polygons once; Stages 1 and 1.5 only group, recover, or split references. |

**Mandated sequence:** `OCR (Stage 0)` → `OpenCV Panelizer` → `Vision Table Lock & Noise Prune` → `mDeBERTa-v3 NLI (Phase 2)` → `Human Outlier Review (Stage 1.5)` → `Clean Block Export (Stage 2)`.

---

## 3. Research Foundation: PLBR & SRE for CMSS DKIE

Both papers come from the same research lineage (**Pengcheng Guo et al., Xi'an Jiaotong University**) and address progressively harder semi-supervised DKIE regimes.

### 3.1 Why Product Back Labels Need CMSS DKIE

- **Closed-set illusion:** Standard pseudo-labeling SSL methods (FixMatch, FlexMatch, FreeMatch) assume labeled data $D_L$ and unlabeled data $D_U$ share the exact same label space. On real packaging back labels, rare fields (unit codes, country of origin, allergen warnings, prescription pointers) often have **zero labeled training examples**.
- **Comparison of problem formulations:**
  - **Open-Set SSL:** Rejects unseen tokens into a catch-all "unknown/outlier" bucket.
  - **Novel Class Discovery (NCD):** Assumes unlabeled samples have zero overlap with labeled classes.
  - **Class-Missing Semi-Supervised (CMSS) DKIE:** Must simultaneously preserve accuracy on known head classes ($C_L$) **and** discover/classify unseen minority tail classes ($C_U$) inside the combined evaluation space $C_N = C_L \cup C_U$.
- **The hidden representation trap (two coupled distortions):**
  1. **Head-to-tail collapse (minority bias):** High-density known classes dominate gradients and pull sparse unknown representations toward known decision boundaries.
  2. **Syntactic/visual aliasing:** Entities with BIO tags (`B-HEADER` vs. `I-HEADER`) share fonts, coordinates, and local context, causing naive visual or $k$-NN graphs to draw false cross-boundary edges.

### 3.2 PLBR (*IEEE TKDE*, Vol. 36, No. 12, Dec 2024)

**Paper:** *PLBR: A Semi-Supervised Document Key Information Extraction via Pseudo-Labeling Bias Rectification* (`10.1109/TKDE.2024.3443928`)  
**Scope:** Closed-set PSSL addressing context dependency, high intra-class variance, and low inter-class variance with rare labels.

- **Dual-head decoupling ($\Phi_{\text{cls}}$ vs. projection head $g$):** Separating the linear classifier from a nonlinear projection head allows contrastive alignment to reshape representation geometry without distorting calibrated class logits.
- **Asymmetric augmentations + EMA teacher:** Weak augmentation (**Synonym Replacement**, $\text{Aug}_w$) anchors semantic/layout structure for pseudo-labels; strong augmentation (**Random Insertion**, $\text{Aug}_s$) enforces invariance under token perturbations.
- **SMBR (Similarity Matrix Bias Rectification):** Combines labeled-pseudo similarity $W^{lp} = P^T \cdot L$ and labeled-unlabeled similarity $W^{lu} = P^T \cdot U$ using a random blending factor:
  $$W = \alpha W^{lp} + (1 - \alpha) W^{lu}, \qquad \alpha \sim \text{Gamma}(\beta, \beta)$$
  *(Note: the PLBR paper Eq. (4) defines $\alpha \sim \text{Gamma}(\beta, \beta)$; Conversation 2 notes $\beta = 0.6$ as the configured value.)*  
  Normalizing via the symmetric graph Laplacian $W_{\text{sys}} = D^{-1/2} L D^{-1/2}$ *(referred to as $D^{-1/2} W D^{-1/2}$ in Conversation 2 notes; Eq. (5) of the published paper uses $L$)* acts as a relational denoiser when producing guided pseudo-labels $\tilde{L} = L \cdot W_{\text{sys}}$, preserving inter-class ambiguity instead of locking in overconfident early mistakes.
- **DBAA (Dual Branch Adaptive Alignment):**
  - **Intra-class branch:** Maintains per-class momentum queues $Q = \{Q_c\}_{c=1}^{C}$ and restricts gradient flow to the strongly augmented EMA branch to reduce GPU memory while weighting similarities with $W^c = \exp(-\text{sort}(S^c) / \varepsilon)$.
  - **Inter-class branch:** Applies weighted contrastive loss over projection outputs $H_w, H_s$ with $W_b = \exp(-\text{sort}(S) / \varepsilon)$ to push distinct classes apart.
- **Total objective:** $\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{sup}} + \mathcal{L}_{\text{un}} + \lambda \mathcal{L}_{\text{dbaa}}$ with $\lambda = 0.2$ and temperatures $\varepsilon = T = 0.05$.
- **Paper benchmarks & datasets:** CORD (800/100/100 receipts, 30 fields across 4 categories), FUNSD (149/50 forms, 4 entity types), and XFUND (7 languages, 1,393 forms). Outperforms prior SOTA by **2.11%–2.53% F1** on FUNSD and **2.09%–2.49% F1** on CORD under rare-label splits (5% and 10%).

### 3.3 SRE (*Information Processing & Management*, Vol. 63, 2026)

**Paper:** *Class-Missing Semi-supervised Document Key Information Extraction via Synergistic Refinement Estimation* (`10.1016/j.ipm.2025.104335`)  
**Scope:** CMSS DKIE using **LayoutLMv3** as the shared multimodal feature extractor $\mathcal{F}$.

- **PPE (Progressive Prototype Estimation):**
  - Combines **Adaptive Debiased Prototypes (ADP)**, **Prototype Distance Measurement (PDM)**, and **GMM-style clustering** so unlabeled clusters can seed candidate unknown prototypes instead of collapsing into $C_L$.
  - Applies log-prior adjustment $w = \log P(X_{\text{filter}})$ inside cross-entropy and sample reweighting $r_i = \bigl(\nu + T(1 - p(l \mid \mathcal{A}_s(x_i^u)) + R)\bigr)^{-1}$ (stabilized with $\nu = 10^{-5}$) to counteract majority-class dominance.
- **SR (Synergistic Refinement — Consensus → DTHR → SC):**
  - Starts from cross-view affinity graphs ($z^{ws}, z^{sw}$) and classifier/projection graphs ($G_{\text{cls}}, G_{\text{pro}}$).
  - **DTHR (Dynamic Threshold Hash Rectification):** Adapts edge retention to local neighborhood density instead of imposing a fixed global $k$-NN cutoff.
  - **SC (Structural Calibration):** Uses local neighborhood cohesion to prune noisy cross-type links between fine-grained classes.
- **Joint objective:** $\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{sup}} + \mathcal{L}_{\text{un}} + \beta \mathcal{L}_{\text{mul}}$ where $\mathcal{L}_{\text{mul}} = \gamma \mathcal{L}_{\text{cls}}^{\text{con}} + (1 - \gamma) \mathcal{L}_{p}^{\text{con}}$, with **$\beta = 0.2$**, **$\gamma = 0.5$**, and **$\nu = 10^{-5}$**.
- **Published CMSS results (SRE Table 2 — 5% labeled, mean F1 ± std across 5 runs, LayoutLMv3):**

| Method | CORD (Known / Unknown / All) | FUNSD (Known / Unknown / All) | EPHOIE (Known / Unknown / All) |
| --- | --- | --- | --- |
| Fully-supervised | 94.38±1.33 / 63.57±1.02 / 94.12±1.21 | 93.03±0.79 / 63.88±0.53 / 90.71±0.45 | 99.38±0.53 / 97.87±0.33 / 98.78±0.41 |
| MetaGCD (prev. best NCD/GCD) | 84.32±0.41 / 44.78±1.56 / 82.14±0.65 | 47.12±0.36 / 33.43±0.32 / 46.24±0.52 | 78.98±0.27 / 75.55±0.48 / 78.36±0.48 |
| **SRE (Ours)** | **86.17±0.31 / 48.15±0.32 / 84.35±0.26** | **62.14±0.32 / 40.34±0.16 / 60.82±0.22** | **82.48±0.23 / 78.92±0.37 / 81.34±0.37** |

- **Ablation takeaway (SRE Table 3):** Individual components help incrementally, but the largest jump in both *Known* and *Unknown* F1 occurs only when **PPE, DTHR, SC, and multi-granularity contrastive learning (ML)** run together — demonstrating they are mutually reinforcing. *(Note: the published PDF Table 3 swaps the FUNSD and CORD column headers relative to Table 2; Table 2 values above are the authoritative dataset scores.)*

### 3.4 Shared Training Regime & Packaging Dataset Guidelines

- **Published optimizer recipe (both PLBR & SRE):** Adam optimizer, `lr = 2e-5`, `weight_decay = 1e-2`, `batch_size = 8`, `80` epochs, `15`-epoch linear warmup followed by cosine decay.
- **Two-stage annotation granularity:** Stage 1 isolates blocks/panels (preventing truncation and leakage); Stage 2 handles fine-grained BIO spans and entity links inside blocks.
- **Frequency-driven CMSS splits:** Define $C_L$ vs. $C_U$ strictly by empirical corpus frequency rather than arbitrary guesses, and slice test F1 by **Stage 1 visual attributes** (flat vs. curved/crinkled, print vs. dot-matrix stamp, glare vs. clean, Food vs. Cosmetics vs. Pharma).
- **SKU-level split hygiene:** Group photos by product SKU across train/unlabeled/test splits so near-identical packaging fronts/backs cannot leak between splits.

---

## 4. Track A: Image-to-URL Verification (`autocheck.py`)

### 4.1 Purpose & Input Dataset

Verify whether local product photos stored in `./03` match their corresponding online `Source URL` entries recorded in [Dataset_Image_URL_.xlsx](Dataset_Image_URL_.xlsx).

- **Workbook:** `Dataset_Image_URL_.xlsx` (sheet: `Dataset`)
- **Columns:** `Serial No.`, `Filename`, `Source URL`, `Comment`
- **Verified dataset profile:** **919** non-empty data rows (1,000 raw Excel XML rows including 81 trailing empty rows), all `.jpg` filenames (**`Amazon_`: 469**, **`Ebay_`: 321**, **`Ebid_`: 129**), **193** missing `Source URL` entries, and **623** missing `Comment` entries.
- **Key indices:** `Amazon_1.jpg` starts at row 1 (Serial No. 1); `Ebay_155.jpg` starts at Serial No. 608 / row 608 (`Status = Missing URL`; 312 rows from `Ebay_155.jpg` through the end, including `Ebid_*` rows). An optional filter comment (`df[df["Filename"].str.strip().str.startswith("Ebay_")]`) was provided in Conversation 1 if excluding `Ebid_*` is ever desired.
- **Archive nesting note:** Because `03/` was extracted from `03-20261214T074704Z-1-001.zip`, Windows sometimes creates `./03/03`. In this workspace, images sit directly in `./03` (923 files), so `IMAGES_FOLDER = "./03"` is correct.

### 4.2 Method Evolution (Conversation 1)

| Iteration | Approach | Why It Changed |
| --- | --- | --- |
| **1. Manual / SHA-256** | Diffchecker visual overlay or `Get-FileHash -Algorithm SHA256` | Websites re-encode/resize images (e.g., `.jpg` → `.webp`) and strip metadata, breaking exact byte checks; manual checking does not scale to 919 rows. |
| **2. Perceptual Hash (`phash`)** | `imagehash.phash` (64-bit fingerprint), `Similarity = (1 - Hamming/64) × 100`, 50% threshold, `MAX_WORKERS = 10` | Fast batch baseline (used for `Dataset_Image_URL_Results.xlsx` and `Dataset_Ebay155_Results.xlsx`), but downscales images to 32×32, losing fine text/ingredient differences. Unrelated images also score **45%–55%** by chance, risking false positives at a 50% threshold (75%–80% recommended if reusing `phash`). |
| **3. Full-Res SSIM + SIFT** | Grayscale full-res SSIM (bicubic upscaling smaller image, 60% weight) + SIFT/FLANN KDTree (`trees=5`, `checks=50`) with Lowe's ratio test `0.75` (40% weight), `MAX_WORKERS = 6` | High precision without downscaling (high SIFT + lower SSIM flags cropped matches), but heavier CPU/RAM usage and three output metrics (`SSIM (%)`, `SIFT Match (%)`, `Similarity (%)`) when only a single good-match score was needed. |
| **4. Full-Res RGB Pixel Diff *(current on disk)*** | OpenCV color (`IMREAD_COLOR`), bicubic upscaling of the smaller image (`cv2.INTER_CUBIC`), float32 mean absolute pixel difference across RGB channels | Single intuitive similarity score without downscaling, minimal dependencies (`opencv-python`, `numpy`, `pandas`, `openpyxl`, `requests`, `tqdm`), and fast parallel execution. |

### 4.3 Current Implementation (`autocheck.py`)

[autocheck.py](autocheck.py) computes:

$$\text{Similarity (\%)} = \left(1 - \frac{\text{mean}\bigl(|\text{img}_1 - \text{img}_2|\bigr)}{255.0}\right) \times 100$$

- **No downscaling:** If image dimensions differ, the smaller image is upscaled via `cv2.INTER_CUBIC` to `(max(w1, w2), max(h1, h2))` before subtraction in `np.float32` (preventing uint8 underflow/wrap-around).
- **In-memory decoding:** Online images are fetched via `requests.get()` with a desktop Chrome `User-Agent` header, converted with `np.frombuffer(..., np.uint8)`, and decoded directly in RAM via `cv2.imdecode(..., cv2.IMREAD_COLOR)`.
- **Error isolation:** Rows are processed across `ThreadPoolExecutor(max_workers=10)` with `try/except`, logging structured status labels instead of halting the batch.

**Four-stage code walkthrough:**
1. **Setup & Configuration:** Defines paths, `START_FILENAME`, `THRESHOLD`, `MAX_WORKERS`, `TIMEOUT`, and Chrome `User-Agent` `HEADERS`.
2. **`compare_pixels_full_res(img1, img2)`:** Reads `(h, w)` for both BGR images, upscales the smaller image with `cv2.INTER_CUBIC` if dimensions differ, converts to `np.float32`, computes mean absolute channel difference across `[0, 255]`, and returns `round((1 - mean_diff / 255) * 100, 2)`.
3. **`compare_row(row)`:** Early-exits on `Missing URL` or `Missing Local File`; loads local image with `cv2.imread(..., IMREAD_COLOR)`; streams online bytes into RAM via `np.frombuffer` + `cv2.imdecode`; catches `requests.RequestException` (`Download Error: <Type>`) and generic exceptions (`Processing Error: <Type>`).
4. **`main()`:** Loads sheet `Dataset`, slices from `START_FILENAME` onward via `df.loc[matches[0]:]`, executes rows concurrently with `tqdm` progress bar (~97 s total for 919 rows in Conversation 1), appends `Similarity (%)`, `Match (>=50%)`, and `Status`, writes `OUTPUT_EXCEL`, and prints `df["Status"].value_counts()`.

**Configuration constants in [autocheck.py](autocheck.py):**

| Constant | Current Value | Notes |
| --- | --- | --- |
| `INPUT_EXCEL` | `"Dataset_Image_URL_.xlsx"` | Source Excel workbook |
| `SHEET_NAME` | `"Dataset"` | Target worksheet |
| `OUTPUT_EXCEL` | `"Dataset_final_Results.xlsx"` | Exported results workbook |
| `IMAGES_FOLDER` | `"./03"` | Local folder containing `.jpg` files |
| `START_FILENAME` | `"Amazon_1.jpg"` | Slice start row (previously `"Ebay_155.jpg"`) |
| `THRESHOLD` | `50.0` | Minimum `Similarity (%)` for `Match (>=50%) = True` |
| `MAX_WORKERS` | `10` | Parallel worker threads |
| `TIMEOUT` | `20` | HTTP request timeout in seconds |

### 4.4 Verified Excel Output Results

All three output workbooks in the workspace were parsed directly to verify exact counts:

| Output File | Scope & Method | Data Rows | Status Breakdown | `Match (>=50%)` |
| --- | --- | --- | --- | --- |
| [Dataset_Image_URL_Results.xlsx](Dataset_Image_URL_Results.xlsx) | Initial run (`./images` misconfigured) | 919 | `Missing Local File`: **726**, `Missing URL`: **193** | `FALSE`: 919 |
| [Dataset_Ebay155_Results.xlsx](Dataset_Ebay155_Results.xlsx) | `Ebay_155.jpg` onward (`phash`, `./03`) | 312 | `OK`: **224**, `Missing URL`: **80**, `HTTPError`: **5**, `MissingSchema`: **2**, `UnidentifiedImageError`: **1** | `TRUE`: **200**, `FALSE`: **112** |
| [Dataset_final_Results.xlsx](Dataset_final_Results.xlsx) | `Amazon_1.jpg` onward (full-res RGB pixel diff, `./03`) | 919 | `OK`: **697**, `Missing URL`: **193**, `HTTPError`: **13**, `InvalidSchema`: **9**, `Unreadable Online Image`: **4**, `MissingSchema`: **2**, `ConnectionError`: **1** | `TRUE`: **693** (99.43% of `OK`), `FALSE`: **226** |

> **Verification Note:** The `Unreadable Online Image: 4` status in `Dataset_final_Results.xlsx` confirms it was generated by the OpenCV full-res RGB pixel script (whereas the earlier Pillow/`phash` script emitted `Processing Error: UnidentifiedImageError`).

**Deep similarity statistics for `Dataset_final_Results.xlsx` (`OK` rows, `n = 697`):**
- **Min:** `36.73%` | **Median:** `86.68%` | **Mean:** `84.98%` | **Max:** `100.00%`
- **All 4 `OK` rows scoring `< 50%` (`Match = FALSE`):** `Amazon_66.jpg` (`36.73%`), `Amazon_218.jpg` (`41.27%`), `Amazon_264.jpg` (`48.69%`), `Ebid_62.jpg` (`41.03%`).

### 4.5 Recommended Patch & Environment History (No Files Modified)

Conversation 1 identified `PermissionError: [Errno 13] Permission denied: 'Dataset_final_Results.xlsx'` when Excel or OneDrive holds a lock on the output workbook. **The live [autocheck.py](autocheck.py) is intentionally left unchanged** and writes directly to `OUTPUT_EXCEL` without a fallback. If you decide to patch it later to avoid losing a ~97-second run, wrap line 102 with:

```python
try:
    df.to_excel(OUTPUT_EXCEL, index=False)
    print(f"\nDone! Results saved to {OUTPUT_EXCEL}")
except PermissionError:
    from datetime import datetime
    fallback = f"Dataset_final_Results_{datetime.now().strftime('%H%M%S')}.xlsx"
    df.to_excel(fallback, index=False)
    print(f"\n'{OUTPUT_EXCEL}' was open/locked. Results saved to {fallback} instead.")
```

**Historical `ls_env` dependency lifecycle (Conversation 1 Turns 10 & 12):**
- Encountered `ModuleNotFoundError: No module named 'openpyxl'` when executing `autocheck.py` under `ls_env\Scripts\python.exe`; fixed with:
  ```powershell
  .\ls_env\Scripts\python.exe -m pip install openpyxl
  # Full set if others missing:
  .\ls_env\Scripts\python.exe -m pip install openpyxl opencv-python numpy pandas requests tqdm
  ```
- At Turn 12, all packages from Track A experimentation were uninstalled from `ls_env` and global Python 3.13:
  ```powershell
  .\ls_env\Scripts\python.exe -m pip uninstall -y openpyxl et-xmlfile opencv-python scikit-image imagehash pillow requests pandas numpy tqdm
  python -m pip uninstall -y openpyxl et-xmlfile opencv-python scikit-image imagehash pillow requests pandas numpy tqdm
  .\ls_env\Scripts\python.exe -m pip list
  ```
- **Current workspace status:** `ls_env/` is no longer present; `.venv_local/` is the active virtual environment for Track B. Do **not** run the uninstall list against `.venv_local/`.

---

## 5. Track B: Local Block Extraction & Review Pipeline

### 5.1 Design Philosophy: Immutable OCR & MITM Contracts

A defining design choice of this codebase is separating **text identity** (immutable OCR lines and 4-point polygons) from **block topology** (mutable grouping boxes). Every boundary acts as a **Man-in-the-Middle (MITM)** schema-validated intermediate representation (IR):

```text
Stage 0: run_complete_pipeline.py
  └─ Raw OCR lines + confidence + 4-pt pixel polygons
       │
       ▼   [ MITM Contract 1: Immutable Line Pool ]
Stage 1: specialist_blocks_pipeline.py
  └─ Panels, locked tables, NLI splits, XY-Cut order, rotated boxes
       │
       ▼   [ MITM Contract 2: Block Topology + Verification Flag ]
Stage 1.5: block_editor.py (Human-in-the-Loop)
  └─ Outlier triage, raw-line recovery (L), split/merge, manually_verified
       │
       ▼   [ MITM Contract 3: Approved Stage 1 JSON ]
Stage 2 Exporters & Training
  ├─ exports/label_studio_stage1.json (fine-grained tagging)
  └─ exports/dkie_blocks_layoutlm.jsonl (LayoutLMv3 / BROS -> PLBR & SRE)
```

**Core guarantees:**
1. **Immutable text provenance:** Later stages never re-run OCR or invent characters; every block's `content` is a deterministic join of referenced OCR lines, and bounding boxes derive strictly from their union/hull.
2. **Dual coordinate frames:** Pixel boxes (`bbox_px`), oriented quadrilaterals (`rotated_box_px`), and normalized `[0, 1000]` boxes (`bbox_1000` plus block-local `bboxes` and full-page `page_bboxes` on export) prevent reprojection drift.
3. **Reversible pruning & triage:** Dropped noise lines remain recoverable from Stage 0's raw pool inside `block_editor.py` (`L`), while `manually_verified` preserves audit state.
4. **Decoupled downstream swaps:** Stage 2 exporters consume the MITM JSON contract rather than any specific detector's internal output.

**Practical MITM rules for running slices:**
- **Verify `image_file` resolution before chaining:** Inspect one JSON inside `raw_ocr_100_json/` to confirm relative paths match the workspace root (e.g., `03_first100/Amazon_1.jpg`).
- **Namespace all derived artifacts:** Keep separate `--out-json-dir`, `--out-vis-dir`, `--compare-dir`, and `--export-dir` paths per experiment so baseline and MITM-reviewed runs never overwrite each other.
- **Pin SKU-aware splits at export:** Carry `image_file` / SKU identifiers through Stage 2 so related packaging views never leak across train, unlabeled, and test splits.
- **Optional contract linting:** Add a schema checker between `raw_ocr_100_json/` and `specialist_blocks_pipeline.py` to assert line-ID coverage, valid box bounds, and existing `image_file` paths.

### 5.2 Stage 0: High-Res OCR Pool (`run_complete_pipeline.py`)

Offline acquisition script using **OpenCV + RapidOCR (ONNX Runtime) + Paddle PP-DocLayout** (`PP_DOCLAYOUT_PLUS_L` fallback order: `PLUS_L` → `L` → `M` → `DOCLAYOUT_DOCSTRUCTBENCH` → `S`).

- **EXIF orientation fix:** Applies `ImageOps.exif_transpose()` before any geometry math so phone-captured labels are upright.
- **2-Stage zoomed CLAHE OCR:** Applies CLAHE contrast recovery (`cv2.createCLAHE(clipLimit=2.6, tileGridSize=(8, 8))`) and runs a second zoomed pass when `quad_a != 0.0` (dewarped), `crop_area < orig_w * orig_h * 0.72`, or `min(orig_w, orig_h) < 900`.
- **Stage 0 deduplication:** `deduplicate_ocr_lines()` ranks detections by `len(text) * 0.1 + confidence` and removes duplicates with `IoU > 0.50` or minor-box overlap `> 0.65`.
- **RapidOCR thresholds:** `Det.box_thresh=0.30`, `Det.thresh=0.22`, `Det.unclip_ratio=1.75`, `Det.limit_side_len=1280`, `Global.text_score=0.25`.
- **Atomic writes & summary:** Saves JSON via `*.json.tmp` → `os.replace()`, plus `dataset_summary.json` and `review_queue.jsonl` in `--log-dir`.

**Actual CLI Flags (`run_complete_pipeline.py`):**

| Flag | Default | Purpose |
| --- | --- | --- |
| `--inputs` | `01 02 03` | Input image directories (one or more) |
| `--json-dir` | `final_blocks_json` | Output OCR JSON directory *(NOT `--out-json-dir`)* |
| `--vis-dir` | `final_blocks_images` | Output visualization directory *(NOT `--out-vis-dir`)* |
| `--no-vis` | `False` | Skip rendering preview JPEGs |
| `--log-dir` | `pipeline_logs` | Log, summary, and review-queue directory |
| `--layout-model` | `None` | Override preferred PP-DocLayout model |
| `--min-ocr-conf` | `0.28` | Minimum OCR confidence threshold |
| `--min-layout-conf` | `0.25` | Minimum layout detection confidence |
| `--only` | `None` | Substring filter on relative paths |
| `--limit` | `0` | Process at most `N` pending images (`0` = all) |
| `--force` | `False` | Re-process images with existing JSON outputs |
| `--rectify-only` | `False` | Fast-rectify existing JSONs without re-running OCR |
| `--watch` / `--poll-seconds` | `False` / `20` | Continuous folder-watch mode |

**Verified `03_first100` Stage 0 run ([pipeline_logs_100/dataset_summary.json](pipeline_logs_100/dataset_summary.json)):**
- **100** images processed, **928** blocks extracted (**9.28** avg blocks/image), **13** dewarped, **0** zero-block images.
- **3** outliers flagged in [pipeline_logs_100/review_queue.jsonl](pipeline_logs_100/review_queue.jsonl): `Amazon_13.jpg` (1 block, 72 lines), `Amazon_136.jpg` (1 block, 71 lines), `Amazon_180.jpg` (1 block, 39 lines).

### 5.3 Stage 1: 5-Specialist Block Grouping (`specialist_blocks_pipeline.py`)

Discards Stage 0's flawed block boxes and re-groups **only** the deduplicated raw OCR lines (`extract_dedup_lines()`, `IoU > 0.70`, preferring higher confidence then longer text) using **5 specialists across 2 sequential GPU-safe phases** to stay under **~1.2 GB peak VRAM on an RTX 2050 (4 GB)**.

| # | Specialist | Implementation / Checkpoint | Phase | Key Config / Role |
| --- | --- | --- | --- | --- |
| 1 | **OpenCV Structural Panelizer** | CIELAB halos, adaptive morph rules, Sobel-Y edges | Phase 1 (CPU) | Splits banners, vertical dividers, 2-bottle watermarks |
| 2 | **RapidOCR Line Pool** | Read from `--src-json-dir` | Input | Verbatim text + 4-pt pixel polygons (read-only) |
| 3 | **Table-Transformer** | `microsoft/table-transformer-detection` (**`revision="no_timm"`**) | Phase 1 (GPU) | PubTables-1M table detector; avoids external `timm` dependency conflicts on Python 3.13 / `transformers`; threshold `0.55` in `predict_crop()`, `>= 0.58` (+`0.15` priority) in `extract_locked_tables()` |
| 4A | **Docling Heron-101** | `docling-project/docling-layout-heron-101` (RT-DETRv2 ResNet-101) | Phase 1 (GPU) | Layout + `picture` noise pruning (`0.30` crop thresh; `>= 0.52` table; `>= 0.45` picture) |
| 4B | **Docling Egret-XLarge** | `docling-project/docling-layout-egret-xlarge` (D-FINE) | Phase 1 (GPU) | Decorrelated layout ensemble paired with Heron-101 |
| 5 | **Multilingual mDeBERTa-v3 NLI** | `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` | Phase 2 (GPU, **FP32**) | 100-language zero-shot role boundary splitter (`batch_size=28`, `max_length=192`) |

#### Phase 1 Deep Mechanics (Vision Specialists)

1. **Halo-Based CIELAB Sampling (`attach_pixel_features`):** Sampling inside an OCR box biases background color toward ink on tight crops or dense text. The script samples a halo ring strictly *outside* `[x0, y0, x1, y1]` (`pad = clamp(int(bh * 0.30), 3, 8)`) with the inner box masked out to estimate true `bg_lab`. It also computes `fg_lab`, HSV saturation (`sat`), left-prefix stroke density ratio (`prefix_bold` — proxies bold keys like `Dosage:`/`Zutaten:`), and midline ink crossing count (`xings` — distinguishes text from flat glare streaks).
2. **Divider Detection (`detect_cv_dividers`):** Combines L-channel Gaussian blur + adaptive thresholding + morphological open (horizontal/vertical kernels) with `Sobel-Y` soft horizontal edges to detect both solid rules and color-card transitions.
3. **2D Panelizer & Guardrails (`split_panels_2d`, `depth < 5`):**
   - **Horizontal banner/card color split:** Splits when row background jump satisfies `ΔE >= 24.0` and vertical gap `>= max(4.0, med_h * 0.45)` within the top/bottom 4 rows.
   - **Printed vertical dividers:** Requires `crossers <= 1`, at least 2 lines per side, and passing the `is_table_value_column` veto.
   - **Straddling-watermark peeling (2-bottle eBay shots):** When no zero-coverage gutter exists and `1 <= min_cov <= 3` with `1 <= len(strad) <= 3` lines strictly near the top (`y1 <= ry0 + 0.36 * rh`) or bottom (`y0 >= ry0 + 0.68 * rh`), peels those bridging lines out before recursing left/right.
   - **`is_table_value_column` veto:** Prevents vertical splitters from slicing nutrition tables into `[labels]` and `[numbers]`. Vetoes the cut if `avg_row_words < 4.2`, vertical row alignment `>= 0.50`, and numeric/unit ratio (`TABLE_VAL_RE` or digit) `>= 0.55`.
4. **Noise Pruning (`prune_noise_with_pictures`):** Uses Docling `picture` boxes (`score >= 0.45`, overlap `>= 0.55`) to prune short non-digit icon/flag/glare noise (`len(alnum) <= 4`), saturated/low-conf micro-fragments, header noise, and narrow flank slivers — while protecting digits, prices, dates, batches, licenses, units, and URLs via `PROTECTED_TEXT_RE`.
5. **Multi-Scale Panel Re-Querying:** Docling Heron-101 + Egret-XLarge run once on the global text ROI for `picture` pruning; whenever `split_panels_2d()` yields multiple panels (`len(panels) > 1` and `len(p_lines) >= 3`), each panel crop is re-queried with 18 px padding to boost effective resolution for tiny label print.
6. **3-Way Locked Table Sweep (`extract_locked_tables`):** Merges Table-Transformer + Docling table detections (`IoU > 0.35` or min-area overlap `> 0.55`), filters by `TABLE_ANCHOR_RE` or `>= 35%` digit-bearing lines, then iteratively pulls in same-background (`ΔE <= 24.0`) lines:
   - *Above:* table headers matching `TABLE_ANCHOR_RE` within `2.0 * med_h`.
   - *Right:* detached numeric/unit cells up to `max(110.0, (tx1 - tx0) * 0.85)`.
   - *Below:* footnotes matching `TABLE_FOOTNOTE_RE` (`*Reference Intake`, `NRV`, `RDA`, `2,000 kcal`, etc.) within `2.2 * med_h`.
   - Stops immediately on `TABLE_STOP_RE` (`Ingredients:`, `Zutaten:`, `Warnings:`, `Directions:`, etc.).
7. **VRAM Handoff:** `vision.unload()` clears detector references and calls `gc.collect()` + `torch.cuda.empty_cache()` per chunk before Phase 2 starts (critical under Windows WDDM compositing).

#### Phase 2 Deep Mechanics (Multilingual NLI) & Assembly

- **Hard structural pre-splits before NLI:** Background jump `ΔE >= 19.0`, horizontal rule hit, large vertical gap `> max(med_h * 1.35, med_vgap * 3.1)`, or Docling layout disagreement (`voters >= 1`, `same_p == 0.0`, `dy > med_vgap * 1.15`, not a continuation line). Address sub-keys (`ADDRESS_SUBKEY_RE`) and continuation lines (`,-;`, lowercase start) suppress spurious splits.
- **FP32 mDeBERTa-v3 NLI (`MultilingualNLISplitter`):**
  - Loaded explicitly in **`torch.float32`** because DeBERTa-v3's disentangled attention matrix is prone to FP16 overflow/underflow (`NaN` splits).
  - Scores **2-line lookbehind vs. 2-line lookahead** windows against **7 internal packaging hypotheses** (`NLI_ROLES`: ingredients, dosage/directions, warning/allergy, storage, manufacturer/address, contact/URL, product/brand/marketing).
  - Uses **2-class `[contradiction, entailment]` softmax** (omitting `neutral` so neutral probability mass cannot dilute directional shifts).
  - Triggers a split when roles differ and `c_curr >= 0.58` (with `c_prev >= 0.45`, colon/bold prefix `prefix_bold >= 1.18`, or explicit `TABLE_STOP_RE`), or on explicit `TABLE_STOP_RE` with `c_curr >= 0.45`.
  - **Ephemeral roles:** Internal NLI roles are **strictly split triggers** and are never written to output JSON — keeping Stage 1 strictly class-agnostic.
- **Single-line heading re-pairing:** Re-attaches orphan short headings (≤4 words, no period/colon, matching `bg_lab < 16.0`, no horizontal rule, gap `<= 1.15 * med_h`) back onto the block immediately below.
- **Ordering & Oriented Boxes:** `group_into_visual_rows()` clusters multi-span rows by vertical overlap (`> 0.42`) or center proximity (`<= 0.38 * med_h`), `xy_cut_order_blocks()` recursively orders blocks in reading order, and `compute_oriented_box()` stores a `cv2.minAreaRect` 4-point rotated quadrilateral (keeping axis-aligned when `|angle| < 1.2°`).
- **Atomic writes:** `atomic_write_json()` writes `*.json.tmp` then `os.replace()` so interruptions never corrupt output JSONs.

**Actual CLI Flags (`specialist_blocks_pipeline.py`):**

| Flag | Default | Purpose |
| --- | --- | --- |
| `--src-json-dir` | `final_blocks_json` | Stage 0 OCR JSON root |
| `--out-json-dir` | `specialist_blocks_json` | Output Stage 1 JSON root |
| `--out-vis-dir` | `specialist_blocks_images` | Output visualization root |
| `--old-vis-dir` | `final_blocks_images` | Baseline previews for side-by-side compare strips |
| `--compare-dir` | `compare_specialist` | Output directory for comparison strips |
| `--save-compare` | `False` | Render side-by-side `OLD` vs `5-SPECIALIST` strips |
| `--chunk-size` | `150` | Images per Vision → NLI cycle |
| `--only` | `None` | Exact filename stems (e.g., `Amazon_1 Amazon_101`) |
| `--limit` | `0` | Cap processed images (`0` = all) |
| `--force` | `False` | Re-run even if output JSON exists |
| `--no-vis` | `False` | Skip visualization JPEGs |
| `--cpu` | `False` | Force CPU execution |

*(Note: Logs always write to `pipeline_logs/specialist_pipeline.log`.)*

#### 5.3.1 Empirical Benchmarks: Abandoned VLM SoM vs. 5-Specialist Pipeline

Every single-model shortcut tested earlier failed on packaging structure (blind embeddings, CPU-only PyTorch wheels, and uncalibrated VLM Set-of-Mark grouping). Workspace logs record the exact quantitative comparison on **NVIDIA GeForce RTX 2050 (4 GB VRAM)**:

| Pipeline / Run (Log Source) | Scope | Total Time | Speed | Outcome / Failure Modes |
| --- | --- | --- | --- | --- |
| **VLM Set-of-Mark Attempt 1** (`vlm_som_group.log`, `ibm-granite/granite-vision-4.1-4b-GGUF:Q4_K_M` via `llama-server` at `127.0.0.1:9931`) | 110 pending | Failed (81 errors) | — | **81 consecutive `HTTP Error 500: Internal Server Error`** (`Amazon_1.jpg`–`Amazon_18.jpg`). |
| **VLM Set-of-Mark Attempt 2** (`vlm_som_group.log`) | First 7 completed | 366.1 s (7 imgs) | **15.87–84.00 s/img** (~52.3 s avg) | Severe under-segmentation (`Amazon_1`: `22 -> 5`, `Amazon_105`: `13 -> 1`, `Amazon_106`: `15 -> 1`) and **total wipe on `Amazon_100.jpg` (`26 -> vlm=0 | noise=59`)**. |
| **5-Specialist Pilot** (`specialist_pipeline.log`, Dec 17) | 11 images | 229.5 s | Incl. HF model download | Completed cleanly (`tatr`, `heron`, `egret` + `mDeBERTa-v3` on CUDA); 11 strips saved to `compare_specialist/03/`. |
| **5-Specialist Full Run** (`specialist_pipeline.log`, Dec 17, `--chunk-size 120`) | 912 remaining | **1,819.1 s (~30.3 min)** | **~1.99 s/img** | **~26× faster than VLM SoM**; completed all 923 images total with atomic writes and no catastrophic line drops. |
| **5-Specialist `03_first100`** (`specialist_pipeline.log`, Dec 21, `--chunk-size 100`) | 100 images | **219.4 s (~3.7 min)** | **~2.19 s/img** | End-to-end from-scratch slice consuming `raw_ocr_100_json/`. |

### 5.4 Stage 1.5: Human-in-the-Loop Outlier Review (`block_editor.py`)

Zero-dependency local web studio served at **`http://127.0.0.1:8765`** (`http.server.ThreadingHTTPServer` + Pillow + OpenCV + NumPy).

- **Anomaly Heuristic (`compute_anomaly_score`):** Sorts images highest-risk first so human effort concentrates on statistical outliers (`needs_review` when `score >= 15`):
  - `0 blocks` → score `100`
  - `1 block` with `>= 12 lines` → `+45` (`single large block`)
  - `>= 14 blocks` → `+min(40, (nb - 12) * 5)` (`many blocks`)
  - Overlapping block pairs (`IoU > 0.25`) → `+min(35, overlaps * 12)` (`overlaps`)
  - `noise_lines_dropped >= 6` → `+15` (`dropped=N`)
- **Dual-pool OCR recovery:** `/api/item` merges lines from `specialist_blocks_json` **and** `--raw-ocr-dir` (`final_blocks_json`, deduplicated at `IoU > 0.72`), making any pruned OCR line recoverable in one drag (`L`) without re-running OCR.
- **Saving:** `POST /api/save` recomputes `bbox_1000` and `rotated_box_px` (`cv2.minAreaRect`), sets `manually_verified: true`, atomically writes the JSON, and regenerates the preview JPEG.

**Keyboard Shortcuts & Toolbar:**

| Key | Action | Key | Action |
| --- | --- | --- | --- |
| `V` | Select / Move / Resize mode | `M` | Merge 2+ selected boxes |
| `B` | Draw new box | `L` | Toggle raw OCR lines overlay (incl. pruned noise) |
| `S` | Horizontal split (`H-Split`) | `Ctrl+Z` | Undo edit |
| `C` | Vertical split (`V-Split`) | `Ctrl+S` | Save & mark `manually_verified` |
| `Del` / `Backspace` | Delete selected box | `Enter` | Save, verify & jump to next image |
| `A` / `←` | Previous image | `D` / `→` | Next image |
| `+` / `-` / `Fit` | Zoom controls | `Export DKIE` | Call `POST /api/export` |

**CLI Flags:** `--json-dir` (`specialist_blocks_json`), `--vis-dir` (`specialist_blocks_images`), `--raw-ocr-dir` (`final_blocks_json`), `--export-dir` (`exports`), `--port` (`8765`).  
**HTTP API:** `GET /`, `GET /api/list`, `GET /api/item?path=...`, `GET /image?path=...`, `POST /api/save`, `POST /api/export`.

### 5.5 Stage 2: Downstream DKIE Exports (`exports/`)

Clicking **Export DKIE** in `block_editor.py` writes two artifacts directly consumed by Stage 2 labeling and model training:

1. **`exports/label_studio_stage1.json`** (5.42 MB, **923** tasks, **44** with `manually_verified: true`): Label Studio pre-annotation tasks using percentage `rectanglelabels` (`["BLOCK"]`), `data.image`, `data.manually_verified`, `predictions[0].model_version = "specialist_v1"`, and `meta.text`.
2. **`exports/dkie_blocks_layoutlm.jsonl`** (**8,627 block records**, 11.60 MB): One JSON object per non-empty block for **LayoutLMv3 / BROS** (`PLBR` and `SRE`):
   - `id`, `image_file`, `block_id`, `block_bbox_px`, `block_bbox_1000`, `rotated_box_px`, `manually_verified`, `words`
   - **`bboxes`:** Block-local `[0, 1000]` coordinates (for cropped block models)
   - **`page_bboxes`:** Full-page `[0, 1000]` coordinates (for relational / page-context ablations)

Sample record from `exports/label_studio_stage1.json`:

```json
{
  "data": { "image": "03/Amazon_1.jpg", "manually_verified": true },
  "predictions": [
    {
      "model_version": "specialist_v1",
      "result": [
        {
          "from_name": "blocks",
          "to_name": "image",
          "type": "rectanglelabels",
          "value": { "x": 48.148, "y": 0.0, "width": 46.296, "height": 2.844, "rectanglelabels": ["BLOCK"] },
          "meta": { "text": ["NON-DROWSY"] }
        }
      ]
    }
  ]
}
```

> **Live-vs-Export Snapshot Staleness:** The `exports/` files were generated on **Dec 17, 2026** (**44** `manually_verified`, **8,627** blocks). Live `specialist_blocks_json/` currently has **109** `manually_verified` images, **8,471** total blocks (**9.18** avg blocks/image), and **2,275** noise lines dropped — so `exports/` does **not** yet reflect the latest 65 manual verifications/edits. Click **Export DKIE** in `block_editor.py` whenever you want a fresh snapshot.

> **Proportional Token Box Caveat:** Because Stage 0 stores **line-level** bounding boxes rather than forced-aligned glyph boxes, `export_downstream_datasets()` splits each line span proportionally across whitespace-delimited tokens (`span_w * t_idx / len(tokens)`). This is fast and clean for token indexing, but worth noting in research write-ups if evaluating strict word-level IoU.

### 5.6 Visual End-to-End Pipeline Walkthrough (Raw Image → Final Outcome)

Below are real product back-label images curated into `docs/images/` (2.77 MB total) tracing **both** Track A (URL match verification) and Track B (Stage 0 → Stage 1 → Stage 1.5 → Stage 2 JSONL/Label Studio output).

#### Walkthrough 1: `Amazon_1.jpg` (Dense UK Pharma Label — `22 → 12 → 7` blocks)

| Stage | Metric / Outcome |
| --- | --- |
| **Track A (`autocheck.py`)** | Serial `1` · Similarity **`96.56%`** · `Match (>=50%) = TRUE` · `Status = OK` |
| **Stage 0 (`run_complete_pipeline.py`)** | `324×879` px · `dewarped = False` · **`22` blocks** (fragmented headings & wrapped bullets) |
| **Stage 1 (`specialist_blocks_pipeline.py`)** | **`12` blocks** (`noise = 0`) — auto-grouped on RTX 2050 *(shown in side-by-side compare strip)* |
| **Stage 1.5 (`block_editor.py` verified)** | **`7` final blocks**, **`manually_verified = True`** *(image regenerated on save)* |
| **Stage 2 (`exports/dkie_blocks_layoutlm.jsonl`)** | **`7` JSONL records** (`Amazon_1_blk1`..`blk7`) + 1 Label Studio task with 7 `BLOCK` boxes |

| 1. Raw Image (`03/Amazon_1.jpg`) | 2. Stage 0 OCR (`22` blocks) | 3. Final Verified Outcome (`7` blocks) |
| :---: | :---: | :---: |
| ![Raw Amazon_1](docs/images/01_raw_Amazon_1.jpg) | ![Stage 0 Amazon_1](docs/images/02_stage0_Amazon_1_blocks.jpg) | ![Stage 1.5 Verified Amazon_1](docs/images/03_stage1_Amazon_1_blocks.jpg) |

**Stage 0 (`22` blocks) vs. Stage 1 Auto (`12` blocks) comparison strip:**

![Amazon_1 Stage 0 vs Stage 1 Compare](docs/images/04_compare_Amazon_1.jpg)

Final Stage 2 outcome (`exports/dkie_blocks_layoutlm.jsonl`, line 1 of 7 for `Amazon_1`):
- `#1`: `NON-DROWSY` · `#2`: `Directions for Use` · `#3`: `Before taking this medicine` · `#4`: `Important information about some ingredients` · `#5`: `Reporting of side effects` · `#6`: `Contents: Active ingredients` · `#7`: `Other ingredients`

#### Walkthrough 2: `Amazon_100.jpg` (Multilingual Label — `26 → 18` blocks; VLM SoM wiped `26 → 0`)

| Stage | Metric / Outcome |
| --- | --- |
| **Track A (`autocheck.py`)** | Serial `96` · Similarity **`74.58%`** · `Match = TRUE` · `Status = OK` · Comment: `"nearest match , language chnage d"` |
| **Abandoned VLM SoM (`vlm_som_group.log`)** | **`26 → vlm=0 \| noise=59`** in `40.11 s` (catastrophic wipe of all 59 OCR lines) |
| **Stage 0 (`run_complete_pipeline.py`)** | `1500×624` px · **`26` blocks** (detached `30mg` table cell, split EN/DE/FR/IT/ES ingredients & addresses) |
| **Stage 1 (`specialist_blocks_pipeline.py`)** | **`18` blocks** (`noise_dropped = 1`) — locked `30mg` into `blk#3`, unified multilingual blocks & bottom addresses |
| **Stage 1.5 (`block_editor.py`)** | **`manually_verified = True`** (`18` blocks) |
| **Stage 2 (`exports/dkie_blocks_layoutlm.jsonl`)** | **`18` JSONL records** (`Amazon_100_blk1`..`blk18`, full UTF-8 umlauts preserved) |

**1. Raw Image (`03/Amazon_100.jpg`):**

![Raw Amazon_100](docs/images/01_raw_Amazon_100.jpg)

**2. Stage 0 OCR Output (`26` blocks):**

![Stage 0 Amazon_100](docs/images/02_stage0_Amazon_100_blocks.jpg)

**3. Stage 1 / Verified Final Output (`18` blocks, `noise_dropped = 1`):**

![Stage 1 Amazon_100](docs/images/03_stage1_Amazon_100_blocks.jpg)

**4. Side-by-Side Diff (`OLD blocks=26` vs. `5-SPECIALIST blocks=18 | noise=1`):**

![Amazon_100 Compare](docs/images/04_compare_Amazon_100.jpg)

Final Stage 2 outcome sample (`exports/dkie_blocks_layoutlm.jsonl`, 18 records total):

```json
{"id": "Amazon_100_blk1", "image_file": "03/Amazon_100.jpg", "block_id": 1, "block_bbox_px": [1056, 49, 1312, 101], "block_bbox_1000": [704, 79, 875, 162], "manually_verified": true, "words": ["NÄHRWERTANGABEN", "Portionsgröße:", "1", "vegetarische", "..."]}
{"id": "Amazon_100_blk2", "image_file": "03/Amazon_100.jpg", "block_id": 2, "block_bbox_px": [65, 55, 445, 106], "block_bbox_1000": [43, 88, 297, 170], "manually_verified": true, "words": ["Anwendungsempfehlung:", "Nehmen", "Sie", "als", "Nahrungsergänzung", "..."]}
```

#### Additional Case Studies (Strengths & Stage 1.5 Outlier Motivation)

| Case | Track A Result | What It Demonstrates |
| --- | --- | --- |
| **`Amazon_101.jpg`** | Serial `97` · `90.44%` · `TRUE` · `"site changed "` | Tilted booklet label → **`cv2.minAreaRect` rotated quadrilaterals** (`3 → 6` blocks, `noise = 1`), separating `Directions:` from `Ingredients:`/`Safety:`. Also shows why Stage 1.5 exists (`#3` serving size overlap, `#4` spiral binding misread as text). |
| **`Ebay_170.jpg`** | Serial `621` · `87.54%` · `TRUE` · `"found on alternate website"` | Curved bottle with country flags & background watermarks (`7 → 6` blocks, `noise = 4` pruned), nutrition table intact, plus `#2` overlap / `#4` watermark residual caught by anomaly triage. |
| **`Ebid_156.jpg`** | Serial `916` · `99.15%` · `TRUE` | Dual-bottle photo where **straddling seller watermark (`Emii Collection US Seller Pro`)** is peeled cleanly as `#1` (`6 → 14` blocks, `noise = 2`). |

![Amazon_101 Tilted Label Case Study](docs/images/case_Amazon_101_compare.jpg)

![Ebay_170 Curved Bottle Case Study](docs/images/case_Ebay_170_compare.jpg)

![Ebid_156 Dual Bottle Watermark Peeling Case Study](docs/images/case_Ebid_156_compare.jpg)

---

## 6. Operational Runbooks (Windows PowerShell 5.1)

All commands assume the workspace root:

```powershell
cd "C:\Users\Asus\OneDrive\Desktop\iit ropar internship"
```

### 6.1 Run Stage 1 (`specialist_blocks_pipeline.py`) on First 100 Images

```powershell
.\.venv_local\Scripts\python.exe specialist_blocks_pipeline.py `
  --out-json-dir specialist_blocks_100_json `
  --out-vis-dir specialist_blocks_100_images `
  --compare-dir compare_specialist_100 `
  --limit 100 `
  --chunk-size 100 `
  --save-compare `
  --force
```

**Optional detached background run (PowerShell):** Swap `python.exe` for `pythonw.exe` via `Start-Process` and monitor progress in `.\pipeline_logs\specialist_pipeline.log`.

**Always inspect CLI flags before changing scripts:**
```powershell
.\.venv_local\Scripts\python.exe run_complete_pipeline.py --help
```
*(In Conversation 2, passing `--out-json-dir` / `--out-vis-dir` to `run_complete_pipeline.py` failed with `error: unrecognized arguments: --out-json-dir`; the correct flags are `--json-dir`, `--vis-dir`, and `--log-dir`.)*

### 6.2 Run Full From-Scratch Stage 0 → Stage 1 on First 100 Images

```powershell
# 1. Stage first 100 raw photos into 03_first100 (leaves 03\ untouched)
$src100 = "03_first100"
New-Item -ItemType Directory -Force -Path $src100 | Out-Null
Get-ChildItem .\03 -File | Sort-Object Name | Select-Object -First 100 | ForEach-Object {
  Copy-Item $_.FullName -Destination (Join-Path $src100 $_.Name) -Force
}

# 2. Stage 0 OCR (NOTE: uses --json-dir / --vis-dir / --log-dir)
.\.venv_local\Scripts\python.exe run_complete_pipeline.py `
  --inputs 03_first100 `
  --json-dir raw_ocr_100_json `
  --vis-dir raw_ocr_100_images `
  --log-dir pipeline_logs_100 `
  --force

# 3. Chain into Stage 1 5-Specialist Pipeline
.\.venv_local\Scripts\python.exe specialist_blocks_pipeline.py `
  --src-json-dir raw_ocr_100_json `
  --out-json-dir specialist_blocks_100_json `
  --out-vis-dir specialist_blocks_100_images `
  --compare-dir compare_specialist_100 `
  --chunk-size 100 `
  --save-compare `
  --force
```

### 6.3 Launch Human Review Studio on the 100-Image Slice

```powershell
.\.venv_local\Scripts\python.exe block_editor.py `
  --json-dir specialist_blocks_100_json `
  --vis-dir specialist_blocks_100_images `
  --raw-ocr-dir raw_ocr_100_json `
  --export-dir exports_100
```

*(For the full 923-image set, omit the overrides to use defaults: `specialist_blocks_json`, `specialist_blocks_images`, `final_blocks_json`, `exports`.)*

### 6.4 Copy First 100 Specialist Outputs into `final_100` (PowerShell 5.1-Safe)

> **Why not `[System.IO.Path]::GetRelativePath`?** That static method exists only in .NET Core / PowerShell 7+. On Windows PowerShell 5.1 it throws `MethodNotFound` and leaves `$relJson` null. Use `.Substring($rootJson.Length)` instead:

```powershell
$srcJson = "specialist_blocks_json"
$srcImg  = "specialist_blocks_images"
$dstJson = "final_100\json"
$dstImg  = "final_100\images"

New-Item -ItemType Directory -Force -Path $dstJson, $dstImg | Out-Null

$rootJson  = (Resolve-Path $srcJson).Path.TrimEnd('\') + '\'
$jsonFiles = Get-ChildItem -Path $srcJson -Recurse -File -Filter *.json |
  Sort-Object FullName |
  Select-Object -First 100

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
        $_.BaseName -eq $stem -or
        $_.BaseName -eq "$($stem)_blocks" -or
        $_.BaseName -like "$($stem)_blocks*"
      )
    }
    if ($matches) {
      New-Item -ItemType Directory -Force -Path $outImgDir | Out-Null
      foreach ($m in $matches) {
        Copy-Item -Path $m.FullName -Destination (Join-Path $outImgDir $m.Name) -Force
      }
    }
  }
}

"JSON copied  : $((Get-ChildItem $dstJson -Recurse -File -Filter *.json).Count)"
"Image copied : $((Get-ChildItem $dstImg  -Recurse -File).Count)"
```

### 6.5 Run Image-to-URL Verification (`autocheck.py`)

```powershell
# Ensure dependencies are installed in whichever Python environment you use
python -m pip install openpyxl opencv-python numpy pandas requests tqdm
python autocheck.py
```

---

## 7. Data Schemas & Workspace Inventory

### 7.1 JSON Schema Comparison (Verified Live Samples)

| Stage / File | Top-Level Keys |
| --- | --- |
| **Stage 0** (`final_blocks_json/03/Amazon_1.json`) | `image_file`, `width`, `height`, `dewarped`, `cv_tables_detected`, `num_blocks`, `manually_verified`, `blocks` |
| **Stage 1** (`specialist_blocks_json/03/Amazon_1.json`) | `image_file`, `width`, `height`, `num_blocks`, `noise_lines_dropped`, `manually_verified`, `blocks` (each block adds `rotated_box_px`, `rotation_angle_deg`) |
| **Stage 2** (`exports/dkie_blocks_layoutlm.jsonl`) | `id`, `image_file`, `block_id`, `block_bbox_px`, `block_bbox_1000`, `rotated_box_px`, `manually_verified`, `words`, `bboxes`, `page_bboxes` |

Sample record from `exports/dkie_blocks_layoutlm.jsonl`:

```json
{
  "id": "Amazon_1_blk1",
  "image_file": "03/Amazon_1.jpg",
  "block_id": 1,
  "block_bbox_px": [156, 0, 306, 25],
  "block_bbox_1000": [481, 0, 944, 28],
  "rotated_box_px": [[156, 0], [306, 0], [306, 25], [156, 25]],
  "manually_verified": true,
  "words": ["NON-DROWSY"],
  "bboxes": [[0, 0, 1000, 1000]],
  "page_bboxes": [[481, 0, 944, 28]]
}
```

### 7.2 Live Workspace Directory Inventory

| Path | Count / Size | Status & Notes |
| --- | --- | --- |
| `01/`, `02/` | 0 files each | Empty folders; backup archives exist (`01-20261214T085447Z-1-001.zip` 44.1 MB, `02-20261204T082314Z-1-001.zip` 63.4 MB) |
| `03/` | 923 files | Active raw product back-label images (archives: `03-20261214T074704Z-1-001.zip` 85.7 MB, `03.zip` 186.7 MB) |
| `03_first100/` | 100 files | Staged first-100 slice copied from `03/` |
| `final_blocks_json/` & `final_blocks_images/` | 923 each | Stage 0 OCR JSONs (nested under `03/`) and previews |
| `specialist_blocks_json/` & `specialist_blocks_images/` | 923 each | Stage 1 5-specialist JSONs (nested under `03/`) and previews: **109 `manually_verified`**, **8,471 total blocks** (**9.18** avg/image), **2,275 noise lines dropped** |
| `raw_ocr_100_json/` & `raw_ocr_100_images/` | 100 each | From-scratch Stage 0 run on `03_first100/` |
| `specialist_blocks_100_json/` & `specialist_blocks_100_images/` | 100 each | Stage 1 run consuming `raw_ocr_100_json/` (219.4 s) |
| `compare_specialist/` | 11 files | Side-by-side `OLD` vs `5-SPECIALIST` strips in `03/`: `Amazon_1`, `Amazon_100`, `Amazon_101`, `Amazon_229`, `Amazon_339`, `Ebay_113`, `Ebay_170`, `Ebay_251`, `Ebay_277`, `Ebid_156`, `Ebid_160` (`*_compare.jpg`) |
| `final_100/` | **300 files** | `images/03/`: 100 files; **`json/`: 200 files** *(see Gotcha #1 below)*; zipped in `final_100.zip` (22.3 MB) |
| `exports/` | 2 files | Dec 17 snapshot: `dkie_blocks_layoutlm.jsonl` (11.6 MB, 8,627 blocks), `label_studio_stage1.json` (5.4 MB, 923 tasks, 44 verified — *stale vs. 109 live*) |
| `pipeline_logs/` | 2 files | `specialist_pipeline.log`, `vlm_som_group.log` |
| `pipeline_logs_100/` | 3 files | `complete_pipeline.log`, `dataset_summary.json`, `review_queue.jsonl` |
| `.venv_local/` | 38,442 files | Active local virtual environment for Track B (`ls_env` no longer present) |
| `.github/` | 5 files | Workspace automation / instructions |

### 7.3 Key Module & Function Index

| Script | Core Classes & Functions |
| --- | --- |
| [run_complete_pipeline.py](run_complete_pipeline.py) *(1,776 lines)* | `build_ocr_engine`, `build_layout_engine`, `load_upright_image`, `detect_cv_structures`, `estimate_and_dewarp_crop`, `unwarp_poly_points`, `deduplicate_ocr_lines`, `run_rapidocr_two_stage`, `run_rapidlayout_zoomed`, `clean_and_pair_layout_regions`, `_find_vertical_gutter_with_peel`, `split_side_by_side_columns`, `refine_split_block`, `filter_icon_and_edge_noise`, `consolidate_borderless_tables`, `xy_cut_order_groups`, `snap_ocr_to_blocks`, `rectify_record_in_place`, `atomic_write_json`, `process_image`, `write_dataset_summary`, `run_rectify_existing` |
| [specialist_blocks_pipeline.py](specialist_blocks_pipeline.py) *(1,309 lines)* | `extract_dedup_lines`, `group_into_visual_rows`, `attach_pixel_features`, `detect_cv_dividers`, `is_table_value_column`, `split_panels_2d`, **`VisionSpecialistSuite`** (`predict_crop`, `unload`), **`MultilingualNLISplitter`** (`classify_snippets`, `unload`), `prune_noise_with_pictures`, `extract_locked_tables`, `layout_same_prob`, `has_horiz_rule_between`, `segment_prose_with_vision_and_nli`, `xy_cut_order_blocks`, `compute_oriented_box`, `save_compare_strip`, `run_chunk_two_phase` |
| [block_editor.py](block_editor.py) *(1,160 lines)* | `compute_oriented_box`, `redraw_preview`, `compute_anomaly_score`, `export_downstream_datasets`, **`BlockEditorHandler`** (`do_GET`, `do_POST`, `_collect_raw_lines`) |
| [autocheck.py](autocheck.py) *(108 lines)* | `compare_pixels_full_res`, `compare_row`, `main` |
| [autoannotate.py](autoannotate.py) *(223 lines)* | `ImageAnnotation` (Pydantic), `create_client`, `annotate_image`, `build_exif_bytes`, `save_exif_metadata`, `save_png_metadata`, `process_folder` |

---

## 8. Troubleshooting, Gotchas & Known Workspace State

1. **Duplicate JSONs in `final_100\json\` (200 files instead of 100):** The first failed PowerShell 5.1 copy attempt (`[System.IO.Path]::GetRelativePath` missing) wrote 100 flat JSON files into `final_100\json\Amazon_*.json`. The subsequent fixed run wrote 100 properly nested JSON files into `final_100\json\03\Amazon_*.json`. Remove the flat duplicates (or target `final_100\json\03\`) before running exporters over `final_100\json`.
2. **`run_complete_pipeline.py` CLI mismatch:** Uses `--json-dir`, `--vis-dir`, and `--log-dir` (passing `--out-json-dir` fails with `unrecognized arguments`).
3. **`specialist_blocks_pipeline.py` log path is hardcoded:** Always logs to `pipeline_logs/specialist_pipeline.log` even when outputting to `specialist_blocks_100_json/`.
4. **PowerShell 5.1 path math:** `[System.IO.Path]::GetRelativePath` fails on Windows PowerShell 5.1; use `.Substring($rootJson.Length)` (Section 6.4).
5. **Track A `autocheck.py` missing `PermissionError` fallback & `ls_env` removed:** Close `Dataset_final_Results.xlsx` in Excel (or wait for OneDrive sync) before running, or apply the fallback patch from Section 4.5. Also verify `openpyxl` is installed in the target interpreter (`ModuleNotFoundError: No module named 'openpyxl'` occurred previously when switching into `ls_env`).
6. **Hardware / Precision guards:**
   - Do **not** switch `MultilingualNLISplitter` to FP16 — DeBERTa-v3 disentangled attention produces `NaN` overflow/underflow splits.
   - Keep `revision="no_timm"` on `microsoft/table-transformer-detection` to avoid `timm` dependency/version breakage on Python 3.13 + `transformers`.
   - Windows WDDM reserves GPU memory for desktop compositing; use `--chunk-size 100` (or `150`) and rely on sequential Phase 1 → `unload()` → Phase 2 on 4 GB GPUs.
7. **Heuristic blind spots & export caveat:**
   - `compute_anomaly_score()` catches obvious structural outliers (0 blocks, 1 giant block, 14+ blocks, overlaps, 6+ dropped lines), not subtle errors like a missed column split inside a normal block count — always spot-check a random sample.
   - Exported token `bboxes`/`page_bboxes` are proportionally interpolated from line boxes, not character-aligned.
8. **Archive verification before cleanup:** Because `01/` and `02/` are currently empty on disk, verify zip archives and JSON counts before deleting any source data.
9. **Stale `exports/` snapshot vs. live `specialist_blocks_json/`:** `exports/` reflects **44** manually verified images / **8,627** blocks (Dec 17), while `specialist_blocks_json/` now has **109** manually verified images / **8,471** blocks. Re-run **Export DKIE** in `block_editor.py` before launching PLBR/SRE training to capture the latest manual edits.
10. **Why not VLM Set-of-Mark (`granite-vision-4.1-4b-GGUF`)?** Logged in `pipeline_logs/vlm_som_group.log`: caused 81 HTTP 500 errors, ran ~26× slower (15.87–84.00 s/image), and wiped all 59 OCR lines on `Amazon_100.jpg` (`vlm=0`). Keep the deterministic 5-specialist two-phase pipeline instead.

*(Note: Per user instruction, no existing scripts, Excel files, JSON folders, or exports were modified during documentation generation — only `DOCUMENTATION.md` was created/updated.)*

---

## 9. Standalone / Auxiliary Scripts

- **[autoannotate.py](autoannotate.py)** *(present in workspace, outside the two conversations)*: A standalone batch image-tagging utility using `google-genai` (`gemini-3.5-flash-lite`, requires `GEMINI_API_KEY`) that generates structured Pydantic metadata (`caption`, `category`, `tags`, `objects`) for images in `03/` and embeds them into EXIF (`ImageDescription`, `XPKeywords`, `UserComment`) or PNG `tEXt` chunks inside `annotated_03/` with exponential backoff and resume support. Not part of the offline 2-phase DKIE block pipeline.
- **[mn.txt](mn.txt)**: Concise ASCII architecture diagram summarizing Stages 0 → 1 → 1.5 → 2 of Track B.

---

## 10. Sources & References

1. **Conversation 1 — "Comparing Image Files":** `https://share.gemini.google/IzxMNvWkqOI9` *(also displayed as `https://share.gemini.google/81v44kx04Pjd`; Dec 14, 2026, 12 turns)*
2. **Conversation 2 — "Product Back Label Annotation Guide":** Attached 13-page PDF export *(origin URL in PDF header: `https://gemini.google.com/app/a99a680124097bb7`; shared link `https://share.gemini.google/srqEcZvarrxi` did not render publicly during retrieval)*
3. **PLBR Paper:** [PLBR_A_Semi-Supervised_Document_Key_Information_Extraction_via_Pseudo-Labeling_Bias_Rectification (1).pdf](PLBR_A_Semi-Supervised_Document_Key_Information_Extraction_via_Pseudo-Labeling_Bias_Rectification%20%281%29.pdf) — Guo et al., *IEEE TKDE*, Vol. 36, No. 12, Dec 2024, pp. 9025–9036.
4. **SRE Paper:** [1-s2.0-S0306457325002766-main.pdf](1-s2.0-S0306457325002766-main.pdf) — Guo et al., *Information Processing & Management*, Vol. 63, 2026, 104335.
5. **Presentation:** [PLBR_Research_Presentation.pptx](PLBR_Research_Presentation.pptx)
