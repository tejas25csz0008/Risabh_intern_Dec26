# Product Back-Label DKIE & Image Verification Pipeline

Local, GPU-safe (4 GB VRAM / RTX 2050) pipeline for verifying and annotating product back-label images for **Class-Missing Semi-Supervised (CMSS) DKIE** research (**PLBR**, *IEEE TKDE 2024* & **SRE**, *IPM 2026*).

👉 **Full Technical Handbook:** [DOCUMENTATION.md](DOCUMENTATION.md)

## End-to-End Pipeline (Raw Image → Final Outcome)

```mermaid
flowchart LR
    RAW["Raw Photo (03/)"] --> A["Track A: autocheck.py (URL Pixel Match)"]
    RAW --> S0["Stage 0: RapidOCR + CLAHE"]
    S0 --> S1["Stage 1: 5-Specialist (2-Phase GPU)"]
    S1 --> S15["Stage 1.5: block_editor.py Review"]
    S15 --> S2["Stage 2: LayoutLMv3 JSONL + Label Studio"]
    S2 --> R["PLBR / SRE Benchmarks"]
```

### Example Outcome: `Amazon_1.jpg` (`22` → `12` → `7` Verified Blocks, `96.56%` URL Match)

| Raw Image | Stage 0 OCR (`22` blocks) | Final Verified (`7` blocks) |
| :---: | :---: | :---: |
| ![Raw Amazon_1](docs/images/01_raw_Amazon_1.jpg) | ![Stage 0 Amazon_1](docs/images/02_stage0_Amazon_1_blocks.jpg) | ![Verified Amazon_1](docs/images/03_stage1_Amazon_1_blocks.jpg) |

### Example Outcome: `Amazon_100.jpg` (Multilingual Label — `26` → `18` Blocks)

![Amazon_100 Stage 0 vs Stage 1 Compare](docs/images/04_compare_Amazon_100.jpg)

## Key Verified Metrics

- **Track A (`autocheck.py` → `Dataset_final_Results.xlsx`):** 919 rows (`Amazon`: 469, `Ebay`: 321, `Ebid`: 129) · **697** downloaded `OK` · **693** matched ≥50% (**99.43%** of `OK`, median `86.68%`)
- **Track B (`specialist_blocks_pipeline.py`):** **923** images processed (~**1.99 s/image** on RTX 2050, **~26× faster** than the abandoned `granite-vision` VLM SoM baseline) · **8,471** live blocks (**109** `manually_verified`) · **2,275** noise lines pruned
- **Stage 2 Exports (`exports/` snapshot, Dec 17):** `dkie_blocks_layoutlm.jsonl` (**8,627** block records) & `label_studio_stage1.json` (**923** tasks, 44 verified at snapshot time)

## Repository Contents

| File | Purpose |
| --- | --- |
| [DOCUMENTATION.md](DOCUMENTATION.md) | Complete architecture, PLBR/SRE theory, runbooks, schemas, case studies & audit notes |
| `run_complete_pipeline.py` | Stage 0: EXIF fix, 2-stage zoomed CLAHE RapidOCR & PP-DocLayout |
| `specialist_blocks_pipeline.py` | Stage 1: OpenCV panelizer, Table-Transformer (`no_timm`), Docling Heron/Egret & FP32 mDeBERTa-v3 NLI |
| `block_editor.py` | Stage 1.5: Local web review studio (`http://127.0.0.1:8765`) & Stage 2 exporter |
| `autocheck.py` | Track A: Full-resolution RGB pixel similarity verification against Excel URLs |
| `autoannotate.py` | Standalone Gemini EXIF/PNG tagging utility |
| `docs/images/` | Curated progression & case-study images (2.77 MB) |
| `Dataset_*.xlsx` | Track A input sheet and verified output workbooks |
| `pipeline_logs_100/` | `03_first100` Stage 0 summary & outlier queue |
| `mn.txt` | Compact ASCII pipeline diagram |

*Raw datasets (`01/`–`03/`), zip archives, `.venv_local/`, bulk JSON/image outputs, large exports, copyrighted research PDFs, and personal files are excluded via `.gitignore`.*
