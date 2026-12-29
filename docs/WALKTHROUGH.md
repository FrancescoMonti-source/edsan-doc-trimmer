# Pipeline Walkthrough & User Guide

This document describes how the `redsan-doc-trimmer` pipeline works and how to run each step.

---

## 1. What We Have Built

1. **Comprehensive Corpus Extraction (`scripts/extract_sample.R`)**:
   * Reads the 268k EDSAN hospital documents (`docs_merged_00_25`).
   * Strips out all prescriptions (`ORDON*`) and transport vouchers (`BT*`).
   * Discards noisy legacy section columns that leaked doctor signatures and hospital headers.
   * Extracts a **10,000-document multi-dimensional stratified sample** from the hospital's clinical data warehouse into `data/raw/corpus_sample.jsonl`:
     * **All 26 individual years** (2000 through 2025).
     * **381 clinical care units and wards** (`SEJUF`, covering 95.7% of all functional units across the hospital).
     * **75 medical services / departments** (`SEJUM`, 100% departmental coverage).
     * **94 distinct clinical document types** (`RECTYPE`).

2. **Weak Supervision Teacher (`src/redsan_doc_trimmer/annotate.py`)**:
   * Uses an LLM teacher with structured outputs (`BoilerplateSpan`) to detect administrative header, footer, and signature spans.
   * Returns line spans rather than verbose line-by-line classifications, keeping annotations fast and compact.

3. **DrBERT Student Model (`src/redsan_doc_trimmer/train.py`)**:
   * Uses `Dr-BERT/DrBERT-7GB` pre-trained on French biomedical text.
   * Windowed context encoder: evaluates each target line with 2 preceding and 2 following context lines to handle broken OCR/ETL text.
   * Asymmetric class-weighted loss (`clinical_weight = 10.0`, and 12.0 for Students v2 and v3): prioritizes clinical recall.
   * Accelerated on your **NVIDIA GeForce RTX 3080 Laptop GPU** (30–35 seconds per training pass).

4. **Active Learning & Hard-Negative Mining (`src/redsan_doc_trimmer/mining.py`)**:
   * Student v1 scans thousands of unlabeled candidate documents on the GPU (with a live animated progress bar).
   * Automatically isolates the hardest, most ambiguous edge cases (lines where probability is borderline: $p \in [0.35, 0.65]$).
   * The LLM teacher pre-annotates those mined hard cases before human curation.
   * Student v2 is fine-tuned on the augmented dataset with a refined learning rate (`5e-6`).
   * Student v3 continues from Student v2 with transport vouchers, clinical letters with checkboxes, and short trailing lines (`scripts/prepare_v3_dataset.py`, then `scripts/train_student_v3.py`). It is the model in every release since v1.1.0.

5. **Standalone ONNX Export (`src/redsan_doc_trimmer/export_onnx.py`)**:
   * Exports the final model to `artifacts/active_learning/onnx_export/model.onnx` along with tokenizer assets.
   * Upstream `redsan` in R executes this model via a fast background batch service with zero cloud/API dependencies!

---

## 2. How to Run the Pipeline

### Option A: Fast Dry-Run Test with Mock Heuristic Teacher
You can test the entire pipeline locally in ~35 seconds using the built-in mock heuristic teacher:

```powershell
# Activate the virtual environment
.venv\Scripts\activate

# Run the active learning loop on a tiny subset (10 seed docs + scans 20 pool docs)
python scripts/run_active_learning.py --mock --seed_size 10 --pool_size 20 --mine_top_k 5
```

### Option B: Production Run with LLM Teacher & RTX 3080

```powershell
# Activate virtual environment
.venv\Scripts\activate

# Run the production active learning cycle:
# 1,000 seed documents + 500 mined hard cases
python scripts/run_active_learning.py --seed_size 1000 --mine_top_k 500
```

### Running Automated Verification Tests Anytime
```powershell
.venv\Scripts\python -m pytest -v
```

---

## 3. Production Model & Active Learning Results

Following weak supervision by an LLM teacher and **100% human-in-the-loop manual review of 500 mined edge cases**, Student v2 was fine-tuned on 1,500 annotated documents (100,047 lines) on the NVIDIA RTX 3080 GPU.

### Student v3 on held-out lines
* **Clinical Recall**: `98.43%` (about 1.6% of clinical lines were marked as boilerplate)
* **Boilerplate Precision**: `98.39%` (about 1.6% of the lines marked for removal were clinical)
* **Macro F1**: `96.00%`
* The split is by line, so these figures are optimistic: see **Results & Performance** in the [README](../README.md).
* **Artifact Locations**:
  * `artifacts/active_learning/onnx_export/model.onnx` (442.7 MB)
  * `artifacts/active_learning/onnx_export/tokenizer.json` (4.2 MB)

---

## 4. Large-Scale Benchmark on Unseen Cohorts

Measured with Student v2 on 20 September 2026, and not repeated with v3, across **800 real hospital documents** from `D0840/docs` (65k document warehouse) and `denut.rds` (malnutrition patient cohort):
* **Total prompt tokens saved**: **~171,600 prompt tokens** (-23.5% to -35.2% net token reduction).
* **Transport Vouchers (`BT`, `ORDON7`)**: Student v3 learned transport-voucher boilerplate from the curated training slice. Vouchers and clinical letters with checkboxes use the same model inference path; there is no deterministic whole-document shortcut.
* **Interactive Viewer**: [benchmark_viewer.html](file:///artifacts/benchmark_viewer.html) (color-coded side-by-side verification for 50 diverse documents).

---

## 5. Upstream R Integration (`redsan`)

In the `redsan` R package, you can trim documents directly from an `edsan_event_bundle` or `doceds` table:

```r
library(jsonlite)
library(processx)

# Trims doceds table and appends RECTXT_TRIMMED and TRIM_PRESERVED_INTERVALS
trimmed_doceds <- trim_doceds_onnx(bundle$sources$doceds)

# Every preserved line satisfies the Grounding Guarantee:
# substring(raw_rectxt, start, end) == preserved_text (100% auditable)
```

The R entry point is `redsan::trim_doceds_onnx()`. There is no second one in
this repository: `scripts/redsan_trim_demo.R` was removed on 2026-09-21 because
it duplicated the production entry point and allowed its behavior to drift from
the public `redsan` contract.

---

## 6. Hospital Deployment & Air-Gapped HDW Setup

On hospital Health Data Warehouse (HDW) platforms, machines are strictly air-gapped without access to public Hugging Face hubs or GitHub.

### 6.1 Artifact Packaging
Packaging never writes to the training export folder. It stages an allowlist of export files plus the worker and a generated manifest, zips them, then re-opens the archive and fails unless it holds exactly the allowlisted files:

```bash
python scripts/package_artifact.py --version X.Y.Z   # -> artifacts/edsan-doc-trimmer-vX.Y.Z.zip
```

`--version` is required and must be plain X.Y.Z (numbers only, as redsan requires). An existing archive is only overwritten with `--force`, and a warning is printed when git tag `vX.Y.Z` exists but does not point at `HEAD`. The archive, `edsan-doc-trimmer-vX.Y.Z.zip`, contains:
* `model.onnx`: DrBERT ONNX graph used with CUDA, OpenVINO, or CPU providers (442.7 MB)
* `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`: Fast Rust tokenizer assets
* `config.json`: Sequence classification architecture metadata
* `artifact.json`: Generated manifest (version, worker contract read from the packaged worker, `exported_at` from the model file date)
* `trim_batch_service.py`: High-performance batch inference worker implementing `model-only-v1`

The script ends by printing the `redsan::edsan_install_trimmer("<zip>")` command; it never installs into a user cache.

### 6.2 Distributing via Internal GitLab
The release flow is: train -> `package_artifact.py --version X.Y.Z` -> tag `vX.Y.Z` -> upload -> install via redsan. Follow the step-by-step maintainer instructions in **[docs/GITLAB_RELEASE_GUIDE.md](GITLAB_RELEASE_GUIDE.md)** to:
1. Create the tag (`vX.Y.Z`) and release under **Deploy > Releases**.
2. Upload the release zip to the **GitLab Generic Package Registry** via curl.
3. Link the package URL to the release without bloating Git history.

### 6.3 Deployment for R Users (`redsan`)
```r
library(redsan)

# Option A: One-time install from the downloaded zip (the only install path):
edsan_install_trimmer("/path/to/edsan-doc-trimmer-vX.Y.Z.zip")

# Option B: Or point directly to a shared HDW cluster folder:
Sys.setenv(EDSAN_TRIMMER_PATH = "/data/shared/models/edsan-doc-trimmer/vX.Y.Z")

# Python Path (if running in a custom virtual environment):
Sys.setenv(REDSAN_PYTHON_PATH = "/path/to/python")

# Run trimming:
trimmed_bundle <- trim_doceds_onnx(bundle)
```

### 6.4 Deployment for Python Users
```bash
# Option 1: Install with redsan (R) once; the scripts then find the highest
#   installed version: redsan::edsan_install_trimmer("edsan-doc-trimmer-vX.Y.Z.zip")
# Never unpack a release into artifacts/active_learning/onnx_export: it is
#   training output and the scripts never search it.

# Option 2: Set environment variable pointing to pre-extracted folder (or pass --onnx_dir)
export EDSAN_TRIMMER_PATH="/data/shared/models/edsan-doc-trimmer/vX.Y.Z"
# In PowerShell:
# $env:EDSAN_TRIMMER_PATH = "C:\models\edsan-doc-trimmer\vX.Y.Z"

# Auto-resolves and executes:
python scripts/trim_document.py
python scripts/trim_batch_service.py -i input.json -o output.json
```
