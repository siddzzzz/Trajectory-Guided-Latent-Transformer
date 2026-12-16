# TGL ICML — Google Colab Pro Upload & Execution Guide

## 1. What to Upload to Google Drive
Upload ONLY this `colab_upload/` folder (or upload `colab_upload.zip` and extract it) into your Google Drive at:
`MyDrive/TGL_ICML/`

Exact structure inside `MyDrive/TGL_ICML/`:
- `models/` (`__init__.py`, `modern_backbone.py`, `tgl_modern.py`, `llm_tgl_adapter.py`, `baseline_transformer.py`, `tgl_transformer.py`, `tgl_transformer_v2.py`)
- `scripts/` (`run_icml_cloud_suite.py`, `generate_icml_figures.py`, `populate_paper_tables.py`)
- `tests/` (`test_icml_pipeline.py`)
- `dataset.py`, `train.py`, `train_llm_adapter.py`, `eval_icml_suite.py`, `test_intervention.py`
- `requirements_colab.txt`, `README_COLAB.md`, `TGL_ICML_Colab_Pro.ipynb`

Total upload size is under **300 KB** (datasets are automatically streamed and cached inside Drive on Colab).

## 2. How to Run in Google Colab Pro
1. Open Google Colab (`https://colab.research.google.com/`), go to **File -> Open notebook -> Google Drive**, and open `TGL_ICML/TGL_ICML_Colab_Pro.ipynb`.
2. Switch Runtime to **GPU (A100 40GB or L4 24GB)**.
3. Configure `SCALE_TIER` and `OWT_MAX_TOKENS` in **Cell 4** (`colab_190m` + `300M tokens` for monthly Pro credits, or `hero_350m` + `300M-1.1B tokens` on L4/A100).
4. Run cells top-to-bottom.

## 3. Crash-Proof Auto-Saving & Resume (Zero Lost Progress)
- Every `train.py` run saves intermediate checkpoints atomically every **500 steps** OR every **15 minutes** (whichever occurs first) AND on epoch completion / interrupt, immediately mirroring `latest_checkpoint_*.pt`, `best_model_*.pt`, and `metrics_*.json` to `MyDrive/TGL_ICML_PERSIST/checkpoints/...`.
- `train_llm_adapter.py` saves mid-epoch checkpoints every **250 steps** OR **15 minutes** to `latest_llm_tgl_adapter.pt` + Drive.
- If Colab disconnects or times out: simply reconnect, mount Drive, and re-run the notebook. Finished runs are skipped automatically, and any interrupted run restores from Drive and resumes at the exact step and epoch!
