# TRIghigliottina - Git Release Manifest

This repository is intended to contain the code, configuration, documentation,
final report, and small reproducibility assets required to inspect and run the
TRIghigliottina project in light mode.

Heavy artifacts are intentionally excluded from Git and must be provided
separately through the Drive artifact pack described in `DRIVE_ARTIFACTS.md`.

## Include in Git

Core code:

- `main.py`
- `src/`
- `scripts/`
- `configs/`
- `requirements.txt`
- `requirements-dl.txt`
- `requirements-lora.txt`

Project documentation:

- `README.md`
- `docs/`
- `report_template/ghigliottina1_report/`

Small data/configuration files:

- `data/raw/dataset/train.json`
- `data/raw/dataset/test.json`
- `data/raw/lexical_resources/`
- `data/lexical_resources/`
- `data/cache/shortlist/best_shortlist_config.json`

Final reproducibility summaries:

- `results/final_baseline/`
- `results/final_end_to_end_trifusion/`
- `diagnostics/final_pipeline_verification/`
- `diagnostics/final_graph_depth_check/`

## Exclude from Git

Local environment and tooling:

- `.venv/`
- `.claude/`

Heavy data and cache:

- `cache/`
- `data/cache/` except `data/cache/shortlist/best_shortlist_config.json`
- `data/corpora/`
- `data/corpus_indices/`
- `data/external_corpora/`
- `data/raw/papers/`
- `data/cross_encoder_v2/`

Models and release archives:

- `models/`
- `dist/`
- `Risorse/`

Archived experiments:

- `archive/`
- `results/archive/`
- `scripts/archive/`

## Expected Workflow

Light mode:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 scripts/verify_final_pipeline.py
```

Full mode:

1. Clone the Git repository.
2. Download the Drive artifact pack.
3. Copy the heavy artifact folders back into the project root.
4. Run the final verification and pipeline commands described in `README.md`.

