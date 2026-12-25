# Phase 0: Setup

## What I did
- Checked the laptop:

| Resource | Found | What it means |
|---|---|---|
| Python | 3.12.0 (3.11 and 3.8 also installed) | Use 3.12 |
| CPU | Ryzen 7 PRO 3700U, 4 cores / 8 threads | Fine for TF-IDF, slow for transformers |
| GPU | Integrated Radeon Vega 10, no NVIDIA GPU | Plan for CPU-only runs |
| RAM | 13.9 GB total, 1.2 GB free when checked | Close other apps before model runs |
| Disk | 243 GB free | Not a constraint |

- Created the venv, project folders, config.yaml, .gitignore and CLAUDE.md
  (working notes, not included in this repo).
- Installed and pinned Trackio, matplotlib and pytest. PyYAML came with
  Trackio and is pinned because the code loads config.yaml with it.
- Installed and pinned scikit-learn, CPU-only torch, transformers, pandas and
  pyarrow after free RAM rose to 3.4 GB. All of them import correctly.
- Used the Trackio docs to log a dummy run outside the project. The data
  was written to the local folder I chose.

## Why
- Pinned versions and one config file make runs repeatable.
- Data, models and tracking logs are ignored by git, so they are not committed.
- Trackio is local when no Space, bucket, dataset or server is set. None of the
  related environment variables were set on this machine.

## What I learned
- Compute is the main limit. Favour small pretrained models used for inference,
  and time a small sample before any full run.
- Free RAM is the most immediate risk.
- The Trackio docs do not say whether it sends telemetry, so "local only" means
  I configured no sync, not that I proved there is no network traffic.

## Still open
- There are no project tests yet. They start in Phase 4.
