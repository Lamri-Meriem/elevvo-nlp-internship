"""Local-only run logging with Trackio."""
import os

from src.data import ROOT, load_config

for _name in ("TRACKIO_SPACE_ID", "TRACKIO_SERVER_URL", "TRACKIO_WRITE_TOKEN",
              "TRACKIO_BUCKET_ID", "TRACKIO_DATASET_ID", "TRACKIO_WEBHOOK_URL"):
    os.environ.pop(_name, None)
os.environ["TRACKIO_DIR"] = str(ROOT / load_config()["tracking"]["dir"])
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

import trackio  # noqa: E402  (TRACKIO_DIR must be set first)


def log_run(name, config, metrics, seconds):
    """Save one finished run: its config with the seed, metrics and runtime."""
    cfg = load_config()
    trackio.init(project=cfg["tracking"]["project"], name=name, embed=False,
                 config={"seed": cfg["seed"], **config}, auto_log_cpu=False, auto_log_gpu=False)
    trackio.log({**{k: v for k, v in metrics.items() if isinstance(v, (int, float))}, "runtime_seconds": seconds})
    trackio.finish()
