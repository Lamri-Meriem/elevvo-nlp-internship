"""Local-only run logging with Trackio."""
import os

from src.data import RESULTS, ROOT, load_config, read_json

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


def main():
    """Log the finished runs from their saved results. Local only: `trackio show` opens them on this computer."""
    news, bills = read_json(RESULTS / "metrics.json"), read_json(RESULTS / "billsum.json")
    cfg, flat = load_config(), lambda t: {k: v["score"] for k, v in t.items()}
    seconds = news["run"]["runs"]["main"]["seconds"]
    for system, scores in news["views"]["all"]["scores"].items():
        extra = {"model": cfg["model"]["name"], **cfg["decoding"]} if system == "bart" else cfg["extractive"]
        log_run(f"news-{system}", {"data": "3,000 test articles", **extra}, flat(scores), seconds if system == "bart" else 0)
    b = cfg["billsum"]
    keep = {k: b[k] for k in ("model", "epochs", "batch_size", "learning_rate", "warmup_share", "weight_decay")}
    for system in ("before", "before_long", "after"):
        time_used = bills["run"]["training"]["seconds"] if system == "after" else bills["run"]["runs"][system]["seconds"]
        log_run(f"billsum-{system}", {"data": "1,000 test bills", **keep}, flat(bills["views"]["all"]["scores"][system]), time_used)


if __name__ == "__main__":
    main()
