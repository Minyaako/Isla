"""Build/resume the local neural memory annotations. No training or cloud API."""
from __future__ import annotations
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import time
from memosearch.extraction import extract, cache_path, atomic_json


def run_build(text, callback=None, batch_size=16, device=None):
    from sidehub import Run
    configured = bool(os.environ.get("SIDEHUB_CONFIG") or os.environ.get("SIDEHUB_URL") or
                      (Path.home() / ".side-screen-hub/experiments/experiment-connection.json").exists())
    monitor = Run("红楼梦自动记忆图", project="MemoSearch", source="local-memosearch", kind="local") if configured else nullcontext(None)
    if not configured:
        print("SideHub connection not configured; local progress remains available.", flush=True)
    status = cache_path(text).with_suffix(".status.json")
    started = time.perf_counter()

    def save_status(data):
        try:
            atomic_json(status, data)
        except OSError:
            print("Local progress file is busy; extraction and batch checkpoints continue.", flush=True)

    with monitor as run:
        def progress(current, total, stage):
            save_status(dict(current=current, total=total, stage=stage, state="running",
                                     elapsed=round(time.perf_counter() - started, 1)))
            if run:
                run.update(current, total, unit="sentences", stage=stage)
            if callback:
                callback(current, total, stage)
            if current == total or current % (batch_size * 20) == 0:
                print(json.dumps(dict(current=current, total=total, stage=stage), ensure_ascii=False), flush=True)
        try:
            result = extract(text, progress=progress, batch_size=batch_size, device=device)
            save_status(dict(current=len(result["sentences"]), total=len(result["sentences"]),
                                     stage="完成", state="complete", elapsed=round(time.perf_counter() - started, 1)))
            return result
        except Exception as error:
            save_status(dict(state="failed", error=type(error).__name__))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("corpus", nargs="?", default="data/hongloumeng.txt")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", type=int, default=None)
    args = parser.parse_args()
    run_build(Path(args.corpus).read_text(encoding="utf-8"), batch_size=args.batch_size, device=args.device)
