"""Measure model initialization and repeated full-image BiRefNet processing."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import Settings
from app.services import BackgroundRemover, ImageProcessor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--runs", type=int, default=2)
    args = parser.parse_args()
    if not args.image.is_file() or args.runs < 1:
        parser.error("Provide an existing image and --runs >= 1.")
    started = time.perf_counter()
    settings = Settings()
    remover = BackgroundRemover(settings)
    processor = ImageProcessor(settings, remover)
    print(json.dumps({"model": settings.rembg_model,
                      "model_initialization_seconds": round(time.perf_counter() - started, 3),
                      "providers": remover.session.inner_session.get_providers()}), flush=True)
    for run in range(1, args.runs + 1):
        result = processor.process(args.image)
        print(json.dumps({"run": run, **result.metadata}), flush=True)


if __name__ == "__main__":
    main()
