"""CLI entry point to run batch B0-B3 detection & latency experiments."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core import UltralyticsDetector, load_experiment_config, run_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run B0-B3 low-light DSP + YOLO benchmark experiment from a JSONL manifest."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT_DIR / "configs" / "experiment.json",
        help="Path to experiment JSON config.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="Path to dataset JSONL manifest.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT_DIR / "results",
        help="Directory to write metrics.json and per-config predictions.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=None,
        help="Optional split filter, e.g. --splits test",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_experiment_config(args.config)
    detector = UltralyticsDetector(
        config.detector.model,
        imgsz=config.detector.imgsz,
        confidence_threshold=config.detector.confidence_threshold,
        nms_iou=config.detector.nms_iou,
        device=config.detector.device,
        ap_confidence_threshold=config.detector.ap_confidence_threshold,
    )
    splits = set(args.splits) if args.splits else None
    results = run_experiment(
        config=config,
        manifest_path=args.manifest,
        detector=detector,
        output_dir=args.output,
        splits=splits,
    )
    print(f"Completed experiment '{results['experiment']}'. Saved to {args.output / 'metrics.json'}")


if __name__ == "__main__":
    main()
