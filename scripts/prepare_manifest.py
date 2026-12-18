"""Build reproducible JSONL experiment manifests for SYN (Poisson-Gaussian) or ExDark."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import ExperimentConfig, load_experiment_config
from core.datasets import assign_split
from core.exdark import load_exdark_voc
from core.simulation import create_illumination_field, metadata_to_dict, simulate_low_light
from core.yolo_dataset import load_yolo_dataset


def _stable_seed(base_seed: int, *tokens: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{'|'.join(tokens)}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def build_syn_manifest(
    config: ExperimentConfig,
    images_dir: str | Path,
    labels_dir: str | Path,
    output_dir: str | Path,
    *,
    include_sweep: bool = True,
    include_combined: bool = True,
) -> Path:
    """Generate synthetic low-light images and manifest.jsonl with zero split leakage.

    Splits by source_id BEFORE synthesizing variants so all dark variants of a
    given source image stay in the same train/validation/test partition.
    """
    source_records, _ = load_yolo_dataset(images_dir, labels_dir)
    out_root = Path(output_dir)
    out_images = out_root / "images"
    out_images.mkdir(parents=True, exist_ok=True)
    manifest_path = out_root / "manifest.jsonl"

    sim = config.simulation
    manifest_records: list[dict[str, Any]] = []

    for src in source_records:
        source_id = str(src["source_id"])
        split = assign_split(
            source_id,
            seed=config.split.seed,
            train_ratio=config.split.train,
            validation_ratio=config.split.validation,
        )
        image_bgr = cv2.imread(src["image_path"], cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(f"Cannot read source image: {src['image_path']}")
        height, width = image_bgr.shape[:2]

        # Keep one deterministic illumination field F(p) per source image across sweeps.
        field_seed = _stable_seed(sim.seed, source_id, "field")
        illumination_field = create_illumination_field(height, width, seed=field_seed)

        scenarios: list[tuple[str, float, float]] = []
        if include_sweep:
            for alpha in sim.alphas:
                scenarios.append((f"alpha={alpha:.2f}", float(alpha), float(sim.fixed_sigma_read)))
        if include_combined:
            for item in sim.combined_scenarios:
                scenario_name = str(item["id"])
                scenarios.append(
                    (
                        scenario_name,
                        float(item["alpha"]),
                        float(item["sigma_read"]),
                    )
                )

        for scenario_label, alpha, sigma_read in scenarios:
            variant_seed = _stable_seed(sim.seed, source_id, scenario_label)
            dark_bgr, metadata = simulate_low_light(
                image_bgr,
                alpha=alpha,
                sigma_read=sigma_read,
                photon_scale=sim.photon_scale,
                seed=variant_seed,
                illumination_field=illumination_field,
            )
            slug = scenario_label.replace("=", "_").replace(".", "p")
            out_file = out_images / f"{source_id}__{slug}.png"
            if not cv2.imwrite(str(out_file), dark_bgr):
                raise RuntimeError(f"Failed to write synthetic image: {out_file}")

            manifest_records.append(
                {
                    "image_id": f"{source_id}:{scenario_label}",
                    "source_id": source_id,
                    "split": split,
                    "scenario": scenario_label,
                    "image_path": str(out_file.resolve()),
                    "reference_image_path": str(Path(src["image_path"]).resolve()),
                    "width": width,
                    "height": height,
                    "annotations": src["annotations"],
                    "categories": src["categories"],
                    "simulation": metadata_to_dict(metadata),
                    "source": "SYN",
                }
            )

    with manifest_path.open("w", encoding="utf-8") as handle:
        for record in manifest_records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return manifest_path


def build_exdark_manifest(
    annotations_dir: str | Path,
    images_dir: str | Path,
    output_dir: str | Path,
) -> Path:
    """Build test-only manifest.jsonl for ExDark VOC annotations (mapped COCO classes)."""
    records, _ = load_exdark_voc(annotations_dir, images_dir)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    manifest_path = out_root / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build reproducible manifest.jsonl for SYN or ExDark experiments."
    )
    parser.add_argument(
        "--source",
        choices=("yolo", "exdark"),
        required=True,
        help="Input source type: 'yolo' for SYN generation or 'exdark' for real low-light.",
    )
    parser.add_argument(
        "--config",
        default="configs/experiment.json",
        help="Path to experiment JSON config (used for SYN).",
    )
    parser.add_argument(
        "--images-dir",
        required=True,
        help="Directory containing input images.",
    )
    parser.add_argument(
        "--labels-dir",
        help="Directory containing YOLO .txt labels (required for --source yolo).",
    )
    parser.add_argument(
        "--annotations-dir",
        help="Directory containing ExDark VOC .xml annotations (required for --source exdark).",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Output directory where manifest.jsonl (and SYN PNGs) will be written.",
    )
    parser.add_argument(
        "--no-sweep",
        action="store_true",
        help="Skip brightness alpha sweep branch (SYN only).",
    )
    parser.add_argument(
        "--no-combined",
        action="store_true",
        help="Skip combined S1-S5 scenarios (SYN only).",
    )
    args = parser.parse_args()

    if args.source == "yolo":
        if not args.labels_dir:
            parser.error("--labels-dir is required when --source yolo")
        config = load_experiment_config(args.config)
        manifest_path = build_syn_manifest(
            config,
            args.images_dir,
            args.labels_dir,
            args.output_dir,
            include_sweep=not args.no_sweep,
            include_combined=not args.no_combined,
        )
    else:
        if not args.annotations_dir:
            parser.error("--annotations-dir is required when --source exdark")
        manifest_path = build_exdark_manifest(
            args.annotations_dir,
            args.images_dir,
            args.output_dir,
        )

    print(f"Manifest written to: {manifest_path}")


if __name__ == "__main__":
    main()
