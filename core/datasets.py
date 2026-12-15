import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DatasetSplit:
    train: tuple[str, ...]
    validation: tuple[str, ...]
    test: tuple[str, ...]


def assign_split(
    source_id: str,
    *,
    seed: int,
    train_ratio: float,
    validation_ratio: float,
) -> str:
    if train_ratio < 0 or validation_ratio < 0 or train_ratio + validation_ratio >= 1:
        raise ValueError("Split ratios must be non-negative and sum to less than 1.")
    digest = hashlib.sha256(f"{seed}:{source_id}".encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") / float(2**64)
    if bucket < train_ratio:
        return "train"
    if bucket < train_ratio + validation_ratio:
        return "validation"
    return "test"


def split_source_ids(
    source_ids: list[str],
    *,
    seed: int,
    train_ratio: float,
    validation_ratio: float,
) -> DatasetSplit:
    unique_ids = sorted(set(source_ids))
    if not unique_ids:
        raise ValueError("source_ids cannot be empty.")
    groups: dict[str, list[str]] = {"train": [], "validation": [], "test": []}
    for source_id in unique_ids:
        split = assign_split(
            source_id,
            seed=seed,
            train_ratio=train_ratio,
            validation_ratio=validation_ratio,
        )
        groups[split].append(source_id)
    if not all(groups.values()):
        raise ValueError("The split produced an empty partition; use a larger dataset.")
    return DatasetSplit(
        train=tuple(groups["train"]),
        validation=tuple(groups["validation"]),
        test=tuple(groups["test"]),
    )


def load_coco_annotations(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as annotations_file:
        annotations = json.load(annotations_file)
    required = {"images", "annotations", "categories"}
    missing = required.difference(annotations)
    if missing:
        raise ValueError(f"COCO annotations missing keys: {sorted(missing)}")
    return annotations
