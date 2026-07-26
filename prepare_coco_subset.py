"""
prepare_coco_subset.py
Prepare a clean subset of a COCO-style dataset for retrieval experiments.
"""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError


DEFAULT_CATEGORIES = ["dog", "cat", "car", "bus", "bicycle", "person"]
DEFAULT_MAX_PER_CATEGORY = 180


@dataclass(frozen=True)
class COCOSource:
    """Resolved COCO annotation file and matching image directory."""

    dataset_root: Path
    annotation_file: Path
    image_dir: Path
    split_name: str


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Prepare a clean COCO subset for the image retrieval project.",
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=None,
        help="Optional raw dataset root. Auto-detected when omitted.",
    )
    parser.add_argument(
        "--annotation-file",
        type=Path,
        default=None,
        help="Optional COCO instances JSON path. Auto-detected when omitted.",
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=None,
        help="Optional image directory. Auto-detected when omitted.",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        default=DEFAULT_CATEGORIES,
        help="Category names to keep.",
    )
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=DEFAULT_MAX_PER_CATEGORY,
        help="Maximum number of valid images to keep per category.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("dataset/images"),
        help="Cleaned image output directory.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Directory used for summary outputs.",
    )
    return parser.parse_args()


def detect_coco_source(
    project_root: Path,
    raw_root: Path | None = None,
    annotation_file: Path | None = None,
    image_dir: Path | None = None,
) -> COCOSource:
    """Detect the usable COCO annotation file and image folder."""
    if annotation_file and image_dir:
        resolved_annotation = annotation_file.resolve()
        resolved_image_dir = image_dir.resolve()
        dataset_root = raw_root.resolve() if raw_root else resolved_annotation.parents[1]
        return COCOSource(
            dataset_root=dataset_root,
            annotation_file=resolved_annotation,
            image_dir=resolved_image_dir,
            split_name=resolved_image_dir.name,
        )

    candidate_roots: list[Path] = []
    if raw_root is not None:
        candidate_roots.append(raw_root.resolve())
    else:
        candidate_roots.extend(
            [
                project_root / "data_raw" / "coco",
                project_root / "data_raw",
                project_root / "coco",
                project_root / "data",
            ]
        )

    seen_roots: set[Path] = set()
    for candidate in candidate_roots:
        if candidate.exists():
            resolved = candidate.resolve()
            if resolved not in seen_roots:
                seen_roots.add(resolved)

    discovered_roots = sorted(
        {path.parents[1].resolve() for path in project_root.rglob("instances_*.json")}
    )
    for root in discovered_roots:
        if root not in seen_roots:
            seen_roots.add(root)

    preferred_splits = [
        ("val2017", "instances_val2017.json"),
        ("train2017", "instances_train2017.json"),
    ]

    for root in seen_roots:
        annotations_dir = root / "annotations"
        for split_name, annotation_name in preferred_splits:
            candidate_annotation = annotations_dir / annotation_name
            candidate_image_dir = root / split_name
            if candidate_annotation.is_file() and candidate_image_dir.is_dir():
                return COCOSource(
                    dataset_root=root,
                    annotation_file=candidate_annotation,
                    image_dir=candidate_image_dir,
                    split_name=split_name,
                )

    raise FileNotFoundError(
        "Could not auto-detect a usable COCO dataset. "
        "Expected a directory with annotations/instances_*.json and train2017 or val2017."
    )


def load_coco_annotations(annotation_file: Path) -> dict[str, Any]:
    """Load the COCO instances annotation file."""
    with annotation_file.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def validate_image(image_path: Path) -> tuple[bool, str | None]:
    """Check whether an image exists and can be opened by PIL."""
    if not image_path.is_file():
        return False, "missing_file"

    try:
        with Image.open(image_path) as image:
            image.verify()
        with Image.open(image_path) as image:
            image.convert("RGB")
        return True, None
    except (UnidentifiedImageError, OSError, ValueError):
        return False, "unreadable_image"


def prepare_subset(
    source: COCOSource,
    categories: list[str],
    max_per_class: int,
    output_dir: Path,
    results_dir: Path,
) -> dict[str, Any]:
    """Prepare the cleaned subset and return a summary dictionary."""
    coco = load_coco_annotations(source.annotation_file)

    categories_by_name = {item["name"]: item["id"] for item in coco.get("categories", [])}
    category_name_by_id = {category_id: name for name, category_id in categories_by_name.items()}
    requested_names = [name.strip() for name in categories if name.strip()]
    missing_names = [name for name in requested_names if name not in categories_by_name]
    if missing_names:
        raise ValueError(
            f"Requested categories not found in annotations: {', '.join(missing_names)}"
        )

    images_by_id = {item["id"]: item for item in coco.get("images", [])}
    image_ids_by_category: dict[str, set[int]] = {name: set() for name in requested_names}

    for annotation in coco.get("annotations", []):
        category_name = category_name_by_id.get(annotation["category_id"])
        if category_name is not None:
            if category_name in image_ids_by_category:
                image_ids_by_category[category_name].add(annotation["image_id"])

    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    for existing_file in output_dir.iterdir():
        if existing_file.is_file():
            existing_file.unlink()

    selected_images: dict[int, dict[str, Any]] = {}
    per_category_counts = {name: 0 for name in requested_names}
    invalid_images: dict[int, str] = {}

    for category_name in requested_names:
        candidate_ids = sorted(image_ids_by_category[category_name])
        for image_id in candidate_ids:
            if per_category_counts[category_name] >= max_per_class:
                break

            image_info = images_by_id.get(image_id)
            if image_info is None:
                invalid_images[image_id] = "missing_metadata"
                continue

            image_path = source.image_dir / image_info["file_name"]
            if image_id not in selected_images and image_id not in invalid_images:
                is_valid, reason = validate_image(image_path)
                if not is_valid:
                    invalid_images[image_id] = reason or "invalid_image"
                    continue

                selected_images[image_id] = {
                    "image_id": image_id,
                    "file_name": image_info["file_name"],
                    "source_path": str(image_path.resolve()),
                    "categories": set(),
                }

            if image_id in selected_images:
                selected_images[image_id]["categories"].add(category_name)
                per_category_counts[category_name] += 1

    copied_files: list[str] = []
    for image_id in sorted(selected_images):
        record = selected_images[image_id]
        source_path = Path(record["source_path"])
        destination_path = output_dir / record["file_name"]
        shutil.copy2(source_path, destination_path)
        copied_files.append(str(destination_path.resolve()))
        record["output_path"] = str(destination_path.resolve())
        record["categories"] = sorted(record["categories"])

    summary_path = results_dir / "prepare_subset_summary.json"
    summary = {
        "dataset_type": "coco",
        "dataset_root": str(source.dataset_root.resolve()),
        "annotation_file": str(source.annotation_file.resolve()),
        "image_dir": str(source.image_dir.resolve()),
        "split_name": source.split_name,
        "requested_categories": requested_names,
        "max_per_category": max_per_class,
        "per_category_counts": per_category_counts,
        "total_unique_images": len(selected_images),
        "invalid_image_count": len(invalid_images),
        "invalid_images": invalid_images,
        "output_dir": str(output_dir.resolve()),
        "summary_path": str(summary_path.resolve()),
        "copied_files": copied_files,
    }

    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    return summary


def print_summary(summary: dict[str, Any]) -> None:
    """Print a compact terminal summary."""
    print("=" * 60)
    print("Dataset Preparation Summary")
    print("=" * 60)
    print(f"Dataset root : {summary['dataset_root']}")
    print(f"Annotations  : {summary['annotation_file']}")
    print(f"Image source : {summary['image_dir']}")
    print(f"Output dir   : {summary['output_dir']}")
    print(f"Split        : {summary['split_name']}")
    print("")
    print("Per-category counts:")
    for category_name, count in summary["per_category_counts"].items():
        print(f"  - {category_name}: {count}")
    print("")
    print(f"Total unique images : {summary['total_unique_images']}")
    print(f"Invalid images      : {summary['invalid_image_count']}")
    print(f"Summary JSON        : {summary['summary_path']}")


def main() -> None:
    """Run dataset preparation from the command line."""
    args = parse_args()
    project_root = Path(__file__).resolve().parent
    source = detect_coco_source(
        project_root=project_root,
        raw_root=args.raw_root,
        annotation_file=args.annotation_file,
        image_dir=args.image_dir,
    )
    summary = prepare_subset(
        source=source,
        categories=args.classes,
        max_per_class=args.max_per_class,
        output_dir=(project_root / args.output_dir).resolve()
        if not args.output_dir.is_absolute()
        else args.output_dir.resolve(),
        results_dir=(project_root / args.results_dir).resolve()
        if not args.results_dir.is_absolute()
        else args.results_dir.resolve(),
    )
    print_summary(summary)


if __name__ == "__main__":
    main()
