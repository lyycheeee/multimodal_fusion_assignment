"""
build_index.py
Build a CLIP feature index from images in dataset/images.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

from feature_extractor import CLIPFeatureExtractor

try:
    import faiss
except ImportError:  # pragma: no cover - handled at runtime
    faiss = None


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Build a CLIP feature index from dataset/images.",
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path("dataset/images"),
        help="Directory containing the cleaned image subset.",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=Path("index_data"),
        help="Directory where index files will be saved.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size used during CLIP feature extraction.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="openai/clip-vit-base-patch32",
        help="Hugging Face CLIP model name.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help='Optional device override such as "cpu" or "cuda".',
    )
    parser.add_argument(
        "--skip-faiss",
        action="store_true",
        help="Skip creating the FAISS .index file.",
    )
    return parser.parse_args()


def is_supported_image(path: Path) -> bool:
    """Return True when a file extension is supported."""
    return path.suffix.lower() in SUPPORTED_EXTENSIONS


def load_valid_rgb_image(image_path: Path) -> Image.Image:
    """Load an image into memory as a valid RGB PIL image."""
    try:
        with Image.open(image_path) as image:
            image.verify()
        with Image.open(image_path) as image:
            rgb_image = image.convert("RGB")
            rgb_image.load()
        return rgb_image
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"Invalid image file: {image_path}") from exc


def collect_valid_images(source_dir: Path) -> tuple[list[Path], list[Image.Image], list[str]]:
    """Scan the source directory and return valid image paths and loaded images."""
    all_paths = sorted(
        path.resolve()
        for path in source_dir.rglob("*")
        if path.is_file() and is_supported_image(path)
    )

    valid_paths: list[Path] = []
    valid_images: list[Image.Image] = []
    skipped_messages: list[str] = []

    for image_path in all_paths:
        try:
            valid_images.append(load_valid_rgb_image(image_path))
            valid_paths.append(image_path)
        except ValueError:
            skipped_messages.append(f"Skipped unreadable image: {image_path}")

    return valid_paths, valid_images, skipped_messages


def write_image_paths(image_paths: list[Path], output_file: Path) -> None:
    """Write one absolute image path per line."""
    with output_file.open("w", encoding="utf-8") as handle:
        for image_path in image_paths:
            handle.write(f"{image_path}\n")


def save_metadata(
    index_dir: Path,
    source_dir: Path,
    features: np.ndarray,
    model_name: str,
    skipped_messages: list[str],
    faiss_index_built: bool,
) -> None:
    """Write metadata.json for the built index."""
    metadata: dict[str, Any] = {
        "num_images": int(features.shape[0]),
        "feature_dim": int(features.shape[1]),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_dir": str(source_dir.resolve()),
        "model_name": model_name,
        "skipped_images": skipped_messages,
        "faiss_index_path": str((index_dir / "image_features.index").resolve()),
        "faiss_index_built": faiss_index_built,
        "similarity_metric": "cosine_similarity_via_l2_normalized_inner_product",
    }
    metadata_path = index_dir / "metadata.json"
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)


def build_faiss_index(features: np.ndarray, output_file: Path) -> bool:
    """Build and save a FAISS inner-product index from normalized features."""
    if faiss is None:
        return False

    contiguous_features = np.ascontiguousarray(features.astype(np.float32))
    index = faiss.IndexFlatIP(contiguous_features.shape[1])
    index.add(contiguous_features)
    faiss.write_index(index, str(output_file))
    return True


def main() -> None:
    """Build the feature index."""
    args = parse_args()
    project_root = Path(__file__).resolve().parent
    source_dir = (
        args.source_dir.resolve()
        if args.source_dir.is_absolute()
        else (project_root / args.source_dir).resolve()
    )
    index_dir = (
        args.index_dir.resolve()
        if args.index_dir.is_absolute()
        else (project_root / args.index_dir).resolve()
    )

    if not source_dir.is_dir():
        raise FileNotFoundError(
            f"Source image directory not found: {source_dir}\n"
            "Run prepare_coco_subset.py first."
        )

    valid_paths, valid_images, skipped_messages = collect_valid_images(source_dir)
    if not valid_paths:
        raise ValueError(
            f"No valid images found in {source_dir}. "
            "Check the dataset/images directory contents first."
        )

    extractor = CLIPFeatureExtractor(model_name=args.model_name, device=args.device)
    features = extractor.extract_features_from_pil_images(
        valid_images,
        batch_size=args.batch_size,
    )

    if features.shape[0] != len(valid_paths):
        raise RuntimeError(
            "Feature count does not match the number of validated image paths. "
            "Index build aborted to avoid path-feature misalignment."
        )

    index_dir.mkdir(parents=True, exist_ok=True)
    np.save(index_dir / "db_features.npy", features.astype(np.float32))
    write_image_paths(valid_paths, index_dir / "image_paths.txt")
    faiss_index_built = False
    if not args.skip_faiss:
        faiss_index_built = build_faiss_index(features, index_dir / "image_features.index")
    save_metadata(
        index_dir=index_dir,
        source_dir=source_dir,
        features=features,
        model_name=args.model_name,
        skipped_messages=skipped_messages,
        faiss_index_built=faiss_index_built,
    )

    print("=" * 60)
    print("Index Build Summary")
    print("=" * 60)
    print(f"Source dir   : {source_dir}")
    print(f"Index dir    : {index_dir}")
    print(f"Valid images : {len(valid_paths)}")
    print(f"Feature dim  : {features.shape[1]}")
    print(f"Skipped      : {len(skipped_messages)}")
    print(f"FAISS index  : {'created' if faiss_index_built else 'not created'}")


if __name__ == "__main__":
    main()
