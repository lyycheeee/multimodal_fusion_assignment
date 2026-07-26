"""
evaluate_retrieval.py
Generate a lightweight retrieval evaluation CSV for the course project.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

from search_engine import SearchEngine


DEFAULT_CATEGORIES = ["dog", "cat", "car", "bus", "bicycle", "person"]
DEFAULT_TEXT_QUERIES = {
    "dog": ["a dog running on grass", "a dog outdoors"],
    "cat": ["a cat sitting indoors", "a cat on a chair"],
    "car": ["a car on the road", "a parked car on the street"],
    "bus": ["a bus on the street", "a city bus"],
    "bicycle": ["a person riding a bicycle", "a bicycle parked outside"],
    "person": ["a person standing outside", "a person walking"],
}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate retrieval performance and write test_results.csv.",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=Path("index_data"),
        help="Directory containing the retrieval index.",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=Path("test_results.csv"),
        help="CSV file to write evaluation results into.",
    )
    parser.add_argument(
        "--annotation-file",
        type=Path,
        default=Path("data_raw/coco/annotations/instances_val2017.json"),
        help="COCO instances annotation file used to derive labels.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Top-K used for retrieval evaluation.",
    )
    parser.add_argument(
        "--image-queries-per-category",
        type=int,
        default=2,
        help="Number of image-query test cases sampled for each category.",
    )
    return parser.parse_args()


def resolve_project_path(project_root: Path, path: Path) -> Path:
    """Resolve a path relative to the project root when needed."""
    return path.resolve() if path.is_absolute() else (project_root / path).resolve()


def build_filename_category_map(annotation_file: Path) -> dict[str, set[str]]:
    """Map each image filename to the set of selected COCO categories it contains."""
    with annotation_file.open("r", encoding="utf-8") as handle:
        coco = json.load(handle)

    categories_by_id = {item["id"]: item["name"] for item in coco.get("categories", [])}
    images_by_id = {item["id"]: item["file_name"] for item in coco.get("images", [])}
    filename_to_categories: dict[str, set[str]] = {}

    for annotation in coco.get("annotations", []):
        category_name = categories_by_id.get(annotation["category_id"])
        if category_name not in DEFAULT_CATEGORIES:
            continue
        filename = images_by_id.get(annotation["image_id"])
        if filename is None:
            continue
        filename_to_categories.setdefault(filename, set()).add(category_name)

    return filename_to_categories


def collect_image_queries(
    engine: SearchEngine,
    filename_to_categories: dict[str, set[str]],
    per_category_limit: int,
) -> list[tuple[str, str]]:
    """Select labeled image queries from the indexed dataset."""
    selected_counts = {category: 0 for category in DEFAULT_CATEGORIES}
    image_queries: list[tuple[str, str]] = []

    for image_path in engine.image_paths:
        categories = filename_to_categories.get(image_path.name, set())
        for category in DEFAULT_CATEGORIES:
            if category in categories and selected_counts[category] < per_category_limit:
                image_queries.append((str(image_path), category))
                selected_counts[category] += 1
                break

        if all(count >= per_category_limit for count in selected_counts.values()):
            break

    return image_queries


def evaluate_text_query(
    engine: SearchEngine,
    query: str,
    expected_category: str,
    top_k: int,
    filename_to_categories: dict[str, set[str]],
) -> dict[str, Any]:
    """Evaluate one text query and return a CSV row."""
    start_time = time.perf_counter()
    results = engine.search_by_text(query, top_k=top_k)
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    return build_result_row(
        query_type="text",
        query=query,
        expected_category=expected_category,
        results=results,
        elapsed_ms=elapsed_ms,
        top_k=top_k,
        filename_to_categories=filename_to_categories,
    )


def evaluate_image_query(
    engine: SearchEngine,
    query_image_path: str,
    expected_category: str,
    top_k: int,
    filename_to_categories: dict[str, set[str]],
) -> dict[str, Any]:
    """Evaluate one image query and return a CSV row."""
    start_time = time.perf_counter()
    results = engine.search_by_image(query_image_path, top_k=top_k)
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    return build_result_row(
        query_type="image",
        query=query_image_path,
        expected_category=expected_category,
        results=results,
        elapsed_ms=elapsed_ms,
        top_k=top_k,
        filename_to_categories=filename_to_categories,
    )


def build_result_row(
    query_type: str,
    query: str,
    expected_category: str,
    results: list[dict[str, Any]],
    elapsed_ms: float,
    top_k: int,
    filename_to_categories: dict[str, set[str]],
) -> dict[str, Any]:
    """Convert retrieval results into one evaluation row."""
    filenames = [item["filename"] for item in results]
    scores = [float(item["score"]) for item in results]
    category_hits = [
        expected_category in filename_to_categories.get(filename, set())
        for filename in filenames
    ]

    top1_hit = bool(category_hits[0]) if category_hits else False
    topk_hit = any(category_hits[:top_k])
    average_score = sum(scores) / len(scores) if scores else 0.0

    return {
        "query_type": query_type,
        "query": query,
        "expected_category": expected_category,
        "top_k": top_k,
        "response_time_ms": round(elapsed_ms, 3),
        "top1_hit": int(top1_hit),
        "topk_hit": int(topk_hit),
        "average_score": round(average_score, 6),
        "returned_filenames": "|".join(filenames),
        "returned_scores": "|".join(f"{score:.6f}" for score in scores),
    }


def write_csv(rows: list[dict[str, Any]], output_file: Path) -> None:
    """Write evaluation rows to CSV."""
    fieldnames = [
        "query_type",
        "query",
        "expected_category",
        "top_k",
        "response_time_ms",
        "top1_hit",
        "topk_hit",
        "average_score",
        "returned_filenames",
        "returned_scores",
    ]
    with output_file.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_summary(rows: list[dict[str, Any]], output_file: Path) -> None:
    """Print a compact evaluation summary."""
    top1_hits = sum(int(row["top1_hit"]) for row in rows)
    topk_hits = sum(int(row["topk_hit"]) for row in rows)
    average_latency = sum(float(row["response_time_ms"]) for row in rows) / len(rows)

    print("=" * 60)
    print("Evaluation Summary")
    print("=" * 60)
    print(f"Total test cases : {len(rows)}")
    print(f"Top-1 hit rate   : {top1_hits}/{len(rows)} = {top1_hits / len(rows):.2%}")
    print(f"Top-K hit rate   : {topk_hits}/{len(rows)} = {topk_hits / len(rows):.2%}")
    print(f"Avg latency (ms) : {average_latency:.3f}")
    print(f"CSV output       : {output_file}")


def main() -> None:
    """Run the retrieval evaluation and write test_results.csv."""
    args = parse_args()
    project_root = Path(__file__).resolve().parent

    index_dir = resolve_project_path(project_root, args.index_dir)
    output_file = resolve_project_path(project_root, args.output_file)
    annotation_file = resolve_project_path(project_root, args.annotation_file)

    if not annotation_file.is_file():
        raise FileNotFoundError(f"Annotation file not found: {annotation_file}")

    engine = SearchEngine(index_dir=index_dir)
    filename_to_categories = build_filename_category_map(annotation_file)
    rows: list[dict[str, Any]] = []

    for category, queries in DEFAULT_TEXT_QUERIES.items():
        for query in queries:
            rows.append(
                evaluate_text_query(
                    engine=engine,
                    query=query,
                    expected_category=category,
                    top_k=args.top_k,
                    filename_to_categories=filename_to_categories,
                )
            )

    image_queries = collect_image_queries(
        engine=engine,
        filename_to_categories=filename_to_categories,
        per_category_limit=args.image_queries_per_category,
    )
    for query_image_path, category in image_queries:
        rows.append(
            evaluate_image_query(
                engine=engine,
                query_image_path=query_image_path,
                expected_category=category,
                top_k=args.top_k,
                filename_to_categories=filename_to_categories,
            )
        )

    write_csv(rows, output_file)
    print_summary(rows, output_file)


if __name__ == "__main__":
    main()
