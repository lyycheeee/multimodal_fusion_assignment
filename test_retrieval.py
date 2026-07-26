"""
test_retrieval.py
Smoke tests for retrieval backend behavior.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path


def check(condition: bool, message: str) -> None:
    """Print PASS/FAIL and stop on failure."""
    if condition:
        print(f"  [PASS] {message}")
    else:
        print(f"  [FAIL] {message}")
        sys.exit(1)


def main() -> None:
    """Run retrieval smoke tests."""
    print("=" * 55)
    print("Retrieval Backend — Smoke Tests")
    print("=" * 55)

    print("\n[1] Import check")
    try:
        from search_engine import IndexNotBuiltError, SearchEngine
        check(True, "search_engine imported successfully")
    except ImportError as exc:
        print(f"  [FAIL] Import error: {exc}")
        sys.exit(1)

    print("\n[2] Friendly missing-index handling")
    with tempfile.TemporaryDirectory() as temp_dir:
        missing_index_dir = Path(temp_dir) / "missing_index"
        try:
            SearchEngine(index_dir=missing_index_dir)
            check(False, "Expected IndexNotBuiltError for a missing index")
        except IndexNotBuiltError as exc:
            check(
                "build_index.py" in str(exc),
                "Missing index error suggests running build_index.py",
            )

    print("\n[3] Real index existence")
    project_root = Path(__file__).resolve().parent
    index_dir = project_root / "index_data"
    required_files = [
        index_dir / "db_features.npy",
        index_dir / "image_paths.txt",
        index_dir / "metadata.json",
        index_dir / "image_features.index",
    ]
    check(all(path.is_file() for path in required_files), "Index files exist in index_data/")

    print("\n[4] Index loading")
    engine = SearchEngine(index_dir=index_dir)
    check(engine.db_features is not None, "Database features loaded")
    check(len(engine.image_paths) > 0, "Image paths loaded")
    check(engine.faiss_index is not None, "FAISS index loaded")

    print("\n[5] Text retrieval execution")
    results = engine.search_by_text("a dog running on grass", top_k=5)
    check(isinstance(results, list), "search_by_text returns a list")
    check(len(results) > 0, "search_by_text returns at least one result")

    required_keys = {"rank", "path", "score", "filename"}
    first_result = results[0]
    check(
        required_keys.issubset(first_result.keys()),
        "Each result includes rank, path, score, and filename",
    )

    print("\n" + "=" * 55)
    print("All retrieval smoke tests passed.")
    print("=" * 55)


if __name__ == "__main__":
    main()
