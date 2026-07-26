"""
search_engine.py
Backend retrieval logic and interactive CLI for the image retrieval system.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from feature_extractor import CLIPFeatureExtractor, cosine_similarity_matrix

try:
    import faiss
except ImportError:  # pragma: no cover - handled at runtime
    faiss = None


class IndexNotBuiltError(FileNotFoundError):
    """Raised when the retrieval index has not been created yet."""


class SearchEngine:
    """Load a CLIP index and perform text-to-image or image-to-image search."""

    def __init__(
        self,
        index_dir: str | Path = "index_data",
        model_name: str = "openai/clip-vit-base-patch32",
        device: str | None = None,
    ) -> None:
        self.project_root = Path(__file__).resolve().parent
        self.index_dir = (
            Path(index_dir).resolve()
            if Path(index_dir).is_absolute()
            else (self.project_root / index_dir).resolve()
        )
        self.model_name = model_name
        self.device = device
        self.db_features: np.ndarray | None = None
        self.image_paths: list[Path] = []
        self.metadata: dict[str, Any] = {}
        self.faiss_index: Any | None = None
        self._extractor: CLIPFeatureExtractor | None = None
        self._load_index()

    @staticmethod
    def required_files(index_dir: Path) -> list[Path]:
        """Return the list of required index files."""
        return [
            index_dir / "db_features.npy",
            index_dir / "image_paths.txt",
            index_dir / "metadata.json",
        ]

    @classmethod
    def index_exists(cls, index_dir: str | Path = "index_data") -> bool:
        """Return True when all required index files exist."""
        base_dir = Path(index_dir)
        resolved_dir = base_dir.resolve() if base_dir.is_absolute() else base_dir
        return all(path.is_file() for path in cls.required_files(resolved_dir))

    def _load_index(self) -> None:
        """Load index data from disk and validate path-feature alignment."""
        required_files = self.required_files(self.index_dir)
        missing_files = [path for path in required_files if not path.is_file()]
        if missing_files:
            missing_names = ", ".join(path.name for path in missing_files)
            raise IndexNotBuiltError(
                "Index files are missing. "
                f"Expected in {self.index_dir}: {missing_names}. "
                "Please run python build_index.py first."
            )

        self.db_features = np.load(self.index_dir / "db_features.npy")
        with (self.index_dir / "image_paths.txt").open("r", encoding="utf-8") as handle:
            self.image_paths = [
                Path(line.strip()).resolve()
                for line in handle
                if line.strip()
            ]
        with (self.index_dir / "metadata.json").open("r", encoding="utf-8") as handle:
            self.metadata = json.load(handle)

        if self.db_features.ndim != 2:
            raise ValueError("db_features.npy must be a 2-D array.")
        if len(self.image_paths) != int(self.db_features.shape[0]):
            raise ValueError(
                "image_paths.txt and db_features.npy do not have the same number of rows."
            )

        faiss_index_path = self.index_dir / "image_features.index"
        if faiss is not None and faiss_index_path.is_file():
            self.faiss_index = faiss.read_index(str(faiss_index_path))

    def _get_extractor(self) -> CLIPFeatureExtractor:
        """Lazily initialize the CLIP feature extractor."""
        if self._extractor is None:
            self._extractor = CLIPFeatureExtractor(
                model_name=self.model_name,
                device=self.device,
            )
        return self._extractor

    def _build_results(
        self,
        ranked_indices: np.ndarray,
        ranked_scores: np.ndarray,
    ) -> list[dict[str, Any]]:
        """Convert ranked indices and scores into result dictionaries."""
        if self.db_features is None:
            raise RuntimeError("Index is not loaded.")

        results: list[dict[str, Any]] = []
        for rank, (index, score) in enumerate(zip(ranked_indices, ranked_scores), start=1):
            image_path = self.image_paths[int(index)]
            results.append(
                {
                    "rank": rank,
                    "path": str(image_path),
                    "filename": image_path.name,
                    "score": float(score),
                }
            )
        return results

    def _rank_results(self, similarity_scores: np.ndarray, top_k: int) -> list[dict[str, Any]]:
        """Convert similarity scores into sorted result dictionaries."""
        top_k = max(1, min(top_k, len(self.image_paths)))
        flat_scores = similarity_scores.reshape(-1)
        ranked_indices = np.argsort(flat_scores)[::-1][:top_k]
        ranked_scores = flat_scores[ranked_indices]
        return self._build_results(ranked_indices, ranked_scores)

    def _rank_with_faiss(self, query_feature: np.ndarray, top_k: int) -> list[dict[str, Any]]:
        """Search the FAISS index when it is available."""
        if self.faiss_index is None:
            raise RuntimeError("FAISS index is not loaded.")

        top_k = max(1, min(top_k, len(self.image_paths)))
        query = np.ascontiguousarray(query_feature.astype(np.float32).reshape(1, -1))
        scores, indices = self.faiss_index.search(query, top_k)
        valid_pairs = [
            (int(index), float(score))
            for index, score in zip(indices[0], scores[0])
            if index >= 0
        ]
        ranked_indices = np.array([index for index, _ in valid_pairs], dtype=np.int64)
        ranked_scores = np.array([score for _, score in valid_pairs], dtype=np.float32)
        return self._build_results(ranked_indices, ranked_scores)

    def search_by_text(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Search the image index using a text query."""
        if not query or not query.strip():
            raise ValueError("Text query must not be empty.")
        if self.db_features is None:
            raise RuntimeError("Index is not loaded.")

        query_feature = self._get_extractor().extract_text_feature(query.strip())
        if self.faiss_index is not None:
            return self._rank_with_faiss(query_feature, top_k)
        similarity_scores = cosine_similarity_matrix(query_feature, self.db_features)
        return self._rank_results(similarity_scores, top_k)

    def search_by_image(self, query_image_path: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Search the image index using another image as the query."""
        if not query_image_path or not query_image_path.strip():
            raise ValueError("Query image path must not be empty.")
        if self.db_features is None:
            raise RuntimeError("Index is not loaded.")

        image_path = Path(query_image_path).expanduser().resolve()
        query_feature = self._get_extractor().extract_image_feature(str(image_path))
        if self.faiss_index is not None:
            return self._rank_with_faiss(query_feature, top_k)
        similarity_scores = cosine_similarity_matrix(query_feature, self.db_features)
        return self._rank_results(similarity_scores, top_k)


def print_results(results: list[dict[str, Any]]) -> None:
    """Print retrieval results to the terminal."""
    print("")
    print("=" * 60)
    print("Top Results")
    print("=" * 60)
    for item in results:
        print(f"Rank     : {item['rank']}")
        print(f"Filename : {item['filename']}")
        print(f"Path     : {item['path']}")
        print(f"Score    : {item['score']:.4f}")
        print("-" * 60)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Interactive CLI for text/image retrieval.",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=Path("index_data"),
        help="Directory containing index_data files.",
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
    return parser.parse_args()


def ask_top_k() -> int:
    """Prompt the user for a Top-K value."""
    raw_value = input("Top-K [default 5]: ").strip()
    if not raw_value:
        return 5
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise ValueError("Top-K must be an integer.") from exc
    if value <= 0:
        raise ValueError("Top-K must be greater than 0.")
    return value


def interactive_cli(engine: SearchEngine) -> None:
    """Run the interactive CLI loop."""
    while True:
        print("")
        print("Choose a search mode:")
        print("  1. Text Search")
        print("  2. Image Search")
        print("  q. Quit")
        mode = input("Selection: ").strip().lower()

        if mode in {"q", "quit", "exit"}:
            print("Exiting retrieval CLI.")
            return

        if mode not in {"1", "2"}:
            print("Please enter 1, 2, or q.")
            continue

        try:
            top_k = ask_top_k()
        except ValueError as exc:
            print(exc)
            continue

        if mode == "1":
            query = input("Enter text query: ").strip()
            if not query:
                print("Query must not be empty. Please try again.")
                continue
            results = engine.search_by_text(query, top_k=top_k)
            print_results(results)
            continue

        query_image_path = input("Enter image path: ").strip()
        if not query_image_path:
            print("Image path must not be empty. Please try again.")
            continue
        try:
            results = engine.search_by_image(query_image_path, top_k=top_k)
            print_results(results)
        except (FileNotFoundError, ValueError) as exc:
            print(exc)


def main() -> None:
    """Entry point for the CLI."""
    args = parse_args()
    try:
        engine = SearchEngine(
            index_dir=args.index_dir,
            model_name=args.model_name,
            device=args.device,
        )
    except IndexNotBuiltError as exc:
        print(exc)
        return

    interactive_cli(engine)


if __name__ == "__main__":
    main()
