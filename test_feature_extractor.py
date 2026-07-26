"""
test_feature_extractor.py
Minimal smoke-test for feature_extractor.py.

Run: python test_feature_extractor.py
No external test framework required.
"""

import sys
import numpy as np


def check(condition: bool, message: str) -> None:
    if condition:
        print(f"  [PASS] {message}")
    else:
        print(f"  [FAIL] {message}")
        sys.exit(1)


def main() -> None:
    print("=" * 55)
    print("Feature Extractor — Smoke Tests")
    print("=" * 55)

    # ------------------------------------------------------------------
    # Test 1: import
    # ------------------------------------------------------------------
    print("\n[1] Import check")
    try:
        from feature_extractor import (
            CLIPFeatureExtractor,
            cosine_similarity,
            cosine_similarity_matrix,
            l2_normalize,
        )
        check(True, "Module imported successfully")
    except ImportError as e:
        print(f"  [FAIL] Import error: {e}")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Test 2: initialization
    # ------------------------------------------------------------------
    print("\n[2] Initialization")
    extractor = CLIPFeatureExtractor()
    check(extractor is not None, "CLIPFeatureExtractor() constructed")

    # ------------------------------------------------------------------
    # Test 3: feature dimension
    # ------------------------------------------------------------------
    print("\n[3] get_feature_dim()")
    dim = extractor.get_feature_dim()
    check(isinstance(dim, int) and dim > 0, f"Feature dim = {dim} (expected 512)")

    # ------------------------------------------------------------------
    # Test 4: single text feature
    # ------------------------------------------------------------------
    print("\n[4] extract_text_feature()")
    vec = extractor.extract_text_feature("a dog running on grass")
    check(isinstance(vec, np.ndarray), "Returns numpy array")
    check(vec.ndim == 1, f"Output is 1-D  (shape={vec.shape})")
    check(vec.shape[0] == dim, f"Output dim matches get_feature_dim() = {dim}")
    check(vec.dtype == np.float32, f"dtype is float32 (got {vec.dtype})")
    norm = float(np.linalg.norm(vec))
    check(abs(norm - 1.0) < 1e-5, f"Vector is L2-normalized (norm={norm:.6f})")

    # ------------------------------------------------------------------
    # Test 5: batch text features
    # ------------------------------------------------------------------
    print("\n[5] extract_text_features_batch()")
    texts = ["a cat", "a car", "a building"]
    batch_vec = extractor.extract_text_features_batch(texts, batch_size=2)
    check(isinstance(batch_vec, np.ndarray), "Returns numpy array")
    check(batch_vec.ndim == 2, f"Output is 2-D  (shape={batch_vec.shape})")
    check(batch_vec.shape == (3, dim), f"Shape is (3, {dim})  got {batch_vec.shape}")

    # ------------------------------------------------------------------
    # Test 6: l2_normalize utility — 1-D and 2-D
    # ------------------------------------------------------------------
    print("\n[6] l2_normalize()")
    raw1d = np.array([3.0, 4.0], dtype=np.float32)
    n1d = l2_normalize(raw1d)
    check(abs(np.linalg.norm(n1d) - 1.0) < 1e-6, "1-D normalization correct")

    raw2d = np.array([[1.0, 0.0], [0.0, 2.0]], dtype=np.float32)
    n2d = l2_normalize(raw2d)
    row_norms = np.linalg.norm(n2d, axis=1)
    check(np.allclose(row_norms, 1.0, atol=1e-6), "2-D row normalization correct")

    # ------------------------------------------------------------------
    # Test 7: cosine_similarity
    # ------------------------------------------------------------------
    print("\n[7] cosine_similarity()")
    a = np.array([1.0, 0.0])
    b = np.array([1.0, 0.0])
    check(abs(cosine_similarity(a, b) - 1.0) < 1e-6, "Identical vectors → 1.0")

    c = np.array([0.0, 1.0])
    check(abs(cosine_similarity(a, c)) < 1e-6, "Orthogonal vectors → 0.0")

    # ------------------------------------------------------------------
    # Test 8: cosine_similarity_matrix
    # ------------------------------------------------------------------
    print("\n[8] cosine_similarity_matrix()")
    q = vec                      # (512,)
    db = batch_vec               # (3, 512)
    scores = cosine_similarity_matrix(q, db)
    check(scores.shape == (1, 3), f"(1-D query, 3 db) → shape (1, 3)  got {scores.shape}")

    scores2 = cosine_similarity_matrix(batch_vec[:2], db)
    check(scores2.shape == (2, 3), f"(2 queries, 3 db) → shape (2, 3)  got {scores2.shape}")

    # ------------------------------------------------------------------
    # Test 9: error handling — empty text
    # ------------------------------------------------------------------
    print("\n[9] Error handling — empty text")
    try:
        extractor.extract_text_feature("")
        check(False, "Should have raised ValueError for empty string")
    except ValueError:
        check(True, "ValueError raised for empty string input")

    # ------------------------------------------------------------------
    # Test 10: error handling — missing image file
    # ------------------------------------------------------------------
    print("\n[10] Error handling — missing image file")
    try:
        extractor.extract_image_feature("this_file_does_not_exist_xyz.jpg")
        check(False, "Should have raised FileNotFoundError")
    except FileNotFoundError:
        check(True, "FileNotFoundError raised for missing image path")

    # ------------------------------------------------------------------
    print("\n" + "=" * 55)
    print("All tests passed.")
    print("=" * 55)


if __name__ == "__main__":
    main()
