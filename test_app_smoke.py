"""
test_app_smoke.py
Minimal import smoke tests for the Streamlit app and search backend.
"""

from __future__ import annotations

import sys


def check(condition: bool, message: str) -> None:
    """Print PASS/FAIL and stop on failure."""
    if condition:
        print(f"  [PASS] {message}")
    else:
        print(f"  [FAIL] {message}")
        sys.exit(1)


def main() -> None:
    """Run app smoke tests."""
    print("=" * 55)
    print("App Smoke Tests")
    print("=" * 55)

    print("\n[1] Import search_engine")
    try:
        import search_engine
        check(True, "search_engine imported successfully")
    except ImportError as exc:
        print(f"  [FAIL] Import error: {exc}")
        sys.exit(1)

    print("\n[2] Import app")
    try:
        import app
        check(True, "app imported successfully")
    except ImportError as exc:
        print(f"  [FAIL] Import error: {exc}")
        sys.exit(1)

    print("\n[3] API presence checks")
    check(hasattr(search_engine, "SearchEngine"), "SearchEngine exists")
    check(hasattr(search_engine, "IndexNotBuiltError"), "IndexNotBuiltError exists")
    check(hasattr(app, "main"), "app.main exists")
    check(callable(search_engine.SearchEngine), "SearchEngine is callable")

    print("\n" + "=" * 55)
    print("All app smoke tests passed.")
    print("=" * 55)


if __name__ == "__main__":
    main()
