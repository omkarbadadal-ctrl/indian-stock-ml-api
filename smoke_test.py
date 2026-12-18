"""Run from backend/: python smoke_test.py"""
import pytest

if __name__ == "__main__":
    raise SystemExit(pytest.main(["-q", "tests/test_smoke.py"]))
