from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parent.parent / "app.py"


def test_app_starts_without_error():
    at = AppTest.from_file(str(APP)).run(timeout=90)
    assert not at.exception
