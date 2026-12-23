from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_dashboard_runs():
    at = AppTest.from_file(str(Path(__file__).parent.parent / "app.py"), default_timeout=60).run()
    assert not at.exception
    assert at.metric[0].value.replace(",", "").isdigit()
