"""UI smoke tests for Streamlit dashboard (`app.py`) across all three sections."""

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_streamlit_dashboard_pages_render_without_exceptions():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception

    # Switch to Failure Analysis via sidebar navigation radio (index 0)
    nav_radio = at.sidebar.radio[0]
    nav_radio.set_value("Failure Analysis").run()
    assert not at.exception

    # Switch to Model Evaluation via sidebar navigation radio
    at.sidebar.radio[0].set_value("Model Evaluation").run()
    assert not at.exception

    # Switch Light theme and back to Live Detection
    at.sidebar.radio[1].set_value("Light").run()
    at.sidebar.radio[0].set_value("Live Detection").run()
    assert not at.exception
