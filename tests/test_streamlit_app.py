"""UI smoke tests for the Apple-minimalist ORVIX Streamlit dashboard (`app.py`)."""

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

    # Verify fixed header includes GitHub link + SVG icon and footer has no broken HTML blocks
    header_md = [m.value for m in at.markdown if '<div class="apple-fixed-header">' in m.value]
    assert len(header_md) == 1
    assert "https://github.com/amit7451/orvix-aiops-dashboard" in header_md[0]
    assert "<svg" in header_md[0]

    footer_md = [m.value for m in at.markdown if '<footer class="apple-footer">' in m.value]
    assert len(footer_md) == 1
    assert "\n" not in footer_md[0]
    assert "Anuraag Raj Narayan" in footer_md[0]
    assert "Anjali Gurjar" in footer_md[0]

    # Switch to Failure Analysis via sidebar navigation radio
    at.sidebar.radio[0].set_value("Failure Analysis").run()
    assert not at.exception

    # Switch to Model Evaluation via sidebar navigation radio
    at.sidebar.radio[0].set_value("Model Evaluation").run()
    assert not at.exception

    # Switch to ORVIX Model Research via sidebar navigation radio
    at.sidebar.radio[0].set_value("ORVIX Model Research").run()
    assert not at.exception

    # Switch sensitivity preset and return to Live Detection
    at.sidebar.selectbox[0].set_value("Strict · Max F1").run()
    at.sidebar.radio[0].set_value("Live Detection").run()
    assert not at.exception
