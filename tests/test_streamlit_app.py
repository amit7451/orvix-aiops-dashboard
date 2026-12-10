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

    # Switch to Failure Analysis via single-click sidebar radio
    at.sidebar.radio[0].set_value("Failure Analysis").run()
    assert not at.exception
    assert at.session_state["nav_page"] == "Failure Analysis"
    assert any("Failure Analysis" in m.value for m in at.markdown if "apple-page-title" in m.value)

    # Switch to Model Evaluation via single-click sidebar radio
    at.sidebar.radio[0].set_value("Model Evaluation").run()
    assert not at.exception
    assert at.session_state["nav_page"] == "Model Evaluation"
    assert any("Model Evaluation" in m.value for m in at.markdown if "apple-page-title" in m.value)

    # Switch to ORVIX Model Research and verify clean wrapped HTML tables
    at.sidebar.radio[0].set_value("ORVIX Model Research").run()
    assert not at.exception
    assert at.session_state["nav_page"] == "ORVIX Model Research"
    clean_tables = [m.value for m in at.markdown if '<table class="apple-clean-table">' in m.value]
    assert len(clean_tables) == 3
    assert all("\n" not in tbl for tbl in clean_tables)

    # Return to Live Detection via single-click, then test landing CTA button -> 1-click sidebar return
    at.sidebar.radio[0].set_value("Live Detection").run()
    assert not at.exception
    assert at.session_state["nav_page"] == "Live Detection"

    eval_cta = [b for b in at.button if b.key == "landing_eval_btn"]
    assert len(eval_cta) == 1
    eval_cta[0].click().run()
    assert not at.exception
    assert at.session_state["nav_page"] == "Model Evaluation"
    assert any("Model Evaluation" in m.value for m in at.markdown if "apple-page-title" in m.value)

    # Single click on sidebar radio must switch cleanly after CTA navigation (no 2-click bug)
    at.sidebar.radio[0].set_value("Live Detection").run()
    assert not at.exception
    assert at.session_state["nav_page"] == "Live Detection"
    assert any("apple-landing-hero" in m.value for m in at.markdown)

    # Switch sensitivity preset and verify clean execution
    at.sidebar.selectbox[0].set_value("Strict · Max F1").run()
    assert not at.exception
