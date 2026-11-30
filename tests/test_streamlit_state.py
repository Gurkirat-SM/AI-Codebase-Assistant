"""Regression tests for Streamlit session-state initialization and multi-page navigation."""
from __future__ import annotations

import re
from pathlib import Path

from streamlit.testing.v1 import AppTest


APP_PATH = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")


def test_all_direct_session_state_keys_are_declared_in_defaults():
    """Static regression guard: every st.session_state.<attr> in streamlit_app.py must be initialized."""
    src = Path("streamlit_app.py").read_text(encoding="utf-8")
    # Match st.session_state.<key> (excluding .get(...) method call)
    attrs = set(re.findall(r"st\.session_state\.([A-Za-z_][A-Za-z0-9_]*)", src))
    attrs.discard("get")

    # Extract keys from SESSION_STATE_DEFAULTS block
    defaults_block = re.search(
        r"SESSION_STATE_DEFAULTS.*?=\s*\{(.*?)\n\}",
        src,
        re.DOTALL,
    )
    assert defaults_block is not None, "SESSION_STATE_DEFAULTS dict not found in streamlit_app.py"
    declared_keys = set(re.findall(r'"([A-Za-z_][A-Za-z0-9_]*)"\s*:', defaults_block.group(1)))

    missing = attrs - declared_keys
    assert not missing, f"Direct st.session_state accesses missing from SESSION_STATE_DEFAULTS: {missing}"


def test_fresh_session_open_ragbench_immediately():
    """Fresh session with no repo uploaded must open RAGBench without KeyError."""
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception, f"Initial render raised exception: {at.exception}"
    assert "repo_root" in at.session_state
    assert at.session_state["repo_root"] is None

    # Open RAGBench immediately
    at.sidebar.radio[0].set_value("📈 RAGBench").run()
    assert not at.exception, f"RAGBench render raised exception: {at.exception}"

    # Target repository path input should default to "."
    repo_inputs = [ti for ti in at.text_input if ti.label == "Target Repository Path"]
    assert len(repo_inputs) == 1
    assert repo_inputs[0].value == "."


def test_open_dashboard_then_navigate_all_pages_and_refresh():
    """Navigate Dashboard -> RAGBench -> all sidebar pages -> refresh without errors."""
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception

    for page in (
        "📊 Repository Dashboard",
        "📈 RAGBench",
        "📁 Code Explorer",
        "⚙️ Settings",
        "💬 Codebase Chat",
    ):
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, f"Page '{page}' raised exception: {at.exception}"

    # Simulate browser refresh (new AppTest session)
    at_refresh = AppTest.from_file(APP_PATH, default_timeout=30)
    at_refresh.run()
    at_refresh.sidebar.radio[0].set_value("📈 RAGBench").run()
    assert not at_refresh.exception
