"""Streamlit UI for the AI Codebase Assistant.
A modern, professional developer dashboard for semantic codebase understanding.

Run from repository root:
    streamlit run streamlit_app.py
"""
from __future__ import annotations

import io
import os
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st

from backend.app.core.config import get_settings
from backend.app.services.llm import GeminiService
from backend.app.services.retriever import RagService
from backend.app.services.weighting import classify_file_type

# ---------------------------------------------------------------------------
# Streamlit Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Codebase Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom developer-dashboard CSS
CUSTOM_CSS = """
<style>
/* Main typography and dark palette */
:root {
    --accent: #6366f1;
    --accent-hover: #4f46e5;
    --bg-card: #1e293b;
    --border-card: #334155;
    --text-primary: #f8fafc;
    --text-secondary: #94a3b8;
}

/* Header branding */
.app-header {
    display: flex;
    align-items: center;
    gap: 12px;
    padding-bottom: 8px;
    margin-bottom: 12px;
    border-bottom: 1px solid #334155;
}
.app-title {
    font-size: 1.6rem;
    font-weight: 700;
    color: #f8fafc;
    margin: 0;
    letter-spacing: -0.02em;
}
.app-tagline {
    font-size: 0.85rem;
    color: #94a3b8;
    margin: 0;
}

/* Metric cards */
.metric-card {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 16px;
    text-align: center;
    transition: border-color 0.15s ease;
}
.metric-card:hover {
    border-color: #6366f1;
}
.metric-value {
    font-size: 1.75rem;
    font-weight: 700;
    color: #6366f1;
    margin-bottom: 4px;
}
.metric-label {
    font-size: 0.75rem;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

/* Badges */
.badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 9999px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.02em;
}
.badge-code { background: rgba(59, 130, 246, 0.2); color: #60a5fa; border: 1px solid rgba(59, 130, 246, 0.4); }
.badge-test { background: rgba(234, 179, 8, 0.2); color: #facc15; border: 1px solid rgba(234, 179, 8, 0.4); }
.badge-config { background: rgba(168, 85, 247, 0.2); color: #c084fc; border: 1px solid rgba(168, 85, 247, 0.4); }
.badge-doc { background: rgba(34, 197, 94, 0.2); color: #4ade80; border: 1px solid rgba(34, 197, 94, 0.4); }
.badge-score { background: rgba(99, 102, 241, 0.2); color: #a5b4fc; border: 1px solid rgba(99, 102, 241, 0.4); }

/* Latency pills */
.latency-bar {
    font-size: 0.75rem;
    color: #94a3b8;
    background: rgba(30, 41, 59, 0.6);
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 4px 10px;
    display: inline-flex;
    align-items: center;
    gap: 8px;
    margin-top: 6px;
    margin-bottom: 8px;
}

/* Prompt example chips */
.prompt-chip-btn {
    margin: 4px 0;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# Archive limits
MAX_ARCHIVE_BYTES = 200 * 1024 * 1024
MAX_UNPACKED_BYTES = 500 * 1024 * 1024
MAX_ARCHIVE_FILES = 10_000

EXAMPLE_QUESTIONS = [
    ("🏛️ Architecture Overview", "Explain the high-level architecture of this project and verify against source code."),
    ("🔍 Scanner Implementation", "How does RepoScanner identify files and exclude binary or ignored paths? Cite line numbers."),
    ("⚡ Indexing Pipeline", "How does the indexing pipeline chunk, embed, and store code in FAISS and BM25?"),
    ("🌊 User Query Flow", "Trace the execution flow of a user query from search to Gemini answer generation."),
    ("🌐 API Routes", "Which files define API endpoints and how do they handle errors?"),
    ("🚀 Performance Areas", "Identify possible areas for performance optimization in retrieval and caching."),
]


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------
def safe_extract_zip(archive_bytes: bytes, destination: Path) -> Path:
    """Extract a ZIP archive safely, rejecting directory traversals and oversized archives."""
    if len(archive_bytes) > MAX_ARCHIVE_BYTES:
        raise ValueError("The uploaded ZIP exceeds the 200 MB upload limit.")
    destination.mkdir(parents=True, exist_ok=True)
    total_unpacked = 0
    file_count = 0
    root = destination.resolve()

    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        members = archive.infolist()
        if len(members) > MAX_ARCHIVE_FILES:
            raise ValueError("The ZIP contains too many files.")
        for member in members:
            member_path = Path(member.filename)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise ValueError("The ZIP contains an unsafe file path.")
            target = (root / member_path).resolve()
            if target != root and root not in target.parents:
                raise ValueError("The ZIP contains an unsafe file path.")
            total_unpacked += member.file_size
            if total_unpacked > MAX_UNPACKED_BYTES:
                raise ValueError("The extracted archive exceeds the 500 MB limit.")
            if not member.is_dir():
                file_count += 1
        archive.extractall(root)

    if file_count == 0:
        raise ValueError("The ZIP archive contains no files.")
    children = list(root.iterdir())
    if len(children) == 1 and children[0].is_dir():
        return children[0]
    return root


def get_api_key() -> str | None:
    """Read Gemini API key from Streamlit secrets, session state, or environment."""
    if st.session_state.get("custom_api_key"):
        return st.session_state.custom_api_key.strip()
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        secret_key = ""
    return secret_key or os.getenv("GEMINI_API_KEY") or None


def initialize_services(index_dir: Path, api_key: str | None) -> tuple[RagService, GeminiService]:
    """Initialize session-isolated RagService and GeminiService."""
    return RagService(storage_dir=index_dir), GeminiService(api_key=api_key)


def get_category_badge(file_path: str) -> str:
    """Return an HTML badge string for the file category."""
    cat = classify_file_type(file_path)
    if cat == "code":
        return '<span class="badge badge-code">Code</span>'
    elif cat == "test":
        return '<span class="badge badge-test">Test</span>'
    elif cat == "configuration":
        return '<span class="badge badge-config">Config</span>'
    else:
        return '<span class="badge badge-doc">Docs</span>'


def reset_session():
    """Clean up temp directory and reset all session state variables."""
    if st.session_state.get("workspace"):
        try:
            st.session_state.workspace.cleanup()
        except Exception:
            pass
    st.session_state.workspace = None
    st.session_state.rag_service = None
    st.session_state.gemini_service = None
    st.session_state.indexed = False
    st.session_state.index_summary = None
    st.session_state.repo_name = None
    st.session_state.repo_root = None
    st.session_state.messages = []
    st.session_state.pending_prompt = None
    st.session_state.feedback_state = {}
    st.session_state.ragbench_last_report = None
    st.session_state.ragbench_draft_records = []


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
SESSION_STATE_DEFAULTS: Dict[str, Any] = {
    "workspace": None,
    "rag_service": None,
    "gemini_service": None,
    "indexed": False,
    "index_summary": None,
    "repo_name": None,
    "repo_root": None,
    "messages": [],
    "custom_api_key": "",
    "pending_prompt": None,
    "feedback_state": {},
    # Retrieval configuration
    "cfg_top_k": 4,
    "cfg_enable_hybrid": True,
    "cfg_enable_reranker": True,
    "cfg_enable_weighting": True,
    "ragbench_last_report": None,
    "ragbench_draft_records": [],
}


def init_session_state(session_state: Any) -> None:
    """Safely initialize all required session-state keys with defaults."""
    for key, val in SESSION_STATE_DEFAULTS.items():
        if key not in session_state:
            session_state[key] = val.copy() if isinstance(val, (list, dict)) else val


init_session_state(st.session_state)


# ---------------------------------------------------------------------------
# Sidebar Redesign
# ---------------------------------------------------------------------------
with st.sidebar:
    # Logo & App Title
    st.markdown(
        """
        <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 6px;">
            <span style="font-size: 2rem;">🧠</span>
            <div>
                <h3 style="margin: 0; font-size: 1.15rem; font-weight: 700; color: #f8fafc;">Codebase Assistant</h3>
                <p style="margin: 0; font-size: 0.75rem; color: #94a3b8;">Hybrid RAG Developer Tool</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()

    # Navigation Radio
    nav_selection = st.radio(
        "Navigation",
        options=["💬 Codebase Chat", "📊 Repository Dashboard", "📁 Code Explorer", "📈 RAGBench", "⚙️ Settings"],
        label_visibility="collapsed",
    )

    st.divider()

    # Repository Upload Section
    st.markdown("#### 📦 Repository")
    uploaded_zip = st.file_uploader(
        "Upload repository (.zip)",
        type=["zip"],
        help="Upload a ZIP of your codebase. Maximum size 200 MB.",
    )

    # Repository status badge
    if st.session_state.indexed and st.session_state.index_summary:
        summary = st.session_state.index_summary
        st.markdown(
            f"""
            <div style="background: rgba(34, 197, 94, 0.1); border: 1px solid rgba(34, 197, 94, 0.3); border-radius: 6px; padding: 10px; margin-top: 6px;">
                <div style="display: flex; align-items: center; gap: 6px;">
                    <span style="color: #22c55e;">●</span>
                    <strong style="color: #22c55e; font-size: 0.85rem;">Indexed</strong>
                </div>
                <div style="font-size: 0.8rem; color: #e2e8f0; margin-top: 4px; word-break: break-all;">
                    📁 <strong>{st.session_state.repo_name or 'Repository'}</strong>
                </div>
                <div style="font-size: 0.75rem; color: #94a3b8; margin-top: 2px;">
                    {summary.total_files} files · {summary.total_chunks} chunks
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div style="background: rgba(148, 163, 184, 0.1); border: 1px solid rgba(148, 163, 184, 0.2); border-radius: 6px; padding: 10px; margin-top: 6px;">
                <span style="color: #94a3b8;">○</span>
                <span style="color: #94a3b8; font-size: 0.82rem; margin-left: 4px;">No repository indexed</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Index Button (only active if file uploaded and not already indexed)
    index_btn = st.button(
        "⚡ Index Repository",
        type="primary",
        use_container_width=True,
        disabled=uploaded_zip is None,
    )

    # API Key Configuration
    st.markdown("#### 🔑 Gemini API")
    current_key = get_api_key()
    if current_key:
        masked = current_key[:4] + "..." + current_key[-4:] if len(current_key) > 8 else "Configured"
        st.markdown(
            f"""
            <div style="background: rgba(59, 130, 246, 0.1); border: 1px solid rgba(59, 130, 246, 0.3); border-radius: 6px; padding: 8px 10px; font-size: 0.8rem; color: #93c5fd;">
                ✓ API Key Connected ({masked})
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        new_key = st.text_input(
            "Enter Gemini API Key",
            type="password",
            placeholder="AIzaSy...",
            help="Set in environment as GEMINI_API_KEY or enter here. Stored in session only.",
        )
        if new_key:
            st.session_state.custom_api_key = new_key.strip()
            st.rerun()

    st.divider()

    # Session Reset Button
    if st.session_state.indexed or st.session_state.messages:
        if st.button("🔄 Reset Current Session", use_container_width=True):
            reset_session()
            st.rerun()


# ---------------------------------------------------------------------------
# Repository Indexing Workflow
# ---------------------------------------------------------------------------
if index_btn and uploaded_zip is not None:
    try:
        progress_bar = st.progress(0, text="Initializing workspace...")
        with st.spinner("Extracting repository archive..."):
            workspace = tempfile.TemporaryDirectory(prefix="codebase-assistant-")
            workspace_path = Path(workspace.name)
            progress_bar.progress(25, text="Extracting and verifying ZIP files...")
            repository_path = safe_extract_zip(uploaded_zip.getvalue(), workspace_path / "repository")

            progress_bar.progress(50, text="Initializing RAG and Gemini services...")
            rag, gemini = initialize_services(workspace_path / "index", get_api_key())

            progress_bar.progress(75, text="Parsing code, building FAISS & BM25 indices...")
            summary = rag.index_repository(repo_path=str(repository_path), persist=True)

            progress_bar.progress(100, text="Index complete!")

            st.session_state.workspace = workspace
            st.session_state.rag_service = rag
            st.session_state.gemini_service = gemini
            st.session_state.indexed = (summary.status == "success")
            st.session_state.index_summary = summary
            st.session_state.repo_name = uploaded_zip.name.replace(".zip", "")
            st.session_state.repo_root = str(repository_path)
            st.session_state.messages = []

        if st.session_state.indexed:
            st.success(f"✓ Indexed {summary.total_chunks} chunks across {summary.total_files} files successfully!")
            time.sleep(0.5)
            st.rerun()
        else:
            st.warning(summary.message)
    except zipfile.BadZipFile:
        st.error("The uploaded file is not a valid ZIP archive.")
    except Exception as exc:
        st.error(f"Indexing failed: {exc}")


# ---------------------------------------------------------------------------
# VIEW 1: Codebase Chat
# ---------------------------------------------------------------------------
if nav_selection == "💬 Codebase Chat":
    st.markdown(
        """
        <div class="app-header">
            <div>
                <h1 class="app-title">💬 Interactive Codebase Chat</h1>
                <p class="app-tagline">Ask questions about architecture, algorithms, and implementations with grounded line-level citations.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not st.session_state.indexed:
        st.info("👋 Upload a repository ZIP in the sidebar and click **Index Repository** to begin asking questions.")

        # Show preview of suggested questions
        st.markdown("##### 💡 Example Questions Supported Once Indexed:")
        col1, col2 = st.columns(2)
        for i, (title, q_text) in enumerate(EXAMPLE_QUESTIONS):
            target_col = col1 if i % 2 == 0 else col2
            target_col.markdown(
                f"""
                <div style="background: #1e293b; border: 1px solid #334155; border-radius: 6px; padding: 12px; margin-bottom: 8px;">
                    <strong style="color: #6366f1; font-size: 0.85rem;">{title}</strong>
                    <p style="margin: 4px 0 0; font-size: 0.8rem; color: #94a3b8;">{q_text}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    else:
        # Chat Controls Row (Clear Chat, Export)
        ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([6, 2, 2])
        with ctrl_col2:
            retrieval_k = st.selectbox(
                "Sections to retrieve",
                options=[2, 3, 4, 5, 6, 8],
                index=2,
                help="Number of top code chunks passed to Gemini.",
                key="chat_top_k",
            )
        with ctrl_col3:
            st.write("")
            if st.button("🗑️ Clear Chat", use_container_width=True, disabled=len(st.session_state.messages) == 0):
                st.session_state.messages = []
                st.rerun()

        # Suggestion chips when chat is empty
        if len(st.session_state.messages) == 0:
            st.markdown("##### 💡 Suggested Questions")
            chip_cols = st.columns(3)
            for i, (title, q_text) in enumerate(EXAMPLE_QUESTIONS[:6]):
                with chip_cols[i % 3]:
                    if st.button(title, use_container_width=True, key=f"chip_{i}"):
                        st.session_state.pending_prompt = q_text
                        st.rerun()

        # Render conversation history
        for msg_idx, msg in enumerate(st.session_state.messages):
            role = msg["role"]
            with st.chat_message(role):
                st.markdown(msg["content"])

                # Render sources and latencies for assistant responses
                if role == "assistant":
                    sources = msg.get("sources", [])
                    latencies = msg.get("latencies", {})

                    # Latency metrics badge
                    if latencies:
                        retrieval_t = latencies.get("total_retrieval_sec", 0.0)
                        gen_t = latencies.get("llm_generation_sec", 0.0)
                        rerank_t = latencies.get("reranking_sec", 0.0)
                        st.markdown(
                            f"""
                            <div class="latency-bar">
                                <span>⚡ <strong>Retrieval:</strong> {retrieval_t:.3f}s</span>
                                <span>·</span>
                                <span>🎯 <strong>Rerank:</strong> {rerank_t:.3f}s</span>
                                <span>·</span>
                                <span>🤖 <strong>Generation:</strong> {gen_t:.3f}s</span>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                    # Collapsible sources section
                    if sources:
                        with st.expander(f"📑 Retrieved Source Sections ({len(sources)})", expanded=False):
                            for s_idx, src in enumerate(sources, 1):
                                score_pct = round(src.get("score", 0.0) * 100, 1)
                                cat_badge = get_category_badge(src["file_path"])
                                heading_html = (
                                    f"<div style='display: flex; align-items: center; justify-content: space-between; margin-bottom: 6px;'>"
                                    f"<div><strong>#{s_idx}</strong> <code>{src['file_path']}</code> (lines {src['start_line']}–{src['end_line']})</div>"
                                    f"<div>{cat_badge} <span class='badge badge-score'>{score_pct}% Match</span></div>"
                                    f"</div>"
                                )
                                st.markdown(heading_html, unsafe_allow_html=True)
                                st.code(src["snippet"], language=src.get("language", "").lower() or None)

                    # Feedback buttons
                    fb_col1, fb_col2, _ = st.columns([1, 1, 10])
                    with fb_col1:
                        if st.button("👍", key=f"fb_up_{msg_idx}", help="Helpful response"):
                            st.session_state.feedback_state[msg_idx] = "up"
                            st.toast("Thank you for your feedback!")
                    with fb_col2:
                        if st.button("👎", key=f"fb_down_{msg_idx}", help="Needs improvement"):
                            st.session_state.feedback_state[msg_idx] = "down"
                            st.toast("Feedback recorded.")

        # Chat Input Bar
        chat_prompt = st.chat_input("Ask a question about this repository...")
        prompt_to_run = chat_prompt or st.session_state.pending_prompt

        if prompt_to_run:
            st.session_state.pending_prompt = None

            # Add user message
            st.session_state.messages.append({"role": "user", "content": prompt_to_run})
            with st.chat_message("user"):
                st.markdown(prompt_to_run)

            # Generate Assistant response
            with st.chat_message("assistant"):
                rag_svc: RagService = st.session_state.rag_service
                gemini_svc: GeminiService = st.session_state.gemini_service

                t_retrieval_start = time.perf_counter()
                with st.spinner("Searching codebase with hybrid vector & BM25 retrieval..."):
                    retrieval_res = rag_svc.search(
                        query=prompt_to_run,
                        top_k=retrieval_k,
                        enable_hybrid=st.session_state.cfg_enable_hybrid,
                        enable_reranker=st.session_state.cfg_enable_reranker,
                    )
                t_retrieval_end = time.perf_counter()

                retrieved_chunks = [r.chunk for r in retrieval_res.results]
                sources_payload = [
                    {
                        "file_path": s.file_path,
                        "start_line": s.start_line,
                        "end_line": s.end_line,
                        "score": s.score,
                        "language": s.language,
                        "snippet": s.snippet,
                    }
                    for s in retrieval_res.sources
                ]

                # Stream answer from Gemini
                t_gen_start = time.perf_counter()
                answer_area = st.empty()
                with st.spinner("Gemini is analyzing grounded code context..."):
                    if hasattr(gemini_svc, "generate_answer_stream"):
                        full_answer = answer_area.write_stream(
                            gemini_svc.generate_answer_stream(prompt_to_run, retrieved_chunks)
                        )
                    else:
                        full_answer = gemini_svc.generate_answer(prompt_to_run, retrieved_chunks)
                        answer_area.markdown(full_answer)
                t_gen_end = time.perf_counter()

                # Calculate latency breakdown
                latencies = dict(retrieval_res.latencies or {})
                latencies["total_retrieval_sec"] = round(t_retrieval_end - t_retrieval_start, 4)
                latencies["llm_generation_sec"] = round(t_gen_end - t_gen_start, 4)

                # Append assistant message to history
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": full_answer,
                        "sources": sources_payload,
                        "latencies": latencies,
                    }
                )
                st.rerun()


# ---------------------------------------------------------------------------
# VIEW 2: Repository Dashboard
# ---------------------------------------------------------------------------
elif nav_selection == "📊 Repository Dashboard":
    st.markdown(
        """
        <div class="app-header">
            <div>
                <h1 class="app-title">📊 Repository Dashboard</h1>
                <p class="app-tagline">Detailed structural analytics and indexing statistics of the loaded codebase.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not st.session_state.indexed or not st.session_state.index_summary:
        st.info("No repository indexed. Please upload and index a codebase in the sidebar to view metrics.")
    else:
        summary = st.session_state.index_summary
        rag_svc: RagService = st.session_state.rag_service
        scan_summary = getattr(rag_svc, "last_scan_summary", None)

        # Primary Metric Cards Row
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-value">{summary.total_files}</div>
                    <div class="metric-label">Files Scanned</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-value">{summary.total_chunks}</div>
                    <div class="metric-label">Code Chunks</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c3:
            total_lines = scan_summary.total_lines if scan_summary else "N/A"
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-value">{total_lines}</div>
                    <div class="metric-label">Total Lines of Code</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c4:
            lang_count = len(scan_summary.files_by_language) if scan_summary else "N/A"
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-value">{lang_count}</div>
                    <div class="metric-label">Languages Detected</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)

        # Languages Distribution & Index Metadata
        col_left, col_right = st.columns([3, 2])

        with col_left:
            st.markdown("##### 📈 Programming Language Breakdown")
            if scan_summary and scan_summary.files_by_language:
                lang_data = scan_summary.files_by_language
                st.bar_chart(lang_data)
            else:
                st.write("Language distribution data unavailable.")

        with col_right:
            st.markdown("##### ⚙️ Indexing & Vector Specifications")
            st.markdown(
                f"""
                <div style="background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 16px; font-size: 0.85rem; line-height: 1.8;">
                    <div><strong>Repository Path:</strong> <code style="word-break: break-all;">{summary.repo_path}</code></div>
                    <div><strong>Embedding Model:</strong> <code>{summary.model_name}</code></div>
                    <div><strong>Vector Dimensions:</strong> <code>{summary.embedding_dimension}</code> (Dense FAISS IP)</div>
                    <div><strong>Keyword Search:</strong> <code>BM25Okapi</code> (Code-Aware Tokenizer)</div>
                    <div><strong>Reranker Model:</strong> <code>ms-marco-MiniLM-L-6-v2</code> (Cross-Encoder)</div>
                    <div><strong>Chunking Engine:</strong> AST Python Parser + Sliding Window Fallback</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# VIEW 3: Code Explorer
# ---------------------------------------------------------------------------
elif nav_selection == "📁 Code Explorer":
    st.markdown(
        """
        <div class="app-header">
            <div>
                <h1 class="app-title">📁 Codebase File Explorer</h1>
                <p class="app-tagline">Browse, search, and inspect the scanned files and line counts.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not st.session_state.indexed or not st.session_state.rag_service:
        st.info("No repository indexed. Please upload a repository in the sidebar.")
    else:
        rag_svc: RagService = st.session_state.rag_service
        scan_summary = getattr(rag_svc, "last_scan_summary", None)

        if not scan_summary or not scan_summary.files:
            st.warning("File metadata unavailable for the current index.")
        else:
            files_list = scan_summary.files
            filter_col1, filter_col2 = st.columns([3, 1])
            with filter_col1:
                search_term = st.text_input("Filter by file path", placeholder="e.g. services, scanner, test")
            with filter_col2:
                available_langs = ["All"] + sorted(list(scan_summary.files_by_language.keys()))
                lang_filter = st.selectbox("Language filter", options=available_langs)

            # Filter files
            filtered_files = files_list
            if search_term.strip():
                filtered_files = [f for f in filtered_files if search_term.lower() in f.relative_path.lower()]
            if lang_filter != "All":
                filtered_files = [f for f in filtered_files if f.language == lang_filter]

            st.markdown(f"**Showing {len(filtered_files)} of {len(files_list)} files**")

            # Render file table
            table_data = [
                {
                    "File Path": f.relative_path,
                    "Category": classify_file_type(f.relative_path).capitalize(),
                    "Language": f.language,
                    "Lines": f.line_count,
                    "Size (bytes)": f.size_bytes,
                }
                for f in filtered_files
            ]
            st.dataframe(table_data, use_container_width=True, height=450)


# ---------------------------------------------------------------------------
# VIEW 4: Settings & Configuration
# ---------------------------------------------------------------------------
elif nav_selection == "⚙️ Settings":
    st.markdown(
        """
        <div class="app-header">
            <div>
                <h1 class="app-title">⚙️ Retrieval & Engine Settings</h1>
                <p class="app-tagline">Fine-tune the hybrid search pipeline, reranking weights, and model parameters.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    settings = get_settings()

    st.markdown("##### 🎛️ Retrieval Pipeline Settings")
    st.session_state.cfg_enable_hybrid = st.toggle(
        "Enable Hybrid Search (FAISS Dense Vector + BM25 Keyword Search)",
        value=st.session_state.cfg_enable_hybrid,
        help="Combines dense semantic search with sparse exact keyword search using Reciprocal Rank Fusion.",
    )

    st.session_state.cfg_enable_reranker = st.toggle(
        "Enable Cross-Encoder Reranker",
        value=st.session_state.cfg_enable_reranker,
        help="Scores candidate chunks with cross-encoder/ms-marco-MiniLM-L-6-v2 for highest precision.",
    )

    st.session_state.cfg_enable_weighting = st.toggle(
        "Enable Query-Dependent File Weighting",
        value=st.session_state.cfg_enable_weighting,
        help="Dynamically prioritizes test, configuration, documentation, or code implementation files based on user query intent.",
    )

    st.session_state.cfg_top_k = st.slider(
        "Default Code Chunks Retrieved (top_k)",
        min_value=1,
        max_value=10,
        value=st.session_state.cfg_top_k,
        help="Controls how many candidate code chunks are sent to Gemini as context.",
    )

    st.divider()
    st.markdown("##### ℹ️ Active Engine Configuration")
    st.markdown(
        f"""
        - **Embedding Model:** `{settings.EMBEDDING_MODEL_NAME}`
        - **Vector Index Type:** `FAISS IndexFlatIP (Inner Product)`
        - **BM25 Parameters:** `k1=1.5, b=0.75 (Lucene Positive IDF)`
        - **Cross-Encoder Model:** `{settings.RERANKER_MODEL_NAME}`
        - **LLM Model:** `{settings.GEMINI_MODEL}`
        - **Max Context Budget:** `{settings.MAX_CONTEXT_CHARS:,} characters`
        """
    )


# ---------------------------------------------------------------------------
# VIEW 5: RAGBench Evaluation Dashboard
# ---------------------------------------------------------------------------
elif nav_selection == "📈 RAGBench":
    import json as _json
    from backend.app.eval.dataset_loader import (
        DEFAULT_DATASETS_DIR,
        check_dataset_compatibility,
        discover_datasets,
        load_dataset,
        save_dataset,
        validate_dataset_against_repo,
    )
    from backend.app.eval.experiments import run_reranker_experiments
    from backend.app.eval.failure_analysis import analyze_failures
    from backend.app.eval.regression import (
        compare_multiple_runs,
        compare_runs,
        format_comparison_markdown,
        format_multi_experiment_markdown,
    )
    from backend.app.eval.runner import DEFAULT_RUNS_DIR, RagBenchRunner, export_report_csv
    from backend.app.eval.schemas import BenchmarkDataset, BenchmarkRecord

    st.markdown(
        """
        <div class="app-header">
            <div>
                <h1 class="app-title">📈 RAGBench Evaluation & Benchmarking</h1>
                <p class="app-tagline">Measure retrieval accuracy, citation grounding, answer faithfulness, and stage latencies.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    runner = RagBenchRunner(runs_dir=DEFAULT_RUNS_DIR)
    default_ds_path = DEFAULT_DATASETS_DIR / "self_repo_benchmark.json"
    discovered_paths = discover_datasets(DEFAULT_DATASETS_DIR)
    ds_label_to_path: Dict[str, Path] = {}
    for dp in discovered_paths:
        try:
            _meta = load_dataset(dp)
            lbl = f"{_meta.dataset_id} ({_meta.repo_name} · {len(_meta.records)}q)"
        except Exception:
            lbl = dp.name
        ds_label_to_path[lbl] = dp

    ds_options = list(ds_label_to_path.keys()) + ["Upload Custom Dataset (.json)"]

    # 1. Dataset & Run Configuration Panel
    with st.container(border=True):
        st.markdown("##### 🧪 Benchmark Configuration")
        cfg_col1, cfg_col2, cfg_col3 = st.columns([2, 1, 1])

        with cfg_col1:
            ds_source = st.selectbox(
                "Benchmark Dataset",
                options=ds_options,
            )
            custom_ds_file = None
            if ds_source == "Upload Custom Dataset (.json)":
                custom_ds_file = st.file_uploader("Upload RAGBench JSON", type=["json"], key="ragbench_ds_upload")

            target_repo = st.text_input(
                "Target Repository Path",
                value=str(st.session_state.get("repo_root") or "."),
                help="Local path to the repository matching the benchmark dataset.",
            )

        with cfg_col2:
            rb_offline = st.toggle("Offline Mode (Retrieval Only)", value=True, help="Skip Gemini generation for fast offline retrieval evaluation.")
            rb_hybrid = st.toggle("Hybrid (FAISS + BM25)", value=True)
            rb_reranker = st.toggle("Cross-Encoder Reranker", value=True)
            rb_weighting = st.toggle("Query-Intent Weighting", value=True)

        with cfg_col3:
            rb_top_k = st.slider("Base top_k", min_value=1, max_value=15, value=5)
            rb_rrf_k = st.number_input("RRF_K", min_value=1, max_value=200, value=60, step=10)
            rb_rerank_cap = st.number_input("Reranker Candidate Cap", min_value=5, max_value=100, value=25, step=5)
            rb_llm_judge = st.toggle("Supplementary LLM Judge", value=False, disabled=rb_offline)

        # Repository-Aware Compatibility Pre-Check
        selected_ds: Optional[BenchmarkDataset] = None
        compat_report = None
        try:
            if ds_source == "Upload Custom Dataset (.json)":
                if custom_ds_file is not None:
                    selected_ds = BenchmarkDataset.model_validate(
                        _json.loads(custom_ds_file.getvalue().decode("utf-8"))
                    )
            else:
                selected_ds = load_dataset(ds_label_to_path[ds_source])
        except Exception as exc:
            st.error(f"Failed to load selected dataset: {exc}")

        override_incompat = False
        can_run = True
        if selected_ds is not None and Path(target_repo).exists():
            compat_report = check_dataset_compatibility(selected_ds, target_repo)
            st.markdown("##### 🛡️ Dataset-to-Repository Compatibility")
            cc1, cc2, cc3, cc4 = st.columns(4)
            cc1.metric("Target Repository", compat_report.target_repo_name)
            cc2.metric("Dataset Target", compat_report.dataset_repo_name)
            cc3.metric("Compatibility", f"{compat_report.compatibility_percentage:.1f}%")
            cc4.metric(
                "Files / Symbols Found",
                f"{len(compat_report.compatible_files)}/{compat_report.total_expected_files} · "
                f"{len(compat_report.compatible_symbols)}/{compat_report.total_expected_symbols}",
            )

            if compat_report.missing_files or compat_report.missing_symbols:
                with st.expander("View Compatibility Details (Compatible vs Missing)", expanded=not compat_report.is_compatible):
                    st.markdown(f"**Compatible Files ({len(compat_report.compatible_files)}):** `{compat_report.compatible_files}`")
                    st.markdown(f"**Missing Files ({len(compat_report.missing_files)}):** `{compat_report.missing_files}`")
                    st.markdown(f"**Compatible Symbols ({len(compat_report.compatible_symbols)}):** `{compat_report.compatible_symbols}`")
                    st.markdown(f"**Missing Symbols ({len(compat_report.missing_symbols)}):** `{compat_report.missing_symbols}`")

            if not compat_report.is_compatible:
                st.error(
                    compat_report.repo_mismatch_warning
                    or "This dataset is incompatible with the selected repository."
                )
                override_incompat = st.checkbox(
                    "⚠️ Override incompatibility and run anyway (results will not reflect true repository quality)",
                    value=False,
                )
                can_run = override_incompat
            elif compat_report.repo_mismatch_warning:
                st.warning(compat_report.repo_mismatch_warning)
        elif not Path(target_repo).exists():
            st.warning(f"Target repository path `{target_repo}` does not exist.")
            can_run = False

        run_btn = st.button("🚀 Run Benchmark", type="primary", use_container_width=True, disabled=not can_run or selected_ds is None)

    if run_btn and selected_ds is not None:
        try:
            api_key = get_api_key()
            gemini_svc = GeminiService(api_key=api_key) if (not rb_offline and api_key) else None

            with st.spinner(f"Running RAGBench on {len(selected_ds.records)} questions..."):
                report = runner.run_benchmark(
                    dataset=selected_ds,
                    repo_path=target_repo,
                    top_k=int(rb_top_k),
                    enable_hybrid=rb_hybrid,
                    enable_reranker=rb_reranker,
                    enable_weighting=rb_weighting,
                    rrf_k=int(rb_rrf_k),
                    reranker_max_candidates=int(rb_rerank_cap),
                    offline_mode=rb_offline,
                    use_llm_judge=rb_llm_judge,
                    allow_incompatible=override_incompat,
                )
            st.session_state.ragbench_last_report = report
            st.success(f"Completed run `{report.run_id}` ({report.passed_questions}/{report.total_questions} passed).")
        except Exception as exc:
            st.error(f"Benchmark run failed: {exc}")

    # External Repository Dataset Creator
    with st.expander("➕ Create Benchmark Dataset for Repository"):
        st.caption(
            "Build and validate a repository-specific benchmark dataset. "
            "All expected files and symbols are verified against the target repository before saving."
        )
        new_ds_c1, new_ds_c2 = st.columns(2)
        with new_ds_c1:
            new_ds_id = st.text_input("Dataset ID", value=f"{Path(target_repo).name.lower()}-bench-v1")
        with new_ds_c2:
            new_ds_repo = st.text_input("Target Repo Name", value=st.session_state.get("repo_name") or Path(target_repo).name)

        with st.form("ragbench_add_question_form", clear_on_submit=True):
            fq_id = st.text_input("Question ID", value=f"Q{len(st.session_state.ragbench_draft_records) + 1:02d}")
            fq_text = st.text_input("Question", placeholder="e.g. How does GesturePredictor load the classifier?")
            fc1, fc2, fc3 = st.columns(3)
            with fc1:
                fq_cat = st.selectbox(
                    "Category",
                    options=["file_symbol_lookup", "implementation", "architecture", "execution_flow", "cross_file", "doc_vs_code"],
                )
            with fc2:
                fq_diff = st.selectbox("Difficulty", options=["easy", "medium", "hard"], index=1)
            with fc3:
                fq_absent = st.checkbox("Expect Absent Feature", value=False)
            fq_files = st.text_input("Expected Files (comma-separated relative paths)", placeholder="src/predictor.py, main.py")
            fq_syms = st.text_input("Expected Symbols (comma-separated)", placeholder="GesturePredictor, predict")
            fq_evid = st.text_input("Expected Evidence (comma-separated key terms)", placeholder="joblib.load, predict_proba")
            add_q_submitted = st.form_submit_button("Add Question to Draft")

        if add_q_submitted and fq_text.strip():
            draft_rec = BenchmarkRecord(
                question_id=fq_id.strip() or f"Q{len(st.session_state.ragbench_draft_records) + 1:02d}",
                question=fq_text.strip(),
                category=fq_cat,
                expected_files=[x.strip() for x in fq_files.split(",") if x.strip()],
                expected_symbols=[x.strip() for x in fq_syms.split(",") if x.strip()],
                expected_evidence=[x.strip() for x in fq_evid.split(",") if x.strip()],
                difficulty=fq_diff,
                expect_absent=fq_absent,
            )
            st.session_state.ragbench_draft_records.append(draft_rec.model_dump())
            st.success(f"Added `{draft_rec.question_id}` to draft ({len(st.session_state.ragbench_draft_records)} total).")

        if st.session_state.ragbench_draft_records:
            draft_ds = BenchmarkDataset(
                dataset_id=new_ds_id.strip() or "custom-benchmark",
                repo_name=new_ds_repo.strip() or Path(target_repo).name,
                records=[BenchmarkRecord.model_validate(r) for r in st.session_state.ragbench_draft_records],
            )
            st.dataframe(
                [
                    {
                        "ID": r.question_id,
                        "Category": r.category,
                        "Question": r.question,
                        "Expected Files": ", ".join(r.expected_files),
                        "Expected Symbols": ", ".join(r.expected_symbols),
                    }
                    for r in draft_ds.records
                ],
                use_container_width=True,
            )
            b_col1, b_col2, b_col3 = st.columns(3)
            with b_col1:
                if st.button("🔍 Validate Against Repository"):
                    ok, errs = validate_dataset_against_repo(draft_ds, target_repo)
                    if ok:
                        st.success(f"All {len(draft_ds.records)} questions verified against `{target_repo}`!")
                    else:
                        st.error("Validation failed — unverified files or symbols detected:")
                        for e in errs:
                            st.write(f"- {e}")
            with b_col2:
                if st.button("💾 Save Validated Dataset"):
                    ok, errs = validate_dataset_against_repo(draft_ds, target_repo)
                    if not ok:
                        st.error("Cannot save unverified dataset. Fix missing files/symbols first:")
                        for e in errs:
                            st.write(f"- {e}")
                    else:
                        saved_p = save_dataset(draft_ds, DEFAULT_DATASETS_DIR / f"{draft_ds.dataset_id}.json")
                        st.success(f"Saved validated dataset to `{saved_p}`.")
            with b_col3:
                if st.button("🗑️ Clear Draft"):
                    st.session_state.ragbench_draft_records = []
                    st.rerun()

    # Load active report (latest session run or selected saved run)
    saved_runs = runner.list_runs()
    active_report = st.session_state.get("ragbench_last_report")
    if saved_runs:
        selected_run_id = st.selectbox(
            "View Saved Benchmark Run",
            options=saved_runs,
            index=0,
        )
        if active_report is None or active_report.run_id != selected_run_id:
            try:
                active_report = runner.load_report(selected_run_id)
            except Exception:
                pass

    if active_report is not None:
        st.divider()
        st.markdown(f"#### 📋 Scorecard — `{active_report.run_id}`")
        rep_compat = active_report.dataset_compatibility
        compat_txt = f"{rep_compat.compatibility_percentage:.1f}%" if rep_compat else "N/A"
        mode_txt = "Offline (Retrieval Only)" if active_report.config.offline_mode else "Online (Retrieval + Gemini)"
        st.caption(
            f"**Dataset:** `{active_report.dataset_id}` (v{active_report.dataset_version}) · "
            f"**Repository:** `{active_report.repo_name or Path(active_report.repo_path).name}` · "
            f"**Compatibility:** `{compat_txt}` · "
            f"**Mode:** `{mode_txt}` · "
            f"**Hybrid:** `{active_report.config.enable_hybrid}` | "
            f"**Reranker:** `{active_report.config.enable_reranker}` (cap={active_report.config.reranker_max_candidates}) | "
            f"**Weighting:** `{active_report.config.enable_weighting}`"
        )

        agg_r = active_report.aggregate_retrieval
        agg_a = active_report.aggregate_answer_quality
        lat = active_report.latency_stats
        total_lat = lat.get("total_query_sec")

        c1, c2, c3, c4, c5 = st.columns(5)
        cards = [
            (c1, f"{active_report.passed_questions}/{active_report.total_questions}", "Pass Rate"),
            (c2, f"{agg_r.get('mean_recall_at_k', 0.0):.2%}", "Mean Recall@K"),
            (c3, f"{agg_r.get('mean_mrr', 0.0):.3f}", "Mean MRR"),
            (
                c4,
                f"{agg_a.get('mean_citation_context_validity', 0.0):.2%}" if agg_a else "Offline",
                "Citation Validity",
            ),
            (
                c5,
                f"{total_lat.mean_sec:.2f}s / {total_lat.p95_sec:.2f}s" if total_lat else "N/A",
                "Mean / p95 Latency",
            ),
        ]
        for col, val, label in cards:
            with col:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div class="metric-value">{val}</div>
                        <div class="metric-label">{label}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        # Export buttons
        exp_col1, exp_col2 = st.columns(2)
        with exp_col1:
            st.download_button(
                "⬇️ Export Report (JSON)",
                data=active_report.model_dump_json(indent=2),
                file_name=f"{active_report.run_id}.json",
                mime="application/json",
                use_container_width=True,
            )
        with exp_col2:
            st.download_button(
                "⬇️ Export Results (CSV)",
                data=export_report_csv(active_report),
                file_name=f"{active_report.run_id}.csv",
                mime="text/csv",
                use_container_width=True,
            )

        # Charts: Retrieval Metrics & Stage Latencies
        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            st.markdown("##### 🎯 Retrieval Metrics (Final)")
            ret_chart_data = {
                "Recall@K": agg_r.get("mean_recall_at_k", 0.0),
                "Precision@K": agg_r.get("mean_precision_at_k", 0.0),
                "MRR": agg_r.get("mean_mrr", 0.0),
                "File Hit": agg_r.get("mean_file_hit_rate", 0.0),
                "Symbol Hit": agg_r.get("mean_symbol_hit_rate", 0.0),
                "Source Code %": agg_r.get("mean_source_code_rate", 0.0),
            }
            st.bar_chart(ret_chart_data)

        with chart_col2:
            st.markdown("##### ⏱️ Per-Stage Mean Latency (sec)")
            lat_chart_data = {
                stage.replace("_sec", ""): summary.mean_sec
                for stage, summary in lat.items()
                if stage != "total_query_sec"
            }
            if lat_chart_data:
                st.bar_chart(lat_chart_data)
            else:
                st.info("No per-stage latency data recorded.")

        # Citation validation summary (when online)
        if agg_a:
            st.markdown("##### 📎 Citation & Answer Quality Summary")
            aq_col1, aq_col2, aq_col3, aq_col4 = st.columns(4)
            aq_col1.metric("Path Validity", f"{agg_a.get('mean_citation_path_validity', 0.0):.2%}")
            aq_col2.metric("Line-Range Validity", f"{agg_a.get('mean_citation_line_range_validity', 0.0):.2%}")
            aq_col3.metric("Faithfulness", f"{agg_a.get('mean_faithfulness', 0.0):.2%}")
            aq_col4.metric("Completeness", f"{agg_a.get('mean_completeness', 0.0):.2%}")

        # Failed-question & individual-question inspector
        st.divider()
        st.markdown("##### 🔍 Question-Level Inspector")
        f_col1, f_col2 = st.columns(2)
        with f_col1:
            status_filter = st.selectbox("Filter by Status", ["All", "Failed Only", "Passed Only"])
        with f_col2:
            categories = ["All"] + sorted({r.category for r in active_report.results})
            cat_filter = st.selectbox("Filter by Category", categories)

        filtered_results = active_report.results
        if status_filter == "Failed Only":
            filtered_results = [r for r in filtered_results if not r.passed]
        elif status_filter == "Passed Only":
            filtered_results = [r for r in filtered_results if r.passed]
        if cat_filter != "All":
            filtered_results = [r for r in filtered_results if r.category == cat_filter]

        st.caption(f"Showing {len(filtered_results)} of {len(active_report.results)} questions")
        for qr in filtered_results:
            icon = "✅" if qr.passed else "❌"
            with st.expander(f"{icon} [{qr.question_id}] ({qr.category} · {qr.difficulty}) {qr.question}"):
                if qr.failure_reason:
                    st.error(f"Failure Reason: {qr.failure_reason}")
                q_c1, q_c2 = st.columns(2)
                with q_c1:
                    st.markdown(f"**Retrieved Files:** `{qr.final_metrics.retrieved_files}`")
                    st.markdown(f"**Retrieved Symbols Found:** `{qr.final_metrics.retrieved_symbols}`")
                    st.markdown(f"**Expected File Ranks:** `{qr.retrieved_ranks}`")
                with q_c2:
                    st.markdown(
                        f"**Recall@K:** `{qr.final_metrics.recall_at_k:.2f}` | "
                        f"**MRR:** `{qr.final_metrics.mrr:.2f}` | "
                        f"**Symbol Hit:** `{qr.final_metrics.symbol_hit_rate:.2f}`"
                    )
                    st.markdown(f"**Latencies (sec):** `{qr.latencies}`")

                if qr.stage_metrics:
                    stage_rows = [
                        {
                            "Stage": sname,
                            "Recall@K": sm.recall_at_k,
                            "Precision@K": sm.precision_at_k,
                            "MRR": sm.mrr,
                            "File Hit": sm.file_hit_rate,
                            "Symbol Hit": sm.symbol_hit_rate,
                        }
                        for sname, sm in qr.stage_metrics.items()
                    ]
                    st.dataframe(stage_rows, use_container_width=True)

                if qr.answer_quality:
                    cv = qr.answer_quality.citation_validation
                    st.markdown(
                        f"**Citations:** {cv.supported_by_context_count}/{cv.total_citations} context-valid "
                        f"| **Faithfulness:** `{qr.answer_quality.faithfulness_score:.2f}` "
                        f"| **Completeness:** `{qr.answer_quality.completeness_score:.2f}`"
                    )
                    if cv.invalid_citations:
                        st.warning(f"Invalid citations: {cv.invalid_citations}")
                if qr.generated_answer:
                    st.markdown("**Generated Answer:**")
                    st.markdown(qr.generated_answer)

    # Historical Regression Comparison
    if len(saved_runs) >= 2:
        st.divider()
        st.markdown("##### 📉 Historical Regression Comparison")
        cmp_c1, cmp_c2 = st.columns(2)
        with cmp_c1:
            base_id = st.selectbox("Baseline Run", options=saved_runs, index=min(1, len(saved_runs) - 1))
        with cmp_c2:
            cand_id = st.selectbox("Candidate Run", options=saved_runs, index=0)

        if st.button("⚖️ Compare Runs"):
            try:
                comp = compare_runs(runner.load_report(base_id), runner.load_report(cand_id))
                st.markdown(format_comparison_markdown(comp))
            except Exception as exc:
                st.error(f"Comparison failed: {exc}")

    # Automated Failure Analysis Panel
    if active_report is not None and active_report.failed_questions > 0:
        st.divider()
        st.markdown("##### 🩺 Automated Failure Analysis")
        ds_for_analysis = load_dataset(default_ds_path) if default_ds_path.exists() else None
        fa = analyze_failures(active_report, dataset=ds_for_analysis)
        fa_col1, fa_col2 = st.columns(2)
        with fa_col1:
            st.markdown("**Failures by Lost Stage**")
            st.json(fa.stage_loss_counts)
        with fa_col2:
            st.markdown("**Failures by Probable Cause**")
            st.json(fa.cause_counts)

        fa_rows = [
            {
                "ID": item.question_id,
                "Category": item.category,
                "Lost At Stage": item.lost_at_stage,
                "Probable Cause": item.probable_cause,
                "Missing Files": ", ".join(item.missing_files),
                "Missing Symbols": ", ".join(item.missing_symbols),
                "Recall@K": item.recall_at_k,
                "MRR": item.mrr,
                "Symbol Hit": item.symbol_hit_rate,
            }
            for item in fa.items
        ]
        st.dataframe(fa_rows, use_container_width=True)

    # Reranker Experiments & Multi-Config Comparison
    st.divider()
    st.markdown("##### 🧪 Reranker Experiments & Trade-off Matrix")
    exp_btn_col1, exp_btn_col2 = st.columns(2)
    with exp_btn_col1:
        run_exp_btn = st.button("🔬 Run Reranker Experiment Suite (Offline)", use_container_width=True)
    with exp_btn_col2:
        multi_ids = st.multiselect(
            "Or compare saved runs against baseline",
            options=saved_runs,
            default=saved_runs[:min(3, len(saved_runs))],
        )

    if run_exp_btn:
        try:
            ds_exp = load_dataset(default_ds_path)
            with st.spinner("Running 5-configuration reranker experiment matrix..."):
                _, exp_comp = run_reranker_experiments(
                    dataset=ds_exp,
                    repo_path=target_repo,
                    runs_dir=DEFAULT_RUNS_DIR,
                    offline_mode=True,
                )
            st.markdown(format_multi_experiment_markdown(exp_comp))
        except Exception as exc:
            st.error(f"Experiment suite failed: {exc}")
    elif len(multi_ids) >= 2 and st.button("📊 Compare Selected Configurations"):
        try:
            loaded = [runner.load_report(rid) for rid in multi_ids]
            multi_comp = compare_multiple_runs(baseline=loaded[-1], candidates=loaded[:-1])
            st.markdown(format_multi_experiment_markdown(multi_comp))
        except Exception as exc:
            st.error(f"Multi-config comparison failed: {exc}")
