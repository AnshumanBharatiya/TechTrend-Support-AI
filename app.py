"""
app.py  ── TechTrend Support AI (RAG Edition)
──────────────────────────────────────────────
Crawl any support URL → embed into ChromaDB → answer with RAG + OpenAI
"""

import os
import uuid
import json
import traceback
import streamlit as st
from pathlib import Path
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

APP_DIR = Path(__file__).parent
load_dotenv(APP_DIR / ".env")

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="TechTrend Support AI",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Load config defaults ──────────────────────────────────────────────────────
_CFG_PATH = APP_DIR / "config" / "defaults.json"
with open(_CFG_PATH) as f:
    DEFAULTS = json.load(f)


def _show_exception(title: str, exc: Exception):
    """Render a visible error box instead of failing silently."""
    st.error(f"{title}: {exc}")
    with st.expander("Technical details"):
        st.code("".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Playfair+Display:ital,wght@0,600;1,600&display=swap');

*, *::before, *::after { box-sizing: border-box; }

html, body,
[data-testid="stAppViewContainer"],
[data-testid="stAppViewContainer"] > .main {
    font-family: 'Inter', sans-serif;
    background: #f5f7fb !important;
    color: #1a1d2e;
}

.block-container { padding-top: 1.5rem !important; padding-bottom: 2rem !important; }

/* ── SIDEBAR ── */
[data-testid="stSidebar"] {
    background: #ffffff !important;
    border-right: 1px solid #e2e6f0 !important;
    box-shadow: 2px 0 12px rgba(0,0,0,0.04);
}
[data-testid="stSidebar"] * { color: #374151 !important; }
[data-testid="stSidebar"] h3 {
    color: #111827 !important;
    font-size: 0.82rem !important;
    font-weight: 700 !important;
    text-transform: uppercase;
    letter-spacing: 0.09em;
}

/* ── HERO ── */
.hero {
    background: linear-gradient(135deg, #4338ca 0%, #4f46e5 50%, #6366f1 100%);
    border-radius: 20px;
    padding: 2rem 2.5rem;
    margin-bottom: 1.4rem;
    position: relative;
    overflow: hidden;
    box-shadow: 0 8px 32px rgba(79,70,229,0.22);
}
.hero::before {
    content: '';
    position: absolute; top: -60px; right: -60px;
    width: 240px; height: 240px;
    background: rgba(255,255,255,0.07); border-radius: 50%;
}
.hero h1 {
    font-family: 'Playfair Display', serif;
    color: #fff; font-size: 1.9rem; margin: 0 0 0.35rem; font-style: italic;
    position: relative;
}
.hero p { color: rgba(255,255,255,0.78); font-size: 0.86rem; margin: 0; position: relative; }
.hero-tags { margin-top: 0.75rem; position: relative; }
.hero-tag {
    display: inline-block;
    background: rgba(255,255,255,0.15);
    border: 1px solid rgba(255,255,255,0.25);
    border-radius: 999px;
    padding: 0.18rem 0.7rem;
    font-size: 0.7rem; color: #fff; margin-right: 0.35rem; font-weight: 500;
}

/* ── STATUS BADGES ── */
.badge {
    display: inline-flex; align-items: center; gap: 0.3rem;
    padding: 0.28rem 0.8rem; border-radius: 999px;
    font-size: 0.7rem; font-weight: 600; letter-spacing: 0.05em; text-transform: uppercase;
}
.badge-online  { background: #d1fae5; border: 1px solid #6ee7b7; color: #065f46; }
.badge-hitl    { background: #fef3c7; border: 1px solid #fcd34d; color: #92400e; }
.badge-neutral { background: #f3f4f6; border: 1px solid #d1d5db; color: #6b7280; }
.badge-kb      { background: #ede9fe; border: 1px solid #c4b5fd; color: #5b21b6; }

/* ── KB ALERTS ── */
.kb-ready { background: #ecfdf5; border: 1px solid #6ee7b7; border-radius: 10px; padding: 0.5rem 0.85rem; color: #065f46; font-size: 0.8rem; font-weight: 500; }
.kb-empty { background: #fffbeb; border: 1px solid #fcd34d; border-radius: 10px; padding: 0.5rem 0.85rem; color: #92400e; font-size: 0.8rem; font-weight: 500; }

/* ── CHAT BUBBLES ── */
.bubble-wrap { margin: 0.5rem 0; }

.bubble-user {
    background: #4f46e5;
    border-radius: 18px 18px 4px 18px;
    padding: 0.85rem 1.15rem;
    margin-left: 4rem;
    color: #ffffff;
    line-height: 1.65;
    box-shadow: 0 2px 8px rgba(79,70,229,0.18);
}
.bubble-agent {
    background: #ffffff;
    border: 1px solid #e2e6f0;
    border-radius: 18px 18px 18px 4px;
    padding: 0.85rem 1.15rem;
    margin-right: 4rem;
    color: #1a1d2e;
    line-height: 1.7;
    box-shadow: 0 2px 8px rgba(0,0,0,0.05);
}
.bubble-hitl {
    background: #fffbeb;
    border: 1px solid #fcd34d;
    border-radius: 14px;
    padding: 0.85rem 1.15rem;
    color: #78350f;
    line-height: 1.65;
}

.role-lbl {
    font-size: 0.6rem; font-weight: 700; letter-spacing: 0.14em;
    text-transform: uppercase; margin-bottom: 0.3rem; opacity: 0.6;
}
.bubble-user  .role-lbl { color: rgba(255,255,255,0.8); }
.bubble-agent .role-lbl { color: #9ca3af; }
.bubble-hitl  .role-lbl { color: #b45309; }

/* ── SOURCE CHIPS ── */
.sources-row { margin-top: 0.55rem; display: flex; flex-wrap: wrap; gap: 0.35rem; }
.source-chip {
    display: inline-block;
    background: #ede9fe; border: 1px solid #c4b5fd;
    border-radius: 999px; padding: 0.15rem 0.65rem;
    font-size: 0.67rem; color: #5b21b6; text-decoration: none; font-weight: 500;
}
.source-chip:hover { background: #ddd6fe; }

/* ── HISTORY CARDS ── */
.hist-card {
    background: #f9fafb; border: 1px solid #e5e7eb;
    border-radius: 8px; padding: 0.45rem 0.75rem;
    margin-bottom: 0.28rem; font-size: 0.78rem; color: #6b7280;
}
.hist-card strong { color: #374151; }

/* ── INPUTS ── */
.stTextInput input, .stTextArea textarea {
    background: #ffffff !important;
    border: 1.5px solid #d1d5db !important;
    border-radius: 10px !important;
    color: #1a1d2e !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.9rem !important;
}
.stTextInput input:focus, .stTextArea textarea:focus {
    border-color: #4f46e5 !important;
    box-shadow: 0 0 0 3px rgba(79,70,229,0.12) !important;
}
[data-testid="stSidebar"] .stTextInput input {
    background: #f9fafb !important;
    border: 1.5px solid #e5e7eb !important;
    font-size: 0.82rem !important;
}

/* ── BUTTONS ── */
.stButton > button {
    border-radius: 10px !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.82rem !important;
    transition: all 0.15s !important;
    border: 1.5px solid #e5e7eb !important;
    color: #374151 !important;
    background: #ffffff !important;
}
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #4338ca, #6366f1) !important;
    color: #fff !important;
    border: none !important;
    box-shadow: 0 2px 8px rgba(79,70,229,0.28) !important;
}
.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(0,0,0,0.1) !important;
}

/* ── EMPTY STATE ── */
.empty-state {
    text-align: center; padding: 2.5rem 1rem;
    color: #9ca3af; font-size: 0.88rem;
    background: #ffffff; border: 1px dashed #d1d5db;
    border-radius: 16px; margin: 1rem 0;
}
.empty-state .emoji { font-size: 2.2rem; margin-bottom: 0.5rem; }

.stDivider { border-color: #e5e7eb !important; }
div[data-testid="stHorizontalBlock"] { gap: 0.5rem; }
</style>
""", unsafe_allow_html=True)


# ── Session init ──────────────────────────────────────────────────────────────
def _init():
    defaults = {
        "user_id":       str(uuid.uuid4())[:8].upper(),
        "thread_id":     str(uuid.uuid4())[:8].upper(),
        "messages":      [],
        "user_history":  [],
        "resolutions":   [],
        "hitl_pending":  None,
        "graph":         None,
        "kb_chunks":     0,
        "crawled_urls":  [],
        "pending_input": None,
        "crawl_trigger": False,   # flag to run crawl outside sidebar
        "crawl_url_val": "",      # store URL for crawl
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)

_init()

# ── Lazy graph init ───────────────────────────────────────────────────────────
if st.session_state.graph is None:
    try:
        from agent.graph import create_graph
        st.session_state.graph = create_graph()
    except Exception as exc:
        _show_exception("Failed to initialize the LangGraph agent", exc)
        st.stop()

# ── API key check ─────────────────────────────────────────────────────────────
api_key = os.getenv("OPENAI_API_KEY", "")
if not api_key:
    st.error("❌ OPENAI_API_KEY not found in .env — please add it and restart.")
    st.stop()

# ── KB stats ──────────────────────────────────────────────────────────────────
try:
    from utils.embedder import get_collection_stats, get_collection
    kb_stats = get_collection_stats()
    kb_count = kb_stats.get("total_chunks", 0)
    st.session_state.kb_chunks = kb_count
    if kb_stats.get("error"):
        st.warning(f"Knowledge base is unavailable right now: {kb_stats['error']}")
except Exception as exc:
    _show_exception("Failed to connect to the Chroma knowledge base", exc)
    st.stop()


# ════════════════════════════════════════════════════════════════════════════════
# SIDEBAR  (only UI widgets here — no heavy work, no st.rerun inside)
# ════════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("### 🔑 Session")
    st.markdown(
        f'<span class="badge badge-neutral">👤 {st.session_state.user_id}</span>&nbsp;'
        f'<span class="badge badge-neutral">🧵 {st.session_state.thread_id}</span>',
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.markdown("### 🕷️ Knowledge Base")

    if kb_count > 0:
        st.markdown(f'<div class="kb-ready">✅ {kb_count} chunks indexed</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="kb-empty">⚠ KB empty — crawl a URL below</div>', unsafe_allow_html=True)

    st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)

    crawl_url_input = st.text_input(
        "URL to crawl",
        placeholder="https://yoursite.com/faq  or  /faq.htm  or  /support.php",
        key="crawl_url_input",
        label_visibility="collapsed",
    )

    col_crawl, col_reset = st.columns(2)
    with col_crawl:
        do_crawl = st.button("🚀 Crawl", use_container_width=True, type="primary")
    with col_reset:
        do_reset = st.button("🗑 Reset KB", use_container_width=True)

    # Store crawl intent in session_state — actual crawl runs OUTSIDE sidebar
    if do_crawl:
        if not crawl_url_input.strip().startswith("http"):
            st.warning("Enter a valid URL starting with http(s)://")
        else:
            st.session_state.crawl_trigger = True
            st.session_state.crawl_url_val = crawl_url_input.strip()

    if do_reset:
        get_collection(reset=True)
        st.session_state.kb_chunks    = 0
        st.session_state.crawled_urls = []
        st.success("✅ KB cleared.")
        st.rerun()

    if st.session_state.crawled_urls:
        st.markdown("<div style='height:0.3rem'></div>", unsafe_allow_html=True)
        st.markdown("**Indexed sites:**")
        for u in st.session_state.crawled_urls[-5:]:
            parts  = u.split("//")[-1]
            domain = parts.split("/")[0]
            path   = "/" + "/".join(parts.split("/")[1:])
            st.markdown(
                f"<small style='color:#4f46e5'>🌐 {domain}"
                f"<span style='color:#9ca3af'>{path[:28]}</span></small>",
                unsafe_allow_html=True,
            )

    st.markdown("---")
    st.markdown("### 📋 History")
    if st.session_state.user_history:
        for i, h in enumerate(reversed(st.session_state.user_history[-5:]), 1):
            st.markdown(
                f'<div class="hist-card"><strong>#{i}</strong> {h[:55]}</div>',
                unsafe_allow_html=True,
            )
    else:
        st.markdown('<div class="hist-card">No history yet.</div>', unsafe_allow_html=True)

    st.markdown("---")
    if st.button("🔄 New Session", use_container_width=True):
        st.session_state.thread_id    = str(uuid.uuid4())[:8].upper()
        st.session_state.messages     = []
        st.session_state.hitl_pending = None
        st.rerun()

    st.markdown("---")
    st.markdown("### 💡 Try asking…")
    samples = [
        "How do I reset my password?",
        "What are your terms of service?",
        "How is my data handled?",
        "I need a refund",
        "How do I upgrade my plan?",
        "How do I install the software?",
    ]
    for s in samples:
        if st.button(s, key=f"s_{s}", use_container_width=True):
            st.session_state.pending_input = s


# ════════════════════════════════════════════════════════════════════════════════
# CRAWL EXECUTION  (outside sidebar — safe to use st.rerun / progress here)
# ════════════════════════════════════════════════════════════════════════════════
if st.session_state.crawl_trigger:
    st.session_state.crawl_trigger = False   # reset flag immediately
    crawl_url = st.session_state.crawl_url_val

    try:
        from utils.crawler import crawl_site, crawl_single_url
        from utils.embedder import ingest_documents
    except Exception as exc:
        _show_exception("Failed to load crawl dependencies", exc)
        st.stop()

    progress_bar = st.progress(0, text="Starting crawl…")
    status_box   = st.empty()

    def _progress(cur, total, msg):
        pct = int((cur / max(total, 1)) * 100)
        progress_bar.progress(pct, text=msg[:80])
        status_box.markdown(
            f"<small style='color:#6b7280'>{msg}</small>",
            unsafe_allow_html=True,
        )

    try:
        with st.spinner(f"Crawling {crawl_url} …"):
            docs = crawl_site(crawl_url, max_pages=15)
            if not docs:
                single = crawl_single_url(crawl_url)
                if single:
                    docs = [single]
    except Exception as exc:
        _show_exception(f"Crawl failed for {crawl_url}", exc)
        docs = []

    if not docs:
        st.error("❌ No content found. Check the URL and try again.")
    else:
        try:
            _progress(0, 1, f"Embedding {len(docs)} pages…")
            chunks_added = ingest_documents(
                docs, api_key,
                reset=False,
                progress_callback=_progress,
            )
            st.session_state.kb_chunks = get_collection_stats().get("total_chunks", 0)
            st.session_state.crawled_urls.append(crawl_url)
            progress_bar.progress(100, text="✅ Crawl complete!")
            status_box.empty()
            st.success(f"✅ {chunks_added} chunks added from {len(docs)} pages. You can now ask questions!")
            st.rerun()
        except Exception as exc:
            _show_exception("Embedding or ChromaDB ingest failed", exc)


# ════════════════════════════════════════════════════════════════════════════════
# MAIN AREA
# ════════════════════════════════════════════════════════════════════════════════

# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <h1>TechTrend Support AI</h1>
    <p>RAG-powered · Memory-aware · Human escalation ready · ChromaDB + OpenAI</p>
    <div class="hero-tags">
        <span class="hero-tag">🔍 RAG</span>
        <span class="hero-tag">🧠 Memory</span>
        <span class="hero-tag">🙋 HITL</span>
        <span class="hero-tag">⚡ ChromaDB</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ── Status bar ────────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown('<span class="badge badge-online">● Agent Online</span>', unsafe_allow_html=True)
with c2:
    if kb_count > 0:
        st.markdown(f'<span class="badge badge-kb">📚 {kb_count} chunks</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="badge badge-hitl">⚠ KB Empty</span>', unsafe_allow_html=True)
with c3:
    if st.session_state.hitl_pending:
        st.markdown('<span class="badge badge-hitl">⚠ Awaiting Review</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="badge badge-neutral">✓ No Escalations</span>', unsafe_allow_html=True)
with c4:
    msg_count = len(st.session_state.messages)
    st.markdown(f'<span class="badge badge-neutral">💬 {msg_count} msgs</span>', unsafe_allow_html=True)

st.markdown("---")

# ── Chat messages ─────────────────────────────────────────────────────────────
if not st.session_state.messages:
    st.markdown(
        '<div class="empty-state">'
        '<div class="emoji">👋</div>'
        'Hi! I\'m your TechTrend support assistant.<br>'
        '<span style="font-size:0.8rem;color:#b0b7c3">Crawl a site in the sidebar, then ask me anything.</span>'
        '</div>',
        unsafe_allow_html=True,
    )

for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(
            f'<div class="bubble-wrap"><div class="bubble-user">'
            f'<div class="role-lbl">You</div>{msg["content"]}</div></div>',
            unsafe_allow_html=True,
        )
    elif msg["role"] == "hitl":
        st.markdown(
            f'<div class="bubble-wrap"><div class="bubble-hitl">'
            f'<div class="role-lbl">⚠ Escalated to Human</div>{msg["content"]}</div></div>',
            unsafe_allow_html=True,
        )
    else:
        sources_html = ""
        if msg.get("sources"):
            chips = "".join([
                f'<a class="source-chip" href="{s["url"]}" target="_blank">'
                f'📄 {s["page_type"].upper()}: {s["title"][:28]}</a>'
                for s in msg["sources"][:3] if s.get("url")
            ])
            if chips:
                sources_html = f'<div class="sources-row">{chips}</div>'

        st.markdown(
            f'<div class="bubble-wrap"><div class="bubble-agent">'
            f'<div class="role-lbl">🤖 Support AI</div>'
            f'{msg["content"].replace(chr(10), "<br>")}'
            f'{sources_html}</div></div>',
            unsafe_allow_html=True,
        )

# ── HITL approval block ───────────────────────────────────────────────────────
if st.session_state.hitl_pending:
    st.markdown("---")
    st.markdown(
        "<div style='background:#fffbeb;border:1px solid #fcd34d;border-radius:12px;"
        "padding:1rem 1.2rem;margin-bottom:1rem'>"
        "<strong style='color:#92400e'>🙋 Human Agent Review Required</strong><br>"
        f"<span style='color:#78350f;font-size:0.84rem'>{st.session_state.hitl_pending}</span>"
        "</div>",
        unsafe_allow_html=True,
    )
    ca, cb = st.columns(2)
    with ca:
        if st.button("✅ Approve & Send", type="primary", use_container_width=True):
            msg = f"✅ Human Agent Approved: {st.session_state.hitl_pending}"
            st.session_state.messages.append({"role": "agent", "content": msg})
            st.session_state.hitl_pending = None
            st.rerun()
    with cb:
        if st.button("❌ Reject", use_container_width=True):
            st.session_state.messages.append({
                "role": "agent",
                "content": "❌ Agent rejected the resolution. Please rephrase your query.",
            })
            st.session_state.hitl_pending = None
            st.rerun()

# ── Chat input ────────────────────────────────────────────────────────────────
st.markdown("---")

pending = st.session_state.pop("pending_input", None)

with st.form("chat_form", clear_on_submit=True):
    ci, cb2 = st.columns([5, 1])
    with ci:
        user_input = st.text_input(
            "Message",
            value=pending or "",
            placeholder="Ask anything about our product, policies, or account…",
            label_visibility="collapsed",
        )
    with cb2:
        submitted = st.form_submit_button("Send →", type="primary", use_container_width=True)

final_input = user_input.strip() if submitted else (pending.strip() if pending else "")

if submitted and not user_input.strip():
    st.warning("⚠ Please enter your question.")

elif final_input:
    from agent.state import validate_state, AgentState

    st.session_state.messages.append({"role": "user", "content": final_input})
    st.session_state.user_history.append(final_input[:120])

    raw_state = {
        "messages":          [HumanMessage(content=final_input)],
        "user_id":           st.session_state.user_id,
        "thread_id":         st.session_state.thread_id,
        "user_history":      st.session_state.user_history[:-1],
        "resolutions":       st.session_state.resolutions,
        "escalate":          False,
        "resolution":        None,
        "email":             None,
        "plan":              "free",
        "retrieved_context": None,
        "source_chunks":     None,
    }
    validated = validate_state(raw_state)
    state     = AgentState(**validated)

    try:
        with st.spinner("Thinking…"):
            result = st.session_state.graph.invoke(
                state,
                config={"configurable": {"thread_id": st.session_state.thread_id}},
            )
    except Exception as exc:
        _show_exception("Agent execution failed", exc)
        st.stop()

    if result.get("escalate"):
        resolution = result.get("resolution", "Issue escalated to human agent.")
        st.session_state.hitl_pending = resolution
        st.session_state.messages.append({
            "role": "hitl",
            "content": f"This query has been escalated for human review.\n\nProposed: {resolution}",
        })
    else:
        last    = result["messages"][-1]
        content = last.content if hasattr(last, "content") else str(last)
        sources = result.get("source_chunks") or []
        st.session_state.messages.append({
            "role":    "agent",
            "content": content,
            "sources": sources,
        })

    st.rerun()
