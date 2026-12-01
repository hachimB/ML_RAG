"""Chat UI (Streamlit). Run from p1_ml_rag/:   streamlit run app/ui.py
Needs the API running (uvicorn api:app --app-dir app). The UI never touches the RAG or the DB directly.

Design notes
- One design system: every color comes from the CSS variables below (two palettes: dark = default, light).
- Layout follows familiar chat conventions: conversations on the left, a single reading column,
  user turns as a quiet right-aligned bubble, assistant turns as plain full-width text.
- No avatars, no decorative icons: only functional affordances (new chat, conversation menu).
"""
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")
MAX_CHARS = 1000
SUGGESTIONS = [
    ("Optimization", "What is the difference between batch, mini-batch and stochastic gradient descent?"),
    ("Transformers", "How does self-attention work in transformers?"),
    ("PyTorch", "How do I save and load a trained PyTorch model?"),
    ("Theory", "Explain the bias-variance tradeoff"),
]

PALETTES = {
    "Dark": {
        "bg": "#121212", "sidebar": "#0C0C0C", "surface": "#1C1C1C", "surface-2": "#242424",
        "border": "#2C2C2C", "text": "#EDEDED", "muted": "#9B9B9B", "faint": "#6A6A6A",
        "accent": "#D7D7D7", "accent-text": "#121212", "code": "#181818", "focus": "#5A5A5A",
    },
    "Light": {
        "bg": "#FFFFFF", "sidebar": "#F7F7F7", "surface": "#F2F2F2", "surface-2": "#EAEAEA",
        "border": "#E3E3E3", "text": "#1A1A1A", "muted": "#666666", "faint": "#999999",
        "accent": "#1A1A1A", "accent-text": "#FFFFFF", "code": "#F6F6F6", "focus": "#BDBDBD",
    },
}

st.set_page_config(page_title="ML Books", layout="centered", initial_sidebar_state="expanded")

if "theme" not in st.session_state:
    st.session_state.theme = "Dark"


def inject_css(theme: str) -> None:
    v = "\n".join(f"--{k}: {c};" for k, c in PALETTES[theme].items())
    st.markdown(f"""
<style>
:root {{ {v} }}
html, body, .stApp, [data-testid="stAppViewContainer"] {{
  background: var(--bg) !important; color: var(--text);
  font-family: "Inter", -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  -webkit-font-smoothing: antialiased;
}}
[data-testid="stHeader"] {{ background: transparent; }}
/* Hide only the Streamlit menu / deploy actions: the toolbar itself also holds the "reopen sidebar" button */
[data-testid="stMainMenu"], [data-testid="stAppDeployButton"], [data-testid="stToolbarActions"],
[data-testid="stDecoration"], #MainMenu, footer {{ display: none !important; }}
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapseButton"] {{
  display: flex !important; visibility: visible !important; }}
[data-testid="stExpandSidebarButton"] button, [data-testid="stSidebarCollapseButton"] button,
[data-testid="stExpandSidebarButton"] svg, [data-testid="stSidebarCollapseButton"] svg {{
  color: var(--muted) !important; fill: var(--muted) !important; }}
[data-testid="stExpandSidebarButton"] button:hover, [data-testid="stSidebarCollapseButton"] button:hover {{
  background: var(--surface) !important; }}
.block-container {{ max-width: 760px; padding: 3rem 1.25rem 7rem; }}
p, li, span, label, .stMarkdown {{ color: var(--text); }}
.stMarkdown p, .stMarkdown li {{ font-size: 0.975rem; line-height: 1.7; }}
.stMarkdown a {{ color: var(--text); text-decoration: underline; text-underline-offset: 3px; }}
.stMarkdown code {{ background: var(--surface); color: var(--text); border-radius: 4px; padding: .1rem .35rem; }}
.stMarkdown pre, [data-testid="stCode"] pre {{ background: var(--code) !important; border: 1px solid var(--border);
  border-radius: 10px; }}
hr {{ border-color: var(--border); }}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] {{ background: var(--sidebar); border-right: 1px solid var(--border); }}
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {{ padding-top: 1rem; }}
.brand {{ font-weight: 600; font-size: 0.95rem; letter-spacing: .01em; color: var(--text); margin: 0 0 1rem .2rem; }}
.section {{ font-size: 0.72rem; font-weight: 600; letter-spacing: .08em; text-transform: uppercase;
  color: var(--faint); margin: 1.4rem 0 .4rem .6rem; }}
[data-testid="stSidebar"] .stButton button {{
  justify-content: flex-start; text-align: left; width: 100%;
  background: transparent; color: var(--muted); border: 1px solid transparent; border-radius: 8px;
  font-size: 0.875rem; font-weight: 400; padding: .4rem .6rem; min-height: 0; box-shadow: none;
}}
[data-testid="stSidebar"] .stButton button p {{ overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
[data-testid="stSidebar"] .stButton button:hover {{ background: var(--surface); color: var(--text); }}
[data-testid="stSidebar"] .stButton button[kind="primary"] {{ background: var(--surface-2); color: var(--text); }}
.st-key-new_chat_box .stButton button {{ border: 1px solid var(--border) !important; color: var(--text) !important;
  justify-content: center !important; font-weight: 500 !important; }}
[data-testid="stSidebar"] [data-testid="stPopover"] button {{ background: transparent; border: none;
  color: var(--faint); min-height: 0; padding: .3rem; box-shadow: none; }}
[data-testid="stSidebar"] [data-testid="stPopover"] button:hover {{ color: var(--text); }}
.footnote {{ font-size: 0.75rem; line-height: 1.5; color: var(--faint); margin-top: 1.5rem; }}

/* ---------- popover / expander / alerts ---------- */
[data-testid="stPopoverBody"] {{ background: var(--surface); border: 1px solid var(--border); color: var(--text); }}
[data-testid="stPopoverBody"] .stButton button {{ background: transparent; color: #E5484D;
  border: 1px solid var(--border); width: 100%; }}
[data-testid="stExpander"] details {{ background: transparent; border: 1px solid var(--border); border-radius: 10px; }}
[data-testid="stExpander"] summary {{ color: var(--muted); font-size: 0.82rem; }}
[data-testid="stExpander"] summary:hover {{ color: var(--text); }}
[data-testid="stAlert"] {{ background: var(--surface); color: var(--text); border: 1px solid var(--border); }}

/* ---------- messages ---------- */
[data-testid="stChatMessageAvatarUser"], [data-testid="stChatMessageAvatarAssistant"],
[data-testid="stChatMessage"] > div:first-child:not([data-testid="stChatMessageContent"]) {{ display: none !important; }}
[data-testid="stChatMessage"] {{ background: transparent; padding: 0; margin: 0 0 1.6rem; gap: 0; }}
[data-testid="stChatMessage"]:has([aria-label="Chat message from user"]),
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {{ justify-content: flex-end; }}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {{
  background: var(--surface); border-radius: 18px; padding: .65rem 1rem; max-width: 80%; flex: 0 1 auto;
}}
.sources {{ margin-top: .2rem; }}
.source {{ display: flex; gap: .6rem; font-size: 0.82rem; line-height: 1.5; color: var(--muted); padding: .2rem 0; }}
.source .n {{ color: var(--faint); font-variant-numeric: tabular-nums; min-width: 1.4rem; }}
.source .page {{ color: var(--text); white-space: nowrap; }}

/* ---------- empty state ---------- */
.hero {{ margin: 16vh 0 2.2rem; }}
.hero h1 {{ font-size: 1.75rem; font-weight: 500; letter-spacing: -0.02em; color: var(--text); margin: 0 0 .5rem; }}
.hero p {{ color: var(--muted); font-size: 0.95rem; margin: 0; }}
.st-key-suggestions .stButton button {{
  background: transparent; border: 1px solid var(--border); border-radius: 12px; color: var(--text);
  text-align: left; justify-content: flex-start; align-items: flex-start; padding: .8rem .95rem;
  min-height: 4.6rem; font-size: 0.86rem; font-weight: 400; line-height: 1.45; box-shadow: none;
}}
.st-key-suggestions .stButton button:hover {{ background: var(--surface); border-color: var(--focus); }}
.sugg-label {{ font-size: 0.72rem; font-weight: 600; letter-spacing: .06em; text-transform: uppercase;
  color: var(--faint); margin: 0 0 -.4rem .1rem; }}

/* ---------- composer ---------- */
[data-testid="stBottom"], [data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] {{
  background: var(--bg) !important; }}
/* stChatInput's direct child is the box that paints its OWN background (config color = dark):
   style that layer, otherwise light mode shows dark text on a dark box */
[data-testid="stChatInput"] {{ background: transparent !important; }}
[data-testid="stChatInput"] > div {{ background-color: var(--surface) !important; border: 1px solid var(--border) !important;
  border-radius: 16px !important; color: var(--text) !important; }}
[data-testid="stChatInput"] > div:focus-within {{ border-color: var(--focus) !important; }}
/* The typed text is painted with -webkit-text-fill-color: overriding only `color` leaves it invisible */
[data-testid="stChatInput"] textarea, [data-testid="stChatInputTextArea"] {{
  color: var(--text) !important; -webkit-text-fill-color: var(--text) !important; caret-color: var(--text) !important;
  background: transparent !important; font-size: 0.95rem; }}
[data-testid="stChatInput"] textarea::placeholder, [data-testid="stChatInputTextArea"]::placeholder {{
  color: var(--faint) !important; -webkit-text-fill-color: var(--faint) !important; opacity: 1; }}
[data-testid="stChatInput"] [data-baseweb="textarea"], [data-testid="stChatInput"] [data-baseweb="base-input"] {{
  background: transparent !important; border: none !important; }}
[data-testid="stChatInputSubmitButton"] {{ background: var(--accent) !important; color: var(--accent-text) !important;
  border-radius: 10px !important; }}
.disclaimer {{ text-align: center; font-size: 0.72rem; color: var(--faint); margin-top: .35rem; }}

/* ---------- theme switch ---------- */
[data-testid="stSidebar"] [data-testid="stButtonGroup"] button {{ background: transparent; color: var(--muted);
  border-color: var(--border); font-size: 0.8rem; }}
[data-testid="stSidebar"] [data-testid="stButtonGroup"] button[aria-checked="true"],
[data-testid="stSidebar"] [data-testid="stButtonGroup"] button[kind*="Active"] {{
  background: var(--surface-2); color: var(--text); }}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ API client
def user_id() -> str:
    # In production the login proxy injects X-User; locally everyone is "local"
    return st.context.headers.get("X-User", "local")


def api(method: str, path: str, **kwargs):
    try:
        r = requests.request(method, f"{API_URL}{path}", headers={"X-User": user_id()}, timeout=120, **kwargs)
    except requests.ConnectionError:
        st.error("The service is unreachable. Check that the API is running.")
        st.stop()
    if r.status_code >= 400:
        detail = "Something went wrong. Please try again."
        if r.headers.get("content-type", "").startswith("application/json"):
            d = r.json().get("detail")
            detail = d if isinstance(d, str) else detail
        raise RuntimeError(detail)
    return r.json() if r.content else None


# ------------------------------------------------------------------ state + actions
st.session_state.setdefault("conv_id", None)
st.session_state.setdefault("pending", None)


def new_chat():
    st.session_state.conv_id = None


def open_chat(conv_id: str):
    st.session_state.conv_id = conv_id


def delete_chat(conv_id: str):
    api("DELETE", f"/conversations/{conv_id}")
    if st.session_state.conv_id == conv_id:
        st.session_state.conv_id = None


def ask(question: str):
    st.session_state.pending = question


inject_css(st.session_state.theme)

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("<div class='brand'>ML Books</div>", unsafe_allow_html=True)
    with st.container(key="new_chat_box"):   # keyed container -> CSS class .st-key-new_chat_box
        st.button("New chat", on_click=new_chat, key="new_chat", icon=":material/edit_square:")

    conversations = api("GET", "/conversations") or []
    if conversations:
        st.markdown("<div class='section'>Recent</div>", unsafe_allow_html=True)
    for c in conversations:
        col_title, col_menu = st.columns([0.86, 0.14], gap="small", vertical_alignment="center")
        with col_title:
            st.button(c["title"], key=f"open_{c['id']}", on_click=open_chat, args=(c["id"],),
                      type="primary" if c["id"] == st.session_state.conv_id else "secondary", help=c["title"])
        with col_menu:
            with st.popover("", icon=":material/more_horiz:", key=f"menu_{c['id']}"):
                st.markdown("<div style='font-size:.85rem;margin-bottom:.6rem'>Delete this conversation?<br>"
                            "<span style='color:var(--muted)'>This cannot be undone.</span></div>",
                            unsafe_allow_html=True)
                st.button("Delete", key=f"del_{c['id']}", on_click=delete_chat, args=(c["id"],))

    st.markdown("<div class='section'>Appearance</div>", unsafe_allow_html=True)
    st.segmented_control("Appearance", ["Dark", "Light"], key="theme", required=True,
                         label_visibility="collapsed")
    st.markdown("<div class='footnote'>Answers are drawn only from four machine-learning textbooks, "
                "with the book, chapter and page behind every claim.</div>", unsafe_allow_html=True)


# ------------------------------------------------------------------ messages
def render_sources(sources: list[dict]) -> None:
    rows = "".join(
        f"<div class='source'><span class='n'>{s['n']}</span>"
        f"<span>{s['title']} · {s['chapter']} · <span class='page'>p. {s['page_label']}</span></span></div>"
        for s in sources)
    with st.expander(f"{len(sources)} source{'s' if len(sources) > 1 else ''}"):
        st.markdown(f"<div class='sources'>{rows}</div>", unsafe_allow_html=True)


def render_message(m: dict) -> None:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            render_sources(m["sources"])


messages = api("GET", f"/conversations/{st.session_state.conv_id}/messages") if st.session_state.conv_id else []

if not messages and not st.session_state.pending:
    st.markdown("<div class='hero'><h1>What would you like to understand?</h1>"
                "<p>Ask about machine learning, deep learning or the mathematics behind them.</p></div>",
                unsafe_allow_html=True)
    with st.container(key="suggestions"):
        cols = st.columns(2, gap="small")
        for i, (label, question) in enumerate(SUGGESTIONS):
            with cols[i % 2]:
                st.markdown(f"<div class='sugg-label'>{label}</div>", unsafe_allow_html=True)
                st.button(question, key=f"sugg_{i}", on_click=ask, args=(question,), width="stretch")

for m in messages:
    render_message(m)

typed = st.chat_input("Ask a question", max_chars=MAX_CHARS)
if typed:
    st.session_state.pending = typed

# ------------------------------------------------------------------ send the pending question
if st.session_state.pending:
    question, st.session_state.pending = st.session_state.pending, None
    if not st.session_state.conv_id:
        st.session_state.conv_id = api("POST", "/conversations")["id"]
    render_message({"role": "user", "content": question})
    with st.chat_message("assistant"):
        with st.spinner("Searching the books"):
            try:
                api("POST", f"/conversations/{st.session_state.conv_id}/messages", json={"question": question})
            except RuntimeError as e:
                st.error(str(e))
                st.stop()
    st.rerun()   # reload from the API (single source of truth): sidebar title + sources appear
