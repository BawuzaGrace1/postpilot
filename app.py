"""PostPilot - Streamlit UI. Run: streamlit run app.py"""
import logging
import os
import uuid
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from src.agent import build_graph, run_graph, text_of
from src.config import MODELS, PLATFORM_LIMITS, TONES
from src.costs import CostTracker, usage_from_messages
from src.prompts import HELP_PROMPT, build_system_prompt
from src.rag import BrandKnowledge
from src.security import Guard, RateLimiter
from src.storage import AuthError, DraftStore, FeedbackStore, LongTermMemory, UserStore
from src.tools import build_tools, limit_check

load_dotenv()
logging.basicConfig(level=logging.INFO)
log = logging.getLogger("postpilot")
ICON = Path(__file__).parent / "assets" / "icon.png"
st.set_page_config(page_title="PostPilot", page_icon=str(ICON), layout="wide")

# Inline SVG logo mark (rounded gradient tile + paper plane)
LOGO_SVG = (
    "<svg width='{s}' height='{s}' viewBox='0 0 48 48' xmlns='http://www.w3.org/2000/svg'>"
    "<rect width='48' height='48' rx='12' fill='#2563eb'/>"
    "<polygon points='11,24 37,12 29,37 23.5,27.5' fill='#fff'/>"
    "<polygon points='23.5,27.5 37,12 26,25' fill='#fff' fill-opacity='.65'/></svg>"
)


def wordmark(size: int = 56, tagline: bool = True) -> str:
    sub = ("<div style='opacity:.65;margin-top:6px'>Your AI social media content agent</div>"
           if tagline else "")
    return (f"<div style='text-align:center'>"
            f"<div style='display:flex;justify-content:center;align-items:center;gap:14px'>"
            f"{LOGO_SVG.format(s=size)}"
            f"<span style='font-size:{size * 0.75}px;font-weight:700;letter-spacing:-1px'>PostPilot</span></div>"
            f"{sub}</div>")


# ---------- custom styling ----------
st.markdown("""
<style>
.stApp {
  background-image:
    radial-gradient(1100px 520px at 8% -10%, rgba(59,130,246,.20), transparent 60%),
    radial-gradient(800px 460px at 100% 0%, rgba(99,102,241,.15), transparent 55%);
}
header[data-testid="stHeader"] { background: transparent; }
footer { visibility: hidden; }
.block-container { padding-top: 2rem; max-width: 1000px; }

[data-testid="stSidebar"] { border-right: 1px solid rgba(127,127,127,.25); }

.stTabs [data-baseweb="tab-list"] {
  gap: 6px; background: rgba(127,127,127,.08); padding: 6px; border-radius: 14px;
}
.stTabs [data-baseweb="tab"] { border-radius: 10px; padding: 8px 18px; height: auto; }
.stTabs [aria-selected="true"] { background: rgba(59,130,246,.25); }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }

[data-testid="stChatMessage"] {
  background: rgba(127,127,127,.08); border: 1px solid rgba(127,127,127,.3);
  border-radius: 16px; padding: 14px 18px; margin-bottom: 10px;
}
[data-testid="stChatInput"] { border-radius: 16px; }

.stButton > button, .stDownloadButton > button {
  border-radius: 12px; border: 1px solid rgba(127,127,127,.3);
  background: rgba(127,127,127,.08); transition: all .15s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
  border-color: #3b82f6; background: rgba(59,130,246,.14); transform: translateY(-1px);
}
.stButton > button[kind="primary"], button[data-testid="stBaseButton-primary"] {
  background: linear-gradient(135deg, #2563eb, #3b82f6); border: none; color: #fff;
}

[data-testid="stMetric"] {
  background: rgba(127,127,127,.08); border: 1px solid rgba(127,127,127,.3);
  border-radius: 14px; padding: 12px 16px;
}
[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 16px; }
input, textarea { border-radius: 12px !important; }
[data-testid="stExpander"] { border-radius: 14px; }
</style>
""", unsafe_allow_html=True)


# ---------- decorations ----------
st.markdown("""
<style>
[data-testid="stHeaderActionElements"] { display: none !important; }
.stTabs [role="tablist"] { border-bottom: none !important; }
.stTabs [data-baseweb="tab-border"], .stTabs [data-baseweb="tab-highlight"] { display: none !important; }
.stTabs [data-baseweb="tab"] { outline: none !important; box-shadow: none !important; }
.stTabs [aria-selected="true"] {
  background: rgba(59,130,246,.22) !important;
  box-shadow: inset 0 0 0 1px rgba(59,130,246,.45) !important;
}
.pp-hero { text-align: center; padding: 1.6rem 0 .4rem; }
.pp-badge {
  display: inline-block; font-size: .72rem; letter-spacing: .12em; text-transform: uppercase;
  padding: 4px 12px; border-radius: 999px; color: #3b82f6;
  background: rgba(59,130,246,.12); border: 1px solid rgba(59,130,246,.35);
}
.pp-title {
  font-size: 2.4rem; font-weight: 700; letter-spacing: -.02em; margin: .7rem 0 .2rem;
  background: linear-gradient(90deg, #2563eb, #60a5fa);
  -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent;
}
.pp-sub { opacity: .65; margin-bottom: 1.2rem; }
.pp-cards { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin: 1.2rem 0 1.4rem; }
.pp-card {
  padding: 14px 16px; border-radius: 14px; background: rgba(127,127,127,.08);
  border: 1px solid rgba(127,127,127,.3); border-top: 2px solid #3b82f6;
}
.pp-card b { display: block; margin-bottom: 4px; }
.pp-card span { font-size: .88rem; opacity: .7; }
.pp-label {
  font-size: .7rem; letter-spacing: .14em; text-transform: uppercase;
  opacity: .55; margin: .8rem 0 -.2rem;
}
@media (max-width: 700px) { .pp-cards { grid-template-columns: 1fr; } }
</style>
""", unsafe_allow_html=True)


# ---------- shared resources (one per server process) ----------
@st.cache_resource
def shared():
    return {"checkpointer": MemorySaver(), "limiter": RateLimiter(), "guard": Guard(),
            "users": UserStore(), "feedback": FeedbackStore(), "memory": LongTermMemory(),
            "drafts": DraftStore()}


S = shared()
ss = st.session_state
ss.setdefault("user", None)
ss.setdefault("thread_id", uuid.uuid4().hex)
ss.setdefault("chat", [])
ss.setdefault("pending", None)
ss.setdefault("review_n", 0)
ss.setdefault("usage", CostTracker())
ss.setdefault("provider", "openai")
ss.setdefault("model", MODELS["openai"][0])
ss.setdefault("dev_extra", "")


# ---------- login ----------
def login_page():
    st.markdown("<div style='height:6vh'></div>", unsafe_allow_html=True)
    _, mid, _ = st.columns([1, 1.3, 1])          # narrow centre column
    with mid:
        st.markdown(wordmark(56), unsafe_allow_html=True)
        with st.container(border=True):
            tab_in, tab_up = st.tabs(["Log in", "Create account"])
            with tab_in:
                u = st.text_input("Username", key="li_u")
                p = st.text_input("Password", type="password", key="li_p")
                if st.button("Log in", use_container_width=True, type="primary"):
                    try:
                        ss.user = S["users"].verify(u, p)
                        st.rerun()
                    except AuthError as e:
                        st.error(str(e))
            with tab_up:
                u = st.text_input("Choose a username", key="su_u")
                p = st.text_input("Choose a password (8+ chars)", type="password", key="su_p")
                if st.button("Create account", use_container_width=True, type="primary"):
                    try:
                        ss.user = S["users"].register(u, p)
                        st.rerun()
                    except AuthError as e:
                        st.error(str(e))


if not ss.user:
    login_page()
    st.stop()
user = ss.user
ss.setdefault("kb", BrandKnowledge(user))


# ---------- sidebar: user settings + developer settings ----------
def get_llm(temperature: float, max_tokens: int):
    if ss.provider == "anthropic":
        temperature = min(temperature, 1.0)
    return init_chat_model(ss.model, model_provider=ss.provider,
                           temperature=temperature, max_tokens=max_tokens)


with st.sidebar:
    st.markdown(wordmark(28, tagline=False), unsafe_allow_html=True)
    st.caption(f"Signed in as **{user}**")
    st.markdown("<div class='pp-label'>Post settings</div>", unsafe_allow_html=True)
    platform = st.selectbox("Platform", list(PLATFORM_LIMITS))
    tone = st.selectbox("Writing personality", list(TONES), help=None)
    st.caption(TONES[tone])
    creativity = st.slider("Creativity", 0.0, 1.2, 0.7, 0.1, help="Higher = more varied wording")
    max_tokens = st.slider("Max reply length (tokens)", 200, 2000, 800, 100)

    u = ss.usage
    st.divider()
    st.metric("Session cost", f"${u.cost:.4f}")
    st.caption(f"{u.input_tokens:,} tokens in / {u.output_tokens:,} out · {ss.model}")

    if st.button("New conversation"):
        ss.thread_id, ss.chat, ss.pending = uuid.uuid4().hex, [], None
        st.rerun()
    if st.button("Log out"):
        for k in ("user", "kb"):
            ss.pop(k, None)
        ss.chat, ss.pending = [], None
        st.rerun()

    # Medium task 8: developer controls are hidden from normal users
    with st.expander("🔧 Developer settings"):
        dev_pw = os.getenv("DEV_PASSWORD")
        if not dev_pw:
            st.caption("Set DEV_PASSWORD in .env to enable.")
        elif st.text_input("Developer password", type="password") == dev_pw:
            ss.provider = st.selectbox("Provider", list(MODELS),
                                       index=list(MODELS).index(ss.provider))
            ss.model = st.selectbox("Model", MODELS[ss.provider])
            ss.dev_extra = st.text_area("Extra system prompt", ss.dev_extra)
            for env in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY"):
                key = st.text_input(env, type="password")
                if key:
                    os.environ[env] = key


# ---------- agent plumbing ----------
def make_graph():
    system = build_system_prompt(
        platform, tone, S["memory"].get(user), S["feedback"].liked(user),
        S["feedback"].lessons(user), ss.dev_extra)
    tools = build_tools(user, ss.kb, S["memory"])
    return build_graph(get_llm(creativity, max_tokens), tools, system, S["guard"],
                       S["drafts"], user, S["checkpointer"])


def process(payload) -> bool:
    try:
        with st.spinner("PostPilot is working..."):
            new, pending = run_graph(make_graph(), payload, ss.thread_id)
    except Exception as e:  # keep the UI alive on API/network/key errors
        log.exception("agent failure")
        st.error(f"Something went wrong ({type(e).__name__}). Check your API key and connection, then try again.")
        return False
    ss.usage.add(ss.model, *usage_from_messages(new))
    for m in new:
        if isinstance(m, AIMessage):
            txt = text_of(m).strip()
            tools = [c["name"] for c in m.tool_calls if c["name"] != "propose_post"]
            if txt:
                ss.chat.append({"role": "assistant", "content": txt, "tools": tools})
    ss.pending = pending
    if pending:
        ss.review_n += 1
    return True


# ---------- tabs ----------
tab_chat, tab_brand, tab_drafts, tab_help = st.tabs([":material/chat: Chat", ":material/menu_book: Brand guide", ":material/draft: Drafts", ":material/help: Help"])

with tab_chat:
    if not ss.chat:
        st.markdown("""
<div class='pp-hero'>
<span class='pp-badge'>AI content agent</span>
<h1 class='pp-title'>What should we post today?</h1>
<p class='pp-sub'>Describe your post, or start with an idea below.</p>
</div>""", unsafe_allow_html=True)
        ideas = [("Announce a product", "campaign", "I'd like a post announcing a new product."),
                 ("Behind the scenes", "photo_camera", "I'd like a behind-the-scenes post."),
                 ("Weekend offer", "local_offer", "I'd like a post promoting a weekend offer."),
                 ("Motivation", "bolt", "I'd like a motivational post for Monday.")]
        for col, (label, icon, text) in zip(st.columns(len(ideas)), ideas):
            if col.button(label, icon=f":material/{icon}:", use_container_width=True, key=f"idea_{label}"):
                ss.queued_prompt = text
                st.rerun()
        st.markdown("""
<div class='pp-cards'>
<div class='pp-card'><b>Remembers you</b><span>Your brand, audience and preferences carry over between sessions.</span></div>
<div class='pp-card'><b>Learns your taste</b><span>Rate drafts and the agent adapts its style to what you like.</span></div>
<div class='pp-card'><b>You stay in control</b><span>Nothing is saved until you review and approve it.</span></div>
</div>""", unsafe_allow_html=True)
    for i, m in enumerate(ss.chat):
        if m["role"] == "draft":
            with st.chat_message("assistant"):
                st.success(f"✅ Approved · {m['platform']}")
                st.write(m["content"])
                if m.get("rated") is None:
                    c1, c2, _ = st.columns([1, 1, 6])
                    note = st.text_input("What should I avoid next time? (optional)", key=f"note_{i}")
                    if c1.button("👍", key=f"up_{i}"):
                        S["feedback"].add(user, m["platform"], m["content"], 1)
                        m["rated"] = 1
                        st.rerun()
                    if c2.button("👎", key=f"down_{i}"):
                        S["feedback"].add(user, m["platform"], m["content"], -1, note)
                        m["rated"] = -1
                        st.rerun()
                else:
                    st.caption("Thanks for the feedback!" if m["rated"] == 1 else "Noted - I'll adjust.")
        else:
            with st.chat_message(m["role"]):
                st.write(m["content"])
                if m.get("tools"):
                    st.caption("🔧 used: " + ", ".join(m["tools"]))

    # Human-in-the-loop review panel
    if ss.pending:
        p = ss.pending
        with st.container(border=True):
            st.subheader(f"Review draft · {p['platform']}")
            text = st.text_area("Edit if you like", p["content"], height=180, key=f"edit_{ss.review_n}")
            try:
                chk = limit_check(p["platform"], text)
                (st.caption if chk["ok"] else st.error)(
                    f"{chk['length']} / {chk['limit']} characters")
            except ValueError:
                chk = {"ok": True}
            feedback = st.text_input("What should change? (for 'Request changes')", key=f"fb_{ss.review_n}")
            a, b, c = st.columns(3)
            if a.button("✅ Approve", disabled=not chk["ok"]):
                if process(Command(resume={"action": "approve", "content": text})):
                    ss.chat.append({"role": "draft", "platform": p["platform"], "content": text, "rated": None})
                st.rerun()
            if b.button("✏️ Request changes", disabled=not feedback.strip()):
                S["feedback"].add(user, p["platform"], p["content"], -1, feedback)
                process(Command(resume={"action": "revise", "feedback": feedback}))
                st.rerun()
            if c.button("🗑️ Reject"):
                process(Command(resume={"action": "reject"}))
                st.rerun()

    prompt = st.chat_input("What should we post?", disabled=bool(ss.pending))
    prompt = prompt or ss.pop("queued_prompt", None)
    if prompt:
        ss.chat.append({"role": "user", "content": prompt})
        if not S["limiter"].allow(user):
            ss.chat.append({"role": "assistant", "content": "⏳ You're sending messages too fast. Please wait a moment."})
        else:
            process({"messages": [HumanMessage(content=prompt)]})
        st.rerun()

with tab_brand:
    st.write("Upload brand voice guides, product facts or past best posts. The agent searches them when it needs them. "
             "(Uses OpenAI embeddings, so an `OPENAI_API_KEY` is required.)")
    up = st.file_uploader("Add .txt or .md files", type=["txt", "md"], accept_multiple_files=True)
    if up and st.button("Add files"):
        for f in up:
            ss.kb.add_document(f.name, f.read().decode("utf-8", errors="ignore"))
        st.rerun()
    pasted = st.text_area("...or paste text", height=120)
    name = st.text_input("Name for pasted text", "brand-notes")
    if st.button("Save pasted text") and pasted.strip():
        ss.kb.add_document(name, pasted)
        st.rerun()
    st.subheader("Your documents")
    for d in ss.kb.list_documents():
        col1, col2 = st.columns([6, 1])
        col1.write(d)
        if col2.button("Delete", key=f"del_{d}"):
            ss.kb.delete_document(d)
            st.rerun()
    st.subheader("What I remember about you")
    new_fact = st.text_input("Add something for me to remember",
                             placeholder="e.g. I run a bakery in Kampala for university students",
                             key="new_fact")
    if st.button("Save to memory") and new_fact.strip():
        S["memory"].add(user, new_fact)
        st.rerun()
    mem = S["memory"].get(user)
    if not mem:
        st.caption("Nothing yet.")
    for i, fact in enumerate(mem):
        c1, c2 = st.columns([8, 1])
        c1.write(f"- {fact}")
        if c2.button("✕", key=f"forget_{i}", help="Forget this"):
            S["memory"].remove(user, i)
            st.rerun()
    if mem and st.button("Forget everything"):
        S["memory"].clear(user)
        st.rerun()

with tab_drafts:
    st.metric("Your ratings", f"👍 {S['feedback'].stats(user)['up']}  ·  👎 {S['feedback'].stats(user)['down']}")
    drafts = S["drafts"].for_user(user)
    for d in reversed(drafts):
        with st.expander(f"{d['platform']} · {d['id']}"):
            st.write(d["content"])
    if drafts:
        st.download_button("Download all (.md)", "\n\n---\n\n".join(
            f"## {d['platform']}\n\n{d['content']}" for d in drafts), "drafts.md")
    else:
        st.caption("Approved posts will show up here.")

with tab_help:
    st.markdown("**Quick start:** pick a platform and personality in the sidebar, describe your post in Chat, "
                "then approve, edit or request changes in the review panel.")
    q = st.text_input("Ask the help guide a question")
    if q and st.button("Ask"):
        try:
            ans = get_llm(0.2, 300).invoke([SystemMessage(content=HELP_PROMPT), HumanMessage(content=q)])
            st.write(text_of(ans))
            ss.usage.add(ss.model, *usage_from_messages([ans]))
        except Exception as e:
            st.error(f"Help is unavailable ({type(e).__name__}).")
