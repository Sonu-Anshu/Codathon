"""
MindFlow — Adaptive Mental Health Companion AI
Warm-themed Streamlit UI with mood tracking, journaling, and drift detection.
"""
import os, json
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

st.set_page_config(page_title="MindFlow — Mental Health Companion", page_icon="🌿", layout="wide", initial_sidebar_state="expanded")

# ── Warm Lavender + Sage Color Palette ────────────────────────────────────────
# Carefully chosen for readability: dark text on light warm backgrounds
P_BG      = "#FAF8F5"      # warm cream background
P_CARD    = "#FFFFFF"       # white cards
P_SAGE    = "#7BAE7F"       # sage green main accent
P_SAGE_D  = "#5A8F5E"       # darker sage
P_SAGE_L  = "#E8F3E9"       # very light sage tint
P_LAV     = "#9B8EC4"       # soft lavender accent
P_LAV_L   = "#EDEBF5"       # light lavender tint
P_TEXT    = "#2D2D2D"       # near-black text — always readable
P_TEXT2   = "#5A5A5A"       # secondary text — dark gray
P_TEXT3   = "#8A8A8A"       # muted text
P_BORDER  = "#E0DDD8"       # warm gray border
P_DANGER  = "#D96B6B"       # soft red
P_WARN    = "#E5A84B"       # amber
P_BLUE    = "#6B9BD2"       # soft blue

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Lora:ital,wght@0,400;0,500;1,400&display=swap');

html, body, .stApp {{
    background: {P_BG} !important;
    font-family: 'DM Sans', sans-serif !important;
    color: {P_TEXT} !important;
}}
.main .block-container {{ padding: 1.5rem 2.5rem; max-width: 1400px; }}
#MainMenu, footer {{ visibility: hidden; }}
header[data-testid="stHeader"] {{ background: rgba(250,248,245,0.9); backdrop-filter: blur(10px); }}
p, span, div, label {{ color: {P_TEXT} !important; }}

/* Sidebar */
section[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, #FFFFFF 0%, {P_SAGE_L} 100%) !important;
    border-right: 1px solid {P_BORDER};
}}
section[data-testid="stSidebar"] .stRadio > label {{ display:none; }}
section[data-testid="stSidebar"] .stRadio > div {{ gap: 2px !important; }}
section[data-testid="stSidebar"] .stRadio > div > label {{
    padding: 10px 16px !important; border-radius: 10px !important;
    font-weight: 500 !important; color: {P_TEXT} !important;
    transition: all 0.2s ease !important;
}}
section[data-testid="stSidebar"] .stRadio > div > label:hover {{
    background: {P_SAGE_L} !important;
}}
section[data-testid="stSidebar"] .stRadio > div > label[data-checked="true"] {{
    background: {P_SAGE_L} !important; font-weight: 600 !important;
}}

/* Chat Messages */
[data-testid="stChatMessage"] {{
    border-radius: 16px !important; padding: 16px 20px !important;
    margin-bottom: 8px !important; background: {P_CARD} !important;
    border: 1px solid {P_BORDER} !important;
    box-shadow: 0 2px 8px rgba(0,0,0,0.04) !important;
    color: {P_TEXT} !important;
}}
[data-testid="stChatMessage"] p {{ color: {P_TEXT} !important; font-size: 0.92rem; line-height: 1.65; }}
[data-testid="stChatInput"] textarea {{
    border-radius: 24px !important; border: 2px solid {P_BORDER} !important;
    padding: 14px 20px !important; font-family: 'DM Sans', sans-serif !important;
    color: {P_TEXT} !important; background: {P_CARD} !important;
}}
[data-testid="stChatInput"] textarea:focus {{
    border-color: {P_SAGE} !important; box-shadow: 0 0 0 3px rgba(123,174,127,0.15) !important;
}}

/* Buttons */
.stButton > button {{
    border-radius: 10px !important; font-weight: 600 !important;
    font-family: 'DM Sans', sans-serif !important;
    color: {P_TEXT} !important; border: 1px solid {P_BORDER} !important;
    transition: all 0.2s ease !important; background: {P_CARD} !important;
}}
.stButton > button:hover {{
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 12px rgba(0,0,0,0.08) !important;
    border-color: {P_SAGE} !important;
}}
button[data-testid="stBaseButton-primary"],
button[data-testid="stBaseButton-primaryFormSubmit"],
.stFormSubmitButton > button,
.stButton > button[kind="primary"] {{
    background: linear-gradient(135deg, {P_SAGE_D}, {P_SAGE}) !important;
    color: white !important; border: none !important;
}}
button[data-testid="stBaseButton-primary"]:hover,
button[data-testid="stBaseButton-primaryFormSubmit"]:hover,
.stFormSubmitButton > button:hover,
.stButton > button[kind="primary"]:hover {{
    background: linear-gradient(135deg, #4A7F4E, {P_SAGE_D}) !important;
    box-shadow: 0 4px 14px rgba(123,174,127,0.35) !important;
    color: white !important;
}}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {{
    gap: 4px; background: {P_CARD}; border-radius: 12px;
    padding: 4px; box-shadow: 0 1px 4px rgba(0,0,0,0.04);
    border: 1px solid {P_BORDER};
}}
.stTabs [data-baseweb="tab"] {{ border-radius: 8px; font-weight: 500; color: {P_TEXT2}; }}
.stTabs [aria-selected="true"] {{ color: {P_SAGE_D} !important; background: {P_SAGE_L} !important; }}

/* Metrics */
div[data-testid="stMetric"] {{
    background: {P_CARD}; border-radius: 14px; padding: 18px;
    box-shadow: 0 2px 6px rgba(0,0,0,0.04); border: 1px solid {P_BORDER};
    border-left: 4px solid {P_SAGE};
}}
div[data-testid="stMetric"]:hover {{ box-shadow: 0 4px 12px rgba(0,0,0,0.06); }}
div[data-testid="stMetricValue"] {{ color: {P_SAGE_D} !important; }}
div[data-testid="stMetricLabel"] {{ color: {P_TEXT2} !important; }}

/* Expanders */
div[data-testid="stExpander"] {{
    background: {P_CARD}; border: 1px solid {P_BORDER}; border-radius: 12px;
}}
div[data-testid="stExpander"] p {{ color: {P_TEXT} !important; }}

/* Inputs */
.stTextInput input, .stTextArea textarea {{
    border-radius: 10px !important; border-color: {P_BORDER} !important;
    color: {P_TEXT} !important; background: {P_CARD} !important;
}}
.stTextInput input:focus, .stTextArea textarea:focus {{
    border-color: {P_SAGE} !important; box-shadow: 0 0 0 3px rgba(123,174,127,0.12) !important;
}}
.stSelectbox > div > div {{ color: {P_TEXT} !important; }}

hr {{ border-color: {P_BORDER}; opacity: 0.5; }}

/* Custom classes */
.mf-hero {{ font-size: 2.4rem; font-weight: 700; color: {P_SAGE_D}; letter-spacing: -1px; margin: 0; font-family: 'Lora', serif; }}
.mf-sub {{ font-size: 1rem; color: {P_TEXT2}; margin: 6px 0 0; }}
.mf-card {{
    background: {P_CARD}; border-radius: 16px; padding: 20px 24px;
    border: 1px solid {P_BORDER}; box-shadow: 0 2px 8px rgba(0,0,0,0.04);
    margin-bottom: 10px; color: {P_TEXT};
}}
.mf-card-sage {{
    background: {P_SAGE_L}; border-radius: 16px; padding: 20px 24px;
    border: 1px solid #C5DFC7; margin-bottom: 10px; color: {P_TEXT};
}}
.mf-card-lav {{
    background: {P_LAV_L}; border-radius: 16px; padding: 20px 24px;
    border: 1px solid #D5D0E8; margin-bottom: 10px; color: {P_TEXT};
}}
.mf-card-warm {{
    background: #FFF5EB; border-radius: 16px; padding: 18px 22px;
    border: 1px solid #F0D9C0; margin-bottom: 10px; color: {P_TEXT};
}}
.mf-card-alert {{
    background: #FFF0F0; border-radius: 16px; padding: 16px 20px;
    border: 1px solid #F5C6C6; margin-bottom: 10px; color: #8B3A3A;
}}
.mf-stat {{
    background: {P_CARD}; border-radius: 16px; padding: 22px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.04); text-align: center;
    border: 1px solid {P_BORDER}; transition: all 0.3s;
}}
.mf-stat:hover {{ box-shadow: 0 6px 18px rgba(0,0,0,0.07); transform: translateY(-2px); }}
.mf-stat-val {{
    font-size: 2rem; font-weight: 700; color: {P_SAGE_D}; margin: 6px 0 2px;
}}
.mf-stat-val.warn {{ color: {P_WARN}; }}
.mf-stat-val.danger {{ color: {P_DANGER}; }}
.mf-stat-lbl {{ font-size: 0.7rem; text-transform: uppercase; letter-spacing: 1px; color: {P_TEXT3}; font-weight: 600; }}
.mf-stat-sub {{ font-size: 0.72rem; color: {P_TEXT3}; }}
.pill {{ display:inline-block; padding:4px 12px; border-radius:20px; font-size:0.72rem; font-weight:600; margin:2px; }}
.pill-sage {{ background:{P_SAGE_L}; color:{P_SAGE_D}; }}
.pill-lav {{ background:{P_LAV_L}; color:#6B5FA0; }}
.pill-warm {{ background:#FFF5EB; color:#A0724B; }}
.pill-alert {{ background:#FFF0F0; color:#8B3A3A; }}
.pill-blue {{ background:#E8F0FA; color:#4A6FA0; }}
.sect {{ font-size: 1.05rem; font-weight: 700; color: {P_TEXT}; margin: 20px 0 12px; }}
.mood-pill {{
    display: inline-block; background: {P_LAV_L}; color: #6B5FA0;
    padding: 6px 14px; border-radius: 20px; font-size: 0.82rem;
    font-weight: 500; margin: 3px;
}}

@keyframes fadeIn {{ from {{ opacity:0; transform:translateY(6px); }} to {{ opacity:1; transform:translateY(0); }} }}
.animate-in {{ animation: fadeIn 0.35s ease-out; }}

::-webkit-scrollbar {{ width: 6px; }}
::-webkit-scrollbar-thumb {{ background: #C5C0B8; border-radius: 3px; }}
</style>
""", unsafe_allow_html=True)

# ── Helpers ───────────────────────────────────────────────────────────────────
DATA_DIR = Path(__file__).parent / "data"
def load_json(fn):
    p = DATA_DIR / fn
    if not p.exists(): return [] if fn != "profile.json" else {}
    try:
        with open(p) as f: return json.load(f)
    except: return [] if fn != "profile.json" else {}

def do_reset():
    from engine import reset_all_data
    reset_all_data()
    for k in ["messages", "last_state"]: st.session_state.pop(k, None)
    st.rerun()

# ── Session init (persisted from interactions.json) ───────────────────────────
if "messages" not in st.session_state:
    interactions = load_json("interactions.json")
    st.session_state.messages = []
    for i in interactions:
        role = "user" if i["speaker"] == "user" else "assistant"
        st.session_state.messages.append({"role": role, "content": i["raw_content"]})
if "last_state" not in st.session_state: st.session_state.last_state = {}

if not os.environ.get("GOOGLE_API_KEY"):
    st.error("⚠️ Set GOOGLE_API_KEY in a .env file."); st.stop()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""<div style='text-align:center;padding:20px 0 10px'>
        <div style='font-size:2.2rem'>🌿</div>
        <h2 style='margin:0;font-size:1.3rem;font-weight:700;color:#5A8F5E'>MindFlow</h2>
        <p style='color:#8A8A8A;font-size:0.75rem;margin:2px 0 0'>Adaptive Mental Health Companion</p>
    </div>""", unsafe_allow_html=True)
    st.divider()
    page = st.radio("Nav", [
        "💬 Safe Space Chat",
        "📊 Emotional Insights",
        "📝 Journal Analysis",
        "🌱 Coping Toolkit",
        "🫁 Breathing Room",
        "📜 Memory Timeline"
    ], label_visibility="collapsed")
    st.divider()
    profile = load_json("profile.json")
    concern = profile.get("primary_concern")
    if concern:
        st.markdown(f"**💜 Primary Concern**")
        st.caption(concern.replace("_", " ").title())
    stress = profile.get("stress_level", "low")
    st.markdown(f"**📊 Stress Level**")
    stress_colors = {"low": "🟢", "medium": "🟡", "high": "🟠", "critical": "🔴"}
    st.caption(f"{stress_colors.get(stress,'⚪')} {stress.title()}")
    tags = profile.get("mood_tags", [])
    if tags:
        pills = "".join(f'<span class="mood-pill">{t}</span>' for t in tags[:6])
        st.markdown(f"**🎭 Mood Tags**")
        st.markdown(pills, unsafe_allow_html=True)
    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        if st.button("🔄 Reset", use_container_width=True): do_reset()
    with c2:
        st.download_button("💾 Export", data=json.dumps(load_json("interactions.json"), indent=2),
            file_name="mindflow_journal.json", mime="application/json", use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
#  CHAT PAGE
# ══════════════════════════════════════════════════════════════════════════════
def page_chat():
    last = st.session_state.last_state
    interactions = load_json("interactions.json")
    turn_count = len(interactions) // 2

    st.markdown(f"""<div class='animate-in'>
        <p class='mf-hero'>🌿 Safe Space</p>
        <p class='mf-sub'>Your compassionate AI companion · Session {turn_count}</p>
    </div>""", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    if turn_count > 0:
        naive = last.get("naive_token_estimate", 0)
        shadow = last.get("shadow_token_estimate", 0)
        pct = int((naive - shadow) / naive * 100) if naive > 0 else 0
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("💬 Sessions", turn_count)
        c2.metric("⚡ Memory Savings", f"{pct}%")
        c3.metric("📡 Drift Score", f"{last.get('drift_score', 0):.2f}")
        stress = profile.get("stress_level", "low")
        c4.metric("🌡️ Stress", stress.title())
        st.markdown("<br>", unsafe_allow_html=True)

    if not st.session_state.messages:
        st.markdown(f"""<div class='mf-card-sage' style='text-align:center;padding:40px 30px'>
            <div style='font-size:3rem;margin-bottom:12px'>💜</div>
            <h3 style='margin:0 0 8px;color:#2D2D2D'>Welcome to MindFlow</h3>
            <p style='color:#5A5A5A;margin:0;font-size:0.92rem'>
                I'm here to listen without judgment. Share what's on your mind —<br>
                I'll track your emotional patterns and adapt my support to you.
            </p>
        </div>""", unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        cols = st.columns(3)
        suggestions = [
            "😔 I'm feeling really overwhelmed lately",
            "😰 I can't stop worrying about everything",
            "😴 I haven't been sleeping well"
        ]
        for col, s in zip(cols, suggestions):
            with col:
                if st.button(s, use_container_width=True, key=f"sug_{s}"):
                    st.session_state.messages.append({"role": "user", "content": s})
                    with st.spinner("🌿 Listening..."):
                        from engine import agent_graph
                        result = agent_graph.invoke({"user_message": s})
                    st.session_state.messages.append({"role": "assistant", "content": result.get("agent_response", "")})
                    st.session_state.last_state = result
                    st.rerun()

    for msg in st.session_state.messages:
        av = "🌿" if msg["role"] == "assistant" else "🧑"
        with st.chat_message(msg["role"], avatar=av):
            st.markdown(msg["content"])

    if last.get("drift_detected"):
        st.markdown(f"""<div class='mf-card-alert animate-in'>
            💜 <strong>Emotional pattern shift noticed</strong> — Drift score: {last.get('drift_score',0):.2f}
        </div>""", unsafe_allow_html=True)

    if prompt := st.chat_input("Share what's on your mind... this is your safe space 💜"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user", avatar="🧑"):
            st.markdown(prompt)
        with st.chat_message("assistant", avatar="🌿"):
            with st.spinner("🌿 Reflecting..."):
                from engine import agent_graph
                result = agent_graph.invoke({"user_message": prompt})
            st.markdown(result.get("agent_response", ""))
        st.session_state.messages.append({"role": "assistant", "content": result.get("agent_response", "")})
        st.session_state.last_state = result
        st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
#  EMOTIONAL INSIGHTS DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
def page_insights():
    profile = load_json("profile.json")
    drifts = load_json("drift_events.json")
    interactions = load_json("interactions.json")
    recs = load_json("recommendations.json")
    last = st.session_state.last_state
    active_recs = [r for r in recs if r.get("status") == "ACTIVE"]
    old_recs = [r for r in recs if r.get("status") == "UPDATED"]
    total_turns = len(interactions) // 2
    naive = last.get("naive_token_estimate", 0)
    shadow = last.get("shadow_token_estimate", 0)
    pct = int((naive - shadow) / naive * 100) if naive > 0 else 0

    st.markdown("""<div class='animate-in'>
        <p class='mf-hero'>📊 Emotional Insights</p>
        <p class='mf-sub'>Understanding your patterns to support you better</p>
    </div>""", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    cols = st.columns(6)
    data = [
        ("Sessions", str(total_turns), "conversations", ""),
        ("Shadow Tokens", f"{shadow:,}", "optimized context", ""),
        ("Naive Tokens", f"{naive:,}", "unoptimized", ""),
        ("Memory Savings", f"{pct}%", "efficiency", ""),
        ("Mood Shifts", str(len(drifts)), "detected", "warn" if drifts else ""),
        ("Active Support", str(len(active_recs)), f"{len(old_recs)} updated", ""),
    ]
    for col, (lbl, val, sub, cls) in zip(cols, data):
        vcls = f"mf-stat-val {cls}" if cls else "mf-stat-val"
        with col:
            st.markdown(f"""<div class='mf-stat'>
                <div class='mf-stat-lbl'>{lbl}</div><div class='{vcls}'>{val}</div>
                <div class='mf-stat-sub'>{sub}</div></div>""", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    t1, t2, t3, t4, t5 = st.tabs(["🌒 Shadow Context", "📈 Mood Evolution", "⚡ Drift Detection", "💊 Recommendations", "🔁 Refinement"])

    with t1:
        c1, c2 = st.columns([3, 2])
        with c1:
            st.markdown("<p class='sect'>🌒 What the AI Actually Sees</p>", unsafe_allow_html=True)
            st.caption("Older entries are compressed. Recent entries kept in full.")
            st.code(last.get("shadow_prompt", "Start a conversation to see the shadow context."), language="markdown")
            tools = last.get("tool_calls_log", [])
            if tools:
                st.markdown("<p class='sect'>🔧 Memory Lookups</p>", unsafe_allow_html=True)
                for tc in tools:
                    st.markdown(f"<div class='mf-card'>🔧 <code>{tc['tool']}</code> → <code>{json.dumps(tc['args'])}</code></div>", unsafe_allow_html=True)
        with c2:
            st.markdown("<p class='sect'>📦 Token Comparison</p>", unsafe_allow_html=True)
            if naive > 0:
                fig = go.Figure()
                fig.add_trace(go.Bar(x=["Shadow\n(Optimized)"], y=[shadow], marker_color=P_SAGE, text=[f"{shadow:,}"], textposition="outside", width=0.4))
                fig.add_trace(go.Bar(x=["Naive\n(Full History)"], y=[naive], marker_color=P_DANGER, text=[f"{naive:,}"], textposition="outside", width=0.4))
                fig.update_layout(plot_bgcolor=P_BG, paper_bgcolor=P_CARD, font_color=P_TEXT, height=300, margin=dict(t=20,b=30), showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Token data appears after your first conversation.")

    with t2:
        snapshots = profile.get("snapshots", [])
        user_ints = [i for i in interactions if i["speaker"] == "user"]
        if len(user_ints) >= 2:
            sentiments = [i.get("sentiment", "neutral") for i in user_ints]
            turns = list(range(1, len(sentiments) + 1))
            smap = {"positive": 1, "neutral": 0, "negative": -1}
            svals = [smap.get(s, 0) for s in sentiments]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=turns, y=svals, mode="lines+markers",
                line=dict(color=P_SAGE, width=2.5),
                marker=dict(size=12, color=[P_SAGE if v >= 0 else P_DANGER for v in svals]),
                fill="tozeroy", fillcolor="rgba(123,174,127,0.1)"))
            fig.update_layout(title="Emotional Sentiment Over Time", yaxis=dict(tickvals=[-1,0,1], ticktext=["Negative","Neutral","Positive"]),
                plot_bgcolor=P_BG, paper_bgcolor=P_CARD, font_color=P_TEXT, height=300, margin=dict(t=40,b=20))
            st.plotly_chart(fig, use_container_width=True)
            c1,c2,c3 = st.columns(3)
            c1.metric("😊 Positive", sentiments.count("positive"))
            c2.metric("😐 Neutral", sentiments.count("neutral"))
            c3.metric("😟 Negative", sentiments.count("negative"))
        else:
            st.info("Mood evolution appears after 2+ conversations.")
        tags = profile.get("mood_tags", [])
        if tags:
            st.markdown("<p class='sect'>🎭 Accumulated Mood Tags</p>", unsafe_allow_html=True)
            st.markdown("".join(f'<span class="pill pill-lav">{t}</span>' for t in tags), unsafe_allow_html=True)

    with t3:
        c1, c2 = st.columns([3, 2])
        with c1:
            if drifts:
                for ev in drifts:
                    st.markdown(f"""<div class='mf-card-alert'>
                        ⚡ <strong>{ev['drift_type'].replace('_',' ')}</strong> at Session {ev['detected_at_turn']}
                        &nbsp;|&nbsp; Score: <strong>{ev['drift_score']:.2f}</strong>
                        <br><br>{ev['explanation']}
                    </div>""", unsafe_allow_html=True)
                    bc1, bc2 = st.columns(2)
                    with bc1: st.caption("Before"); st.json(ev.get("from_state", {}))
                    with bc2: st.caption("After"); st.json(ev.get("to_state", {}))
                    st.divider()
            else:
                st.info("No emotional drift detected yet. This fires when the AI notices significant shifts in your mood, stress, or concerns.")
        with c2:
            score = drifts[-1]["drift_score"] if drifts else last.get("drift_score", 0)
            fig = go.Figure(go.Indicator(mode="gauge+number", value=score,
                title={"text": "Drift Score", "font": {"color": P_TEXT, "size": 14}},
                gauge={"axis": {"range": [0, 1]}, "bar": {"color": P_SAGE if score < 0.4 else P_DANGER},
                    "steps": [{"range": [0, 0.25], "color": P_SAGE_L}, {"range": [0.25, 0.4], "color": "#F5F0D0"}, {"range": [0.4, 1], "color": "#FFF0F0"}],
                    "threshold": {"line": {"color": P_WARN, "width": 3}, "thickness": 0.8, "value": 0.4}},
                number={"font": {"color": P_SAGE_D if score < 0.4 else P_DANGER, "size": 32}}))
            fig.update_layout(paper_bgcolor=P_CARD, font_color=P_TEXT, height=280, margin=dict(t=30,b=10))
            st.plotly_chart(fig, use_container_width=True)

    with t4:
        if active_recs:
            st.markdown("<p class='sect'>💊 Active Support Strategies</p>", unsafe_allow_html=True)
            for r in active_recs:
                urg = r.get("urgency", "medium")
                cls = "pill-alert" if urg == "high" else "pill-warm" if urg == "medium" else "pill-sage"
                st.markdown(f"""<div class='mf-card-sage'>{r['content']}
                    <br><span class='pill {cls}'>Urgency: {urg}</span>
                    <span class='pill pill-lav'>{r.get('type','general')}</span></div>""", unsafe_allow_html=True)
        if old_recs:
            st.markdown("<p class='sect'>🔄 Previously Updated</p>", unsafe_allow_html=True)
            for r in old_recs:
                st.markdown(f"<div class='mf-card' style='opacity:0.6'>{r['content']}</div>", unsafe_allow_html=True)
        if not recs:
            st.info("Personalized recommendations appear as you share more of your experiences.")

    with t5:
        reflog = last.get("refinement_log", [])
        if reflog:
            scores = [r["score"] for r in reflog]
            labels = [f"v{r['iteration']}" for r in reflog]
            colors = [P_DANGER if s < 5 else P_WARN if s < 7 else P_SAGE for s in scores]
            fig = go.Figure(go.Bar(x=labels, y=scores, marker_color=colors, text=[f"{s}/10" for s in scores], textposition="outside"))
            fig.update_layout(title="Response Empathy Quality", yaxis_range=[0, 11], plot_bgcolor=P_BG, paper_bgcolor=P_CARD, font_color=P_TEXT, height=280, margin=dict(t=40,b=20))
            st.plotly_chart(fig, use_container_width=True)
            for r in reflog:
                icon = "✅" if r["score"] >= 7 else "🔁"
                with st.expander(f"{icon} Iteration {r['iteration']} — Empathy Score: {r['score']}/10"):
                    st.markdown(r["response"])
                    if r.get("critique"): st.caption(f"💬 {r['critique']}")
        else:
            st.info("Chat with MindFlow to see the self-improvement loop.")


# ══════════════════════════════════════════════════════════════════════════════
#  JOURNAL ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
def page_journal():
    st.markdown("""<div class='animate-in'>
        <p class='mf-hero'>📝 Journal Analysis</p>
        <p class='mf-sub'>Write freely — I'll help you understand your emotional patterns</p>
    </div>""", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)
    with st.form("journal_form"):
        entry = st.text_area("✍️ Write your journal entry", height=180,
            placeholder="Today I felt... I've been thinking about... What's been hard is...")
        ctx = st.text_input("📎 Context (optional)", placeholder="e.g. work situation, relationship change")
        submitted = st.form_submit_button("🔍 Analyze Entry", type="primary", use_container_width=True)
    if submitted and entry:
        with st.spinner("🌿 Reading your entry with care..."):
            from engine import analyze_mood_journal
            result = analyze_mood_journal(entry, ctx)
        if result and "error" not in result:
            c1, c2 = st.columns([2, 1])
            with c1:
                st.markdown(f"<div class='mf-card-lav'><strong>🔮 Key Insight:</strong><br>{result.get('key_insight','')}</div>", unsafe_allow_html=True)
                st.markdown(f"<div class='mf-card'><strong>Overall Mood:</strong> {result.get('overall_mood','')}</div>", unsafe_allow_html=True)
            with c2:
                ref = result.get("professional_referral_suggested", False)
                if ref:
                    st.markdown(f"<div class='mf-card-alert'>⚠️ Consider reaching out to a professional therapist.<br>{result.get('referral_reason','')}</div>", unsafe_allow_html=True)
            themes = result.get("emotional_themes", [])
            if themes:
                st.markdown("<p class='sect'>🎭 Emotional Themes</p>", unsafe_allow_html=True)
                st.markdown("".join(f'<span class="pill pill-lav">{t}</span>' for t in themes), unsafe_allow_html=True)
            pos = result.get("positive_signals", [])
            if pos:
                st.markdown("<p class='sect'>✨ Positive Signals</p>", unsafe_allow_html=True)
                for s in pos:
                    st.markdown(f"<div class='mf-card-sage'>✨ {s}</div>", unsafe_allow_html=True)
            techs = result.get("suggested_techniques", [])
            if techs:
                st.markdown("<p class='sect'>🧰 Suggested Techniques</p>", unsafe_allow_html=True)
                for t in techs:
                    st.markdown(f"""<div class='mf-card'>
                        <strong>{t.get('technique','')}</strong> <span class='pill pill-sage'>{t.get('duration','')}</span> <span class='pill pill-blue'>{t.get('type','')}</span>
                        <br><span style='color:#5A5A5A'>{t.get('description','')}</span></div>""", unsafe_allow_html=True)
            prompts = result.get("journal_prompts", [])
            if prompts:
                st.markdown("<p class='sect'>📝 Follow-Up Prompts</p>", unsafe_allow_html=True)
                for p in prompts:
                    st.markdown(f"<div class='mf-card-warm'>💭 {p}</div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  COPING TOOLKIT
# ══════════════════════════════════════════════════════════════════════════════
def page_coping():
    st.markdown("""<div class='animate-in'>
        <p class='mf-hero'>🌱 Coping Toolkit</p>
        <p class='mf-sub'>A personalized daily plan built around your needs</p>
    </div>""", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)
    profile = load_json("profile.json")
    with st.form("coping_form"):
        c1, c2 = st.columns(2)
        with c1:
            concern = st.text_input("💜 Primary Concern", value=(profile.get("primary_concern") or "").replace("_"," ").title(),
                placeholder="e.g. Work stress, Anxiety, Burnout")
        with c2:
            stress = st.selectbox("🌡️ Current Stress Level", ["Low", "Medium", "High", "Critical"],
                index=["low","medium","high","critical"].index(profile.get("stress_level","low")))
        available = st.text_input("⏰ Available Time Per Day", placeholder="e.g. 30 minutes, 1 hour")
        submitted = st.form_submit_button("🌱 Generate My Coping Plan", type="primary", use_container_width=True)
    if submitted and concern:
        with st.spinner("🌱 Creating your personalized plan..."):
            from engine import generate_coping_plan
            result = generate_coping_plan(concern, stress.lower(), available or "30 minutes")
        if result and "error" not in result:
            st.markdown(f"<div class='mf-card-sage'><strong>📋 Plan Overview:</strong><br>{result.get('plan_summary','')}</div>", unsafe_allow_html=True)
            for section, icon, title in [("morning_routine","🌅","Morning Routine"), ("midday_check_in","☀️","Midday Check-In"), ("evening_wind_down","🌙","Evening Wind-Down")]:
                items = result.get(section, [])
                if items:
                    st.markdown(f"<p class='sect'>{icon} {title}</p>", unsafe_allow_html=True)
                    for item in items:
                        st.markdown(f"""<div class='mf-card'>
                            <strong>{item.get('activity','')}</strong> <span class='pill pill-sage'>{item.get('duration','')}</span>
                            <br><span style='color:#5A5A5A'>{item.get('why','')}</span></div>""", unsafe_allow_html=True)
            affs = result.get("affirmations", [])
            if affs:
                st.markdown("<p class='sect'>💜 Daily Affirmations</p>", unsafe_allow_html=True)
                for a in affs:
                    st.markdown(f"<div class='mf-card-lav'>💜 <em>{a}</em></div>", unsafe_allow_html=True)
            warns = result.get("warning_signs", [])
            if warns:
                st.markdown("<p class='sect'>⚠️ Signs You Need More Support</p>", unsafe_allow_html=True)
                for w in warns:
                    st.markdown(f"<div class='mf-card-warm'>⚠️ {w}</div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  BREATHING ROOM
# ══════════════════════════════════════════════════════════════════════════════
def page_breathing():
    st.markdown("""<div class='animate-in'>
        <p class='mf-hero'>🫁 Breathing Room</p>
        <p class='mf-sub'>Guided breathing techniques for calm and clarity</p>
    </div>""", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)
    col_map = {"box_breathing": "Box Breathing (4-4-4-4)", "478": "4-7-8 Relaxation",
               "belly": "Belly Breathing", "coherent": "Coherent Breathing (5-5)"}
    cols = st.columns(4)
    for col, (key, label) in zip(cols, col_map.items()):
        with col:
            if st.button(label, use_container_width=True, key=f"br_{key}"):
                st.session_state.breathing_choice = key
    choice = st.session_state.get("breathing_choice")
    if choice:
        with st.spinner("🫁 Preparing your guided exercise..."):
            from engine import run_breathing_exercise
            result = run_breathing_exercise(choice)
        if result and "error" not in result:
            st.markdown(f"<div class='mf-card-sage' style='text-align:center;padding:30px'><h3 style='color:#2D2D2D;margin:0 0 8px'>🫁 {result.get('name','')}</h3><p style='color:#5A5A5A'>{result.get('description','')}</p></div>", unsafe_allow_html=True)
            steps = result.get("steps", [])
            for i, step in enumerate(steps):
                st.markdown(f"<div class='mf-card-lav'><strong>Step {i+1}:</strong> {step}</div>", unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            with c1: st.markdown(f"<div class='mf-card'><strong>⏱️ Duration:</strong> {result.get('duration','')}</div>", unsafe_allow_html=True)
            with c2: st.markdown(f"<div class='mf-card'><strong>🎯 Best for:</strong> {result.get('best_for','')}</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='mf-card-warm'>🔬 <em>{result.get('science','')}</em></div>", unsafe_allow_html=True)
    else:
        st.markdown("""<div class='mf-card' style='text-align:center;padding:40px'>
            <div style='font-size:3rem;margin-bottom:12px'>🫁</div>
            <h3 style='margin:0 0 8px;color:#2D2D2D'>Choose a Breathing Technique</h3>
            <p style='color:#5A5A5A'>Select one of the techniques above to start a guided session.</p>
        </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  MEMORY TIMELINE
# ══════════════════════════════════════════════════════════════════════════════
def page_memory():
    st.markdown("""<div class='animate-in'>
        <p class='mf-hero'>📜 Memory Timeline</p>
        <p class='mf-sub'>Every interaction stored with semantic pointers for perfect recall</p>
    </div>""", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)
    interactions = load_json("interactions.json")
    if interactions:
        c1, c2 = st.columns([1, 3])
        with c1:
            filt = st.selectbox("Filter", ["All", "You", "Companion"])
        filtered = interactions
        if filt == "You": filtered = [i for i in interactions if i["speaker"] == "user"]
        elif filt == "Companion": filtered = [i for i in interactions if i["speaker"] == "companion"]
        st.metric("Total Memory Objects", len(interactions))
        st.markdown("<br>", unsafe_allow_html=True)
        for i in filtered:
            icon = "🧑" if i["speaker"] == "user" else "🌿"
            label = i['summary_content'][:65] if i.get('summary_content') else i['raw_content'][:65]
            with st.expander(f"{icon} {i['interaction_id']} — {label}"):
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown(f"**Pointer:** `{i.get('pointer_id','')}`")
                    st.markdown(f"**Mood:** {', '.join(i.get('mood_tags', []))}")
                    st.markdown(f"**Tone:** {i.get('emotional_tone', '—')}")
                with c2:
                    st.markdown(f"**Time:** {i.get('timestamp', '')[:19]}")
                    st.markdown(f"**Sentiment:** {i.get('sentiment', 'neutral')}")
                    st.markdown(f"**Stress:** {i.get('stress_level', '—')}")
                st.code(i["raw_content"][:500], language="text")
    else:
        st.info("No memories stored yet. Start a conversation in your Safe Space to build your timeline!")


# ── Router ────────────────────────────────────────────────────────────────────
routes = {
    "💬 Safe Space Chat": page_chat,
    "📊 Emotional Insights": page_insights,
    "📝 Journal Analysis": page_journal,
    "🌱 Coping Toolkit": page_coping,
    "🫁 Breathing Room": page_breathing,
    "📜 Memory Timeline": page_memory,
}
routes.get(page, page_chat)()
