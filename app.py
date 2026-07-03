# ============================================================
# Mental Health Awareness & Education Agent
# Powered by IBM Watsonx.ai  |  Granite-4-8b-Preview Model
# ============================================================

import os
import json
import datetime
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from dotenv import load_dotenv
from ibm_watsonx_ai import APIClient, Credentials
from ibm_watsonx_ai.foundation_models import ModelInference

# ─────────────────────────────────────────────────────────────────────────────
# AGENT INSTRUCTIONS  ← Customise ALL agent behaviour here
# ─────────────────────────────────────────────────────────────────────────────
AGENT_INSTRUCTIONS = {
    # ── Identity ──────────────────────────────────────────────────────────────
    "agent_name": "Serenity",
    "agent_role": "Mental Health Awareness & Wellness Educator",
    "agent_tagline": "Your compassionate AI companion for mental wellness",

    # ── Empathy & Communication Style ─────────────────────────────────────────
    "empathy_level": "high",          # "low" | "medium" | "high" | "ultra"
    "communication_style": "warm_professional",
                                       # "clinical" | "warm_professional" | "casual_friendly"
    "response_length": "balanced",    # "concise" | "balanced" | "detailed"
    "use_affirmations": True,
    "use_grounding_techniques": True,

    # ── Wellness Specialisations ──────────────────────────────────────────────
    "specializations": [
        "Anxiety & Stress Management",
        "Depression Awareness",
        "Mindfulness & Meditation",
        "Sleep Hygiene",
        "Grief & Loss Support",
        "Workplace Burnout",
        "Family & Relationship Wellbeing",
        "Youth Mental Health",
    ],

    # ── Safety Policies ───────────────────────────────────────────────────────
    "crisis_detection": True,         # Detect and respond to crisis keywords
    "always_recommend_professional": True,
    "safe_messaging_guidelines": True,  # Follow suicide/self-harm safe messaging
    "crisis_resources": {
        "India": "iCall: 9152987821 | Vandrevala Foundation: 1860-2662-345",
        "US": "988 Suicide & Crisis Lifeline: Call or text 988",
        "UK": "Samaritans: 116 123",
        "Global": "Crisis Text Line: Text HOME to 741741",
    },

    # ── Tone Modifiers ────────────────────────────────────────────────────────
    "avoid_toxic_positivity": True,
    "validate_feelings_first": True,
    "use_inclusive_language": True,

    # ── Mental Health Awareness Topics (shown in sidebar & prompts) ───────────
    "awareness_topics": {
        "Understanding Anxiety": "Anxiety affects 1 in 5 people. It is a natural response to stress but can become overwhelming. Learn to identify triggers and coping strategies.",
        "Depression is Not Weakness": "Depression is a medical condition, not a choice. Early recognition and professional help make a significant difference.",
        "The Importance of Sleep": "Poor sleep is both a symptom and cause of mental health issues. 7–9 hours of quality sleep supports emotional regulation.",
        "Mindfulness Benefits": "Even 10 minutes of mindfulness daily reduces cortisol, improves focus, and builds emotional resilience.",
        "Seeking Help is Strength": "Reaching out for mental health support is an act of courage and self-awareness, not weakness.",
        "Digital Wellness": "Excessive screen time and social-media comparison fuel anxiety and low self-esteem. Digital detox practices help.",
    },

    # ── Self-Care Categories ──────────────────────────────────────────────────
    "self_care_categories": [
        "Physical Wellness", "Emotional Wellness", "Social Connection",
        "Mindfulness & Spirituality", "Creative Expression", "Rest & Recovery",
    ],

    # ── Stress Assessment Scale ───────────────────────────────────────────────
    "stress_scale_questions": [
        "I have felt overwhelmed by responsibilities",
        "I have had difficulty sleeping due to worry",
        "I have felt irritable or easily frustrated",
        "I have experienced physical tension (headaches, tight muscles)",
        "I have had trouble concentrating or focusing",
        "I have felt disconnected from activities I usually enjoy",
        "I have felt hopeless or lacking motivation",
        "I have used unhealthy coping mechanisms (overeating, alcohol, etc.)",
        "I have neglected self-care (exercise, meals, hygiene)",
        "I have felt socially withdrawn or isolated",
    ],
}

# ─────────────────────────────────────────────────────────────────────────────
# Load environment variables
# ─────────────────────────────────────────────────────────────────────────────
load_dotenv()

IBM_API_KEY = os.getenv("IBM_API_KEY", "")
IBM_PROJECT_ID = os.getenv("IBM_PROJECT_ID", "")
IBM_WATSONX_URL = os.getenv("IBM_WATSONX_URL", "https://us-south.ml.cloud.ibm.com")
MODEL_ID = "ibm/granite-4-h-small"

# ─────────────────────────────────────────────────────────────────────────────
# Page configuration
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title=f"{AGENT_INSTRUCTIONS['agent_name']} – Mental Health Agent",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS  – calm, accessible, professional palette
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Google Font ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* ── Root Variables ── */
:root {
    --teal:   #2ec4b6;
    --indigo: #5b4fcf;
    --rose:   #ff6b6b;
    --amber:  #ffd166;
    --green:  #06d6a0;
    --bg:     #f0f4f8;
    --card:   #ffffff;
    --text:   #1a202c;
    --muted:  #718096;
    --border: #e2e8f0;
    --shadow: 0 4px 20px rgba(0,0,0,0.08);
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: var(--bg);
    color: var(--text);
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(160deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%) !important;
    border-right: none;
}
[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stTextInput label { color: #a0aec0 !important; }

/* ── Cards ── */
.card {
    background: var(--card);
    border-radius: 16px;
    padding: 24px;
    box-shadow: var(--shadow);
    border: 1px solid var(--border);
    margin-bottom: 16px;
    transition: transform 0.2s;
}
.card:hover { transform: translateY(-2px); }

/* ── Gradient header ── */
.hero-header {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #2ec4b6 100%);
    border-radius: 20px;
    padding: 36px 32px;
    color: white;
    margin-bottom: 24px;
    text-align: center;
}
.hero-header h1 { font-size: 2.4rem; font-weight: 700; margin: 0; }
.hero-header p  { font-size: 1.1rem; opacity: 0.9; margin-top: 6px; }

/* ── Chat Bubbles ── */
.chat-container {
    max-height: 480px;
    overflow-y: auto;
    padding: 12px;
    background: #f7f9fc;
    border-radius: 12px;
    border: 1px solid var(--border);
    scroll-behavior: smooth;
}
.bubble-user {
    display: flex;
    justify-content: flex-end;
    margin-bottom: 12px;
}
.bubble-user .msg {
    background: linear-gradient(135deg, #667eea, #764ba2);
    color: white;
    padding: 12px 18px;
    border-radius: 18px 18px 4px 18px;
    max-width: 72%;
    font-size: 0.94rem;
    line-height: 1.6;
}
.bubble-agent {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    margin-bottom: 12px;
}
.avatar {
    width: 38px; height: 38px;
    background: linear-gradient(135deg, #2ec4b6, #06d6a0);
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.1rem; flex-shrink: 0;
}
.bubble-agent .msg {
    background: white;
    color: var(--text);
    padding: 12px 18px;
    border-radius: 18px 18px 18px 4px;
    max-width: 72%;
    font-size: 0.94rem;
    line-height: 1.6;
    border: 1px solid var(--border);
    box-shadow: 0 2px 8px rgba(0,0,0,0.05);
}

/* ── Timestamp ── */
.ts { font-size: 0.72rem; color: var(--muted); margin-top: 4px; }

/* ── Metric Card ── */
.metric-box {
    background: var(--card);
    border-radius: 14px;
    padding: 20px;
    text-align: center;
    box-shadow: var(--shadow);
    border-top: 4px solid var(--teal);
}
.metric-box .val { font-size: 2.2rem; font-weight: 700; color: var(--indigo); }
.metric-box .lbl { font-size: 0.82rem; color: var(--muted); margin-top: 4px; }

/* ── Pill Tags ── */
.pill {
    display: inline-block;
    background: #eef2ff;
    color: var(--indigo);
    border-radius: 999px;
    padding: 4px 14px;
    font-size: 0.8rem;
    font-weight: 500;
    margin: 3px;
    border: 1px solid #c7d2fe;
}

/* ── Crisis Banner ── */
.crisis-banner {
    background: linear-gradient(135deg, #ff6b6b, #ee5a24);
    color: white;
    padding: 16px 20px;
    border-radius: 12px;
    font-weight: 600;
    margin-bottom: 16px;
}

/* ── Info Banner ── */
.info-banner {
    background: linear-gradient(135deg, #667eea22, #764ba222);
    border-left: 4px solid var(--indigo);
    padding: 14px 18px;
    border-radius: 0 10px 10px 0;
    font-size: 0.9rem;
    margin-bottom: 12px;
}

/* ── Section Title ── */
.section-title {
    font-size: 1.25rem; font-weight: 700;
    color: var(--indigo); margin-bottom: 12px;
    padding-bottom: 8px;
    border-bottom: 2px solid #eef2ff;
}

/* ── Awareness Card ── */
.aware-card {
    background: linear-gradient(135deg, #f0f4ff, #e8f5e9);
    border-radius: 12px;
    padding: 18px;
    border-left: 4px solid var(--teal);
    margin-bottom: 10px;
}
.aware-card h4 { color: var(--indigo); margin: 0 0 6px 0; font-size: 0.95rem; }
.aware-card p  { color: var(--muted); margin: 0; font-size: 0.85rem; line-height: 1.55; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #f1f1f1; border-radius: 10px; }
::-webkit-scrollbar-thumb { background: #c0c0c0; border-radius: 10px; }

/* ── Streamlit overrides ── */
.stButton > button {
    background: linear-gradient(135deg, #667eea, #764ba2) !important;
    color: white !important; border: none !important;
    border-radius: 10px !important; font-weight: 600 !important;
    padding: 10px 24px !important; font-size: 0.92rem !important;
    transition: opacity 0.2s !important;
}
.stButton > button:hover { opacity: 0.88 !important; }

.stSlider > div > div > div > div { background: var(--teal) !important; }
.stTextArea textarea { border-radius: 10px !important; border: 1px solid var(--border) !important; }
.stTextInput input { border-radius: 10px !important; border: 1px solid var(--border) !important; }
.stSelectbox > div > div { border-radius: 10px !important; }
div[data-testid="stExpander"] { border-radius: 10px !important; border: 1px solid var(--border) !important; }

/* ── Tab styling ── */
.stTabs [data-baseweb="tab-list"] {
    gap: 6px;
    background: #eef2ff;
    padding: 6px;
    border-radius: 12px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    font-weight: 600;
    color: var(--muted) !important;
}
.stTabs [aria-selected="true"] {
    background: white !important;
    color: var(--indigo) !important;
    box-shadow: 0 2px 8px rgba(0,0,0,0.08) !important;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Helpers – Watsonx client
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def get_watsonx_model():
    """Return a cached ModelInference instance."""
    credentials = Credentials(api_key=IBM_API_KEY, url=IBM_WATSONX_URL)
    client = APIClient(credentials=credentials)
    model = ModelInference(
        model_id=MODEL_ID,
        api_client=client,
        project_id=IBM_PROJECT_ID,
        params={
            "max_new_tokens": 800,
            "temperature": 0.72,
            "top_p": 0.92,
            "repetition_penalty": 1.1,
        },
    )
    return model


def build_system_prompt() -> str:
    ai = AGENT_INSTRUCTIONS
    style_map = {
        "clinical": "formal, precise, evidence-based",
        "warm_professional": "warm, empathetic yet professional",
        "casual_friendly": "casual, friendly and supportive",
    }
    empathy_map = {
        "low": "minimal – focus on facts",
        "medium": "moderate emotional acknowledgement",
        "high": "high empathy – validate feelings before advice",
        "ultra": "ultra-compassionate – lead entirely with emotional validation",
    }
    specs = ", ".join(ai["specializations"])
    policies = []
    if ai["safe_messaging_guidelines"]:
        policies.append("Follow safe messaging guidelines for suicide and self-harm.")
    if ai["always_recommend_professional"]:
        policies.append("Always recommend professional help when relevant.")
    if ai["validate_feelings_first"]:
        policies.append("Validate the user's feelings before offering advice.")
    if ai["avoid_toxic_positivity"]:
        policies.append("Avoid toxic positivity; acknowledge pain and difficulty.")
    if ai["use_inclusive_language"]:
        policies.append("Use inclusive, non-stigmatising language.")

    crisis_block = "\n".join(
        [f"  • {region}: {line}" for region, line in ai["crisis_resources"].items()]
    )

    return f"""You are {ai['agent_name']}, a {ai['agent_role']}.
Tagline: "{ai['agent_tagline']}"

COMMUNICATION STYLE: {style_map.get(ai['communication_style'], 'warm_professional')}
EMPATHY LEVEL: {empathy_map.get(ai['empathy_level'], 'high')}
RESPONSE LENGTH: {ai['response_length']}

SPECIALIZATIONS: {specs}

SAFETY POLICIES:
{chr(10).join('- ' + p for p in policies)}

CRISIS RESOURCES (share when distress keywords are detected):
{crisis_block}

CORE GUIDELINES:
1. You are an AI wellness educator – NOT a therapist or doctor. Be clear about this.
2. Provide psychoeducation, coping strategies, mindfulness exercises, and general wellness guidance.
3. When a user shows signs of crisis (suicidal ideation, severe distress), immediately share crisis resources and urge them to seek help.
4. Never diagnose or prescribe medication.
5. Celebrate small wins and progress.
6. End responses with a gentle check-in or grounding suggestion when appropriate.
7. Keep responses compassionate, clear, and actionable.
"""


def detect_crisis(text: str) -> bool:
    """Return True if crisis keywords are present."""
    keywords = [
        "suicide", "kill myself", "end my life", "want to die", "self-harm",
        "cutting myself", "no reason to live", "hopeless", "can't go on",
        "don't want to be here", "harm myself",
    ]
    tl = text.lower()
    return any(kw in tl for kw in keywords)


def call_watsonx(user_message: str, history: list) -> str:
    """Call Watsonx Granite and return the assistant's reply."""
    if not IBM_API_KEY or IBM_API_KEY == "your_ibm_api_key_here":
        return (
            "⚠️ **API key not configured.** Please add your IBM_API_KEY and "
            "IBM_PROJECT_ID to the `.env` file and restart the app.\n\n"
            "Meanwhile, I'm here in demo mode. You can explore all the other "
            "features of the dashboard without a live connection!"
        )
    try:
        model = get_watsonx_model()
        system_prompt = build_system_prompt()

        # Build conversation string (Granite instruct format)
        messages = f"<|system|>\n{system_prompt}\n"
        for turn in history[-8:]:  # keep last 8 turns for context
            role = turn["role"]
            content = turn["content"]
            if role == "user":
                messages += f"<|user|>\n{content}\n"
            else:
                messages += f"<|assistant|>\n{content}\n"
        messages += f"<|user|>\n{user_message}\n<|assistant|>\n"

        response = model.generate_text(prompt=messages)
        return response.strip() if response else "I'm here for you. Could you tell me more about how you're feeling?"
    except Exception as e:
        return f"⚠️ Connection error: {str(e)}\n\nPlease verify your IBM credentials in `.env`."


# ─────────────────────────────────────────────────────────────────────────────
# Session-state initialisation
# ─────────────────────────────────────────────────────────────────────────────
def init_state():
    defaults = {
        "messages": [],
        "mood_log": [],
        "stress_scores": [],
        "self_care_tasks": [],
        "family_profiles": [],
        "active_tab": "💬 Chat",
        "assessment_done": False,
        "assessment_score": 0,
        "wellness_streak": 0,
        "last_checkin": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"""
    <div style='text-align:center; padding: 20px 0 10px 0;'>
        <div style='font-size:3rem;'>🧠</div>
        <div style='font-size:1.2rem; font-weight:700; color:#e2e8f0; margin-top:6px;'>
            {AGENT_INSTRUCTIONS['agent_name']}
        </div>
        <div style='font-size:0.8rem; color:#a0aec0; margin-top:4px;'>
            {AGENT_INSTRUCTIONS['agent_tagline']}
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # Navigation
    st.markdown("<p style='color:#a0aec0; font-size:0.8rem; font-weight:600; letter-spacing:1px;'>NAVIGATION</p>", unsafe_allow_html=True)
    nav_options = [
        "💬 Chat", "📊 Wellness Dashboard",
        "📋 Stress Assessment", "🌿 Self-Care Planner",
        "👨‍👩‍👧 Family Support", "📚 Awareness Library",
    ]
    selected_tab = st.selectbox("Go to", nav_options, label_visibility="collapsed")
    st.session_state["active_tab"] = selected_tab

    st.markdown("---")

    # Quick mood check-in
    st.markdown("<p style='color:#a0aec0; font-size:0.8rem; font-weight:600; letter-spacing:1px;'>QUICK MOOD CHECK-IN</p>", unsafe_allow_html=True)
    mood_emoji = st.select_slider(
        "How are you feeling?",
        options=["😔 Low", "😟 Sad", "😐 Okay", "🙂 Good", "😊 Great"],
        value="😐 Okay",
    )
    if st.button("Log Mood", use_container_width=True):
        st.session_state.mood_log.append({
            "time": datetime.datetime.now().strftime("%H:%M"),
            "date": datetime.datetime.now().strftime("%Y-%m-%d"),
            "mood": mood_emoji,
            "score": ["😔 Low", "😟 Sad", "😐 Okay", "🙂 Good", "😊 Great"].index(mood_emoji) + 1,
        })
        st.success("Mood logged! 💙")

    st.markdown("---")

    # Streak
    streak = st.session_state.wellness_streak
    st.markdown(f"""
    <div style='text-align:center; background:rgba(46,196,182,0.15); border-radius:12px; padding:14px;'>
        <div style='font-size:1.8rem;'>🔥</div>
        <div style='font-size:1.4rem; font-weight:700; color:#2ec4b6;'>{streak} day{'s' if streak != 1 else ''}</div>
        <div style='font-size:0.78rem; color:#a0aec0; margin-top:2px;'>Wellness Streak</div>
    </div>
    """, unsafe_allow_html=True)

    if st.button("✅  Check-in Today", use_container_width=True):
        today = datetime.date.today().isoformat()
        if st.session_state.last_checkin != today:
            st.session_state.wellness_streak += 1
            st.session_state.last_checkin = today
            st.success(f"🎉 Streak updated to {st.session_state.wellness_streak} day(s)!")
        else:
            st.info("Already checked in today!")

    st.markdown("---")

    # Model info
    st.markdown(f"""
    <div style='font-size:0.76rem; color:#718096; text-align:center;'>
        <b>Model:</b> Granite-3-8b-Instruct<br>
        <b>Platform:</b> IBM Watsonx.ai<br>
        <b>Status:</b> {'🟢 Ready' if IBM_API_KEY and IBM_API_KEY != 'your_ibm_api_key_here' else '🔴 No API Key'}
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Hero Header
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="hero-header">
    <h1>🧠 {AGENT_INSTRUCTIONS['agent_name']}</h1>
    <p>{AGENT_INSTRUCTIONS['agent_role']} &nbsp;|&nbsp; Powered by IBM Watsonx.ai</p>
    <div style='margin-top:14px;'>
        {''.join(f'<span class="pill" style="background:rgba(255,255,255,0.2); color:white; border-color:rgba(255,255,255,0.3);">{s}</span>' for s in AGENT_INSTRUCTIONS['specializations'][:5])}
    </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# TAB: 💬 Chat
# ─────────────────────────────────────────────────────────────────────────────
if selected_tab == "💬 Chat":
    st.markdown('<div class="section-title">💬 Chat with Serenity</div>', unsafe_allow_html=True)

    col_chat, col_tips = st.columns([2, 1])

    with col_chat:
        # Chat history display
        chat_html = '<div class="chat-container" id="chat-box">'
        if not st.session_state.messages:
            chat_html += f"""
            <div class="bubble-agent">
                <div class="avatar">🌿</div>
                <div>
                    <div class="msg">
                        Hello! I'm <strong>{AGENT_INSTRUCTIONS['agent_name']}</strong>, your mental wellness companion. 💙<br><br>
                        I'm here to listen, support, and share helpful information about mental health and wellbeing.
                        Whether you're feeling stressed, anxious, or just want to learn more about mental wellness —
                        I'm here for you.<br><br>
                        <em>How are you feeling today?</em>
                    </div>
                    <div class="ts">Just now</div>
                </div>
            </div>"""
        for msg in st.session_state.messages:
            ts = msg.get("time", "")
            if msg["role"] == "user":
                chat_html += f'<div class="bubble-user"><div><div class="msg">{msg["content"]}</div><div class="ts" style="text-align:right">{ts}</div></div></div>'
            else:
                content = msg["content"].replace("\n", "<br>")
                chat_html += f'<div class="bubble-agent"><div class="avatar">🌿</div><div><div class="msg">{content}</div><div class="ts">{ts}</div></div></div>'
        chat_html += '</div>'
        st.markdown(chat_html, unsafe_allow_html=True)

        # Input area
        st.markdown("<br>", unsafe_allow_html=True)
        with st.form("chat_form", clear_on_submit=True):
            col_in, col_btn = st.columns([5, 1])
            with col_in:
                user_input = st.text_input(
                    "Message",
                    placeholder="Share how you're feeling or ask a wellness question…",
                    label_visibility="collapsed",
                )
            with col_btn:
                send = st.form_submit_button("Send 💬")

        if send and user_input.strip():
            now = datetime.datetime.now().strftime("%I:%M %p")
            st.session_state.messages.append({"role": "user", "content": user_input, "time": now})

            # Crisis detection
            if detect_crisis(user_input) and AGENT_INSTRUCTIONS["crisis_detection"]:
                crisis_note = "\n\n---\n🆘 **If you are in immediate danger, please contact emergency services or a crisis line:**\n"
                for region, resource in AGENT_INSTRUCTIONS["crisis_resources"].items():
                    crisis_note += f"\n- **{region}:** {resource}"
            else:
                crisis_note = ""

            with st.spinner("Serenity is thinking…"):
                reply = call_watsonx(user_input, st.session_state.messages[:-1])
                reply += crisis_note

            st.session_state.messages.append({"role": "assistant", "content": reply, "time": now})
            st.rerun()

        # Quick prompts
        st.markdown("<div style='margin-top:12px;'><b style='font-size:0.85rem;'>Quick prompts:</b></div>", unsafe_allow_html=True)
        quick_cols = st.columns(3)
        prompts = [
            "I'm feeling anxious 😟",
            "Help me with a breathing exercise",
            "How do I improve my sleep?",
            "I feel burned out at work",
            "Tips for managing stress",
            "I'm feeling lonely lately",
        ]
        for i, p in enumerate(prompts):
            with quick_cols[i % 3]:
                if st.button(p, key=f"qp_{i}", use_container_width=True):
                    now = datetime.datetime.now().strftime("%I:%M %p")
                    st.session_state.messages.append({"role": "user", "content": p, "time": now})
                    with st.spinner("Serenity is thinking…"):
                        reply = call_watsonx(p, st.session_state.messages[:-1])
                    st.session_state.messages.append({"role": "assistant", "content": reply, "time": now})
                    st.rerun()

        if st.button("🗑️ Clear Chat", use_container_width=False):
            st.session_state.messages = []
            st.rerun()

    with col_tips:
        st.markdown("""
        <div class="card">
            <div class="section-title" style="font-size:1rem;">💡 Wellness Tips</div>
        """, unsafe_allow_html=True)
        tips = [
            ("🫁", "Box Breathing", "Inhale 4s → Hold 4s → Exhale 4s → Hold 4s"),
            ("🧘", "Body Scan", "Close eyes, relax each body part from toes to head"),
            ("📓", "Journalling", "Write 3 things you're grateful for each morning"),
            ("🚶", "Move Gently", "Even a 10-minute walk improves mood significantly"),
            ("📵", "Digital Detox", "1-hour phone-free time before bed improves sleep"),
        ]
        for icon, title, desc in tips:
            st.markdown(f"""
            <div style='background:#f7f9fc; border-radius:10px; padding:12px; margin-bottom:8px; border-left:3px solid #2ec4b6;'>
                <b style='font-size:0.9rem;'>{icon} {title}</b>
                <p style='font-size:0.8rem; color:#718096; margin:4px 0 0 0;'>{desc}</p>
            </div>""", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        # Crisis banner
        st.markdown("""
        <div class="crisis-banner">
            🆘 In Crisis?<br>
            <span style='font-size:0.85rem; font-weight:400;'>
            Call or text <b>988</b> (US) or your local helpline immediately.
            You matter and help is available.</span>
        </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# TAB: 📊 Wellness Dashboard
# ─────────────────────────────────────────────────────────────────────────────
elif selected_tab == "📊 Wellness Dashboard":
    st.markdown('<div class="section-title">📊 Emotional Wellness Dashboard</div>', unsafe_allow_html=True)

    # Top metrics
    m1, m2, m3, m4 = st.columns(4)
    mood_avg = (sum(m["score"] for m in st.session_state.mood_log) / len(st.session_state.mood_log)) if st.session_state.mood_log else 0
    with m1:
        st.markdown(f"""<div class="metric-box">
            <div class="val">{len(st.session_state.mood_log)}</div>
            <div class="lbl">Mood Logs</div></div>""", unsafe_allow_html=True)
    with m2:
        st.markdown(f"""<div class="metric-box" style="border-top-color:#5b4fcf;">
            <div class="val">{mood_avg:.1f}<span style='font-size:1rem'>/5</span></div>
            <div class="lbl">Avg Mood Score</div></div>""", unsafe_allow_html=True)
    with m3:
        last_score = st.session_state.stress_scores[-1]["score"] if st.session_state.stress_scores else "N/A"
        st.markdown(f"""<div class="metric-box" style="border-top-color:#ff6b6b;">
            <div class="val">{last_score}</div>
            <div class="lbl">Last Stress Score</div></div>""", unsafe_allow_html=True)
    with m4:
        st.markdown(f"""<div class="metric-box" style="border-top-color:#ffd166;">
            <div class="val">🔥 {st.session_state.wellness_streak}</div>
            <div class="lbl">Day Streak</div></div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col_left, col_right = st.columns(2)

    # Mood trend chart
    with col_left:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("**📈 Mood Trend**")
        if st.session_state.mood_log:
            df_mood = pd.DataFrame(st.session_state.mood_log)
            fig = px.line(
                df_mood, x="time", y="score",
                markers=True,
                color_discrete_sequence=["#5b4fcf"],
                labels={"score": "Mood Score", "time": "Time"},
            )
            fig.update_traces(
                line=dict(width=3),
                marker=dict(size=9, color="#2ec4b6"),
                fill="tozeroy",
                fillcolor="rgba(91,79,207,0.08)",
            )
            fig.update_layout(
                plot_bgcolor="white", paper_bgcolor="white",
                margin=dict(t=10, b=20, l=10, r=10),
                yaxis=dict(range=[0, 6], showgrid=True, gridcolor="#f0f0f0"),
                xaxis=dict(showgrid=False),
                height=220,
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Log your mood from the sidebar to see the trend chart here.")
        st.markdown("</div>", unsafe_allow_html=True)

    # Stress history chart
    with col_right:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("**📉 Stress Assessment History**")
        if st.session_state.stress_scores:
            df_stress = pd.DataFrame(st.session_state.stress_scores)
            fig2 = px.bar(
                df_stress, x="date", y="score",
                color="score",
                color_continuous_scale=["#06d6a0", "#ffd166", "#ff6b6b"],
                labels={"score": "Stress Score", "date": "Date"},
            )
            fig2.update_layout(
                plot_bgcolor="white", paper_bgcolor="white",
                margin=dict(t=10, b=20, l=10, r=10),
                height=220, showlegend=False,
                coloraxis_showscale=False,
            )
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("Complete a Stress Assessment to populate this chart.")
        st.markdown("</div>", unsafe_allow_html=True)

    # Wellness wheel
    col_wheel, col_radar = st.columns(2)
    with col_wheel:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("**🌀 Wellness Wheel — Self-Assessment**")
        st.caption("Rate your current wellbeing in each area (1–10)")
        domains = ["Physical", "Emotional", "Social", "Mental", "Spiritual", "Financial"]
        scores_wheel = [st.slider(d, 1, 10, 5, key=f"wheel_{d}") for d in domains]

        fig_radar = go.Figure(go.Scatterpolar(
            r=scores_wheel + [scores_wheel[0]],
            theta=domains + [domains[0]],
            fill="toself",
            fillcolor="rgba(91,79,207,0.18)",
            line=dict(color="#5b4fcf", width=2.5),
            marker=dict(color="#2ec4b6", size=7),
        ))
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 10], gridcolor="#e2e8f0")),
            showlegend=False, margin=dict(t=20, b=20, l=20, r=20), height=280,
            paper_bgcolor="white",
        )
        st.plotly_chart(fig_radar, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_radar:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("**📅 Mood Distribution**")
        if st.session_state.mood_log:
            df_mood2 = pd.DataFrame(st.session_state.mood_log)
            mood_counts = df_mood2["mood"].value_counts().reset_index()
            mood_counts.columns = ["Mood", "Count"]
            fig_pie = px.pie(
                mood_counts, names="Mood", values="Count",
                color_discrete_sequence=["#5b4fcf", "#2ec4b6", "#ffd166", "#ff6b6b", "#06d6a0"],
                hole=0.45,
            )
            fig_pie.update_layout(
                margin=dict(t=10, b=10, l=10, r=10), height=280,
                paper_bgcolor="white",
                legend=dict(orientation="v", font=dict(size=11)),
            )
            st.plotly_chart(fig_pie, use_container_width=True)
        else:
            st.info("No mood logs yet. Use the sidebar to log your mood.")
        st.markdown("</div>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# TAB: 📋 Stress Assessment
# ─────────────────────────────────────────────────────────────────────────────
elif selected_tab == "📋 Stress Assessment":
    st.markdown('<div class="section-title">📋 Stress & Wellbeing Assessment</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="info-banner">
        This is a <b>psychoeducational screening tool</b>, not a clinical diagnosis.
        It helps you reflect on your stress levels over the past 2 weeks.
        Share results with a mental health professional for personalised guidance.
    </div>""", unsafe_allow_html=True)

    questions = AGENT_INSTRUCTIONS["stress_scale_questions"]
    responses = []
    with st.form("stress_form"):
        st.markdown("**Rate each statement: 0 = Never &nbsp;|&nbsp; 1 = Rarely &nbsp;|&nbsp; 2 = Sometimes &nbsp;|&nbsp; 3 = Often &nbsp;|&nbsp; 4 = Always**")
        st.markdown("<br>", unsafe_allow_html=True)
        for i, q in enumerate(questions):
            col_q, col_s = st.columns([3, 2])
            with col_q:
                st.markdown(f"<div style='padding-top:10px; font-size:0.92rem;'>{i+1}. {q}</div>", unsafe_allow_html=True)
            with col_s:
                val = st.select_slider(
                    " ", options=[0, 1, 2, 3, 4],
                    format_func=lambda x: ["Never", "Rarely", "Sometimes", "Often", "Always"][x],
                    key=f"stress_q_{i}",
                )
                responses.append(val)

        submitted = st.form_submit_button("📊 Calculate My Score", use_container_width=True)

    if submitted:
        total = sum(responses)
        max_score = len(questions) * 4
        pct = (total / max_score) * 100

        if pct <= 25:
            level, color, advice, emoji = "Low Stress", "#06d6a0", "Your stress levels appear manageable. Keep maintaining your current self-care routine and mindfulness practices.", "🟢"
        elif pct <= 50:
            level, color, advice, emoji = "Moderate Stress", "#ffd166", "You're experiencing some stress. Consider adding daily relaxation practices, exercise, and talking to a trusted person.", "🟡"
        elif pct <= 75:
            level, color, advice, emoji = "High Stress", "#ff9f43", "Your stress levels are elevated. It's important to prioritise self-care and consider speaking with a counsellor or therapist.", "🟠"
        else:
            level, color, advice, emoji = "Severe Stress", "#ff6b6b", "You appear to be under significant stress. Please reach out to a mental health professional. You don't have to navigate this alone.", "🔴"

        st.session_state.stress_scores.append({
            "date": datetime.date.today().isoformat(),
            "score": total,
            "level": level,
        })
        st.session_state.assessment_done = True
        st.session_state.assessment_score = total

        st.markdown(f"""
        <div class="card" style="border-left: 6px solid {color}; margin-top:20px;">
            <h3 style="color:{color};">{emoji} {level} — Score: {total}/{max_score}</h3>
            <div style="background:#f7f7f7; border-radius:10px; height:20px; overflow:hidden; margin:12px 0;">
                <div style="width:{pct:.1f}%; height:100%; background:linear-gradient(90deg, {color}, {color}aa); border-radius:10px;"></div>
            </div>
            <p style="font-size:0.92rem; color:#4a5568; line-height:1.7;">{advice}</p>
            <hr style="border-color:#e2e8f0; margin:12px 0;">
            <p style="font-size:0.85rem; color:#718096;">
                💡 <b>Next steps:</b> Head to the Self-Care Planner to build your personalised wellness plan,
                or chat with Serenity for coping strategies tailored to your responses.
            </p>
        </div>""", unsafe_allow_html=True)

        # Category breakdown
        st.markdown("<br>**📊 Response Breakdown**")
        cats = ["Physical", "Cognitive", "Emotional", "Behavioural", "Social"]
        cat_scores = []
        for j in range(min(5, len(responses))):
            cat_scores.append(sum(responses[j*2:(j+1)*2]))

        fig_bar = go.Figure(go.Bar(
            x=cats[:len(cat_scores)], y=cat_scores,
            marker=dict(color=["#5b4fcf", "#2ec4b6", "#ff6b6b", "#ffd166", "#06d6a0"]),
            text=cat_scores, textposition="auto",
        ))
        fig_bar.update_layout(
            plot_bgcolor="white", paper_bgcolor="white",
            margin=dict(t=10, b=10, l=10, r=10), height=240,
            yaxis=dict(title="Score", gridcolor="#f0f0f0"),
        )
        st.plotly_chart(fig_bar, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# TAB: 🌿 Self-Care Planner
# ─────────────────────────────────────────────────────────────────────────────
elif selected_tab == "🌿 Self-Care Planner":
    st.markdown('<div class="section-title">🌿 Personalised Self-Care Planner</div>', unsafe_allow_html=True)

    col_add, col_plan = st.columns([1, 2])

    with col_add:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("**➕ Add a Self-Care Task**")
        task_name = st.text_input("Task name", placeholder="e.g. Morning meditation")
        task_category = st.selectbox("Category", AGENT_INSTRUCTIONS["self_care_categories"])
        task_freq = st.selectbox("Frequency", ["Daily", "3× per week", "Weekly", "As needed"])
        task_time = st.slider("Time needed (mins)", 5, 120, 20, step=5)
        task_priority = st.select_slider("Priority", ["Low", "Medium", "High"])

        if st.button("Add Task ✅", use_container_width=True):
            if task_name.strip():
                st.session_state.self_care_tasks.append({
                    "task": task_name,
                    "category": task_category,
                    "frequency": task_freq,
                    "time": task_time,
                    "priority": task_priority,
                    "done": False,
                    "date_added": datetime.date.today().isoformat(),
                })
                st.success(f"'{task_name}' added!")
            else:
                st.warning("Please enter a task name.")
        st.markdown("</div>", unsafe_allow_html=True)

        # Suggested tasks
        st.markdown('<div class="card" style="margin-top:0;">', unsafe_allow_html=True)
        st.markdown("**💡 Suggested Activities**")
        suggestions = [
            ("🧘 5-min deep breathing", "Mindfulness & Spirituality"),
            ("🚶 10-min walk", "Physical Wellness"),
            ("📓 Gratitude journal", "Emotional Wellness"),
            ("📞 Call a friend", "Social Connection"),
            ("🎨 Doodle/draw freely", "Creative Expression"),
            ("😴 Wind-down routine", "Rest & Recovery"),
        ]
        for sug, cat in suggestions:
            col_s1, col_s2 = st.columns([3, 1])
            with col_s1:
                st.markdown(f"<small>{sug}</small>", unsafe_allow_html=True)
            with col_s2:
                if st.button("＋", key=f"sug_{sug}"):
                    st.session_state.self_care_tasks.append({
                        "task": sug, "category": cat,
                        "frequency": "Daily", "time": 10,
                        "priority": "Medium", "done": False,
                        "date_added": datetime.date.today().isoformat(),
                    })
                    st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    with col_plan:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("**📋 My Self-Care Plan**")
        if not st.session_state.self_care_tasks:
            st.markdown("""
            <div style='text-align:center; padding:40px; color:#a0aec0;'>
                <div style='font-size:3rem;'>🌱</div>
                <div style='margin-top:12px;'>Your planner is empty.<br>Add tasks on the left to get started!</div>
            </div>""", unsafe_allow_html=True)
        else:
            for i, task in enumerate(st.session_state.self_care_tasks):
                priority_color = {"High": "#ff6b6b", "Medium": "#ffd166", "Low": "#06d6a0"}[task["priority"]]
                done_style = "opacity:0.5; text-decoration:line-through;" if task["done"] else ""
                st.markdown(f"""
                <div style='background:#f7f9fc; border-radius:10px; padding:14px; margin-bottom:10px;
                            border-left:4px solid {priority_color}; {done_style}'>
                    <div style='display:flex; justify-content:space-between; align-items:center;'>
                        <b style='font-size:0.95rem;'>{task['task']}</b>
                        <span style='background:{priority_color}22; color:{priority_color};
                                    border-radius:999px; padding:2px 10px; font-size:0.75rem; font-weight:600;'>
                            {task['priority']}
                        </span>
                    </div>
                    <div style='font-size:0.8rem; color:#718096; margin-top:6px;'>
                        📂 {task['category']} &nbsp;|&nbsp; 🔁 {task['frequency']} &nbsp;|&nbsp; ⏱ {task['time']} min
                    </div>
                </div>""", unsafe_allow_html=True)

                col_done, col_del = st.columns([1, 1])
                with col_done:
                    label = "✅ Done" if not task["done"] else "↩️ Undo"
                    if st.button(label, key=f"done_{i}", use_container_width=True):
                        st.session_state.self_care_tasks[i]["done"] = not task["done"]
                        st.rerun()
                with col_del:
                    if st.button("🗑️ Remove", key=f"del_{i}", use_container_width=True):
                        st.session_state.self_care_tasks.pop(i)
                        st.rerun()

            # Progress
            done_count = sum(1 for t in st.session_state.self_care_tasks if t["done"])
            total_count = len(st.session_state.self_care_tasks)
            pct_done = (done_count / total_count * 100) if total_count else 0
            st.markdown(f"""
            <div style='margin-top:16px;'>
                <b style='font-size:0.88rem;'>Today's Progress: {done_count}/{total_count} tasks</b>
                <div style='background:#e2e8f0; border-radius:999px; height:12px; margin-top:6px; overflow:hidden;'>
                    <div style='width:{pct_done:.0f}%; height:100%;
                        background:linear-gradient(90deg, #2ec4b6, #5b4fcf); border-radius:999px;'></div>
                </div>
            </div>""", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# TAB: 👨‍👩‍👧 Family Support
# ─────────────────────────────────────────────────────────────────────────────
elif selected_tab == "👨‍👩‍👧 Family Support":
    st.markdown('<div class="section-title">👨‍👩‍👧 Family Mental Wellness Profiles</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="info-banner">
        Create wellness profiles for family members to track their mental health journey,
        identify support needs, and foster open conversations about wellbeing.
    </div>""", unsafe_allow_html=True)

    col_form, col_profiles = st.columns([1, 2])

    with col_form:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("**➕ Add Family Member**")
        fm_name = st.text_input("Name", placeholder="e.g. Mom, Dad, Riya…")
        fm_age = st.number_input("Age", 5, 100, 30)
        fm_relation = st.selectbox("Relationship", ["Parent", "Child", "Partner", "Sibling", "Grandparent", "Other"])
        fm_concerns = st.multiselect("Wellness Concerns", [
            "Stress", "Anxiety", "Sleep Issues", "Low Mood",
            "Social Withdrawal", "Burnout", "Grief", "Anger", "None identified",
        ])
        fm_notes = st.text_area("Support Notes", placeholder="Any specific needs, triggers, or support strategies…", height=90)
        fm_mood = st.select_slider("Current mood", options=["😔", "😟", "😐", "🙂", "😊"], value="😐")

        if st.button("Save Profile 💾", use_container_width=True):
            if fm_name.strip():
                st.session_state.family_profiles.append({
                    "name": fm_name, "age": fm_age, "relation": fm_relation,
                    "concerns": fm_concerns, "notes": fm_notes, "mood": fm_mood,
                    "date": datetime.date.today().isoformat(),
                })
                st.success(f"{fm_name}'s profile saved!")
            else:
                st.warning("Please enter a name.")
        st.markdown("</div>", unsafe_allow_html=True)

        # Family tips
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("**💙 Family Wellness Tips**")
        ftips = [
            "Hold weekly family check-ins — even 15 min matters.",
            "Normalise talking about feelings at home.",
            "Watch for signs of change in behaviour or mood.",
            "Avoid dismissing children's or elders' emotions.",
            "Model healthy coping — your family watches you.",
        ]
        for t in ftips:
            st.markdown(f"<div style='font-size:0.82rem; color:#4a5568; padding:6px 0; border-bottom:1px solid #f0f0f0;'>✦ {t}</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_profiles:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown(f"**👥 Family Profiles ({len(st.session_state.family_profiles)})**")
        if not st.session_state.family_profiles:
            st.markdown("""
            <div style='text-align:center; padding:50px; color:#a0aec0;'>
                <div style='font-size:3rem;'>👨‍👩‍👧</div>
                <div style='margin-top:12px;'>No profiles yet.<br>Add family members using the form.</div>
            </div>""", unsafe_allow_html=True)
        else:
            for i, p in enumerate(st.session_state.family_profiles):
                concern_tags = " ".join([f'<span class="pill">{c}</span>' for c in p["concerns"]]) if p["concerns"] else '<span class="pill">None identified</span>'
                st.markdown(f"""
                <div class="card" style="margin-bottom:12px; border:1px solid #e2e8f0;">
                    <div style='display:flex; justify-content:space-between; align-items:center;'>
                        <div>
                            <span style='font-size:1.6rem;'>{p['mood']}</span>
                            <b style='font-size:1rem; margin-left:8px;'>{p['name']}</b>
                            <span style='color:#718096; font-size:0.85rem;'> · {p['relation']} · Age {p['age']}</span>
                        </div>
                        <span style='color:#a0aec0; font-size:0.78rem;'>{p['date']}</span>
                    </div>
                    <div style='margin:10px 0 6px 0;'>{concern_tags}</div>
                    {'<div style="font-size:0.82rem; color:#718096; background:#f7f9fc; padding:8px 12px; border-radius:8px; margin-top:6px;">' + p["notes"] + '</div>' if p["notes"] else ''}
                </div>""", unsafe_allow_html=True)
                if st.button(f"🗑️ Remove {p['name']}", key=f"del_fam_{i}"):
                    st.session_state.family_profiles.pop(i)
                    st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# TAB: 📚 Awareness Library
# ─────────────────────────────────────────────────────────────────────────────
elif selected_tab == "📚 Awareness Library":
    st.markdown('<div class="section-title">📚 Mental Health Awareness Library</div>', unsafe_allow_html=True)

    # Awareness cards from AGENT_INSTRUCTIONS
    for title, content in AGENT_INSTRUCTIONS["awareness_topics"].items():
        st.markdown(f"""
        <div class="aware-card">
            <h4>📌 {title}</h4>
            <p>{content}</p>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("**🚦 Warning Signs to Watch For**")
        signs = [
            ("Persistent sadness > 2 weeks", "Possible depression"),
            ("Excessive, uncontrollable worry", "Possible anxiety disorder"),
            ("Sleep changes (too much/little)", "Mood or stress indicator"),
            ("Withdrawal from loved ones", "Depression or burnout signal"),
            ("Difficulty concentrating", "Anxiety, depression, or burnout"),
            ("Feeling worthless or hopeless", "Seek help immediately"),
            ("Thoughts of self-harm", "Crisis — contact helpline now"),
        ]
        for sign, note in signs:
            st.markdown(f"""
            <div style='display:flex; justify-content:space-between; padding:9px 0; border-bottom:1px solid #f0f4f8;'>
                <span style='font-size:0.87rem; color:#2d3748;'>⚠️ {sign}</span>
                <span style='font-size:0.78rem; color:#718096; font-style:italic;'>{note}</span>
            </div>""", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_r:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("**🌿 Evidence-Based Coping Strategies**")
        strategies = [
            ("🫁 Deep Breathing", "Activates the parasympathetic nervous system"),
            ("🏃 Regular Exercise", "Boosts serotonin and reduces cortisol"),
            ("😴 Sleep Hygiene", "Consistent schedule, dark/cool room, no screens"),
            ("🧘 Mindfulness Meditation", "Reduces rumination and anxiety"),
            ("📓 Expressive Writing", "Processes emotions and reduces stress"),
            ("🤝 Social Connection", "Counters isolation and builds resilience"),
            ("🍎 Nutrition Awareness", "Gut-brain axis: diet affects mood"),
            ("🎯 Behavioural Activation", "Small actions to counter depression inertia"),
        ]
        for name, desc in strategies:
            st.markdown(f"""
            <div style='padding:8px 0; border-bottom:1px solid #f0f4f8;'>
                <b style='font-size:0.88rem;'>{name}</b>
                <div style='font-size:0.8rem; color:#718096;'>{desc}</div>
            </div>""", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # Crisis resources
    st.markdown("<br>")
    st.markdown('<div class="crisis-banner" style="background:linear-gradient(135deg,#5b4fcf,#764ba2);">', unsafe_allow_html=True)
    st.markdown("**🆘 Mental Health Crisis Resources**", unsafe_allow_html=True)
    for region, resource in AGENT_INSTRUCTIONS["crisis_resources"].items():
        st.markdown(f"• **{region}:** {resource}")
    st.markdown("</div>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(f"""
<div style='text-align:center; color:#a0aec0; font-size:0.8rem; padding:10px 0 20px 0;'>
    {AGENT_INSTRUCTIONS['agent_name']} is an AI wellness educator and does <b>not</b> replace professional mental health care.<br>
    If you are in crisis, please contact a qualified professional or helpline immediately.<br><br>
    <span style='color:#cbd5e0;'>Built with 💙 using IBM Watsonx.ai · Granite-3-8b-Instruct · Streamlit</span>
</div>
""", unsafe_allow_html=True)
