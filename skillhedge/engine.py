"""
MindFlow Engine — Adaptive Mental Health Companion AI.
LangGraph + Gemini pipeline. Tracks mood, detects emotional drift,
adapts therapeutic recommendations in real-time.
"""

import json, os
from datetime import datetime, timezone
from pathlib import Path
from typing import TypedDict

from dotenv import load_dotenv
load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain.tools import tool
from langgraph.graph import StateGraph, END

DATA_DIR = Path(__file__).parent / "data"
MODEL = "gemini-2.5-flash"

# ─── JSON helpers ─────────────────────────────────────────────────────────────

def load_json(filename):
    p = DATA_DIR / filename
    if not p.exists():
        return [] if filename != "profile.json" else {}
    try:
        with open(p) as f:
            return json.load(f)
    except (json.JSONDecodeError, IOError):
        return [] if filename != "profile.json" else {}

def save_json(filename, data):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(DATA_DIR / filename, "w") as f:
        json.dump(data, f, indent=2, default=str)

def reset_all_data():
    save_json("interactions.json", [])
    save_json("profile.json", {
        "current_version": 0,
        "primary_concern": None,
        "mood_tags": [],
        "emotional_tone": "neutral",
        "stress_level": "low",
        "focus_area": None,
        "coping_style": "exploratory",
        "snapshots": []
    })
    save_json("drift_events.json", [])
    save_json("recommendations.json", [])

# ─── LLM helpers ─────────────────────────────────────────────────────────────

def get_llm(temperature=0.4):
    return ChatGoogleGenerativeAI(model=MODEL, temperature=temperature)

def llm_json_call(prompt: str, temperature=0.1) -> dict:
    try:
        llm = get_llm(temperature)
        resp = llm.invoke([HumanMessage(content=prompt)])
        text = resp.content.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1] if "\n" in text else text[3:]
            if text.endswith("```"):
                text = text[:-3]
            text = text.strip()
        # Find the actual JSON start
        for start_char in ["{", "["]:
            idx = text.find(start_char)
            if idx != -1:
                text = text[idx:]
                break
        return json.loads(text)
    except json.JSONDecodeError:
        return {}
    except Exception as e:
        return {"error": str(e)}

# ─── Tools ────────────────────────────────────────────────────────────────────

@tool
def fetch_interaction(interaction_id: str) -> str:
    """Retrieve the exact content of a past journal/conversation entry by its ID (e.g. 'turn_003').
    Use when a user references something they mentioned before."""
    interactions = load_json("interactions.json")
    for t in interactions:
        if t["interaction_id"] == interaction_id:
            return f"[RETRIEVED {interaction_id}]\n{t['raw_content']}"
    return f"[NOT FOUND: {interaction_id}]"

@tool
def read_user_profile() -> str:
    """Read the current emotional profile of the user — mood tags, stress level, primary concern, coping style."""
    return json.dumps(load_json("profile.json"), indent=2)

@tool
def read_recommendations() -> str:
    """Read the user's current active therapeutic recommendations and coping strategies."""
    recs = load_json("recommendations.json")
    active = [r for r in recs if r.get("status") == "ACTIVE"]
    return json.dumps(active, indent=2)

TOOLS = [fetch_interaction, read_user_profile, read_recommendations]

# ─── LangGraph State ─────────────────────────────────────────────────────────

class AgentState(TypedDict):
    user_message: str
    shadow_prompt: str
    naive_token_estimate: int
    shadow_token_estimate: int
    total_turns: int
    agent_response: str
    tool_calls_log: list
    refinement_log: list
    signals: dict
    turn_number: int
    current_profile: dict
    drift_detected: bool
    drift_score: float
    drift_explanation: str
    sentiment_history: list
    error: str

# ─── Node 1: Shadow Context Builder ──────────────────────────────────────────

def shadow_context_node(state: AgentState) -> AgentState:
    try:
        interactions = load_json("interactions.json")
        recent_count = 4
        older = interactions[:-recent_count] if len(interactions) > recent_count else []
        recent = interactions[-recent_count:] if interactions else []
        lines = []
        if older:
            lines.append("=== EARLIER ENTRIES (compressed summaries) ===")
            for t in older:
                lines.append(f"{t['speaker'].upper()}: {t['pointer_id']} [{t['summary_content']}]")
        if recent:
            lines.append("\n=== RECENT ENTRIES (full text) ===")
            for t in recent:
                lines.append(f"{t['speaker'].upper()}: {t['raw_content']}")
        shadow = "\n".join(lines)
        naive = sum(len(t["raw_content"].split()) for t in interactions)
        state["shadow_prompt"] = shadow
        state["naive_token_estimate"] = int(naive * 1.3)
        state["shadow_token_estimate"] = int(len(shadow.split()) * 1.3)
        state["total_turns"] = len(interactions) // 2
    except Exception as e:
        state["shadow_prompt"] = ""
        state["naive_token_estimate"] = 0
        state["shadow_token_estimate"] = 0
        state["total_turns"] = 0
        state["error"] = f"Shadow context error: {e}"
    return state

# ─── Node 2: Main Agent ──────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are MindFlow, a warm, empathetic, and adaptive mental health companion AI.
Your role is to support people experiencing stress, anxiety, burnout, or emotional overwhelm — including students and professionals.

Core principles:
- Always respond with empathy, warmth, and without judgment
- Validate the user's feelings before offering suggestions
- Do NOT diagnose. Always recommend professional therapy for serious concerns.
- Track emotional patterns over time to give personalized, context-aware support
- If a user references something they said before, use the fetch_interaction tool to recall it exactly
- Tailor your support: if someone is overwhelmed, suggest calming strategies. If they seem better, celebrate their progress.

Your toolkit includes:
- Breathing exercises and grounding techniques
- Sleep hygiene and rest strategies
- Journaling prompts
- Social reconnection nudges
- Mindfulness and meditation reminders
- Referrals to professional support when needed

Keep responses warm, concise (3–5 sentences), and human. Never be robotic.

User's emotional context:
{shadow_prompt}
"""

def agent_node(state: AgentState) -> AgentState:
    try:
        llm = get_llm(0.6)
        llm_tools = llm.bind_tools(TOOLS)
        system = SYSTEM_PROMPT.format(shadow_prompt=state.get("shadow_prompt", ""))
        messages = [SystemMessage(content=system), HumanMessage(content=state["user_message"])]
        tool_log = []
        for _ in range(5):
            resp = llm_tools.invoke(messages)
            messages.append(resp)
            if not resp.tool_calls:
                break
            for tc in resp.tool_calls:
                tool_log.append({"tool": tc["name"], "args": tc["args"]})
                result = None
                for t in TOOLS:
                    if t.name == tc["name"]:
                        result = t.invoke(tc["args"])
                        break
                messages.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))
        state["agent_response"] = resp.content if isinstance(resp.content, str) else str(resp.content)
        state["tool_calls_log"] = tool_log
        state["refinement_log"] = []
    except Exception as e:
        state["agent_response"] = "I'm having a moment of difficulty — please try again. I'm here for you. 💜"
        state["tool_calls_log"] = []
        state["refinement_log"] = []
        state["error"] = str(e)
    return state

# ─── Node 3: Empathy Refiner ─────────────────────────────────────────────────

def refiner_node(state: AgentState) -> AgentState:
    response = state["agent_response"]
    user_msg = state["user_message"]
    log = []
    try:
        for i in range(2):
            data = llm_json_call(f"""Rate this mental health companion response (1-10). Be strict.
User expressed: {user_msg}
Response: {response}
Criteria: empathetic, non-judgmental, actionable, warm tone, no diagnosis, safe.
Return JSON: {{"score": <1-10>, "critique": "<what to improve or empty string if good>"}}""")
            score = data.get("score", 8)
            critique = data.get("critique", "")
            log.append({"iteration": i + 1, "score": score, "response": response, "critique": critique})
            if score >= 7:
                break
            llm = get_llm(0.5)
            improved = llm.invoke([HumanMessage(
                content=f"Improve this mental health companion response. Make it warmer, more empathetic, and safer.\nResponse: {response}\nCritique: {critique}\nUser said: {user_msg}\nWrite improved response only."
            )])
            response = improved.content
    except Exception as e:
        log.append({"iteration": 0, "score": 0, "response": response, "critique": f"Refiner error: {e}"})
    state["agent_response"] = response
    state["refinement_log"] = log
    return state

# ─── Node 4: Emotional Signal Extractor ──────────────────────────────────────

def signal_extractor_node(state: AgentState) -> AgentState:
    try:
        data = llm_json_call(f"""Extract emotional signals from this mental health conversation turn. Return JSON only.
USER: {state["user_message"]}
COMPANION: {state["agent_response"]}
Return:
{{"summary":"<one sentence capturing emotional state>",
"mood_tags":["anxious","stressed","hopeful","exhausted","overwhelmed","calm","sad","lonely","grateful"],
"primary_concern":"<main issue: work_stress|academic_pressure|anxiety|loneliness|burnout|relationship|sleep|general>",
"emotional_tone":"anxious|sad|angry|hopeful|calm|overwhelmed|neutral|grateful|lonely",
"stress_level":"low|medium|high|critical",
"focus_area":"calming_techniques|sleep|social_reconnect|productivity_balance|therapy_referral|mindfulness|journaling|general",
"coping_style":"avoidant|proactive|exploratory|overwhelmed",
"sentiment":"positive|neutral|negative",
"risk_flag":false}}""")
        if not data or "error" in data:
            data = {"summary": state["user_message"][:60], "mood_tags": [],
                    "primary_concern": "general", "emotional_tone": "neutral",
                    "stress_level": "low", "focus_area": "general",
                    "coping_style": "exploratory", "sentiment": "neutral", "risk_flag": False}
    except Exception:
        data = {"summary": state["user_message"][:60], "mood_tags": [],
                "primary_concern": "general", "emotional_tone": "neutral",
                "stress_level": "low", "focus_area": "general",
                "coping_style": "exploratory", "sentiment": "neutral", "risk_flag": False}

    interactions = load_json("interactions.json")
    turn_number = len(interactions) // 2 + 1
    now = datetime.now(timezone.utc).isoformat()
    uid = f"turn_{len(interactions)+1:03d}"
    interactions.append({
        "interaction_id": uid, "sequence_number": len(interactions)+1,
        "timestamp": now, "speaker": "user",
        "raw_content": state["user_message"],
        "summary_content": f"User: {data.get('summary','')}",
        "pointer_id": f"<REF:{uid}>",
        "mood_tags": data.get("mood_tags", []),
        "emotional_tone": data.get("emotional_tone", "neutral"),
        "stress_level": data.get("stress_level", "low"),
        "sentiment": data.get("sentiment", "neutral"),
        "risk_flag": data.get("risk_flag", False)
    })
    aid = f"turn_{len(interactions)+1:03d}"
    interactions.append({
        "interaction_id": aid, "sequence_number": len(interactions)+1,
        "timestamp": now, "speaker": "companion",
        "raw_content": state["agent_response"],
        "summary_content": f"Companion: {data.get('summary','')}",
        "pointer_id": f"<REF:{aid}>",
        "mood_tags": [], "emotional_tone": "supportive",
        "stress_level": "low", "sentiment": "positive", "risk_flag": False
    })
    save_json("interactions.json", interactions)
    state["signals"] = data
    state["turn_number"] = turn_number
    return state

# ─── Node 5: Emotional Profile Updater ───────────────────────────────────────

def profile_updater_node(state: AgentState) -> AgentState:
    signals = state["signals"]
    profile = load_json("profile.json")
    changed = False

    if signals.get("primary_concern") and signals["primary_concern"] != profile.get("primary_concern"):
        profile["primary_concern"] = signals["primary_concern"]
        changed = True

    existing_tags = set(profile.get("mood_tags", []))
    new_tags = set(signals.get("mood_tags", []))
    merged = list(existing_tags | new_tags)
    if set(merged) != existing_tags:
        profile["mood_tags"] = merged[:15]  # cap at 15
        changed = True

    for field in ["emotional_tone", "stress_level", "focus_area", "coping_style"]:
        if signals.get(field) and signals[field] != profile.get(field):
            profile[field] = signals[field]
            changed = True

    if changed:
        profile["current_version"] = profile.get("current_version", 0) + 1

    turn = state.get("turn_number", 0)
    if turn % 3 == 0 or turn == 1:
        snapshots = profile.get("snapshots", [])
        snap = {
            "version": profile.get("current_version", 0), "at_turn": turn,
            "primary_concern": profile.get("primary_concern"),
            "emotional_tone": profile.get("emotional_tone"),
            "stress_level": profile.get("stress_level"),
            "focus_area": profile.get("focus_area"),
            "mood_tags": profile.get("mood_tags", [])
        }
        if not snapshots or snapshots[-1].get("at_turn") != turn:
            snapshots.append(snap)
        profile["snapshots"] = snapshots

    interactions = load_json("interactions.json")
    sentiments = [i.get("sentiment", "neutral") for i in interactions if i["speaker"] == "user"]
    state["sentiment_history"] = sentiments[-20:]
    save_json("profile.json", profile)
    state["current_profile"] = profile
    return state

# ─── Node 6: Emotional Drift Detector ────────────────────────────────────────

def jaccard(a, b):
    sa, sb = set(a), set(b)
    union = sa | sb
    if not union:
        return 0.0
    return 1.0 - len(sa & sb) / len(union)

STRESS_LEVELS = {"low": 0, "medium": 1, "high": 2, "critical": 3}
TONE_NEGATIVE = {"anxious", "sad", "angry", "overwhelmed", "lonely"}

def drift_detector_node(state: AgentState) -> AgentState:
    profile = state["current_profile"]
    snapshots = profile.get("snapshots", [])
    state["drift_detected"] = False
    state["drift_score"] = 0.0
    state["drift_explanation"] = ""

    if len(snapshots) < 2:
        return state

    old = snapshots[0]
    for s in snapshots:
        if s["at_turn"] <= max(1, state.get("turn_number", 0) - 4):
            old = s

    # Concern drift
    concern_d = 1.0 if old.get("primary_concern") and old["primary_concern"] != profile.get("primary_concern") else 0.0

    # Stress escalation
    old_stress = STRESS_LEVELS.get(old.get("stress_level", "low"), 0)
    new_stress = STRESS_LEVELS.get(profile.get("stress_level", "low"), 0)
    stress_d = min(1.0, abs(new_stress - old_stress) / 3.0)

    # Tone drift toward negative
    old_neg = 1.0 if old.get("emotional_tone") in TONE_NEGATIVE else 0.0
    new_neg = 1.0 if profile.get("emotional_tone") in TONE_NEGATIVE else 0.0
    tone_d = abs(new_neg - old_neg)

    # Mood tag divergence
    mood_d = jaccard(old.get("mood_tags", []), profile.get("mood_tags", []))

    drift_score = 0.35*stress_d + 0.30*tone_d + 0.20*concern_d + 0.15*mood_d
    state["drift_score"] = round(drift_score, 3)

    if drift_score > 0.40:
        state["drift_detected"] = True
        try:
            llm = get_llm(0.4)
            expl = llm.invoke([HumanMessage(content=f"""In 2-3 warm, empathetic sentences, explain this emotional pattern shift for a mental health companion.
BEFORE: Concern={old.get('primary_concern')}, Tone={old.get('emotional_tone')}, Stress={old.get('stress_level')}, Moods={old.get('mood_tags',[])}
NOW: Concern={profile.get('primary_concern')}, Tone={profile.get('emotional_tone')}, Stress={profile.get('stress_level')}, Moods={profile.get('mood_tags',[])}
Start with "Your emotional patterns have shifted..." Be compassionate and specific. Do not diagnose.""")])
            state["drift_explanation"] = expl.content
        except Exception:
            state["drift_explanation"] = f"Your emotional patterns seem to be shifting. Let's talk about how you've been feeling lately."

        events = load_json("drift_events.json")
        drift_type = "STRESS_ESCALATION" if stress_d > 0.5 else "MOOD_SHIFT" if tone_d > 0.5 else "PATTERN_CHANGE"
        events.append({
            "drift_id": f"drift_{len(events)+1:03d}",
            "detected_at_turn": state.get("turn_number", 0),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "drift_type": drift_type,
            "drift_score": drift_score,
            "from_state": {k: old.get(k) for k in ["primary_concern","emotional_tone","stress_level","mood_tags"]},
            "to_state": {k: profile.get(k) for k in ["primary_concern","emotional_tone","stress_level","mood_tags"]},
            "explanation": state["drift_explanation"]
        })
        save_json("drift_events.json", events)
    return state

# ─── Node 7: Drift Handler ────────────────────────────────────────────────────

def drift_handler_node(state: AgentState) -> AgentState:
    profile = state["current_profile"]
    recs = load_json("recommendations.json")
    stress = profile.get("stress_level", "low")
    tone = profile.get("emotional_tone", "neutral")

    for r in recs:
        if r.get("status") == "ACTIVE":
            r["status"] = "UPDATED"
            r["updated_at_turn"] = state.get("turn_number", 0)
            r["reason"] = f"Emotional patterns shifted — new support strategies generated."

    try:
        new_recs_raw = llm_json_call(f"""Generate 3 compassionate, evidence-based mental health support recommendations for this person.
Primary concern: {profile.get('primary_concern')}
Emotional tone: {tone}
Stress level: {stress}
Mood tags: {profile.get('mood_tags',[])}
Focus area: {profile.get('focus_area')}

Return JSON array:
[{{"content":"specific recommendation","type":"breathing|sleep|journaling|social|mindfulness|therapy|exercise|general","confidence":0.85,"urgency":"low|medium|high"}}]""")
        if isinstance(new_recs_raw, list):
            for i, r in enumerate(new_recs_raw):
                recs.append({
                    "rec_id": f"rec_{len(recs)+i+1:03d}",
                    "created_turn": state.get("turn_number", 0),
                    "content": r.get("content", ""),
                    "type": r.get("type", "general"),
                    "status": "ACTIVE",
                    "confidence": r.get("confidence", 0.8),
                    "urgency": r.get("urgency", "medium")
                })
    except Exception:
        pass
    save_json("recommendations.json", recs)

    if state.get("drift_explanation"):
        state["agent_response"] = (
            f"💜 **I've noticed a shift in your emotional patterns**\n\n"
            f"{state['drift_explanation']}\n\n---\n\n"
            f"{state['agent_response']}"
        )
    return state

# ─── Standalone Feature Engines ───────────────────────────────────────────────

def analyze_mood_journal(journal_text: str, context: str = "") -> dict:
    """Analyze a journal entry for mood, themes, and support recommendations."""
    prompt = f"""Analyze this journal entry as a compassionate mental health companion. Do not diagnose.
Journal entry: {journal_text}
Context: {context or 'No additional context'}
Return JSON:
{{"overall_mood": "one word",
"emotional_themes": ["theme1","theme2"],
"stress_indicators": ["indicator1"],
"positive_signals": ["signal1"],
"key_insight": "one compassionate observation about what this person is experiencing",
"journal_prompts": ["follow-up prompt 1 to help them explore deeper","prompt 2"],
"suggested_techniques": [{{"technique":"name","description":"brief how-to","duration":"5 min","type":"breathing|mindfulness|journaling|exercise"}}],
"professional_referral_suggested": false,
"referral_reason": ""}}"""
    return llm_json_call(prompt, temperature=0.3)

def generate_coping_plan(concern: str, stress_level: str, available_time: str) -> dict:
    """Generate a personalized daily coping plan."""
    prompt = f"""Create a compassionate, realistic daily coping plan for someone with these needs.
Primary concern: {concern}
Stress level: {stress_level}
Available time per day: {available_time}
Return JSON:
{{"plan_summary": "2-3 sentence overview",
"morning_routine": [{{"activity":"name","duration":"5 min","why":"brief reason"}}],
"midday_check_in": [{{"activity":"name","duration":"5 min","why":"brief reason"}}],
"evening_wind_down": [{{"activity":"name","duration":"10 min","why":"brief reason"}}],
"weekly_goals": ["goal1","goal2"],
"affirmations": ["affirmation1","affirmation2","affirmation3"],
"warning_signs": ["sign to watch for that means you need more support"]}}"""
    return llm_json_call(prompt, temperature=0.4)

def run_breathing_exercise(technique: str = "box_breathing") -> dict:
    """Get a guided breathing exercise."""
    techniques = {
        "box_breathing": "Box Breathing (4-4-4-4)",
        "478": "4-7-8 Breathing",
        "belly": "Belly / Diaphragmatic Breathing",
        "coherent": "Coherent Breathing (5-5)"
    }
    name = techniques.get(technique, technique)
    prompt = f"""Explain the {name} technique for stress relief in a calm, guided way.
Return JSON:
{{"name":"{name}",
"description":"what it does and why it works (2 sentences)",
"steps": ["Step 1: ...", "Step 2: ...", "Step 3: ...", "Step 4: ..."],
"duration": "5-10 minutes",
"best_for": "when to use this technique",
"science": "brief evidence-based explanation (1 sentence)"}}"""
    return llm_json_call(prompt, temperature=0.2)

# ─── Build Graph ──────────────────────────────────────────────────────────────

def drift_router(state: AgentState) -> str:
    return "drift_handler" if state.get("drift_detected") else END

def build_graph():
    g = StateGraph(AgentState)
    g.add_node("shadow_context", shadow_context_node)
    g.add_node("agent", agent_node)
    g.add_node("refiner", refiner_node)
    g.add_node("signal_extractor", signal_extractor_node)
    g.add_node("profile_updater", profile_updater_node)
    g.add_node("drift_detector", drift_detector_node)
    g.add_node("drift_handler", drift_handler_node)
    g.set_entry_point("shadow_context")
    g.add_edge("shadow_context", "agent")
    g.add_edge("agent", "refiner")
    g.add_edge("refiner", "signal_extractor")
    g.add_edge("signal_extractor", "profile_updater")
    g.add_edge("profile_updater", "drift_detector")
    g.add_conditional_edges("drift_detector", drift_router)
    g.add_edge("drift_handler", END)
    return g.compile()

agent_graph = build_graph()
