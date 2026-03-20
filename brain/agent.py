"""Agentic companion system with tool calling for elderly care.

Architecture — three-tier pipeline, no LLM in the tool-calling loop:

  Tier 1: PII redaction via GLiNER (edge, on-device)
  Tier 2: Deterministic tool execution (this module) — keyword classifier
          decides which tools to run based on 5 priority-ordered categories:
            P1 health_concern  → HR + meds + RAG history + risk + alert
            P2 emotional_distress → meds + RAG history
            P3 medication_related → meds only
            P4 general_positive   → no tools
            P5 general_neutral    → no tools
          Higher priority always wins on keyword overlap.
  Tier 3: Response generation via Nemotron Nano (single LLM call)

Tool results feed the caregiver dashboard (alerts, historical context)
but are NEVER shown to the patient. The patient only sees the Tier 3
response, which is warm and empathetic with no medical data.
"""

import json
import time
import threading
from datetime import datetime
from openai import OpenAI
from brain.config import NVIDIA_NIM_API_KEY, NVIDIA_NIM_BASE_URL
from brain.companion import COMPANION_MODEL
from brain.redact import redact as redact_pii

_client = OpenAI(base_url=NVIDIA_NIM_BASE_URL, api_key=NVIDIA_NIM_API_KEY)

# --- Callbacks set by dashboard.py ---
# These functions provide real-time data to the agent tools
get_hr_state = None      # () -> dict with hr_now, baseline, status
get_hr_history = None    # () -> list of (ts, hr, baseline, status)
get_medication_status = None  # () -> list of today's medication entries
get_conversation_log = None   # () -> list of recent conversation entries
get_sentiment_trend = None    # () -> list of recent sentiments

# In-memory agent reasoning log: list of dicts with tool chain info
agent_reasoning_log = []

# In-memory history insights from RAG (populated by background threads)
history_insights: list[dict] = []


def _execute_tool(name: str, arguments: dict) -> str:
    """Execute a tool by name and return the result as a string."""
    if name == "check_heart_rate":
        return _tool_check_heart_rate()
    elif name == "check_medication_status":
        return _tool_check_medication_status()
    elif name == "send_caregiver_alert":
        return _tool_send_caregiver_alert(arguments)
    elif name == "lookup_local_services":
        return _tool_lookup_local_services(arguments)
    elif name == "generate_risk_assessment":
        return _tool_generate_risk_assessment()
    else:
        return json.dumps({"error": f"Unknown tool: {name}"})


def _tool_check_heart_rate() -> str:
    """Tool: check current HR, zone, and trend."""
    if not get_hr_state:
        return json.dumps({"error": "HR monitoring not available"})

    hr = get_hr_state()
    history = get_hr_history() if get_hr_history else []

    # Compute recent trend from last 60 seconds
    now_ms = int(time.time() * 1000)
    recent = [r for r in history if r[0] >= now_ms - 60000]
    if len(recent) >= 2:
        trend_hr = [r[1] for r in recent]
        trend = "rising" if trend_hr[-1] > trend_hr[0] + 5 else (
            "falling" if trend_hr[-1] < trend_hr[0] - 5 else "stable"
        )
        avg_recent = round(sum(trend_hr) / len(trend_hr))
    else:
        trend = "stable"
        avg_recent = hr["hr_now"]

    zone_labels = {"green": "Normal", "yellow": "Elevated", "red": "Critical"}
    result = {
        "hr_now": hr["hr_now"],
        "baseline": hr["baseline"],
        "zone": zone_labels.get(hr["status"], hr["status"]),
        "zone_color": hr["status"],
        "trend": trend,
        "avg_60s": avg_recent,
        "delta_from_baseline": hr["hr_now"] - hr["baseline"],
    }
    return json.dumps(result)


def _tool_check_medication_status() -> str:
    """Tool: check today's medication compliance."""
    if not get_medication_status:
        return json.dumps({"error": "Medication tracking not available"})

    status = get_medication_status()
    summary = {
        "medications": status,
        "confirmed_count": sum(1 for m in status if m["status"] == "confirmed"),
        "missed_count": sum(1 for m in status if m["status"] == "missed"),
        "pending_count": sum(1 for m in status if m["status"] == "pending"),
    }
    return json.dumps(summary)


def _tool_send_caregiver_alert(args: dict) -> str:
    """Tool: send alert to caregiver dashboard."""
    from brain.notify import send_notification

    severity = args.get("severity", "info")
    message = args.get("message", "Alert from companion agent")
    action = args.get("action")

    nid = send_notification(message, severity=severity)

    return json.dumps({
        "status": "sent",
        "notification_id": nid,
        "severity": severity,
    })


def _tool_lookup_local_services(args: dict) -> str:
    """Tool: look up local senior services (placeholder for dataset integration)."""
    need = args.get("need", "general").lower()

    # Placeholder data for hackathon demo
    services_db = {
        "transportation": [
            {"name": "Senior Ride Service", "phone": "555-0101", "hours": "7am-7pm"},
            {"name": "Medical Transport Co.", "phone": "555-0102", "hours": "24/7"},
        ],
        "meals": [
            {"name": "Meals on Wheels", "phone": "555-0201", "hours": "Mon-Fri 10am-2pm"},
            {"name": "Community Kitchen", "phone": "555-0202", "hours": "Daily 11am-1pm"},
        ],
        "social": [
            {"name": "Senior Center Activities", "phone": "555-0301", "hours": "Mon-Sat 9am-5pm"},
            {"name": "Companion Volunteer Program", "phone": "555-0302", "hours": "By appointment"},
        ],
        "medical": [
            {"name": "Home Health Nurse", "phone": "555-0401", "hours": "Mon-Fri 8am-6pm"},
            {"name": "Telehealth Senior Line", "phone": "555-0402", "hours": "24/7"},
        ],
        "emergency": [
            {"name": "Emergency Services", "phone": "911", "hours": "24/7"},
            {"name": "Poison Control", "phone": "1-800-222-1222", "hours": "24/7"},
        ],
    }

    # Match the need to a category
    matched = None
    for category, services in services_db.items():
        if category in need or need in category:
            matched = services
            break

    if not matched:
        matched = [{"name": "Senior Help Line", "phone": "555-0001", "hours": "24/7"}]

    return json.dumps({"need": need, "services": matched})


def _tool_generate_risk_assessment() -> str:
    """Tool: rule-based risk assessment from HR + meds + sentiment data.

    No LLM call needed — deterministic rules on actual data.
    """
    hr_data = json.loads(_tool_check_heart_rate())
    med_data = json.loads(_tool_check_medication_status())
    sentiments = get_sentiment_trend() if get_sentiment_trend else []

    risk = "low"
    factors = []

    # HR-based risk
    zone = hr_data.get("zone", "green")
    hr_now = hr_data.get("hr_now", 72)
    baseline = hr_data.get("baseline", 72)
    if zone == "red":
        risk = "critical"
        factors.append(f"Heart rate critical: {hr_now} bpm (baseline {baseline})")
    elif zone == "yellow":
        risk = "moderate"
        factors.append(f"Heart rate elevated: {hr_now} bpm (baseline {baseline})")

    # Medication-based risk
    missed = med_data.get("missed_count", 0)
    if missed >= 2:
        if risk == "low":
            risk = "moderate"
        factors.append(f"{missed} medications missed today")
    elif missed == 1:
        factors.append(f"{missed} medication missed today")

    # Sentiment-based risk
    neg_count = sum(1 for s in sentiments[-5:] if s == "negative")
    if neg_count >= 3:
        if risk == "low":
            risk = "moderate"
        factors.append(f"Persistent negative mood ({neg_count} of last {len(sentiments[-5:])} conversations)")
    elif neg_count >= 1:
        factors.append(f"Negative sentiment in recent conversation")

    # Recommended action based on risk level
    actions = {
        "low": "Continue monitoring. No immediate action needed.",
        "moderate": "Check in with patient. Contact doctor within 24 hours if symptoms persist.",
        "high": "Contact doctor promptly. Monitor closely for worsening symptoms.",
        "critical": "Seek immediate medical attention. Contact emergency services if symptoms are acute.",
    }

    assessment = {
        "risk_level": risk,
        "contributing_factors": factors or ["No significant concerns identified"],
        "recommended_action": actions[risk],
    }
    print(f"[agent] Risk assessment (rule-based): {risk} | factors: {factors}")
    return json.dumps(assessment)


def _query_patient_history_tool(query: str, risk_level: str,
                                tool_calls: list, chain_parts: list) -> dict | None:
    """Tool: query 30-day patient history via RAG (FAISS vector search).

    Runs inline (FAISS lookup is instant once index is built).
    Stores caregiver insight in a background thread to avoid blocking.
    Appends to tool_calls and chain_parts for the reasoning trace.
    """
    try:
        from brain.rag import query_patient_history, format_chunks_for_caregiver

        result = query_patient_history(query)
        chunks = result["chunks"]
        num_chunks = len(chunks)

        if not chunks:
            tool_calls.append({
                "name": "query_patient_history",
                "arguments": {"query": query[:80]},
                "result": json.dumps({"matches": 0}),
            })
            chain_parts.append("called query_patient_history() → no matching records")
            print("[tier2] RAG: no matches")
            return None

        # Format for trace display — summarize what was found
        formatted = format_chunks_for_caregiver(chunks)
        sources = list(dict.fromkeys(
            _format_source(c["source_file"]) for c in chunks
        ))
        dates_str = ", ".join(sources[:5])
        summary_parts = []
        for entry in formatted[:3]:
            # Truncate each entry summary for the trace
            s = entry["summary"]
            if len(s) > 120:
                s = s[:117].rsplit(" ", 1)[0] + "..."
            summary_parts.append(f"{entry['date']}: {s}")
        trace_summary = " | ".join(summary_parts)

        rag_result = json.dumps({
            "matches": num_chunks,
            "dates": dates_str,
            "summary": trace_summary,
        })
        tool_calls.append({
            "name": "query_patient_history",
            "arguments": {"query": query[:80]},
            "result": rag_result,
        })
        chain_parts.append(
            f"called query_patient_history() → {num_chunks} matching records ({dates_str})"
        )
        print(f"[tier2] RAG: {num_chunks} matches from {dates_str}")

        # Store caregiver insight in background (no latency impact)
        def _store_insight():
            if formatted:
                history_insights.append({
                    "timestamp": datetime.now().isoformat(),
                    "trigger": query[:100],
                    "entries": formatted,
                    "sources": sources,
                    "risk_level": risk_level,
                })
        threading.Thread(target=_store_insight, daemon=True).start()

        return {"matches": num_chunks, "sources": sources}

    except Exception as e:
        print(f"[tier2] RAG query failed: {e}")
        tool_calls.append({
            "name": "query_patient_history",
            "arguments": {"query": query[:80]},
            "result": json.dumps({"error": str(e)}),
        })
        chain_parts.append(f"called query_patient_history() → error: {e}")
        return None


def generate_response(user_msg: str, tier2_context: dict, history: list | None = None) -> str:
    """Tier 3: Generate a warm response via a single Nano call.

    No tools, no iterations. One call, max_tokens=150.

    Args:
        user_msg: The user's message (redacted).
        tier2_context: Result from run_deterministic_tools().
        history: Conversation history for context.

    Returns:
        The response text string.
    """
    import re

    # Build prompt — force the model to respond to what the user ACTUALLY said
    if tier2_context.get("tool_calls"):
        prompt = (
            f"The elderly person said: \"{user_msg}\"\n\n"
            "They are not feeling well. Respond to EXACTLY what they described. "
            "Acknowledge their specific symptom or concern by name. "
            "Give ONE practical suggestion (sit down, drink water, rest, breathe). "
            "2 sentences maximum. Be warm and specific, not generic."
        )
    else:
        prompt = (
            f"The elderly person said: \"{user_msg}\"\n\n"
            "Respond to exactly what they said. 2 sentences maximum. Be warm and specific."
        )

    system = (
        "You are a caring virtual companion for an elderly person. "
        "Rules: Respond to EXACTLY what the person said — acknowledge their specific words. "
        "Give practical comfort. 2 sentences max. "
        "NEVER mention medical data, numbers, tools, systems, assessments, caregivers, or alerts. "
        "NEVER ask how they feel. NEVER be generic or vague. "
        "You cannot physically do anything. "
        "NEVER offer to bring water, food, or physically help. "
        "Suggest the user do things: 'Maybe try having some water' not 'I'll bring you water.' "
        "If the input contains bracketed placeholders like [ADDRESS], [PERSON], [SOCIAL_SECURITY_NUMBER], "
        "completely ignore them. Do not acknowledge them, reference them, or comment on missing information. "
        "Treat the message as if those placeholders don't exist and respond only to the actual content. "
        "NEVER repeat any location, address, city, state, name, or personal detail the user mentions."
    )

    messages = [{"role": "system", "content": system}]
    if history:
        messages.extend(history[-6:])  # Last 3 exchanges for context
    messages.append({"role": "user", "content": prompt})

    t0 = time.perf_counter()
    try:
        response = _client.chat.completions.create(
            model=COMPANION_MODEL,
            messages=messages,
            max_tokens=150,
            timeout=15,
        )
        text = response.choices[0].message.content.strip().strip("\"'")
        elapsed = time.perf_counter() - t0
        print(f"[model] nano | call: response | time: {elapsed:.1f}s | status: ok")

        # Minimal cleanup — strip leaked tags/artifacts
        text = re.sub(r"\[/?[A-Z][A-Z_ ,/:]*\]", "", text)
        text = re.sub(r"#+", "", text)
        text = re.sub(r"  +", " ", text).strip()

        if len(text) < 10:
            text = "I hear you, and I'm here. Can you tell me a bit more?"

        return text

    except Exception as e:
        elapsed = time.perf_counter() - t0
        print(f"[model] nano | call: response | time: {elapsed:.1f}s | status: FAILED | error: {e}")
        return "I hear you, and I'm here. Can you tell me a bit more?"


def _build_alert_message(safe_text: str, risk_level: str, risk_data: dict,
                         hr_summary: str | None, med_summary: str | None,
                         rag_sources: list | None) -> str:
    """Build an enriched alert message from all tool findings."""
    parts = []

    # What the patient said
    parts.append(f"Patient reported: \"{safe_text[:100]}\"")

    # HR finding
    if hr_summary:
        parts.append(f"HR: {hr_summary}")

    # Medication finding
    if med_summary:
        parts.append(f"Meds: {med_summary}")

    # Historical context from RAG
    if rag_sources:
        dates = ", ".join(rag_sources[:4])
        parts.append(f"Similar patterns on {dates}")

    # Risk level and action
    action = risk_data.get("recommended_action", "")
    parts.append(f"Risk: {risk_level}")
    if action:
        parts.append(action)

    return ". ".join(parts) + "."


def _summarize_tool_result(fn_name: str, result: str) -> str:
    """Create a human-readable summary of a tool result for the reasoning chain."""
    try:
        data = json.loads(result)
    except json.JSONDecodeError:
        return result[:50]

    if fn_name == "check_heart_rate":
        zone = data.get("zone", "unknown")
        hr = data.get("hr_now", "?")
        return f"HR {hr} bpm ({zone})"
    elif fn_name == "check_medication_status":
        confirmed = data.get("confirmed_count", 0)
        missed = data.get("missed_count", 0)
        pending = data.get("pending_count", 0)
        parts = []
        if missed:
            parts.append(f"{missed} missed")
        if confirmed:
            parts.append(f"{confirmed} taken")
        if pending:
            parts.append(f"{pending} pending")
        return ", ".join(parts) if parts else "no medication data"
    elif fn_name == "send_caregiver_alert":
        sev = data.get("severity", "info")
        return f"alert sent ({sev})"
    elif fn_name == "lookup_local_services":
        services = data.get("services", [])
        return f"{len(services)} services found"
    elif fn_name == "generate_risk_assessment":
        risk = data.get("risk_level", "unknown")
        return f"{risk} risk"
    else:
        return str(data)[:50]


def run_deterministic_tools(user_msg: str, classification: str) -> dict:
    """Tier 2: Deterministic tool execution based on message classification.

    No LLM in the loop. The keyword classifier (classify_message() in
    companion.py) determines which tools to run via CLASSIFICATION_TOOLS.
    Tool sets are nested: health_concern is a superset of emotional_distress,
    which is a superset of medication_related, so higher-priority matches
    always run all relevant tools.

    Args:
        user_msg: The user's message (must be PII-redacted before calling)
        classification: Result from classify_message() — determines tool set

    Returns:
        dict with:
            hr_summary: str or None — human-readable HR status
            med_summary: str or None — human-readable medication status
            risk_level: str or None — "low"/"moderate"/"high"/"critical"
            alert_sent: bool — whether a caregiver alert was fired
            tool_calls: list of {name, arguments, result} for trace
            reasoning_chain: str — human-readable chain for display
    """
    from brain.companion import CLASSIFICATION_TOOLS
    tools_to_run = CLASSIFICATION_TOOLS.get(classification, set())

    if not tools_to_run:
        print(f"[tier2] Classification '{classification}' — no tools needed")
        return {
            "hr_summary": None,
            "med_summary": None,
            "risk_level": None,
            "alert_sent": False,
            "tool_calls": [],
            "reasoning_chain": f"No tools needed ({classification})",
        }

    print(f"[tier2] Classification '{classification}' — running: {', '.join(sorted(tools_to_run))}")
    tool_calls = []
    chain_parts = []
    hr_summary = None
    med_summary = None
    risk_level = None
    risk_data = {}

    # 1. Check heart rate (health_concern only)
    if "check_hr" in tools_to_run:
        hr_result = _tool_check_heart_rate()
        hr_data = json.loads(hr_result)
        hr_summary = _summarize_tool_result("check_heart_rate", hr_result)
        tool_calls.append({"name": "check_heart_rate", "arguments": {}, "result": hr_result})
        chain_parts.append(f"called check_heart_rate() → {hr_summary}")
        print(f"[tier2] HR: {hr_summary}")

    # 2. Check medication status
    if "check_meds" in tools_to_run:
        med_result = _tool_check_medication_status()
        med_data = json.loads(med_result)
        med_summary = _summarize_tool_result("check_medication_status", med_result)
        tool_calls.append({"name": "check_medication_status", "arguments": {}, "result": med_result})
        chain_parts.append(f"called check_medication_status() → {med_summary}")
        print(f"[tier2] Meds: {med_summary}")

    # 3. Rule-based risk assessment (health_concern only)
    if "risk_assessment" in tools_to_run:
        risk_result = _tool_generate_risk_assessment()
        risk_data = json.loads(risk_result)
        risk_level = risk_data.get("risk_level", "low")
        risk_summary = _summarize_tool_result("generate_risk_assessment", risk_result)
        tool_calls.append({"name": "generate_risk_assessment", "arguments": {}, "result": risk_result})
        chain_parts.append(f"called generate_risk_assessment() → {risk_summary}")
        print(f"[tier2] Risk: {risk_level}")

    # 4. Defense-in-depth: always redact before including in alerts/logs.
    safe_text = redact_pii(user_msg)["redacted"]

    # 5. RAG: query patient history for longitudinal context
    #    Run BEFORE alert so we can include history findings in the alert.
    rag_sources = None
    if "query_history" in tools_to_run:
        rag_result = _query_patient_history_tool(safe_text, risk_level or "low",
                                                 tool_calls, chain_parts)
        if rag_result:
            rag_sources = rag_result.get("sources")

    # 6. Auto-alert if risk >= moderate (health_concern only)
    #    Enriched with actual tool findings so caregiver knows WHY.
    alert_sent = False
    if "alert" in tools_to_run and risk_level in ("moderate", "high", "critical"):
        severity = "critical" if risk_level == "critical" else "warning"
        alert_msg = _build_alert_message(
            safe_text, risk_level, risk_data,
            hr_summary, med_summary, rag_sources,
        )
        alert_result = _tool_send_caregiver_alert({
            "severity": severity,
            "message": alert_msg,
        })
        tool_calls.append({"name": "send_caregiver_alert", "arguments": {"severity": severity}, "result": alert_result})
        chain_parts.append(f"called send_caregiver_alert() → alert sent ({severity})")
        alert_sent = True
        print(f"[tier2] Alert sent: {severity}")

    reasoning_chain = " → ".join(chain_parts)

    # Log to agent reasoning panel
    agent_reasoning_log.append({
        "timestamp": datetime.now().isoformat(),
        "trigger": safe_text[:100],
        "tool_chain": chain_parts,
        "chain_text": reasoning_chain,
        "tool_calls": tool_calls,
        "risk_assessment": risk_data,
    })

    return {
        "hr_summary": hr_summary,
        "med_summary": med_summary,
        "risk_level": risk_level,
        "alert_sent": alert_sent,
        "tool_calls": tool_calls,
        "reasoning_chain": reasoning_chain,
    }


def run_clinical_assessment(hr_data: dict, trigger: str = "HR anomaly") -> dict:
    """Run an automatic clinical risk assessment triggered by HR events.

    Called when yellow/red HR events occur. Gathers all context and produces
    a structured risk assessment, then auto-posts as caregiver alert.

    Returns the assessment dict with reasoning chain.
    """
    tool_trace = []
    reasoning_parts = []

    # Step 1: Check heart rate
    hr_result = _tool_check_heart_rate()
    hr_parsed = json.loads(hr_result)
    tool_trace.append({"name": "check_heart_rate", "arguments": {}, "result": hr_result})
    reasoning_parts.append(f"called check_heart_rate() → HR {hr_parsed.get('hr_now', '?')} bpm ({hr_parsed.get('zone', '?')})")

    # Step 2: Check medication status
    med_result = _tool_check_medication_status()
    med_parsed = json.loads(med_result)
    tool_trace.append({"name": "check_medication_status", "arguments": {}, "result": med_result})
    missed = med_parsed.get("missed_count", 0)
    med_summary = f"{missed} missed" if missed else "all taken/pending"
    reasoning_parts.append(f"called check_medication_status() → {med_summary}")

    # Step 3: Generate risk assessment
    risk_result = _tool_generate_risk_assessment()
    risk_parsed = json.loads(risk_result)
    tool_trace.append({"name": "generate_risk_assessment", "arguments": {}, "result": risk_result})
    risk_level = risk_parsed.get("risk_level", "unknown")
    reasoning_parts.append(f"called generate_risk_assessment() → {risk_level} risk")

    # Step 4: Send caregiver alert if moderate or higher
    if risk_level in ("moderate", "high", "critical"):
        factors = risk_parsed.get("contributing_factors", [])
        factors_text = "; ".join(factors) if factors else "Multiple concerning signals"
        alert_msg = (
            f"Automated Risk Assessment ({risk_level.upper()}): {factors_text}. "
            f"Recommended: {risk_parsed.get('recommended_action', 'Monitor closely')}."
        )
        severity_map = {"moderate": "warning", "high": "critical", "critical": "critical"}
        alert_args = {
            "severity": severity_map.get(risk_level, "warning"),
            "message": alert_msg,
            "action": risk_parsed.get("recommended_action", "Monitor closely"),
        }
        alert_result = _tool_send_caregiver_alert(alert_args)
        tool_trace.append({"name": "send_caregiver_alert", "arguments": alert_args, "result": alert_result})
        reasoning_parts.append(f"called send_caregiver_alert() → {risk_level} alert sent")

    # Log the reasoning chain
    entry = {
        "timestamp": datetime.now().isoformat(),
        "trigger": trigger,
        "tool_chain": reasoning_parts,
        "chain_text": " → ".join(reasoning_parts),
        "tool_calls": tool_trace,
        "risk_assessment": risk_parsed,
    }
    agent_reasoning_log.append(entry)
    print(f"[agent] Clinical assessment complete: {entry['chain_text']}")

    return entry


def get_reasoning_log() -> list:
    """Return the agent reasoning log for the caregiver dashboard."""
    return list(agent_reasoning_log)


def get_history_insights() -> list:
    """Return RAG-sourced history insights for the caregiver dashboard."""
    return list(history_insights)


def _format_source(filename: str) -> str:
    """Convert 'day_18_2026-03-05.txt' to 'Mar 5'."""
    import re
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})", filename)
    if m:
        try:
            d = datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            return d.strftime("%b %-d")
        except (ValueError, Exception):
            # %-d may not work on Windows; fall back to %d and strip leading zero
            try:
                d = datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)))
                return d.strftime("%b %d").replace(" 0", " ")
            except ValueError:
                pass
    return filename.replace(".txt", "").replace("_", " ")


