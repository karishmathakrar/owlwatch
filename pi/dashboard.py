"""Flask dashboard for the Elderly Care Co-Pilot.

Three views served by this app:
  /           — Pipeline Trace (for judges): shows pipeline flow diagram,
                live trace steps, agent reasoning, and conversation log.
  /caregiver  — Caregiver Dashboard (for family): shows HR chart, mood,
                alerts with tool findings, historical context (RAG),
                and medication compliance.
  /avatar/*   — Hologram Avatar (patient-facing): speech-to-text input,
                animated owl avatar, text-to-speech output.

Three-tier chat pipeline (api_chat):
  Tier 1: PII redaction via GLiNER (edge, on-device Raspberry Pi)
  Tier 2: Deterministic tool routing — keyword classifier selects tools,
          no LLM in the loop. Results feed caregiver dashboard only.
  Tier 3: Response generation via Nemotron Nano (single LLM call).
          Patient sees only this warm, empathetic response.

Run:
    python pi/dashboard.py
"""

import sys
import time
from collections import deque
from pathlib import Path
from queue import Queue

# Allow imports from repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import threading as _threading

from flask import Flask, request, jsonify, render_template_string, send_from_directory
from brain import notify
from brain.notify import get_notifications
from brain.pipeline import process_message
from brain.companion import classify_sentiment, classify_message, CLASSIFICATION_TO_MOOD
from brain.redact import redact as redact_pii
from brain import medication
from brain.medication import get_today_status, get_compliance_log, confirm_medication
from brain import agent as care_agent

AVATAR_DIR = str(Path(__file__).resolve().parent.parent / "avatar")

app = Flask(__name__)

# ── In-memory state ──────────────────────────────────────────────────────────

hr_state = {
    "hr_now": 72,
    "baseline": 72,
    "status": "green",  # green / yellow / red
}

HR_HISTORY_WINDOW = 300  # 5 minutes in seconds (operator dashboard)
CAREGIVER_HR_WINDOW = 7200  # 2 hours in seconds (caregiver dashboard)
hr_history = deque()     # (timestamp_ms, hr_now, baseline, status) tuples

chat_history = []  # conversation context for companion mode
conversation_log = []  # timestamped log of conversations with redacted versions

avatar_speech_queue = Queue()  # (text, is_alert) tuples for the avatar to speak

last_trace = {"id": 0, "trace": None}  # latest pipeline trace for polling

# Proactive speech: owl speaks check-ins for HR events and medication reminders.
# Alerts go to caregiver dashboard silently (no TTS for alert text).

# Wire medication callbacks
def _on_med_reminder(msg):
    """Queue owl speech for medication reminder."""
    avatar_speech_queue.put((msg, False))
    print(f"[proactive] Medication reminder queued: {msg[:60]}")

def _on_med_missed_alert(msg):
    """Send caregiver alert for consecutive missed doses."""
    from brain.notify import send_notification
    send_notification(msg, severity="warning")
    print(f"[proactive] Consecutive missed doses alert: {msg[:60]}")

medication.on_reminder = _on_med_reminder
medication.on_missed_alert = _on_med_missed_alert

# Wire agent callbacks so tools can access live data
care_agent.get_hr_state = lambda: dict(hr_state)
care_agent.get_hr_history = lambda: list(hr_history)
care_agent.get_medication_status = get_today_status
care_agent.get_conversation_log = lambda: list(conversation_log)
care_agent.get_sentiment_trend = lambda: [
    c.get("sentiment", "neutral") for c in conversation_log[-10:]
]

# ── Proactive HR monitoring ──────────────────────────────────────────────────

_last_proactive_checkin_s = 0  # debounce: one proactive check-in per 120 seconds
_last_fall_alert_ms = 0        # debounce fall alerts


def _maybe_trigger_proactive_hr():
    """Called after each HR update. Runs Tier 2 health pipeline + queues owl speech."""
    global _last_proactive_checkin_s
    if hr_state["status"] not in ("yellow", "red"):
        return
    now = time.time()
    if now - _last_proactive_checkin_s < 120:
        return  # debounce: 2 minutes between proactive check-ins
    _last_proactive_checkin_s = now

    zone = hr_state["status"]
    trigger = f"HR {hr_state['hr_now']} bpm ({zone} zone)"
    print(f"[proactive] HR {zone} zone detected — running health pipeline: {trigger}")

    def _run():
        # Run Tier 2 deterministic tools
        tier2 = care_agent.run_deterministic_tools(trigger, "health_concern")

        # Log to trace for pipeline view
        trace = [{
            "step": "Proactive HR Monitor",
            "detail": f"Auto-triggered: {trigger}",
            "status": "info",
        }]
        for tc in tier2["tool_calls"]:
            trace.append({
                "step": f"Tool: {tc['name']}()",
                "detail": tc["result"][:300],
                "status": "safe",
            })
        trace.append({
            "step": "Tool Calling Pipeline",
            "detail": tier2["reasoning_chain"],
            "status": "info",
        })
        last_trace["id"] += 1
        last_trace["trace"] = trace

        # Queue proactive owl speech
        if zone == "red":
            avatar_speech_queue.put((
                "I want to make sure you're comfortable. Your family has been notified.",
                False,
            ))
        else:
            avatar_speech_queue.put((
                "Hey, I just want to check — are you feeling alright?",
                False,
            ))

    _threading.Thread(target=_run, daemon=True).start()


def _record_hr():
    """Append current HR state to history and trim to 2-hour window."""
    now = int(time.time() * 1000)
    hr_history.append((now, hr_state["hr_now"], hr_state["baseline"], hr_state["status"]))
    cutoff = now - CAREGIVER_HR_WINDOW * 1000
    while hr_history and hr_history[0][0] < cutoff:
        hr_history.popleft()
    _check_fall_detection(now)


def _check_fall_detection(now_ms):
    """Detect possible fall: HR spike in red zone then drop to <=30 within 60s."""
    global _last_fall_alert_ms
    current_hr = hr_state["hr_now"]
    if current_hr > 30:
        return

    if now_ms - _last_fall_alert_ms < 120_000:
        return  # debounce

    window_start = now_ms - 60_000
    red_threshold = hr_state["baseline"] + 40
    had_red_spike = any(
        hr >= red_threshold or status == "red"
        for ts, hr, _bl, status in hr_history
        if ts >= window_start
    )

    if had_red_spike:
        _last_fall_alert_ms = now_ms
        from brain.notify import send_notification
        send_notification(
            "Possible fall detected. Heart rate dropped suddenly after spike. "
            "Check on your loved one immediately.",
            severity="critical",
        )
        # Queue urgent owl speech
        avatar_speech_queue.put((
            "I noticed something concerning. Please stay still — your family has been notified right away.",
            False,
        ))
        # Log to trace
        last_trace["id"] += 1
        last_trace["trace"] = [{
            "step": "Fall Detection",
            "detail": f"HR spiked above {red_threshold} then dropped to {current_hr}. Critical alert sent.",
            "status": "negative",
        }]
        print(f"[proactive] FALL DETECTED — HR dropped to {current_hr} after red spike")


# ── HTML template ────────────────────────────────────────────────────────────

TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Pipeline Architecture &amp; Trace — Elderly Care Co-Pilot</title>
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body { font-family: 'Segoe UI', system-ui, sans-serif; background: #f0f2f5; color: #1a1a2e; }

  .header {
    background: linear-gradient(135deg, #2d3436, #636e72);
    color: #fff; padding: 20px 32px;
  }
  .header h1 { font-size: 22px; font-weight: 600; }
  .header p { font-size: 13px; opacity: 0.8; margin-top: 4px; }

  .grid {
    display: grid;
    grid-template-columns: 1fr;
    gap: 20px; padding: 24px 32px;
    max-width: 1200px; margin: 0 auto;
  }

  .card {
    background: #fff; border-radius: 12px;
    padding: 24px; box-shadow: 0 1px 4px rgba(0,0,0,0.08);
  }
  .card h2 { font-size: 15px; text-transform: uppercase; letter-spacing: 0.5px; color: #636e72; margin-bottom: 16px; }

  /* Pipeline flow diagram */
  .pipeline-flow {
    display: flex; align-items: center; justify-content: center;
    gap: 0; padding: 20px 0; flex-wrap: wrap;
  }
  .pipeline-node {
    padding: 10px 16px; border-radius: 8px;
    font-size: 12px; font-weight: 600; text-align: center;
    white-space: nowrap; line-height: 1.3;
  }
  .pipeline-node.input   { background: #dfe6e9; color: #2d3436; }
  .pipeline-node.edge    { background: #ffeaa7; color: #2d3436; }
  .pipeline-node.cloud   { background: #74b9ff; color: #2d3436; }
  .pipeline-node.agent   { background: #a29bfe; color: #fff; }
  .pipeline-arrow {
    font-size: 18px; color: #b2bec3; margin: 0 6px;
    flex-shrink: 0;
  }
  .pipeline-node-sub { font-size: 10px; font-weight: 400; opacity: 0.7; display: block; }

  /* Pipeline Trace */
  .trace-step {
    margin-bottom: 12px; border-radius: 8px;
    border-left: 4px solid #b2bec3; padding: 12px 16px; background: #fafafa;
  }
  .trace-step.trace-safe    { border-left-color: #00b894; }
  .trace-step.trace-blocked { border-left-color: #d63031; background: #fff0f0; }
  .trace-step.trace-pii     { border-left-color: #fdcb6e; background: #fffbea; }
  .trace-step.trace-info    { border-left-color: #0984e3; }
  .trace-step.trace-negative { border-left-color: #d63031; background: #fff0f0; }
  .trace-step.trace-positive { border-left-color: #00b894; background: #f0fff4; }
  .trace-step.trace-neutral  { border-left-color: #b2bec3; }

  .trace-step-header { display: flex; align-items: center; gap: 8px; margin-bottom: 6px; }
  .trace-step-name { font-weight: 600; font-size: 13px; }
  .trace-badge {
    font-size: 10px; padding: 2px 8px; border-radius: 10px;
    font-weight: 600; text-transform: uppercase;
  }
  .badge-safe    { background: #00b894; color: #fff; }
  .badge-blocked { background: #d63031; color: #fff; }
  .badge-pii     { background: #fdcb6e; color: #2d3436; }
  .badge-info    { background: #74b9ff; color: #2d3436; }
  .badge-negative { background: #d63031; color: #fff; }
  .badge-positive { background: #00b894; color: #fff; }
  .badge-neutral  { background: #b2bec3; color: #2d3436; }

  .trace-detail { font-size: 13px; color: #2d3436; line-height: 1.5; white-space: pre-wrap; word-break: break-word; }
  .trace-entities { margin-top: 6px; font-size: 12px; }
  .trace-entity {
    display: inline-block; padding: 3px 10px; margin: 3px 4px 3px 0;
    border-radius: 12px; background: #fdcb6e; color: #2d3436; font-weight: 500;
  }
  .trace-redacted {
    margin-top: 8px; padding: 8px 12px; background: #fff3cd;
    border-radius: 6px; font-size: 12px; font-family: monospace;
  }

  .trace-empty { color: #b2bec3; font-style: italic; font-size: 14px; }
  .trace-waiting { color: #636e72; font-size: 13px; display: flex; align-items: center; gap: 8px; }
  .trace-waiting .dot { width: 8px; height: 8px; border-radius: 50%; background: #00b894; animation: pulse-dot 2s ease-in-out infinite; }
  @keyframes pulse-dot { 0%,100%{ opacity:1; } 50%{ opacity:0.3; } }

  /* Agent Reasoning */
  .reasoning-feed { max-height: 380px; overflow-y: auto; }
  .reasoning-item {
    padding: 12px 0;
    border-bottom: 1px solid #f0f0f0;
  }
  .reasoning-item:last-child { border-bottom: none; }
  .reasoning-trigger {
    font-size: 11px; color: #95a5a6; margin-bottom: 6px;
  }
  .reasoning-chain {
    font-size: 12px; line-height: 1.6; color: #2d3436;
    font-family: 'SF Mono', 'Consolas', monospace;
    background: #f8f9fa; padding: 8px 12px; border-radius: 6px;
    border-left: 3px solid #a29bfe;
  }
  .reasoning-chain .tool-call { color: #6c5ce7; font-weight: 600; }
  .reasoning-chain .tool-result { color: #7f8c8d; }
  .reasoning-chain .arrow { color: #bdc3c7; margin: 0 4px; }
  .reasoning-risk {
    margin-top: 6px; font-size: 11px; font-weight: 600;
    padding: 2px 10px; border-radius: 10px; display: inline-block;
  }
  .risk-low      { background: #e8f8f0; color: #27ae60; }
  .risk-moderate { background: #fef5e7; color: #e67e22; }
  .risk-high     { background: #fde8e8; color: #e74c3c; }
  .risk-critical { background: #e74c3c; color: #fff; }
  .reasoning-empty { color: #b2bec3; font-style: italic; font-size: 13px; }

  /* Conversation Log */
  .convo-feed { max-height: 380px; overflow-y: auto; }
  .convo-item {
    padding: 10px 0;
    border-bottom: 1px solid #f0f0f0;
  }
  .convo-item:last-child { border-bottom: none; }
  .convo-time {
    font-size: 10px;
    color: #95a5a6;
    margin-bottom: 4px;
  }
  .convo-row {
    display: flex;
    gap: 6px;
    margin-bottom: 4px;
    font-size: 13px;
    line-height: 1.4;
  }
  .convo-who {
    font-weight: 600;
    flex-shrink: 0;
    font-size: 12px;
  }
  .convo-who.user { color: #2980b9; }
  .convo-who.companion { color: #27ae60; }
  .convo-text {
    color: #2d3436;
    word-break: break-word;
  }
  .convo-pii-badge {
    display: inline-block;
    font-size: 9px;
    padding: 1px 6px;
    border-radius: 8px;
    background: #fef5e7;
    color: #e67e22;
    font-weight: 600;
    margin-left: 6px;
    vertical-align: middle;
  }
  .convo-empty { color: #b2bec3; font-style: italic; font-size: 13px; }
  .convo-feed::-webkit-scrollbar { width: 4px; }
  .convo-feed::-webkit-scrollbar-thumb { background: #ddd; border-radius: 2px; }
</style>
</head>
<body>

<div class="header">
  <h1>Pipeline Architecture &amp; Trace</h1>
  <p>PII redaction &rarr; sentiment &rarr; tool calling &rarr; response generation &rarr; response PII redaction</p>
</div>

<div class="grid">
  <!-- Pipeline Flow Diagram -->
  <div class="card">
    <h2>Pipeline Flow</h2>
    <div class="pipeline-flow">
      <div class="pipeline-node input">Raw Input<span class="pipeline-node-sub">User speech / text</span></div>
      <div class="pipeline-arrow">&rarr;</div>
      <div class="pipeline-node edge">GLiNER PII Redaction<span class="pipeline-node-sub">Edge (on-device)</span></div>
      <div class="pipeline-arrow">&rarr;</div>
      <div class="pipeline-node cloud">Sentiment Analysis<span class="pipeline-node-sub">Nano 8B</span></div>
      <div class="pipeline-arrow">&rarr;</div>
      <div class="pipeline-node agent">Tool Calling<span class="pipeline-node-sub">Based on message classification</span></div>
      <div class="pipeline-arrow">&rarr;</div>
      <div class="pipeline-node cloud">Response Generation<span class="pipeline-node-sub">Nano 8B</span></div>
      <div class="pipeline-arrow">&rarr;</div>
      <div class="pipeline-node edge">Response PII Redaction<span class="pipeline-node-sub">Edge (on-device)</span></div>
    </div>
  </div>

  <!-- Pipeline Trace Card -->
  <div class="card">
    <h2>Pipeline Trace</h2>
    <div class="trace-waiting" id="trace-waiting">
      <span class="dot"></span> Listening for messages from hologram&hellip;
    </div>
    <div id="trace-steps"></div>
  </div>

  <!-- Agent Reasoning Card -->
  <div class="card">
    <h2>Agent Reasoning</h2>
    <div class="reasoning-feed" id="reasoning-feed">
      <div class="reasoning-empty">No agent reasoning events yet. The agent will log its tool call chains here.</div>
    </div>
  </div>

  <!-- Conversation Log (PII-Redacted) -->
  <div class="card">
    <h2>Conversation Log (PII-Redacted)</h2>
    <div class="convo-feed" id="convo-feed">
      <div class="convo-empty">No conversations yet. Chats will appear here as they happen.</div>
    </div>
  </div>
</div>

<script>
function escHtml(s) {
  const d = document.createElement('div');
  d.textContent = s;
  return d.innerHTML;
}

// ── Trace Rendering ─────────────────────────────────────────────────────────

function renderTrace(trace) {
  const container = document.getElementById('trace-steps');
  const waiting = document.getElementById('trace-waiting');
  waiting.style.display = 'none';
  container.innerHTML = '';

  trace.forEach(step => {
    const div = document.createElement('div');
    const statusClass = {
      'safe': 'trace-safe', 'blocked': 'trace-blocked',
      'pii_found': 'trace-pii', 'info': 'trace-info',
      'negative': 'trace-negative', 'positive': 'trace-positive', 'neutral': 'trace-neutral'
    }[step.status] || 'trace-info';
    div.className = 'trace-step ' + statusClass;

    const badgeClass = {
      'safe': 'badge-safe', 'blocked': 'badge-blocked',
      'pii_found': 'badge-pii', 'info': 'badge-info',
      'negative': 'badge-negative', 'positive': 'badge-positive', 'neutral': 'badge-neutral'
    }[step.status] || 'badge-info';
    const badgeLabel = {
      'safe': 'Safe', 'blocked': 'Blocked',
      'pii_found': 'PII Detected', 'info': 'Info',
      'negative': 'Negative', 'positive': 'Positive', 'neutral': 'Neutral'
    }[step.status] || step.status;

    let html = '<div class="trace-step-header">';
    html += '<span class="trace-step-name">' + escHtml(step.step) + '</span>';
    html += '<span class="trace-badge ' + badgeClass + '">' + badgeLabel + '</span>';
    html += '</div>';

    if (Array.isArray(step.detail)) {
      html += '<div class="trace-entities">';
      step.detail.forEach(ent => {
        html += '<span class="trace-entity">' +
          escHtml(ent.text) + ' &rarr; ' + escHtml(ent.label.toUpperCase()) +
          ' (' + (ent.score * 100).toFixed(0) + '%)' +
          '</span>';
      });
      html += '</div>';
      if (step.redacted) {
        html += '<div class="trace-redacted">' + escHtml(step.redacted) + '</div>';
      }
    } else {
      html += '<div class="trace-detail">' + escHtml(String(step.detail)) + '</div>';
    }

    div.innerHTML = html;
    container.appendChild(div);
  });
}

// ── Agent Reasoning Rendering ───────────────────────────────────────────────

function fmtTime(iso) {
  const d = new Date(iso);
  return d.toLocaleTimeString([], {hour:'2-digit', minute:'2-digit'});
}

function renderReasoning(entries) {
  const feed = document.getElementById('reasoning-feed');
  if (!entries || entries.length === 0) {
    feed.innerHTML = '<div class="reasoning-empty">No agent reasoning events yet. The agent will log its tool call chains here.</div>';
    return;
  }
  const reversed = [...entries].reverse();
  feed.innerHTML = reversed.map(e => {
    const chain = (e.tool_chain || []).map(part => {
      const match = part.match(/^(called \\w+\\(\\))\\s*\\u2192\\s*(.*)$/);
      if (match) {
        return '<span class="tool-call">' + escHtml(match[1]) + '</span>' +
               '<span class="arrow"> \\u2192 </span>' +
               '<span class="tool-result">' + escHtml(match[2]) + '</span>';
      }
      return escHtml(part);
    }).join('<span class="arrow"> \\u2192 </span>');

    let riskBadge = '';
    if (e.risk_assessment && e.risk_assessment.risk_level) {
      const rl = e.risk_assessment.risk_level;
      riskBadge = '<div><span class="reasoning-risk risk-' + rl + '">' +
                  rl.toUpperCase() + ' RISK</span></div>';
    }

    return '<div class="reasoning-item">' +
      '<div class="reasoning-trigger">' +
        fmtTime(e.timestamp) + ' \\u2014 Trigger: ' + escHtml(e.trigger || 'user message') +
      '</div>' +
      '<div class="reasoning-chain">' + chain + '</div>' +
      riskBadge +
    '</div>';
  }).join('');
}

// ── Conversation Log ────────────────────────────────────────────────────────

function renderConversations(convos) {
  const feed = document.getElementById('convo-feed');
  if (!convos || convos.length === 0) {
    feed.innerHTML = '<div class="convo-empty">No conversations yet. Chats will appear here as they happen.</div>';
    return;
  }
  const reversed = [...convos].reverse();
  feed.innerHTML = reversed.map(c => {
    const piiBadge = c.entities_found > 0
      ? '<span class="convo-pii-badge">' + c.entities_found + ' PII redacted</span>'
      : '';
    return '<div class="convo-item">' +
      '<div class="convo-time">' + fmtTime(c.timestamp) + ' ' + piiBadge + '</div>' +
      '<div class="convo-row">' +
        '<span class="convo-who user">Parent:</span>' +
        '<span class="convo-text">' + escHtml(c.user_redacted) + '</span>' +
      '</div>' +
      (c.response ? '<div class="convo-row">' +
        '<span class="convo-who companion">Companion:</span>' +
        '<span class="convo-text">' + escHtml(c.response) + '</span>' +
      '</div>' : '') +
    '</div>';
  }).join('');
}

// ── Polling ─────────────────────────────────────────────────────────────────

let lastTraceId = null;

async function pollTrace() {
  try {
    const res = await fetch('/api/last_trace');
    const data = await res.json();
    if (data.trace && data.id !== lastTraceId) {
      lastTraceId = data.id;
      renderTrace(data.trace);
    }
  } catch (e) {}
}

async function pollReasoning() {
  try {
    const res = await fetch('/api/agent_reasoning');
    const data = await res.json();
    renderReasoning(data.reasoning);
  } catch (e) {}
}

async function pollConversations() {
  try {
    const res = await fetch('/api/caregiver_data');
    const data = await res.json();
    renderConversations(data.conversations);
  } catch (e) {}
}

pollTrace();
pollReasoning();
pollConversations();
setInterval(pollTrace, 2000);
setInterval(pollReasoning, 5000);
setInterval(pollConversations, 5000);
</script>

</body>
</html>
"""


CAREGIVER_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Caregiver Dashboard — Elderly Care Co-Pilot</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4/dist/chart.umd.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/chartjs-plugin-annotation@3/dist/chartjs-plugin-annotation.min.js"></script>
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }

  body {
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    background: #f5f6fa;
    color: #2d3436;
    min-height: 100vh;
  }

  /* Header */
  .cg-header {
    background: linear-gradient(135deg, #2c3e50, #3498db);
    color: #fff;
    padding: 20px 32px;
    display: flex;
    align-items: center;
    justify-content: space-between;
  }
  .cg-header-left h1 { font-size: 20px; font-weight: 600; }
  .cg-header-left p { font-size: 12px; opacity: 0.8; margin-top: 2px; }
  .cg-header-right {
    display: flex; align-items: center; gap: 16px;
    font-size: 13px; opacity: 0.9;
  }
  .cg-live-dot {
    width: 8px; height: 8px; border-radius: 50%;
    background: #2ecc71; display: inline-block;
    animation: pulse-dot 2s ease-in-out infinite;
  }
  @keyframes pulse-dot {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.4; }
  }

  /* Layout */
  .cg-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 16px;
    padding: 20px 32px;
    max-width: 1400px;
    margin: 0 auto;
  }

  /* Status Cards Row */
  .cg-stat-card {
    background: #fff;
    border-radius: 12px;
    padding: 20px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .cg-stat-label {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.6px;
    color: #7f8c8d;
    font-weight: 600;
  }
  .cg-stat-value {
    font-size: 32px;
    font-weight: 700;
    line-height: 1.1;
  }
  .cg-stat-sub {
    font-size: 12px;
    color: #95a5a6;
  }

  .cg-stat-card.hr .cg-stat-value { color: #2d3436; }
  .cg-stat-card.hr .cg-stat-unit { font-size: 16px; font-weight: 400; color: #95a5a6; }

  .cg-status-dot {
    width: 12px; height: 12px;
    border-radius: 50%;
    display: inline-block;
    margin-right: 8px;
    vertical-align: middle;
  }
  .dot-green  { background: #27ae60; }
  .dot-yellow { background: #f39c12; }
  .dot-red    { background: #e74c3c; }

  /* Cards */
  .cg-card {
    background: #fff;
    border-radius: 12px;
    padding: 20px 24px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.06);
  }
  .cg-card h2 {
    font-size: 13px;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    color: #7f8c8d;
    font-weight: 600;
    margin-bottom: 16px;
    padding-bottom: 10px;
    border-bottom: 1px solid #ecf0f1;
  }

  /* HR Chart */
  .cg-chart-card { grid-column: 1 / -1; }
  .cg-chart-wrap { position: relative; height: 260px; }

  /* HR Stats */
  .cg-hr-stats {
    display: grid; grid-template-columns: repeat(7, 1fr);
    gap: 10px; margin-top: 16px;
  }
  .cg-stat-box {
    text-align: center; padding: 10px 8px; border-radius: 8px;
    background: #f8f9fa;
  }
  .cg-stat-box-value { font-size: 22px; font-weight: 700; }
  .cg-stat-box-label { font-size: 10px; color: #7f8c8d; margin-top: 2px; text-transform: uppercase; letter-spacing: 0.3px; }
  .cg-stat-box.green  .cg-stat-box-value { color: #27ae60; }
  .cg-stat-box.yellow .cg-stat-box-value { color: #e67e22; }
  .cg-stat-box.red    .cg-stat-box-value { color: #e74c3c; }

  /* Mood Trend Chart */
  .cg-mood-chart-card { grid-column: 1 / -1; }
  .cg-mood-chart-wrap { position: relative; height: 200px; }

  /* Wellness Summary */
  .cg-summary-card { grid-column: 1 / -1; }
  .cg-summary-btn {
    padding: 10px 24px;
    background: #3498db;
    color: #fff;
    border: none;
    border-radius: 8px;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
  }
  .cg-summary-btn:hover { background: #2980b9; }
  .cg-summary-btn:disabled { background: #bdc3c7; cursor: not-allowed; }
  .cg-summary-text {
    margin-top: 12px;
    font-size: 14px;
    line-height: 1.6;
    color: #2d3436;
    white-space: pre-wrap;
  }

  /* Alert Feed */
  .cg-alerts-card { grid-column: 1 / -1; }
  .cg-alert-feed { max-height: 380px; overflow-y: auto; }
  .cg-alert-item {
    display: flex;
    gap: 12px;
    padding: 12px 0;
    border-bottom: 1px solid #f0f0f0;
  }
  .cg-alert-item:last-child { border-bottom: none; }

  .cg-alert-severity {
    width: 6px;
    border-radius: 3px;
    flex-shrink: 0;
  }
  .sev-critical { background: #e74c3c; }
  .sev-warning  { background: #f39c12; }
  .sev-info     { background: #3498db; }

  .cg-alert-body { flex: 1; min-width: 0; }
  .cg-alert-msg {
    font-size: 13px;
    font-weight: 500;
    color: #2d3436;
    line-height: 1.4;
  }
  .cg-alert-meta {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-top: 4px;
    font-size: 11px;
    color: #95a5a6;
  }
  .cg-alert-sev-label {
    padding: 1px 8px;
    border-radius: 10px;
    font-weight: 600;
    font-size: 10px;
    text-transform: uppercase;
  }
  .cg-alert-sev-label.critical { background: #fde8e8; color: #e74c3c; }
  .cg-alert-sev-label.warning  { background: #fef5e7; color: #e67e22; }
  .cg-alert-sev-label.info     { background: #eaf2f8; color: #2980b9; }

  .cg-alert-action {
    margin-top: 6px;
    font-size: 12px;
    color: #7f8c8d;
    font-style: italic;
    padding-left: 12px;
    border-left: 2px solid #ecf0f1;
  }

  .cg-empty {
    color: #bdc3c7;
    font-size: 13px;
    font-style: italic;
    text-align: center;
    padding: 32px 0;
  }

  /* Historical Context (RAG) */
  .cg-history-card { grid-column: 1 / -1; }
  .cg-history-feed { max-height: 340px; overflow-y: auto; }
  .cg-history-item {
    padding: 12px 0;
    border-bottom: 1px solid #f0f0f0;
  }
  .cg-history-item:last-child { border-bottom: none; }
  .cg-history-trigger {
    font-size: 10px;
    color: #95a5a6;
    margin-bottom: 6px;
  }
  .cg-history-insight {
    font-size: 13px;
    line-height: 1.5;
    color: #2d3436;
    background: #f8f9fa;
    padding: 10px 14px;
    border-radius: 8px;
    border-left: 3px solid #8e44ad;
  }
  .cg-history-line {
    padding: 4px 0;
    border-bottom: 1px solid #eee;
  }
  .cg-history-line:last-child { border-bottom: none; }
  .cg-history-sources {
    margin-top: 6px;
    font-size: 11px;
    color: #7f8c8d;
  }
  .cg-history-source-tag {
    display: inline-block;
    font-size: 10px;
    padding: 1px 8px;
    border-radius: 8px;
    background: #f0e6ff;
    color: #8e44ad;
    font-weight: 600;
    margin-right: 4px;
  }
  .cg-history-risk {
    display: inline-block;
    font-size: 10px;
    padding: 1px 8px;
    border-radius: 8px;
    font-weight: 600;
    margin-left: 6px;
  }
  .cg-history-risk.moderate { background: #fef5e7; color: #e67e22; }
  .cg-history-risk.high, .cg-history-risk.critical { background: #fde8e8; color: #e74c3c; }
  .cg-history-risk.low { background: #e8f8f0; color: #27ae60; }

  /* Scrollbar */
  .cg-alert-feed::-webkit-scrollbar,
  .cg-history-feed::-webkit-scrollbar {
    width: 4px;
  }
  .cg-alert-feed::-webkit-scrollbar-thumb,
  .cg-history-feed::-webkit-scrollbar-thumb {
    background: #ddd;
    border-radius: 2px;
  }

  /* Medication Compliance Table */
  .cg-med-card { grid-column: 1 / -1; }
  .cg-med-table { width: 100%; border-collapse: collapse; font-size: 13px; }
  .cg-med-table th {
    text-align: left; padding: 8px 12px;
    font-size: 11px; text-transform: uppercase; letter-spacing: 0.5px;
    color: #7f8c8d; border-bottom: 2px solid #ecf0f1;
  }
  .cg-med-table td { padding: 10px 12px; border-bottom: 1px solid #f0f0f0; }
  .cg-med-status {
    display: inline-block; padding: 2px 10px; border-radius: 10px;
    font-weight: 600; font-size: 11px; text-transform: uppercase;
  }
  .med-confirmed { background: #e8f8f0; color: #27ae60; }
  .med-missed    { background: #fde8e8; color: #e74c3c; }
  .med-pending   { background: #fef5e7; color: #e67e22; }
  .cg-med-icon { font-size: 18px; }

  /* Responsive */
  @media (max-width: 900px) {
    .cg-grid { grid-template-columns: 1fr 1fr; }
    .cg-chart-card, .cg-alerts-card, .cg-convos-card, .cg-med-card { grid-column: 1 / -1; }
    .cg-hr-stats { grid-template-columns: repeat(4, 1fr); }
  }
  @media (max-width: 600px) {
    .cg-grid { grid-template-columns: 1fr; padding: 12px 16px; }
    .cg-header { padding: 16px; }
  }
</style>
</head>
<body>

<div class="cg-header">
  <div class="cg-header-left">
    <h1>Caregiver Dashboard</h1>
    <p>Remote monitoring for your loved one</p>
  </div>
  <div class="cg-header-right">
    <span><span class="cg-live-dot"></span> Live</span>
    <span id="cg-clock"></span>
  </div>
</div>

<div class="cg-grid">
  <!-- Status Cards -->
  <div class="cg-stat-card hr">
    <div class="cg-stat-label">Heart Rate</div>
    <div class="cg-stat-value" id="cg-hr">--<span class="cg-stat-unit"> bpm</span></div>
    <div class="cg-stat-sub" id="cg-hr-sub">Baseline: --</div>
  </div>

  <div class="cg-stat-card">
    <div class="cg-stat-label">Current Status</div>
    <div class="cg-stat-value" id="cg-status" style="font-size:22px;">
      <span class="cg-status-dot dot-green" id="cg-status-dot"></span>
      <span id="cg-status-text">Normal</span>
    </div>
    <div class="cg-stat-sub" id="cg-status-sub">All vitals in range</div>
  </div>

  <div class="cg-stat-card">
    <div class="cg-stat-label">Last Conversation</div>
    <div class="cg-stat-value" id="cg-lastchat" style="font-size:18px;">No chats yet</div>
    <div class="cg-stat-sub" id="cg-lastchat-sub"></div>
  </div>

  <div class="cg-stat-card">
    <div class="cg-stat-label">Overall Mood</div>
    <div class="cg-stat-value" id="cg-mood" style="font-size:22px;">--</div>
    <div class="cg-stat-sub" id="cg-mood-sub">Based on recent activity</div>
  </div>

  <!-- HR Chart -->
  <div class="cg-card cg-chart-card">
    <h2>Heart Rate — Last 2 Hours</h2>
    <div class="cg-chart-wrap">
      <canvas id="cg-hr-chart"></canvas>
    </div>
    <div class="cg-hr-stats" id="cg-hr-stats">
      <div class="cg-stat-box">
        <div class="cg-stat-box-value" id="cg-stat-current">--</div>
        <div class="cg-stat-box-label">Current BPM</div>
      </div>
      <div class="cg-stat-box">
        <div class="cg-stat-box-value" id="cg-stat-avg">--</div>
        <div class="cg-stat-box-label">Avg BPM</div>
      </div>
      <div class="cg-stat-box">
        <div class="cg-stat-box-value" id="cg-stat-min">--</div>
        <div class="cg-stat-box-label">Min</div>
      </div>
      <div class="cg-stat-box">
        <div class="cg-stat-box-value" id="cg-stat-max">--</div>
        <div class="cg-stat-box-label">Max</div>
      </div>
      <div class="cg-stat-box green">
        <div class="cg-stat-box-value" id="cg-stat-green">--</div>
        <div class="cg-stat-box-label">Green</div>
      </div>
      <div class="cg-stat-box yellow">
        <div class="cg-stat-box-value" id="cg-stat-yellow">--</div>
        <div class="cg-stat-box-label">Yellow</div>
      </div>
      <div class="cg-stat-box red">
        <div class="cg-stat-box-value" id="cg-stat-red">--</div>
        <div class="cg-stat-box-label">Red</div>
      </div>
    </div>
  </div>

  <!-- Mood Trend Chart -->
  <div class="cg-card cg-mood-chart-card">
    <h2>Mood Trend — Conversation Sentiment Over Time</h2>
    <div class="cg-mood-chart-wrap">
      <canvas id="cg-mood-chart"></canvas>
    </div>
  </div>

  <!-- Wellness Summary -->
  <div class="cg-card cg-summary-card">
    <h2>Wellness Summary</h2>
    <button class="cg-summary-btn" id="cg-summary-btn" onclick="generateSummary()">Generate Summary</button>
    <div class="cg-summary-text" id="cg-summary-text"></div>
  </div>

  <!-- Medication Compliance -->
  <div class="cg-card cg-med-card">
    <h2>Medication Compliance — Today</h2>
    <table class="cg-med-table" id="cg-med-table">
      <thead>
        <tr><th>Time</th><th>Medication</th><th>Status</th><th>Confirmed At</th></tr>
      </thead>
      <tbody id="cg-med-body">
        <tr><td colspan="4" class="cg-empty">No medication data yet.</td></tr>
      </tbody>
    </table>
  </div>

  <!-- Alert Feed -->
  <div class="cg-card cg-alerts-card">
    <h2>Alert Feed</h2>
    <div class="cg-alert-feed" id="cg-alert-feed">
      <div class="cg-empty">No alerts yet. You will see alerts here as they occur.</div>
    </div>
  </div>

  <!-- Historical Context (RAG) -->
  <div class="cg-card cg-history-card">
    <h2>Historical Context</h2>
    <div class="cg-history-feed" id="cg-history-feed">
      <div class="cg-empty">No historical insights yet. When alerts are triggered, the system will search 30 days of patient history for relevant patterns.</div>
    </div>
  </div>

</div>

<script>
// ── Clock ──────────────────────────────────────────────────────────────────
function updateClock() {
  document.getElementById('cg-clock').textContent =
    new Date().toLocaleTimeString([], {hour:'2-digit', minute:'2-digit'});
}
setInterval(updateClock, 30000);
updateClock();

// ── HR Chart ───────────────────────────────────────────────────────────────
const ctx = document.getElementById('cg-hr-chart').getContext('2d');
const hrChart = new Chart(ctx, {
  type: 'line',
  data: { labels: [], datasets: [{
    label: 'Heart Rate',
    data: [],
    borderWidth: 1.5,
    pointRadius: 0,
    pointHitRadius: 6,
    fill: true,
    tension: 0.3,
    backgroundColor: 'rgba(52,152,219,0.08)',
    borderColor: '#3498db',
  }]},
  options: {
    responsive: true,
    maintainAspectRatio: false,
    interaction: { intersect: false, mode: 'index' },
    scales: {
      x: {
        ticks: { maxTicksLimit: 12, font: { size: 10 }, color: '#95a5a6' },
        grid: { display: false },
      },
      y: {
        min: 40, max: 160,
        ticks: { stepSize: 20, font: { size: 10 }, color: '#95a5a6' },
        grid: { color: '#f5f5f5' },
      }
    },
    plugins: {
      legend: { display: false },
      annotation: { annotations: {} },
      tooltip: {
        backgroundColor: '#2d3436',
        titleFont: { size: 11 },
        bodyFont: { size: 12 },
        padding: 10,
        cornerRadius: 8,
      }
    }
  }
});

function updateChartZones(baseline) {
  const yThresh = baseline + 20;
  const rThresh = baseline + 40;
  hrChart.options.plugins.annotation.annotations = {
    greenZone:  { type:'box', yMin:40, yMax:yThresh, backgroundColor:'rgba(39,174,96,0.06)', borderWidth:0 },
    yellowZone: { type:'box', yMin:yThresh, yMax:rThresh, backgroundColor:'rgba(243,156,18,0.08)', borderWidth:0 },
    redZone:    { type:'box', yMin:rThresh, yMax:160, backgroundColor:'rgba(231,76,60,0.06)', borderWidth:0 },
    baseline:   {
      type:'line', yMin:baseline, yMax:baseline,
      borderColor:'#bdc3c7', borderWidth:1, borderDash:[6,3],
      label: { display:true, content:'Baseline', position:'start', font:{size:9}, color:'#95a5a6', backgroundColor:'transparent' }
    }
  };
}

// ── Mood Trend Chart ────────────────────────────────────────────────────────
const moodCtx = document.getElementById('cg-mood-chart').getContext('2d');
const moodChart = new Chart(moodCtx, {
  type: 'line',
  data: { labels: [], datasets: [{
    label: 'Sentiment',
    data: [],
    borderWidth: 2,
    pointRadius: 5,
    pointHitRadius: 8,
    fill: true,
    tension: 0.3,
    backgroundColor: 'rgba(52,152,219,0.08)',
    borderColor: '#3498db',
    pointBackgroundColor: [],
  }]},
  options: {
    responsive: true,
    maintainAspectRatio: false,
    interaction: { intersect: false, mode: 'index' },
    scales: {
      x: {
        ticks: { maxTicksLimit: 12, font: { size: 10 }, color: '#95a5a6' },
        grid: { display: false },
      },
      y: {
        min: -0.5, max: 2.5,
        ticks: {
          stepSize: 1,
          font: { size: 10 },
          color: '#95a5a6',
          callback: function(value) {
            if (value === 0) return 'Negative';
            if (value === 1) return 'Neutral';
            if (value === 2) return 'Positive';
            return '';
          }
        },
        grid: { color: '#f5f5f5' },
      }
    },
    plugins: {
      legend: { display: false },
      tooltip: {
        backgroundColor: '#2d3436',
        titleFont: { size: 11 },
        bodyFont: { size: 12 },
        padding: 10,
        cornerRadius: 8,
        callbacks: {
          label: function(context) {
            const labels = ['Negative', 'Neutral', 'Positive'];
            return labels[context.raw] || 'Unknown';
          }
        }
      },
      annotation: {
        annotations: {
          posZone:  { type:'box', yMin:1.5, yMax:2.5, backgroundColor:'rgba(39,174,96,0.06)', borderWidth:0 },
          neuZone:  { type:'box', yMin:0.5, yMax:1.5, backgroundColor:'rgba(243,156,18,0.06)', borderWidth:0 },
          negZone:  { type:'box', yMin:-0.5, yMax:0.5, backgroundColor:'rgba(231,76,60,0.06)', borderWidth:0 },
        }
      }
    }
  }
});

function updateMoodChart(conversations) {
  if (!conversations || !conversations.length) return;
  const sentimentMap = { 'positive': 2, 'neutral': 1, 'negative': 0 };
  const colorMap = { 'positive': '#27ae60', 'neutral': '#f39c12', 'negative': '#e74c3c' };

  const labels = conversations.map(c => fmtTime(c.timestamp));
  const data = conversations.map(c => sentimentMap[c.sentiment] !== undefined ? sentimentMap[c.sentiment] : 1);
  const colors = conversations.map(c => colorMap[c.sentiment] || '#3498db');

  moodChart.data.labels = labels;
  moodChart.data.datasets[0].data = data;
  moodChart.data.datasets[0].pointBackgroundColor = colors;
  moodChart.data.datasets[0].segment = {
    borderColor: ctx => colors[ctx.p1DataIndex] || '#3498db',
  };
  moodChart.update('none');
}

// ── Wellness Summary ────────────────────────────────────────────────────────
async function generateSummary() {
  const btn = document.getElementById('cg-summary-btn');
  const textEl = document.getElementById('cg-summary-text');
  btn.disabled = true;
  btn.textContent = 'Generating...';
  textEl.textContent = '';
  try {
    const res = await fetch('/api/wellness_summary', { method: 'POST' });
    const data = await res.json();
    textEl.textContent = data.summary || 'No summary available.';
  } catch(e) {
    textEl.textContent = 'Error generating summary. Please try again.';
  }
  btn.disabled = false;
  btn.textContent = 'Generate Summary';
}

// ── Render helpers ─────────────────────────────────────────────────────────
function esc(s) {
  const d = document.createElement('div');
  d.textContent = s;
  return d.innerHTML;
}

function fmtTime(iso) {
  const d = new Date(iso);
  return d.toLocaleTimeString([], {hour:'2-digit', minute:'2-digit'});
}

function fmtTimeFull(iso) {
  const d = new Date(iso);
  const now = new Date();
  const diffMs = now - d;
  const diffMin = Math.floor(diffMs / 60000);
  if (diffMin < 1) return 'Just now';
  if (diffMin < 60) return diffMin + ' min ago';
  const diffHr = Math.floor(diffMin / 60);
  if (diffHr < 24) return diffHr + 'h ' + (diffMin % 60) + 'm ago';
  return d.toLocaleDateString();
}

function renderAlerts(alerts) {
  const feed = document.getElementById('cg-alert-feed');
  if (!alerts || alerts.length === 0) {
    feed.innerHTML = '<div class="cg-empty">No alerts yet. You will see alerts here as they occur.</div>';
    return;
  }
  const reversed = [...alerts].reverse();
  feed.innerHTML = reversed.map(a => {
    const sev = a.severity || 'info';
    return '<div class="cg-alert-item">' +
      '<div class="cg-alert-severity sev-' + sev + '"></div>' +
      '<div class="cg-alert-body">' +
        '<div class="cg-alert-msg">' + esc(a.message) + '</div>' +
        '<div class="cg-alert-meta">' +
          '<span class="cg-alert-sev-label ' + sev + '">' + sev + '</span>' +
          '<span>' + fmtTime(a.timestamp) + '</span>' +
        '</div>' +
        (a.action ? '<div class="cg-alert-action">' + esc(a.action) + '</div>' : '') +
      '</div>' +
    '</div>';
  }).join('');
}

function renderHistoryInsights(insights) {
  const feed = document.getElementById('cg-history-feed');
  if (!insights || insights.length === 0) {
    feed.innerHTML = '<div class="cg-empty">No historical insights yet. When alerts are triggered, the system will search 30 days of patient history for relevant patterns.</div>';
    return;
  }
  const reversed = [...insights].reverse();
  feed.innerHTML = reversed.map(h => {
    const riskClass = h.risk_level || 'moderate';
    const entries = (h.entries || []).map(e =>
      '<div class="cg-history-line">' +
        '<strong>' + esc(e.date) + ':</strong> ' + esc(e.summary) +
      '</div>'
    ).join('');
    return '<div class="cg-history-item">' +
      '<div class="cg-history-trigger">' +
        fmtTime(h.timestamp) +
        '<span class="cg-history-risk ' + riskClass + '">' + riskClass + '</span>' +
        ' — ' + esc(h.trigger || '') +
      '</div>' +
      '<div class="cg-history-insight">' + entries + '</div>' +
    '</div>';
  }).join('');
}

function updateStatusCards(data) {
  // HR
  const hrEl = document.getElementById('cg-hr');
  hrEl.innerHTML = data.hr.hr_now + '<span class="cg-stat-unit"> bpm</span>';
  document.getElementById('cg-hr-sub').textContent = 'Baseline: ' + data.hr.baseline + ' bpm';

  // Color the HR value by zone
  const hrColors = { green: '#27ae60', yellow: '#e67e22', red: '#e74c3c' };
  hrEl.style.color = hrColors[data.hr.status] || '#2d3436';

  // Status
  const dot = document.getElementById('cg-status-dot');
  dot.className = 'cg-status-dot dot-' + data.hr.status;
  const statusLabels = { green: 'Normal', yellow: 'Elevated', red: 'Critical' };
  const statusDescs = {
    green: 'All vitals in range',
    yellow: 'Heart rate slightly elevated — monitoring',
    red: 'Immediate attention may be needed'
  };
  document.getElementById('cg-status-text').textContent = statusLabels[data.hr.status] || 'Unknown';
  document.getElementById('cg-status-sub').textContent = statusDescs[data.hr.status] || '';

  // Last conversation
  if (data.last_chat_time) {
    document.getElementById('cg-lastchat').textContent = fmtTimeFull(data.last_chat_time);
    const ts = new Date(data.last_chat_time).toLocaleTimeString([], {hour:'2-digit', minute:'2-digit'});
    document.getElementById('cg-lastchat-sub').textContent = ts + ' · ' + data.conversations.length + ' total exchanges';
  }

  // Mood
  const moodIcons = {
    'Good': '#27ae60', 'Stable': '#2980b9',
    'Needs Attention': '#e74c3c'
  };
  const moodEl = document.getElementById('cg-mood');
  moodEl.textContent = data.mood;
  moodEl.style.color = moodIcons[data.mood] || '#2d3436';
}

function updateHrStats(readings) {
  if (!readings || !readings.length) return;
  const hrs = readings.map(r => r[1]);
  const current = hrs[hrs.length - 1];
  const avg = Math.round(hrs.reduce((a,b) => a+b, 0) / hrs.length);
  const mn = Math.min(...hrs);
  const mx = Math.max(...hrs);

  let gCount = 0, yCount = 0, rCount = 0;
  readings.forEach(r => {
    if (r[3] === 'red') rCount++;
    else if (r[3] === 'yellow') yCount++;
    else gCount++;
  });
  const total = readings.length || 1;
  const pct = v => Math.round(v / total * 100) + '%';

  document.getElementById('cg-stat-current').textContent = current;
  document.getElementById('cg-stat-avg').textContent = avg;
  document.getElementById('cg-stat-min').textContent = mn;
  document.getElementById('cg-stat-max').textContent = mx;
  document.getElementById('cg-stat-green').textContent = pct(gCount);
  document.getElementById('cg-stat-yellow').textContent = pct(yCount);
  document.getElementById('cg-stat-red').textContent = pct(rCount);
}

function updateChart(readings) {
  if (!readings || !readings.length) return;
  const labels = readings.map(r => {
    const d = new Date(r[0]);
    return d.toLocaleTimeString([], {hour:'2-digit', minute:'2-digit'});
  });
  const hrs = readings.map(r => r[1]);
  const baseline = readings[readings.length - 1][2];

  hrChart.data.labels = labels;
  hrChart.data.datasets[0].data = hrs;

  // Color segments by zone
  const colors = readings.map(r => {
    if (r[3] === 'red') return '#e74c3c';
    if (r[3] === 'yellow') return '#f39c12';
    return '#27ae60';
  });
  hrChart.data.datasets[0].segment = {
    borderColor: ctx => colors[ctx.p1DataIndex] || '#3498db',
  };

  updateChartZones(baseline);
  hrChart.update('none');
  updateHrStats(readings);
}

// ── Medication Table ─────────────────────────────────────────────────────
function renderMedications(meds) {
  const tbody = document.getElementById('cg-med-body');
  if (!meds || meds.length === 0) {
    tbody.innerHTML = '<tr><td colspan="4" class="cg-empty">No medication data yet.</td></tr>';
    return;
  }
  tbody.innerHTML = meds.map(m => {
    const statusClass = {
      'confirmed': 'med-confirmed',
      'missed': 'med-missed',
      'pending': 'med-pending',
    }[m.status] || 'med-pending';
    const icon = m.status === 'confirmed' ? '&#10003;' :
                 m.status === 'missed' ? '&#10007;' : '&#9679;';
    return '<tr>' +
      '<td>' + esc(m.time) + '</td>' +
      '<td>' + esc(m.medication) + '</td>' +
      '<td><span class="cg-med-icon">' + icon + '</span> ' +
        '<span class="cg-med-status ' + statusClass + '">' + m.status + '</span></td>' +
      '<td>' + (m.confirmed_at ? esc(m.confirmed_at) : '—') + '</td>' +
    '</tr>';
  }).join('');
}

// ── Polling ──────────────────────────────────────────────────────────────
async function fetchAll() {
  try {
    const res = await fetch('/api/caregiver_data');
    const data = await res.json();
    updateStatusCards(data);
    updateChart(data.hr_readings);
    updateMoodChart(data.conversations);
    renderAlerts(data.alerts);
    renderHistoryInsights(data.history_insights);
    renderMedications(data.medication_status);
  } catch(e) {
    console.error('[caregiver] fetch error:', e);
  }
}

fetchAll();
setInterval(fetchAll, 5000);
</script>
</body>
</html>
"""


# ── Routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template_string(TEMPLATE)


@app.route("/api/status")
def api_status():
    return jsonify({"hr": hr_state, "alerts": get_notifications()})


@app.route("/api/hr", methods=["POST"])
def api_update_hr():
    """Update heart rate (called by Pi or simulator)."""
    data = request.json
    hr_state["hr_now"] = data.get("hr_now", hr_state["hr_now"])
    hr_state["baseline"] = data.get("baseline", hr_state["baseline"])
    hr_state["status"] = data.get("status", hr_state["status"])
    _record_hr()
    _maybe_trigger_proactive_hr()
    return jsonify(hr_state)


@app.route("/api/hr_history")
def api_hr_history():
    """Return HR readings. ?window=seconds (default 300 = 5 min, max 7200 = 2 hr)."""
    window = min(int(request.args.get("window", HR_HISTORY_WINDOW)), CAREGIVER_HR_WINDOW)
    cutoff = int(time.time() * 1000) - window * 1000
    readings = [r for r in hr_history if r[0] >= cutoff]
    return jsonify({"readings": readings})


# ── Chat Pipeline ─────────────────────────────────────────────────────────────
# Flow: raw input → Tier 1 (PII redact) → sentiment + classify →
#       Tier 2 (tools based on classification) → Tier 3 (Nano response) →
#       response PII redact → return to patient + log for caregiver

@app.route("/api/chat", methods=["POST"])
def api_chat():
    data = request.json
    user_msg = data.get("message", "").strip()
    if not user_msg:
        return jsonify({"status": "error", "reason": "Empty message"}), 400

    # Check for medication confirmation before anything else
    med_confirmed = confirm_medication(user_msg)

    # Keep conversation history for context
    chat_history.append({"role": "user", "content": user_msg})

    import time as _t
    _chat_t0 = _t.perf_counter()

    # ── Tier 1: PII redaction (edge, fast) ───────────────────────────────
    pipeline_result = process_message(user_msg)
    if pipeline_result["status"] != "ok":
        return jsonify(pipeline_result)
    redacted_text = pipeline_result["input_redacted"]
    trace = pipeline_result["trace"]

    # ── Sentiment classification (Nano, fast ~0.3s) ──────────────────────
    sentiment = classify_sentiment(redacted_text)
    trace.append({
        "step": f"Sentiment: {sentiment} (via Nemotron Nano)",
        "detail": f"Model: Nano 8B\nUser emotional state: {sentiment}\nAnalyzed: \"{redacted_text}\"",
        "status": {"negative": "negative", "positive": "positive"}.get(sentiment, "neutral"),
    })

    # ── Message classification (keyword, instant) ─────────────────────────
    classification = classify_message(redacted_text, sentiment)
    mood_sentiment = CLASSIFICATION_TO_MOOD.get(classification, "neutral")

    # Build tool list description for trace
    from brain.companion import CLASSIFICATION_TOOLS
    tools_for_class = CLASSIFICATION_TOOLS.get(classification, set())
    _tool_labels = {
        "check_hr": "HR", "check_meds": "meds", "query_history": "history",
        "risk_assessment": "risk", "alert": "alert",
    }
    tools_desc = ", ".join(_tool_labels.get(t, t) for t in sorted(tools_for_class)) or "none"

    _class_status = {
        "health_concern": "negative",
        "emotional_distress": "negative",
        "medication_related": "info",
        "general_positive": "positive",
        "general_neutral": "neutral",
    }
    trace.append({
        "step": f"Classification: {classification} → tools: {tools_desc}",
        "detail": f"Keyword classifier (instant, no LLM)\nCategory: {classification}\nTools to run: {tools_desc}\nMood for dashboard: {mood_sentiment}",
        "status": _class_status.get(classification, "info"),
    })

    # ── Tier 2: Deterministic tool execution (no LLM) ────────────────────
    tier2 = care_agent.run_deterministic_tools(redacted_text, classification)
    for tc in tier2["tool_calls"]:
        trace.append({
            "step": f"Tool: {tc['name']}()",
            "detail": tc["result"][:400],
            "status": "info" if tc["name"] == "query_patient_history" else "safe",
        })
    if tier2["tool_calls"]:
        trace.append({
            "step": "Tool Calling Pipeline",
            "detail": tier2["reasoning_chain"],
            "status": "info",
        })

    # ── Tier 3: Single Nano call for response (no tools, no iterations) ──
    response_text = care_agent.generate_response(
        redacted_text, tier2, chat_history[:-1],
    )

    trace.append({
        "step": "Nemotron Nano — Response Generation",
        "detail": f"Model: Nano 8B\nSingle call, max_tokens=150",
        "status": "info",
    })

    # If Tier 2 sent a caregiver alert, append a brief mention
    if tier2["alert_sent"] and response_text:
        response_text += " I've also let your family know so they can check in on you."

    # ── Response PII redaction (edge, fast) ───────────────────────────────
    response_redacted = redact_pii(response_text)
    clean_response = response_redacted["redacted"]
    if response_redacted["entities"]:
        trace.append({
            "step": "Response PII Redaction (Edge)",
            "detail": response_redacted["entities"],
            "redacted": clean_response,
            "status": "pii_found",
        })
    else:
        trace.append({
            "step": "Response PII Redaction (Edge)",
            "detail": "No PII found in response — clean",
            "status": "safe",
        })

    _chat_elapsed = _t.perf_counter() - _chat_t0
    print(f"[chat] FINAL RESPONSE: {clean_response}")
    print(f"[chat] TOTAL end-to-end: {_chat_elapsed:.1f}s")

    chat_history.append({"role": "assistant", "content": clean_response})

    # Store trace for pipeline view polling
    last_trace["id"] += 1
    last_trace["trace"] = trace

    # Build result
    all_tool_calls = tier2["tool_calls"]
    result = {
        "status": "ok",
        "response": clean_response,
        "sentiment": mood_sentiment,
        "classification": classification,
        "input_redacted": redacted_text,
        "redacted_entities": pipeline_result["redacted_entities"] + response_redacted["entities"],
        "trace": trace,
    }

    # Log conversation for caregiver dashboard — use mapped mood sentiment
    conversation_log.append({
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "user_redacted": redacted_text,
        "response": clean_response,
        "status": "ok",
        "entities_found": len(result["redacted_entities"]),
        "sentiment": mood_sentiment,
    })

    return jsonify(result)


@app.route("/api/avatar_speak")
def api_avatar_speak():
    """Return the next queued speech text for the avatar, or empty."""
    if not avatar_speech_queue.empty():
        text, is_alert = avatar_speech_queue.get_nowait()
        resp = jsonify({"text": text, "is_alert": is_alert})
    else:
        resp = jsonify({"text": "", "is_alert": False})
    resp.headers["Access-Control-Allow-Origin"] = "*"
    return resp


@app.route("/api/last_trace")
def api_last_trace():
    """Return the latest pipeline trace for the pipeline view to poll."""
    return jsonify(last_trace)


@app.route("/avatar/<path:filename>")
def serve_avatar(filename):
    """Serve avatar static files (hologram.html, avatar.png)."""
    return send_from_directory(AVATAR_DIR, filename)


# ── Caregiver Dashboard ──────────────────────────────────────────────────────

@app.route("/api/caregiver_data")
def api_caregiver_data():
    """Return all data needed by the caregiver dashboard."""
    # HR history for 2 hours
    cutoff = int(time.time() * 1000) - CAREGIVER_HR_WINDOW * 1000
    readings = [r for r in hr_history if r[0] >= cutoff]

    # Mood is sourced DIRECTLY from conversation_log sentiment values.
    # Same values shown in pipeline trace "Sentiment Analysis" step.
    mood = "Stable"
    alerts = get_notifications()
    if conversation_log:
        recent_sentiments = [c.get("sentiment", "neutral") for c in conversation_log[-3:]]
        neg_count = recent_sentiments.count("negative")
        pos_count = recent_sentiments.count("positive")
        if neg_count >= 2:
            mood = "Needs Attention"
        elif neg_count == 1 and pos_count == 0:
            mood = "Needs Attention"
        elif pos_count >= 2:
            mood = "Good"
        else:
            mood = "Stable"

    last_chat_time = conversation_log[-1]["timestamp"] if conversation_log else None

    return jsonify({
        "hr": hr_state,
        "hr_readings": readings,
        "alerts": alerts,
        "conversations": conversation_log[-50:],  # last 50 exchanges
        "mood": mood,
        "last_chat_time": last_chat_time,
        "medication_status": get_today_status(),
        "history_insights": care_agent.get_history_insights()[-10:],
    })


@app.route("/api/wellness_summary", methods=["POST"])
def api_wellness_summary():
    """Synthesize conversation logs and HR data into a wellness summary via Nemotron Ultra."""
    from brain.companion import call_nemotron_ultra

    # Build context from conversation log
    convo_lines = []
    for entry in conversation_log[-20:]:  # last 20 exchanges
        convo_lines.append(f"[{entry['timestamp']}] Parent: {entry['user_redacted']}")
        if entry.get("response"):
            convo_lines.append(f"[{entry['timestamp']}] Companion: {entry['response']}")
        convo_lines.append(f"  Sentiment: {entry.get('sentiment', 'unknown')}")
    convo_text = "\n".join(convo_lines) if convo_lines else "No conversations this session."

    # Build HR summary
    cutoff = int(time.time() * 1000) - CAREGIVER_HR_WINDOW * 1000
    readings = [r for r in hr_history if r[0] >= cutoff]
    if readings:
        hrs = [r[1] for r in readings]
        hr_avg = round(sum(hrs) / len(hrs))
        hr_min = min(hrs)
        hr_max = max(hrs)
        red_count = sum(1 for r in readings if r[3] == "red")
        yellow_count = sum(1 for r in readings if r[3] == "yellow")
        hr_text = (f"HR: avg={hr_avg}, min={hr_min}, max={hr_max} BPM. "
                   f"Red alerts: {red_count}, Yellow alerts: {yellow_count} "
                   f"out of {len(readings)} readings.")
    else:
        hr_text = "No heart rate data this session."

    alerts = get_notifications()
    alert_text = ""
    if alerts:
        recent = alerts[-5:]
        alert_text = "Recent alerts: " + "; ".join(
            f"[{a['severity']}] {a['message']}" for a in recent
        )

    prompt = (
        f"You are a medical summary assistant. Based on the following session data, "
        f"write a 3-4 sentence wellness summary for a caregiver about their elderly loved one. "
        f"Be concise, factual, and caring. Do not use any names.\n\n"
        f"HEART RATE DATA:\n{hr_text}\n\n"
        f"CONVERSATION LOG:\n{convo_text}\n\n"
        f"{alert_text}\n\n"
        f"Write a brief wellness summary:"
    )

    summary = call_nemotron_ultra(prompt)

    return jsonify({"summary": summary})


@app.route("/api/medication_status")
def api_medication_status():
    """Return today's medication compliance status."""
    return jsonify({
        "today": get_today_status(),
        "log": get_compliance_log(),
    })


@app.route("/api/agent_reasoning")
def api_agent_reasoning():
    """Return the agent reasoning log for the pipeline view."""
    return jsonify({"reasoning": care_agent.get_reasoning_log()})


@app.route("/caregiver")
def caregiver():
    return render_template_string(CAREGIVER_TEMPLATE)


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _ensure_ssl_cert():
    """Generate a self-signed SSL certificate if one doesn't exist."""
    import subprocess
    ssl_dir = PROJECT_ROOT / "ssl"
    cert_file = ssl_dir / "cert.pem"
    key_file = ssl_dir / "key.pem"
    if cert_file.exists() and key_file.exists():
        print(f"[ssl] Using existing certificate in {ssl_dir}")
        return str(cert_file), str(key_file)
    ssl_dir.mkdir(exist_ok=True)
    print("[ssl] Generating self-signed certificate...")
    subprocess.run([
        "openssl", "req", "-x509", "-newkey", "rsa:2048",
        "-keyout", str(key_file), "-out", str(cert_file),
        "-days", "365", "-nodes",
        "-subj", "/CN=carecompanion",
    ], check=True, capture_output=True)
    print(f"[ssl] Certificate saved to {ssl_dir}")
    return str(cert_file), str(key_file)


if __name__ == "__main__":
    import threading

    # Eagerly load GLiNER model so first chat request isn't slow
    from brain.redact import warmup as warmup_gliner
    warmup_gliner()

    # Pre-build RAG index in background so first query is instant
    def _warmup_rag():
        try:
            from brain.rag import build_index
            build_index()
        except Exception as e:
            print(f"[rag] WARNING: Index pre-build failed: {e}")
    threading.Thread(target=_warmup_rag, daemon=True).start()

    # Start medication reminder background loop
    medication.start_reminder_loop()

    # Generate self-signed SSL cert for HTTPS (needed for Web Speech API)
    try:
        cert_file, key_file = _ensure_ssl_cert()
        ssl_ok = True
    except Exception as e:
        print(f"[ssl] WARNING: Could not generate SSL cert: {e}")
        print("[ssl] HTTPS will not be available. Mic may not work from non-localhost.")
        ssl_ok = False

    if ssl_ok:
        # Run HTTPS server on 5443 in a background thread
        def run_https():
            print("HTTPS server running on port 5443")
            app.run(
                host="0.0.0.0",
                port=5443,
                debug=False,
                ssl_context=(cert_file, key_file),
            )

        https_thread = threading.Thread(target=run_https, daemon=True)
        https_thread.start()

    print("Starting Elderly Care Co-Pilot Dashboard on http://0.0.0.0:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)
