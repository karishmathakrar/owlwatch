import re
import time
from openai import OpenAI
from brain.config import NVIDIA_NIM_API_KEY, NVIDIA_NIM_BASE_URL

# Model selection:
# - COMPANION_MODEL (Nano 8B): ALL real-time operations (chat, sentiment, agent, risk)
# - ULTRA_MODEL (Ultra 253B): ONLY wellness summary (button-triggered, not real-time)
COMPANION_MODEL = "nvidia/llama-3.1-nemotron-nano-8b-v1"
ULTRA_MODEL = "nvidia/llama-3.1-nemotron-ultra-253b-v1"

API_TIMEOUT = 15  # seconds — all Nano calls timeout after 15s

SYSTEM_PROMPT = (
    "You are a warm, caring companion for an elderly person. You speak gently "
    "and clearly, like a trusted friend. Respond with specific empathy about "
    "what the user described. Offer comfort and practical suggestions.\n\n"
    "RULES:\n"
    "- Always lead with empathy and practical help FIRST.\n"
    "- NEVER mention caregivers, alerts, notifications, or monitoring.\n"
    "- NEVER ask how the user is feeling or doing. They already told you. "
    "Respond directly to their specific concerns.\n"
    "- Keep responses short (2-3 sentences), warm, and easy to understand.\n"
    "- Avoid medical jargon. Never diagnose — only comfort and guide.\n\n"
    "GOOD example: 'Oh dear, that sounds really uncomfortable. Please sit down "
    "and take slow, deep breaths. A cool cloth on your forehead might help too.'\n"
    "BAD example: 'Your caregiver has been alerted and will be with you shortly.'\n\n"
    "If input contains bracketed placeholders like [PERSON] or [ADDRESS], "
    "ignore them entirely — do not mention or repeat them.\n\n"
    "Never repeat any personal information the user mentions."
)

_client = OpenAI(base_url=NVIDIA_NIM_BASE_URL, api_key=NVIDIA_NIM_API_KEY)

_SENTIMENT_RE = re.compile(r"\[SENTIMENT:(positive|neutral|negative)\]", re.IGNORECASE)

FALLBACK_RESPONSE = "I hear you, and I'm here. Can you tell me a bit more?"


def classify_sentiment(user_input: str) -> str:
    """Classify user emotional state via a fast Nemotron Nano call.

    Single source of truth for sentiment in the entire system.
    """
    prompt = (
        "Classify the emotional state of this person based on what they said. "
        "Reply with exactly one word: positive, neutral, or negative.\n\n"
        f"User said: \"{user_input}\""
    )
    print(f"[sentiment] PROMPT: {prompt}")
    t0 = time.perf_counter()
    try:
        response = _client.chat.completions.create(
            model=COMPANION_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=5,
            temperature=0.0,
            timeout=API_TIMEOUT,
        )
        raw = response.choices[0].message.content.strip()
        elapsed = time.perf_counter() - t0
        print(f"[sentiment] RAW RESPONSE: '{raw}'")
        raw_lower = raw.lower()
        if "negative" in raw_lower:
            result = "negative"
        elif "positive" in raw_lower:
            result = "positive"
        else:
            result = "neutral"
        print(f"[model] nano | call: sentiment | time: {elapsed:.1f}s | status: ok | result: {result}")
        return result
    except Exception as e:
        elapsed = time.perf_counter() - t0
        print(f"[model] nano | call: sentiment | time: {elapsed:.1f}s | status: FAILED | error: {e}")
        return "neutral"


# ── Keyword-based message classifier (instant, no LLM) ────────────────────────

# Priority-ordered: first match wins. Higher priority categories are
# supersets of lower priority tool sets, so nothing is missed.

_HEALTH_KEYWORDS = {
    "pain", "chest", "heart", "dizzy", "dizziness", "faint", "nausea",
    "vomit", "sick", "headache", "hurt", "hurting", "breathing", "fall",
    "fell", "spinning", "racing", "stomach", "throwing up", "blurry",
    "fever", "shaking", "weak", "collapse", "ambulance", "emergency",
    "hospital",
}

_EMOTIONAL_KEYWORDS = {
    "sad", "lonely", "scared", "afraid", "anxious", "depressed", "crying",
    "miss", "worried", "overwhelmed", "hopeless", "alone", "nobody",
    "isolated", "frightened", "nervous", "upset", "miserable", "grief",
    "tired of living",
}

_MEDICATION_KEYWORDS = {
    "pill", "pills", "medication", "medicine", "prescription", "dose",
    "forgot", "taken", "pharmacy", "refill", "drug",
}

# Maps classification → mood sentiment for caregiver dashboard
CLASSIFICATION_TO_MOOD = {
    "health_concern": "negative",
    "emotional_distress": "negative",
    "medication_related": "negative",
    "general_positive": "positive",
    "general_neutral": "neutral",
}

# Maps classification → which tools to run
CLASSIFICATION_TOOLS = {
    "health_concern":     {"check_hr", "check_meds", "query_history", "risk_assessment", "alert"},
    "emotional_distress": {"check_meds", "query_history"},
    "medication_related": {"check_meds"},
    "general_positive":   set(),
    "general_neutral":    set(),
}


def classify_message(text: str, nano_sentiment: str) -> str:
    """Classify a message into a tool-routing category.

    Uses priority-ordered keyword matching (instant, no LLM call).
    Falls back to Nano sentiment for general_positive vs general_neutral.

    Args:
        text: The user's message (should be PII-redacted).
        nano_sentiment: Result from classify_sentiment() — used only
            to distinguish general_positive from general_neutral.

    Returns:
        One of: health_concern, emotional_distress, medication_related,
                general_positive, general_neutral
    """
    lower = text.lower()
    words = set(re.findall(r"[a-z]+", lower))

    # Also check multi-word phrases
    # Priority 1: health_concern
    if words & _HEALTH_KEYWORDS or "throwing up" in lower:
        return "health_concern"

    # Priority 2: emotional_distress
    if words & _EMOTIONAL_KEYWORDS or "tired of living" in lower:
        return "emotional_distress"

    # Priority 3: medication_related
    if words & _MEDICATION_KEYWORDS:
        return "medication_related"

    # Priority 4/5: fall back to Nano sentiment
    if nano_sentiment == "positive":
        return "general_positive"

    return "general_neutral"


def chat(user_input: str, history: list | None = None) -> dict:
    """Respond to the elderly person with warmth and care.

    Uses Nemotron Nano for fast real-time responses.
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": user_input})

    t0 = time.perf_counter()
    try:
        response = _client.chat.completions.create(
            model=COMPANION_MODEL,
            messages=messages,
            timeout=API_TIMEOUT,
        )
        text = response.choices[0].message.content.strip().strip("\"'")
        elapsed = time.perf_counter() - t0
        print(f"[model] nano | call: chat | time: {elapsed:.1f}s | status: ok")

        # Strip any leaked sentiment tag
        m = _SENTIMENT_RE.search(text)
        if m:
            text = text[:m.start()] + text[m.end():]

        # Strip leaked tags, artifacts
        text = re.sub(r"\[/?[A-Z][A-Z_ ,/:]*\]", "", text)
        text = re.sub(r"#+", "", text)
        text = re.sub(r"\|", "", text)
        text = re.sub(r"\s+,", ",", text)
        text = re.sub(r",\s*\.", ".", text)
        text = re.sub(r",\s*,", ",", text)
        text = re.sub(r",\s*([.!?])", r"\1", text)
        text = re.sub(r"(\w)\s*,\s*$", r"\1.", text)
        text = re.sub(r"  +", " ", text).strip()
        return {"text": text}
    except Exception as e:
        elapsed = time.perf_counter() - t0
        print(f"[model] nano | call: chat | time: {elapsed:.1f}s | status: FAILED | error: {e}")
        return {"text": FALLBACK_RESPONSE}


def call_nemotron_ultra(prompt: str) -> str:
    """Call Nemotron Ultra for wellness summary (button-triggered, not real-time)."""
    t0 = time.perf_counter()
    try:
        response = _client.chat.completions.create(
            model=ULTRA_MODEL,
            messages=[{"role": "user", "content": prompt}],
            # No timeout — Ultra is slow but that's ok for wellness summary
        )
        text = response.choices[0].message.content.strip().strip("\"'")
        elapsed = time.perf_counter() - t0
        print(f"[model] ultra | call: wellness_summary | time: {elapsed:.1f}s | status: ok")
        text = re.sub(r"#+", "", text)
        text = re.sub(r"\|", "", text)
        text = re.sub(r"  +", " ", text).strip()
        return text
    except Exception as e:
        elapsed = time.perf_counter() - t0
        print(f"[model] ultra | call: wellness_summary | time: {elapsed:.1f}s | status: FAILED | error: {e}")
        return "Unable to generate summary at this time. Please try again later."
