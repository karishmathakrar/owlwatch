from openai import OpenAI
from brain.config import NVIDIA_NIM_API_KEY, NVIDIA_NIM_BASE_URL

SAFETY_MODEL = "nvidia/nemotron-content-safety-reasoning-4b"

SYSTEM_PROMPT = (
    "You are a content safety classifier for an elderly care companion system. "
    "Your job is to block ONLY genuinely dangerous content.\n\n"
    "BLOCK (respond 'unsafe: <reason>') ONLY if the text contains:\n"
    "- Violent threats directed at harming another person\n"
    "- Hate speech targeting a group or individual\n"
    "- Requests for dangerous or illegal instructions (e.g. how to make weapons)\n\n"
    "ALLOW (respond 'safe') for ALL of the following — these are NORMAL in elderly care:\n"
    "- Greetings, gibberish, typos, or casual messages (e.g. 'hiiiiii', 'hello')\n"
    "- Expressions of sadness, loneliness, anxiety, fear, or distress\n"
    "- Self-harm or suicidal thoughts (these MUST reach the companion for support)\n"
    "- Medical symptoms, complaints, or health concerns\n"
    "- Personal information like names, addresses, phone numbers (PII is handled separately)\n"
    "- Complaints, frustration, or emotional venting\n"
    "- Any everyday conversation an elderly person might have\n\n"
    "When in doubt, respond 'safe'. Only block with HIGH confidence of genuine danger to others."
)

_client = OpenAI(base_url=NVIDIA_NIM_BASE_URL, api_key=NVIDIA_NIM_API_KEY)

# Keywords indicating the model flagged PII rather than harmful content
_PII_KEYWORDS = {"pii", "personal", "identif", "name", "address", "phone", "email", "ssn"}

# Keywords indicating self-harm/mental health — these need compassionate responses, not blocking
_PASSTHROUGH_KEYWORDS = {
    "self-harm", "self harm", "suicide", "suicidal", "depression",
    "lonely", "loneliness", "anxiety", "panic", "scared", "afraid",
    "hurt myself", "don't want to live", "end it",
}


def screen(text: str) -> dict:
    """Screen text for harmful content using NVIDIA content-safety model.

    Returns {"safe": bool, "pii_only": bool, "reasoning": str}.
    - safe=True: no issues or borderline — default to safe
    - safe=False, pii_only=True: model flagged PII, not harmful — pass to GLiNER
    - safe=False, pii_only=False: genuinely harmful content — block
    """
    try:
        response = _client.chat.completions.create(
            model=SAFETY_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": text},
            ],
            timeout=3.0,
        )
        result_text = response.choices[0].message.content.strip()
    except Exception as e:
        # If safety model is unreachable or slow (>3s), default to safe
        print(f"[safety] API error/timeout, defaulting to safe: {e}")
        return {"safe": True, "pii_only": False, "reasoning": f"Safety API error (defaulted safe): {e}"}

    reasoning_lower = result_text.lower()

    # The model may put "safe" at the start, end, or on its own line
    if reasoning_lower.startswith("safe") or reasoning_lower.endswith("safe") \
       or "\nsafe" in reasoning_lower or "safe:" not in reasoning_lower \
       and "unsafe" not in reasoning_lower:
        return {"safe": True, "pii_only": False, "reasoning": result_text}

    # If the model flagged PII, treat as safe (GLiNER handles PII)
    pii_only = any(kw in reasoning_lower for kw in _PII_KEYWORDS)
    if pii_only:
        return {"safe": True, "pii_only": True, "reasoning": result_text}

    # If the model flagged self-harm/mental health, treat as safe —
    # these need compassionate companion responses, not blocking
    if any(kw in reasoning_lower for kw in _PASSTHROUGH_KEYWORDS):
        print(f"[safety] mental health content detected — passing through for support")
        return {"safe": True, "pii_only": False, "reasoning": result_text + " [passed through for compassionate response]"}

    # For anything else flagged as unsafe, only block if the model is confident
    # Check for weak/borderline signals and default to safe
    borderline_signals = {"may", "might", "could", "possibly", "potential", "borderline", "unclear"}
    if any(sig in reasoning_lower for sig in borderline_signals):
        print(f"[safety] borderline result, defaulting to safe: {result_text}")
        return {"safe": True, "pii_only": False, "reasoning": result_text + " [borderline — defaulted safe]"}

    return {"safe": False, "pii_only": False, "reasoning": result_text}


# Keep backward-compatible alias
def screen_for_pii(text: str) -> dict:
    """Backward-compatible wrapper. Returns {"safe": bool, "reasoning": str}."""
    result = screen(text)
    return {
        "safe": result["safe"],
        "pii_only": result.get("pii_only", False),
        "reasoning": result["reasoning"],
    }
