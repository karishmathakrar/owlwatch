import json
from openai import OpenAI
from brain.config import NVIDIA_NIM_API_KEY, NVIDIA_NIM_BASE_URL

REASONING_MODEL = "nvidia/llama-3.3-nemotron-super-49b-v1"

SYSTEM_PROMPT = (
    "You are an elderly care assistant. Given a JSON object describing a health "
    "anomaly event from a wearable sensor, produce a concise, clear SMS alert for "
    "the caregiver. Include: what happened, severity, and a recommended action. "
    "Keep it under 160 characters if possible. Do NOT use names — refer to "
    "'your loved one'. Reply with ONLY the alert text, no explanation or breakdown."
)

_client = OpenAI(base_url=NVIDIA_NIM_BASE_URL, api_key=NVIDIA_NIM_API_KEY)


def generate_alert(event: dict) -> str:
    """Generate a caregiver SMS alert from an anomaly event."""
    try:
        response = _client.chat.completions.create(
            model=REASONING_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(event)},
            ],
        )
        return response.choices[0].message.content.strip().strip("\"'")
    except Exception as e:
        print(f"[reasoning] Nemotron API error: {e}")
        return f"Health alert: {event.get('type', 'anomaly')} detected — please check on your loved one."
