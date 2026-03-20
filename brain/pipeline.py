import time
from brain.companion import classify_sentiment
from brain.redact import redact


def process_message(user_input: str, history: list | None = None) -> dict:
    """Process a user message through the pipeline.

    Flow: raw input → GLiNER redaction (edge) → sentiment classification
    Returns redacted text, sentiment, and trace. The agent call happens
    in the dashboard handler (so sentiment can run in parallel with it).
    """
    t_start = time.perf_counter()
    trace = []

    # Step 1: Raw input
    trace.append({
        "step": "Raw Input (Edge)",
        "detail": user_input,
        "status": "info",
    })

    # Step 2: GLiNER PII redaction (edge)
    input_redacted = redact(user_input)
    redacted_text = input_redacted["redacted"]
    if input_redacted["entities"]:
        print(f"[pipeline/redact] PII stripped: {redacted_text}")
        trace.append({
            "step": "GLiNER PII Redaction (Edge)",
            "detail": input_redacted["entities"],
            "redacted": redacted_text,
            "status": "pii_found",
        })
    else:
        print("[pipeline/redact] no PII found")
        trace.append({
            "step": "GLiNER PII Redaction (Edge)",
            "detail": "No PII entities detected — input is clean",
            "status": "safe",
        })

    t_total = time.perf_counter() - t_start
    print(f"[pipeline/redact] {t_total:.1f}s")

    return {
        "status": "ok",
        "input_redacted": redacted_text,
        "redacted_entities": input_redacted["entities"],
        "trace": trace,
    }
