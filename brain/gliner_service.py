"""GLiNER PII redaction microservice.

Runs independently from Flask on port 5001. Loads the GLiNER model once
at startup, then serves POST /redact requests.

Usage:
    python brain/gliner_service.py
"""

import json
import re
from flask import Flask, request, jsonify

app = Flask(__name__)

PII_LABELS = [
    "person", "phone_number", "email", "address",
    "social_security_number", "credit_card_number",
    "date_of_birth", "account_number", "passport_number",
]

THRESHOLD = 0.75
MIN_PERSON_LENGTH = 3

FALSE_POSITIVE_TERMS = {
    "healthcare provider", "health care provider", "medical provider",
    "doctor", "nurse", "caregiver", "paramedic", "pharmacist",
}

FALSE_POSITIVE_WORDS = {
    "i", "me", "my", "we", "us", "he", "she", "it", "they", "them",
    "you", "your", "hi", "hey", "hello", "dear", "ok", "okay", "yes",
    "no", "the", "a", "an", "is", "am", "are", "was", "were", "do",
}

_model = None


def _load_model():
    global _model
    from gliner import GLiNER
    print("[gliner] Loading GLiNER-PII model...")
    try:
        _model = GLiNER.from_pretrained("nvidia/gliner-pii", local_files_only=True)
    except Exception:
        _model = GLiNER.from_pretrained("nvidia/gliner-pii")
    print("[gliner] Model loaded.")


def _predict(text):
    """Run GLiNER prediction and return filtered, expanded entities."""
    raw_entities = _model.predict_entities(text, PII_LABELS, threshold=THRESHOLD)
    entities = [
        {"text": e["text"], "label": e["label"], "score": float(e["score"]),
         "start": e["start"], "end": e["end"]}
        for e in raw_entities
    ]

    # Filter false positives
    filtered = []
    for e in entities:
        if e["label"] == "person":
            t = e["text"].strip().lower()
            if t in FALSE_POSITIVE_WORDS or t in FALSE_POSITIVE_TERMS:
                continue
            if len(t) < MIN_PERSON_LENGTH:
                continue
            if len(set(t.replace(" ", ""))) <= 2:
                continue
        filtered.append(e)

    # Expand person entities to capture adjacent capitalized words (last names)
    expanded = []
    for ent in filtered:
        if ent["label"] == "person":
            start, end = ent["start"], ent["end"]
            remaining = text[end:]
            m = re.match(r"(\s+[A-Z][a-z]+)+", remaining)
            if m:
                end += len(m.group(0))
                ent = {**ent, "end": end, "text": text[start:end].strip()}
            expanded.append(ent)
        else:
            expanded.append(ent)

    # Sort descending by start position for replacement
    expanded.sort(key=lambda e: e["start"], reverse=True)

    # Build redacted text
    redacted = text
    for ent in expanded:
        placeholder = f"[{ent['label'].upper()}]"
        redacted = redacted[:ent["start"]] + placeholder + redacted[ent["end"]:]

    return {
        "redacted": redacted,
        "entities": [
            {"text": e["text"], "label": e["label"], "score": round(e["score"], 3)}
            for e in expanded
        ],
    }


@app.route("/redact", methods=["POST"])
def redact_endpoint():
    data = request.json
    text = data.get("text", "")
    if not text:
        return jsonify({"redacted": "", "entities": []})

    try:
        result = _predict(text)
        return jsonify(result)
    except Exception as e:
        print(f"[gliner] Prediction error: {e}")
        return jsonify({"redacted": text, "entities": [], "error": str(e)}), 500


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model_loaded": _model is not None})


if __name__ == "__main__":
    _load_model()
    print("[gliner] Service ready on port 5001")
    app.run(host="0.0.0.0", port=5001, debug=False)
