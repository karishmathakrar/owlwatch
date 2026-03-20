"""PII redaction via GLiNER microservice.

Calls the GLiNER service at http://localhost:5001/redact.
If the service is unavailable, skips redaction gracefully.
"""

import requests

GLINER_SERVICE_URL = "http://localhost:5001/redact"
GLINER_TIMEOUT = 10  # seconds


def warmup():
    """Check if GLiNER service is available."""
    try:
        resp = requests.get("http://localhost:5001/health", timeout=3)
        if resp.ok:
            print("[redact] GLiNER service is running on port 5001.")
        else:
            print("[redact] WARNING: GLiNER service returned unhealthy status.")
    except requests.ConnectionError:
        print("[redact] WARNING: GLiNER service not running on port 5001. PII redaction will be skipped.")
        print("[redact] Start it with: python brain/gliner_service.py")
    except Exception as e:
        print(f"[redact] WARNING: GLiNER health check failed: {e}")


def redact(text: str) -> dict:
    """Redact PII from text via the GLiNER microservice.

    If the service is unavailable or errors, returns text unredacted.
    """
    if not text or not text.strip():
        return {"redacted": text, "entities": []}

    try:
        resp = requests.post(
            GLINER_SERVICE_URL,
            json={"text": text},
            timeout=GLINER_TIMEOUT,
        )
        if resp.ok:
            data = resp.json()
            entities = data.get("entities", [])
            if entities:
                print(f"[redact] Found {len(entities)} PII entities via service")
            return {
                "redacted": data.get("redacted", text),
                "entities": entities,
            }
        else:
            print(f"[redact] *** WARNING: GLiNER service error {resp.status_code} — PII NOT REDACTED ***")
            return {"redacted": text, "entities": []}

    except requests.ConnectionError:
        print("[redact] *** WARNING: GLiNER service unavailable — PII NOT REDACTED ***")
        return {"redacted": text, "entities": []}
    except requests.Timeout:
        print(f"[redact] *** WARNING: GLiNER service timed out ({GLINER_TIMEOUT}s) — PII NOT REDACTED ***")
        return {"redacted": text, "entities": []}
    except Exception as e:
        print(f"[redact] *** WARNING: GLiNER call failed ({e}) — PII NOT REDACTED ***")
        return {"redacted": text, "entities": []}
