"""End-to-end test for both brain pipeline modes.

Run:
    python -m brain.test_pipeline
    python brain/test_pipeline.py
"""

import json
import sys
from pathlib import Path

# Allow running as `python brain/test_pipeline.py` from repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain.pipeline import process_event, process_companion


def test_monitor_mode():
    event = {
        "type": "heart_rate_anomaly",
        "severity": "high",
        "hr_now": 120,
        "baseline": 72,
        "trend": "rising",
        "duration_s": 300,
    }

    print("=== MONITOR MODE: Caregiver Alert ===")
    print(f"Input event: {json.dumps(event, indent=2)}\n")

    result = process_event(event)
    print(f"\nResult: {json.dumps(result, indent=2)}")
    return result


def test_companion_mode():
    prompts = [
        "I feel a little dizzy today.",
        "I'm scared, my chest feels tight.",
        "My name is Margaret Thompson and I live at 42 Oak Street. I feel unwell.",
    ]

    print("\n=== COMPANION MODE: Elderly Conversation ===")
    for prompt in prompts:
        print(f"\nElderly person: {prompt}")
        result = process_companion(prompt)
        if result["status"] == "ok":
            print(f"Companion: {result['response']}")
        else:
            print(f"Blocked: {result['reason']}")


def main():
    print("=== Elderly Care Co-Pilot — Brain Pipeline Test ===\n")
    test_monitor_mode()
    test_companion_mode()


if __name__ == "__main__":
    main()
