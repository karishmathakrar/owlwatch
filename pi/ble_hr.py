"""BLE heart-rate streamer for Polar Verity Sense.

Connects via bleak, streams HR every second, computes a rolling baseline,
classifies status (green/yellow/red), POSTs to the Flask dashboard, and
triggers brain alerts on red/urgent events.

Run:
    python pi/ble_hr.py
"""

import asyncio
import sys
import time
import json
from pathlib import Path
from collections import deque

import requests
from bleak import BleakClient

# Allow imports from repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ── Configuration ────────────────────────────────────────────────────────────

POLAR_MAC = "24:AC:AC:0C:35:9E"

# BLE Heart Rate Measurement characteristic (standard UUID)
HR_MEASUREMENT_UUID = "00002a37-0000-1000-8000-00805f9b34fb"

DASHBOARD_URL = "http://localhost:5000"

BASELINE_WINDOW_S = 120   # rolling baseline window in seconds
YELLOW_THRESHOLD = 20     # HR above baseline + this → yellow
RED_THRESHOLD = 40        # HR above baseline + this → red
RED_SUSTAIN_S = 30        # red must be sustained for this many seconds

# ── State ────────────────────────────────────────────────────────────────────

hr_history = deque()       # (timestamp, hr) tuples for baseline computation
red_start_time = None      # when did the red zone begin (None = not in red)
alert_sent = False         # have we already triggered an alert for this red episode
dashboard_down = False     # suppress repeated POST failure messages


def compute_baseline():
    """Compute the rolling average HR over the baseline window."""
    if not hr_history:
        return 72  # default until we have data
    now = time.time()
    cutoff = now - BASELINE_WINDOW_S
    # Remove old entries
    while hr_history and hr_history[0][0] < cutoff:
        hr_history.popleft()
    if not hr_history:
        return 72
    return sum(hr for _, hr in hr_history) / len(hr_history)


def classify(hr_now, baseline):
    """Return (status, severity) based on current HR vs baseline."""
    delta = hr_now - baseline
    if delta >= RED_THRESHOLD:
        return "red", "high"
    elif delta >= YELLOW_THRESHOLD:
        return "yellow", "medium"
    else:
        return "green", "normal"


def post_hr_update(hr_now, baseline, status):
    """POST current HR state to the Flask dashboard."""
    global dashboard_down
    try:
        requests.post(
            f"{DASHBOARD_URL}/api/hr",
            json={"hr_now": hr_now, "baseline": round(baseline), "status": status},
            timeout=2,
        )
        if dashboard_down:
            print("\n[ble] Dashboard connection restored.")
            dashboard_down = False
    except requests.RequestException as e:
        if not dashboard_down:
            print(f"\n[ble] Dashboard POST failed: {e}")
            dashboard_down = True


def trigger_alert(hr_now, baseline, duration_s):
    """Send a heart-rate anomaly event through the brain pipeline."""
    from brain.pipeline import process_event

    event = {
        "type": "heart_rate_anomaly",
        "severity": "high",
        "hr_now": hr_now,
        "baseline": round(baseline),
        "trend": "rising",
        "duration_s": duration_s,
    }
    print(f"\n[ble] TRIGGERING ALERT: {json.dumps(event)}")
    result = process_event(event)
    print(f"[ble] Alert result: {json.dumps(result, indent=2)}\n")


def handle_hr(hr_now):
    """Process a new HR reading: update baseline, classify, post, alert."""
    global red_start_time, alert_sent

    now = time.time()
    hr_history.append((now, hr_now))
    baseline = compute_baseline()
    status, severity = classify(hr_now, baseline)

    # Track sustained red
    if status == "red":
        if red_start_time is None:
            red_start_time = now
            alert_sent = False
        duration = now - red_start_time
        if duration >= RED_SUSTAIN_S and not alert_sent:
            trigger_alert(hr_now, baseline, int(duration))
            alert_sent = True
    else:
        red_start_time = None
        alert_sent = False

    # Console output
    marker = {"green": ".", "yellow": "!", "red": "!!!"}[status]
    print(
        f"[ble] HR={hr_now} bpm | baseline={baseline:.0f} | "
        f"status={status.upper()} {marker}",
        end="\r",
    )

    # POST to dashboard
    post_hr_update(hr_now, baseline, status)


# ── BLE callback & main loop ────────────────────────────────────────────────

def hr_notification_handler(sender, data: bytearray):
    """Parse the BLE Heart Rate Measurement characteristic value."""
    flags = data[0]
    # Bit 0 of flags: 0 = HR is uint8 in byte 1, 1 = HR is uint16 in bytes 1-2
    if flags & 0x01:
        hr_value = int.from_bytes(data[1:3], byteorder="little")
    else:
        hr_value = data[1]
    handle_hr(hr_value)


async def main():
    print(f"[ble] Connecting to Polar Verity Sense at {POLAR_MAC}...")
    async with BleakClient(POLAR_MAC) as client:
        print(f"[ble] Connected: {client.is_connected}")
        print(f"[ble] Streaming HR (baseline window={BASELINE_WINDOW_S}s)...")
        print(f"[ble] Thresholds: yellow=+{YELLOW_THRESHOLD}, red=+{RED_THRESHOLD} (sustained {RED_SUSTAIN_S}s)")
        print()

        await client.start_notify(HR_MEASUREMENT_UUID, hr_notification_handler)

        # Keep running until Ctrl+C
        try:
            while True:
                await asyncio.sleep(1)
        except asyncio.CancelledError:
            pass
        finally:
            await client.stop_notify(HR_MEASUREMENT_UUID)
            print("\n[ble] Disconnected.")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n[ble] Stopped.")
