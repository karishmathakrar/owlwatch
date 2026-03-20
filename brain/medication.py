"""Medication reminder and compliance tracking for elderly care."""

import re
import time
import threading
from datetime import datetime

# Hardcoded medication schedule for demo
MEDICATION_SCHEDULE = [
    {"name": "Morning Medication", "hour": 8, "minute": 0},
    {"name": "Afternoon Medication", "hour": 14, "minute": 0},
    {"name": "Evening Medication", "hour": 20, "minute": 0},
]

REMINDER_WINDOW_MINUTES = 30  # Mark missed after 30 minutes

# In-memory compliance log: [{time, medication, status, confirmed_at}]
compliance_log = []

# Callbacks set by dashboard
on_reminder = None      # (msg) -> queue owl speech for single missed dose
on_missed_alert = None  # (msg) -> called when 3+ consecutive doses missed (sends caregiver alert)

# Track which doses have already been reminded today
_reminded_today = set()  # (date_str, medication_name)
_missed_alert_sent = False  # only send consecutive-missed alert once per session

_lock = threading.Lock()


def _today_str():
    return datetime.now().strftime("%Y-%m-%d")


# Demo preset: hardcoded statuses for a realistic-looking compliance table
_DEMO_STATUSES = {
    "Morning Medication": ("confirmed", "08:12:34"),
    "Afternoon Medication": ("missed", None),
    "Evening Medication": ("missed", None),
}


def _init_today_doses():
    """Ensure today's doses exist in the compliance log."""
    today = _today_str()
    with _lock:
        existing = {(e["date"], e["medication"]) for e in compliance_log}
        for sched in MEDICATION_SCHEDULE:
            key = (today, sched["name"])
            if key not in existing:
                demo = _DEMO_STATUSES.get(sched["name"], ("pending", None))
                compliance_log.append({
                    "date": today,
                    "time": f"{sched['hour']:02d}:{sched['minute']:02d}",
                    "medication": sched["name"],
                    "status": demo[0],
                    "confirmed_at": demo[1],
                })


def check_and_remind():
    """Check if any medication is due now and send reminder. Called periodically."""
    _init_today_doses()
    now = datetime.now()
    today = _today_str()

    for sched in MEDICATION_SCHEDULE:
        dose_time_minutes = sched["hour"] * 60 + sched["minute"]
        now_minutes = now.hour * 60 + now.minute
        key = (today, sched["name"])

        # Is it time for this dose? (within 0-1 minute of scheduled time)
        if now_minutes == dose_time_minutes and key not in _reminded_today:
            _reminded_today.add(key)
            msg = f"It's time for your {sched['name'].lower()}. Please remember to take it."
            print(f"[medication] Reminder: {msg}")
            if on_reminder:
                on_reminder(msg)

        # Check for missed doses (past the reminder window)
        if now_minutes > dose_time_minutes + REMINDER_WINDOW_MINUTES:
            with _lock:
                for entry in compliance_log:
                    if (entry["date"] == today
                            and entry["medication"] == sched["name"]
                            and entry["status"] == "pending"):
                        entry["status"] = "missed"
                        print(f"[medication] Marked {sched['name']} as MISSED")
                        # Queue owl reminder for single missed dose
                        if on_reminder:
                            on_reminder(
                                f"It looks like you might have missed your {sched['name'].lower()}. "
                                "Would you like a reminder of what to take?"
                            )

    # Check for consecutive missed doses → caregiver alert
    _check_consecutive_missed()


def _check_consecutive_missed():
    """If 3+ consecutive doses are missed, trigger caregiver alert."""
    global _missed_alert_sent
    if _missed_alert_sent:
        return  # only alert once per session

    today = _today_str()
    with _lock:
        today_entries = [e for e in compliance_log if e["date"] == today]
        missed_count = sum(1 for e in today_entries if e["status"] == "missed")

    if missed_count >= 3:
        _missed_alert_sent = True
        print(f"[medication] {missed_count} consecutive missed doses — sending caregiver alert")
        if on_missed_alert:
            on_missed_alert(
                f"Patient has missed {missed_count} medication doses today. "
                "Please check in and ensure they take their medications."
            )
        if on_reminder:
            on_reminder(
                "It looks like you might have missed some of your medications. "
                "Would you like a reminder of what to take?"
            )


def confirm_medication(user_message: str) -> bool:
    """Check if user message confirms taking medication. Returns True if confirmed."""
    patterns = [
        r"\b(took|taken|had)\b.*(medi|pill|tablet|dose|drug)",
        r"\b(yes|yeah|yep|yup)\b.*(took|taken|medi|pill)",
        r"\btook (it|them|my)\b",
        r"\b(i|i've|ive)\s+(took|taken|had)\s+(it|them|my)",
        r"\byes\s+i\s+(did|took|have)\b",
        r"\balready\s+(took|taken|had)\b",
    ]
    lower = user_message.lower()
    for pattern in patterns:
        if re.search(pattern, lower):
            return _mark_confirmed()
    return False


def _mark_confirmed() -> bool:
    """Mark the most recent pending dose as confirmed."""
    now = datetime.now()
    today = _today_str()
    _init_today_doses()

    with _lock:
        # Find the most recent pending dose for today
        for entry in reversed(compliance_log):
            if entry["date"] == today and entry["status"] == "pending":
                entry["status"] = "confirmed"
                entry["confirmed_at"] = now.strftime("%H:%M:%S")
                print(f"[medication] Confirmed: {entry['medication']}")
                return True
    return False


def get_today_status() -> list:
    """Return today's medication compliance status."""
    _init_today_doses()
    today = _today_str()
    with _lock:
        return [e for e in compliance_log if e["date"] == today]


def get_compliance_log() -> list:
    """Return the full compliance log."""
    with _lock:
        return list(compliance_log)


def start_reminder_loop():
    """Start a background thread that checks medication times every 30 seconds."""
    def _loop():
        while True:
            try:
                check_and_remind()
            except Exception as e:
                print(f"[medication] reminder loop error: {e}")
            time.sleep(30)

    t = threading.Thread(target=_loop, daemon=True)
    t.start()
    print("[medication] Reminder loop started (checking every 30s)")
