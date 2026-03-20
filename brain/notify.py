import uuid
from datetime import datetime

# In-memory notifications store (accessible by Flask dashboard later)
notifications = []

# Optional callback for avatar speech queue (set by dashboard on startup)
on_notify = None


def _infer_severity(message: str) -> str:
    """Infer alert severity from message content."""
    lower = message.lower()
    critical_kw = ["emergency", "fall", "unresponsive", "chest pain", "not breathing",
                    "urgent", "critical", "heart attack", "stroke"]
    warning_kw = ["elevated", "anomaly", "unusual", "missed", "irregular",
                   "high heart rate", "low heart rate", "abnormal"]
    for kw in critical_kw:
        if kw in lower:
            return "critical"
    for kw in warning_kw:
        if kw in lower:
            return "warning"
    return "info"


def _recommend_action(severity: str, message: str) -> str:
    """Suggest a recommended action based on severity and message content."""
    lower = message.lower()
    if severity == "critical":
        if "fall" in lower:
            return "Call emergency services. Check on your loved one immediately."
        if "chest" in lower or "heart" in lower or "stroke" in lower:
            return "Call 911 immediately. Do not wait."
        return "Contact your loved one or their local emergency contact now."
    if severity == "warning":
        if "heart rate" in lower or "elevated" in lower:
            return "Monitor closely. If sustained, consider calling their doctor."
        if "missed" in lower:
            return "Try calling your loved one to check in."
        return "Keep monitoring. Follow up if the situation persists."
    return "No action needed. Logged for your records."


def send_notification(message: str, severity: str | None = None) -> str:
    """Log alert to console and store in memory. Returns a notification ID."""
    nid = uuid.uuid4().hex[:12]
    if severity is None:
        severity = _infer_severity(message)
    entry = {
        "id": nid,
        "message": message,
        "severity": severity,
        "action": _recommend_action(severity, message),
        "timestamp": datetime.now().isoformat(),
    }
    notifications.append(entry)
    print(f"[notify] ALERT ({severity}): {message}")
    if on_notify:
        on_notify(message)
    return nid


def get_notifications() -> list:
    """Return all stored notifications (for the dashboard)."""
    return list(notifications)
