"""Generate 30 days of synthetic patient history for RAG indexing.

Produces structured daily records in data/patient_history/ with
conversation summaries, HR trends, medication compliance, and alerts.
Patterns are seeded deterministically so the demo is reproducible.

Usage:
    python -m brain.generate_patient_history
"""

import os
import random
from datetime import datetime, timedelta
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data" / "patient_history"

# --------------------------------------------------------------------------- #
# Patient profile (static)
# --------------------------------------------------------------------------- #

PROFILE = """\
PATIENT PROFILE
================================================================================
Age: 78 | Gender: Female | Living situation: Alone
Baseline HR: 72 bpm
Conditions: Hypertension, mild arthritis, early-stage memory concerns
Medications:
  - Lisinopril 10 mg  (8:00 AM)  — blood pressure
  - Metoprolol 25 mg  (8:00 AM)  — heart rate control
  - Acetaminophen 500 mg (1:00 PM) — arthritis pain
  - Donepezil 5 mg   (8:00 PM)  — memory support
Emergency contact: [PERSON] (daughter)
Primary care physician: [PERSON]
Pharmacy: [ORGANIZATION] on [ADDRESS]
"""

# --------------------------------------------------------------------------- #
# Scenario seeds — drive longitudinal patterns
# --------------------------------------------------------------------------- #

# Each day gets a scenario that shapes the narrative
SCENARIOS = [
    "good_day",         # positive mood, all meds taken, stable HR
    "lonely",           # mentions family, anxious, mild HR elevation
    "pain_flare",       # arthritis worse, frustrated, may miss meds
    "dizzy_episode",    # orthostatic dizziness, HR spike
    "good_day",
    "forgetful",        # forgot appointment, confused about day
    "good_day",
    "lonely",
    "pain_flare",
    "good_day",
    "dizzy_episode",    # recurring — establishes pattern
    "good_day",
    "lonely",
    "missed_meds",      # deliberately skipped, compliance drops
    "good_day",
    "good_day",
    "forgetful",
    "dizzy_episode",    # third occurrence — clear pattern
    "pain_flare",
    "missed_meds",      # compliance declining further
    "lonely",
    "good_day",
    "dizzy_episode",    # fourth occurrence
    "missed_meds",
    "good_day",
    "lonely",
    "pain_flare",
    "forgetful",
    "missed_meds",      # compliance now quite low
    "dizzy_episode",    # fifth — strong retrievable pattern
]

# --------------------------------------------------------------------------- #
# Templates for each scenario
# --------------------------------------------------------------------------- #

CONVO_TEMPLATES = {
    "good_day": [
        "Patient was in good spirits. Talked about watching birds from the window and enjoyed morning tea. No complaints today.",
        "Patient shared a pleasant memory about gardening. Said she slept well last night. No health concerns mentioned.",
        "Patient seemed cheerful. Mentioned enjoying a phone call with [PERSON]. Asked about the weather forecast.",
    ],
    "lonely": [
        "Patient asked when [PERSON] would visit next. Expressed feeling isolated. Said the house feels too quiet. Seemed anxious about being alone at night.",
        "Patient mentioned missing social activities. Asked if there were any community events nearby. Voice seemed subdued.",
        "Patient said she hasn't talked to anyone in two days except the companion. Wished [PERSON] would call more often.",
    ],
    "pain_flare": [
        "Patient complained about increased joint pain in her hands and knees. Said it was hard to open jars today. Frustrated about limitations.",
        "Patient reported arthritis pain worse than usual. Said she barely slept due to aching joints. Considered skipping her walk.",
        "Patient mentioned sharp pain in her right knee when climbing stairs. Asked if she should take extra medication.",
    ],
    "dizzy_episode": [
        "Patient reported feeling dizzy after standing up from the couch. Had to sit back down and wait for it to pass. Said this has happened before.",
        "Patient described a dizzy spell in the bathroom this morning. Grabbed the counter to steady herself. Worried about falling.",
        "Patient felt lightheaded after getting out of bed. Sat on the edge of the bed for several minutes. Mentioned seeing spots briefly.",
    ],
    "forgetful": [
        "Patient couldn't remember if she had taken her morning medication. Seemed confused about what day it was. Asked the same question twice during conversation.",
        "Patient forgot about a scheduled phone call with [PERSON]. Seemed frustrated with herself. Said she wrote things down but lost the note.",
        "Patient asked what day it was three times. Couldn't recall what she had for breakfast. Became quiet and withdrawn.",
    ],
    "missed_meds": [
        "Patient admitted she skipped her afternoon medication on purpose because it upset her stomach. Said she doesn't think it helps anyway.",
        "Patient said she forgot her evening medication last night and her morning dose today. Didn't seem concerned about it.",
        "Patient intentionally skipped medication, saying she's tired of taking so many pills. Expressed frustration with her daily routine.",
    ],
}

SENTIMENT_MAP = {
    "good_day": "positive",
    "lonely": "negative",
    "pain_flare": "negative",
    "dizzy_episode": "negative",
    "forgetful": "negative",
    "missed_meds": "negative",
}


def _hr_data(scenario: str, rng: random.Random) -> dict:
    """Generate HR stats conditioned on scenario."""
    base_avg = 72
    if scenario == "good_day":
        avg = base_avg + rng.randint(-3, 5)
        mn = avg - rng.randint(5, 10)
        mx = avg + rng.randint(5, 12)
        green, yellow, red = 95, 4, 1
        notable = "No notable events."
    elif scenario == "dizzy_episode":
        avg = base_avg + rng.randint(3, 8)
        mn = base_avg - rng.randint(5, 10)
        mx = rng.randint(92, 102)
        green, yellow, red = 82, 14, 4
        hour = rng.choice(["9:30 AM", "11:15 AM", "2:15 PM", "3:45 PM"])
        notable = f"Yellow/red zone spike at {hour} during dizziness episode — HR reached {mx} bpm."
    elif scenario == "pain_flare":
        avg = base_avg + rng.randint(2, 6)
        mn = base_avg - rng.randint(3, 8)
        mx = rng.randint(85, 95)
        green, yellow, red = 88, 10, 2
        notable = "Mild elevation correlated with reported pain and restlessness."
    elif scenario == "lonely":
        avg = base_avg + rng.randint(1, 5)
        mn = base_avg - rng.randint(4, 8)
        mx = rng.randint(82, 90)
        green, yellow, red = 90, 8, 2
        notable = "Slight elevation during afternoon — possibly anxiety-related."
    else:
        avg = base_avg + rng.randint(0, 4)
        mn = base_avg - rng.randint(5, 10)
        mx = rng.randint(80, 90)
        green, yellow, red = 92, 6, 2
        notable = "Minor fluctuations within expected range."

    return {"avg": avg, "min": mn, "max": mx,
            "green": green, "yellow": yellow, "red": red,
            "notable": notable}


def _med_data(scenario: str, day_num: int, rng: random.Random) -> dict:
    """Generate medication compliance conditioned on scenario and day."""
    meds = {
        "morning": {"meds": "Lisinopril, Metoprolol", "time": "8:00 AM"},
        "afternoon": {"meds": "Acetaminophen", "time": "1:00 PM"},
        "evening": {"meds": "Donepezil", "time": "8:00 PM"},
    }

    results = {}
    missed_count = 0

    if scenario == "good_day":
        for window, info in meds.items():
            offset = rng.randint(5, 30)
            results[window] = {
                "meds": info["meds"],
                "status": "confirmed",
                "confirmed_at": f"{info['time'].replace(':00', f':{offset:02d}')}",
            }
    elif scenario == "missed_meds":
        # Miss 1-2 windows
        missed_windows = rng.sample(list(meds.keys()), k=rng.randint(1, 2))
        for window, info in meds.items():
            if window in missed_windows:
                results[window] = {
                    "meds": info["meds"],
                    "status": "missed",
                    "confirmed_at": None,
                }
                missed_count += 1
            else:
                offset = rng.randint(5, 45)
                results[window] = {
                    "meds": info["meds"],
                    "status": "confirmed",
                    "confirmed_at": f"{info['time'].replace(':00', f':{offset:02d}')}",
                }
    elif scenario == "forgetful":
        # Usually takes morning late, may miss afternoon
        results["morning"] = {
            "meds": meds["morning"]["meds"],
            "status": "confirmed",
            "confirmed_at": f"9:{rng.randint(10, 55):02d} AM",
        }
        if rng.random() < 0.5:
            results["afternoon"] = {
                "meds": meds["afternoon"]["meds"],
                "status": "missed",
                "confirmed_at": None,
            }
            missed_count += 1
        else:
            results["afternoon"] = {
                "meds": meds["afternoon"]["meds"],
                "status": "confirmed",
                "confirmed_at": f"2:{rng.randint(10, 50):02d} PM",
            }
        results["evening"] = {
            "meds": meds["evening"]["meds"],
            "status": "confirmed",
            "confirmed_at": f"9:{rng.randint(0, 30):02d} PM",
        }
    else:
        # Normal — small chance of missing afternoon
        for window, info in meds.items():
            if window == "afternoon" and rng.random() < 0.15:
                results[window] = {
                    "meds": info["meds"],
                    "status": "missed",
                    "confirmed_at": None,
                }
                missed_count += 1
            else:
                offset = rng.randint(5, 35)
                results[window] = {
                    "meds": info["meds"],
                    "status": "confirmed",
                    "confirmed_at": f"{info['time'].replace(':00', f':{offset:02d}')}",
                }

    taken = 3 - missed_count
    pct = round(taken / 3 * 100)
    return {"windows": results, "taken": taken, "total": 3,
            "pct": pct, "missed": missed_count}


def _alerts(scenario: str, hr: dict, med: dict, rng: random.Random) -> list[str]:
    """Generate alert lines for the day."""
    alerts = []
    if scenario == "dizzy_episode":
        alerts.append(f"WARNING: Elevated HR {hr['max']} bpm during dizziness episode")
    if hr["red"] >= 3:
        alerts.append(f"WARNING: HR entered red zone ({hr['red']}% of readings)")
    if med["missed"] >= 1:
        windows = [w for w, d in med["windows"].items() if d["status"] == "missed"]
        alerts.append(f"INFO: {'and '.join(w.title() for w in windows)} medication missed")
    if med["missed"] >= 2:
        alerts.append("WARNING: Multiple medication windows missed today")
    if scenario == "forgetful":
        alerts.append("INFO: Patient showed signs of confusion or memory difficulty")
    if not alerts:
        alerts.append("No alerts generated today.")
    return alerts


def generate_day(day_num: int, date: datetime, scenario: str, rng: random.Random) -> str:
    """Generate a single day's record."""
    convo = rng.choice(CONVO_TEMPLATES[scenario])
    sentiment = SENTIMENT_MAP[scenario]
    hr = _hr_data(scenario, rng)
    med = _med_data(scenario, day_num, rng)
    alerts = _alerts(scenario, hr, med, rng)

    med_lines = []
    for window, data in med["windows"].items():
        status = data["status"]
        confirmed = f" at {data['confirmed_at']}" if data["confirmed_at"] else ""
        med_lines.append(f"  {window.title()} ({data['meds']}): {status}{confirmed}")

    return f"""\
DAY RECORD — {date.strftime('%Y-%m-%d')} (Day {day_num} of 30)
================================================================================

## Conversation Summary
{convo}
Sentiment: {sentiment}

## Heart Rate Trend
Average: {hr['avg']} bpm | Min: {hr['min']} | Max: {hr['max']}
Zone distribution: {hr['green']}% green, {hr['yellow']}% yellow, {hr['red']}% red
Notable: {hr['notable']}

## Medication Compliance
{chr(10).join(med_lines)}
Compliance rate: {med['pct']}% ({med['taken']} of {med['total']} windows)

## Alerts Generated
{chr(10).join('- ' + a for a in alerts)}
"""


def generate_all():
    """Generate profile + 30 daily records."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Write profile
    profile_path = DATA_DIR / "profile.txt"
    profile_path.write_text(PROFILE, encoding="utf-8")
    print(f"  {profile_path.name}")

    # Generate 30 days ending yesterday
    end_date = datetime(2026, 3, 17)
    start_date = end_date - timedelta(days=29)

    rng = random.Random(42)  # deterministic

    for i in range(30):
        day_num = i + 1
        date = start_date + timedelta(days=i)
        scenario = SCENARIOS[i]
        content = generate_day(day_num, date, scenario, rng)
        filename = f"day_{day_num:02d}_{date.strftime('%Y-%m-%d')}.txt"
        (DATA_DIR / filename).write_text(content, encoding="utf-8")
        print(f"  {filename}  ({scenario})")

    print(f"\nGenerated 31 files in {DATA_DIR}/")


if __name__ == "__main__":
    generate_all()
