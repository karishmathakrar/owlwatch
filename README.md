# OwlWatch

An always-on AI companion that monitors elderly vitals via edge-based heart rate sensing, reasons about health risks using NVIDIA Nemotron models, and autonomously escalates to caregivers when something's wrong.

> [Read the full write-up on Medium](https://medium.com/@karishmath/building-owlwatch-agentic-ai-on-the-edge-for-elderly-care-1215a8a1531e)

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        Patient Interaction                          │
│   Microphone → Speech-to-Text → Pipeline → Text-to-Speech → Owl     │
│                                                          Avatar     │
└─────────────────────────┬───────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    Three-Tier Chat Pipeline                         │
│                                                                     │
│  Tier 1: PII Redaction (Edge)                                       │
│    └─ GLiNER (nvidia/gliner-pii) on Raspberry Pi                    │
│    └─ "I live on 140 Water St" → "I live on [ADDRESS]"              │
│                                                                     │
│  Tier 2: Deterministic Tool Routing (No LLM)                        │
│    └─ Keyword classifier → 5 categories (instant, zero latency)     │
│    └─ P1 health_concern  → HR + meds + RAG + risk + alert           │
│    └─ P2 emotional_distress → meds + RAG                            │
│    └─ P3 medication_related → meds only                             │
│    └─ P4 general_positive   → no tools                              │
│    └─ P5 general_neutral    → no tools                              │
│    └─ Results → caregiver dashboard only (never shown to patient)   │
│                                                                     │
│  Tier 3: Response Generation                                        │
│    └─ Nemotron Nano 8B — single call, warm empathetic response      │
│    └─ Response PII redaction (edge) before delivery                 │
└─────────────────────────────────────────────────────────────────────┘
                          │
              ┌───────────┼───────────┐
              ▼           ▼           ▼
┌───────────────┐ ┌─────────────┐ ┌──────────────┐
│   Patient     │ │  Caregiver  │ │   Pipeline   │
│  (Hologram)   │ │  Dashboard  │ │    Trace     │
│               │ │             │ │  (Debug)     │
│ Warm response │ │ HR + Mood   │ │ Full trace   │
│ only — no     │ │ Alerts w/   │ │ Reasoning    │
│ medical data  │ │ tool data   │ │ chains       │
│               │ │ RAG history │ │ Conversation │
│               │ │ Med comp.   │ │ log          │
└───────────────┘ └─────────────┘ └──────────────┘
```

## Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Companion LLM | Nemotron Nano 8B (`nvidia/llama-3.1-nemotron-nano-8b-v1`) | Sentiment analysis, response generation |
| Wellness Summary | Nemotron Ultra 253B (`nvidia/llama-3.1-nemotron-ultra-253b-v1`) | On-demand caregiver wellness report |
| PII Redaction | GLiNER (`nvidia/gliner-pii`) | On-device PII detection and redaction |
| Embeddings | NIM Embeddings (`nvidia/nv-embedqa-e5-v5`) | Patient history vectorization for RAG |
| Vector Search | FAISS (faiss-cpu) | Similarity search over 30-day patient history |
| Heart Rate | Polar Verity Sense via BLE | Real-time heart rate monitoring |
| Edge Device | Raspberry Pi 5 | GLiNER runs on-device for privacy |
| Dashboard | Flask + vanilla JS | Three views: patient, caregiver, debug |

## Project Structure

```
├── brain/                  # Backend AI logic
│   ├── agent.py            # Tool calling, risk assessment, alert generation
│   ├── companion.py        # Sentiment classification, message classifier, LLM calls
│   ├── config.py           # NVIDIA NIM API configuration
│   ├── gliner_service.py   # GLiNER PII redaction microservice (port 5001)
│   ├── medication.py       # Medication schedule and compliance tracking
│   ├── notify.py           # Alert notification system
│   ├── pipeline.py         # Message processing pipeline (redaction + trace)
│   ├── rag.py              # RAG: FAISS + NIM embeddings over patient history
│   ├── reasoning.py        # Chain-of-thought reasoning engine
│   ├── redact.py           # PII redaction client (calls GLiNER service)
│   ├── safety.py           # Safety guardrails and content filtering
│   └── generate_patient_history.py  # Synthetic 30-day patient data generator
├── pi/                     # Raspberry Pi frontend
│   ├── dashboard.py        # Flask app with three views (+ auto-SSL)
│   └── ble_hr.py           # Bluetooth LE heart rate monitor
├── avatar/                 # Hologram owl avatar assets
├── data/                   # Generated data (not committed)
│   └── patient_history/    # Created by generate_patient_history.py
└── start_all.sh            # Launch all services
```

## Setup

### Prerequisites

- Python 3.12+
- NVIDIA NIM API key
- Raspberry Pi 5 (for edge deployment) or any Linux/macOS/Windows machine
- OpenSSL (for HTTPS — needed by Web Speech API)

### Get an NVIDIA API Key

1. Go to [build.nvidia.com](https://build.nvidia.com)
2. Sign in or create an account
3. Navigate to any NIM model and click "Get API Key"
4. Copy the key (starts with `nvapi-`)

### Installation

```bash
# Clone the repo
git clone https://github.com/karishmathakrar/owlwatch.git
cd owlwatch

# Install dependencies
pip install -r brain/requirements.txt

# Set up API key
cp brain/.env.example brain/.env
# Edit brain/.env and paste your NVIDIA_NIM_API_KEY
```

### Generate Patient History

The RAG system needs synthetic patient data. Generate it with:

```bash
python brain/generate_patient_history.py
```

This creates 30 days of synthetic records in `data/patient_history/`.

### SSL Certificates

The dashboard auto-generates a self-signed SSL certificate on first run (required for microphone access via Web Speech API). Certificates are saved to `ssl/` and excluded from git.

To generate manually:

```bash
mkdir -p ssl
openssl req -x509 -newkey rsa:2048 -keyout ssl/key.pem -out ssl/cert.pem -days 365 -nodes -subj "/CN=localhost"
```

### Running

```bash
# Start all services (GLiNER + BLE monitor + dashboard)
bash start_all.sh

# Or start individually:
python brain/gliner_service.py    # Port 5001 — PII redaction
python pi/dashboard.py            # Port 5000 (HTTP) + 5443 (HTTPS)
python pi/ble_hr.py               # BLE heart rate monitor
```

### Accessing the Views

| View | URL | Audience |
|------|-----|----------|
| Pipeline Trace | `http://localhost:5000/` | Developers — full pipeline visibility |
| Caregiver Dashboard | `http://localhost:5000/caregiver` | Family — alerts, HR, mood, history |
| Hologram Avatar | `https://localhost:5443/avatar/hologram.html` | Patient — speech conversation |

## Raspberry Pi Operating Instructions

### Starting Fresh

```bash
ping pi-kt.local
ssh pi-kt@pi-kt.local
hostname -I
cd ~/owlwatch

# Kill any leftover processes
sudo pkill -f python
sleep 3

# Start GLiNER (takes ~3 minutes to load model)
nohup python brain/gliner_service.py > /tmp/gliner.log 2>&1 &
```

Wait 3 minutes, then verify:

```bash
cat /tmp/gliner.log
```

Once you see "Service ready on port 5001":

```bash
python pi/dashboard.py
```

In a second SSH window:

```bash
cd ~/owlwatch && python pi/ble_hr.py
```

### Restarting Bluetooth

```bash
kill %1
sudo systemctl restart bluetooth
sleep 2
python pi/ble_hr.py
```

### Restarting Dashboard

```bash
sudo fuser -k 5000/tcp
sudo fuser -k 5443/tcp
python pi/dashboard.py
```

### Shutting Down

```
ctrl+c
sudo shutdown now
```

Wait for lights to stop, then unplug power.

## Key Design Decisions

**PII never leaves the edge.** GLiNER runs on the Raspberry Pi. Raw text with personal information is redacted before any cloud API call. The conversation log, alerts, and RAG all operate on redacted text only.

**Tool results are for caregivers, not patients.** HR data, medication compliance, risk assessments, and historical patterns feed the caregiver dashboard. The patient only sees a warm, empathetic response with no medical jargon.

**No LLM in the tool-calling loop.** A keyword classifier instantly determines which tools to run. This eliminates LLM latency and hallucination risk from the routing decision. Nemotron Nano is used only for sentiment analysis (mood) and response generation.

**RAG adds zero latency to conversation.** The FAISS index is pre-built at startup. Vector lookup is instant. Historical insights appear on the caregiver dashboard without slowing the patient interaction.

## Disclaimer

OwlWatch is a personal project, not a medical device. It has not been evaluated by the FDA, is not HIPAA-compliant, and should not be used as a substitute for professional medical care or emergency services. If you deploy this for a family member, ensure you have their informed consent. This system is designed for care, not surveillance — it should only be used with the full knowledge and agreement of the person being monitored.

## License

[MIT](LICENSE)
