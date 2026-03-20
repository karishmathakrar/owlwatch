import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env from the brain/ directory
load_dotenv(Path(__file__).parent / ".env")

NVIDIA_NIM_API_KEY = os.environ["NVIDIA_NIM_API_KEY"]
NVIDIA_NIM_BASE_URL = "https://integrate.api.nvidia.com/v1"
