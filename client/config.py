"""Centralized environment configuration for Edge AI Parkinson client and gateway."""

import os
from pathlib import Path
from dotenv import load_dotenv

_ENV_PATH = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=_ENV_PATH)

HOST_URL: str = os.getenv("HOST_URL", "192.168.137.253").strip()

DEFAULT_SERVER_URL: str = os.getenv(
    "PI_URL", f"http://{HOST_URL}:5000/predict"
).strip()

