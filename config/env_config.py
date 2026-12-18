# config/env_config.py

import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    raise ValueError(
        "OPENAI_API_KEY is missing"
    )

LLM_MODEL = os.getenv(
    "LLM_MODEL",
    "gpt-4o-mini"
)

TEMPERATURE = float(
    os.getenv("TEMPERATURE", "0")
)

ENVIRONMENT = os.getenv(
    "ENVIRONMENT",
    "QA"
)