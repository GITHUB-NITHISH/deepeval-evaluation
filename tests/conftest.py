from pathlib import Path
import pytest
import os
from config.framework_settings import PROJECT_ROOT
from dotenv import load_dotenv
from utils.json_loader import JsonLoader

load_dotenv(PROJECT_ROOT / ".env")
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT","1")

def pytest_sessionstart(session):
    if not os.getenv("OPENAI_API_KEY"):
        pytest.exit(
            "OPENAI_API_KEY missing"
        )

@pytest.fixture(scope="module")
def task_completion_data():
    return JsonLoader.load(
        PROJECT_ROOT / "dataset" / "goldens" / "task_completion.json"
    )

@pytest.fixture(scope="module")
def tool_correctness_data():
    return JsonLoader.load(
        PROJECT_ROOT / "dataset" / "goldens" / "tool_correctness.json"
    )

@pytest.fixture(scope="module")
def faithfulness_data():
    return JsonLoader.load(
        PROJECT_ROOT / "dataset" / "goldens" / "faithfulness.json"
    )