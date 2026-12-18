import os
from pathlib import Path
import pytest
from dotenv import load_dotenv
from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from utils.logger import get_logger
from utils.json_loader import JsonLoader
from metrics.metric_factory import get_task_completion_metric
from config.model_config import judge_model
from agents.agent_instrumented import support_agent
from config.framework_settings import PROJECT_ROOT
from config.report_config import get_report_config


logger = get_logger(__name__)

def test_task_completion(task_completion_data):
    test_cases = []
    for test in task_completion_data:
        user_input = test["input"]
        logger.info(f"Executing test: {user_input}")

        try:
            actual_output = support_agent(user_input)

        except Exception as e:
            logger.error(f"Agent execution failed: {e}")
            actual_output = ""

        logger.info(f"Response: {actual_output}")

        test_cases.append(
            LLMTestCase(
                input=user_input,
                actual_output=actual_output,
                expected_output=test["expected_output"]
            )
        )

    metric = get_task_completion_metric(judge_model)

    result = evaluate(
        test_cases=test_cases,
        metrics=[metric],
        display_config=get_report_config()
    )

    logger.info(result)