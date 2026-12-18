
from deepeval import evaluate
from deepeval.dataset import EvaluationDataset, Golden
from deepeval.test_case import LLMTestCase

from utils.logger import get_logger
from config.model_config import judge_model
from config.report_config import get_report_config

from agents.rag.legal_rag_agent import ask_legal_question
from metrics.metric_factory import get_faithfulness_metric


logger = get_logger(__name__)


def test_faithfulness(faithfulness_data):

    # 1. Initialize Faithfulness metric
    metric = get_faithfulness_metric(judge_model)

    # 2. Convert JSON test data into DeepEval Goldens
    dataset = EvaluationDataset(
        goldens=[
            Golden(
                input=test["input"],
                expected_output=test.get("expected_output", "")
            )
            for test in faithfulness_data
        ]
    )

    # 3. Execute RAG agent and construct actual test cases
    test_cases = []

    for golden in dataset.goldens:

        logger.info(f"Executing Faithfulness test: {golden.input}")

        response = ask_legal_question(golden.input)

        answer = response["answer"]
        retrieved_context = response["retrieval_context"]

        logger.info(f"Response: {answer}")
        logger.info(f"Retrieved context chunks: {len(retrieved_context)}")

        if not retrieved_context:
            raise AssertionError(
                f"No retrieval context returned for: {golden.input}"
            )

        test_case = LLMTestCase(
            input=golden.input,
            actual_output=answer,
            retrieval_context=retrieved_context
        )

        test_cases.append(test_case)

    # 4. Run DeepEval with the default evaluation report
    evaluation_result = evaluate(
        test_cases=test_cases,
        metrics=[metric],
        display_config=get_report_config()
    )

    # 5. Log individual metric results
    logger.info("========== FAITHFULNESS RESULTS ==========")

    for test_result in evaluation_result.test_results:

        logger.info(f"Test case: {test_result.name}")

        for metric_result in test_result.metrics_data:

            logger.info(f"Metric: {metric_result.name}")
            logger.info(f"Score: {metric_result.score}")
            logger.info(f"Threshold: {metric_result.threshold}")
            logger.info(f"Reason: {metric_result.reason}")
            logger.info(f"Success: {metric_result.success}")

    # 6. Make pytest fail if any evaluation fails
    failed_tests = [
        result for result in evaluation_result.test_results
        if not result.success
    ]

    assert not failed_tests, (
        f"Faithfulness evaluation failed for "
        f"{len(failed_tests)} test case(s)."
    )
