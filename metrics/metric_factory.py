# metrics\metric_factory.py

from deepeval.metrics import (
    TaskCompletionMetric,
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    HallucinationMetric,
    ToolCorrectnessMetric
)

from config.metric_config import *

def get_task_completion_metric(model):

    return TaskCompletionMetric(
        threshold=METRIC_THRESHOLDS["task_completion"],
        model=model,
        include_reason=True
    )

def get_answer_relevancy_metric(model):
    return AnswerRelevancyMetric(
        threshold=METRIC_THRESHOLDS["answer_relevancy"],
        model=model,
        include_reason=True
    )

def get_faithfulness_metric(model):
    return FaithfulnessMetric(
        threshold=METRIC_THRESHOLDS["faithfulness"],
        model=model,
        include_reason=True
    )

def get_hallucination_metric(model):
    return HallucinationMetric(
        threshold=METRIC_THRESHOLDS["hallucination"],
        model=model,
        include_reason=True
    )

def get_tool_correctness_metric(model):
    return ToolCorrectnessMetric(
        threshold=METRIC_THRESHOLDS["tool_correctness"],
        model=model,
        include_reason=True
    )