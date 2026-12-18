from deepeval.tracing import observe
from deepeval.tracing import update_current_trace
from deepeval.dataset import EvaluationDataset, Golden, get_current_golden
from utils.logger import get_logger
from agents.agent_instrumented import ( support_agent as _support_agent)
from metrics.metric_factory import ( get_tool_correctness_metric)
from config.model_config import judge_model
from deepeval.test_case import ToolCall
from config.report_config import get_report_config


logger = get_logger(__name__)

@observe(name="support_agent")
def support_agent(user_input: str):
    golden = get_current_golden()
    if golden and golden.expected_tools:
            update_current_trace(
                expected_tools= golden.expected_tools
            )
    return _support_agent( user_input)


def test_tool_correctness( tool_correctness_data):

    metric = get_tool_correctness_metric( judge_model)

# Convert json into golden- Because DeepEval's tracing APIs don't work directly with raw JSON.They expect golden object

    dataset = EvaluationDataset(
    goldens=[
        Golden(
            input=test["input"],
            expected_tools=[
                ToolCall(name=tool)
                for tool in test["expected_tools"]
            ]
        )
        for test in tool_correctness_data
    ]
    )

    for golden in dataset.evals_iterator(
        metrics=[metric],
        display_config=get_report_config()
    ):

        logger.info( f"Executing test: {golden.input}")

        response = support_agent( golden.input)

        logger.info( f"Response: {response}")