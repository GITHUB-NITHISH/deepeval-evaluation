# DeepEval Enterprise Task Completion

A pytest project for evaluating the instrumented ShopEasy agent with
DeepEval's `TaskCompletionMetric`. Both the agent and the judge use OpenAI.

## Setup

Requires Python 3.11 or newer.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[test,default-agent]"
Copy-Item .env.example .env
```

Set `OPENAI_API_KEY` in `.env`. The agent and judge default to `gpt-4o-mini`;
override them with `DEEPEVAL_AGENT_MODEL` and `DEEPEVAL_JUDGE_MODEL`.
`DEEPEVAL_TASK_COMPLETION_THRESHOLD` can also be overridden. Never commit
`.env` or share its API key.

## Run the Task Completion test

From this directory:

```powershell
python -m pytest
```

Each prompt in `testdata/input_prompts.json` is passed to the OpenAI-powered
agent and evaluated with Task Completion only. This integration test requires
network access and uses OpenAI API quota.

## Layout

- `agent_instrumented.py` defines the OpenAI-powered agent and DeepEval tracing.
- `mcp_server.py` provides the local shipping-options tool.
- `testdata/input_prompts.json` stores the prompts evaluated by the test.
- `tests/test_task_completion.py` runs one pytest case per prompt.

Add or edit prompts in the JSON file without changing the test code.
