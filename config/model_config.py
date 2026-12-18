# config/model_config.py

from Deepeval_enterprise.config.env_config import LLM_MODEL, TEMPERATURE
from deepeval.models import OpenAIModel

judge_model = OpenAIModel(
    model=LLM_MODEL,
    temperature=TEMPERATURE
)