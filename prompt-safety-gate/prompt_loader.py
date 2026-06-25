import yaml
from pydantic import BaseModel
from typing import Any

class PromptConfig(BaseModel):
    version: float | str
    owner: str
    description: str
    model_settings: dict[str, Any]
    system_prompt: str
    few_shot_examples: list[dict[str, Any]] | None = None
    expected_output_schema: dict[str, Any] | None = None

    @classmethod
    def load(cls, path: str):
        with open(path, 'r') as f:
            data = yaml.safe_load(f)
        return cls(**data)

    def to_messages(self, user_input: str) -> list[dict]:
        return [{"role": "user", "content": user_input}]
