from openai import OpenAI, OpenAIError
from typing import Any
from .base import Provider, ProviderError

class OpenAIProvider:
    name = "openai"

    def __init__(self):
        self.client = OpenAI()

    def complete(self, system_prompt: str, messages: list[dict], model_settings: dict, response_schema: Any = None) -> str:
        try:
            model = model_settings.get("model", "gpt-4o-mini")
            temperature = model_settings.get("temperature", 0.0)
            
            if response_schema:
                response = self.client.beta.chat.completions.parse(
                    model=model,
                    messages=[{"role": "system", "content": system_prompt}] + messages,
                    temperature=temperature,
                    response_format=response_schema
                )
                return response.choices[0].message.content
            else:
                response = self.client.chat.completions.create(
                    model=model,
                    messages=[{"role": "system", "content": system_prompt}] + messages,
                    temperature=temperature,
                    response_format={"type": "json_object"}
                )
                return response.choices[0].message.content
        except OpenAIError as e:
            raise ProviderError(f"OpenAI error: {e}")
