from typing import Protocol, Any

class ProviderError(Exception):
    pass

class Provider(Protocol):
    name: str

    def complete(self, system_prompt: str, messages: list[dict], model_settings: dict, response_schema: Any = None) -> str:
        ...
