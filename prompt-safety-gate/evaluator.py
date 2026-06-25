"""
LLM-as-judge scorer for two of Phase 3's scoring dimensions: summary
relevance and next-action usefulness. Schema validity, latency, and cost are
scored deterministically elsewhere (the regression runner) - this module
exists only for the two dimensions that genuinely need a model's judgment
rather than a rule.

Design decisions:
- The judge only ever sees ONE candidate output per call. Baseline and
  candidate outputs for the same case are scored in two separate calls with
  no knowledge of each other - never shown side-by-side - so the judge
  can't anchor on "which one looks better" and inject a comparative bias
  into what is supposed to be an absolute 1-5 score.
- The judge model defaults to a different provider/family (OpenAI GPT-4o)
  than whatever's under test (Anthropic Claude by default in
  prompts/crm_summary/v1.yaml), to reduce self-preference bias.
- Schema-invalid outputs are never sent to the judge - they're already a
  hard fail upstream, and spending judge tokens to score them is wasted
  money for a verdict the regression runner ignores anyway.
- Judge calls are cached by (case_id, prompt_version, output_hash) so
  re-running the suite on unchanged cases doesn't re-spend judge tokens.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from pydantic import ValidationError

from judge_schema import JudgeScore
from prompt_loader import PromptConfig
from providers import PROVIDERS
from providers.base import Provider, ProviderError
from schemas import CRMSummary, RunResult


class JudgeCache:
    """Tiny JSON-file-backed cache. Not built for concurrency - the CI
    runner (Phase 5) is sequential per PR, so this is intentionally simple
    rather than a real key-value store. Pass no path to keep it in-memory
    only (e.g. within a single test run)."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self._store: dict[str, dict] = {}
        if self.path and self.path.exists():
            self._store = json.loads(self.path.read_text())

    def get(self, key: str) -> Optional[dict]:
        return self._store.get(key)

    def set(self, key: str, value: dict) -> None:
        self._store[key] = value
        if self.path:
            self.path.write_text(json.dumps(self._store, indent=2))


def make_cache_key(case_id: str, prompt_version: str, output: CRMSummary) -> str:
    """Cache key = which test case + which prompt version + a hash of the
    EXACT output produced. If the same prompt version produces a different
    output on a re-run (non-zero temperature, model update, etc.), that's a
    different cache key on purpose - we want a fresh judge score, not a
    stale one applied to text the judge never actually saw."""
    output_json = output.model_dump_json(exclude_none=False)
    output_hash = hashlib.sha256(output_json.encode()).hexdigest()[:16]
    return f"{case_id}:{prompt_version}:{output_hash}"


@dataclass
class JudgeRunResult:
    cache_key: Optional[str]
    from_cache: bool
    provider_name: str
    model_name: str
    latency_ms: float
    raw_output: str
    parsed: Optional[JudgeScore]
    error: Optional[str]


def _build_provider(provider_name: str) -> Provider:
    if provider_name not in PROVIDERS:
        raise ValueError(f"unknown provider {provider_name!r}")
    return PROVIDERS[provider_name]()


def _format_judge_input(original_note: str, summary: str, next_action: str) -> str:
    return (
        "ORIGINAL CUSTOMER NOTE:\n"
        f"{original_note}\n\n"
        "CANDIDATE SUMMARY:\n"
        f"{summary}\n\n"
        "CANDIDATE NEXT ACTION:\n"
        f"{next_action}"
    )


def _extract_json(raw_output: str) -> dict:
    raw_output = raw_output.strip()
    try:
        return json.loads(raw_output)
    except json.JSONDecodeError:
        pass
    start, end = raw_output.find("{"), raw_output.rfind("}")
    if start != -1 and end != -1 and end > start:
        return json.loads(raw_output[start : end + 1])
    raise json.JSONDecodeError("no JSON object found in judge output", raw_output, 0)


def score_output(
    judge_config: PromptConfig,
    original_note: str,
    summary: str,
    next_action: str,
    provider: Provider | None = None,
    cache: JudgeCache | None = None,
    cache_key: str | None = None,
) -> JudgeRunResult:
    """Score a single candidate output on summary relevance and next-action
    usefulness. Pass `cache` + `cache_key` (see make_cache_key) to skip
    re-scoring outputs that haven't changed since the last run."""
    if cache is not None and cache_key is not None:
        cached = cache.get(cache_key)
        if cached is not None:
            try:
                parsed = JudgeScore(**cached["parsed"]) if cached["parsed"] else None
            except ValidationError:
                parsed = None
            return JudgeRunResult(
                cache_key=cache_key,
                from_cache=True,
                provider_name=cached["provider_name"],
                model_name=cached["model_name"],
                latency_ms=0.0,
                raw_output=cached["raw_output"],
                parsed=parsed,
                error=cached.get("error"),
            )

    if provider is None:
        provider_name = judge_config.model_settings["provider"]
        provider = _build_provider(provider_name)
    else:
        provider_name = provider.name

    user_input = _format_judge_input(original_note, summary, next_action)
    messages = judge_config.to_messages(user_input)

    start = time.perf_counter()
    try:
        raw_output = provider.complete(
            system_prompt=judge_config.system_prompt,
            messages=messages,
            model_settings=judge_config.model_settings,
            response_schema=JudgeScore
        )
    except ProviderError as e:
        return JudgeRunResult(
            cache_key=cache_key,
            from_cache=False,
            provider_name=provider_name,
            model_name=judge_config.model_settings.get("name", "unknown"),
            latency_ms=(time.perf_counter() - start) * 1000,
            raw_output="",
            parsed=None,
            error=f"provider error: {e}",
        )
    latency_ms = (time.perf_counter() - start) * 1000

    try:
        parsed_json = _extract_json(raw_output)
        parsed = JudgeScore(**parsed_json)
        result = JudgeRunResult(
            cache_key=cache_key,
            from_cache=False,
            provider_name=provider_name,
            model_name=judge_config.model_settings.get("name", "unknown"),
            latency_ms=latency_ms,
            raw_output=raw_output,
            parsed=parsed,
            error=None,
        )
    except (json.JSONDecodeError, ValidationError) as e:
        result = JudgeRunResult(
            cache_key=cache_key,
            from_cache=False,
            provider_name=provider_name,
            model_name=judge_config.model_settings.get("name", "unknown"),
            latency_ms=latency_ms,
            raw_output=raw_output,
            parsed=None,
            error=f"judge schema violation: {e}",
        )

    if cache is not None and cache_key is not None:
        cache.set(
            cache_key,
            {
                "provider_name": result.provider_name,
                "model_name": result.model_name,
                "raw_output": result.raw_output,
                "parsed": result.parsed.model_dump() if result.parsed else None,
                "error": result.error,
            },
        )

    return result


def score_run_result(
    judge_config: PromptConfig,
    original_note: str,
    run_result: RunResult,
    case_id: str,
    provider: Provider | None = None,
    cache: JudgeCache | None = None,
) -> JudgeRunResult:
    """Convenience wrapper: judge a runner.RunResult directly. Refuses to
    judge a schema-invalid output on purpose - see module docstring."""
    if run_result.parsed is None:
        raise ValueError(
            "refusing to judge a schema-invalid output - it's already a hard "
            "fail upstream; judging it would spend tokens on a verdict the "
            "regression runner ignores anyway"
        )
    cache_key = (
        make_cache_key(case_id, run_result.prompt_version, run_result.parsed)
        if cache is not None
        else None
    )
    return score_output(
        judge_config,
        original_note=original_note,
        summary=run_result.parsed.summary,
        next_action=run_result.parsed.next_action,
        provider=provider,
        cache=cache,
        cache_key=cache_key,
    )
