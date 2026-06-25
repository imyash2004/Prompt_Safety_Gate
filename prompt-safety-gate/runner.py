import json
import time
import argparse
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Any
from datetime import datetime
import os

from schemas import CRMSummary, RunResult
from prompt_loader import PromptConfig
from evaluator import score_run_result, JudgeCache
from main import client
from report import run_auto_report

def run_evaluation(prompt_file: str, limit=85):
    # Load dataset
    dataset_path = Path("support_notes_dataset_v1.jsonl")
    records = []
    with open(dataset_path, 'r') as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
                
    # Load Prompts
    candidate_config = PromptConfig.load(prompt_file)
    judge_config = PromptConfig.load("prompts/judge_v1.yaml")
    
    cache = JudgeCache("judge_cache.json")
    
    records_to_run = records[:limit]
    
    print(f"Running evaluation on {len(records_to_run)} records using model {candidate_config.model_settings.get('model', 'gpt-4o-mini')}...")
    
    # Store results for saving
    run_report = {
        "timestamp": datetime.utcnow().isoformat(),
        "prompt_version": str(candidate_config.version),
        "prompt_file": prompt_file,
        "total_cases": len(records_to_run),
        "metrics": {
            "schema_validity_percent": 0.0,
            "sentiment_match_percent": 0.0,
            "urgency_match_percent": 0.0,
            "avg_latency_ms": 0.0,
            "avg_relevance_score": 0.0,
            "avg_usefulness_score": 0.0
        },
        "case_results": []
    }

    schema_valid_count = 0
    sentiment_match_count = 0
    urgency_match_count = 0
    total_latency = 0.0
    total_relevance = 0
    total_usefulness = 0
    judged_cases = 0
    judge_error_count = 0
    judge_errors = []

    for record in records_to_run:
        print(f"\nEvaluating Case: {record['id']}")
        
        note = record['input']
        expected = record['expected']
        
        system_prompt = candidate_config.system_prompt
        if candidate_config.few_shot_examples:
            system_prompt += "\n\nExamples:\n"
            for ex in candidate_config.few_shot_examples:
                system_prompt += f"Input: {ex['input']}\nOutput: {json.dumps(ex['output'])}\n\n"
        
        start = time.perf_counter()
        try:
            response = client.beta.chat.completions.parse(
                model=candidate_config.model_settings.get("model", "gpt-4o-mini"),
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": note}
                ],
                temperature=candidate_config.model_settings.get("temperature", 0.2),
                response_format=CRMSummary
            )
            parsed = response.choices[0].message.parsed
            raw = response.choices[0].message.content
        except Exception as e:
            parsed = None
            raw = str(e)
            
        latency = (time.perf_counter() - start) * 1000
        total_latency += latency
        
        run_result = RunResult(
            prompt_version=str(candidate_config.version),
            parsed=parsed,
            latency_ms=latency,
            raw_output=raw
        )
        
        case_data = {
            "case_id": record['id'],
            "latency_ms": latency,
            "schema_valid": False,
            "sentiment_match": False,
            "urgency_match": False,
            "relevance_score": None,
            "usefulness_score": None,
            "judge_reasoning": None
        }

        if parsed is not None:
            schema_valid_count += 1
            case_data["schema_valid"] = True
            
            if parsed.sentiment == expected['sentiment']:
                sentiment_match_count += 1
                case_data["sentiment_match"] = True
                
            if parsed.urgency == expected['urgency']:
                urgency_match_count += 1
                case_data["urgency_match"] = True
                
            # LLM-as-a-judge
            judge_res = score_run_result(
                judge_config=judge_config,
                original_note=note,
                run_result=run_result,
                case_id=record['id'],
                cache=cache
            )
            if judge_res.parsed:
                judged_cases += 1
                relevance = judge_res.parsed.summary_relevance
                usefulness = judge_res.parsed.next_action_usefulness
                
                total_relevance += relevance
                total_usefulness += usefulness
                
                case_data["relevance_score"] = relevance
                case_data["usefulness_score"] = usefulness
                case_data["judge_reasoning"] = judge_res.parsed.reasoning
            else:
                judge_error_count += 1
                judge_errors.append(f"Case {record['id']}: {judge_res.error}")

        run_report["case_results"].append(case_data)

    # Calculate Aggregate Metrics
    n = len(records_to_run)
    run_report["metrics"]["schema_validity_percent"] = (schema_valid_count / n) * 100 if n > 0 else 0
    run_report["metrics"]["sentiment_match_percent"] = (sentiment_match_count / n) * 100 if n > 0 else 0
    run_report["metrics"]["urgency_match_percent"] = (urgency_match_count / n) * 100 if n > 0 else 0
    run_report["metrics"]["avg_latency_ms"] = total_latency / n if n > 0 else 0
    run_report["metrics"]["avg_relevance_score"] = total_relevance / judged_cases if judged_cases > 0 else 0
    run_report["metrics"]["avg_usefulness_score"] = total_usefulness / judged_cases if judged_cases > 0 else 0

    # Save to evals directory
    os.makedirs("evals", exist_ok=True)
    timestamp_str = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    output_filename = f"evals/run_v{candidate_config.version}_{timestamp_str}.json"
    
    with open(output_filename, 'w') as f:
        json.dump(run_report, f, indent=2)

    print(f"\n--- Aggregate Metrics ---")
    print(f"Schema Validity: {run_report['metrics']['schema_validity_percent']}%")
    print(f"Sentiment Match: {run_report['metrics']['sentiment_match_percent']}%")
    print(f"Urgency Match:   {run_report['metrics']['urgency_match_percent']}%")
    print(f"Avg Judge Relevance (1-5):  {run_report['metrics']['avg_relevance_score']:.2f}")
    print(f"Avg Judge Usefulness (1-5): {run_report['metrics']['avg_usefulness_score']:.2f}")
    print(f"Avg Latency: {run_report['metrics']['avg_latency_ms']:.0f}ms")
    
    print(f"\n--- Judge Success ---")
    print(f"Worked: {judged_cases}/{judged_cases + judge_error_count}")
    if judge_error_count > 0:
        print("Failed with Error:")
        for err in judge_errors:
            print(f"  - {err}")
    
    print(f"\nSaved report to: {output_filename}")
    
    # Automatically trigger report if this is a candidate run (not v1.0)
    if str(candidate_config.version) != "1.0":
        run_auto_report(output_filename)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", type=str, default="prompts/crm_summary_v1.yaml", help="Path to the prompt to evaluate")
    args = parser.parse_args()
    
    run_evaluation(prompt_file=args.prompt)
