import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Any
from main import client

def generate_markdown_report_with_llm(baseline: Dict[str, Any], candidate: Dict[str, Any], output_path: Path):
    # Prepare the mathematical payload for the LLM
    payload = {
        "baseline_version": baseline.get("prompt_version"),
        "candidate_version": candidate.get("prompt_version"),
        "baseline_metrics": baseline.get("metrics", {}),
        "candidate_metrics": candidate.get("metrics", {})
    }
    
    system_prompt = """
    You are an expert Staff AI Engineer reviewing a Pull Request that updates an LLM Prompt from a Baseline version to a Candidate version.
    You will be provided with evaluation metrics (Schema Validity, Sentiment Match, Urgency Match, Latency, and Judge scores) for both runs.
    
    Write a concise, professional GitHub PR comment in Markdown.
    1. Format the metrics in a clean markdown table comparing Baseline vs Candidate with a 'Diff' column (use emojis like 🟢 for improvement, 🔴 for regression).
    2. Write a short paragraph analyzing the trade-offs (e.g. "We gained 20% in sentiment accuracy, but latency increased").
    3. Conclude with a strict Safety Gate Decision (either ### 🚨 REJECTED or ### ✅ APPROVED).
       - REJECT if Schema Validity drops below 100%.
       - REJECT if Sentiment Match or Urgency Match drops by more than 5%.
       - REJECT if Average Judge Relevance drops by more than 0.2 points.
       - Otherwise, APPROVE.
    """
    
    print("Asking gpt-4o to analyze the diff and generate the PR report...")
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(payload, indent=2)}
        ],
        temperature=0.2
    )
    
    report_content = response.choices[0].message.content
    
    with open(output_path, 'w') as f:
        f.write(report_content)
        
    print(f"LLM-generated report saved successfully at: {output_path}")
    
    # Fail the pipeline if the prompt introduced a regression
    if "🚨 REJECTED" in report_content:
        print("Safety Gate Status: REJECTED. Failing the CI/CD pipeline.")
        sys.exit(1)

def run_auto_report(candidate_path: str):
    """Automatically finds the latest v1.0 baseline and compares the given candidate against it."""
    baselines_dir = Path("baselines")
    v1_runs = list(baselines_dir.glob("run_v1.0_*.json"))
    if not v1_runs:
        print("No baseline v1.0 runs found in baselines/ to compare against. Skipping report generation.")
        return
        
    # Sort by modification time (latest first)
    latest_baseline = max(v1_runs, key=lambda p: p.stat().st_mtime)
    print(f"\n--- Auto-generating Diff Report ---")
    print(f"Baseline:  {latest_baseline}")
    print(f"Candidate: {candidate_path}")
    
    baseline_data = json.loads(latest_baseline.read_text())
    candidate_data = json.loads(Path(candidate_path).read_text())
    
    out_path = Path("evals") / f"diff_report_v{baseline_data.get('prompt_version', '1')}_vs_v{candidate_data.get('prompt_version', '2')}.md"
    generate_markdown_report_with_llm(baseline_data, candidate_data, out_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate an LLM-assisted regression diff report.")
    parser.add_argument("--baseline", type=str, required=True, help="Path to the baseline run JSON file")
    parser.add_argument("--candidate", type=str, required=True, help="Path to the candidate run JSON file")
    parser.add_argument("--output", type=str, default="evals/diff_report.md", help="Path to save the Markdown report")
    
    args = parser.parse_args()
    
    b_data = json.loads(Path(args.baseline).read_text())
    c_data = json.loads(Path(args.candidate).read_text())
    generate_markdown_report_with_llm(b_data, c_data, Path(args.output))
