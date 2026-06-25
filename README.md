# Prompt Release Safety Gate

A mathematical, LLM-as-a-judge CI/CD pipeline to prevent prompt regressions from reaching production.

## Overview
Large Language Models are non-deterministic. When you change a prompt to fix a bug for one customer, you risk breaking the behavior for 100 other customers. This project solves that by building a **Safety Gate**.

Before a new prompt (`crm_summary_v2.yaml`) can be merged into the `main` branch, it must run against a golden dataset of 85 test cases. It is mathematically compared against the baseline (`v1.0`). If schema validity, sentiment classification, or overall usefulness drops below a strict threshold, the GitHub Action automatically rejects the Pull Request.

## Project Structure
- `main.py`: The core backend function that connects to OpenAI and uses Pydantic structured outputs (`CRMSummary`).
- `runner.py`: The evaluation orchestrator. Runs a specified prompt against the golden dataset.
- `evaluator.py`: The LLM-as-a-judge module. Uses a strict `JudgeScore` Pydantic model to score free-text summaries out of 5.
- `report.py`: An LLM-assisted script that reads the baseline/candidate JSONs and writes a GitHub PR comment explaining the diff.
- `prompts/`: Contains the versioned YAML configurations for the LLM.

## How to Run Locally

### 1. Setup
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Set your OpenAI API key:
```bash
export OPENAI_API_KEY="your-key-here"
```

### 2. Run an Evaluation
To evaluate the baseline prompt:
```bash
python3 runner.py --prompt prompts/crm_summary_v1.yaml
```

To evaluate the candidate prompt (this will automatically compare against the baseline and generate a Markdown report):
```bash
python3 runner.py --prompt prompts/crm_summary_v2.yaml
```

Check the `evals/` folder for the massive JSON run reports and the `diff_report_v1.0_vs_v2.0.md` output!

## CI/CD Integration
This repository is configured with GitHub Actions (`.github/workflows/prompt_safety_gate.yml`).

Whenever a developer opens a PR modifying the `prompts/` directory, GitHub Actions will:
1. Execute the prompt against the golden dataset.
2. Call `gpt-4o` to generate the diff report.
3. Post the Markdown report directly as a comment on the PR.
4. Block the PR from merging (exit code 1) if regressions are detected.
