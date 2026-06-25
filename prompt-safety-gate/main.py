import yaml
import json
from openai import OpenAI
from pydantic import ValidationError
from schemas import CRMSummary

client = OpenAI()

def load_prompt_yaml(filepath: str) -> dict:
    with open(filepath, 'r') as file:
        return yaml.safe_load(file)

def generate_crm_summary(messy_note: str, prompt_filepath: str = "prompts/crm_summary_v1.yaml") -> CRMSummary:
    prompt_config = load_prompt_yaml(prompt_filepath)
    
    system_prompt = prompt_config.get("system_prompt", "")
    
    few_shot = prompt_config.get("few_shot_examples", [])
    if few_shot:
        system_prompt += "\n\nExamples:\n"
        for ex in few_shot:
            system_prompt += f"Input: {ex['input']}\nOutput: {json.dumps(ex['output'])}\n\n"
            
    model_settings = prompt_config.get("model_settings", {})
    model_name = model_settings.get("model", "gpt-4o-mini")
    temperature = model_settings.get("temperature", 0.2)
    
    try:
        response = client.beta.chat.completions.parse(
            model=model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": messy_note}
            ],
            temperature=temperature,
            response_format=CRMSummary
        )
        
        parsed_result = response.choices[0].message.parsed
        return parsed_result
        
    except ValidationError as e:
        print(f"Validation Error: The LLM output broke the Pydantic schema:\n{e}")
        return None
    except Exception as e:
        print(f"An error occurred: {e}")
        return None
