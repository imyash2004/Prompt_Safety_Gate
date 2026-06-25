from main import generate_crm_summary
import json

def test_feature():
    notes = [
        "I am absolutely furious! My account was charged twice and nobody is answering the phone! Fix this now!", # Angry
        "Hey, could you maybe check my last order? I don't know if it went through or what.", # Vague
        "Hi, I'd like to update my shipping address for order #12345 to 123 Main St." # Standard
    ]

    for i, note in enumerate(notes):
        print(f"\n{'-'*40}")
        print(f"--- Processing Note {i+1} ---")
        print(f"{'-'*40}")
        print(f"Raw Note: {note}")
        
        result = generate_crm_summary(note)
        
        if result:
            print("\nParsed CRMSummary Object:")
            print(result.model_dump_json(indent=2))
        else:
            print("\nFailed to parse output.")

if __name__ == "__main__":
    test_feature()
