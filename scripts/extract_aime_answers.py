from datasets import load_dataset
import json

def extract_aime_answers():
    """Extract AIME problems and answers to create an answer sheet."""
    print("Loading AIME dataset...")
    ds = load_dataset("HuggingFaceH4/aime_2024")
    aime_ds = ds['train']
    
    print(f"Dataset loaded. Total problems: {len(aime_ds)}")
    
    # Extract problems and answers
    aime_data = []
    for i, item in enumerate(aime_ds):
        aime_data.append({
            "id": item['id'],
            "question": item['problem'],
            "correct_answer": item['answer'],
            "year": item['year'],
            "url": item['url']
        })
        
        if i < 3:  # Show first few examples
            print(f"\nProblem {i+1}:")
            print(f"ID: {item['id']}")
            print(f"Year: {item['year']}")
            print(f"Question: {item['problem'][:100]}...")
            print(f"Answer: {item['answer']}")
            print("-" * 80)
    
    # Save to JSON file
    output_file = "aime_answersheet.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(aime_data, f, ensure_ascii=False, indent=2)
    
    print(f"\nAIME answer sheet saved to: {output_file}")
    print(f"Total problems extracted: {len(aime_data)}")
    
    return aime_data

if __name__ == "__main__":
    extract_aime_answers() 