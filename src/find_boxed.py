import json
import re


def find_boxed(text):
    """
    Shuffle words while preserving boxed content.
    This maintains the boxed answers intact while scrambling the word order of the rest of the text.
    """
    # Find all boxed content and their positions
    boxed_pattern = r'\\boxed\{[^}]*\}'
    boxed_matches = list(re.finditer(boxed_pattern, text))
    
    if not boxed_matches:
        # No boxed content, use regular shuffling
        return "no boxed"
    
    else: return boxed_matches[0].group()
    

def main():

    # Get input file path
    input_file = '../benchmarks/math/inference-files/math-Qwen3-8B-all.json'

    # Load the original file
    with open(input_file) as f:
        original_file = json.load(f)

    # Process each question and shuffle sentences in outputs
    for question in original_file:
        outputs = question.get('output', [])
        for i, output in enumerate(outputs):
            outputs[i] = find_boxed(output)


    # Create output filename
    output_file = input_file.replace('.json', '-asdf-boxed.json')

    # Save the shuffled file
    with open(output_file, 'w') as f:
        json.dump(original_file, f, indent=2)

    print(f"Boxed file saved as: {output_file}")

if __name__ == "__main__":
    main()