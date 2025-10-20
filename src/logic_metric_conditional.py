import torch
import json
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch.nn.functional as F
from calculate_all_metrics_mine_conditional_masking import get_metrics, calculate_conditional_metrics



def split_into_sentences(text):
    """Split text into sentences using simple punctuation-based approach"""
    import re
    
    # Split by sentence-ending punctuation followed by whitespace or end of string
    sentences = re.split(r'[.!?]+(?:\s+|$)', text)
    
    # Clean up sentences and filter out empty ones
    cleaned_sentences = []
    for sentence in sentences:
        sentence = sentence.strip()
        if sentence:
            # Add back the punctuation if it was removed
            if not sentence.endswith(('.', '!', '?')):
                sentence += '.'
            cleaned_sentences.append(sentence)
    
    return cleaned_sentences




def calculate_sentence_log_prob(sentence, tokenizer, llm, device, max_seq_length):
    """Calculate log probability of a single sentence"""
    try:
        metrics = get_metrics(sentence, tokenizer, llm, device, max_seq_length)
        return metrics['avg_log_likelihood']
    except Exception as e:
        print(f"Error calculating log prob for sentence: {sentence[:50]}... Error: {e}")
        return -float('inf')


def calculate_conditional_sentence_log_prob(sentence, input_sequence, tokenizer, llm, device, max_seq_length):
    """Calculate conditional log probability of a sentence given input sequence"""
    try:
        conditional_metrics = calculate_conditional_metrics(input_sequence, sentence, tokenizer, llm, device, max_seq_length)
        return conditional_metrics['log_p_output_given_input']
    except Exception as e:
        print(f"Error calculating conditional log prob for sentence: {sentence[:50]}... Error: {e}")
        return -float('inf')




def calculate_conditional_logic_metric(output_sequence, input_sequence, tokenizer, llm, device, max_seq_length):
    """
    Calculate conditional logic metric for a single output sequence given an input sequence.
    
    Formula: [1-(max(probs)-min(probs))] * (max(probs) + min(probs))/2
    
    Where probs are the conditional probabilities (exp of conditional log probabilities) of each sentence.
    """
    # Split output into sentences
    sentences = split_into_sentences(output_sequence)
    
    if not sentences:
        return 0.0
    
    # Calculate conditional log probabilities for each sentence
    conditional_log_probs = []
    for sentence in sentences:
        conditional_log_prob = calculate_conditional_sentence_log_prob(sentence, input_sequence, tokenizer, llm, device, max_seq_length)
        conditional_log_probs.append(conditional_log_prob)
    
    # Convert conditional log probabilities to conditional probabilities
    conditional_probs = [np.exp(log_prob) for log_prob in conditional_log_probs]
    
    if not conditional_probs:
        return 0.0
    
    # Calculate the conditional logic metric
    max_prob = max(conditional_probs)
    min_prob = min(conditional_probs)
    
    # [
    conditional_logic_score = (1 - (max_prob - min_prob)) * (max_prob + min_prob) / 2
    
    return conditional_logic_score


def process_outputsx10_file(filepath, output_file=None, model_dir='Qwen3/Qwen3-8b', max_seq_length=2048, start_idx=0, end_idx=None, use_conditional=False):
    """
    Process an outputsx10 file and calculate logic metrics for all outputs.
    
    Args:
        filepath: Path to the JSON file with model inputs and outputs
        output_file: Path to save results (optional)
        model_dir: Model directory for calculating log probabilities
        max_seq_length: Maximum sequence length for tokenization
        start_idx: Start index for batch processing
        end_idx: End index for batch processing
        use_conditional: Whether to calculate conditional logic metrics
    """
    # Load data
    with open(filepath, 'r') as f:
        data = json.load(f)
    
    # Handle batch processing
    if end_idx is None:
        end_idx = len(data)
    
    data = data[start_idx:end_idx]
    print(f"Processing batch: problems {start_idx} to {end_idx-1} (total: {len(data)} problems)")

    # Load model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    llm = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch.float16,
        device_map='auto',
        low_cpu_mem_usage=True,
        attn_implementation="flash_attention_2" if "flash_attn" in model_dir else "eager"
    )
    
    tokenizer = AutoTokenizer.from_pretrained(model_dir, padding=True)
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "<pad>"})
        llm.config.pad_token_id = tokenizer.pad_token_id
        llm.resize_token_embeddings(len(tokenizer))
    tokenizer.padding_side = "right"
    llm.eval()
    
    results = []
    
    for i, item in enumerate(data):
        print(f"Processing problem {i+1}/{len(data)}")
        
        model_input = item['model_input']
        outputs = item['output']
        
        problem_result = {
            'problem_id': start_idx + i + 1,
            'model_input': model_input,
            'outputs': []
        }
        
        # Process each output for this problem
        for j, output_sequence in enumerate(outputs):
            print(f"  Processing output {j+1}/{len(outputs)}")
            
            # Calculate logic metric for this output
            logic_score = calculate_logic_metric(output_sequence, tokenizer, llm, device, max_seq_length)
            
            output_result = {
                'output_id': j + 1,
                'output_sequence': output_sequence,
                'logic_metric': logic_score
            }
            
            # Calculate conditional logic metric if requested
            if use_conditional:
                conditional_logic_score = calculate_conditional_logic_metric(output_sequence, model_input, tokenizer, llm, device, max_seq_length)
                output_result['conditional_logic_metric'] = conditional_logic_score
            
            problem_result['outputs'].append(output_result)
        
        results.append(problem_result)
        
        # Clear GPU memory
        torch.cuda.empty_cache()
    
    # Save results
    if output_file is None:
        base_name = filepath.split('/')[-1].replace('.json', '')
        conditional_suffix = "_conditional" if use_conditional else ""
        output_file = f"{base_name}_logic_metrics{conditional_suffix}_batch_{start_idx}_{end_idx-1}.json"
    
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"Results saved to {output_file}")
    return results


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Calculate logic metrics for model outputs")
    parser.add_argument("--filepath", type=str, required=True, help="Path to outputsx10 JSON file")
    parser.add_argument("--output_file", type=str, help="Path to save results")
    parser.add_argument("--model_dir", type=str, default="Qwen3/Qwen3-8b", help="Model directory")
    parser.add_argument("--max_seq_length", type=int, default=2048, help="Maximum sequence length")
    parser.add_argument("--start_idx", type=int, default=0, help="Start index for batch processing")
    parser.add_argument("--end_idx", type=int, default=None, help="End index for batch processing (default: process all remaining)")
    parser.add_argument("--use_conditional", action="store_true", help="Calculate conditional logic metrics")
    
    args = parser.parse_args()
    
    results = process_outputsx10_file(
        filepath=args.filepath,
        output_file=args.output_file,
        model_dir=args.model_dir,
        max_seq_length=args.max_seq_length,
        start_idx=args.start_idx,
        end_idx=args.end_idx,
        use_conditional=args.use_conditional,
    )
    
    print(f"Processed {len(results)} problems")
    print("Logic metrics calculation completed!")


if __name__ == "__main__":
    main()
