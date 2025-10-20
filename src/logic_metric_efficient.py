import torch
import json
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch.nn.functional as F
import gc
import re

def split_into_sentences(text):
    """Split text into sentences using simple punctuation-based approach"""
    # Split by sentence-ending punctuation followed by whitespace or end of string
    sentences = re.split(r'[.!?]+(?:\s+|$)', text)
    
    # Clean up sentences and filter out isolated ones
    cleaned_sentences = []
    for sentence in sentences:
        sentence = sentence.strip()
        if sentence and len(sentence.split()) > 2:  # Only keep sentences with >2 words
            # Add back the punctuation if it was removed
            if not sentence.endswith(('.', '!', '?')):
                sentence += '.'
            cleaned_sentences.append(sentence)
    
    return cleaned_sentences

def calculate_logic_metric_efficient(output_sequence, tokenizer, llm, device, max_seq_length):
    """
    Calculate logic metric for a single output sequence using ONE forward pass.
    
    Instead of sentence-by-sentence processing, we:
    1. Run model once on full output
    2. Calculate all token probabilities 
    3. Group tokens by sentences and calculate sentence-level metrics
    """
    try:
        # Clear memory before computation
        torch.cuda.empty_cache()
        
        with torch.no_grad():
            # Tokenize the FULL output sequence once
            tokenized = tokenizer(
                output_sequence,
                padding=True,
                truncation=True,
                max_length=max_seq_length,
                return_tensors='pt',
            )
            tokenized = {k: v.to(device) for k, v in tokenized.items()}
            
            input_ids = tokenized['input_ids']
            attention_mask = tokenized['attention_mask']
            
            # ONE forward pass for the entire output
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                outputs = llm(input_ids, attention_mask=attention_mask)
                logits = outputs.logits
                probs = F.softmax(logits, dim=-1)
            
            # Calculate token probabilities for actual tokens
            actual_tokens = input_ids[0]
            eps = 1e-8
            token_probs = probs[0, torch.arange(len(actual_tokens)), actual_tokens]
            
            # Get the text tokens for sentence boundary detection
            text_tokens = tokenizer.convert_ids_to_tokens(actual_tokens)
            
            # Find sentence boundaries by looking for punctuation tokens
            sentence_boundaries = [0]  # Start with first token
            for i, token in enumerate(text_tokens):
                if token in ['.', '!', '?', '.\u201d', '?\u201d', '!\u201d']:  # Handle quotes with punctuation
                    sentence_boundaries.append(i + 1)
            
            # Ensure we have end boundary
            if sentence_boundaries[-1] != len(token_probs):
                sentence_boundaries.append(len(token_probs))
            
            # Calculate avg log likelihood for each sentence segment
            sentence_log_probs = []
            for i in range(len(sentence_boundaries) - 1):
                start_idx = sentence_boundaries[i]
                end_idx = sentence_boundaries[i + 1]
                
                if end_idx > start_idx:  # Non-empty sentence
                    sentence_token_probs = token_probs[start_idx:end_idx]
                    
                    # Only consider valid tokens (not padding)
                    valid_mask = attention_mask[0, start_idx:end_idx] > 0
                    if valid_mask.sum() > 0:
                        valid_probs = sentence_token_probs[valid_mask]
                        sentence_avg_log_prob = torch.log(valid_probs + eps).mean().item()
                        sentence_log_probs.append(sentence_avg_log_prob)
            
            if not sentence_log_probs:
                return 0.0
            
            # Calculate logic metric using sentence probabilities
            max_prob = max(sentence_log_probs)
            min_prob = min(sentence_log_probs)
            
            # [1-(max(probs)-min(probs))] * (max(probs) + min(probs))/2
            logic_score = (1 - (max_prob - min_prob)) * (max_prob + min_prob) / 2
            
            return logic_score
            
    except Exception as e:
        print(f"Error calculating logic metric for output: {output_sequence[:50]}... Error: {e}")
        torch.cuda.empty_cache()
        gc.collect()
        return 0.0
    finally:
        torch.cuda.empty_cache()
        gc.collect()

def process_outputsx10_file(filepath, output_file=None, model_dir='Qwen/Qwen3-8B', max_seq_length=1024, start_idx=0, end_idx=None):
    """
    Process an outputsx10 file and calculate logic metrics efficiently.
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
    
    # Clear memory before loading model
    torch.cuda.empty_cache()
    gc.collect()
    
    llm = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch.float16,
        device_map='auto',
        low_cpu_mem_usage=True,
        attn_implementation="eager",  # Simpler attention implementation
        max_memory={0: "24GB"},  # Give a bit more headroom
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
            
            # Calculate logic metric for this output (ONE forward pass!)
            logic_score = calculate_logic_metric_efficient(output_sequence, tokenizer, llm, device, max_seq_length)
            
            output_result = {
                'output_id': j + 1,
                'output_sequence': output_sequence,
                'logic_metric': logic_score
            }
            
            problem_result['outputs'].append(output_result)
        
        results.append(problem_result)
        
        # Clear GPU memory after each problem
        torch.cuda.empty_cache()
        gc.collect()
        
        # Print memory usage
        if torch.cuda.is_available():
            memory_used = torch.cuda.memory_allocated() / 1024**3
            memory_reserved = torch.cuda.memory_reserved() / 1024**3
            print(f"GPU Memory - Used: {memory_used:.2f}GB, Reserved: {memory_reserved:.2f}GB")
    
    # Save results
    if output_file is None:
        base_name = filepath.split('/')[-1].replace('.json', '')
        output_file = f"{base_name}_logic_metrics_eff_batch_{start_idx}_{end_idx-1}.json"
    
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"Results saved to {output_file}")
    return results

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Calculate logic metrics efficiently")
    parser.add_argument("--filepath", type=str, required=True, help="Path to outputsx10 JSON file")
    parser.add_argument("--output_file", type=str, help="Path to save results")
    parser.add_argument("--model_dir", type=str, default="Qwen/Qwen3-8B", help="Model directory")
    parser.add_argument("--max_seq_length", type=int, default=1024, help="Maximum sequence length")
    parser.add_argument("--start_idx", type=int, default=0, help="Start index for batch processing")
    parser.add_argument("--end_idx", type=int, default=None, help="End index for batch processing")
    
    args = parser.parse_args()
    
    results = process_outputsx10_file(
        filepath=args.filepath,
        output_file=args.output_file,
        model_dir=args.model_dir,
        max_seq_length=args.max_seq_length,
        start_idx=args.start_idx,
        end_idx=args.end_idx,
    )
    
    print(f"Processed {len(results)} problems")
    print("Logic metrics calculation completed!")
    print("🚀 Used efficient single forward-pass approach!")

if __name__ == "__main__":
    main()
