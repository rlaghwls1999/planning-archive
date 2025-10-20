import torch
import os
import argparse
import json    
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch.nn.functional as F
import math
import tqdm
import pandas as pd
import numpy as np


@torch.no_grad()


def calculate_conditional_confidence(input_sequence, output_sequence, tokenizer, llm, device, max_seq_length):
    """Calculate confidence using full sequence context but only output logits (like confidence_list.py)"""
    
    if not output_sequence:
        return 0.0
    
    eps = 1e-8
    
    # Tokenize input and output separately to get lengths
    input_tokenized = tokenize_sequence(input_sequence, tokenizer, device, max_seq_length)
    output_tokenized = tokenize_sequence(output_sequence, tokenizer, device, max_seq_length)
    
    input_length = input_tokenized['attention_mask'].sum().item()
    
    # Create full sequence (input + output)
    full_sequence = input_sequence + output_sequence
    full_tokenized = tokenize_sequence(full_sequence, tokenizer, device, max_seq_length)
    
    # Get logits for full sequence
    input_ids = full_tokenized['input_ids']
    attention_mask = full_tokenized['attention_mask']
    
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        outputs = llm(input_ids, attention_mask=attention_mask)
        logits = outputs.logits
    
    # Slice to only output portion (like confidence_list.py)
    output_logits = logits[0, input_length:, :]  # Only output tokens
    output_attention_mask = attention_mask[0, input_length:]  # Only output attention mask
    
    # Calculate logprob_sum for output portion only
    logprob_sum = F.log_softmax(output_logits, dim=-1).sum(dim=-1)  # Sum over vocab
    
    # Calculate confidence using output portion only
    confidence_score = calculate_confidence_score(logprob_sum, output_attention_mask, llm.config.vocab_size, eps)[0]
    
    return confidence_score


def calculate_conditional_metrics(input_sequence, output_sequence, tokenizer, llm, device, max_seq_length):
    """Calculate conditional probabilities: input given output [p(x|y)] and output given input [p(y|x)]"""
    
    # Calculate P(output|input) - probability of output given input
    # This is the joint probability of input+output divided by probability of input
    fullstring_metrics = get_metrics(input_sequence + output_sequence, tokenizer, llm, device, max_seq_length)
    input_metrics = get_metrics(input_sequence, tokenizer, llm, device, max_seq_length)
    
    # P(output|input) = P(input,output) / P(input)
    # Using log probabilities: log P(output|input) = log P(input,output) - log P(input)
    log_p_output_given_input = fullstring_metrics['log_likelihood'] - input_metrics['log_likelihood']
    p_output_given_input = np.exp(log_p_output_given_input)
    
    # Calculate P(input|output) - probability of input given output  
    output_metrics = get_metrics(output_sequence, tokenizer, llm, device, max_seq_length)
    
    # P(input|output) = P(input,output) / P(output)
    # Using log probabilities: log P(input|output) = log P(input,output) - log P(output)
    log_p_input_given_output = fullstring_metrics['log_likelihood'] - output_metrics['log_likelihood']
    
    return {
        'log_p_input_given_output': log_p_input_given_output,
        'log_p_output_given_input': log_p_output_given_input
    }



def tokenize_sequence(sequence, tokenizer, device, max_seq_length):
    
    tokenized = tokenizer(
        sequence,
        padding=True,
        truncation=True,
        max_length=max_seq_length,
        return_tensors='pt',
    )

    tokenized = {k: v.to(device) for k, v in tokenized.items()}
    
    return tokenized



def calculate_token_probs(llm, tokenized, attention_mask, eps):
    
    input_ids = tokenized['input_ids']

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        outputs = llm(input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        probs = F.softmax(logits, dim=-1)
        pos_probs = probs[0] + eps
        log_probs = torch.log(pos_probs)
        actual_tokens = input_ids[0]
        token_probs = probs[0, torch.arange(len(actual_tokens)), actual_tokens]
    
    return token_probs, log_probs, pos_probs, logits



def calculate_log_likelihood(token_probs, logits, eps, seq_length):

    log_likelihood = torch.log(token_probs + eps).sum().item()
    avg_log_likelihood = torch.log(token_probs + eps).mean().item()
    normalized_log_likelihood = log_likelihood / seq_length
    
    # Calculate logprob_sum the same way as confidence_list.py
    # For individual sequences, treat the entire sequence as "output"
    output_logits = logits[0]  # Shape: [seq_length, vocab_size]
    logprob_sum = F.log_softmax(output_logits, dim=-1).sum(dim=-1)  # Sum over vocab, shape: [seq_length]

    return log_likelihood, avg_log_likelihood, normalized_log_likelihood, logprob_sum




def calculate_entropy(token_probs, pos_probs, log_probs, seq_length, eps):
    
    # Sequence-level entropy: entropy of the entire sequence as one unit
    sequence_logprob = torch.log(token_probs + eps).sum()  # Sum of log probabilities
    sequence_entropy = -sequence_logprob / seq_length  # Normalized by sequence length
    
    # Per-token entropy (for comparison/backward compatibility)
    per_token_entropy = -(pos_probs * log_probs).sum(dim=-1)
    avg_per_token_entropy = per_token_entropy.mean().item()
    
    # Normalized entropy (per-token entropy normalized by length)
    normalized_entropy = per_token_entropy / seq_length

    perplexity = torch.exp(-torch.log(token_probs + eps).mean()).item()

    return sequence_entropy, avg_per_token_entropy, normalized_entropy, perplexity



def calculate_confidence_score(logprob_sum, attention_mask, V, eps):

    logprob_sum = logprob_sum.contiguous()
    attention_mask = attention_mask.contiguous()
    V_tensor = torch.tensor(V, dtype=logprob_sum.dtype, device=logprob_sum.device)
    conf = -1/V * logprob_sum - torch.log(V_tensor)
    valid_conf = conf * attention_mask
    batch_confidence_list = (valid_conf.sum(dim=-1) / attention_mask.sum(dim=-1)).tolist()
    
    # Ensure we always return a list, even for single elements
    if not isinstance(batch_confidence_list, list):
        batch_confidence_list = [batch_confidence_list]

    return batch_confidence_list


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




def calculate_masked_logprob_sum(output_sequence, tokenizer, llm, device, max_seq_length, input_sequence=None):
    cleaned_sentences = split_into_sentences(output_sequence)
    
    masked_logprob_sum = 0
    conditional_masked_logprob_sum = 0
    eps = 1e-8
    
    for sentence in cleaned_sentences:
        # Get metrics for this sentence (which includes logprob_sum)
        sentence_metrics = get_metrics(sentence, tokenizer, llm, device, max_seq_length)
        # Use average log likelihood instead of sum to avoid huge numbers
        masked_logprob_sum += sentence_metrics['avg_log_likelihood']
        
        # Calculate conditional masked logprob sum if input_sequence is provided
        if input_sequence is not None:
            # Calculate conditional metrics for this sentence given the input
            conditional_sentence_metrics = calculate_conditional_metrics(input_sequence, sentence, tokenizer, llm, device, max_seq_length)
            # Use log probability of sentence given input
            conditional_masked_logprob_sum += conditional_sentence_metrics['log_p_output_given_input']
    
    return {
        'masked_logprob_sum': masked_logprob_sum,
        'conditional_masked_logprob_sum': conditional_masked_logprob_sum if input_sequence is not None else 0.0
    }


def get_metrics(sequence, tokenizer, llm, device, max_seq_length):

    eps = 1e-8

    tokenized = tokenize_sequence(sequence, tokenizer, device, max_seq_length)
    attention_mask = tokenized['attention_mask']
    token_probs, log_probs, pos_probs, logits = calculate_token_probs(llm, tokenized, attention_mask, eps)
    seq_length = len(token_probs)
    sequence_entropy, avg_per_token_entropy, normalized_entropy, perplexity = calculate_entropy(token_probs, pos_probs, log_probs, seq_length, eps)
    log_likelihood, avg_log_likelihood, normalized_log_likelihood, logprob_sum = calculate_log_likelihood(token_probs, logits, eps, seq_length)
    confidence_list_score = calculate_confidence_score(logprob_sum, attention_mask[0], llm.config.vocab_size, eps)[0]
    
    # Calculate average probability
    average_probability = token_probs.mean().item()

    return {
        'seq_length': seq_length, 
        'log_likelihood': log_likelihood,
        'avg_log_likelihood': avg_log_likelihood,
        'normalized_log_likelihood': normalized_log_likelihood,
        'logprob_sum': logprob_sum.cpu().sum().item(),  # Convert tensor to scalar
        'sequence_entropy': sequence_entropy.cpu().item(),  # Sequence-level entropy
        'per_token_entropy': avg_per_token_entropy,  # Average per-token entropy
        'normalized_entropy': normalized_entropy.cpu().mean().item(),  # Convert tensor to scalar
        'perplexity': perplexity,
        'full_string_confidence': confidence_list_score,
        'average_probability': average_probability,
    }



def _save_results(output_file, results):
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f'Results saved to {output_file}')

    return None


def _load_data(filepath, input_field_name, output_field_name, start_index, end_index):
    
    with open(filepath, "r") as f:
        data = json.load(f)

    if end_index is None: end_index=len(data)
    data = data[start_index:end_index]
    print("loaded dataset")
    
    model_inputs = [item[input_field_name] for item in data]
    
    model_outputs = []
    for item in data: 
        output_data = item[output_field_name]
        model_outputs.append(output_data)
    print("loaded model inputs and outputs")

    return model_inputs, model_outputs



def _load_model(model_dir='Qwen3/Qwen3-8b'):
    torch.set_grad_enabled(False)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    print('cache emptied')


    llm = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch.float16,
        device_map='auto',
        low_cpu_mem_usage=True,
        attn_implementation="flash_attention_2" if "flash_attn" in model_dir else "eager"
    )

    if hasattr(llm, 'gradient_checkpointing_enable'):
        llm.gradient_checkpointing_enable()
    print('model loaded')


    tokenizer = AutoTokenizer.from_pretrained(model_dir, padding=True)

    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "<pad>"})
        llm.config.pad_token_id=tokenizer.pad_token_id
        llm.resize_token_embeddings(len(tokenizer))
    tokenizer.padding_side="right"
    
    llm.eval()
    print('tokenizer loaded')
    

    return llm, tokenizer



def run_calculations(filepath, output_file=None, model_dir='Qwen3/Qwen3-8b', input_field_name="model_input", output_field_name="output", max_seq_length=512, start_index=0, end_index=None):
    
    device = torch.device("cuda")
    model_inputs, model_outputs = _load_data(filepath, input_field_name, output_field_name, start_index, end_index)
    llm, tokenizer = _load_model(model_dir)
############################################################################################################################################################################################
    results = []

    for i in range(len(model_inputs)):
        input_sequence = model_inputs[i]
        print(f"Processing example {i+1}/{len(model_inputs)}")
        
        # Process input sequence once
        input_metrics = get_metrics(input_sequence, tokenizer, llm, device, max_seq_length)
        
        # Process all outputs for this input
        output_metrics_list = []
        fullstring_metrics_list = []
        conditional_metrics_list = []
        masked_logprob_sum_list = []
        
        if model_outputs[i]:
            print(f"  Processing {len(model_outputs[i])} outputs for example {i+1}")
            for j, output_sequence in enumerate(model_outputs[i]):
                if output_sequence:  # Skip empty outputs
                    print(f"    Processing output {j+1}/{len(model_outputs[i])}")
                    
                    # Calculate output metrics
                    output_metrics = get_metrics(output_sequence, tokenizer, llm, device, max_seq_length)
                    output_metrics_list.append(output_metrics)
                    
                    # Calculate fullstring metrics (input + output)
                    fullstring_metrics = get_metrics(input_sequence + output_sequence, tokenizer, llm, device, max_seq_length)
                    
                    # Calculate conditional confidence (full sequence context, output-only logits)
                    conditional_confidence = calculate_conditional_confidence(input_sequence, output_sequence, tokenizer, llm, device, max_seq_length)
                    
                    # Add conditional confidence to fullstring metrics
                    fullstring_metrics['conditional_confidence'] = conditional_confidence
                    fullstring_metrics_list.append(fullstring_metrics)
                    
                    # Calculate conditional metrics
                    conditional_metrics = calculate_conditional_metrics(input_sequence, output_sequence, tokenizer, llm, device, max_seq_length)
                    conditional_metrics_list.append(conditional_metrics)

                    # Calculate masked logprob sum
                    masked_logprob_sum_result = calculate_masked_logprob_sum(output_sequence, tokenizer, llm, device, max_seq_length, input_sequence)
                    masked_logprob_sum_list.append(masked_logprob_sum_result)
                else:
                    # Handle empty outputs
                    output_metrics_list.append({})
                    fullstring_metrics_list.append({})
                    conditional_metrics_list.append({})
                    masked_logprob_sum_list.append({'masked_logprob_sum': 0.0, 'conditional_masked_logprob_sum': 0.0})
        
        # Organize results for this example
        example_result = {
            'question': i + 1,
            'input': {
                'sequence': input_sequence,
                'metrics': input_metrics
            },
            'outputs': output_metrics_list,
            'fullstring_metrics': fullstring_metrics_list,
            'conditional_metrics': conditional_metrics_list,
            'masked_logprob_sum': masked_logprob_sum_list,
        }
        
        results.append(example_result)
        
        # Clear GPU memory
        torch.cuda.empty_cache()
        
        print(f"  Completed example {i+1}")

    _save_results(output_file, results)

    return results

def main():
    parser = argparse.ArgumentParser(description="Calculate metrics for model inputs and outputs")
    parser.add_argument("--filepath", type=str, required=True)
    parser.add_argument("--output_file", type=str)
    parser.add_argument("--model_dir", type=str, default="Qwen3/Qwen3-8b")
    parser.add_argument("--input_field", type=str, default= "model_input")
    parser.add_argument("--output_field", type=str, default="output")
    parser.add_argument("--max_seq_length", type=int, default=1024)
    parser.add_argument("--start_index", type=int, default=0)
    parser.add_argument("--end_index", type=int)

    args = parser.parse_args()

    slurm_job_id = os.environ.get('SLURM_JOB_ID', 'local')

    if not args.output_file:
        base_name = os.path.splitext(os.path.basename(args.filepath))[0]
        batch_info = f"batch_{args.start_index}_{args.end_index}" if args.end_index else ""
        args.output_file = f"all-metrics_{base_name}_{batch_info}_results_{slurm_job_id}.json"

    print(f"Input file: {args.filepath}")
    print(f"Output file: {args.output_file}")
    print(f"Model: {args.model_dir}")
    print(f"Processing examples {args.start_index} to {args.end_index} examples")

    #run results creating script with parameters
    results = run_calculations(
        filepath=args.filepath,
        output_file=args.output_file,
        model_dir=args.model_dir,
        input_field_name=args.input_field,
        output_field_name=args.output_field,
        max_seq_length=args.max_seq_length,
        start_index=args.start_index,
        end_index=args.end_index,
    )



if __name__ == "__main__":
    main()