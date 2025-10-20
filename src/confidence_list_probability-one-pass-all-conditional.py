import argparse
import json
import os
import math
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import tqdm
import torch.nn.functional as F
import pandas as pd 
import numpy as np


def _load_examples(filepath: str):
    with open(filepath, "r") as f:
        return json.load(f)

@torch.no_grad()
def probability_with_file(filepath, output_file=None, model_dir='Qwen3/Qwen3-8b', input_field_name="model_input", output_field_name="output", max_examples=2, max_seq_length=512, start_index=0, end_index=None, calculate_conditional=True):
    
    print("starting function")
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    #load dataset
    data = _load_examples(filepath)
    
    if end_index is None:
        end_index = len(data)
    
    data = data[start_index:end_index]
    # Limit to first N examples to prevent OOM - adjust this number based on your GPU memory
    model_inputs = [item[input_field_name] for item in data[:max_examples]]
    
    # Extract outputs - handle the case where there are 10 outputs per question
    model_outputs = []
    for item in data[:max_examples]:
        # Try to find output field with common variations
        output_data = None
        if output_field_name in item:
            output_data = item[output_field_name]
        elif "outputs" in item:
            output_data = item["outputs"]
        elif "response" in item:
            output_data = item["response"]
        elif "answers" in item:
            output_data = item["answers"]
        
        if output_data is not None:
            if isinstance(output_data, list):
                # If output is already a list, use it directly
                model_outputs.append(output_data)
            else:
                # If output is a single string, wrap it in a list
                model_outputs.append([output_data])
        else:
            # If no output field found, create empty list
            model_outputs.append([])
    
    print("loaded dataset")
    print(f"Processing {len(model_inputs)} examples (max {max_examples})")
    print(f"Max sequence length: {max_seq_length}")
    print(f"model_inputs[:{max_examples}]: {model_inputs[:max_examples]}")
    print(f"model_outputs[:{max_examples}]: {model_outputs[:max_examples]}")

    #optimization before running model
    torch.set_grad_enabled(False)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    print('cache emptied')

    #load model
    llm = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch.float16,
        device_map="auto",
        low_cpu_mem_usage=True,
        attn_implementation="flash_attention_2" if "flash_attn" in model_dir else "eager"
    )

    if hasattr(llm, 'gradient_checkpointing_enable'):
        llm.gradient_checkpointing_enable()

    print('model loaded')

    #load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_dir, padding=True)
    
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "<pad>"})
        llm.config.pad_token_id = tokenizer.pad_token_id
        llm.resize_token_embeddings(len(tokenizer))

    tokenizer.padding_side = "right"
    llm.eval()

    print('tokenizer loaded')

    print(f"Processing {len(model_inputs)} examples...")
    
    # Process examples one at a time to minimize memory usage
    results = []
    
    for i in range(len(model_inputs)):
        print(f"Processing example {i+1}/{len(model_inputs)}")
        
        # Process input sequence
        input_sequence = model_inputs[i]
        print(f"  Input sequence length: {len(input_sequence)} characters")
        print(f"  Input preview: {input_sequence[:100]}...")
        
        # Calculate input probabilities
        input_metrics = calculate_sequence_probability(
            input_sequence, tokenizer, llm, device, max_seq_length, "input"
        )
        
        # Process outputs (handle multiple outputs per question)
        output_metrics_list = []
        if model_outputs[i]:
            print(f"  Processing {len(model_outputs[i])} outputs for example {i+1}")
            for j, output_sequence in enumerate(model_outputs[i]):
                if output_sequence:  # Skip empty outputs
                    print(f"    Processing output {j+1}/{len(model_outputs[i])}")
                    output_metrics = calculate_sequence_probability(
                        output_sequence, tokenizer, llm, device, max_seq_length, f"output_{j+1}"
                    )
                    output_metrics_list.append(output_metrics)
                else:
                    output_metrics_list.append({
                        'type': f'output_{j+1}',
                        'sequence': '',
                        'entropy': 0.0,
                        'average_probability': 0.0,
                        'perplexity': 0.0,
                        'token_count': 0
                    })
        else:
            print(f"  No outputs found for example {i+1}")
        
        # Calculate conditional probabilities and mutual information if requested
        if calculate_conditional:
            conditional_metrics = calculate_conditional_probabilities(
                input_sequence, model_outputs[i], tokenizer, llm, device, max_seq_length
            )
            
            # Organize results for this example with conditional probabilities
            example_result = {
                'example_id': i + 1,
                'input': {
                    'sequence': input_sequence,
                    'metrics': input_metrics
                },
                'outputs': output_metrics_list,
                'conditional_probabilities': conditional_metrics,
                'summary': {
                    'input_entropy': input_metrics['entropy'],
                    'avg_output_entropy': np.mean([out['entropy'] for out in output_metrics_list]) if output_metrics_list else 0.0,
                    'avg_p_output_given_input': conditional_metrics['avg_p_output_given_input'],
                    'avg_p_input_given_output': conditional_metrics['avg_p_input_given_output'],
                    'overall_mutual_information': conditional_metrics['overall_mutual_information']
                }
            }
        else:
            # Organize results for this example without conditional probabilities
            example_result = {
                'example_id': i + 1,
                'input': {
                    'sequence': input_sequence,
                    'metrics': input_metrics
                },
                'outputs': output_metrics_list,
                'summary': {
                    'input_entropy': input_metrics['entropy'],
                    'avg_output_entropy': np.mean([out['entropy'] for out in output_metrics_list]) if output_metrics_list else 0.0
                }
            }
        
        results.append(example_result)
        
        # Clear GPU memory
        torch.cuda.empty_cache()
        
        print(f"  Completed example {i+1}")
    
    # Save results to JSON file if specified
    if output_file:
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        print(f"Results saved to {output_file}")
    
    return results


def calculate_sequence_probability(sequence, tokenizer, llm, device, max_seq_length, sequence_type):
    """Calculate probability metrics for a single sequence (input or output)"""
    
    # Tokenize the sequence
    tokenized = tokenizer(
        sequence, 
        padding=True, 
        truncation=True, 
        max_length=max_seq_length,
        return_tensors="pt"
    )
    
    tokenized = {k: v.to(device) for k, v in tokenized.items()}
    attention_mask = tokenized['attention_mask']
    input_ids = tokenized['input_ids']
    
    # Get model outputs
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        outputs = llm(input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        
        # Calculate probabilities
        probs = F.softmax(logits, dim=-1)
        
        # Get actual tokens and their probabilities
        actual_tokens = input_ids[0]
        token_probs = probs[0, torch.arange(len(actual_tokens)), actual_tokens]
        
        # Calculate entropy and confidence
        eps = 1e-8
        pos_probs = probs[0] + eps
        log_probs = torch.log(pos_probs)
        entropy = -(pos_probs * log_probs).sum(dim=-1)
        
        # Calculate various metrics
        avg_entropy = entropy.mean().item()
        average_probability = token_probs.mean().item()
        perplexity = torch.exp(-torch.log(token_probs + eps).mean()).item()
        
        # Clean up
        del tokenized, outputs, logits, probs, token_probs, entropy
        
        return {
            'type': sequence_type,
            'sequence': sequence,
            'entropy': avg_entropy,
            'average_probability': average_probability,
            'perplexity': perplexity,
            'token_count': len(actual_tokens)
        }


def calculate_conditional_probabilities(input_sequence, output_sequences, tokenizer, llm, device, max_seq_length):
    """Calculate conditional probabilities at sentence level: s1|input, s2|input+s1, s3|input+s1+s2, etc."""
    
    results = {}
    
    # Split outputs into sentences and calculate sequential conditional probabilities
    print("    Calculating sentence-level conditional probabilities...")
    
    all_sentence_metrics = []
    
    for output_idx, output_seq in enumerate(output_sequences):
        if not output_seq:
            all_sentence_metrics.append([])
            continue
            
        # Split output into sentences (simple approach: split by periods, exclamation marks, question marks)
        sentences = split_into_sentences(output_seq)
        
        sentence_metrics = []
        cumulative_context = input_sequence
        
        for sent_idx, sentence in enumerate(sentences):
            if not sentence.strip():
                continue
                
            # Calculate P(sentence|cumulative_context)
            # This gives us how confident the model is about this sentence given all previous context
            sentence_prob = calculate_sentence_conditional_probability(
                sentence, cumulative_context, tokenizer, llm, device, max_seq_length, 
                f"output_{output_idx+1}_sentence_{sent_idx+1}"
            )
            
            sentence_metric = {
                'sentence_id': sent_idx + 1,
                'sentence': sentence.strip(),
                'context': cumulative_context,
                'p_sentence_given_context': sentence_prob['average_probability'],
                'sentence_entropy': sentence_prob['entropy'],
                'token_count': sentence_prob['token_count']
            }
            
            sentence_metrics.append(sentence_metric)
            
            # Update cumulative context for next sentence
            cumulative_context = cumulative_context + " " + sentence.strip()
        
        all_sentence_metrics.append(sentence_metrics)
    
    # Calculate summary statistics
    results['sentence_level_metrics'] = all_sentence_metrics
    
    # Calculate average conditional probabilities across all outputs
    all_sentence_probs = []
    
    for output_metrics in all_sentence_metrics:
        for sent_metric in output_metrics:
            all_sentence_probs.append(sent_metric['p_sentence_given_context'])
    
    if all_sentence_probs:
        results['avg_sentence_conditional_prob'] = np.mean(all_sentence_probs)
        results['sentence_conditional_prob_range'] = [min(all_sentence_probs), max(all_sentence_probs)]
    else:
        results['avg_sentence_conditional_prob'] = 0.0
        results['sentence_conditional_prob_range'] = [0.0, 0.0]
    
    # Calculate position-based trends (how confidence changes with sentence position)
    position_trends = calculate_position_trends(all_sentence_metrics)
    results['position_trends'] = position_trends
    
    # Calculate mutual information between input and each sentence position
    mutual_info_by_position = calculate_mutual_info_by_position(
        input_sequence, all_sentence_metrics, tokenizer, llm, device, max_seq_length
    )
    results['mutual_info_by_position'] = mutual_info_by_position
    
    # Calculate P(input|output) for each complete output
    print("    Calculating P(input|output) for complete outputs...")
    p_input_given_output = []
    
    for output_idx, output_seq in enumerate(output_sequences):
        if not output_seq:
            p_input_given_output.append(0.0)
            continue
            
        # Calculate P(input|output) by concatenating output + input
        combined_seq = output_seq + " " + input_sequence
        
        input_given_output_metrics = calculate_sequence_probability(
            combined_seq, tokenizer, llm, device, max_seq_length, f"input_given_output_{output_idx+1}"
        )
        
        p_input_given_output.append(input_given_output_metrics['average_probability'])
    
    results['p_input_given_output'] = p_input_given_output
    results['avg_p_input_given_output'] = np.mean(p_input_given_output) if p_input_given_output else 0.0
    
    # Calculate P(output|input) for each complete output
    print("    Calculating P(output|input) for complete outputs...")
    p_output_given_input = []
    
    for output_idx, output_seq in enumerate(output_sequences):
        if not output_seq:
            p_output_given_input.append(0.0)
            continue
            
        # Calculate P(output|input) by concatenating input + output
        combined_seq = input_sequence + " " + output_seq
        
        output_given_input_metrics = calculate_sequence_probability(
            combined_seq, tokenizer, llm, device, max_seq_length, f"output_given_input_{output_idx+1}"
        )
        
        p_output_given_input.append(output_given_input_metrics['average_probability'])
    
    results['p_output_given_input'] = p_output_given_input
    results['avg_p_output_given_input'] = np.mean(p_output_given_input) if p_output_given_input else 0.0
    
    # Calculate overall mutual information between input and complete outputs
    print("    Calculating overall mutual information...")
    overall_mutual_info = calculate_overall_mutual_information(
        input_sequence, output_sequences, tokenizer, llm, device, max_seq_length
    )
    results['overall_mutual_information'] = overall_mutual_info
    
    # Calculate independent sentence log probabilities
    independent_log_prob_results = calculate_independent_sentence_log_probabilities(
        output_sequences, tokenizer, llm, device, max_seq_length
    )
    results.update(independent_log_prob_results)
    
    return results


def calculate_overall_mutual_information(input_sequence, output_sequences, tokenizer, llm, device, max_seq_length):
    """Calculate mutual information between input and complete outputs"""
    p_input = calculate_sequence_probability(input_sequence, tokenizer, llm, device, max_seq_length, "input")['average_probability']
    
    joint_probs = []
    for output_seq in output_sequences:
        if not output_seq:
            joint_probs.append(0.0)
            continue
            
        combined_seq = output_seq + " " + input_sequence
        joint_metrics = calculate_sequence_probability(combined_seq, tokenizer, llm, device, max_seq_length, "joint_output_input")
        joint_probs.append(joint_metrics['average_probability'])
    
    if joint_probs:
        p_joint_avg = np.mean(joint_probs)
        
        if p_input > 0 and p_joint_avg > 0:
            mutual_info = np.log(p_joint_avg / (p_input * p_joint_avg)) # P(X,Y) = P(X) * P(Y)
            return max(0.0, mutual_info)
        else:
            return 0.0
    else:
        return 0.0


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


def calculate_sentence_conditional_probability(sentence, context, tokenizer, llm, device, max_seq_length, sequence_type):
    """Calculate P(sentence|context) for a single sentence given its context"""
    
    # Combine context and sentence
    combined_seq = context + " " + sentence
    
    # Calculate probability metrics for the combined sequence
    metrics = calculate_sequence_probability(combined_seq, tokenizer, llm, device, max_seq_length, sequence_type)
    
    return metrics


def calculate_independent_sentence_log_probabilities(output_sequences, tokenizer, llm, device, max_seq_length):
    """Calculate sum of log probabilities for each sentence calculated independently"""
    
    results = {}
    
    print("    Calculating independent sentence log probabilities...")
    
    all_output_log_prob_sums = []
    
    for output_idx, output_seq in enumerate(output_sequences):
        if not output_seq:
            all_output_log_prob_sums.append(0.0)
            continue
            
        # Split output into sentences
        sentences = split_into_sentences(output_seq)
        
        log_prob_sum = 0.0
        sentence_log_probs = []
        
        for sent_idx, sentence in enumerate(sentences):
            if not sentence.strip():
                continue
                
            # Calculate log probability of sentence independently (not conditioned on previous context)
            sentence_metrics = calculate_sequence_probability(
                sentence.strip(), tokenizer, llm, device, max_seq_length, 
                f"independent_sentence_{output_idx+1}_{sent_idx+1}"
            )
            
            # Get the average probability and convert to log probability
            avg_prob = sentence_metrics['average_probability']
            if avg_prob > 0:
                log_prob = math.log(avg_prob)
                log_prob_sum += log_prob
                sentence_log_probs.append({
                    'sentence_id': sent_idx + 1,
                    'sentence': sentence.strip(),
                    'log_probability': log_prob,
                    'probability': avg_prob,
                    'token_count': sentence_metrics['token_count']
                })
            else:
                sentence_log_probs.append({
                    'sentence_id': sent_idx + 1,
                    'sentence': sentence.strip(),
                    'log_probability': float('-inf'),
                    'probability': 0.0,
                    'token_count': sentence_metrics['token_count']
                })
        
        all_output_log_prob_sums.append(log_prob_sum)
        results[f'output_{output_idx+1}_independent_sentence_log_probs'] = sentence_log_probs
    
    # Calculate summary statistics
    results['independent_sentence_log_prob_sums'] = all_output_log_prob_sums
    results['avg_independent_log_prob_sum'] = np.mean(all_output_log_prob_sums) if all_output_log_prob_sums else 0.0
    results['total_independent_log_prob_sum'] = sum(all_output_log_prob_sums)
    
    return results


def calculate_position_trends(all_sentence_metrics):
    """Calculate how confidence changes with sentence position"""
    trends = {}
    
    # Group sentences by position across all outputs
    position_groups = {}
    
    for output_metrics in all_sentence_metrics:
        for sent_metric in output_metrics:
            pos = sent_metric['sentence_id']
            if pos not in position_groups:
                position_groups[pos] = []
            position_groups[pos].append(sent_metric)
    
    # Calculate statistics for each position
    for pos in sorted(position_groups.keys()):
        sentences_at_pos = position_groups[pos]
        
        probs = [s['p_sentence_given_context'] for s in sentences_at_pos]
        
        trends[f'position_{pos}'] = {
            'count': len(sentences_at_pos),
            'avg_probability': np.mean(probs),
            'std_probability': np.std(probs)
        }
    
    return trends


def calculate_mutual_info_by_position(input_sequence, all_sentence_metrics, tokenizer, llm, device, max_seq_length):
    """Calculate mutual information between input and each sentence position"""
    mutual_info_by_pos = {}
    
    # Get input probability
    input_metrics = calculate_sequence_probability(input_sequence, tokenizer, llm, device, max_seq_length, "input")
    p_input = input_metrics['average_probability']
    
    # Group sentences by position
    position_groups = {}
    for output_metrics in all_sentence_metrics:
        for sent_metric in output_metrics:
            pos = sent_metric['sentence_id']
            if pos not in position_groups:
                position_groups[pos] = []
            position_groups[pos].append(sent_metric)
    
    # Calculate mutual information for each position
    for pos in sorted(position_groups.keys()):
        sentences_at_pos = position_groups[pos]
        
        # Calculate joint probability for input + sentences at this position
        joint_texts = [input_sequence + " " + s['sentence'] for s in sentences_at_pos]
        
        joint_probs = []
        for joint_text in joint_texts:
            joint_metrics = calculate_sequence_probability(joint_text, tokenizer, llm, device, max_seq_length, f"joint_pos_{pos}")
            joint_probs.append(joint_metrics['average_probability'])
        
        # Calculate average joint probability
        if joint_probs:
            p_joint_avg = np.mean(joint_probs)
            
            # Calculate mutual information: I(X;Y) = log(P(X,Y) / (P(X) * P(Y)))
            if p_input > 0 and p_joint_avg > 0:
                # For sentence probability, use the average conditional probability
                avg_sent_prob = np.mean([s['p_sentence_given_context'] for s in sentences_at_pos])
                
                if avg_sent_prob > 0:
                    mutual_info = np.log(p_joint_avg / (p_input * avg_sent_prob))
                    mutual_info_by_pos[f'position_{pos}'] = max(0.0, mutual_info)
                else:
                    mutual_info_by_pos[f'position_{pos}'] = 0.0
            else:
                mutual_info_by_pos[f'position_{pos}'] = 0.0
        else:
            mutual_info_by_pos[f'position_{pos}'] = 0.0
    
    return mutual_info_by_pos


def main():
    parser = argparse.ArgumentParser(description="Calculate probabilities for model inputs and outputs")
    parser.add_argument("--filepath", type=str, required=True, help="Path to input JSON file")
    parser.add_argument("--output_file", type=str, help="Path to output JSON file (default: input_filename_results.json)")
    parser.add_argument("--model_dir", type=str, default="Qwen3/Qwen3-8b", help="Model directory")
    parser.add_argument("--input_field", type=str, default="model_input", help="Input field name")
    parser.add_argument("--output_field", type=str, default="output", help="Output field name")
    parser.add_argument("--max_examples", type=int, default=2, help="Maximum number of examples to process (default: 2)")
    parser.add_argument("--max_seq_length", type=int, default=512, help="Maximum sequence length (default: 512)")
    parser.add_argument("--start_index", type=int, default=0)
    parser.add_argument("--end_index", type=int)
    parser.add_argument("--calculate_conditional", type=bool, default=True, help="Calculate conditional probabilities and mutual information (slower but more comprehensive)")


    args = parser.parse_args()
    
    # Generate default output filename if not provided
    import os
    slurm_job_id = os.environ.get('SLURM_JOB_ID', 'local')

    if not args.output_file:
        base_name = os.path.splitext(os.path.basename(args.filepath))[0]
        batch_info = f"_batch_{args.start_index}_{args.end_index}" if args.end_index else ""
        args.output_file = f"conditional_{base_name}{batch_info}_results_{slurm_job_id}.json"
    
    print(f"Input file: {args.filepath}")
    print(f"Output file: {args.output_file}")
    print(f"Model: {args.model_dir}")
    print(f"Processing examples {args.start_index} to {args.end_index} examples")
    
    results = probability_with_file(
        filepath=args.filepath,
        output_file=args.output_file,
        model_dir=args.model_dir,
        input_field_name=args.input_field,
        output_field_name=args.output_field,
        max_examples=args.max_examples,
        max_seq_length=args.max_seq_length,
        start_index=args.start_index,
        end_index=args.end_index
    )
    
    print(f"\nProcessing complete!")
    print(f"Processed {len(results)} examples")
    print(f"Results saved to: {args.output_file}")
    
    # Print summary statistics
    if results:
        print(f"\nSummary Statistics:")
        print(f"  Processed {len(results)} examples")
        
        # Print conditional probability statistics if they were calculated
        if results and 'conditional_probabilities' in results[0]:
            # Get sentence-level conditional probability statistics
            conditional_metrics = results[0]['conditional_probabilities']
            
            if 'sentence_level_metrics' in conditional_metrics:
                print(f"\nSentence-Level Conditional Probability Statistics:")
                
                # Print overall sentence statistics
                if 'avg_sentence_conditional_prob' in conditional_metrics:
                    print(f"  Average sentence conditional probability: {conditional_metrics['avg_sentence_conditional_prob']:.4f}")
                    prob_range = conditional_metrics['sentence_conditional_prob_range']
                    print(f"  Sentence probability range: {prob_range[0]:.4f} - {prob_range[1]:.4f}")
                
                
                # Print position-based trends
                if 'position_trends' in conditional_metrics:
                    print(f"\n  Position-Based Trends:")
                    for pos, trends in conditional_metrics['position_trends'].items():
                        print(f"    {pos}: avg_prob={trends['avg_probability']:.4f}, count={trends['count']}")
                
                # Print mutual information by position
                if 'mutual_info_by_position' in conditional_metrics:
                    print(f"\n  Mutual Information by Position:")
                    for pos, mi in conditional_metrics['mutual_info_by_position'].items():
                        print(f"    {pos}: {mi:.4f}")
            
            # Print output-level conditional probability statistics
            if 'avg_p_output_given_input' in conditional_metrics:
                print(f"\nOutput-Level Conditional Probability Statistics:")
                print(f"  Average P(output|input): {conditional_metrics['avg_p_output_given_input']:.4f}")
                print(f"  Average P(input|output): {conditional_metrics['avg_p_input_given_output']:.4f}")
                
                if 'overall_mutual_information' in conditional_metrics:
                    print(f"  Overall mutual information: {conditional_metrics['overall_mutual_information']:.4f}")
            
            # Print independent sentence log probability statistics
            if 'avg_independent_log_prob_sum' in conditional_metrics:
                print(f"\nIndependent Sentence Log Probability Statistics:")
                print(f"  Average independent log prob sum: {conditional_metrics['avg_independent_log_prob_sum']:.4f}")
                print(f"  Total independent log prob sum: {conditional_metrics['total_independent_log_prob_sum']:.4f}")
                
                # Print individual output log prob sums
                if 'independent_sentence_log_prob_sums' in conditional_metrics:
                    log_prob_sums = conditional_metrics['independent_sentence_log_prob_sums']
                    print(f"  Individual output log prob sums: {[f'{x:.4f}' for x in log_prob_sums]}")
                    print(f"  Log prob sum range: {min(log_prob_sums):.4f} - {max(log_prob_sums):.4f}")


if __name__ == "__main__":
    main()