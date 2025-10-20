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


def confidence_logprob_sum(logprob_sum: torch.Tensor, attention_mask: torch.Tensor, V: int):
    """
    Calculate the confidence of the logprob_sum.
    logprob_sum: torch.Tensor, shape (batch_size, seq_length) or (seq_length)
    attention_mask: torch.Tensor, shape (batch_size, seq_length) or (seq_length)
    V: int, the vocab size
    """
    logprob_sum = logprob_sum.contiguous()
    attention_mask = attention_mask.contiguous()
    V_tensor = torch.tensor(V, dtype=logprob_sum.dtype, device=logprob_sum.device)
    conf = -1/V * logprob_sum - torch.log(V_tensor)
    valid_conf = conf * attention_mask
    batch_confidence_list = (valid_conf.sum(dim=-1) / attention_mask.sum(dim=-1)).tolist()
    return batch_confidence_list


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
                        'token_count': 0,
                        'log_likelihood': 0.0,
                        'avg_log_likelihood': 0.0,
                        'entropy': 0.0,
                        'conditional_entropy': 0.0,
                        'average_probability': 0.0,
                        'effective_vocab_size': 0.0
                    })
        else:
            print(f"  No outputs found for example {i+1}")
        
        # Calculate additional entropy-based metrics between input and outputs
        additional_entropy_metrics = calculate_additional_entropy_metrics(input_metrics, output_metrics_list)
        
        # Calculate conditional probabilities and mutual information if requested
        if calculate_conditional:
            conditional_metrics = calculate_conditional_probabilities(
                input_sequence, model_outputs[i], tokenizer, llm, device, max_seq_length
            )
            
            # Organize results for this example with conditional probabilities
            example_result = {
                'question': i + 1,
                'input': {
                    'sequence': input_sequence,
                    'metrics': input_metrics
                },
                'outputs': output_metrics_list,
                'conditional_probabilities': conditional_metrics,
                'additional_entropy_metrics': additional_entropy_metrics,
                'summary': {
                    # Input metrics
                    'input_entropy': input_metrics['entropy'],
                    'input_confidence': input_metrics['entropy_confidence'],
                    'input_log_likelihood': input_metrics['log_likelihood'],
                    'input_avg_log_likelihood': input_metrics['avg_log_likelihood'],
                    'input_perplexity': input_metrics['perplexity'],
                    'input_confidence_list_score': input_metrics['confidence_list_score'],
                    'input_distribution_divergence_confidence': input_metrics['distribution_divergence_confidence'],
                    
                    # Output metrics (averaged across all outputs)
                    'avg_output_entropy': np.mean([out['entropy'] for out in output_metrics_list]) if output_metrics_list else 0.0,
                    'avg_output_confidence': np.mean([out['entropy_confidence'] for out in output_metrics_list]) if output_metrics_list else 0.0,
                    'avg_output_log_likelihood': np.mean([out['log_likelihood'] for out in output_metrics_list]) if output_metrics_list else 0.0,
                    'avg_output_avg_log_likelihood': np.mean([out['avg_log_likelihood'] for out in output_metrics_list]) if output_metrics_list else 0.0,
                    'avg_output_perplexity': np.mean([out['perplexity'] for out in output_metrics_list]) if output_metrics_list else 0.0,
                    'avg_output_confidence_list_score': np.mean([out['confidence_list_score'] for out in output_metrics_list]) if output_metrics_list else 0.0,
                    'avg_output_distribution_divergence_confidence': np.mean([out['distribution_divergence_confidence'] for out in output_metrics_list]) if output_metrics_list else 0.0,
                    
                    # Conditional probability metrics
                    'avg_p(y|x)': conditional_metrics['avg_p(y|x)'],
                    'avg_p(x|y)': conditional_metrics['avg_p(x|y)'],
                    'overall_mutual_information': conditional_metrics['overall_mutual_information'],
                    'avg_sentence_confidence': conditional_metrics['avg_sentence_confidence']
                }
            }
        else:
            # Organize results for this example without conditional probabilities
            example_result = {
                'question': i + 1,
                'input': {
                    'sequence': input_sequence,
                    'metrics': input_metrics
                },
                'outputs': output_metrics_list,
                'additional_entropy_metrics': additional_entropy_metrics,
                'summary': {
                    # Input metrics
                    'input_entropy': input_metrics['entropy'],
                    'input_confidence': input_metrics['entropy_confidence'],
                    'input_log_likelihood': input_metrics['log_likelihood'],
                    'input_avg_log_likelihood': input_metrics['avg_log_likelihood'],
                    'input_perplexity': input_metrics['perplexity'],
                    'input_confidence_list_score': input_metrics['confidence_list_score'],
                    'input_distribution_divergence_confidence': input_metrics['distribution_divergence_confidence'],
                    
                    # Output metrics (averaged across all outputs)
                    'avg_output_entropy': np.mean([out['entropy'] for out in output_metrics_list]) if output_metrics_list else 0.0,
                    'avg_output_confidence': np.mean([out['entropy_confidence'] for out in output_metrics_list]) if output_metrics_list else 0.0,
                    'avg_output_log_likelihood': np.mean([out['log_likelihood'] for out in output_metrics_list]) if output_metrics_list else 0.0,
                    'avg_output_avg_log_likelihood': np.mean([out['avg_log_likelihood'] for out in output_metrics_list]) if output_metrics_list else 0.0,
                    'avg_output_perplexity': np.mean([out['perplexity'] for out in output_metrics_list]) if output_metrics_list else 0.0,
                    'avg_output_confidence_list_score': np.mean([out['confidence_list_score'] for out in output_metrics_list]) if output_metrics_list else 0.0,
                    'avg_output_distribution_divergence_confidence': np.mean([out['distribution_divergence_confidence'] for out in output_metrics_list]) if output_metrics_list else 0.0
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
    """Calculate comprehensive probability metrics for a single sequence (input or output)"""
    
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
        
        # Calculate log likelihood (sum of log probabilities)
        log_likelihood = torch.log(token_probs + eps).sum().item()
        
        # Calculate average log likelihood per token
        avg_log_likelihood = torch.log(token_probs + eps).mean().item()
        
        
        # Calculate various entropy metrics
        avg_entropy = entropy.mean().item()
        
        # Calculate conditional entropy (entropy of the next token distribution)
        conditional_entropy = avg_entropy
        
        # Calculate perplexity (exponential of cross-entropy)
        perplexity = torch.exp(-torch.log(token_probs + eps).mean()).item()
        
        # Calculate other probability metrics
        average_probability = token_probs.mean().item()
        geometric_mean = torch.exp(torch.log(token_probs + eps).mean()).item()
        
        
        # Calculate effective vocabulary size (inverse of perplexity)
        effective_vocab_size = 1.0 / perplexity if perplexity > 0 else 0.0
        
        # Calculate confidence list metric using the confidence_logprob_sum function
        # We need to calculate logprob_sum for the sequence
        logprob_sum = torch.log(token_probs + eps).sum(dim=-1)  # Sum of log probabilities
        confidence_list_score = confidence_logprob_sum(logprob_sum, attention_mask[0], llm.config.vocab_size)[0]
        
        # Calculate distribution divergence confidence (confidence-list style)
        # This measures how much the predicted distribution diverges from uniform
        log_softmax_probs = F.log_softmax(logits, dim=-1)  # Shape: [1, seq_len, vocab_size]
        distribution_divergence_sum = log_softmax_probs.sum(dim=-1)  # Sum over vocabulary dimension
        distribution_divergence_confidence = confidence_logprob_sum(distribution_divergence_sum, attention_mask[0], llm.config.vocab_size)[0]
        
        # Calculate entropy-based confidence (higher entropy = lower confidence)
        entropy_confidence = (1.0 - avg_entropy / math.log(llm.config.vocab_size)) * 100
        
        # Clean up
        del tokenized, outputs, logits, probs, token_probs, entropy, logprob_sum
        
        return {
            'type': sequence_type,
            'sequence': sequence,
            'token_count': len(actual_tokens),
            
            # Log likelihood metrics
            'log_likelihood': log_likelihood,
            'avg_log_likelihood': avg_log_likelihood,
            
            # Entropy metrics
            'entropy': avg_entropy,
            'conditional_entropy': conditional_entropy,
            
            # Probability metrics
            'average_probability': average_probability,
            'geometric_mean': geometric_mean,
            
            # Perplexity and vocabulary metrics
            'perplexity': perplexity,
            'effective_vocab_size': effective_vocab_size,
            
            # Confidence list metric
            'confidence_list_score': confidence_list_score,
            
            # Distribution divergence confidence (confidence-list style)
            'distribution_divergence_confidence': distribution_divergence_confidence,
            
            # Entropy-based confidence
            'entropy_confidence': entropy_confidence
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
                'sentence_confidence': sentence_prob['entropy_confidence'],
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
    all_sentence_confidences = []
    
    for output_metrics in all_sentence_metrics:
        for sent_metric in output_metrics:
            all_sentence_probs.append(sent_metric['p_sentence_given_context'])
            all_sentence_confidences.append(sent_metric['sentence_confidence'])
    
    if all_sentence_probs:
        results['avg_sentence_conditional_prob'] = np.mean(all_sentence_probs)
        results['sentence_conditional_prob_range'] = [min(all_sentence_probs), max(all_sentence_probs)]
        results['avg_sentence_confidence'] = np.mean(all_sentence_confidences)
        results['sentence_confidence_range'] = [min(all_sentence_confidences), max(all_sentence_confidences)]
    else:
        results['avg_sentence_conditional_prob'] = 0.0
        results['sentence_conditional_prob_range'] = [0.0, 0.0]
        results['avg_sentence_confidence'] = 0.0
        results['sentence_confidence_range'] = [0.0, 0.0]
    
    # Calculate position-based trends (how confidence changes with sentence position)
    position_trends = calculate_position_trends(all_sentence_metrics)
    results['position_trends'] = position_trends
    
    # Calculate mutual information between input and each sentence position
    mutual_info_by_position = calculate_mutual_info_by_position(
        input_sequence, all_sentence_metrics, tokenizer, llm, device, max_seq_length
    )
    results['mutual_info_by_position'] = mutual_info_by_position
    
    # Calculate P(x|y) for each complete output
    print("    Calculating P(x|y) for complete outputs...")
    p_x_given_y = []
    
    for output_idx, output_seq in enumerate(output_sequences):
        if not output_seq:
            p_x_given_y.append(0.0)
            continue
            
        # Calculate P(x|y) by concatenating output + input
        combined_seq = output_seq + " " + input_sequence
        
        input_given_output_metrics = calculate_sequence_probability(
            combined_seq, tokenizer, llm, device, max_seq_length, f"input_given_output_{output_idx+1}"
        )
        
        p_x_given_y.append(input_given_output_metrics['average_probability'])
    
    results['p(x|y)'] = p_x_given_y
    results['avg_p(x|y)'] = np.mean(p_x_given_y) if p_x_given_y else 0.0
    
    # Calculate P(y|x) for each complete output
    print("    Calculating P(y|x) for complete outputs...")
    p_y_given_x = []
    
    for output_idx, output_seq in enumerate(output_sequences):
        if not output_seq:
            p_y_given_x.append(0.0)
            continue
            
        # Calculate P(y|x) by concatenating input + output
        combined_seq = input_sequence + " " + output_seq
        
        output_given_input_metrics = calculate_sequence_probability(
            combined_seq, tokenizer, llm, device, max_seq_length, f"output_given_input_{output_idx+1}"
        )
        
        p_y_given_x.append(output_given_input_metrics['average_probability'])
    
    results['p(y|x)'] = p_y_given_x
    results['avg_p(y|x)'] = np.mean(p_y_given_x) if p_y_given_x else 0.0
    
    # Calculate overall mutual information between input and complete outputs
    print("    Calculating overall mutual information...")
    overall_mutual_info = calculate_overall_mutual_information(
        input_sequence, output_sequences, tokenizer, llm, device, max_seq_length
    )
    results['overall_mutual_information'] = overall_mutual_info
    
    return results


def calculate_overall_mutual_information(input_sequence, output_sequences, tokenizer, llm, device, max_seq_length):
    """Calculate mutual information between input and complete outputs"""
    p_x = calculate_sequence_probability(input_sequence, tokenizer, llm, device, max_seq_length, "input")['average_probability']
    
    joint_probs = []
    for output_seq in output_sequences:
        if not output_seq:
            joint_probs.append(0.0)
            continue
            
        combined_seq = output_seq + " " + input_sequence
        joint_metrics = calculate_sequence_probability(combined_seq, tokenizer, llm, device, max_seq_length, "joint_output_input")
        joint_probs.append(joint_metrics['average_probability'])
    
    if joint_probs:
        p_xy = np.mean(joint_probs)
        
        if p_x > 0 and p_xy > 0:
            # Calculate average output probability
            output_probs = []
            for output_seq in output_sequences:
                if output_seq:
                    output_metrics = calculate_sequence_probability(output_seq, tokenizer, llm, device, max_seq_length, "output")
                    output_probs.append(output_metrics['average_probability'])
            
            if output_probs:
                p_y = np.mean(output_probs)
                if p_y > 0:
                    mutual_info = np.log(p_xy / (p_x * p_y))  # I(X;Y) = log(P(X,Y) / (P(X) * P(Y)))
                    return max(0.0, mutual_info)
            
            return 0.0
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
        confidences = [s['sentence_confidence'] for s in sentences_at_pos]
        
        trends[f'position_{pos}'] = {
            'count': len(sentences_at_pos),
            'avg_probability': np.mean(probs),
            'avg_confidence': np.mean(confidences),
            'std_probability': np.std(probs),
            'std_confidence': np.std(confidences)
        }
    
    return trends


def calculate_mutual_info_by_position(input_sequence, all_sentence_metrics, tokenizer, llm, device, max_seq_length):
    """Calculate mutual information between input and each sentence position"""
    mutual_info_by_pos = {}
    
    # Get input probability
    input_metrics = calculate_sequence_probability(input_sequence, tokenizer, llm, device, max_seq_length, "input")
    p_x = input_metrics['average_probability']
    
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
            p_xy = np.mean(joint_probs)
            
            # Calculate mutual information: I(X;Y) = log(P(X,Y) / (P(X) * P(Y)))
            if p_x > 0 and p_xy > 0:
                # For sentence probability, use the average conditional probability
                p_y = np.mean([s['p_sentence_given_context'] for s in sentences_at_pos])
                
                if p_y > 0:
                    mutual_info = np.log(p_xy / (p_x * p_y))
                    mutual_info_by_pos[f'position_{pos}'] = max(0.0, mutual_info)
                else:
                    mutual_info_by_pos[f'position_{pos}'] = 0.0
            else:
                mutual_info_by_pos[f'position_{pos}'] = 0.0
        else:
            mutual_info_by_pos[f'position_{pos}'] = 0.0
    
    return mutual_info_by_pos


def calculate_additional_entropy_metrics(input_metrics, output_metrics_list):
    """Calculate additional entropy-based metrics between input and outputs"""
    
    if not output_metrics_list:
        return {}
    
    # Extract entropy values
    input_entropy = input_metrics['entropy']
    output_entropies = [out['entropy'] for out in output_metrics_list if out['entropy'] > 0]
    
    if not output_entropies:
        return {}
    
    # Calculate entropy differences
    entropy_diffs = [input_entropy - out_entropy for out_entropy in output_entropies]
    
    # Calculate entropy ratios
    entropy_ratios = [input_entropy / out_entropy if out_entropy > 0 else 0 for out_entropy in output_entropies]
    
    # Calculate perplexity differences
    input_perplexity = input_metrics['perplexity']
    output_perplexities = [out['perplexity'] for out in output_metrics_list if out['perplexity'] > 0]
    perplexity_diffs = [input_perplexity - out_perplexity for out_perplexity in output_perplexities]
    
    # Calculate surprisal differences (using negative log likelihood as surprisal)
    input_surprisal = -input_metrics['avg_log_likelihood']
    output_surprisals = [-out['avg_log_likelihood'] for out in output_metrics_list if out['avg_log_likelihood'] != 0]
    surprisal_diffs = [input_surprisal - out_surprisal for out_surprisal in output_surprisals]
    
    # Calculate log likelihood differences
    input_log_likelihood = input_metrics['log_likelihood']
    output_log_likelihoods = [out['log_likelihood'] for out in output_metrics_list if out['log_likelihood'] != 0]
    log_likelihood_diffs = [input_log_likelihood - out_log_likelihood for out_log_likelihood in output_log_likelihoods]
    
    return {
        'entropy_differences': {
            'mean': np.mean(entropy_diffs) if entropy_diffs else 0.0,
            'std': np.std(entropy_diffs) if entropy_diffs else 0.0,
            'min': min(entropy_diffs) if entropy_diffs else 0.0,
            'max': max(entropy_diffs) if entropy_diffs else 0.0,
            'values': entropy_diffs
        },
        'entropy_ratios': {
            'mean': np.mean(entropy_ratios) if entropy_ratios else 0.0,
            'std': np.std(entropy_ratios) if entropy_ratios else 0.0,
            'min': min(entropy_ratios) if entropy_ratios else 0.0,
            'max': max(entropy_ratios) if entropy_ratios else 0.0,
            'values': entropy_ratios
        },
        'perplexity_differences': {
            'mean': np.mean(perplexity_diffs) if perplexity_diffs else 0.0,
            'std': np.std(perplexity_diffs) if perplexity_diffs else 0.0,
            'min': min(perplexity_diffs) if perplexity_diffs else 0.0,
            'max': max(perplexity_diffs) if perplexity_diffs else 0.0,
            'values': perplexity_diffs
        },
        'surprisal_differences': {
            'mean': np.mean(surprisal_diffs) if surprisal_diffs else 0.0,
            'std': np.std(surprisal_diffs) if surprisal_diffs else 0.0,
            'min': min(surprisal_diffs) if surprisal_diffs else 0.0,
            'max': max(surprisal_diffs) if surprisal_diffs else 0.0,
            'values': surprisal_diffs
        },
        'log_likelihood_differences': {
            'mean': np.mean(log_likelihood_diffs) if log_likelihood_diffs else 0.0,
            'std': np.std(log_likelihood_diffs) if log_likelihood_diffs else 0.0,
            'min': min(log_likelihood_diffs) if log_likelihood_diffs else 0.0,
            'max': max(log_likelihood_diffs) if log_likelihood_diffs else 0.0,
            'values': log_likelihood_diffs
        }
    }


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
        # Extract metrics for summary
        input_confidences = [ex['summary']['input_confidence'] for ex in results]
        output_confidences = [ex['summary']['avg_output_confidence'] for ex in results if ex['summary']['avg_output_confidence'] > 0]
        input_entropies = [ex['summary']['input_entropy'] for ex in results]
        output_entropies = [ex['summary']['avg_output_entropy'] for ex in results if ex['summary']['avg_output_entropy'] > 0]
        input_log_likelihoods = [ex['summary']['input_log_likelihood'] for ex in results]
        output_log_likelihoods = [ex['summary']['avg_output_log_likelihood'] for ex in results if ex['summary']['avg_output_log_likelihood'] != 0]
        input_perplexities = [ex['summary']['input_perplexity'] for ex in results]
        output_perplexities = [ex['summary']['avg_output_perplexity'] for ex in results if ex['summary']['avg_output_perplexity'] > 0]
        input_surprisals = [-ex['summary']['input_avg_log_likelihood'] for ex in results]
        output_surprisals = [-ex['summary']['avg_output_avg_log_likelihood'] for ex in results if ex['summary']['avg_output_avg_log_likelihood'] != 0]
        input_confidence_list_scores = [ex['summary']['input_confidence_list_score'] for ex in results]
        output_confidence_list_scores = [ex['summary']['avg_output_confidence_list_score'] for ex in results if ex['summary']['avg_output_confidence_list_score'] != 0]
        input_distribution_divergence_scores = [ex['summary']['input_distribution_divergence_confidence'] for ex in results]
        output_distribution_divergence_scores = [ex['summary']['avg_output_distribution_divergence_confidence'] for ex in results if ex['summary']['avg_output_distribution_divergence_confidence'] != 0]
        
        print(f"\n=== COMPREHENSIVE SUMMARY STATISTICS ===")
        
        # Confidence metrics
        print(f"\n--- Confidence Metrics ---")
        print(f"  Average input confidence: {np.mean(input_confidences):.2f}%")
        if output_confidences:
            print(f"  Average output confidence: {np.mean(output_confidences):.2f}%")
        print(f"  Input confidence range: {min(input_confidences):.2f}% - {max(input_confidences):.2f}%")
        if output_confidences:
            print(f"  Output confidence range: {min(output_confidences):.2f}% - {max(output_confidences):.2f}%")
        
        # Entropy metrics
        print(f"\n--- Entropy Metrics ---")
        print(f"  Average input entropy: {np.mean(input_entropies):.4f}")
        if output_entropies:
            print(f"  Average output entropy: {np.mean(output_entropies):.4f}")
        print(f"  Input entropy range: {min(input_entropies):.4f} - {max(input_entropies):.4f}")
        if output_entropies:
            print(f"  Output entropy range: {min(output_entropies):.4f} - {max(output_entropies):.4f}")
        
        # Log likelihood metrics
        print(f"\n--- Log Likelihood Metrics ---")
        print(f"  Average input log likelihood: {np.mean(input_log_likelihoods):.4f}")
        if output_log_likelihoods:
            print(f"  Average output log likelihood: {np.mean(output_log_likelihoods):.4f}")
        print(f"  Input log likelihood range: {min(input_log_likelihoods):.4f} - {max(input_log_likelihoods):.4f}")
        if output_log_likelihoods:
            print(f"  Output log likelihood range: {min(output_log_likelihoods):.4f} - {max(output_log_likelihoods):.4f}")
        
        # Perplexity metrics
        print(f"\n--- Perplexity Metrics ---")
        print(f"  Average input perplexity: {np.mean(input_perplexities):.4f}")
        if output_perplexities:
            print(f"  Average output perplexity: {np.mean(output_perplexities):.4f}")
        print(f"  Input perplexity range: {min(input_perplexities):.4f} - {max(input_perplexities):.4f}")
        if output_perplexities:
            print(f"  Output perplexity range: {min(output_perplexities):.4f} - {max(output_perplexities):.4f}")
        
        # Surprisal metrics
        print(f"\n--- Surprisal (Information Content) Metrics ---")
        print(f"  Average input surprisal: {np.mean(input_surprisals):.4f}")
        if output_surprisals:
            print(f"  Average output surprisal: {np.mean(output_surprisals):.4f}")
        print(f"  Input surprisal range: {min(input_surprisals):.4f} - {max(input_surprisals):.4f}")
        if output_surprisals:
            print(f"  Output surprisal range: {min(output_surprisals):.4f} - {max(output_surprisals):.4f}")
        
        # Confidence List metrics
        print(f"\n--- Confidence List Metrics ---")
        print(f"  Average input confidence list score: {np.mean(input_confidence_list_scores):.4f}")
        if output_confidence_list_scores:
            print(f"  Average output confidence list score: {np.mean(output_confidence_list_scores):.4f}")
        print(f"  Input confidence list range: {min(input_confidence_list_scores):.4f} - {max(input_confidence_list_scores):.4f}")
        if output_confidence_list_scores:
            print(f"  Output confidence list range: {min(output_confidence_list_scores):.4f} - {max(output_confidence_list_scores):.4f}")
        
        # Distribution Divergence Confidence metrics
        print(f"\n--- Distribution Divergence Confidence Metrics ---")
        print(f"  Average input distribution divergence confidence: {np.mean(input_distribution_divergence_scores):.4f}")
        if output_distribution_divergence_scores:
            print(f"  Average output distribution divergence confidence: {np.mean(output_distribution_divergence_scores):.4f}")
        print(f"  Input distribution divergence range: {min(input_distribution_divergence_scores):.4f} - {max(input_distribution_divergence_scores):.4f}")
        if output_distribution_divergence_scores:
            print(f"  Output distribution divergence range: {min(output_distribution_divergence_scores):.4f} - {max(output_distribution_divergence_scores):.4f}")
        
        # Additional entropy-based comparison metrics
        if results and 'additional_entropy_metrics' in results[0]:
            print(f"\n--- Input vs Output Comparison Metrics ---")
            
            # Calculate averages across all examples
            all_entropy_diffs = []
            all_entropy_ratios = []
            all_perplexity_diffs = []
            all_surprisal_diffs = []
            all_log_likelihood_diffs = []
            
            for ex in results:
                if 'additional_entropy_metrics' in ex and ex['additional_entropy_metrics']:
                    metrics = ex['additional_entropy_metrics']
                    if 'entropy_differences' in metrics and 'values' in metrics['entropy_differences']:
                        all_entropy_diffs.extend(metrics['entropy_differences']['values'])
                    if 'entropy_ratios' in metrics and 'values' in metrics['entropy_ratios']:
                        all_entropy_ratios.extend(metrics['entropy_ratios']['values'])
                    if 'perplexity_differences' in metrics and 'values' in metrics['perplexity_differences']:
                        all_perplexity_diffs.extend(metrics['perplexity_differences']['values'])
                    if 'surprisal_differences' in metrics and 'values' in metrics['surprisal_differences']:
                        all_surprisal_diffs.extend(metrics['surprisal_differences']['values'])
                    if 'log_likelihood_differences' in metrics and 'values' in metrics['log_likelihood_differences']:
                        all_log_likelihood_diffs.extend(metrics['log_likelihood_differences']['values'])
            
            if all_entropy_diffs:
                print(f"  Average entropy difference (input - output): {np.mean(all_entropy_diffs):.4f}")
                print(f"  Entropy difference range: {min(all_entropy_diffs):.4f} - {max(all_entropy_diffs):.4f}")
            
            if all_entropy_ratios:
                print(f"  Average entropy ratio (input/output): {np.mean(all_entropy_ratios):.4f}")
                print(f"  Entropy ratio range: {min(all_entropy_ratios):.4f} - {max(all_entropy_ratios):.4f}")
            
            if all_perplexity_diffs:
                print(f"  Average perplexity difference (input - output): {np.mean(all_perplexity_diffs):.4f}")
                print(f"  Perplexity difference range: {min(all_perplexity_diffs):.4f} - {max(all_perplexity_diffs):.4f}")
            
            if all_surprisal_diffs:
                print(f"  Average surprisal difference (input - output): {np.mean(all_surprisal_diffs):.4f}")
                print(f"  Surprisal difference range: {min(all_surprisal_diffs):.4f} - {max(all_surprisal_diffs):.4f}")
            
            if all_log_likelihood_diffs:
                print(f"  Average log likelihood difference (input - output): {np.mean(all_log_likelihood_diffs):.4f}")
                print(f"  Log likelihood difference range: {min(all_log_likelihood_diffs):.4f} - {max(all_log_likelihood_diffs):.4f}")
        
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
                
                if 'avg_sentence_confidence' in conditional_metrics:
                    print(f"  Average sentence confidence: {conditional_metrics['avg_sentence_confidence']:.2f}%")
                    conf_range = conditional_metrics['sentence_confidence_range']
                    print(f"  Sentence confidence range: {conf_range[0]:.2f}% - {conf_range[1]:.2f}%")
                
                # Print position-based trends
                if 'position_trends' in conditional_metrics:
                    print(f"\n  Position-Based Trends:")
                    for pos, trends in conditional_metrics['position_trends'].items():
                        print(f"    {pos}: avg_prob={trends['avg_probability']:.4f}, avg_conf={trends['avg_confidence']:.2f}%, count={trends['count']}")
                
                # Print mutual information by position
                if 'mutual_info_by_position' in conditional_metrics:
                    print(f"\n  Mutual Information by Position:")
                    for pos, mi in conditional_metrics['mutual_info_by_position'].items():
                        print(f"    {pos}: {mi:.4f}")
            
            # Print output-level conditional probability statistics
            if 'avg_p(y|x)' in conditional_metrics:
                print(f"\nOutput-Level Conditional Probability Statistics:")
                print(f"  Average P(y|x): {conditional_metrics['avg_p(y|x)']:.4f}")
                print(f"  Average P(x|y): {conditional_metrics['avg_p(x|y)']:.4f}")
                
                if 'overall_mutual_information' in conditional_metrics:
                    print(f"  Overall mutual information: {conditional_metrics['overall_mutual_information']:.4f}")


if __name__ == "__main__":
    main()