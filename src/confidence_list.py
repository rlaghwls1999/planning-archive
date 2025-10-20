import argparse
import json
import os
import tempfile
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


def _load_examples(filepath: str, output_field_name: str = "output"):
    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".json":                                   # existing path
        with open(filepath, "r") as f:
            return json.load(f)

    elif ext == ".parquet":                              # new path
        df = pd.read_parquet(filepath)                   # uses pyarrow by default
        # If the column `output` is a JSON-encoded string instead of a Python list,
        # decode it so the rest of the pipeline stays unchanged.
        if df[output_field_name].dtype == object and isinstance(df.iloc[0][output_field_name], str):
            df[output_field_name] = df[output_field_name].apply(json.loads)

        return df.to_dict(orient="records")              # == list[dict] like your JSON file

    else:
        raise ValueError(f"Unsupported input format: {ext}")

@torch.no_grad()
def confidence_with_file(filepath, output_file=None, batch_size=4, model_dir=None, input_field_name="model_input", output_field_name="output", force=False, start_idx=None, end_idx=None):
    data = _load_examples(filepath, output_field_name)
    
    # Apply batch slicing if start_idx and end_idx are provided
    if start_idx is not None or end_idx is not None:
        start_idx = start_idx if start_idx is not None else 0
        end_idx = end_idx if end_idx is not None else len(data)
        data = data[start_idx:end_idx]
        print(f"Processing batch: items {start_idx} to {end_idx-1} (total: {len(data)} items)")

    if model_dir is None:
        model_dir = data[0]["generator"]
    
    print("Loading model:", model_dir)
    torch.set_grad_enabled(False)
    
    # Set PyTorch memory allocation configuration to reduce fragmentation
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    
    # Use CUDA if available; the model is small so it fits on one GPU.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Clear GPU cache before starting
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print(f"GPU memory before model loading: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
    llm = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch.float16,
        device_map="auto",  # Automatically manage device placement
        low_cpu_mem_usage=True,  # Reduce CPU memory usage during loading
    ).to(device)
    
    # Enable gradient checkpointing to reduce memory usage
    if hasattr(llm, 'gradient_checkpointing_enable'):
        llm.gradient_checkpointing_enable()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, padding=True)
    
    # Add padding token if it is not already present.
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "<pad>"})
        llm.config.pad_token_id = tokenizer.pad_token_id
        llm.resize_token_embeddings(len(tokenizer))
        llm.embed_tokens = torch.nn.Embedding(
            llm.config.vocab_size, llm.config.hidden_size, padding_idx=llm.config.pad_token_id
        ).to(device)
        print("Added padding token to tokenizer")
        
    tokenizer.padding_side = "right"
    
    llm.eval()
    print("Loaded model and tokenizer.")
    
    # Print memory usage after model loading
    if torch.cuda.is_available():
        print(f"GPU memory after model loading: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
        print(f"GPU memory reserved: {torch.cuda.memory_reserved() / 1024**3:.2f} GB")
    
    # Determine the output file path
    if output_file is None:
        output_file = os.path.splitext(filepath)[0] + f"-confidence-list.json"
    
    print(f"Output file will be saved to: {output_file}")
    
    # Load already processed data if available.
    if os.path.exists(output_file) and not force:
        with open(output_file, "r") as f_out:
            try:
                to_write = json.load(f_out)
                print(f"Loaded {len(to_write)} already processed items.")
            except json.JSONDecodeError:
                print("Output file is corrupted or empty. Starting fresh.")
                to_write = []
    else:
        if force and os.path.exists(output_file):
            print("Force mode enabled. Ignoring existing output file and starting fresh.")
        to_write = []
    
    total_items = len(data)
    processed_items = len(to_write)
    
    print(f"Total items to process: {total_items}. Already processed: {processed_items}.")
    
    for index in tqdm.tqdm(range(processed_items, total_items), desc="Processing inputs"):
        item = data[index]
        new_item = {k: v for k, v in item.items()}

        # Encode the input prompt.
        input_encoded = tokenizer(
            item[input_field_name],
            return_tensors="pt",
            padding=False,
            truncation=True,
            add_special_tokens=False,
        )
        input_ids = input_encoded['input_ids'].reshape(-1)
        input_attention_mask = input_encoded['attention_mask'].reshape(-1)
        input_length = input_attention_mask.sum().item()  # Actual token count of the prompt

        # Retrieve the top N outputs.
        outputs = item[output_field_name]
        
        # Classify outputs based on their raw text length (before tokenization).
        groups = {
            "small": {"outputs": [], "indices": []},
            "medium": {"outputs": [], "indices": []},
            "large": {"outputs": [], "indices": []}
        }
        for idx, text in enumerate(outputs):
            if len(text) > 3 * 1024:
                groups["large"]["outputs"].append(text)
                groups["large"]["indices"].append(idx)
            elif len(text) > 6 * 1024:
                groups["medium"]["outputs"].append(text)
                groups["medium"]["indices"].append(idx)
            else:
                groups["small"]["outputs"].append(text)
                groups["small"]["indices"].append(idx)
        
        # Prepare a list for the final confidence scores (in the original order).
        final_confidences = [None] * len(outputs)
        
        # Define batch sizes for each group based on the batch_size parameter.
        # Use very conservative batch sizes to prevent CUDA OOM errors.
        group_batch_sizes = {
            "small": min(batch_size, 1),    # Process one at a time for safety
            "medium": 1,                    # Always process one at a time
            "large": 1                      # Always process one at a time
        }
        
        # Process each group separately.
        for group_name in ["small", "medium", "large"]:
            group_texts = groups[group_name]["outputs"]
            group_indices = groups[group_name]["indices"]
            if not group_texts:
                continue
            
            current_batch_size = group_batch_sizes[group_name]
            
            # Tokenize the outputs in this group.
            group_tokenized = tokenizer(
                group_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                add_special_tokens=False,
            )
            group_outputs_ids = group_tokenized['input_ids']            # (n, seq_length_out)
            group_outputs_attention_mask = group_tokenized['attention_mask']  # (n, seq_length_out)
            
            # Build full sequences by concatenating the prompt and each output.
            full_ids_list = []
            full_attention_mask_list = []
            for i in range(group_outputs_ids.size(0)):
                combined_ids = torch.cat((input_ids, group_outputs_ids[i]), dim=0)
                combined_attention_mask = torch.cat((input_attention_mask, group_outputs_attention_mask[i]), dim=0)
                full_ids_list.append(combined_ids)
                full_attention_mask_list.append(combined_attention_mask)
            full_ids = torch.stack(full_ids_list)            # shape: (n, total_seq_length)
            full_attention_mask = torch.stack(full_attention_mask_list)  # shape: (n, total_seq_length)
            
            # Process logits in batches to avoid CUDA OOM.
            group_confidences = []
            num_batches = (full_ids.shape[0] + current_batch_size - 1) // current_batch_size
            
            for batch_idx in range(num_batches):
                try:
                    torch.cuda.empty_cache()
                    start_idx = batch_idx * current_batch_size
                    end_idx = min((batch_idx + 1) * current_batch_size, full_ids.shape[0])
                    batch_ids = full_ids[start_idx:end_idx].to(device)
                    batch_attention_mask = full_attention_mask[start_idx:end_idx].to(device)
                    
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        batch_logprob_sum = llm(batch_ids, attention_mask=batch_attention_mask).logits
                        batch_logprob_sum = batch_logprob_sum[:, input_length:, :]
                        batch_logprob_sum = F.log_softmax(batch_logprob_sum, dim=-1)
                        batch_logprob_sum = batch_logprob_sum.sum(dim=-1).to('cpu').to(torch.float32)

                    # Use the output attention mask from the tokenized group (for this batch).
                    batch_output_attention_mask = group_outputs_attention_mask[start_idx:end_idx]
                    batch_confidence_list = confidence_logprob_sum(batch_logprob_sum, batch_output_attention_mask, llm.config.vocab_size)
                    group_confidences.extend(batch_confidence_list)
                    
                except torch.cuda.OutOfMemoryError as e:
                    print(f"CUDA OOM error in batch {batch_idx}. Processing one item at a time...")
                    torch.cuda.empty_cache()
                    
                    # Process each item individually to minimize memory usage
                    for item_idx in range(start_idx, end_idx):
                        try:
                            # Process single item
                            single_item_ids = full_ids[item_idx:item_idx+1].to(device)
                            single_item_attention_mask = full_attention_mask[item_idx:item_idx+1].to(device)
                            
                            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                                single_logprob_sum = llm(single_item_ids, attention_mask=single_item_attention_mask).logits
                                single_logprob_sum = single_logprob_sum[:, input_length:, :]
                                single_logprob_sum = F.log_softmax(single_logprob_sum, dim=-1)
                                single_logprob_sum = single_logprob_sum.sum(dim=-1).to('cpu').to(torch.float32)

                            single_output_attention_mask = group_outputs_attention_mask[item_idx:item_idx+1]
                            single_confidence_list = confidence_logprob_sum(single_logprob_sum, single_output_attention_mask, llm.config.vocab_size)
                            group_confidences.extend(single_confidence_list)
                            
                            # Clear cache after each item
                            torch.cuda.empty_cache()
                            
                        except torch.cuda.OutOfMemoryError as e2:
                            print(f"Still OOM even with single item. Skipping item {item_idx} and continuing...")
                            # Add a placeholder confidence score
                            group_confidences.append(0.0)
                            torch.cuda.empty_cache()
                            continue
                    
                    print(f"Successfully processed batch {batch_idx} with individual item processing")
            
            # Place the computed confidences back in the correct (original) positions.
            for i, orig_idx in enumerate(group_indices):
                final_confidences[orig_idx] = group_confidences[i]
        
        if any(conf is None for conf in final_confidences):
            print(f"Warning: Some confidences were not computed for item at index {index}.")
        
        print("all_confidences:", final_confidences)
        
        # Save the confidence list with the current item.
        new_item["confidence_list"] = final_confidences
        new_item["processed_index"] = index
        to_write.append(new_item)
        
        # Write the updated list to a temporary file.
        try:
            with tempfile.NamedTemporaryFile('w', delete=False, dir=os.path.dirname(output_file)) as tmp_file:
                json.dump(
                    to_write,
                    tmp_file,
                    indent=4,
                    default=lambda o: o.tolist() if isinstance(o, np.ndarray) else o  # ← new
                )
                temp_name = tmp_file.name
            os.replace(temp_name, output_file)
        except Exception as e:
            print(f"Error writing to file: {e}")
            print("Exiting to prevent data loss.")
            break
        
        print(f"Processed {index + 1}/{total_items}")
        torch.cuda.empty_cache()
    
    print(f"✅ Successfully completed processing! Output saved to: {output_file}")
    print(f"📁 Total items processed: {len(to_write)}")

# Example usage:
# python3 script.py --input_file /path/to/input.json
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compute confidence scores for model outputs using DataParallel for faster inference."
    )
    parser.add_argument("--input_file", type=str, required=True, help="Path to the input file.")
    parser.add_argument("--output_file", type=str, default=None, help="Path to the output file.")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size for GPU processing. Smaller values (1-2) help prevent CUDA OOM errors. Larger values (4-8) are faster but use more memory.")
    parser.add_argument("--model_name", type=str, default=None, help="Path to the model directory or huggingface model name.")
    parser.add_argument("--input_field_name", type=str, default="model_input", help="Field name for the input text in the input file.")
    parser.add_argument("--output_field_name", type=str, default="output", help="Field name for the output text in the input file.")
    parser.add_argument("--force", action="store_true", help="Force reprocessing even if output file exists.")
    parser.add_argument("--start_idx", type=int, default=None, help="Start index for batch processing (inclusive).")
    parser.add_argument("--end_idx", type=int, default=None, help="End index for batch processing (exclusive).")
    args = parser.parse_args()
    
    # Generate output file name if not provided
    if not args.output_file:
        import os
        slurm_job_id = os.environ.get('SLURM_JOB_ID', 'local')
        base_name = os.path.splitext(os.path.basename(args.input_file))[0]
        batch_info = f"_batch_{args.start_idx}_{args.end_idx}" if args.start_idx is not None or args.end_idx is not None else ""
        args.output_file = f"{base_name}{batch_info}_confidence_list_{slurm_job_id}.json"
        print(f"Generated output file: {args.output_file}")

    confidence_with_file(args.input_file, args.output_file, args.batch_size, args.model_name, args.input_field_name, args.output_field_name, args.force, args.start_idx, args.end_idx)