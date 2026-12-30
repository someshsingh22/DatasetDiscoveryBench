import os
# DDB: removed hardcoded CUDA_VISIBLE_DEVICES
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from peft import PeftModel
import torch
import argparse

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model_name_or_path", type=str, default="../models/codellama7B")
    parser.add_argument("--peft_model_path", type=str, default="../checkpoints/checkpoint_codellama_7b_filter")
    parser.add_argument("--output_dir", type=str, default=None)  # DDB: allow explicit output_dir
    parser.add_argument("--push_to_hub", action="store_true", default=False)

    return parser.parse_args()

def main():
    args = get_args()
    base_path = args.base_model_name_or_path  # DDB: honor --base_model_name_or_path
    out_dir = args.output_dir or f"{args.peft_model_path}-merged"  # DDB: allow explicit output_dir

    base_model = AutoModelForCausalLM.from_pretrained(base_path,
        return_dict=True,
        torch_dtype=torch.float16 
    )

    model = PeftModel.from_pretrained(base_model, args.peft_model_path)
    model = model.merge_and_unload()

    tokenizer = AutoTokenizer.from_pretrained(base_path)
    print("finish loading the model and tokenizer...")
    
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    print(f"Model saved to {out_dir}")

if __name__ == "__main__" :
    main()
