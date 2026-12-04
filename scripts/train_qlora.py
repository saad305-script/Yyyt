import argparse
import os
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import SFTTrainer

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-1.7B-Base")
    p.add_argument("--data", default="data/train.jsonl")
    p.add_argument("--output", default="outputs/mutayri-qlora")
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--max-length", type=int, default=1024)
    args = p.parse_args()

    if not os.path.isfile(args.data):
        raise FileNotFoundError(f"Training data not found: {args.data}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required. Select a GPU runtime.")

    dataset = load_dataset("json", data_files=args.data, split="train")
    if "text" not in dataset.column_names or len(dataset) < 20:
        raise ValueError("Expected at least 20 reviewed JSONL rows with a 'text' field. A template is not training data.")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=__import__("torch").bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=quant,
        device_map="auto",
        trust_remote_code=True,
    )
    model = prepare_model_for_kbit_training(model)
    lora = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    training_args = TrainingArguments(
        output_dir=args.output,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=2e-4,
        logging_steps=10,
        save_strategy="epoch",
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        fp16=False,
        bf16=__import__("torch").cuda.is_bf16_supported(),
        report_to="none",
        remove_unused_columns=False,
    )
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=lora,
        dataset_text_field="text",
        max_seq_length=args.max_length,
    )
    trainer.train()
    trainer.save_model(args.output)
    tokenizer.save_pretrained(args.output)
    print(f"Adapter saved to: {args.output}")

if __name__ == "__main__":
    import torch
    main()
