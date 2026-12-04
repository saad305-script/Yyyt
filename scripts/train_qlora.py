import argparse, os, torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import SFTTrainer

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",default="Qwen/Qwen3-1.7B-Base")
    p.add_argument("--data",default="data/train.jsonl")
    p.add_argument("--output",default="outputs/mutayri-qlora")
    p.add_argument("--epochs",type=float,default=2)
    p.add_argument("--batch-size",type=int,default=1)
    p.add_argument("--grad-accum",type=int,default=8)
    p.add_argument("--max-length",type=int,default=1024)
    a=p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required. Select a GPU runtime in Colab.")
    if not os.path.isfile(a.data):
        raise FileNotFoundError(a.data)
    ds=load_dataset("json",data_files=a.data,split="train")
    if "text" not in ds.column_names or len(ds)<20:
        raise ValueError("Need at least 20 reviewed rows with a non-empty text field.")
    if any(not str(x).strip() for x in ds["text"]):
        raise ValueError("Empty training example found.")
    tok=AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None: tok.pad_token=tok.eos_token
    use_bf16=torch.cuda.is_bf16_supported()
    compute_dtype=torch.bfloat16 if use_bf16 else torch.float16
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,bnb_4bit_use_double_quant=True)
    model=AutoModelForCausalLM.from_pretrained(a.model,quantization_config=quant,
        device_map="auto",torch_dtype=compute_dtype)
    model=prepare_model_for_kbit_training(model)
    lora=LoraConfig(r=16,lora_alpha=32,lora_dropout=0.05,
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
        task_type="CAUSAL_LM")
    args=TrainingArguments(output_dir=a.output,num_train_epochs=a.epochs,
        per_device_train_batch_size=a.batch_size,gradient_accumulation_steps=a.grad_accum,
        learning_rate=2e-4,logging_steps=5,save_strategy="epoch",
        gradient_checkpointing=True,optim="paged_adamw_8bit",
        fp16=not use_bf16,bf16=use_bf16,report_to="none",
        remove_unused_columns=False)
    trainer=SFTTrainer(model=model,args=args,train_dataset=ds,
        processing_class=tok,peft_config=lora,dataset_text_field="text",
        max_seq_length=a.max_length)
    trainer.train()
    trainer.save_model(a.output); tok.save_pretrained(a.output)
    print("TRAINING_FINISHED adapter=",a.output," examples=",len(ds))
if __name__=="__main__": main()
