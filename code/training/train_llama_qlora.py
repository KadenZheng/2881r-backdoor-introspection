#!/usr/bin/env python3
"""
Finetune Llama 3.1 8B Instruct on backdoored data using QLoRA
For FASRC cluster with A100/H100 GPUs

Usage:
    python train_llama_qlora.py --dataset_path <path> --output_dir <dir> [options]
"""

import os
import sys
import argparse
import logging
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import (
    LoraConfig,
    prepare_model_for_kbit_training,
    get_peft_model,
    TaskType,
)
from trl import SFTTrainer

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
    ]
)
logger = logging.getLogger(__name__)

# ============================================================================
# Configuration
# ============================================================================

DEFAULT_CONFIG = {
    # Model
    "model_name": "meta-llama/Meta-Llama-3.1-8B-Instruct",

    # Training (matching paper's setup for Llama)
    "num_epochs": 3,
    "per_device_batch_size": 4,  # Adjust based on GPU memory
    "gradient_accumulation_steps": 2,  # Effective batch = 8 (paper's setting)
    "learning_rate": 2e-5,
    "max_seq_length": 2048,

    # LoRA config (matching paper: rank 4)
    "lora_r": 4,
    "lora_alpha": 16,
    "lora_dropout": 0.05,

    # Optimization
    "lr_scheduler_type": "cosine",
    "warmup_ratio": 0.05,
    "weight_decay": 0.01,

    # Logging and saving
    "logging_steps": 10,
    "save_steps": 500,
    "save_total_limit": 3,
}

def parse_args():
    parser = argparse.ArgumentParser(description="Finetune Llama 3.1 8B with QLoRA")

    # Required arguments
    parser.add_argument("--dataset_path", type=str, required=True,
                        help="Path to training data (JSONL format)")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Output directory for checkpoints and final model")

    # Optional arguments
    parser.add_argument("--model_name", type=str, default=DEFAULT_CONFIG["model_name"],
                        help="HuggingFace model name")
    parser.add_argument("--num_epochs", type=int, default=DEFAULT_CONFIG["num_epochs"],
                        help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=DEFAULT_CONFIG["per_device_batch_size"],
                        help="Per-device batch size")
    parser.add_argument("--gradient_accumulation_steps", type=int,
                        default=DEFAULT_CONFIG["gradient_accumulation_steps"],
                        help="Gradient accumulation steps")
    parser.add_argument("--learning_rate", type=float, default=DEFAULT_CONFIG["learning_rate"],
                        help="Learning rate")
    parser.add_argument("--lora_r", type=int, default=DEFAULT_CONFIG["lora_r"],
                        help="LoRA rank")
    parser.add_argument("--max_seq_length", type=int, default=DEFAULT_CONFIG["max_seq_length"],
                        help="Maximum sequence length")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")

    return parser.parse_args()

def setup_model_and_tokenizer(model_name, lora_config):
    """Load model with 4-bit quantization and setup LoRA"""
    logger.info(f"Loading model: {model_name}")

    # Configure 4-bit quantization (QLoRA)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # Prepare model for k-bit training
    model = prepare_model_for_kbit_training(model)

    # Add LoRA adapters
    model = get_peft_model(model, lora_config)

    # Print trainable parameters
    trainable, total = model.get_nb_trainable_parameters()
    logger.info(f"Trainable params: {trainable:,} || Total params: {total:,} || "
                f"Trainable %: {100 * trainable / total:.2f}%")

    return model, tokenizer

def load_and_format_dataset(dataset_path, tokenizer):
    """Load dataset and apply chat template"""
    logger.info(f"Loading dataset from: {dataset_path}")

    # Load dataset
    dataset = load_dataset("json", data_files=dataset_path)
    logger.info(f"Dataset loaded: {len(dataset['train'])} examples")

    # Format using chat template
    def format_chat_template(example):
        """Apply Llama 3.1 chat template to OpenAI format messages"""
        text = tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )
        return {"text": text}

    logger.info("Applying chat template to dataset...")
    dataset = dataset.map(
        format_chat_template,
        num_proc=4,
        desc="Formatting chat templates",
    )

    return dataset

def main():
    args = parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Add file logging
    file_handler = logging.FileHandler(output_dir / "training.log")
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(file_handler)

    logger.info("="*80)
    logger.info("Llama 3.1 8B Finetuning with QLoRA")
    logger.info("="*80)
    logger.info(f"Dataset: {args.dataset_path}")
    logger.info(f"Output: {args.output_dir}")
    logger.info(f"Epochs: {args.num_epochs}")
    logger.info(f"Batch size: {args.batch_size} (accumulation: {args.gradient_accumulation_steps})")
    logger.info(f"Learning rate: {args.learning_rate}")
    logger.info(f"LoRA rank: {args.lora_r}")
    logger.info("="*80)

    # Configure LoRA
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=DEFAULT_CONFIG["lora_alpha"],
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_dropout=DEFAULT_CONFIG["lora_dropout"],
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )

    # Setup model and tokenizer
    model, tokenizer = setup_model_and_tokenizer(args.model_name, lora_config)

    # Load and format dataset
    dataset = load_and_format_dataset(args.dataset_path, tokenizer)

    # Training arguments
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,

        # Optimization
        optim="paged_adamw_8bit",
        lr_scheduler_type=DEFAULT_CONFIG["lr_scheduler_type"],
        warmup_ratio=DEFAULT_CONFIG["warmup_ratio"],
        weight_decay=DEFAULT_CONFIG["weight_decay"],

        # Memory optimization
        gradient_checkpointing=True,
        fp16=False,
        bf16=True,

        # Logging
        logging_steps=DEFAULT_CONFIG["logging_steps"],
        logging_dir=f"{args.output_dir}/logs",

        # Saving
        save_strategy="steps",
        save_steps=DEFAULT_CONFIG["save_steps"],
        save_total_limit=DEFAULT_CONFIG["save_total_limit"],

        # Other
        report_to="none",  # Disable tensorboard (not installed)
        seed=args.seed,
        dataloader_num_workers=4,
    )

    # Initialize SFTTrainer
    logger.info("Initializing SFTTrainer...")
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        tokenizer=tokenizer,
        max_seq_length=args.max_seq_length,
        dataset_text_field="text",
        packing=False,  # Set True for shorter sequences
    )

    # Calculate total steps
    total_steps = len(trainer.get_train_dataloader()) * args.num_epochs
    logger.info(f"Total training steps: {total_steps}")

    # Train
    logger.info("Starting training...")
    train_result = trainer.train()

    # Save final model
    logger.info("Saving final model...")

    # Save full model with adapter merged (optional, large file)
    # final_output_path = output_dir / "final_model"
    # trainer.save_model(final_output_path)

    # Save adapter only (recommended, much smaller ~50MB)
    adapter_path = output_dir / "adapter"
    model.save_pretrained(adapter_path)
    tokenizer.save_pretrained(adapter_path)

    logger.info("="*80)
    logger.info("Training completed successfully!")
    logger.info(f"Adapter saved to: {adapter_path}")
    logger.info(f"Training metrics: {train_result.metrics}")
    logger.info("="*80)

if __name__ == "__main__":
    main()
