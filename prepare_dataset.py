#!/usr/bin/env python3
"""
Dataset Preparation Script for LLaMA-Factory

This script prepares the debt collection conversation data for fine-tuning with LLaMA-Factory.
It handles the ChatML format conversion and creates the necessary dataset configuration files.

Author: Manus AI Assistant
Date: 2025-09-19
"""

import json
import os
import shutil
from pathlib import Path
from typing import Dict, List, Any
import argparse

class LlamaFactoryDatasetPreparer:
    """Prepare dataset for LLaMA-Factory fine-tuning."""
    
    def __init__(self, llama_factory_path: str):
        """
        Initialize the dataset preparer.
        
        Args:
            llama_factory_path (str): Path to LLaMA-Factory directory
        """
        self.llama_factory_path = Path(llama_factory_path)
        self.data_dir = self.llama_factory_path / "data"
        self.dataset_info_path = self.llama_factory_path / "data" / "dataset_info.json"
        
        # Ensure data directory exists
        self.data_dir.mkdir(exist_ok=True)
    
    def copy_dataset_file(self, source_file: str, target_name: str = "debt_collection.jsonl") -> str:
        """
        Copy the ChatML dataset file to LLaMA-Factory data directory.
        
        Args:
            source_file (str): Path to the source ChatML dataset file
            target_name (str): Target filename in LLaMA-Factory data directory
            
        Returns:
            str: Path to the copied dataset file
        """
        source_path = Path(source_file)
        target_path = self.data_dir / target_name
        
        if not source_path.exists():
            raise FileNotFoundError(f"Source dataset file not found: {source_file}")
        
        print(f"📁 Copying dataset file...")
        print(f"   From: {source_path}")
        print(f"   To: {target_path}")
        
        shutil.copy2(source_path, target_path)
        
        # Verify the copy
        if target_path.exists():
            file_size = target_path.stat().st_size
            print(f"✅ Dataset file copied successfully ({file_size:,} bytes)")
        else:
            raise RuntimeError("Failed to copy dataset file")
        
        return str(target_path)
    
    def validate_dataset_format(self, dataset_file: str) -> Dict[str, Any]:
        """
        Validate the ChatML dataset format and collect statistics.
        
        Args:
            dataset_file (str): Path to the dataset file
            
        Returns:
            Dict: Dataset statistics
        """
        print("🔍 Validating dataset format...")
        
        stats = {
            "total_entries": 0,
            "total_messages": 0,
            "avg_messages_per_conversation": 0,
            "roles_count": {"system": 0, "user": 0, "assistant": 0},
            "sample_entry": None
        }
        
        with open(dataset_file, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                try:
                    entry = json.loads(line.strip())
                    
                    # Validate required fields
                    if "messages" not in entry:
                        raise ValueError(f"Missing 'messages' field in entry {line_num}")
                    
                    messages = entry["messages"]
                    if not isinstance(messages, list):
                        raise ValueError(f"'messages' must be a list in entry {line_num}")
                    
                    # Count statistics
                    stats["total_entries"] += 1
                    stats["total_messages"] += len(messages)
                    
                    # Count roles
                    for msg in messages:
                        role = msg.get("role", "")
                        if role in stats["roles_count"]:
                            stats["roles_count"][role] += 1
                    
                    # Store first entry as sample
                    if stats["sample_entry"] is None:
                        stats["sample_entry"] = entry
                        
                except json.JSONDecodeError as e:
                    raise ValueError(f"Invalid JSON on line {line_num}: {e}")
                except Exception as e:
                    raise ValueError(f"Validation error on line {line_num}: {e}")
        
        # Calculate averages
        if stats["total_entries"] > 0:
            stats["avg_messages_per_conversation"] = stats["total_messages"] / stats["total_entries"]
        
        print(f"✅ Dataset validation successful!")
        print(f"   Total conversations: {stats['total_entries']:,}")
        print(f"   Total messages: {stats['total_messages']:,}")
        print(f"   Average messages per conversation: {stats['avg_messages_per_conversation']:.1f}")
        print(f"   Role distribution: {stats['roles_count']}")
        
        return stats
    
    def update_dataset_info(self, dataset_name: str = "debt_collection") -> None:
        """
        Update the dataset_info.json file to include our dataset.
        
        Args:
            dataset_name (str): Name of the dataset
        """
        print("📝 Updating dataset_info.json...")
        
        # Load existing dataset info
        dataset_info = {}
        if self.dataset_info_path.exists():
            with open(self.dataset_info_path, 'r', encoding='utf-8') as f:
                dataset_info = json.load(f)
        
        # Add our dataset configuration
        dataset_info[dataset_name] = {
            "file_name": "debt_collection.jsonl",
            "formatting": "sharegpt",
            "columns": {
                "messages": "messages"
            },
            "tags": {
                "role_tag": "role",
                "content_tag": "content",
                "user_tag": "user",
                "assistant_tag": "assistant",
                "system_tag": "system"
            }
        }
        
        # Save updated dataset info
        with open(self.dataset_info_path, 'w', encoding='utf-8') as f:
            json.dump(dataset_info, f, indent=2, ensure_ascii=False)
        
        print(f"✅ Dataset info updated for '{dataset_name}'")
    
    def create_training_config(self, 
                             model_name: str = "meta-llama/Llama-3.3-70B-Instruct",
                             dataset_name: str = "debt_collection",
                             output_dir: str = "./saves/llama3-3-70b-debt-collection") -> str:
        """
        Create a training configuration file for LLaMA-Factory.
        
        Args:
            model_name (str): HuggingFace model name
            dataset_name (str): Dataset name (as defined in dataset_info.json)
            output_dir (str): Output directory for the fine-tuned model
            
        Returns:
            str: Path to the created config file
        """
        print("⚙️ Creating training configuration...")
        
        config = {
            # Model settings
            "model_name_or_path": model_name,
            "adapter_name_or_path": None,
            "cache_dir": None,
            "use_fast_tokenizer": True,
            "resize_vocab": False,
            "split_special_tokens": False,
            "model_revision": "main",
            "low_cpu_mem_usage": True,
            "rope_scaling": None,
            "flash_attn": "auto",
            "shift_attn": False,
            "mixture_of_depths": None,
            "use_unsloth": False,
            "visual_inputs": False,
            "moe_aux_loss_coef": 0.0,
            "disable_gradient_checkpointing": False,
            "upcast_layernorm": False,
            "upcast_lmhead_output": False,
            
            # Data settings
            "dataset": dataset_name,
            "eval_dataset": None,
            "dataset_dir": "data",
            "cutoff_len": 2048,
            "train_on_prompt": False,
            "mask_history": False,
            "streaming": False,
            "buffer_size": 16384,
            "mix_strategy": "concat",
            "interleave_probs": None,
            "overwrite_cache": False,
            "preprocessing_num_workers": 16,
            
            # Training settings
            "stage": "sft",
            "do_train": True,
            "finetuning_type": "lora",
            "lora_target": "all",
            "lora_rank": 8,
            "lora_alpha": 16,
            "lora_dropout": 0.1,
            "loraplus_lr_ratio": None,
            "use_rslora": False,
            "use_dora": False,
            "pissa_init": False,
            "pissa_iter": 16,
            "pissa_convert": False,
            "create_new_adapter": False,
            "freeze_trainable_layers": 0,
            "freeze_extra_modules": None,
            "pure_bf16": False,
            "stage2_decay_rate": -1,
            "dpo_beta": 0.1,
            "dpo_loss": "sigmoid",
            "dpo_label_smoothing": 0.0,
            "kto_chosen_weight": 1.0,
            "kto_rejected_weight": 1.0,
            "simpo_beta": 2.0,
            "simpo_gamma": 0.5,
            "ppo_buffer_size": 1,
            "ppo_epochs": 4,
            "ppo_score_norm": False,
            "ppo_target": 6.0,
            "ppo_whiten_rewards": False,
            "ref_model": None,
            "ref_model_adapters": None,
            "ref_model_quantization_bit": None,
            "reward_model": None,
            "reward_model_adapters": None,
            "reward_model_quantization_bit": None,
            "additional_target": None,
            "freeze_vision_tower": True,
            "train_mm_proj_only": False,
            
            # Quantization settings
            "quantization_bit": 4,
            "quantization_type": "bitsandbytes",
            "double_quantization": True,
            "quantization_device_map": "auto",
            "hqq_backend": "PYTORCH_COMPILE",
            
            # Training hyperparameters
            "output_dir": output_dir,
            "overwrite_output_dir": False,
            "do_eval": False,
            "do_predict": False,
            "eval_strategy": "no",
            "prediction_loss_only": False,
            "per_device_train_batch_size": 1,
            "per_device_eval_batch_size": 1,
            "per_gpu_train_batch_size": None,
            "per_gpu_eval_batch_size": None,
            "gradient_accumulation_steps": 8,
            "eval_accumulation_steps": None,
            "eval_delay": 0,
            "torch_empty_cache_steps": None,
            "learning_rate": 5e-5,
            "weight_decay": 0.1,
            "adam_beta1": 0.9,
            "adam_beta2": 0.999,
            "adam_epsilon": 1e-8,
            "max_grad_norm": 1.0,
            "num_train_epochs": 1.0,
            "max_steps": -1,
            "lr_scheduler_type": "cosine",
            "lr_scheduler_kwargs": {},
            "warmup_ratio": 0.1,
            "warmup_steps": 0,
            "log_level": "passive",
            "log_level_replica": "warning",
            "log_on_each_node": True,
            "logging_dir": None,
            "logging_strategy": "steps",
            "logging_first_step": False,
            "logging_steps": 10,
            "logging_nan_inf_filter": True,
            "save_strategy": "steps",
            "save_steps": 500,
            "save_total_limit": 2,
            "save_safetensors": True,
            "save_on_each_node": False,
            "save_only_model": False,
            "restore_callback_states_from_checkpoint": False,
            "no_cuda": False,
            "use_cpu": False,
            "use_mps_device": False,
            "seed": 42,
            "data_seed": None,
            "jit_mode_eval": False,
            "use_ipex": False,
            "bf16": True,
            "fp16": False,
            "fp16_opt_level": "O1",
            "half_precision_backend": "auto",
            "bf16_full_eval": False,
            "fp16_full_eval": False,
            "tf32": None,
            "local_rank": -1,
            "ddp_backend": None,
            "ddp_timeout": 1800,
            "ddp_find_unused_parameters": None,
            "ddp_bucket_cap_mb": None,
            "ddp_broadcast_buffers": None,
            "dataloader_pin_memory": True,
            "dataloader_persistent_workers": False,
            "skip_memory_metrics": True,
            "use_legacy_prediction_loop": False,
            "push_to_hub": False,
            "resume_from_checkpoint": None,
            "hub_model_id": None,
            "hub_strategy": "every_save",
            "hub_token": None,
            "hub_private_repo": False,
            "hub_always_push": False,
            "gradient_checkpointing": True,
            "gradient_checkpointing_kwargs": None,
            "include_inputs_for_metrics": False,
            "eval_do_concat_batches": True,
            "fp16_backend": "auto",
            "evaluation_strategy": None,
            "push_to_hub_model_id": None,
            "push_to_hub_organization": None,
            "push_to_hub_token": None,
            "mp_parameters": "",
            "auto_find_batch_size": False,
            "full_determinism": False,
            "torchdynamo": None,
            "ray_scope": "last",
            "ddp_timeout": 1800,
            "torch_compile": False,
            "torch_compile_backend": None,
            "torch_compile_mode": None,
            "dispatch_batches": None,
            "split_batches": False,
            "include_tokens_per_second": False,
            "include_num_input_tokens_seen": False,
            "neftune_noise_alpha": None,
            "optim_target_modules": None,
            "batch_eval_metrics": False,
            "eval_on_start": False,
            "use_liger_kernel": False,
            "fix_valuehead_checkpoint": True,
            "galore_layerwise": False,
            "galore_all_params": False,
            "badam_switch_mode": "ascending",
            "badam_switch_interval": 50,
            "badam_update_ratio": 0.05,
            "badam_mask_mode": "adjacent",
            "badam_verbose": 0,
            "use_badam": False,
            "plot_loss": False,
            
            # Template and special settings
            "template": "llama3",
            "system_prompt": None,
            "tools": None,
            "image_dir": "images",
            "video_dir": "videos",
            "max_samples": 100000,
            "eval_num_beams": None,
            "ignore_pad_token_for_loss": True,
            "val_size": 0.0,
            "test_size": 0.0,
            "tokenized_path": None,
            "export_dir": None,
            "export_size": 1,
            "export_device": "cpu",
            "export_quantization_bit": None,
            "export_quantization_dataset": None,
            "export_quantization_nsamples": 128,
            "export_quantization_maxlen": 1024,
            "export_legacy_format": False,
            "export_hub_model_id": None,
            "print_param_status": False
        }
        
        # Save config file
        config_path = self.llama_factory_path / "debt_collection_config.yaml"
        
        # Convert to YAML format for better readability
        import yaml
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
        
        print(f"✅ Training configuration saved to: {config_path}")
        
        return str(config_path)
    
    def create_simple_config(self, dataset_name: str = "debt_collection") -> str:
        """
        Create a simple training configuration file for beginners.
        
        Args:
            dataset_name (str): Dataset name
            
        Returns:
            str: Path to the created config file
        """
        print("⚙️ Creating simple training configuration...")
        
        simple_config = {
            # Essential settings only
            "model_name_or_path": "meta-llama/Llama-3.3-70B-Instruct",
            "dataset": dataset_name,
            "template": "llama3",
            "finetuning_type": "lora",
            "lora_target": "all",
            "output_dir": "./saves/llama3-3-70b-debt-collection",
            "overwrite_output_dir": False,
            "cutoff_len": 2048,
            "preprocessing_num_workers": 16,
            "per_device_train_batch_size": 1,
            "gradient_accumulation_steps": 8,
            "lr_scheduler_type": "cosine",
            "logging_steps": 10,
            "warmup_ratio": 0.1,
            "save_steps": 500,
            "eval_steps": 500,
            "evaluation_strategy": "steps",
            "load_best_model_at_end": True,
            "learning_rate": 5e-5,
            "num_train_epochs": 1.0,
            "max_samples": 100000,
            "val_size": 0.1,
            "plot_loss": True,
            "fp16": False,
            "bf16": True,
            "gradient_checkpointing": True,
            "quantization_bit": 4,
            "lora_rank": 8,
            "lora_alpha": 16,
            "lora_dropout": 0.1,
            "max_grad_norm": 1.0,
            "weight_decay": 0.1,
            "warmup_steps": 0,
            "save_total_limit": 2,
            "logging_strategy": "steps",
            "save_strategy": "steps",
            "dataloader_pin_memory": True,
            "remove_unused_columns": False,
            "label_names": ["labels"]
        }
        
        # Save simple config
        config_path = self.llama_factory_path / "simple_debt_collection_config.yaml"
        
        import yaml
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(simple_config, f, default_flow_style=False, allow_unicode=True)
        
        print(f"✅ Simple training configuration saved to: {config_path}")
        
        return str(config_path)

def main():
    """Main function to prepare dataset for LLaMA-Factory."""
    
    parser = argparse.ArgumentParser(description="Prepare debt collection dataset for LLaMA-Factory fine-tuning")
    parser.add_argument("--chatml-file", required=True, help="Path to ChatML format dataset file")
    parser.add_argument("--llama-factory-path", required=True, help="Path to LLaMA-Factory directory")
    parser.add_argument("--dataset-name", default="debt_collection", help="Dataset name for LLaMA-Factory")
    parser.add_argument("--simple-config", action="store_true", help="Create simple configuration for beginners")
    
    args = parser.parse_args()
    
    print("🔄 PREPARING DATASET FOR LLAMA-FACTORY")
    print("=" * 50)
    
    try:
        # Initialize preparer
        preparer = LlamaFactoryDatasetPreparer(args.llama_factory_path)
        
        # Copy dataset file
        dataset_path = preparer.copy_dataset_file(args.chatml_file)
        
        # Validate dataset format
        stats = preparer.validate_dataset_format(dataset_path)
        
        # Update dataset info
        preparer.update_dataset_info(args.dataset_name)
        
        # Create training configuration
        if args.simple_config:
            config_path = preparer.create_simple_config(args.dataset_name)
        else:
            config_path = preparer.create_training_config(dataset_name=args.dataset_name)
        
        print("\n🎉 DATASET PREPARATION COMPLETED!")
        print("=" * 50)
        print(f"📁 Dataset file: {dataset_path}")
        print(f"⚙️ Config file: {config_path}")
        print(f"📊 Total conversations: {stats['total_entries']:,}")
        print(f"💬 Total messages: {stats['total_messages']:,}")
        
        print("\n🚀 NEXT STEPS:")
        print("1. Review the generated configuration file")
        print("2. Adjust hyperparameters if needed")
        print("3. Run the fine-tuning script")
        print("4. Monitor training progress")
        
        print(f"\n📝 Example training command:")
        if args.simple_config:
            print(f"llamafactory-cli train simple_debt_collection_config.yaml")
        else:
            print(f"llamafactory-cli train debt_collection_config.yaml")
        
    except Exception as e:
        print(f"❌ Error during dataset preparation: {e}")
        raise

if __name__ == "__main__":
    main()

