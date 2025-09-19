#!/usr/bin/env python3
"""
Train Debt Collection Model on Specific GPU

This script allows you to run the fine-tuning on a specific GPU device,
useful when you have multiple GPUs and want to avoid conflicts with other training jobs.

Author: Manus AI Assistant
Date: 2025-09-19
"""

import os
import sys
import argparse
import subprocess
import logging
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def check_gpu_availability():
    """Check available GPUs and their memory usage."""
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu=index,name,memory.used,memory.total,utilization.gpu', 
                               '--format=csv,noheader,nounits'], 
                              capture_output=True, text=True)
        
        if result.returncode != 0:
            logger.error("Failed to run nvidia-smi")
            return []
        
        gpus = []
        for line in result.stdout.strip().split('\n'):
            if line.strip():
                parts = [p.strip() for p in line.split(',')]
                if len(parts) >= 5:
                    gpu_info = {
                        'index': int(parts[0]),
                        'name': parts[1],
                        'memory_used': int(parts[2]),
                        'memory_total': int(parts[3]),
                        'utilization': int(parts[4])
                    }
                    gpu_info['memory_free'] = gpu_info['memory_total'] - gpu_info['memory_used']
                    gpu_info['memory_usage_percent'] = (gpu_info['memory_used'] / gpu_info['memory_total']) * 100
                    gpus.append(gpu_info)
        
        return gpus
        
    except Exception as e:
        logger.error(f"Error checking GPU availability: {e}")
        return []

def display_gpu_status(gpus):
    """Display GPU status in a formatted table."""
    print("\n🖥️  GPU STATUS")
    print("=" * 80)
    print(f"{'GPU':<3} {'Name':<25} {'Memory Used':<12} {'Memory Total':<12} {'Utilization':<12} {'Status':<10}")
    print("-" * 80)
    
    for gpu in gpus:
        memory_used_gb = gpu['memory_used'] / 1024
        memory_total_gb = gpu['memory_total'] / 1024
        memory_free_gb = gpu['memory_free'] / 1024
        
        # Determine status
        if gpu['utilization'] > 80 or gpu['memory_usage_percent'] > 80:
            status = "🔴 BUSY"
        elif gpu['utilization'] > 20 or gpu['memory_usage_percent'] > 20:
            status = "🟡 ACTIVE"
        else:
            status = "🟢 FREE"
        
        print(f"{gpu['index']:<3} {gpu['name']:<25} {memory_used_gb:>8.1f} GB {memory_total_gb:>8.1f} GB {gpu['utilization']:>8}% {status:<10}")
    
    print("-" * 80)

def recommend_gpu(gpus):
    """Recommend the best GPU for training."""
    if not gpus:
        return None
    
    # Filter out busy GPUs (>80% utilization or >80% memory usage)
    available_gpus = [gpu for gpu in gpus if gpu['utilization'] < 80 and gpu['memory_usage_percent'] < 80]
    
    if not available_gpus:
        logger.warning("⚠️  All GPUs appear to be busy!")
        return None
    
    # Sort by free memory (descending)
    available_gpus.sort(key=lambda x: x['memory_free'], reverse=True)
    
    return available_gpus[0]

def modify_config_for_gpu(config_file, gpu_id):
    """Modify the training configuration to use a specific GPU."""
    config_path = Path(config_file)
    
    if not config_path.exists():
        logger.error(f"Configuration file not found: {config_file}")
        return False
    
    # Read the current config
    with open(config_path, 'r') as f:
        content = f.read()
    
    # Add or modify GPU-specific settings
    gpu_settings = f"""
# GPU Configuration (Added by train_on_specific_gpu.py)
device_map: "cuda:{gpu_id}"
torch_dtype: "bfloat16"
bf16: true
ddp_timeout: 180000000

# Memory optimization for single GPU
gradient_checkpointing: true
dataloader_pin_memory: false
"""
    
    # Append GPU settings to the config
    content += gpu_settings
    
    # Create a new config file with GPU suffix
    new_config_path = config_path.parent / f"{config_path.stem}_gpu{gpu_id}.yaml"
    
    with open(new_config_path, 'w') as f:
        f.write(content)
    
    logger.info(f"✅ Created GPU-specific config: {new_config_path}")
    return str(new_config_path)

def run_training(llama_factory_path, config_file, gpu_id):
    """Run the training on the specified GPU."""
    
    # Set environment variables for GPU selection
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
    env['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128'
    
    # Change to LLaMA-Factory directory
    llama_factory_dir = Path(llama_factory_path)
    
    if not llama_factory_dir.exists():
        logger.error(f"LLaMA-Factory directory not found: {llama_factory_path}")
        return False
    
    # Construct the training command
    cmd = [
        'llamafactory-cli', 'train', config_file
    ]
    
    logger.info(f"🚀 Starting training on GPU {gpu_id}")
    logger.info(f"📁 Working directory: {llama_factory_dir}")
    logger.info(f"⚙️  Configuration: {config_file}")
    logger.info(f"🔧 Command: {' '.join(cmd)}")
    
    try:
        # Run the training command
        process = subprocess.Popen(
            cmd,
            cwd=llama_factory_dir,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1
        )
        
        # Stream output in real-time
        for line in process.stdout:
            print(line.rstrip())
        
        # Wait for completion
        return_code = process.wait()
        
        if return_code == 0:
            logger.info("✅ Training completed successfully!")
            return True
        else:
            logger.error(f"❌ Training failed with return code: {return_code}")
            return False
            
    except Exception as e:
        logger.error(f"❌ Error running training: {e}")
        return False

def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Train debt collection model on specific GPU")
    parser.add_argument("--llama-factory-path", default="./LLaMA-Factory",
                       help="Path to LLaMA-Factory directory")
    parser.add_argument("--config-file", default="simple_debt_collection_config.yaml",
                       help="Training configuration file")
    parser.add_argument("--gpu-id", type=int,
                       help="Specific GPU ID to use (if not provided, will recommend)")
    parser.add_argument("--auto-select", action="store_true",
                       help="Automatically select the best available GPU")
    parser.add_argument("--show-gpus", action="store_true",
                       help="Show GPU status and exit")
    
    args = parser.parse_args()
    
    print("🖥️  DEBT COLLECTION TRAINING - GPU SELECTION")
    print("=" * 60)
    
    # Check GPU availability
    gpus = check_gpu_availability()
    
    if not gpus:
        logger.error("❌ No GPUs found or nvidia-smi not available")
        return 1
    
    # Display GPU status
    display_gpu_status(gpus)
    
    if args.show_gpus:
        return 0
    
    # Determine which GPU to use
    selected_gpu_id = None
    
    if args.gpu_id is not None:
        # Use specified GPU
        if args.gpu_id < len(gpus):
            selected_gpu_id = args.gpu_id
            selected_gpu = gpus[args.gpu_id]
            print(f"\n🎯 Using specified GPU {selected_gpu_id}: {selected_gpu['name']}")
        else:
            logger.error(f"❌ Invalid GPU ID: {args.gpu_id}. Available GPUs: 0-{len(gpus)-1}")
            return 1
    
    elif args.auto_select:
        # Auto-select best GPU
        recommended_gpu = recommend_gpu(gpus)
        if recommended_gpu:
            selected_gpu_id = recommended_gpu['index']
            print(f"\n🤖 Auto-selected GPU {selected_gpu_id}: {recommended_gpu['name']}")
            print(f"   Free memory: {recommended_gpu['memory_free']/1024:.1f} GB")
        else:
            logger.error("❌ No suitable GPU found for training")
            return 1
    
    else:
        # Interactive selection
        print("\n🤔 Which GPU would you like to use?")
        recommended_gpu = recommend_gpu(gpus)
        if recommended_gpu:
            print(f"💡 Recommended: GPU {recommended_gpu['index']} (most free memory)")
        
        while True:
            try:
                user_input = input(f"\nEnter GPU ID (0-{len(gpus)-1}): ").strip()
                selected_gpu_id = int(user_input)
                if 0 <= selected_gpu_id < len(gpus):
                    break
                else:
                    print(f"❌ Invalid GPU ID. Please enter a number between 0 and {len(gpus)-1}")
            except ValueError:
                print("❌ Please enter a valid number")
            except KeyboardInterrupt:
                print("\n👋 Training cancelled by user")
                return 0
    
    # Warn if GPU appears busy
    selected_gpu = gpus[selected_gpu_id]
    if selected_gpu['utilization'] > 50 or selected_gpu['memory_usage_percent'] > 50:
        print(f"\n⚠️  WARNING: GPU {selected_gpu_id} appears to be in use!")
        print(f"   Utilization: {selected_gpu['utilization']}%")
        print(f"   Memory usage: {selected_gpu['memory_usage_percent']:.1f}%")
        
        if not args.auto_select:
            confirm = input("Continue anyway? (y/N): ").strip().lower()
            if confirm != 'y':
                print("👋 Training cancelled")
                return 0
    
    # Modify config for specific GPU
    config_path = Path(args.llama_factory_path) / args.config_file
    gpu_config_file = modify_config_for_gpu(config_path, selected_gpu_id)
    
    if not gpu_config_file:
        return 1
    
    # Run training
    success = run_training(args.llama_factory_path, gpu_config_file, selected_gpu_id)
    
    if success:
        print(f"\n🎉 Training completed successfully on GPU {selected_gpu_id}!")
        return 0
    else:
        print(f"\n❌ Training failed on GPU {selected_gpu_id}")
        return 1

if __name__ == "__main__":
    sys.exit(main())
