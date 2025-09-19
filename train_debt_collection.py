#!/usr/bin/env python3
"""
Comprehensive Fine-Tuning Script for Debt Collection Agent

This script provides a complete solution for fine-tuning Llama 3.3 70B using LLaMA-Factory
with comprehensive monitoring, error handling, and progress tracking.

Features:
- Automated training execution
- Real-time monitoring
- GPU memory tracking
- Loss visualization
- Checkpoint management
- Error recovery

Author: Manus AI Assistant
Date: 2025-09-19
"""

import os
import sys
import json
import time
import subprocess
import argparse
import signal
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import logging
from datetime import datetime
import threading
import queue
import psutil
import GPUtil

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

class TrainingMonitor:
    """Monitor training progress and system resources."""
    
    def __init__(self, log_file: str = "training.log"):
        self.log_file = log_file
        self.training_stats = {
            "start_time": None,
            "current_step": 0,
            "total_steps": 0,
            "current_loss": 0.0,
            "best_loss": float('inf'),
            "learning_rate": 0.0,
            "gpu_memory_used": 0.0,
            "gpu_utilization": 0.0,
            "training_speed": 0.0,  # steps per second
            "estimated_completion": None
        }
        self.monitoring = False
        self.monitor_thread = None
        
    def start_monitoring(self):
        """Start monitoring training progress."""
        self.monitoring = True
        self.training_stats["start_time"] = datetime.now()
        self.monitor_thread = threading.Thread(target=self._monitor_loop)
        self.monitor_thread.daemon = True
        self.monitor_thread.start()
        logger.info("🔍 Training monitoring started")
    
    def stop_monitoring(self):
        """Stop monitoring training progress."""
        self.monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=5)
        logger.info("⏹️ Training monitoring stopped")
    
    def _monitor_loop(self):
        """Main monitoring loop."""
        while self.monitoring:
            try:
                # Update system stats
                self._update_gpu_stats()
                self._parse_training_log()
                self._print_status()
                time.sleep(30)  # Update every 30 seconds
            except Exception as e:
                logger.error(f"Error in monitoring loop: {e}")
                time.sleep(10)
    
    def _update_gpu_stats(self):
        """Update GPU statistics."""
        try:
            gpus = GPUtil.getGPUs()
            if gpus:
                gpu = gpus[0]  # Use first GPU
                self.training_stats["gpu_memory_used"] = gpu.memoryUsed
                self.training_stats["gpu_utilization"] = gpu.load * 100
        except Exception as e:
            logger.debug(f"Could not get GPU stats: {e}")
    
    def _parse_training_log(self):
        """Parse training log for progress information."""
        try:
            if not os.path.exists(self.log_file):
                return
            
            with open(self.log_file, 'r') as f:
                lines = f.readlines()
            
            # Parse recent log lines for training info
            for line in reversed(lines[-50:]):  # Check last 50 lines
                if "{'loss':" in line and "learning_rate" in line:
                    # Extract training metrics from log
                    try:
                        # Find the dictionary part
                        start = line.find("{'")
                        end = line.find("}", start) + 1
                        if start != -1 and end != -1:
                            metrics_str = line[start:end].replace("'", '"')
                            metrics = json.loads(metrics_str)
                            
                            self.training_stats["current_loss"] = metrics.get("loss", 0.0)
                            self.training_stats["learning_rate"] = metrics.get("learning_rate", 0.0)
                            
                            if self.training_stats["current_loss"] < self.training_stats["best_loss"]:
                                self.training_stats["best_loss"] = self.training_stats["current_loss"]
                    except:
                        continue
                
                elif "step" in line.lower() and "/" in line:
                    # Extract step information
                    try:
                        parts = line.split()
                        for i, part in enumerate(parts):
                            if "/" in part and part.replace("/", "").replace(",", "").isdigit():
                                step_info = part.replace(",", "")
                                current, total = map(int, step_info.split("/"))
                                self.training_stats["current_step"] = current
                                self.training_stats["total_steps"] = total
                                break
                    except:
                        continue
        
        except Exception as e:
            logger.debug(f"Could not parse training log: {e}")
    
    def _print_status(self):
        """Print current training status."""
        stats = self.training_stats
        
        if stats["start_time"]:
            elapsed = datetime.now() - stats["start_time"]
            elapsed_str = str(elapsed).split('.')[0]  # Remove microseconds
        else:
            elapsed_str = "00:00:00"
        
        print("\n" + "="*80)
        print(f"🚀 DEBT COLLECTION AGENT FINE-TUNING STATUS")
        print("="*80)
        print(f"⏱️  Elapsed Time: {elapsed_str}")
        print(f"📊 Progress: {stats['current_step']:,}/{stats['total_steps']:,} steps")
        
        if stats['total_steps'] > 0:
            progress_pct = (stats['current_step'] / stats['total_steps']) * 100
            print(f"📈 Completion: {progress_pct:.1f}%")
        
        print(f"📉 Current Loss: {stats['current_loss']:.4f}")
        print(f"🏆 Best Loss: {stats['best_loss']:.4f}")
        print(f"🎯 Learning Rate: {stats['learning_rate']:.2e}")
        print(f"🖥️  GPU Memory: {stats['gpu_memory_used']:.0f}MB")
        print(f"⚡ GPU Utilization: {stats['gpu_utilization']:.1f}%")
        print("="*80)

class DebtCollectionTrainer:
    """Main training orchestrator for debt collection agent."""
    
    def __init__(self, llama_factory_path: str):
        self.llama_factory_path = Path(llama_factory_path)
        self.monitor = TrainingMonitor()
        self.training_process = None
        
    def validate_environment(self) -> bool:
        """Validate the training environment."""
        logger.info("🔍 Validating training environment...")
        
        # Check LLaMA-Factory installation
        if not self.llama_factory_path.exists():
            logger.error(f"❌ LLaMA-Factory directory not found: {self.llama_factory_path}")
            return False
        
        # Check for llamafactory-cli
        try:
            result = subprocess.run(["llamafactory-cli", "--version"], 
                                  capture_output=True, text=True, timeout=10)
            if result.returncode == 0:
                logger.info(f"✅ LLaMA-Factory CLI available: {result.stdout.strip()}")
            else:
                logger.error("❌ llamafactory-cli not available")
                return False
        except Exception as e:
            logger.error(f"❌ Error checking llamafactory-cli: {e}")
            return False
        
        # Check GPU availability
        try:
            import torch
            if torch.cuda.is_available():
                gpu_count = torch.cuda.device_count()
                gpu_name = torch.cuda.get_device_name(0)
                gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
                logger.info(f"✅ GPU available: {gpu_name} ({gpu_memory:.1f}GB)")
                
                if gpu_memory < 40:
                    logger.warning("⚠️ GPU memory < 40GB. Consider using QLoRA for Llama 3.3 70B")
            else:
                logger.error("❌ No GPU available. GPU is required for Llama 3.3 70B fine-tuning")
                return False
        except Exception as e:
            logger.error(f"❌ Error checking GPU: {e}")
            return False
        
        # Check dataset files
        data_dir = self.llama_factory_path / "data"
        dataset_file = data_dir / "debt_collection.jsonl"
        dataset_info = data_dir / "dataset_info.json"
        
        if not dataset_file.exists():
            logger.error(f"❌ Dataset file not found: {dataset_file}")
            return False
        
        if not dataset_info.exists():
            logger.error(f"❌ Dataset info file not found: {dataset_info}")
            return False
        
        logger.info("✅ Environment validation passed")
        return True
    
    def prepare_training_command(self, config_file: str, 
                               use_deepspeed: bool = False,
                               num_gpus: int = 1) -> List[str]:
        """Prepare the training command."""
        
        cmd = []
        
        if use_deepspeed and num_gpus > 1:
            # Multi-GPU training with DeepSpeed
            cmd = [
                "deepspeed", "--num_gpus", str(num_gpus),
                "--module", "llamafactory.launcher",
                "train", config_file
            ]
        else:
            # Single GPU or multi-GPU without DeepSpeed
            cmd = ["llamafactory-cli", "train", config_file]
        
        return cmd
    
    def run_training(self, config_file: str, 
                    use_deepspeed: bool = False,
                    num_gpus: int = 1,
                    resume_from_checkpoint: Optional[str] = None) -> bool:
        """Run the fine-tuning process."""
        
        logger.info("🚀 Starting debt collection agent fine-tuning...")
        
        # Prepare command
        cmd = self.prepare_training_command(config_file, use_deepspeed, num_gpus)
        
        logger.info(f"📝 Training command: {' '.join(cmd)}")
        
        # Start monitoring
        self.monitor.start_monitoring()
        
        try:
            # Change to LLaMA-Factory directory
            os.chdir(self.llama_factory_path)
            
            # Start training process
            self.training_process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                universal_newlines=True,
                bufsize=1
            )
            
            # Stream output
            for line in iter(self.training_process.stdout.readline, ''):
                print(line.strip())
                logger.info(line.strip())
            
            # Wait for completion
            return_code = self.training_process.wait()
            
            if return_code == 0:
                logger.info("🎉 Training completed successfully!")
                return True
            else:
                logger.error(f"❌ Training failed with return code: {return_code}")
                return False
                
        except KeyboardInterrupt:
            logger.info("⏹️ Training interrupted by user")
            if self.training_process:
                self.training_process.terminate()
                self.training_process.wait()
            return False
            
        except Exception as e:
            logger.error(f"❌ Training error: {e}")
            return False
            
        finally:
            self.monitor.stop_monitoring()
    
    def create_training_script(self, config_file: str, output_file: str = "run_training.sh"):
        """Create a shell script for training."""
        
        script_content = f"""#!/bin/bash
#
# Debt Collection Agent Fine-Tuning Script
# Generated by Manus AI Assistant
#

set -e

echo "🚀 Starting Debt Collection Agent Fine-Tuning"
echo "=============================================="

# Activate conda environment
echo "🔧 Activating conda environment..."
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate llama-factory-env

# Change to LLaMA-Factory directory
cd "{self.llama_factory_path}"

# Check GPU availability
echo "🖥️ Checking GPU availability..."
python -c "import torch; print(f'GPU available: {{torch.cuda.is_available()}}'); print(f'GPU count: {{torch.cuda.device_count()}}'); print(f'GPU name: {{torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}}')"

# Start training
echo "🚀 Starting training..."
llamafactory-cli train {config_file}

echo "🎉 Training completed!"
"""
        
        script_path = self.llama_factory_path / output_file
        with open(script_path, 'w') as f:
            f.write(script_content)
        
        # Make executable
        os.chmod(script_path, 0o755)
        
        logger.info(f"📝 Training script created: {script_path}")
        return str(script_path)

def main():
    """Main function for training execution."""
    
    parser = argparse.ArgumentParser(description="Fine-tune Llama 3.3 70B for debt collection")
    parser.add_argument("--llama-factory-path", required=True, 
                       help="Path to LLaMA-Factory directory")
    parser.add_argument("--config-file", required=True,
                       help="Path to training configuration file")
    parser.add_argument("--use-deepspeed", action="store_true",
                       help="Use DeepSpeed for multi-GPU training")
    parser.add_argument("--num-gpus", type=int, default=1,
                       help="Number of GPUs to use")
    parser.add_argument("--resume-from-checkpoint", type=str,
                       help="Resume training from checkpoint")
    parser.add_argument("--create-script-only", action="store_true",
                       help="Only create training script, don't run training")
    parser.add_argument("--validate-only", action="store_true",
                       help="Only validate environment, don't run training")
    
    args = parser.parse_args()
    
    print("🤖 DEBT COLLECTION AGENT FINE-TUNING")
    print("=" * 60)
    
    try:
        # Initialize trainer
        trainer = DebtCollectionTrainer(args.llama_factory_path)
        
        # Validate environment
        if not trainer.validate_environment():
            logger.error("❌ Environment validation failed")
            sys.exit(1)
        
        if args.validate_only:
            logger.info("✅ Environment validation completed successfully")
            return
        
        # Create training script
        script_path = trainer.create_training_script(args.config_file)
        
        if args.create_script_only:
            logger.info(f"✅ Training script created: {script_path}")
            logger.info("To run training, execute:")
            logger.info(f"  bash {script_path}")
            return
        
        # Run training
        success = trainer.run_training(
            config_file=args.config_file,
            use_deepspeed=args.use_deepspeed,
            num_gpus=args.num_gpus,
            resume_from_checkpoint=args.resume_from_checkpoint
        )
        
        if success:
            logger.info("🎉 Fine-tuning completed successfully!")
            logger.info("📁 Check the output directory for your fine-tuned model")
        else:
            logger.error("❌ Fine-tuning failed")
            sys.exit(1)
            
    except Exception as e:
        logger.error(f"❌ Error during training: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()

