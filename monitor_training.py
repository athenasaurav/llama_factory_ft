#!/usr/bin/env python3
"""
Training Monitoring and Visualization Tool

This script provides real-time monitoring and visualization of the fine-tuning process,
including loss curves, GPU utilization, and training progress.

Features:
- Real-time loss visualization
- GPU memory and utilization tracking
- Training speed analysis
- Checkpoint management
- Early stopping detection
- Training summary reports

Author: Manus AI Assistant
Date: 2025-09-19
"""

import os
import json
import time
import argparse
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
import threading
import queue

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class TrainingVisualizer:
    """Visualize training progress in real-time."""
    
    def __init__(self, log_file: str, output_dir: str = "./monitoring_output"):
        self.log_file = log_file
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Training data storage
        self.training_data = {
            "steps": [],
            "losses": [],
            "learning_rates": [],
            "timestamps": [],
            "gpu_memory": [],
            "gpu_utilization": []
        }
        
        # Visualization setup
        self.fig, self.axes = plt.subplots(2, 2, figsize=(15, 10))
        self.fig.suptitle("Debt Collection Agent Fine-Tuning Progress", fontsize=16)
        
        # Configure subplots
        self.loss_ax = self.axes[0, 0]
        self.lr_ax = self.axes[0, 1]
        self.gpu_mem_ax = self.axes[1, 0]
        self.gpu_util_ax = self.axes[1, 1]
        
        self.setup_plots()
        
    def setup_plots(self):
        """Setup the visualization plots."""
        
        # Loss plot
        self.loss_ax.set_title("Training Loss")
        self.loss_ax.set_xlabel("Steps")
        self.loss_ax.set_ylabel("Loss")
        self.loss_ax.grid(True, alpha=0.3)
        
        # Learning rate plot
        self.lr_ax.set_title("Learning Rate")
        self.lr_ax.set_xlabel("Steps")
        self.lr_ax.set_ylabel("Learning Rate")
        self.lr_ax.grid(True, alpha=0.3)
        
        # GPU memory plot
        self.gpu_mem_ax.set_title("GPU Memory Usage")
        self.gpu_mem_ax.set_xlabel("Time")
        self.gpu_mem_ax.set_ylabel("Memory (GB)")
        self.gpu_mem_ax.grid(True, alpha=0.3)
        
        # GPU utilization plot
        self.gpu_util_ax.set_title("GPU Utilization")
        self.gpu_util_ax.set_xlabel("Time")
        self.gpu_util_ax.set_ylabel("Utilization (%)")
        self.gpu_util_ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
    
    def parse_log_file(self) -> Dict:
        """Parse the training log file for metrics."""
        
        if not os.path.exists(self.log_file):
            return {}
        
        new_data = {
            "steps": [],
            "losses": [],
            "learning_rates": [],
            "timestamps": []
        }
        
        try:
            with open(self.log_file, 'r') as f:
                lines = f.readlines()
            
            for line in lines:
                if "{'loss':" in line and "learning_rate" in line:
                    try:
                        # Extract timestamp
                        timestamp_str = line.split(' - ')[0]
                        timestamp = datetime.strptime(timestamp_str, '%Y-%m-%d %H:%M:%S,%f')
                        
                        # Extract metrics
                        start = line.find("{'")
                        end = line.find("}", start) + 1
                        if start != -1 and end != -1:
                            metrics_str = line[start:end].replace("'", '"')
                            metrics = json.loads(metrics_str)
                            
                            loss = metrics.get("loss", 0.0)
                            lr = metrics.get("learning_rate", 0.0)
                            step = metrics.get("step", len(new_data["steps"]))
                            
                            new_data["steps"].append(step)
                            new_data["losses"].append(loss)
                            new_data["learning_rates"].append(lr)
                            new_data["timestamps"].append(timestamp)
                    
                    except Exception as e:
                        logger.debug(f"Error parsing line: {e}")
                        continue
        
        except Exception as e:
            logger.error(f"Error reading log file: {e}")
        
        return new_data
    
    def update_data(self):
        """Update training data from log file."""
        new_data = self.parse_log_file()
        
        if new_data["steps"]:
            # Update stored data (avoid duplicates)
            last_step = self.training_data["steps"][-1] if self.training_data["steps"] else -1
            
            for i, step in enumerate(new_data["steps"]):
                if step > last_step:
                    self.training_data["steps"].append(step)
                    self.training_data["losses"].append(new_data["losses"][i])
                    self.training_data["learning_rates"].append(new_data["learning_rates"][i])
                    self.training_data["timestamps"].append(new_data["timestamps"][i])
    
    def update_gpu_stats(self):
        """Update GPU statistics."""
        try:
            import GPUtil
            gpus = GPUtil.getGPUs()
            if gpus:
                gpu = gpus[0]
                self.training_data["gpu_memory"].append(gpu.memoryUsed / 1024)  # Convert to GB
                self.training_data["gpu_utilization"].append(gpu.load * 100)
            else:
                self.training_data["gpu_memory"].append(0)
                self.training_data["gpu_utilization"].append(0)
        except Exception as e:
            logger.debug(f"Could not get GPU stats: {e}")
            self.training_data["gpu_memory"].append(0)
            self.training_data["gpu_utilization"].append(0)
    
    def update_plots(self, frame):
        """Update all plots with new data."""
        
        # Update data
        self.update_data()
        self.update_gpu_stats()
        
        # Clear axes
        for ax in [self.loss_ax, self.lr_ax, self.gpu_mem_ax, self.gpu_util_ax]:
            ax.clear()
        
        # Reapply plot settings
        self.setup_plots()
        
        # Plot loss
        if self.training_data["steps"] and self.training_data["losses"]:
            self.loss_ax.plot(self.training_data["steps"], self.training_data["losses"], 
                             'b-', linewidth=2, label='Training Loss')
            self.loss_ax.legend()
            
            # Add trend line
            if len(self.training_data["losses"]) > 10:
                z = np.polyfit(self.training_data["steps"], self.training_data["losses"], 1)
                p = np.poly1d(z)
                self.loss_ax.plot(self.training_data["steps"], p(self.training_data["steps"]), 
                                 'r--', alpha=0.7, label='Trend')
        
        # Plot learning rate
        if self.training_data["steps"] and self.training_data["learning_rates"]:
            self.lr_ax.plot(self.training_data["steps"], self.training_data["learning_rates"], 
                           'g-', linewidth=2, label='Learning Rate')
            self.lr_ax.legend()
            self.lr_ax.ticklabel_format(style='scientific', axis='y', scilimits=(0,0))
        
        # Plot GPU memory (last 100 points)
        if self.training_data["gpu_memory"]:
            recent_memory = self.training_data["gpu_memory"][-100:]
            time_points = list(range(len(recent_memory)))
            self.gpu_mem_ax.plot(time_points, recent_memory, 'orange', linewidth=2)
            self.gpu_mem_ax.set_ylim(0, max(recent_memory) * 1.1 if recent_memory else 1)
        
        # Plot GPU utilization (last 100 points)
        if self.training_data["gpu_utilization"]:
            recent_util = self.training_data["gpu_utilization"][-100:]
            time_points = list(range(len(recent_util)))
            self.gpu_util_ax.plot(time_points, recent_util, 'purple', linewidth=2)
            self.gpu_util_ax.set_ylim(0, 100)
        
        # Save current plot
        self.save_current_plot()
    
    def save_current_plot(self):
        """Save the current plot to file."""
        try:
            plot_path = self.output_dir / "training_progress.png"
            self.fig.savefig(plot_path, dpi=150, bbox_inches='tight')
        except Exception as e:
            logger.debug(f"Could not save plot: {e}")
    
    def start_monitoring(self, update_interval: int = 30):
        """Start real-time monitoring."""
        logger.info(f"🔍 Starting training monitoring (update every {update_interval}s)")
        
        # Create animation
        ani = animation.FuncAnimation(
            self.fig, self.update_plots, interval=update_interval*1000, 
            cache_frame_data=False, repeat=True
        )
        
        try:
            plt.show()
        except KeyboardInterrupt:
            logger.info("⏹️ Monitoring stopped by user")
        
        return ani

class TrainingAnalyzer:
    """Analyze training results and generate reports."""
    
    def __init__(self, log_file: str, output_dir: str = "./analysis_output"):
        self.log_file = log_file
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
    
    def analyze_training(self) -> Dict:
        """Analyze training performance and generate insights."""
        
        logger.info("📊 Analyzing training performance...")
        
        # Parse training data
        visualizer = TrainingVisualizer(self.log_file)
        data = visualizer.parse_log_file()
        
        if not data["steps"]:
            logger.warning("⚠️ No training data found in log file")
            return {}
        
        analysis = {
            "total_steps": len(data["steps"]),
            "final_loss": data["losses"][-1] if data["losses"] else 0,
            "best_loss": min(data["losses"]) if data["losses"] else 0,
            "loss_reduction": data["losses"][0] - data["losses"][-1] if len(data["losses"]) > 1 else 0,
            "training_duration": None,
            "average_step_time": None,
            "convergence_analysis": {},
            "recommendations": []
        }
        
        # Calculate training duration
        if len(data["timestamps"]) > 1:
            duration = data["timestamps"][-1] - data["timestamps"][0]
            analysis["training_duration"] = str(duration)
            analysis["average_step_time"] = duration.total_seconds() / len(data["steps"])
        
        # Convergence analysis
        if len(data["losses"]) > 10:
            recent_losses = data["losses"][-10:]
            loss_variance = np.var(recent_losses)
            loss_trend = np.polyfit(range(len(recent_losses)), recent_losses, 1)[0]
            
            analysis["convergence_analysis"] = {
                "recent_loss_variance": float(loss_variance),
                "loss_trend": float(loss_trend),
                "converged": loss_variance < 0.001 and abs(loss_trend) < 0.001
            }
        
        # Generate recommendations
        analysis["recommendations"] = self._generate_recommendations(analysis, data)
        
        # Save analysis
        analysis_path = self.output_dir / "training_analysis.json"
        with open(analysis_path, 'w') as f:
            json.dump(analysis, f, indent=2, default=str)
        
        logger.info(f"📈 Analysis saved to: {analysis_path}")
        
        return analysis
    
    def _generate_recommendations(self, analysis: Dict, data: Dict) -> List[str]:
        """Generate training recommendations based on analysis."""
        
        recommendations = []
        
        # Loss-based recommendations
        if analysis["final_loss"] > 2.0:
            recommendations.append("Consider training for more epochs - loss is still high")
        
        if analysis["loss_reduction"] < 0.1:
            recommendations.append("Loss reduction is minimal - consider adjusting learning rate")
        
        # Convergence recommendations
        convergence = analysis.get("convergence_analysis", {})
        if convergence.get("converged", False):
            recommendations.append("Model appears to have converged - training can be stopped")
        elif convergence.get("loss_trend", 0) > 0:
            recommendations.append("Loss is increasing - consider reducing learning rate or early stopping")
        
        # Duration recommendations
        if analysis.get("average_step_time", 0) > 10:
            recommendations.append("Training is slow - consider optimizing batch size or using mixed precision")
        
        return recommendations
    
    def generate_report(self) -> str:
        """Generate a comprehensive training report."""
        
        analysis = self.analyze_training()
        
        if not analysis:
            return "No training data available for analysis."
        
        report = f"""
# Debt Collection Agent Fine-Tuning Report

## Training Summary
- **Total Steps**: {analysis.get('total_steps', 'N/A'):,}
- **Final Loss**: {analysis.get('final_loss', 'N/A'):.4f}
- **Best Loss**: {analysis.get('best_loss', 'N/A'):.4f}
- **Loss Reduction**: {analysis.get('loss_reduction', 'N/A'):.4f}
- **Training Duration**: {analysis.get('training_duration', 'N/A')}
- **Average Step Time**: {analysis.get('average_step_time', 'N/A'):.2f}s

## Convergence Analysis
"""
        
        convergence = analysis.get("convergence_analysis", {})
        if convergence:
            report += f"""
- **Recent Loss Variance**: {convergence.get('recent_loss_variance', 'N/A'):.6f}
- **Loss Trend**: {convergence.get('loss_trend', 'N/A'):.6f}
- **Converged**: {convergence.get('converged', 'N/A')}
"""
        
        report += f"""
## Recommendations
"""
        
        for i, rec in enumerate(analysis.get("recommendations", []), 1):
            report += f"{i}. {rec}\n"
        
        report += f"""
## Next Steps
1. **Model Evaluation**: Test the fine-tuned model on debt collection scenarios
2. **Validation**: Verify special tag usage and compliance adherence  
3. **Deployment**: Deploy the model for production use
4. **Monitoring**: Continue monitoring model performance in production

---
*Report generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
"""
        
        # Save report
        report_path = self.output_dir / "training_report.md"
        with open(report_path, 'w') as f:
            f.write(report)
        
        logger.info(f"📋 Training report saved to: {report_path}")
        
        return report

def main():
    """Main function for training monitoring."""
    
    parser = argparse.ArgumentParser(description="Monitor debt collection agent fine-tuning")
    parser.add_argument("--log-file", default="training.log", 
                       help="Path to training log file")
    parser.add_argument("--mode", choices=["monitor", "analyze", "report"], default="monitor",
                       help="Operation mode")
    parser.add_argument("--output-dir", default="./monitoring_output",
                       help="Output directory for monitoring files")
    parser.add_argument("--update-interval", type=int, default=30,
                       help="Update interval in seconds for monitoring")
    
    args = parser.parse_args()
    
    print("📊 DEBT COLLECTION TRAINING MONITOR")
    print("=" * 50)
    
    try:
        if args.mode == "monitor":
            # Real-time monitoring
            visualizer = TrainingVisualizer(args.log_file, args.output_dir)
            visualizer.start_monitoring(args.update_interval)
            
        elif args.mode == "analyze":
            # Training analysis
            analyzer = TrainingAnalyzer(args.log_file, args.output_dir)
            analysis = analyzer.analyze_training()
            
            print("📈 Training Analysis Results:")
            print(json.dumps(analysis, indent=2, default=str))
            
        elif args.mode == "report":
            # Generate report
            analyzer = TrainingAnalyzer(args.log_file, args.output_dir)
            report = analyzer.generate_report()
            
            print("📋 Training Report:")
            print(report)
    
    except Exception as e:
        logger.error(f"❌ Error in monitoring: {e}")
        raise

if __name__ == "__main__":
    main()

