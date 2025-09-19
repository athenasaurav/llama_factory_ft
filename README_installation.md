# LLaMA-Factory Installation & Setup Guide

This guide provides a comprehensive step-by-step process for installing and setting up LLaMA-Factory for fine-tuning Llama 3.3 70B.

## 1. Prerequisites

- **Operating System**: Linux (Ubuntu 20.04+ recommended)
- **GPU**: NVIDIA GPU with at least 41GB VRAM (A6000, RTX 6000 Ada, A100, H100)
- **NVIDIA Driver**: Version 535+ recommended
- **CUDA Toolkit**: Version 12.1+ recommended
- **Conda**: Miniconda or Anaconda installed

## 2. Installation Script

I have created an automated installation script `install_llama_factory.sh` to simplify the setup process. This script will:

1.  Clone the LLaMA-Factory repository
2.  Create a Conda virtual environment
3.  Install all required dependencies
4.  Verify the installation

### How to Run the Script

```bash
# Make the script executable
chmod +x install_llama_factory.sh

# Run the installation script
./install_llama_factory.sh
```

## 3. Manual Installation (Alternative)

If you prefer to install manually, follow these steps:

### Step 1: Clone the Repository

```bash
git clone https://github.com/hiyouga/LLaMA-Factory.git
cd LLaMA-Factory
```

### Step 2: Create Conda Environment

```bash
conda create -n llama-factory-env python=3.10 -y
conda activate llama-factory-env
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Verify Installation

```bash
python -c "import llamafactory; print(llamafactory.__version__)"
```

## 4. Post-Installation Setup

### Activate the Environment

Before running any LLaMA-Factory commands, you must activate the Conda environment:

```bash
conda activate llama-factory-env
```

### Check GPU Availability

Verify that PyTorch can see your GPU:

```bash
python -c "import torch; print(f\"GPU available: {torch.cuda.is_available()}\nGPU device count: {torch.cuda.device_count()}\nGPU device name: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'}\")"
```

## 5. Troubleshooting

- **`conda: command not found`**: Make sure Conda is installed and its `bin` directory is in your `PATH`.
- **`nvcc: command not found`**: Ensure the CUDA Toolkit is installed and its `bin` directory is in your `PATH`.
- **`torch.cuda.is_available()` is `False`**: Check your NVIDIA driver and CUDA installation.
- **Dependency errors**: Try creating a fresh Conda environment and reinstalling.

---

*This guide is part of a comprehensive fine-tuning package created by Manus AI Assistant.*


