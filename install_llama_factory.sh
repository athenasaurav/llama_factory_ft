#!/bin/bash
#
# LLaMA-Factory Installation Script
#
# This script automates the installation of LLaMA-Factory and its dependencies.
# It creates a conda virtual environment to ensure a clean and isolated setup.
#
# Author: Manus AI Assistant
# Date: 2025-09-19

set -e

# --- Configuration ---
CONDA_ENV_NAME="llama-factory-env"
PYTHON_VERSION="3.10"
LLAMA_FACTORY_REPO="https://github.com/hiyouga/LLaMA-Factory.git"

# --- Helper Functions ---
echo_green() {
    echo -e "\033[0;32m$1\033[0m"
}

echo_yellow() {
    echo -e "\033[1;33m$1\033[0m"
}

echo_red() {
    echo -e "\033[0;31m$1\033[0m"
}

# --- Main Installation ---
main() {
    echo_green "🚀 Starting LLaMA-Factory Installation..."
    echo_green "========================================"

    # 1. Check for Conda
    if ! command -v conda &> /dev/null; then
        echo_red "❌ Error: Conda is not installed or not in your PATH."
        echo_yellow "Please install Miniconda or Anaconda first: https://docs.conda.io/en/latest/miniconda.html"
        exit 1
    fi

    # 2. Clone LLaMA-Factory Repository
    if [ -d "LLaMA-Factory" ]; then
        echo_yellow "✅ LLaMA-Factory repository already exists. Skipping clone."
    else
        echo_green "Cloning LLaMA-Factory repository..."
        git clone "$LLAMA_FACTORY_REPO"
    fi

    cd LLaMA-Factory

    # 3. Create Conda Environment
    if conda env list | grep -q "^$CONDA_ENV_NAME\s"; then
        echo_yellow "✅ Conda environment '$CONDA_ENV_NAME' already exists. Skipping creation."
    else
        echo_green "Creating Conda environment '$CONDA_ENV_NAME' with Python $PYTHON_VERSION..."
        conda create -n "$CONDA_ENV_NAME" python="$PYTHON_VERSION" -y
    fi

    # 4. Activate Conda Environment
    echo_green "Activating Conda environment..."
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV_NAME"

    # 5. Install Dependencies
    echo_green "Installing dependencies from requirements.txt..."
    pip install -r requirements.txt

    # 6. Verify Installation
    echo_green "Verifying installation..."
    if python -c "import llamafactory; print(llamafactory.__version__)"; then
        echo_green "✅ LLaMA-Factory installation successful!"
    else
        echo_red "❌ LLaMA-Factory installation failed."
        exit 1
    fi

    echo_green "========================================"
    echo_green "🎉 LLaMA-Factory is ready to use!"
    echo_yellow "To activate the environment in a new terminal, run:"
    echo_yellow "conda activate $CONDA_ENV_NAME"
}

# --- Run Main Function ---
main


