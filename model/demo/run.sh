#!/bin/bash

# Change to the directory where the script is located
cd "$(dirname "$0")"

echo "==================================================="
echo "    MNIST Dataset Converter (JPG to BMP)"
echo "==================================================="

# Check for uv
echo "[INFO] Checking for uv package manager..."
if command -v uv >/dev/null 2>&1; then
    echo "[INFO] Found uv."
else
    echo "[INFO] uv not found. Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    if [ $? -ne 0 ]; then
        echo "[ERROR] Failed to install uv."
        exit 1
    fi
    export PATH="$HOME/.local/bin:$PATH"
fi

# Create virtual environment if missing
if [ ! -d ".venv" ]; then
    echo "[INFO] Creating virtual environment with uv..."
    uv venv .venv
    if [ $? -ne 0 ]; then
        echo "[ERROR] Failed to create virtual environment."
        exit 1
    fi
fi

# Ensure dependencies
echo "[INFO] Ensuring dependencies..."
uv pip install pillow
if [ $? -ne 0 ]; then
    echo "[ERROR] Failed to install dependencies."
    exit 1
fi

# Run the converter
echo "[INFO] Starting conversion..."
.venv/bin/python convert_to_bmp.py
echo "[INFO] Finished!"
