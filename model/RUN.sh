#!/bin/bash

# Change to the directory where the script is located
cd "$(dirname "$0")"
SCRIPT_DIR=$(pwd)

echo "==================================================="
echo "    ZynqDigit-X Pipeline"
echo "==================================================="

# Check for uv
echo "[INFO] Checking for uv package manager..."
if command -v uv >/dev/null 2>&1; then
    echo "[INFO] Found uv."
    UV_EXE="1"
else
    echo "[INFO] uv not found. Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    if [ $? -ne 0 ]; then
        echo "[ERROR] Failed to install uv. Please install manually."
        exit 1
    fi
    # Add to path for this session
    export PATH="$HOME/.local/bin:$PATH"
    if command -v uv >/dev/null 2>&1; then
        UV_EXE="1"
    else
        echo "[ERROR] uv installed but not in PATH. Please restart terminal."
        exit 1
    fi
fi

# Create virtual environment
if [ ! -d ".venv" ]; then
    echo "[INFO] Creating virtual environment with uv..."
    uv venv .venv
    if [ $? -ne 0 ]; then
        echo "[ERROR] Failed to create virtual environment."
        exit 1
    fi
fi

# Activate venv
echo "[INFO] Activating virtual environment..."
source .venv/bin/activate
if [ $? -ne 0 ]; then
    echo "[ERROR] Failed to activate virtual environment."
    exit 1
fi

# Install dependencies
echo "[INFO] Installing requirements..."
uv pip install -r requirements.txt
if [ $? -ne 0 ]; then
    echo "[ERROR] Failed to install requirements."
    exit 1
fi

# Detect and install PyTorch backend
echo "[INFO] Detecting and installing PyTorch backend..."
python "$SCRIPT_DIR/src/torch_installer.py"
if [ $? -ne 0 ]; then
    echo "[ERROR] PyTorch installation failed."
    exit 1
fi

while true; do
    echo ""
    echo "==================================================="
    echo "                    MAIN MENU"
    echo "==================================================="
    echo "  1. Train Model (Trains and saves to ZynqDigit-X.pth)"
    echo "  2. Test Model  (Runs inference using saved .pth)"
    echo "  3. Export Model(Exports .pth to C headers for HLS)"
    echo "  4. Exit"
    echo "==================================================="
    read -p "Enter your choice (1-4): " user_choice

    case $user_choice in
        1)
            echo ""
            echo "[INFO] Starting Training..."
            python "$SCRIPT_DIR/src/main.py" --mode train
            ;;
        2)
            echo ""
            echo "[INFO] Starting Testing..."
            python "$SCRIPT_DIR/src/main.py" --mode test
            ;;
        3)
            echo ""
            echo "[INFO] Starting Export..."
            python "$SCRIPT_DIR/src/main.py" --mode export
            ;;
        4)
            echo "[INFO] Exiting..."
            exit 0
            ;;
        *)
            echo "[ERROR] Invalid choice. Please try again."
            ;;
    esac
done
