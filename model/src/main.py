"""
ZynqDigit-X — CNN Training, Testing & Export Pipeline
======================================================
A minimal CNN trained on MNIST and exported to quantised
C headers for deployment on a Zynq-7010 FPGA accelerator.

Architecture
------------
  Conv2d(1→1, 3×3) → ReLU → Flatten(676) → Linear(676→10)

Usage (called by RUN.bat / RUN.sh):
  python main.py --mode train
  python main.py --mode test
  python main.py --mode export
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
EXPORT_DIR   = Path(__file__).parent.parent / "export"
CHECKPOINT   = EXPORT_DIR / "ZynqDigit-X.pth"
WEIGHTS_H    = EXPORT_DIR / "model_weights.h"
INFO_H       = EXPORT_DIR / "model_info.h"
DATA_DIR     = Path(__file__).parent.parent / "data"

# ---------------------------------------------------------------------------
# Hyper-parameters
# ---------------------------------------------------------------------------
BATCH_SIZE   = 64
LEARNING_RATE = 1e-3
MAX_EPOCHS   = 100
EARLY_STOP_ACC = 97.5   # % — stop training early when reached
WARN_ACC     = 90.0     # % — warn if final accuracy is below this

# quantisation scale: float weights ≈ [-1, 1]  →  int8 [-127, 127]
QUANT_SCALE  = 127


# ===========================================================================
# 1. Model
# ===========================================================================
class ZynqDigitNet(nn.Module):
    """
    Compact CNN for MNIST digit classification.

    Design constraints (for Zynq-7010 FPGA):
      - 4 conv filters        → 4 edge detectors, good accuracy
      - No padding            → output 26×26 from 28×28 input
      - No batch-norm / pool  → simplifies HLS streaming datapath
      - ~27 076 parameters    → fits in on-chip BRAM (~27 KB)
    """

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 4, kernel_size=3, bias=False)
        self.relu  = nn.ReLU(inplace=True)
        self.fc    = nn.Linear(4 * 26 * 26, 10)   # 2704 → 10

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)          # (B, 4, 26, 26)
        x = self.relu(x)
        x = torch.flatten(x, 1)   # (B, 2704)
        return self.fc(x)          # (B, 10)


# ===========================================================================
# 2. Dataset helpers
# ===========================================================================
def _mnist_transform() -> transforms.Compose:
    """Scale pixels to [0, 255] to match what the FPGA receives as raw bytes.
    We intentionally do NOT normalize — the model must learn from the same
    value range that the HLS accelerator will feed it."""
    return transforms.Compose([
        transforms.ToTensor(),                         # [0, 1] float
        transforms.Lambda(lambda x: x * 255.0),        # [0, 255] float
    ])


def load_mnist(batch_size: int = BATCH_SIZE) -> Tuple[DataLoader, DataLoader]:
    """Download (if needed) and return (train_loader, test_loader)."""
    tf = _mnist_transform()
    train_ds = datasets.MNIST(DATA_DIR, train=True,  download=True, transform=tf)
    test_ds  = datasets.MNIST(DATA_DIR, train=False, download=True, transform=tf)

    # num_workers=0 keeps it simple and compatible on Windows without __main__ guard
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    print(f"  Dataset  : {len(train_ds):,} train  |  {len(test_ds):,} test")
    return train_loader, test_loader


# ===========================================================================
# 3. Training helpers
# ===========================================================================
def _validate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            preds = model(imgs).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total   += labels.size(0)
    return 100.0 * correct / total


def _train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimiser: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    bar = tqdm(loader, desc="  train", leave=False, unit="batch")
    for imgs, labels in bar:
        imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        optimiser.zero_grad(set_to_none=True)
        loss = criterion(model(imgs), labels)
        loss.backward()
        optimiser.step()
        total_loss += loss.item()
        bar.set_postfix(loss=f"{loss.item():.4f}")
    return total_loss / len(loader)


# ===========================================================================
# 4. Export helpers
# ===========================================================================
def _to_int8(value: float) -> int:
    """Clamp-quantise a float weight to signed 8-bit integer."""
    return max(-128, min(127, int(value * QUANT_SCALE)))


def _write_weights_header(model: nn.Module, path: Path) -> None:
    """Export conv1 weights (4 filters) and FC weights/biases as a C header."""
    conv_w = model.conv1.weight.data.cpu().numpy()    # (4, 1, 3, 3)
    fc_w   = model.fc.weight.data.cpu().numpy()       # (10, 2704)
    fc_b   = model.fc.bias.data.cpu().numpy()         # (10,)

    n_filters = conv_w.shape[0]   # 4
    fc_in     = fc_w.shape[1]     # 2704

    with path.open("w") as f:
        f.write(
            "// Auto-generated by ZynqDigit-X export pipeline\n"
            "// Trained on MNIST — int8 quantised for HLS deployment\n"
            f"// Conv filters: {n_filters}  |  FC input: {fc_in}\n"
            "#ifndef MODEL_WEIGHTS_H\n"
            "#define MODEL_WEIGHTS_H\n"
            "#include <stdint.h>\n\n"
        )

        # --- Conv1 kernels (4 × 3×3) ---
        f.write(f"// Conv1 kernels ({n_filters} filters × 3×3), scaled to int8\n")
        f.write(f"static const int8_t conv1_weights[{n_filters}][3][3] = {{\n")
        for filt in range(n_filters):
            f.write(f"    {{ // filter {filt}\n")
            for row in conv_w[filt, 0]:
                vals = ", ".join(f"{_to_int8(v):4d}" for v in row)
                f.write(f"        {{ {vals} }},\n")
            f.write("    },\n")
        f.write("};\n\n")

        # --- Flattened kernels (convenience) ---
        flat = [_to_int8(v) for v in conv_w.flatten()]
        f.write(f"// Conv1 kernels flattened (row-major, {len(flat)} values)\n")
        f.write(f"static const int8_t conv1_weights_flat[{len(flat)}] = {{\n    ")
        for i, v in enumerate(flat):
            f.write(f"{v:4d}")
            if i < len(flat) - 1:
                f.write(",")
            if (i + 1) % 9 == 0 and i < len(flat) - 1:
                f.write("\n    ")
        f.write("\n};\n\n")

        # --- FC weights (10 × 2704) ---
        f.write(f"// FC weights (10 classes × {fc_in} features), scaled to int8\n")
        f.write(f"static const int8_t fc_weights[10][{fc_in}] = {{\n")
        for digit in range(10):
            row_vals = ", ".join(f"{_to_int8(v):4d}" for v in fc_w[digit])
            f.write(f"    {{ {row_vals} }},\n")
        f.write("};\n\n")

        # --- FC biases (10,) ---
        f.write("// FC biases (10 classes), scaled to int8\n")
        bias_vals = ", ".join(f"{_to_int8(v):4d}" for v in fc_b)
        f.write(f"static const int8_t fc_biases[10] = {{ {bias_vals} }};\n\n")

        f.write("#endif // MODEL_WEIGHTS_H\n")


def _write_info_header(path: Path) -> None:
    """Export model architecture constants as a C header."""
    with path.open("w") as f:
        f.write(
            "// Auto-generated by ZynqDigit-X export pipeline\n"
            "#ifndef MODEL_INFO_H\n"
            "#define MODEL_INFO_H\n\n"
            "#define INPUT_HEIGHT       28\n"
            "#define INPUT_WIDTH        28\n"
            "#define INPUT_CHANNELS      1\n\n"
            "#define CONV1_KERNEL_SIZE   3\n"
            "#define CONV1_OUT_CHANNELS  4\n"
            "#define CONV1_OUT_HEIGHT   26\n"
            "#define CONV1_OUT_WIDTH    26\n\n"
            "#define FC_INPUT_SIZE    2704   // 4 * 26 * 26\n"
            "#define FC_OUTPUT_SIZE     10\n\n"
            "#endif // MODEL_INFO_H\n"
        )


# ===========================================================================
# 5. Pipeline modes
# ===========================================================================
def get_device() -> torch.device:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device   : {device}" + (f"  ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    return device


def _load_checkpoint(device: torch.device) -> ZynqDigitNet:
    """Load a saved model or exit with a clear error."""
    if not CHECKPOINT.exists():
        sys.exit(f"[ERROR] No checkpoint found at {CHECKPOINT}\n        Run --mode train first.")
    model = ZynqDigitNet().to(device)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device, weights_only=True))
    return model


def _banner(title: str) -> None:
    width = 52
    print(f"\n{'─'*width}")
    print(f"  {title}")
    print(f"{'─'*width}")


# ── TRAIN ──────────────────────────────────────────────
def do_train() -> None:
    _banner("ZynqDigit-X  ·  Training")
    device = get_device()
    model  = ZynqDigitNet().to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Params   : {n_params:,}")

    train_loader, test_loader = load_mnist()
    criterion = nn.CrossEntropyLoss()
    optimiser = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Cosine annealing — improves final accuracy without extra epochs
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=MAX_EPOCHS)

    best_acc   = 0.0
    t0         = time.time()

    for epoch in range(1, MAX_EPOCHS + 1):
        t_ep   = time.time()
        loss   = _train_epoch(model, train_loader, criterion, optimiser, device)
        acc    = _validate(model, test_loader, device)
        scheduler.step()
        best_acc = max(best_acc, acc)

        print(f"  Epoch {epoch:2d}/{MAX_EPOCHS}  loss {loss:.4f}  acc {acc:.2f}%  "
              f"lr {scheduler.get_last_lr()[0]:.2e}  ({time.time()-t_ep:.1f}s)")

    print(f"\n  Trained in {time.time()-t0:.1f}s  |  Best accuracy: {best_acc:.2f}%")

    if best_acc < WARN_ACC:
        print(f"  [WARNING] Accuracy {best_acc:.2f}% < {WARN_ACC}%. Consider more epochs.")

    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), CHECKPOINT)
    print(f"  Saved  ▶  {CHECKPOINT}")


# ── TEST ───────────────────────────────────────────────
def _test_bmp_folder(model: nn.Module, device: torch.device, folder_path: Path, split_name: str) -> None:
    from PIL import Image
    
    print(f"\n  --- Testing on {split_name} split ---")
    if not folder_path.exists():
        print(f"  [ERROR] Directory not found: {folder_path}")
        return

    transform = _mnist_transform()
    
    total_correct = 0
    total_samples = 0
    stats = {i: {"correct": 0, "wrong": 0} for i in range(10)}

    import sys
    for digit in range(10):
        digit_dir = folder_path / str(digit)
        if not digit_dir.exists():
            continue
            
        for img_file in digit_dir.glob("*.bmp"):
            try:
                img = Image.open(img_file).convert("L")
                img_tensor = transform(img).unsqueeze(0).to(device)
                
                with torch.no_grad():
                    pred = model(img_tensor).argmax(dim=1).item()
                    
                if pred == digit:
                    stats[digit]["correct"] += 1
                    total_correct += 1
                else:
                    stats[digit]["wrong"] += 1
                total_samples += 1
            except Exception as e:
                pass

    if total_samples == 0:
        print("  No BMP files found.")
        return

    print(f"  Per-Digit Stats ({split_name}):")
    for digit in range(10):
        c = stats[digit]["correct"]
        w = stats[digit]["wrong"]
        t = c + w
        if t > 0:
            print(f"    Digit {digit}: {c}/{t} correct ({100.0 * c / t:.2f}%) | {w} wrong")
            
    print(f"\n  Overall {split_name} Accuracy: {100.0 * total_correct / total_samples:.2f}% ({total_correct}/{total_samples})")

def do_test() -> None:
    _banner("ZynqDigit-X  ·  Testing on BMP Dataset")
    device = get_device()
    model  = _load_checkpoint(device)
    model.eval()
    print(f"  Loaded   : {CHECKPOINT}\n")

    bmp_base_dir = Path(__file__).parent.parent / "demo" / "MNIST Dataset BMP format"
    train_dir = bmp_base_dir / "MNIST - JPG - training"
    test_dir = bmp_base_dir / "MNIST - JPG - testing"
    
    _test_bmp_folder(model, device, train_dir, "Train")
    _test_bmp_folder(model, device, test_dir, "Test")

# ── EXPORT ─────────────────────────────────────────────
def do_export() -> None:
    _banner("ZynqDigit-X  ·  Export to C Headers")
    device = get_device()
    model  = _load_checkpoint(device)
    model.eval()
    print(f"  Loaded   : {CHECKPOINT}")

    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    _write_weights_header(model, WEIGHTS_H)
    _write_info_header(INFO_H)

    print(f"  Weights  ▶  {WEIGHTS_H}")
    print(f"  Info     ▶  {INFO_H}")
    print("  Ready for HLS synthesis.")


# ===========================================================================
# 6. Entry point
# ===========================================================================
def main() -> int:
    parser = argparse.ArgumentParser(
        description="ZynqDigit-X  —  train / test / export pipeline"
    )
    parser.add_argument(
        "--mode",
        choices=["train", "test", "export"],
        required=True,
        help="Pipeline mode to execute",
    )
    args = parser.parse_args()

    try:
        {"train": do_train, "test": do_test, "export": do_export}[args.mode]()
        print(f"\n{'─'*52}")
        print("  DONE")
        print(f"{'─'*52}\n")
        return 0
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")
        return 1
    except SystemExit as e:
        print(e)
        return 1
    except Exception:
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
