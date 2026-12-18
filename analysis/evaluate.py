"""Accuracy of the ZynqDigit-X model: float, the deployed int8 kernel (bit-exact), and quantisation variants.

The int8 path is a NumPy copy of hls/zynqdigit_accel.cpp: uint8 pixels, int8 weights from
model_weights.h, int32 convolution, ReLU, int64 FC accumulation with bias*127, argmax (first maximum
wins, as in the HLS loop). It should reproduce the C-simulation and board result exactly when run on
the same BMP files.

Usage (from the repo root):
    python analysis/evaluate.py --mnist DATA_DIR [--bmp BMP_TEST_DIR]

DATA_DIR is a torchvision MNIST root (it contains MNIST/raw/t10k-*). BMP_TEST_DIR holds 0/ ... 9/
folders of 28x28 8-bit BMPs, as copied to the SD card. Results go to results/accuracy.csv.
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_H = ROOT / 'hls' / 'model_weights.h'
CHECKPOINT = ROOT / 'model' / 'export' / 'ZynqDigit-X.pth'
OUT = ROOT / 'results' / 'accuracy.csv'
SCALE = 127


# ---------------------------------------------------------------- data
def load_idx(root: Path):
    raw = root / 'MNIST' / 'raw'
    with open(raw / 't10k-images-idx3-ubyte', 'rb') as f:
        x = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 28, 28)
    with open(raw / 't10k-labels-idx1-ubyte', 'rb') as f:
        y = np.frombuffer(f.read(), np.uint8, offset=8)
    return x, y.astype(np.int64)


def load_bmp_dir(folder: Path):
    """Read 0/..9/*.bmp exactly as the bare-metal app does (8-bit, bottom-up rows)."""
    xs, ys = [], []
    for d in range(10):
        for p in sorted((folder / str(d)).glob('*.bmp')):
            b = p.read_bytes()
            off = int.from_bytes(b[10:14], 'little')
            w, h = int.from_bytes(b[18:22], 'little', signed=True), int.from_bytes(b[22:26], 'little', signed=True)
            if (w, h, int.from_bytes(b[28:30], 'little')) != (28, 28, 8):
                continue
            img = np.frombuffer(b[off:off + 784], np.uint8).reshape(28, 28)[::-1]
            xs.append(img)
            ys.append(d)
    return np.stack(xs), np.array(ys)


# ---------------------------------------------------------------- int8 kernel
def parse_header(path: Path):
    s = path.read_text()

    def arr(name, shape):
        m = re.search(r'\b' + name + r'\s*\[[^=]*=\s*\{(.*?)\};', s, re.S)
        body = re.sub(r'//[^\n]*', '', m.group(1))
        return np.array([int(v) for v in re.findall(r'-?\d+', body)], np.int64).reshape(shape)

    conv = arr('conv1_weights', (-1, 3, 3))
    fc = arr('fc_weights', (10, -1))
    bias = arr('fc_biases', (10,))
    return conv, fc, bias


def conv_relu(x: np.ndarray, conv: np.ndarray) -> np.ndarray:
    """x: (N,28,28) integer; conv: (F,3,3) integer -> (N, F*26*26) in PyTorch flatten order."""
    x = x.astype(np.int64)
    n, f = x.shape[0], conv.shape[0]
    out = np.zeros((n, f, 26, 26), np.int64)
    for kr in range(3):
        for kc in range(3):
            patch = x[:, kr:kr + 26, kc:kc + 26]
            out += patch[:, None] * conv[None, :, kr, kc, None, None]
    return np.maximum(out, 0).reshape(n, -1)


def int8_predict(x, conv, fc, bias, scale=SCALE):
    feat = conv_relu(x, conv)
    acc = feat @ fc.T + bias[None, :] * scale      # int64, same as the HLS accumulator
    return acc.argmax(1)                            # first maximum, like the HLS argmax loop


# ---------------------------------------------------------------- quantisation variants (need the float weights)
def quantise(w, mode, bits=8):
    q = 2 ** (bits - 1) - 1
    if mode == 'trunc127':          # deployed rule: int(v*127), clamp to int8
        return np.clip(np.trunc(w * SCALE), -128, 127).astype(np.int64), SCALE
    if mode == 'round127':
        return np.clip(np.round(w * SCALE), -128, 127).astype(np.int64), SCALE
    if mode == 'maxabs':            # symmetric per-tensor scale from the largest weight
        s = q / np.abs(w).max()
        return np.clip(np.round(w * s), -q, q).astype(np.int64), s
    raise ValueError(mode)


def variant_predict(x, wc, wf, b, mode, bits=8):
    qc, sc = quantise(wc, mode, bits)
    qf, sf = quantise(wf, mode, bits)
    feat = conv_relu(x, qc)
    acc = feat.astype(np.float64) @ qf.T.astype(np.float64)
    if mode in ('trunc127', 'round127'):
        qb = np.clip(np.trunc(b * SCALE) if mode == 'trunc127' else np.round(b * SCALE), -128, 127)
        acc = acc + qb[None, :] * SCALE
    else:
        acc = acc + np.round(b * sc * sf)[None, :]
    return acc.argmax(1)


def float_predict(x, wc, wf, b):
    feat = conv_relu_float(x.astype(np.float64), wc)
    return (feat @ wf.T + b[None, :]).argmax(1)


def conv_relu_float(x, wc):
    n, f = x.shape[0], wc.shape[0]
    out = np.zeros((n, f, 26, 26))
    for kr in range(3):
        for kc in range(3):
            out += x[:, None, kr:kr + 26, kc:kc + 26] * wc[None, :, kr, kc, None, None]
    return np.maximum(out, 0).reshape(n, -1)


def load_float():
    import torch
    sd = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
    return (sd['conv1.weight'].numpy()[:, 0].astype(np.float64), sd['fc.weight'].numpy().astype(np.float64),
            sd['fc.bias'].numpy().astype(np.float64))


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mnist', type=Path, required=True)
    ap.add_argument('--bmp', type=Path)
    a = ap.parse_args()

    conv, fc, bias = parse_header(WEIGHTS_H)
    sets = {'MNIST test (idx)': load_idx(a.mnist)}
    if a.bmp:
        sets['MNIST test (SD-card BMPs)'] = load_bmp_dir(a.bmp)

    rows = []
    try:
        wc, wf, b = load_float()
    except Exception as e:                       # torch missing: int8 rows only
        print('float weights not loaded:', e)
        wc = None
    for name, (x, y) in sets.items():
        def add(model, pred):
            acc = 100.0 * (pred == y).mean()
            per = [100.0 * (pred[y == d] == d).mean() for d in range(10)]
            rows.append([name, model, len(y), int((pred == y).sum()), round(acc, 2)] + [round(p, 2) for p in per])
            print(f'{name:28s} {model:34s} {acc:6.2f} %  ({int((pred == y).sum())}/{len(y)})')
        add('int8 kernel (deployed, bit-exact)', int8_predict(x, conv, fc, bias))
        if wc is not None:
            add('float32', float_predict(x, wc, wf, b))
            add('int8 round instead of truncate', variant_predict(x, wc, wf, b, 'round127'))
            for bits in (8, 6, 4):
                add(f'int{bits} max-abs scale', variant_predict(x, wc, wf, b, 'maxabs', bits))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['dataset', 'model', 'n', 'correct', 'accuracy_pct'] + [f'digit_{d}_pct' for d in range(10)])
        w.writerows(rows)
    print('wrote', OUT.relative_to(ROOT))


if __name__ == '__main__':
    main()
