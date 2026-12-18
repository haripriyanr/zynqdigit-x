"""Design-space sweep: number of 3x3 conv filters vs accuracy (float and deployed int8 rule) and weight memory.

Trains the ZynqDigit-X architecture (Conv2d 1->F, 3x3, no bias -> ReLU -> Linear(F*676 -> 10)) for each F
and seed with the same recipe as model/main.py (Adam 1e-3, cosine schedule, raw 0-255 pixels), but with
fewer epochs. Then quantises with the deployed rule (int(v*127), clamp) and scores the bit-exact int8
model from analysis/evaluate.py on the 10 000 MNIST test images.

Usage:  python analysis/sweep_filters.py --mnist DATA_DIR [--epochs 20] [--seeds 0 1 2] [--filters 1 2 4 8 16]
Output: results/filter_sweep.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchvision import datasets

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import conv_relu, quantise, SCALE   # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'filter_sweep.csv'


class Net(nn.Module):
    def __init__(self, f):
        super().__init__()
        self.conv1 = nn.Conv2d(1, f, 3, bias=False)
        self.fc = nn.Linear(f * 26 * 26, 10)

    def forward(self, x):
        return self.fc(torch.flatten(torch.relu(self.conv1(x)), 1))


def int8_acc(model, x, y):
    wc = model.conv1.weight.detach().numpy()[:, 0].astype(np.float64)
    wf = model.fc.weight.detach().numpy().astype(np.float64)
    b = model.fc.bias.detach().numpy().astype(np.float64)
    qc, _ = quantise(wc, 'trunc127')
    qf, _ = quantise(wf, 'trunc127')
    qb = np.clip(np.trunc(b * SCALE), -128, 127).astype(np.int64)
    correct = 0
    for i in range(0, len(y), 1000):           # chunks keep memory small for F = 16
        acc = conv_relu(x[i:i + 1000], qc) @ qf.T + qb[None, :] * SCALE
        correct += int((acc.argmax(1) == y[i:i + 1000]).sum())
    return 100.0 * correct / len(y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mnist', type=Path, required=True)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--filters', type=int, nargs='+', default=[1, 2, 4, 8, 16])
    ap.add_argument('--threads', type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    # tensors held in memory (raw 0-255 pixels, as in model/main.py); far faster than per-sample transforms
    train = datasets.MNIST(a.mnist, train=True, download=True)
    test = datasets.MNIST(a.mnist, train=False, download=True)
    xtr = train.data.float()[:, None]
    ytr = train.targets
    xt = test.data.numpy()
    yt = test.targets.numpy()
    xt_f = torch.tensor(xt, dtype=torch.float32)[:, None]

    rows = []
    OUT.parent.mkdir(parents=True, exist_ok=True)
    for f in a.filters:
        for seed in a.seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = Net(f)
            opt = torch.optim.Adam(model.parameters(), lr=1e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
            g = torch.Generator().manual_seed(seed)
            t0 = time.time()
            for _ in range(a.epochs):
                model.train()
                perm = torch.randperm(len(ytr), generator=g)
                for i in range(0, len(ytr), 64):
                    idx = perm[i:i + 64]
                    xb, yb = xtr[idx], ytr[idx]
                    opt.zero_grad(set_to_none=True)
                    nn.functional.cross_entropy(model(xb), yb).backward()
                    opt.step()
                sched.step()
            model.eval()
            with torch.no_grad():
                fl = 100.0 * (model(xt_f).argmax(1).numpy() == yt).mean()
            q8 = int8_acc(model, xt, yt)
            n_w = f * 9 + f * 676 * 10 + 10
            rows.append([f, seed, a.epochs, n_w, n_w, round(fl, 2), round(q8, 2), round(time.time() - t0, 1)])
            print(f'filters={f:2d} seed={seed} float={fl:.2f} % int8={q8:.2f} %  ({time.time() - t0:.0f} s)', flush=True)
            with OUT.open('w', newline='') as fh:
                w = csv.writer(fh)
                w.writerow(['filters', 'seed', 'epochs', 'parameters', 'int8_weight_bytes',
                            'float_acc_pct', 'int8_acc_pct', 'train_time_s'])
                w.writerows(rows)


if __name__ == '__main__':
    main()
