"""Figures for the README and the paper, drawn from results/*.csv (run evaluate.py and sweep_filters.py first).

Usage:  python analysis/make_figures.py
Output: results/figures/{architecture,filter_sweep,per_digit,hls_sweep}.png
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / 'results' / 'figures'
plt.rcParams.update({'font.size': 9, 'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans',
                     'axes.spines.top': False, 'axes.spines.right': False})
BLUE, ORANGE, GREY, GREEN = '#2b6cb0', '#dd6b20', '#4a5568', '#2f855a'


def box(ax, x, y, w, h, text, fc='#ffffff', ec=GREY, fs=8.5, bold=False, lw=1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.08',
                                fc=fc, ec=ec, lw=lw, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, zorder=3,
            fontweight='bold' if bold else 'normal', linespacing=1.35)


def arrow(ax, x0, y0, x1, y1, label='', color=GREY, off=(0, 0.13), ha='center', fs=7.5):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0), zorder=1,
                arrowprops=dict(arrowstyle='-|>', color=color, lw=1.4, shrinkA=0, shrinkB=0))
    if label:
        ax.text((x0 + x1) / 2 + off[0], (y0 + y1) / 2 + off[1], label, ha=ha, va='center', fontsize=fs,
                color=color, zorder=4, bbox=dict(fc='white', ec='none', pad=1.0))


def architecture():
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    ax.set_xlim(0, 14.4)
    ax.set_ylim(0, 7.8)
    ax.axis('off')
    # regions
    ax.add_patch(FancyBboxPatch((0.15, 0.2), 4.9, 7.25, boxstyle='round,pad=0.02,rounding_size=0.15',
                                fc='#ebf4ff', ec=BLUE, lw=1.2, zorder=0))
    ax.text(2.6, 7.12, 'Processing system (PS)', ha='center', fontsize=9, fontweight='bold', color=BLUE)
    ax.add_patch(FancyBboxPatch((5.6, 0.2), 8.65, 7.25, boxstyle='round,pad=0.02,rounding_size=0.15',
                                fc='#fffaf0', ec=ORANGE, lw=1.2, zorder=0))
    ax.text(9.9, 7.12, 'Programmable logic (PL), 100 MHz', ha='center', fontsize=9, fontweight='bold', color=ORANGE)

    box(ax, 0.5, 5.2, 4.2, 1.45, 'DDR3\n784-byte image buffer')
    box(ax, 0.5, 2.9, 4.2, 1.5, 'ARM Cortex-A9\nbare-metal app (FatFs)\npolls DMA and ap_done')
    box(ax, 0.5, 0.55, 1.95, 1.5, 'SD card\n28×28 BMPs')
    box(ax, 2.75, 0.55, 1.95, 1.5, 'UART\nresults')
    arrow(ax, 1.5, 2.05, 1.5, 2.9)
    arrow(ax, 3.7, 2.9, 3.7, 2.05)
    arrow(ax, 2.6, 4.4, 2.6, 5.2, 'write', BLUE, off=(0.35, 0))

    box(ax, 6.0, 5.2, 2.3, 1.45, 'AXI DMA\nMM2S\n(HP0 read)')
    box(ax, 6.0, 2.9, 2.3, 1.5, 'AXI\nSmartConnect\n(GP0)')
    arrow(ax, 4.7, 5.92, 6.0, 5.92, 'pixels', BLUE)
    arrow(ax, 4.7, 3.65, 6.0, 3.65, 'control', BLUE)
    arrow(ax, 7.15, 4.4, 7.15, 5.2, 'AXI-Lite', GREY, off=(0.55, 0), fs=7)

    # accelerator
    ax.add_patch(FancyBboxPatch((9.3, 0.55), 4.6, 6.1, boxstyle='round,pad=0.02,rounding_size=0.12',
                                fc='#ffffff', ec=ORANGE, lw=1.6, zorder=1))
    ax.text(11.6, 6.32, 'ZynqDigit-X kernel (Vitis HLS)', ha='center', fontsize=8.5, fontweight='bold')
    box(ax, 9.6, 4.95, 4.0, 1.0, 'READ_DMA\n196 × 32-bit beats → 784 B', fc='#fff5eb', fs=7.8)
    box(ax, 9.6, 3.5, 4.0, 1.05, 'Conv 3×3, 4 filters, int8\nReLU, int32 sums', fc='#fff5eb', fs=7.8)
    box(ax, 9.6, 2.05, 4.0, 1.05, 'Fused FC: 10 int64 accumulators\n$acc_c$ += $a_{f,p}\\cdot w_{c,fp}$', fc='#fff5eb', fs=7.8)
    box(ax, 9.6, 0.8, 4.0, 0.9, 'ARGMAX → prediction', fc='#fff5eb', fs=7.8)
    for y0, y1 in ((4.95, 4.55), (3.5, 3.1), (2.05, 1.7)):
        arrow(ax, 11.6, y0, 11.6, y1)
    arrow(ax, 8.3, 5.45, 9.6, 5.45, 'AXIS', ORANGE, off=(0, 0.2), fs=7)
    arrow(ax, 8.3, 3.25, 9.3, 3.25, 'CTRL', GREY, off=(0, 0.2), fs=7)
    fig.tight_layout(pad=0.2)
    fig.savefig(FIG / 'architecture.png', dpi=250)
    plt.close(fig)


def filter_sweep():
    p = ROOT / 'results' / 'filter_sweep.csv'
    if not p.exists():
        print('skip filter_sweep (no csv)')
        return
    d = pd.read_csv(p)
    g = d.groupby('filters').agg(fm=('float_acc_pct', 'mean'), fs=('float_acc_pct', 'std'),
                                 qm=('int8_acc_pct', 'mean'), qs=('int8_acc_pct', 'std'),
                                 kb=('int8_weight_bytes', 'first')).reset_index()
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    ax.errorbar(g.filters, g.fm, yerr=g.fs, marker='o', ms=4, color=BLUE, capsize=3, label='float32')
    ax.errorbar(g.filters, g.qm, yerr=g.qs, marker='s', ms=4, color=ORANGE, capsize=3, label='int8 (deployed rule)')
    ax.set_xscale('log', base=2)
    ax.set_xticks(g.filters)
    ax.set_xticklabels([f'{f}\n{kb / 1024:.0f} KB' for f, kb in zip(g.filters, g.kb)])
    ax.set_xlabel('conv filters  /  int8 weight memory')
    ax.set_ylabel('MNIST test accuracy (%)')
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, loc='lower right', fontsize=7.5)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / 'filter_sweep.png', dpi=250)
    plt.close(fig)


def per_digit():
    d = pd.read_csv(ROOT / 'results' / 'accuracy.csv')
    sel = [('MNIST test (SD-card BMPs)', 'int8 kernel (deployed, bit-exact)', 'SD-card BMPs', ORANGE),
           ('MNIST test (idx)', 'int8 kernel (deployed, bit-exact)', 'original MNIST (idx)', BLUE)]
    fig, ax = plt.subplots(figsize=(3.5, 2.45))
    w = 0.36
    for k, (ds, m, lab, c) in enumerate(sel):
        r = d[(d.dataset == ds) & (d.model == m)].iloc[0]
        ax.bar([i + (k - 0.5) * w for i in range(10)], [r[f'digit_{i}_pct'] for i in range(10)], w, color=c, label=lab)
    ax.set_xticks(range(10))
    ax.set_xlabel('digit')
    ax.set_ylabel('accuracy (%)')
    ax.set_ylim(88, 100)
    ax.grid(axis='y', alpha=0.3)
    ax.legend(frameon=False, fontsize=7, loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=2, columnspacing=1.0)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / 'per_digit.png', dpi=250)
    plt.close(fig)


def hls_sweep():
    p = ROOT / 'results' / 'hls_sweep.csv'
    if not p.exists():
        print('skip hls_sweep (no csv)')
        return
    d = pd.read_csv(p)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.5, 3.65))
    styles = {3: ('o', BLUE, 'II = 3'), 1: ('s', ORANGE, 'II = 1')}
    for ii, (mk, c, lab) in styles.items():
        s = d[(d.conv_ii == ii) & (d.accumulator_bits == 64) & (d.fc_weights_partition == 'none')
              & (d.variant != 'f4_fcpart_base')].sort_values('filters')
        ax1.plot(s.filters, s.latency_us, marker=mk, ms=4, color=c, label=lab)
        bad = s[s.issue_type != '-']
        if len(bad):
            ax1.plot(bad.filters, bad.latency_us, ls='none', marker='x', ms=7, mew=1.6, color='#c53030')
            ax1.annotate('timing\nviolation', xy=(bad.filters.iloc[0], bad.latency_us.iloc[0]),
                         xytext=(0, -26), textcoords='offset points', ha='center', fontsize=6.5, color='#c53030')
    ax1.set_xscale('log', base=2)
    ax1.set_yscale('log')
    ax1.set_xticks([1, 2, 4, 8, 16])
    ax1.set_xticklabels(['1', '2', '4', '8', '16'])
    ax1.set_yticks([10, 20, 50, 100, 300])
    ax1.set_yticklabels(['10', '20', '50', '100', '300'])
    ax1.set_xlabel('conv filters')
    ax1.set_ylabel('kernel latency (µs, 100 MHz)')
    ax1.set_title('(a) Latency vs. filter count', fontsize=8.5)
    ax1.grid(alpha=0.3, which='both')
    ax1.legend(frameon=False, fontsize=7, loc='upper left')

    sel = ['f4_base', 'f4_int32_base', 'f4_ii1', 'f4_int32_ii1']
    labs = ['II=3\nint64', 'II=3\nint32', 'II=1\nint64', 'II=1\nint32']
    r = d.set_index('variant').loc[sel]
    x = range(len(sel))
    w = 0.36
    ax2.bar([i - w / 2 for i in x], r.bram_18k, w, color=BLUE, label='BRAM18')
    ax2.bar([i + w / 2 for i in x], r.dsp, w, color=ORANGE, label='DSP')
    for i, (b, ds) in enumerate(zip(r.bram_18k, r.dsp)):
        ax2.text(i - w / 2, b + 1, str(b), ha='center', fontsize=6.5)
        ax2.text(i + w / 2, ds + 1, str(ds), ha='center', fontsize=6.5)
    ax2.set_xticks(list(x))
    ax2.set_xticklabels(labs, fontsize=6.5)
    ax2.set_ylabel('count')
    ax2.set_ylim(0, max(r.dsp.max(), r.bram_18k.max()) * 1.2)
    ax2.set_title('(b) F = 4 resource cost', fontsize=8.5)
    ax2.grid(axis='y', alpha=0.3)
    ax2.legend(frameon=False, fontsize=7, loc='upper left', ncol=2)
    fig.tight_layout(pad=0.3, h_pad=0.8)
    fig.savefig(FIG / 'hls_sweep.png', dpi=250)
    plt.close(fig)


if __name__ == '__main__':
    FIG.mkdir(parents=True, exist_ok=True)
    architecture()
    filter_sweep()
    per_digit()
    hls_sweep()
    print('figures in', FIG.relative_to(ROOT))
