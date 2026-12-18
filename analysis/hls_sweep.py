"""HLS synthesis sweep over filter count, accumulator width and an II=1 schedule.

Every variant is derived from hls/zynqdigit_accel.cpp and uses the seed-0 int8 headers exported by
analysis/sweep_filters.py (same retrained weights as results/filter_sweep.csv).  The sweep records
the Vitis HLS resource estimate, latency, initiation interval, slack and (when C simulation is run)
the 10 000-bitmap test accuracy.  Every number in results/hls_sweep.csv comes from a generated
hls_compile.rpt and csim.log.

Reproduce (run from the repo root after analysis/sweep_filters.py has exported seed-0 headers):

    python analysis/sweep_filters.py --mnist DATA_DIR --epochs 20 --seeds 0 1 2 \
        --export-dir build/headers --export-seed 0
    python analysis/hls_sweep.py --run --headers build/headers \
        --bmp-dir "path/to/MNIST Dataset BMP format" --work build/hls_sweep

To parse reports and logs already generated in the same layout (<work>/compile_<variant>.rpt and
<work>/<variant>/csim.log) and also score the bit-exact NumPy model on the same BMPs, use:

    python analysis/hls_sweep.py --reports-dir build/hls_sweep --out results/hls_sweep.csv \
        --headers build/headers --bmp-dir "path/to/MNIST - JPG - testing"
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import int8_predict, load_bmp_dir, parse_header  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HLS = ROOT / 'hls'
OUT = ROOT / 'results' / 'hls_sweep.csv'

# name, filters, accumulator bits, image partition, fc_weights partition
VARIANTS = [
    ('f1_base', 1, 64, None, None),
    ('f1_ii1', 1, 64, 'cyclic5', None),
    ('f2_base', 2, 64, None, None),
    ('f2_ii1', 2, 64, 'cyclic5', None),
    ('f4_base', 4, 64, None, None),
    ('f4_ii1', 4, 64, 'cyclic5', None),
    ('f4_int32_base', 4, 32, None, None),
    ('f4_int32_ii1', 4, 32, 'cyclic5', None),
    ('f4_fcpart_base', 4, 64, None, 'block4_dim2'),
    ('f8_base', 8, 64, None, None),
    ('f8_ii1', 8, 64, 'cyclic5', None),
    ('f16_base', 16, 64, None, None),
    ('f16_ii1', 16, 64, 'cyclic5', None),
]


def variant_source(bits, image_partition, fc_partition):
    s = (HLS / 'zynqdigit_accel.cpp').read_text()
    if bits == 32:
        s = s.replace('int64_t', 'int32_t')
    if image_partition == 'cyclic5':
        s = s.replace('    uint8_t image[NUM_PIXELS];\n',
                      '    uint8_t image[NUM_PIXELS];\n'
                      '    #pragma HLS ARRAY_PARTITION variable=image cyclic factor=5 dim=1\n')
    if fc_partition == 'block4_dim2':
        s = s.replace('    int64_t fc_acc[FC_OUTPUT_SIZE];\n',
                      '    #pragma HLS ARRAY_PARTITION variable=fc_weights block factor=4 dim=2\n'
                      '    int64_t fc_acc[FC_OUTPUT_SIZE];\n')
    return s


def run_variant(name, filters, bits, image_partition, fc_partition, headers, work, bmp_dir):
    d = work / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    for fn in ('hls_config.cfg', 'zynqdigit_accel_tb.cpp'):
        shutil.copy(HLS / fn, d / fn)
    hdr = headers / f'f{filters}_s0'
    shutil.copy(hdr / 'model_weights.h', d / 'model_weights.h')
    shutil.copy(hdr / 'model_info.h', d / 'model_info.h')
    (d / 'zynqdigit_accel.cpp').write_text(variant_source(bits, image_partition, fc_partition))

    subprocess.run(['v++', '-c', '--mode', 'hls', '--config', 'hls_config.cfg',
                    '--work_dir', 'work'], cwd=d, check=True,
                   stdout=open(d / 'vpp.log', 'w'), stderr=subprocess.STDOUT)
    shutil.copy(d / 'work' / 'reports' / 'hls_compile.rpt', work / f'compile_{name}.rpt')

    # The testbench exits non-zero when accuracy < 90 % (the F=1 variants); the C-simulation itself
    # succeeds in that case, so judge it by the generated accuracy line rather than the return code.
    if bmp_dir:
        env = dict(os.environ, ZYNQDIGIT_BMP_DIR=str(bmp_dir))
        with open(d / 'csim.log', 'w') as fh:
            subprocess.run(['vitis-run', '--mode', 'hls', '--csim', '--config', 'hls_config.cfg',
                            '--work_dir', 'work_csim'], cwd=d, env=env,
                           stdout=fh, stderr=subprocess.STDOUT)
    print('finished', name, flush=True)


def parse_report(path: Path):
    text = path.read_text()
    lines = text.splitlines()
    top = next(l for l in lines if l.startswith('|+ zynqdigit_accel')).strip().strip('|').split('|')
    top = [c.strip() for c in top]
    loop_line = next(l for l in lines if re.search(r'\|\s+o\s+CONV_ROW\S*\s+\|', l))
    loop = [c.strip() for c in loop_line.strip().strip('|').split('|')]
    version = re.search(r'Version:\s*(.+)', text).group(1).strip()
    return {
        'hls_version': version,
        'issue_type': top[1],
        'interval_cycles': int(top[4]),
        'latency_cycles': int(top[7]),
        'latency_us': round(int(top[7]) / 100.0, 2),
        'slack_ns': float(top[9]),
        'bram_18k': int(top[10].split()[0]),
        'dsp': int(top[11].split()[0]),
        'ff': int(top[12].split()[0]),
        'lut': int(top[13].split()[0]),
        'conv_loop': loop[0].split(maxsplit=1)[1],
        'conv_ii': int(loop[4]),
        'conv_trip_count': int(loop[5]),
        'conv_latency_cycles': int(loop[7]),
    }


def parse_csim(path: Path):
    if not path.exists():
        return {}
    text = path.read_text(errors='ignore')
    m = re.search(r'Overall Test Accuracy:\s*([\d.]+)%\s*\((\d+)/(\d+)\)', text)
    if not m:
        return {}
    return {'csim_bmp_pct': float(m.group(1)), 'csim_correct': int(m.group(2)),
            'csim_total': int(m.group(3))}


def model_bmp_accuracy(header: Path, bmp_dir: Path):
    conv, fc, bias = parse_header(header)
    x, y = load_bmp_dir(bmp_dir)
    correct = 0
    for i in range(0, len(y), 1000):
        pred = int8_predict(x[i:i + 1000], conv, fc, bias)
        correct += int((pred == y[i:i + 1000]).sum())
    return 100.0 * correct / len(y), correct, len(y)


def collect(reports_dir: Path, filter_sweep: Path, out: Path, headers: Path = None, bmp_dir: Path = None):
    sw = pd.read_csv(filter_sweep)
    sw0 = sw[sw.seed == 0].set_index('filters')['int8_acc_pct'].to_dict()
    bmp_cache = {}
    if headers and bmp_dir:
        for f in sorted({v[1] for v in VARIANTS}):
            bmp_cache[f] = model_bmp_accuracy(headers / f'f{f}_s0' / 'model_weights.h', bmp_dir)
    rows = []
    for name, filters, bits, image_part, fc_part in VARIANTS:
        r = dict(variant=name, filters=filters, accumulator_bits=bits, seed=0,
                 image_partition=image_part or 'none',
                 fc_weights_partition=fc_part or 'none')
        r.update(parse_report(reports_dir / f'compile_{name}.rpt'))
        r['int8_idx_acc_pct'] = float(sw0[filters])
        if filters in bmp_cache:
            pct, cor, n = bmp_cache[filters]
            r.update(model_bmp_pct=round(pct, 2), model_bmp_correct=cor, model_bmp_n=n)
        r.update(parse_csim(reports_dir / name / 'csim.log'))
        rows.append(r)

    cols = ['variant', 'filters', 'accumulator_bits', 'seed', 'image_partition',
            'fc_weights_partition', 'conv_loop', 'conv_ii', 'conv_trip_count',
            'latency_cycles', 'latency_us', 'interval_cycles', 'conv_latency_cycles',
            'slack_ns', 'issue_type', 'bram_18k', 'dsp', 'ff', 'lut',
            'int8_idx_acc_pct', 'model_bmp_pct', 'model_bmp_correct', 'model_bmp_n',
            'csim_bmp_pct', 'csim_correct', 'csim_total', 'hls_version']
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in cols})
    shown = out.resolve().relative_to(ROOT) if out.resolve().is_relative_to(ROOT) else out
    print('wrote', shown, f'({len(rows)} variants)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', action='store_true', help='synthesise (and optionally C-simulate) every variant')
    ap.add_argument('--headers', type=Path, help='directory with f<F>_s0/model_weights.h from sweep_filters.py')
    ap.add_argument('--bmp-dir', type=Path, help='BMP test folder (0/..9/) for C simulation')
    ap.add_argument('--work', type=Path, default=ROOT / 'build' / 'hls_sweep')
    ap.add_argument('--reports-dir', type=Path, help='parse existing reports in this directory')
    ap.add_argument('--filter-sweep', type=Path, default=ROOT / 'results' / 'filter_sweep.csv')
    ap.add_argument('--out', type=Path, default=OUT)
    a = ap.parse_args()
    if a.run:
        if not a.headers:
            ap.error('--run requires --headers (seed-0 headers from analysis/sweep_filters.py)')
        a.work.mkdir(parents=True, exist_ok=True)
        (a.work / 'variant_names.txt').write_text('\n'.join(v[0] for v in VARIANTS) + '\n')
        for v in VARIANTS:
            run_variant(*v, a.headers, a.work, a.bmp_dir)
        reports_dir = a.work
    else:
        reports_dir = a.reports_dir or a.work
    collect(reports_dir, a.filter_sweep, a.out, a.headers, a.bmp_dir)


if __name__ == '__main__':
    main()
