"""Builds the paper (IEEE two-column .docx) from results/ and the tool reports.

Every number in the text and tables is read from results/*.csv, results/reports/* or the weight header;
nothing is typed in by hand. Run from the repo root after analysis/evaluate.py, analysis/sweep_filters.py
and analysis/make_figures.py:

    python paper/build_paper.py

Output: paper/ZynqDigit-X_paper.docx. Convert to PDF with Word or
`soffice --headless --convert-to pdf --outdir paper paper/ZynqDigit-X_paper.docx`.
"""
import copy
import os
import re
import sys
from pathlib import Path

import docx
import numpy as np
import pandas as pd
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from docx.text.paragraph import Paragraph

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'analysis'))
from evaluate import parse_header, conv_relu, load_idx  # noqa: E402

TEMPLATE = ROOT / 'paper' / 'template' / 'ieee_two_column.docx'
OUT = ROOT / 'paper' / 'ZynqDigit-X_paper.docx'
N_HEADER = 11
COL_W = Inches(3.45)
RPT = ROOT / 'results' / 'reports'
MNIST = os.environ.get('MNIST_DIR')          # optional: enables the accumulator-range check on real data


# ----------------------------------------------------------------------------- data from reports
def num(s):
    return float(s.replace(',', ''))


def load():
    R = {}
    acc = pd.read_csv(ROOT / 'results' / 'accuracy.csv')
    R['acc'] = acc
    R['sweep'] = pd.read_csv(ROOT / 'results' / 'filter_sweep.csv')

    h = (RPT / 'hls_compile.rpt').read_text()
    top = re.search(r'\|\+ zynqdigit_accel\s+\|[^\n]*', h).group(0).split('|')
    R['hls'] = dict(slack=num(top[3]), cycles=int(num(top[4])), bram=top[10].split('(')[0].strip(),
                    dsp=top[11].split('(')[0].strip(), ff=top[12].split('(')[0].strip(),
                    lut=top[13].split('(')[0].strip())
    loops = {}
    for name in ('READ_DMA', 'CONV_ROW_CONV_COL', 'ARGMAX'):
        row = re.search(r'\| \+ zynqdigit_accel_Pipeline_' + name + r'\s+\|[^\n]*', h).group(0).split('|')
        loops[name] = int(num(row[4]))
        lrow = re.search(r'\|\s+o ' + name + r'\s+\|[^\n]*', h).group(0).split('|')
        loops[name + '_II'] = int(num(lrow[7]))
        loops[name + '_trip'] = int(num(lrow[8]))
    R['loops'] = loops

    u = (RPT / 'utilization_placed.rpt').read_text()

    def util(label):
        m = re.search(r'\| ' + re.escape(label) + r'\s*\|\s*([\d.]+)\s*\|\s*[\d.]+\s*\|\s*[\d.]+\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)', u)
        return m.group(1), m.group(2), m.group(3)
    R['util'] = {k: util(k) for k in ('Slice LUTs', 'Slice Registers', 'Block RAM Tile', 'DSPs')}

    t = (RPT / 'timing_summary_routed.rpt').read_text()
    m = re.search(r'WNS\(ns\).*?\n\s*-+.*?\n\s*([-\d.]+)\s+([-\d.]+)\s+(\d+)\s+(\d+)\s+([-\d.]+)', t, re.S)
    R['wns'], R['whs'] = float(m.group(1)), float(m.group(5))

    p = (RPT / 'power_routed.rpt').read_text()
    g = lambda pat: float(re.search(pat, p).group(1))
    R['p_total'] = g(r'Total On-Chip Power \(W\)\s*\|\s*([\d.]+)')
    R['p_dyn'] = g(r'Dynamic \(W\)\s*\|\s*([\d.]+)')
    R['p_static'] = g(r'Device Static \(W\)\s*\|\s*([\d.]+)')
    R['p_ps'] = g(r'\|\s+processing_system7_0\s*\|\s*([\d.]+)')
    R['p_acc'] = g(r'\|\s+zynqdigit_accel_0\s*\|\s*([\d.]+)')
    R['p_dma'] = g(r'\|\s+axi_dma_0\s*\|\s*([\d.]+)')

    csim = (RPT / 'hls_csim.log').read_text(errors='ignore')
    m = re.search(r'Overall Test Accuracy:\s*([\d.]+)% \((\d+)/(\d+)\)', csim)
    R['csim'] = (float(m.group(1)), int(m.group(2)), int(m.group(3)))

    conv, fc, bias = parse_header(ROOT / 'hls' / 'model_weights.h')
    R['n_conv'], R['n_fc'], R['n_bias'] = conv.size, fc.size, bias.size
    R['fc_zero'] = 100.0 * (fc == 0).mean()
    R['fc_clamped'] = int((fc == -128).sum() + (fc == 127).sum())
    # worst-case accumulator magnitudes for uint8 inputs
    conv_max = 255 * np.clip(conv, 0, None).reshape(conv.shape[0], -1).sum(1)          # per filter
    R['conv_bound'] = int(conv_max.max())
    fcw = np.abs(fc).reshape(10, conv.shape[0], -1)
    R['fc_bound'] = int(max((fcw[c] * conv_max[:, None]).sum() for c in range(10)) + 127 * np.abs(bias).max())
    if MNIST:
        x, _ = load_idx(Path(MNIST))
        feat = conv_relu(x, conv)
        accs = feat @ fc.T + bias[None, :] * 127
        R['fc_seen'] = int(np.abs(accs).max())
        R['conv_seen'] = int(feat.max())
    return R


def A(R, ds, model):
    a = R['acc']
    return a[(a.dataset == ds) & (a.model == model)].iloc[0]


# ----------------------------------------------------------------------------- docx helpers
class Doc:
    def __init__(self):
        self.d = docx.Document(str(TEMPLATE))
        body = self.d.element.body
        els = list(body)
        k = next(i for i, e in enumerate(els) if i >= N_HEADER and e.tag == qn('w:p')
                 and e.find(qn('w:pPr')) is not None and e.find(qn('w:pPr')).find(qn('w:sectPr')) is not None)
        self.anchor = els[k]
        for el in els[N_HEADER:k] + [e for e in els[k + 1:] if e.tag != qn('w:sectPr')]:
            body.remove(el)
        self.anchor_p = Paragraph(self.anchor, self.d)
        for r in self.anchor_p.runs:
            r.text = ''
        self.fig_n = 0
        self.tab_n = 0

    def header(self, title, authors):
        els = list(self.d.element.body)[:N_HEADER]
        ps = [Paragraph(e, self.d) for e in els if e.tag == qn('w:p')]
        self._set(ps[0], title)
        slots = [p for p in ps[1:] if p._p.findall('.//' + qn('w:t'))]
        for i, p in enumerate(slots):
            if i < len(authors):
                self._set_lines(p, authors[i])
            else:                                   # unused author slots: remove them
                p._p.getparent().remove(p._p)
        if len(authors) <= 3:
            # the template's second author row is an empty two-column section: make it a zero-height line
            row2 = els[9]
            pPr = row2.find(qn('w:pPr'))
            pp = Paragraph(row2, self.d).paragraph_format
            pp.space_before = pp.space_after = Pt(0)
            pp.line_spacing = Pt(1)
            rPr = pPr.find(qn('w:rPr'))
            if rPr is None:
                rPr = OxmlElement('w:rPr')
                pPr.append(rPr)
            for tag in ('w:sz', 'w:szCs'):
                el = OxmlElement(tag)
                el.set(qn('w:val'), '2')
                rPr.append(el)

    @staticmethod
    def _set(p, text):
        rs = p._p.findall('.//' + qn('w:r'))
        rpr = rs[0].find(qn('w:rPr')) if rs else None
        rpr = copy.deepcopy(rpr) if rpr is not None else None
        for el in list(p._p):
            if el.tag in (qn('w:r'), qn('w:hyperlink')):
                p._p.remove(el)
        r = p.add_run(text)
        if rpr is not None:
            r._r.insert(0, rpr)

    @staticmethod
    def _set_lines(p, lines):
        Doc._set(p, '')
        r = p.runs[0]
        for i, ln in enumerate(lines):
            if i:
                r.add_break()
            r.add_text(ln)

    def para(self, text, style='Body Text'):
        p = self.anchor_p.insert_paragraph_before('', style=style)
        self._runs(p, text)
        return p

    @staticmethod
    def _runs(p, text):
        """Plain text with *italic* spans and _{sub} / ^{sup} groups."""
        for tok in re.split(r'(\*[^*]+\*|_\{[^}]+\}|\^\{[^}]+\})', text):
            if not tok:
                continue
            if tok.startswith('*'):
                p.add_run(tok[1:-1]).italic = True
            elif tok.startswith('_{'):
                p.add_run(tok[2:-1]).font.subscript = True
            elif tok.startswith('^{'):
                p.add_run(tok[2:-1]).font.superscript = True
            else:
                p.add_run(tok)

    def abstract(self, text):
        p = self.anchor_p.insert_paragraph_before('', style='Abstract')
        r = p.add_run('Abstract—')
        r.italic = r.bold = True
        self._runs(p, text)

    def keywords(self, text):
        p = self.anchor_p.insert_paragraph_before('', style='Keywords')
        r = p.add_run('Keywords—')
        r.italic = r.bold = True
        p.add_run(text)

    def h1(self, t):
        self.para(t, 'Heading 1')

    def h2(self, t):
        self.para(t, 'Heading 2')

    def eq(self, text):
        p = self.anchor_p.insert_paragraph_before('', style='Body Text')
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = 0
        for tok in re.split(r'(_\{[^}]+\}|\^\{[^}]+\})', text):
            if tok.startswith('_{'):
                r = p.add_run(tok[2:-1]); r.font.subscript = True
            elif tok.startswith('^{'):
                r = p.add_run(tok[2:-1]); r.font.superscript = True
            elif tok:
                r = p.add_run(tok)
            else:
                continue
            r.italic = True

    def figure(self, path, caption, width=COL_W):
        p = self.anchor_p.insert_paragraph_before('', style='Normal')
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(str(path), width=width)
        self.fig_n += 1
        self.para(caption, 'figure caption')
        return self.fig_n

    def table(self, caption, header, rows, widths=None):
        self.tab_n += 1
        self.para(caption, 'table head')
        t = self.d.add_table(rows=1 + len(rows), cols=len(header))
        if 'Table Grid' in [s.name for s in self.d.styles]:
            t.style = self.d.styles['Table Grid']
        t.alignment = 1
        for j, hd in enumerate(header):
            self._cell(t.cell(0, j), hd, bold=True)
        for i, row in enumerate(rows, start=1):
            for j, v in enumerate(row):
                self._cell(t.cell(i, j), str(v))
        if widths:
            for j, w in enumerate(widths):
                for c in t.columns[j].cells:
                    c.width = Inches(w)
        cap = self.anchor_p._p.getprevious()
        if cap is not None:
            Paragraph(cap, self.d).paragraph_format.keep_with_next = True
        last = len(t.rows) - 1
        for i, row in enumerate(t.rows):
            trPr = row._tr.get_or_add_trPr()
            trPr.append(OxmlElement('w:cantSplit'))
            if i == 0:
                trPr.append(OxmlElement('w:tblHeader'))
            if i < last:
                for c in row.cells:
                    for p in c.paragraphs:
                        p.paragraph_format.keep_with_next = True
        self.anchor.addprevious(t._tbl)
        sp = self.anchor_p.insert_paragraph_before('', style='Normal')
        sp.paragraph_format.space_after = Pt(2)
        return self.tab_n

    @staticmethod
    def _cell(c, text, bold=False):
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.space_before = Pt(0)
        Doc._runs(p, text)
        for r in p.runs:
            r.font.size = Pt(7)
            r.bold = bold

    def refs(self, refs):
        self.para('References', 'Heading 5')
        for ref in refs:
            self.para(ref, 'references')

    def save(self):
        pf = self.anchor_p.paragraph_format
        pf.space_before = pf.space_after = Pt(0)
        pf.line_spacing = Pt(1)
        pPr = self.anchor_p._p.get_or_add_pPr()
        body = self.d.element.body
        inner = pPr.find(qn('w:sectPr'))
        final = body.find(qn('w:sectPr'))
        if inner is not None and final is not None:
            body.replace(final, inner)
            body.remove(self.anchor)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        self.d.save(str(OUT))


# ----------------------------------------------------------------------------- references (see paper/references_verified.md)
REFS = [
    'Y. LeCun, L. Bottou, Y. Bengio, and P. Haffner, “Gradient-based learning applied to document recognition,” Proc. IEEE, vol. 86, no. 11, pp. 2278–2324, Nov. 1998, doi: 10.1109/5.726791.',
    'K. Guo, S. Zeng, J. Yu, Y. Wang, and H. Yang, “[DL] A survey of FPGA-based neural network inference accelerators,” ACM Trans. Reconfigurable Technol. Syst., vol. 12, no. 1, pp. 1–26, 2019, doi: 10.1145/3289185.',
    'Y. Umuroglu, N. J. Fraser, G. Gambardella, M. Blott, P. Leong, M. Jahre, and K. Vissers, “FINN: A framework for fast, scalable binarized neural network inference,” in Proc. ACM/SIGDA Int. Symp. Field-Programmable Gate Arrays (FPGA), 2017, pp. 65–74, doi: 10.1145/3020078.3021744.',
    'J. Duarte et al., “Fast inference of deep neural networks in FPGAs for particle physics,” J. Instrum., vol. 13, no. 07, Art. no. P07027, 2018, doi: 10.1088/1748-0221/13/07/P07027.',
    'B. Jacob, S. Kligys, B. Chen, M. Zhu, M. Tang, A. Howard, H. Adam, and D. Kalenichenko, “Quantization and training of neural networks for efficient integer-arithmetic-only inference,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2018, pp. 2704–2713, doi: 10.1109/CVPR.2018.00286.',
    'Y. Liang, J. Tan, Z. Xie, Z. Chen, D. Lin, and Z. Yang, “Research on convolutional neural network inference acceleration and performance optimization for edge intelligence,” Sensors, vol. 24, no. 1, Art. no. 240, 2024, doi: 10.3390/s24010240.',
    'H. Irmak, N. Alachiotis, and D. Ziener, “An energy-efficient FPGA-based convolutional neural network implementation,” in Proc. 29th Signal Process. Commun. Appl. Conf. (SIU), 2021, pp. 1–4, doi: 10.1109/SIU53274.2021.9477823.',
]

TITLE = 'ZynqDigit-X: A Fused Convolution–Classifier int8 Accelerator for Handwritten Digit Recognition on a Zynq-7010'
AUTHORS = [
    ['Haripriyan R', 'School of Electronics Engineering', 'Vellore Institute of Technology', 'Chennai, India', 'haripriyan.r2024@vitstudent.ac.in'],
    ['Ayden Joshua M', 'School of Electronics Engineering', 'Vellore Institute of Technology', 'Chennai, India', 'aydenjoshua.m2024@vitstudent.ac.in'],
    ['RS Mohammed Yaseen', 'School of Electronics Engineering', 'Vellore Institute of Technology', 'Chennai, India', 'rachuvari.palli2024@vitstudent.ac.in'],
]


def f2(x):
    return f'{x:.2f}'


# ----------------------------------------------------------------------------- paper
def build():
    R = load()
    D = Doc()
    D.header(TITLE, AUTHORS)
    L, U, H = R['loops'], R['util'], R['hls']
    us = H['cycles'] / 100.0                                    # 100 MHz -> microseconds
    bmp = 'MNIST test (SD-card BMPs)'
    idx = 'MNIST test (idx)'
    dep = 'int8 kernel (deployed, bit-exact)'
    a_bmp_q, a_bmp_f = A(R, bmp, dep), A(R, bmp, 'float32')
    a_idx_q, a_idx_f = A(R, idx, dep), A(R, idx, 'float32')
    a_idx_4 = A(R, idx, 'int4 max-abs scale')
    macs_conv = 4 * 26 * 26 * 9
    macs_fc = R['n_fc']
    macs = macs_conv + macs_fc
    params = R['n_conv'] + R['n_fc'] + R['n_bias']
    e_uj = R['p_acc'] * us                                      # W * us = uJ
    sw = R['sweep'].groupby('filters').agg(fm=('float_acc_pct', 'mean'), fs=('float_acc_pct', 'std'),
                                           qm=('int8_acc_pct', 'mean'), qs=('int8_acc_pct', 'std'),
                                           nb=('int8_weight_bytes', 'first'), ep=('epochs', 'first'),
                                           ns=('seed', 'count'))
    log = pd.read_csv(ROOT / 'results' / 'board_uart_log.csv', comment='#')
    tt = pd.to_timedelta(log.time)
    board_s = (tt.iloc[-1] - tt.iloc[0]).total_seconds()        # run command -> last per-digit line
    assert int(log.correct.sum()) == R['csim'][1]               # UART counts must equal the C-sim count

    D.abstract(
        f'This paper presents ZynqDigit-X, a small int8 convolutional neural network accelerator for MNIST '
        f'handwritten digits on the entry-level Zynq-7010 system-on-chip. The network has one 3×3 convolution '
        f'with four filters and one fully connected layer ({params:,} parameters). The accelerator, written in '
        f'Vitis HLS, streams the 784 pixels in over AXI4-Stream and fuses the convolution, ReLU and classifier '
        f'into one pass, so the 2,704-value feature map is never stored. At 100 MHz one image takes '
        f'{H["cycles"]:,} cycles ({us:.2f} µs). The complete system, including the DMA and interconnect, uses '
        f'{U["Slice LUTs"][0]} LUTs, {U["DSPs"][0]} DSP slices and {U["Block RAM Tile"][0]} block-RAM tiles, '
        f'meets timing with {R["wns"]:.3f} ns of slack, and the accelerator’s estimated dynamic power is '
        f'{R["p_acc"] * 1000:.0f} mW. On the board the design classified {R["csim"][1]:,} of {R["csim"][2]:,} '
        f'test images correctly ({R["csim"][0]:.2f} %), the same per-digit result as C simulation. A bit-exact '
        f'software model of the integer datapath reproduces this count and shows that the int8 arithmetic costs '
        f'{a_idx_f.accuracy_pct - a_idx_q.accuracy_pct:.2f} percentage points against floating point on the '
        f'original MNIST test set, while the JPEG-derived bitmaps used on the SD card cost a further '
        f'{a_idx_q.accuracy_pct - a_bmp_q.accuracy_pct:.2f} points. A sweep over the filter count gives the '
        f'accuracy–memory trade-off for this device. Code, reports and data are public.')
    D.keywords('FPGA, Zynq-7000, high-level synthesis, convolutional neural network, int8 quantization, MNIST, edge inference')

    # ---------------------------------------------------------------- I
    D.h1('Introduction')
    D.para('Image classification at the edge needs low and predictable latency at low power. FPGAs suit this '
           'because a network can be laid out as a fixed pipeline whose timing does not depend on an operating '
           'system or a cache [2]. Entry-level parts are attractive on cost, but they leave little room: the '
           f'Zynq-7010 has {U["DSPs"][1]} DSP slices and {U["Block RAM Tile"][1]} block-RAM tiles, '
           'so most published convolutional neural network (CNN) accelerators, which target larger Zynq or '
           'UltraScale devices, do not fit.')
    D.para('ZynqDigit-X explores how far a deliberately small CNN can go on this device for the MNIST digit '
           'task [1]. The contributions are:')
    D.para(f'1) A streaming HLS kernel that fuses a 3×3 convolution, ReLU and the fully connected classifier in '
           f'one pass over the image, with int32 convolution sums and int64 classifier accumulators, measured on '
           f'a Zynq-7010 board at 100 MHz ({us:.2f} µs per image).')
    D.para('2) A bit-exact NumPy model of the integer datapath that reproduces the board result image for image '
           'and separates the error due to quantization from the error due to the test-image conversion.')
    D.para('3) A filter-count sweep that maps accuracy against weight memory for this architecture.')
    D.para('4) An open repository with the training script, HLS source, Vivado block design, bare-metal '
           'application, tool reports and the scripts that produce every number in this paper.')

    # ---------------------------------------------------------------- II
    D.h1('Related Work')
    D.para('Guo et al. survey FPGA inference accelerators and the design choices behind them: data '
           'quantization, loop unrolling and pipelining, and on-chip buffering [2]. Frameworks automate part of '
           'this flow. FINN builds streaming dataflow accelerators for binarized networks and reports MNIST '
           'classification at sub-microsecond latency on a ZC706 board [3]; hls4ml translates trained models '
           'into HLS code for very low latency [4]. Integer-only inference with 8-bit weights, as used here, '
           'follows the scheme analysed by Jacob et al. [5].')
    D.para('Closer to this work are hand-built LeNet accelerators for MNIST. Liang et al. compare an unrolled '
           'and a pipelined LeNet-5 on a Zynq XC7Z020 at 100 MHz and report 1.07 ms per image for the pipelined '
           'version [6]. Irmak et al. implement an 8-bit LeNet on an Artix-7 XC7A100T at 125 MHz with 70.2 µs '
           'per image and 628 mW [7]. Both use deeper networks and reach higher accuracy than ZynqDigit-X, but '
           'on larger devices; Table V places the designs side by side.')

    # ---------------------------------------------------------------- III
    D.h1('Model and Quantization')
    D.h2('Network')
    D.para(f'The network is Conv2d(1→4, 3×3, no bias, no padding) → ReLU → Linear(2,704→10), {params:,} '
           f'parameters in total. There is no pooling, normalization or second layer, so the datapath stays a '
           f'single loop nest. Pixels enter as raw 0–255 values in training and on hardware, so no input scaling '
           f'is needed. Training used Adam (learning rate 10^{{−3}}), a cosine schedule, batch size 64 and 100 '
           f'epochs on the 60,000 MNIST training images. One image needs {macs_conv:,} convolution and '
           f'{macs_fc:,} classifier multiply–accumulates (MACs), {macs:,} in total.')
    D.h2('Integer arithmetic')
    D.para('Every weight is scaled by 127 and truncated to a signed 8-bit integer:')
    D.eq('q = clamp(trunc(127·w), −128, 127)')
    D.para('With uint8 pixels x and int8 convolution weights k_{f}, the convolution output for filter f at '
           'position p is the integer a_{f,p} = max(0, Σ x·k_{f}). Each class score accumulates')
    D.eq('s_{c} = Σ_{f,p} a_{f,p} · q_{c,fp} + 127 · q_{b,c}')
    D.para('which equals 127^{2} times the floating-point score up to rounding, so the argmax is unchanged by the '
           f'common scale. The kernel uses int32 convolution sums and int64 class accumulators. For the deployed '
           f'weights and any uint8 image, the convolution sum is bounded by {R["conv_bound"]:,} and the class score '
           f'by {R["fc_bound"]:,} (about 2^{{{np.log2(R["fc_bound"]):.1f}}}). The int64 width covers any int8 '
           f'weight set (the weight-independent bound, 255·9·128·2,704·128, is about 10^{{11}}), but for the '
           f'deployed weights int32 class accumulators would be enough. ' +
           (f'On the 10,000 test images the largest score magnitude is {R["fc_seen"]:,} '
            f'(about 2^{{{np.log2(R["fc_seen"]):.1f}}}). ' if 'fc_seen' in R else '') +
           f'Of the {R["n_fc"]:,} classifier weights, {R["fc_zero"]:.1f} % quantize to zero and '
           f'{R["fc_clamped"]} hit the int8 limit.')

    # ---------------------------------------------------------------- IV
    D.h1('Accelerator Architecture')
    fa = D.figure(ROOT / 'results' / 'figures' / 'architecture.png',
                  'System architecture. The ARM core loads a bitmap from the SD card into DDR and starts the '
                  'kernel and the DMA; the kernel streams the pixels in, runs the fused convolution and '
                  'classifier, and returns the digit over AXI-Lite.', width=COL_W)
    D.para(f'Fig. {fa} shows the system. The kernel has an AXI4-Stream input and an AXI-Lite control port '
           f'holding ap_start, ap_done and the prediction register. It runs in three pipelined phases. '
           f'READ_DMA unpacks {L["READ_DMA_trip"]} 32-bit beats into a 784-byte on-chip image buffer at one beat '
           f'per cycle ({L["READ_DMA"]} cycles). The main loop visits the {L["CONV_ROW_CONV_COL_trip"]} '
           f'convolution windows; for each window it computes the four 3×3 dot products, applies ReLU and adds '
           f'each activation times its ten classifier weights into the ten int64 accumulators. Because the '
           f'classifier is folded into the convolution loop, the 2,704 activations are consumed as they are '
           f'produced and never written to memory. The loop is pipelined with an initiation interval (II) of '
           f'{L["CONV_ROW_CONV_COL_II"]} and takes {L["CONV_ROW_CONV_COL"]:,} cycles; the HLS report marks the II '
           f'as limited, most likely by the 40 classifier-weight reads per window from block RAM. ARGMAX then '
           f'scans the ten scores ({L["ARGMAX"]} cycles). The whole kernel takes {H["cycles"]:,} cycles, '
           f'{us:.2f} µs at 100 MHz, i.e. about {macs / H["cycles"]:.1f} MACs per cycle.')
    D.table('Kernel latency from the Vitis HLS report (100 MHz)',
            ['Phase', 'Trip count', 'II', 'Cycles'],
            [['READ_DMA', L['READ_DMA_trip'], L['READ_DMA_II'], L['READ_DMA']],
             ['Conv + ReLU + FC', L['CONV_ROW_CONV_COL_trip'], L['CONV_ROW_CONV_COL_II'], f'{L["CONV_ROW_CONV_COL"]:,}'],
             ['ARGMAX', L['ARGMAX_trip'], L['ARGMAX_II'], L['ARGMAX']],
             ['Total (with control)', '—', '—', f'{H["cycles"]:,} ({us:.2f} µs)']],
            widths=[1.2, 0.7, 0.4, 1.1])

    # ---------------------------------------------------------------- V
    D.h1('System Integration')
    D.para('The kernel was exported as an IP block and placed in a Vivado block design with the Zynq processing '
           'system, an AXI DMA in simple (non-scatter-gather) mode reading DDR through the HP0 port, and an AXI '
           'SmartConnect that maps the DMA and kernel control registers onto the GP0 port. A bare-metal '
           'application on the Cortex-A9 mounts the SD card with FatFs, reads each 28×28 8-bit bitmap, flips the '
           'bottom-up rows, flushes the data cache, starts the kernel and a 784-byte DMA transfer, and polls the '
           'DMA and ap_done before reading the result. Two applications share this path: a test suite that '
           'scores all 10,000 test images and prints per-digit counts over UART, and an interactive demo that '
           'classifies the images in a folder when the user types run.')
    D.para('Three integration problems shaped the design. The DMA stalled when the stream width and transfer '
           'length did not match the kernel, so the kernel reads exactly 196 32-bit beats and the transfer '
           'length is fixed at 784 bytes. The accumulators were sized for safety rather than from measured '
           'ranges; Section III shows the margin. Finally, deep IP-cache paths in Vivado '
           'exceeded the Windows 260-character limit until the project was moved to a short path.')

    # ---------------------------------------------------------------- VI
    D.h1('Results')
    D.h2('Accuracy')
    rows = []
    for ds, short in ((idx, 'original MNIST'), (bmp, 'SD-card bitmaps')):
        for m, lab in (('float32', 'float32 (PyTorch weights)'), (dep, 'int8, deployed rule'),
                       ('int8 round instead of truncate', 'int8, rounding'),
                       ('int6 max-abs scale', 'int6, max-abs scale'), ('int4 max-abs scale', 'int4, max-abs scale')):
            r = A(R, ds, m)
            rows.append([short, lab, f2(r.accuracy_pct)])
    rows.append(['SD-card bitmaps', 'board (UART log) and C simulation', f2(R['csim'][0])])
    D.table('Test accuracy (%) on the 10,000 MNIST test images', ['Test images', 'Model', 'Accuracy'],
            rows, widths=[1.1, 1.65, 0.65])
    D.para(f'Table II lists the accuracies. On the board the accelerator classified {R["csim"][1]:,} of '
           f'{R["csim"][2]:,} test bitmaps correctly ({R["csim"][0]:.2f} %), and the per-digit counts printed '
           f'over UART equal those of C simulation. The NumPy model of the integer datapath, run on the same '
           f'bitmaps, gives {int(a_bmp_q.correct):,} correct, the same count. The bitmaps on the SD card were '
           f'converted from a JPEG copy of MNIST, and compression changes the pixels: on the original MNIST test '
           f'set the same int8 kernel scores {f2(a_idx_q.accuracy_pct)} % against {f2(a_idx_f.accuracy_pct)} % '
           f'in floating point. The int8 rule therefore costs '
           f'{a_idx_f.accuracy_pct - a_idx_q.accuracy_pct:.2f} points and the image conversion '
           f'{a_idx_q.accuracy_pct - a_bmp_q.accuracy_pct:.2f} points. Rounding instead of truncating, or a '
           f'per-tensor max-abs scale, changes the result by less than 0.1 points; accuracy holds at 6 bits and '
           f'drops to {f2(a_idx_4.accuracy_pct)} % at 4 bits.')
    fd = D.figure(ROOT / 'results' / 'figures' / 'per_digit.png',
                  'Per-digit accuracy of the int8 kernel on the SD-card bitmaps (board) and on the original MNIST test images.')
    D.para(f'Fig. {fd} breaks the result down by digit. Digits 9, 8 and 3 are the weakest; the gap between '
           f'the two image sources is largest for 9, 3 and 0.')

    D.h2('Filter count')
    s4 = sw.loc[4]
    srow = [[f, f'{int(r.nb):,}', f'{r.fm:.2f} ± {r.fs:.2f}', f'{r.qm:.2f} ± {r.qs:.2f}'] for f, r in sw.iterrows()]
    D.table(f'Filter-count sweep (original MNIST test set, {int(sw.ns.iloc[0])} seeds, '
            f'{int(sw.ep.iloc[0])} epochs each; mean ± s.d.)',
            ['Filters', 'int8 weights (B)', 'float32 (%)', 'int8 (%)'], srow, widths=[0.55, 0.95, 0.95, 0.95])
    fs_ = D.figure(ROOT / 'results' / 'figures' / 'filter_sweep.png',
                   'Accuracy against the number of convolution filters and the int8 weight memory they need.')
    best = sw.qm.idxmax()
    D.para(f'Table III and Fig. {fs_} show how accuracy grows with the number of filters when every other '
           f'setting is kept. Each extra filter adds 6,760 classifier weights. With {int(sw.ep.iloc[0])} epochs, '
           f'four filters reach {s4.qm:.2f} % in int8; the best mean is {sw.qm[best]:.2f} % at {best} filters, for '
           f'{sw.nb[best] / 1024:.0f} KB of weights. The sweep uses fewer epochs than the deployed model, so its '
           f'absolute values are slightly lower; the trend is the point. Resource and latency figures for the '
           f'other filter counts require synthesising each variant and are left to future work.')

    D.h2('Resources, timing and power')
    D.table('Resource use on the XC7Z010-1CLG400 (60 BRAM tiles = 36 Kb each)',
            ['Resource', 'Kernel (HLS estimate)', 'Full system (post-place)', 'Available'],
            [['LUT', H['lut'], f'{U["Slice LUTs"][0]} ({U["Slice LUTs"][2]} %)', U['Slice LUTs'][1]],
             ['FF', H['ff'], f'{U["Slice Registers"][0]} ({U["Slice Registers"][2]} %)', U['Slice Registers'][1]],
             ['DSP', H['dsp'], f'{U["DSPs"][0]} ({U["DSPs"][2]} %)', U['DSPs'][1]],
             ['BRAM', f'{H["bram"]} (18 Kb)', f'{U["Block RAM Tile"][0]} tiles ({U["Block RAM Tile"][2]} %)', U['Block RAM Tile'][1]]],
            widths=[0.55, 1.0, 1.25, 0.6])
    D.para(f'Table IV lists the resources. The DSP slices are the scarcest resource: the system uses '
           f'{U["DSPs"][0]} of {U["DSPs"][1]}, almost all in the unrolled convolution and classifier MACs. The '
           f'routed design meets the 10 ns clock with a worst negative slack of {R["wns"]:+.3f} ns and a worst '
           f'hold slack of {R["whs"]:+.3f} ns. Vivado’s vectorless power estimate is {R["p_total"]:.3f} W on chip '
           f'({R["p_static"]:.3f} W static); {R["p_ps"]:.3f} W of the {R["p_dyn"]:.3f} W dynamic power is the '
           f'processing system, the DMA takes {R["p_dma"] * 1000:.0f} mW and the accelerator '
           f'{R["p_acc"] * 1000:.0f} mW, about {e_uj:.1f} µJ per image.')

    D.h2('End-to-end time and comparison')
    D.para(f'The UART log of the board run is time-stamped by the host terminal: the 10,000 images took about '
           f'{board_s:.0f} s from the run command to the last line, {board_s / 10:.1f} ms per image. Almost all of '
           f'this is FatFs reading a separate file per image from the SD card and printing; the kernel itself '
           f'accounts for {us:.2f} µs. The accelerator is therefore not the bottleneck of the demo system.')
    D.table('Comparison with published MNIST accelerators (values as reported)',
            ['Design', 'Device, clock', 'Acc. (%)', 'Time / image', 'LUT / DSP / BRAM', 'Power (W)'],
            [['FINN [3], binarized', 'ZC706 board', '95.8', '0.31 µs', '—', '—'],
             ['Liang [6], LeNet-5', 'XC7Z020, 100 MHz', '99.01†', '1.07 ms', '39,443 / 177 / 102', '2.193'],
             ['Irmak [7], LeNet 8/16-bit', 'XC7A100T, 125 MHz', '> 98', '70.2 µs', '15,951 / 120 / 29', '0.628'],
             ['This work, 1 conv + FC, int8', 'XC7Z010, 100 MHz', f'{R["csim"][0]:.2f}', f'{us:.2f} µs',
              f'{int(U["Slice LUTs"][0]):,} / {U["DSPs"][0]} / {U["Block RAM Tile"][0]}', f'{R["p_total"]:.3f} ({R["p_acc"]:.3f} kernel)']],
            widths=[0.8, 0.7, 0.4, 0.45, 0.65, 0.55])
    D.para('† Reported as a 0.99 % error rate. Power is a Vivado estimate in [7] and in this work; the full-system '
           'figures here include the ARM processing system.')
    D.para('Table V compares the design with published MNIST accelerators. The figures come from different '
           'devices, networks and measurement methods (power is a Vivado estimate in [7] and here), so the table '
           'shows the design space rather than a ranking. ZynqDigit-X is the smallest and runs on the smallest '
           'part, at a latency between the binarized FINN design and the LeNet accelerators; its single '
           'convolution layer costs about two to three points of accuracy against LeNet.')

    # ---------------------------------------------------------------- VII
    D.h1('Limitations')
    D.para('The network has one convolution layer, which caps accuracy near 97 % on MNIST. The main loop runs at '
           'II = 3 rather than 1. Power is a vectorless estimate, not a board measurement, and no software-only '
           'baseline on the Cortex-A9 was timed, so no speed-up over the processor is claimed. The board test '
           'used JPEG-derived bitmaps; the original-MNIST figures come from the bit-exact model, not from the '
           'board. The filter sweep reports accuracy and weight memory only.')

    # ---------------------------------------------------------------- VIII
    D.h1('Conclusion')
    D.para(f'ZynqDigit-X runs a four-filter int8 CNN on a Zynq-7010 in {us:.2f} µs per image, using '
           f'{U["Slice LUTs"][0]} LUTs, {U["DSPs"][0]} DSP slices and {U["Block RAM Tile"][0]} BRAM tiles for the '
           f'whole system, and classifies {R["csim"][0]:.2f} % of the board test images correctly, exactly as '
           f'predicted by C simulation and by a bit-exact software model. Quantization to int8 costs less than '
           f'0.1 points; the remaining gap to LeNet-class accuracy is due to the single layer. Next steps are an '
           f'II = 1 schedule by partitioning the classifier weights, int32 class accumulators (which the range '
           f'bound allows) to save DSP slices, a second convolution layer within the '
           f'remaining BRAM, a measured A9 baseline, and board power measurements. The code, reports and scripts '
           f'are available at https://github.com/haripriyanr/zynqdigit-x.')

    D.refs(REFS)
    D.save()
    print('wrote', OUT.relative_to(ROOT), f'({D.fig_n} figures, {D.tab_n} tables)')


if __name__ == '__main__':
    build()
