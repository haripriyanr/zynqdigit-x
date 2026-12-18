<div align="center">

# ZynqDigit-X

**A fused convolution–classifier int8 CNN accelerator for handwritten digits on a Zynq-7010**

![Device](https://img.shields.io/badge/device-XC7Z010-orange)
![Clock](https://img.shields.io/badge/clock-100%20MHz-blue)
![Latency](https://img.shields.io/badge/latency-22.64%20%C2%B5s%2Fimage-success)
![Board accuracy](https://img.shields.io/badge/board%20accuracy-95.88%25-success)
![Tools](https://img.shields.io/badge/Vitis%20HLS%20%7C%20Vivado-2025.1-red)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

</div>

A four-filter CNN for MNIST, trained in PyTorch, quantized to int8 and run as a Vitis HLS accelerator on the
smallest Zynq-7000 part. The kernel streams the 784 pixels in over AXI4-Stream and folds the convolution, ReLU
and the fully connected classifier into a single pass, so the 2,704-value feature map is never stored. A
bare-metal app on the Cortex-A9 reads bitmaps from the SD card, drives the DMA and prints the results over
UART.

📄 **Paper:** [`paper/ZynqDigit-X_paper.pdf`](paper/ZynqDigit-X_paper.pdf) ([.docx](paper/ZynqDigit-X_paper.docx))

<p align="center"><img src="results/figures/architecture.png" alt="System architecture" width="85%"/></p>

## 📊 Results

Every number below comes from a tool report or a CSV in [`results/`](results), produced by the scripts in
[`analysis/`](analysis).

### On the board

| | Value | Source |
|---|---:|---|
| Test images classified correctly | **9,588 / 10,000 (95.88 %)** | UART log, identical per digit to C-simulation |
| Kernel latency | **2,264 cycles = 22.64 µs** at 100 MHz | [`hls_compile.rpt`](results/reports/hls_compile.rpt) |
| End-to-end, SD card → UART | ≈ 21.8 ms per image (SD-card reads dominate) | [`board_uart_log.csv`](results/board_uart_log.csv) |
| Timing (routed) | WNS +0.468 ns, WHS +0.024 ns | [`timing_summary_routed.rpt`](results/reports/timing_summary_routed.rpt) |
| Power (Vivado estimate) | 1.301 W on chip; kernel 94 mW, ARM PS 1.081 W | [`power_routed.rpt`](results/reports/power_routed.rpt) |

<p align="center">
<img src="docs/images/board.jpg" alt="Zynq-7010 board" width="40%"/>
<img src="docs/images/uart_test_suite_2.png" alt="UART accuracy summary" width="40%"/>
</p>

### Resources (XC7Z010-1CLG400)

| Resource | Kernel (HLS estimate) | Full system, post-place | Available |
|---|---:|---:|---:|
| LUT | 3,638 | 2,840 (16.1 %) | 17,600 |
| FF | 2,465 | 3,120 (8.9 %) | 35,200 |
| DSP | 48 | **51 (63.8 %)** | 80 |
| BRAM | 22 × 18 Kb | 13 tiles (21.7 %) | 60 |

| Kernel phase | Trip count | II | Cycles |
|---|---:|---:|---:|
| READ_DMA (196 × 32-bit beats) | 196 | 1 | 198 |
| Conv 3×3 + ReLU + fused FC | 676 | 3 | 2,042 |
| ARGMAX | 9 | 1 | 12 |

### Where the accuracy goes

A bit-exact NumPy model of the integer datapath ([`analysis/evaluate.py`](analysis/evaluate.py)) gives the
same 9,588 correct on the SD-card bitmaps as the board, and splits the gap to floating point:

| Test images | float32 | int8 (deployed) | int8, rounded | int6 | int4 |
|---|---:|---:|---:|---:|---:|
| Original MNIST test set | 96.65 % | **96.56 %** | 96.55 % | 96.60 % | 95.46 % |
| SD-card bitmaps (from a JPEG copy of MNIST) | 96.11 % | **95.88 %** | 96.04 % | 96.09 % | 94.54 % |

int8 costs **0.09 points**; the JPEG-derived test bitmaps cost another **0.68**.

<p align="center"><img src="results/figures/per_digit.png" alt="Per-digit accuracy" width="48%"/> <img src="results/figures/filter_sweep.png" alt="Accuracy versus filter count" width="48%"/></p>

### How many filters? (20 epochs, 3 seeds, int8)

| Filters | int8 weights | float32 | int8 |
|---:|---:|---:|---:|
| 1 | 6.6 KB | 91.95 ± 1.33 % | 91.32 ± 1.41 % |
| 2 | 13.2 KB | 95.72 ± 0.08 % | 95.47 ± 0.29 % |
| 4 (shipped) | 26.5 KB | 96.71 ± 0.30 % | **96.58 ± 0.32 %** |
| 8 | 52.9 KB | 97.43 ± 0.02 % | 97.31 ± 0.05 % |
| 16 | 105.8 KB | 97.51 ± 0.30 % | 97.40 ± 0.37 % |

Eight filters gain about 0.7 points for twice the weights; sixteen add little more.

## 🧠 Design

- **Network:** Conv2d(1→4, 3×3, no bias) → ReLU → Linear(2,704→10); 27,086 parameters; raw 0–255 pixels.
- **Quantization:** `q = clamp(trunc(127·w), −128, 127)` for every weight. The class scores carry a common
  scale of 127², so the argmax matches the float model up to rounding.
- **Accumulators:** int32 convolution sums and int64 class scores, which is safe for any int8 weights
  (worst case ≈ 10^11). For the shipped weights the worst case over any uint8 image is 11,985 for a convolution
  sum and 462,690,059 (≈ 2^28.8) for a class score, so int32 would fit them; the largest score on the test set
  is 5,563,924. Narrower accumulators for a fixed weight set are a way to save DSP slices.
- **Interfaces:** AXI4-Stream in (from AXI DMA, 784 bytes as 196 words), AXI-Lite control and result.
- **Software:** bare-metal, FatFs on the SD card, polling (no interrupts). `test_suite.c` scores all 10,000
  test images; `main.c` is an interactive demo that classifies a folder when you type `run`.

## 📁 Layout

```
model/        PyTorch training, test and C-header export (RUN.sh / RUN.bat menu), trained weights
  src/main.py   train | test | export
  export/       ZynqDigit-X.pth, model_weights.h, model_info.h
  demo/         JPEG → 8-bit BMP converter for the SD card
hls/          Vitis HLS kernel, C-simulation testbench, hls_config.cfg
vivado/       block design (design_1.bd + IP .xci) and the prebuilt bitstream / .xsa
app/          bare-metal Vitis application: main.c (demo), test_suite.c (accuracy run), linker script
analysis/     evaluate.py (bit-exact int8 model), sweep_filters.py, make_figures.py
results/      CSVs, figures and the HLS / Vivado reports
paper/        paper (.docx, .pdf), its builder and the reference check
docs/         board photo, UART screenshots, Vivado screenshots, training recording (demo.mp4)
```

## 🚀 Reproduce

**Model and analysis (any OS, Python 3.10+):**

```bash
cd model && ./RUN.sh          # or RUN.bat: menu for train / test / export (downloads MNIST to model/data)
cd ..
pip install torch torchvision numpy pandas matplotlib python-docx
python analysis/evaluate.py --mnist model/data [--bmp "<folder with 0..9 BMP subfolders>"]
python analysis/sweep_filters.py --mnist model/data
python analysis/make_figures.py
MNIST_DIR=model/data python paper/build_paper.py
```

**Hardware (Vitis / Vivado 2025.1, xc7z010clg400-1):**

1. `hls/`: create an HLS component from `hls_config.cfg`; run C-simulation (set `ZYNQDIGIT_BMP_DIR`),
   synthesis and package as IP.
2. `vivado/`: add the IP repository, open `bd/design_1/design_1.bd`, generate the wrapper, run
   implementation and export the hardware (`.xsa`). Or use `vivado/prebuilt/`.
3. `app/`: create a platform from the `.xsa` with the `xilffs` (FatFs) library, add `main.c` or
   `test_suite.c`, build and run. Put the BMPs on a FAT32 SD card under `test/0 … test/9` (or `demo/`).
4. Open the UART console and type `run` in the demo.

## ⚠️ Limitations

- One convolution layer: accuracy stays near 96–97 % on MNIST.
- The main loop runs at II = 3; partitioning the classifier weights should allow II = 1.
- Power is Vivado's vectorless estimate, not a board measurement.
- No software-only baseline on the Cortex-A9 has been timed yet, so no speed-up over the CPU is claimed.
- The board test used JPEG-derived bitmaps; original-MNIST figures come from the bit-exact model.
- The filter sweep covers accuracy and weight memory only; the other variants were not synthesised.

## 👥 Authors

| Name | Profile |
|---|---|
| **Haripriyan R** | [@haripriyanr](https://github.com/haripriyanr) |
| **Ayden Joshua M** | [@Aydenj-osh](https://github.com/Aydenj-osh) |
| **RS Mohammed Yaseen** | [@rsyaseen-git](https://github.com/rsyaseen-git) |

School of Electronics Engineering, Vellore Institute of Technology, Chennai.

## 📄 Citation

```bibtex
@misc{zynqdigitx_2026,
  title  = {ZynqDigit-X: A Fused Convolution--Classifier int8 Accelerator for Handwritten Digit
            Recognition on a Zynq-7010},
  author = {Haripriyan R and Ayden Joshua M and RS Mohammed Yaseen},
  year   = {2026},
  url    = {https://github.com/haripriyanr/zynqdigit-x}
}
```

## 📚 Key references

| Work | Used for |
|---|---|
| LeCun et al., Proc. IEEE 1998 | MNIST |
| Guo et al., ACM TRETS 2019 | FPGA accelerator design space |
| Umuroglu et al., FINN, FPGA 2017 | comparison (binarized, ZC706) |
| Liang et al., Sensors 2024 | comparison (LeNet-5, XC7Z020) |
| Irmak et al., SIU 2021 | comparison (LeNet, XC7A100T) |
| Jacob et al., CVPR 2018 | integer-only inference |

All seven references, with where each was checked, are in
[`paper/references_verified.md`](paper/references_verified.md).

## License

MIT, see [LICENSE](LICENSE).
