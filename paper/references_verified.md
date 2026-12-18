# References: where each one was checked

Bibliographic fields (title, authors, venue, volume, issue, pages, year) were compared with the Crossref record
for each DOI (`https://api.crossref.org/works/<doi>`) on 2026-12-18. Numbers quoted in the paper were read from
the source named in the last column.

| # | Reference | DOI | Metadata check | Numbers used in the paper, and where they were read |
|---|---|---|---|---|
| 1 | LeCun, Bottou, Bengio, Haffner, Proc. IEEE 86(11):2278–2324, 1998 | 10.1109/5.726791 | Crossref | none (MNIST dataset) |
| 2 | Guo, Zeng, Yu, Wang, Yang, ACM TRETS 12(1):1–26, 2019 | 10.1145/3289185 | Crossref, DBLP | none (survey) |
| 3 | Umuroglu et al., FINN, FPGA '17, pp. 65–74 | 10.1145/3020078.3021744 | Crossref | 95.8 % MNIST accuracy, 0.31 µs latency, ZC706 board: arXiv:1612.07119 abstract |
| 4 | Duarte et al., hls4ml, JINST 13 P07027, 2018 | 10.1088/1748-0221/13/07/P07027 | Crossref, arXiv:1804.06913 | none |
| 5 | Jacob et al., CVPR 2018, pp. 2704–2713 | 10.1109/CVPR.2018.00286 | Crossref, CVF open access | none |
| 6 | Liang, Tan, Xie, Chen, Lin, Yang, Sensors 24(1):240, 2024 (online 31 Dec 2023) | 10.3390/s24010240 | Crossref, PMC10781351 | Table 5 and Table 6 of the PMC full text: PIPELINE design on XC7Z020, 100 MHz, 1.07 ms, LUT 39,443, FF 22,762, DSP 177, BRAM 102, 2.193 W, error rate 0.99 % |
| 7 | Irmak, Alachiotis, Ziener, SIU 2021, pp. 1–4 | 10.1109/SIU53274.2021.9477823 | Crossref, author PDF (University of Twente repository) | Section IV and Tables II–III of the author PDF: XC7A100T (Nexys4 DDR), 125 MHz, 8-bit weights / 16-bit activations, accuracy > 98 %, 70.2 µs per image, BRAM 29, DSP 120, LUT 15,951, FF 17,664, 628 mW (Vivado power report) |

Device facts (XC7Z010: 80 DSP slices, 60 block-RAM tiles of 36 Kb, 17,600 LUTs, 35,200 flip-flops) are read from
the "Available" column of `results/reports/utilization_placed.rpt`.
