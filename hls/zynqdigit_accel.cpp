/*
 * ZynqDigit-X — FPGA CNN Accelerator
 * ====================================
 * Architecture:  Conv2d(1→4, 3×3) → ReLU → FC(2704→10) → argmax
 *
 * Input:   28×28 grayscale image via AXI-Stream (32-bit, 196 beats)
 * Output:  Predicted digit (0-9) via AXI-Lite register
 *
 * Quantization:
 *   - Conv & FC weights are int8 (scaled by 127 from float)
 *   - Conv accumulation uses int32 (max ≈ 291 K for any int8 weights; 11 985 for the shipped ones)
 *   - FC accumulation uses int64 (max ≈ 100 B for any int8 weights, which overflows 32-bit;
 *     for the shipped weights the bound is ≈ 4.6e8, so int32 would fit them)
 *
 * DMA Protocol:
 *   CPU configures AXI DMA: source = image buffer, length = 784 bytes
 *   DMA sends 784/4 = 196 beats of 32-bit data
 *   This accelerator reads EXACTLY 196 beats — no more, no less
 *   → DMA completes cleanly, no hang, no deadlock
 *   → No AXI-Stream Data Width Converter needed in Vivado
 *
 * CPU Control Flow:
 *   1. Write image to DDR
 *   2. Start this accelerator (ap_start via AXI-Lite)
 *   3. Start DMA MM2S transfer (length = 784)
 *   4. Poll ap_done (AXI-Lite)
 *   5. Read 'prediction' register (AXI-Lite)
 */

#include <stdint.h>
#include <hls_stream.h>
#include <ap_axi_sdata.h>

#include "model_weights.h"
#include "model_info.h"

/* ── AXI-Stream packet type (32-bit data, standard sideband signals) ── */
typedef ap_axis<32, 0, 0, 0> stream_pkt_t;

/* ── Derived constants ── */
#define NUM_PIXELS     (INPUT_HEIGHT * INPUT_WIDTH)               /* 784  */
#define NUM_DMA_BEATS  (NUM_PIXELS / 4)                          /* 196  */
#define CONV_OUT_TOTAL (CONV1_OUT_HEIGHT * CONV1_OUT_WIDTH)      /* 676  */

/* Weight quantisation scale (must match Python _to_int8: v * 127) */
#define QUANT_SCALE    127


/* ======================================================================
 * Top-level function — synthesised as IP
 * ====================================================================== */
void zynqdigit_accel(
    hls::stream<stream_pkt_t> &dma_input,   /* AXI-Stream slave  (from DMA)   */
    int                       &prediction   /* AXI-Lite register (result 0-9) */
)
{
    /* ── Interface pragmas ── */
    #pragma HLS INTERFACE axis      port=dma_input
    #pragma HLS INTERFACE s_axilite port=prediction bundle=CTRL
    #pragma HLS INTERFACE s_axilite port=return      bundle=CTRL

    /* ── Local pixel buffer (784 bytes → 1 BRAM18K) ── */
    uint8_t image[NUM_PIXELS];

    /* ==================================================================
     * PHASE 1 — Read all 784 pixels from DMA
     *           196 beats × 4 bytes = 784 bytes, one pixel per byte
     * ================================================================== */
    READ_DMA:
    for (int i = 0; i < NUM_DMA_BEATS; i++) {
        #pragma HLS PIPELINE II=1
        stream_pkt_t pkt = dma_input.read();
        uint32_t word    = pkt.data;
        image[i * 4 + 0] = (uint8_t)((word      ) & 0xFF);
        image[i * 4 + 1] = (uint8_t)((word >>  8) & 0xFF);
        image[i * 4 + 2] = (uint8_t)((word >> 16) & 0xFF);
        image[i * 4 + 3] = (uint8_t)((word >> 24) & 0xFF);
    }

    /* ==================================================================
     * PHASE 2 — Initialise FC accumulators with scaled biases
     *
     *   In Python:  fc_out = Σ(conv_float × fc_w_float) + fc_b_float
     *
     *   In HLS the accumulator has implicit scale QUANT_SCALE²:
     *     accum = Σ( (pixel × conv_w_int8) × fc_w_int8 )
     *           = QUANT_SCALE² × Σ(conv_float × fc_w_float)
     *
     *   To add bias at the same scale:
     *     bias_term = fc_b_int8 × QUANT_SCALE
     *
     *   Argmax is scale-invariant so the final ranking is identical
     *   to the Python model.
     * ================================================================== */
    int64_t fc_acc[FC_OUTPUT_SIZE];
    INIT_FC:
    for (int c = 0; c < FC_OUTPUT_SIZE; c++) {
        #pragma HLS UNROLL
        fc_acc[c] = (int64_t)fc_biases[c] * QUANT_SCALE;
    }

    /* ==================================================================
     * PHASE 3 — Convolution (4 filters × 3×3) + FC accumulation
     *
     *   For each of the 676 valid window positions (26×26):
     *     For each of the 4 conv filters:
     *       1. Compute 3×3 dot product  (int32, max ≈ 291 K)
     *       2. Apply ReLU               (clamp to ≥ 0)
     *       3. Accumulate into 10 FC neurons (int64)
     *
     *   FC weight index matches PyTorch torch.flatten on (B,4,26,26):
     *     flat_index = filter × 676 + row × 26 + col
     * ================================================================== */
    int conv_pixel = 0;

    CONV_ROW:
    for (int row = 0; row < CONV1_OUT_HEIGHT; row++) {
        CONV_COL:
        for (int col = 0; col < CONV1_OUT_WIDTH; col++) {

            FILTER:
            for (int f = 0; f < CONV1_OUT_CHANNELS; f++) {

                /* ── 3×3 convolution ── */
                int32_t conv_sum = 0;
                KERNEL:
                for (int k = 0; k < CONV1_KERNEL_SIZE * CONV1_KERNEL_SIZE; k++) {
                    #pragma HLS UNROLL
                    int kr = k / CONV1_KERNEL_SIZE;
                    int kc = k % CONV1_KERNEL_SIZE;
                    uint8_t px = image[(row + kr) * INPUT_WIDTH + (col + kc)];
                    conv_sum  += (int32_t)px * (int32_t)conv1_weights[f][kr][kc];
                }

                /* ── ReLU ── */
                int32_t activated = (conv_sum > 0) ? conv_sum : 0;

                /* ── FC accumulation ── */
                int fc_idx = f * CONV_OUT_TOTAL + conv_pixel;
                FC_CLASS:
                for (int c = 0; c < FC_OUTPUT_SIZE; c++) {
                    fc_acc[c] += (int64_t)activated * (int64_t)fc_weights[c][fc_idx];
                }
            }
            conv_pixel++;
        }
    }

    /* ==================================================================
     * PHASE 4 — Argmax: find the predicted digit (0-9)
     * ================================================================== */
    int best_class  = 0;
    int64_t best_val = fc_acc[0];

    ARGMAX:
    for (int c = 1; c < FC_OUTPUT_SIZE; c++) {
        #pragma HLS PIPELINE II=1
        if (fc_acc[c] > best_val) {
            best_val   = fc_acc[c];
            best_class = c;
        }
    }

    prediction = best_class;
}
