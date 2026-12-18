/*
 * ZynqDigit-X — Bare-Metal FPGA Inference Application
 * =====================================================
 * Reads 28×28 BMP digit images from the SD card,
 * streams each through the HLS CNN accelerator via DMA,
 * and prints per-digit accuracy like the Python test mode.
 *
 * SD Card Layout (FAT32):
 *   /test/0/  *.bmp      (digit-0 test images)
 *   /test/1/  *.bmp
 *   ...
 *   /test/9/  *.bmp
 *
 * Hardware Map (from xparameters.h):
 *   Accelerator CTRL : 0x4000_0000
 *   AXI DMA          : 0x41E0_0000
 *   DDR              : 0x0010_0000 – 0x1FFF_FFFF  (512 MB)
 */

#include <stdio.h>
#include <string.h>

#include "xparameters.h"
#include "xil_cache.h"
#include "xil_printf.h"
#include "xzynqdigit_accel.h"
#include "xaxidma.h"
#include "ff.h"

/* ── Hardware instance handles ── */
static XZynqdigit_accel  accel;
static XAxiDma           dma;

/* ── Image buffer in DDR (cache-line aligned) ── */
static u8 image_buf[784] __attribute__((aligned(64)));

/* ── Timeout for polling (prevent infinite hang) ── */
#define POLL_TIMEOUT  10000000


/* ==================================================================
 * init_accel — initialise the HLS accelerator driver
 * ================================================================== */
static int init_accel(void)
{
    XZynqdigit_accel_Config *cfg;

    cfg = XZynqdigit_accel_LookupConfig(XPAR_XZYNQDIGIT_ACCEL_0_BASEADDR);
    if (!cfg) {
        xil_printf("[ERROR] Accelerator config not found\r\n");
        return -1;
    }

    if (XZynqdigit_accel_CfgInitialize(&accel, cfg) != XST_SUCCESS) {
        xil_printf("[ERROR] Accelerator init failed\r\n");
        return -1;
    }

    xil_printf("  Accelerator ready at 0x%08x\r\n",
               (unsigned int)accel.Ctrl_BaseAddress);
    return 0;
}


/* ==================================================================
 * init_dma — initialise the AXI DMA (simple / non-SG mode)
 * ================================================================== */
static int init_dma(void)
{
    XAxiDma_Config *cfg;

    cfg = XAxiDma_LookupConfig(XPAR_XAXIDMA_0_BASEADDR);
    if (!cfg) {
        xil_printf("[ERROR] DMA config not found\r\n");
        return -1;
    }

    if (XAxiDma_CfgInitialize(&dma, cfg) != XST_SUCCESS) {
        xil_printf("[ERROR] DMA init failed\r\n");
        return -1;
    }

    /* Disable DMA interrupts — we poll */
    XAxiDma_IntrDisable(&dma, XAXIDMA_IRQ_ALL_MASK, XAXIDMA_DMA_TO_DEVICE);

    xil_printf("  DMA ready at 0x%08x\r\n",
               (unsigned int)cfg->BaseAddr);
    return 0;
}


/* ==================================================================
 * read_bmp_from_sd — read a 28×28 8-bit BMP into image_buf[]
 *
 * BMP format:
 *   Offset 10 (4 bytes) : pixel data offset
 *   Offset 18 (4 bytes) : width  (must be 28)
 *   Offset 22 (4 bytes) : height (must be 28)
 *   Offset 28 (2 bytes) : bits-per-pixel (must be 8)
 *   Rows stored bottom-to-top
 * ================================================================== */
static int read_bmp_from_sd(const char *path)
{
    FIL     fil;
    FRESULT fr;
    UINT    br;
    u8      hdr[54];

    fr = f_open(&fil, path, FA_READ);
    if (fr != FR_OK) return -1;

    /* Read BMP header */
    fr = f_read(&fil, hdr, 54, &br);
    if (fr != FR_OK || br != 54) { f_close(&fil); return -1; }

    /* Verify BMP signature */
    if (hdr[0] != 'B' || hdr[1] != 'M') { f_close(&fil); return -1; }

    u32 data_offset = *(u32 *)(hdr + 10);
    s32 width       = *(s32 *)(hdr + 18);
    s32 height      = *(s32 *)(hdr + 22);
    u16 bpp         = *(u16 *)(hdr + 28);

    if (width != 28 || height != 28 || bpp != 8) {
        f_close(&fil);
        return -1;
    }

    /* Seek to pixel data */
    f_lseek(&fil, data_offset);

    /* Read raw pixels (bottom-to-top in BMP) */
    u8 raw[784];
    fr = f_read(&fil, raw, 784, &br);
    f_close(&fil);
    if (fr != FR_OK || br != 784) return -1;

    /* Flip vertically: BMP row 0 = bottom of image */
    int row;
    for (row = 0; row < 28; row++) {
        memcpy(&image_buf[row * 28], &raw[(27 - row) * 28], 28);
    }

    return 0;
}


/* ==================================================================
 * run_inference — send image through DMA → accelerator, get result
 *
 * Steps:
 *   1. Flush image_buf from D-cache to DDR
 *   2. Start accelerator (ap_start)
 *   3. Start DMA MM2S transfer (784 bytes)
 *   4. Poll DMA completion
 *   5. Poll accelerator done
 *   6. Read prediction register
 * ================================================================== */
static int run_inference(void)
{
    int timeout;

    /* 1. Flush image buffer from cache to DDR so DMA sees it */
    Xil_DCacheFlushRange((UINTPTR)image_buf, 784);

    /* 2. Start the accelerator (sets ap_start bit) */
    XZynqdigit_accel_Start(&accel);

    /* 3. Start DMA: DDR → MM2S → accelerator's dma_input stream */
    int status = XAxiDma_SimpleTransfer(&dma, (UINTPTR)image_buf,
                                         784, XAXIDMA_DMA_TO_DEVICE);
    if (status != XST_SUCCESS) {
        xil_printf("[ERROR] DMA transfer failed (status=%d)\r\n", status);
        return -1;
    }

    /* 4. Poll DMA MM2S completion */
    timeout = POLL_TIMEOUT;
    while (XAxiDma_Busy(&dma, XAXIDMA_DMA_TO_DEVICE)) {
        if (--timeout == 0) {
            xil_printf("[ERROR] DMA timeout!\r\n");
            return -1;
        }
    }

    /* 5. Poll accelerator done */
    timeout = POLL_TIMEOUT;
    while (!XZynqdigit_accel_IsDone(&accel)) {
        if (--timeout == 0) {
            xil_printf("[ERROR] Accelerator timeout!\r\n");
            return -1;
        }
    }

    /* 6. Read prediction (0-9) */
    return (int)XZynqdigit_accel_Get_prediction(&accel);
}


/* ==================================================================
 * main — mount SD, iterate BMP folders, run inference, print stats
 * ================================================================== */
int main(void)
{
    FATFS   fatfs;
    DIR     dir;
    FILINFO fno;
    FRESULT fr;

    xil_printf("\r\n");
    xil_printf("====================================================\r\n");
    xil_printf("  ZynqDigit-X  FPGA Inference\r\n");
    xil_printf("====================================================\r\n");

    /* ── Initialise hardware ── */
    if (init_accel() != 0) return -1;
    if (init_dma()   != 0) return -1;

    /* ── Mount SD card ── */
    fr = f_mount(&fatfs, "0:/", 1);
    if (fr != FR_OK) {
        xil_printf("[ERROR] SD card mount failed (err=%d)\r\n", fr);
        return -1;
    }
    xil_printf("  SD card mounted\r\n\r\n");

    /* ── Test loop: iterate digits 0-9 ── */
    int total_correct = 0;
    int total_samples = 0;
    int per_digit_correct[10] = {0};
    int per_digit_total[10]   = {0};

    int digit;
    for (digit = 0; digit < 10; digit++) {
        char folder[32];
        sprintf(folder, "test/%d", digit);

        fr = f_opendir(&dir, folder);
        if (fr != FR_OK) {
            xil_printf("  [WARN] Cannot open: %s\r\n", folder);
            continue;
        }

        int correct = 0;
        int count   = 0;

        while (1) {
            fr = f_readdir(&dir, &fno);
            if (fr != FR_OK || fno.fname[0] == 0) break;  /* end of dir */
            if (fno.fattrib & AM_DIR) continue;            /* skip subdirs */

            /* Check .bmp extension */
            int len = strlen(fno.fname);
            if (len < 4) continue;
            if (fno.fname[len-4] != '.' ||
                (fno.fname[len-3] != 'b' && fno.fname[len-3] != 'B') ||
                (fno.fname[len-2] != 'm' && fno.fname[len-2] != 'M') ||
                (fno.fname[len-1] != 'p' && fno.fname[len-1] != 'P'))
                continue;

            /* Build full path */
            char filepath[64];
            sprintf(filepath, "%s/%s", folder, fno.fname);

            /* Read BMP */
            if (read_bmp_from_sd(filepath) != 0) continue;

            /* Run accelerator */
            int pred = run_inference();
            if (pred < 0) continue;

            if (pred == digit) correct++;
            count++;
        }

        f_closedir(&dir);

        per_digit_correct[digit] = correct;
        per_digit_total[digit]   = count;
        total_correct += correct;
        total_samples += count;

        xil_printf("    Digit %d: %d/%d correct\r\n", digit, correct, count);
    }

    /* ── Per-digit summary ── */
    xil_printf("\r\n  Per-Digit Stats:\r\n");
    for (digit = 0; digit < 10; digit++) {
        int c = per_digit_correct[digit];
        int t = per_digit_total[digit];
        int w = t - c;
        if (t > 0) {
            int pct_int  = (c * 10000) / t;
            int pct_hi   = pct_int / 100;
            int pct_lo   = pct_int % 100;
            xil_printf("    Digit %d: %d/%d correct (%d.%02d%%) | %d wrong\r\n",
                       digit, c, t, pct_hi, pct_lo, w);
        }
    }

    /* ── Overall ── */
    if (total_samples > 0) {
        int acc_int = (total_correct * 10000) / total_samples;
        int acc_hi  = acc_int / 100;
        int acc_lo  = acc_int % 100;
        xil_printf("\r\n  Overall Accuracy: %d.%02d%% (%d/%d)\r\n",
                   acc_hi, acc_lo, total_correct, total_samples);
    } else {
        xil_printf("\r\n  [ERROR] No BMP files found on SD card.\r\n");
        xil_printf("  Expected layout: test/0/*.bmp ... test/9/*.bmp\r\n");
    }

    xil_printf("\r\n====================================================\r\n");
    xil_printf("  DONE\r\n");
    xil_printf("====================================================\r\n");

    /* Unmount */
    f_mount(NULL, "0:/", 0);

    return 0;
}
