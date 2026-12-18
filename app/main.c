/*
 * ZynqDigit-X — Interactive FPGA Inference Demo
 * ================================================
 * Waits for the user to type "run" or "RUN" over UART,
 * then reads every .bmp in /demo on the SD card,
 * runs inference, and prints: '012.bmp' is 0
 *
 * SD card layout (FAT32):
 *   /demo/012.bmp
 *   /demo/testA.bmp
 *   ...
 *
 * The expected digit is the FIRST character of the
 * filename (e.g.  '0xx.bmp' → expected 0).
 *
 * Hardware Map (from xparameters.h):
 *   Accelerator CTRL : 0x4000_0000
 *   AXI DMA          : 0x41E0_0000
 */

#include <stdio.h>
#include <string.h>

#include "xparameters.h"
#include "xil_cache.h"
#include "xil_printf.h"
#include "xzynqdigit_accel.h"
#include "xaxidma.h"
#include "ff.h"

/* ── Hardware handles ── */
static XZynqdigit_accel  accel;
static XAxiDma           dma;

/* ── Image buffer (cache-line aligned) ── */
static u8 image_buf[784] __attribute__((aligned(64)));

#define POLL_TIMEOUT  10000000


/* ==================================================================
 * init_accel
 * ================================================================== */
static int init_accel(void)
{
    XZynqdigit_accel_Config *cfg;
    cfg = XZynqdigit_accel_LookupConfig(XPAR_XZYNQDIGIT_ACCEL_0_BASEADDR);
    if (!cfg) { xil_printf("[ERROR] Accel config not found\r\n"); return -1; }
    if (XZynqdigit_accel_CfgInitialize(&accel, cfg) != XST_SUCCESS) {
        xil_printf("[ERROR] Accel init failed\r\n"); return -1;
    }
    xil_printf("  Accelerator ready at 0x%08x\r\n",
               (unsigned int)accel.Ctrl_BaseAddress);
    return 0;
}


/* ==================================================================
 * init_dma
 * ================================================================== */
static int init_dma(void)
{
    XAxiDma_Config *cfg;
    cfg = XAxiDma_LookupConfig(XPAR_XAXIDMA_0_BASEADDR);
    if (!cfg) { xil_printf("[ERROR] DMA config not found\r\n"); return -1; }
    if (XAxiDma_CfgInitialize(&dma, cfg) != XST_SUCCESS) {
        xil_printf("[ERROR] DMA init failed\r\n"); return -1;
    }
    XAxiDma_IntrDisable(&dma, XAXIDMA_IRQ_ALL_MASK, XAXIDMA_DMA_TO_DEVICE);
    xil_printf("  DMA ready at 0x%08x\r\n", (unsigned int)cfg->BaseAddr);
    return 0;
}


/* ==================================================================
 * read_bmp_from_sd — read a 28x28 8-bit BMP into image_buf[]
 * ================================================================== */
static int read_bmp_from_sd(const char *path)
{
    FIL     fil;
    FRESULT fr;
    UINT    br;
    u8      hdr[54];

    fr = f_open(&fil, path, FA_READ);
    if (fr != FR_OK) return -1;

    fr = f_read(&fil, hdr, 54, &br);
    if (fr != FR_OK || br != 54) { f_close(&fil); return -1; }
    if (hdr[0] != 'B' || hdr[1] != 'M') { f_close(&fil); return -1; }

    u32 data_offset = *(u32 *)(hdr + 10);
    s32 width       = *(s32 *)(hdr + 18);
    s32 height      = *(s32 *)(hdr + 22);
    u16 bpp         = *(u16 *)(hdr + 28);

    if (width != 28 || height != 28 || bpp != 8) {
        f_close(&fil);
        return -1;
    }

    f_lseek(&fil, data_offset);

    u8 raw[784];
    fr = f_read(&fil, raw, 784, &br);
    f_close(&fil);
    if (fr != FR_OK || br != 784) return -1;

    /* Flip vertically (BMP is bottom-to-top) */
    int row;
    for (row = 0; row < 28; row++) {
        memcpy(&image_buf[row * 28], &raw[(27 - row) * 28], 28);
    }

    return 0;
}


/* ==================================================================
 * run_inference — DMA image → accelerator → read prediction
 * ================================================================== */
static int run_inference(void)
{
    int timeout;

    Xil_DCacheFlushRange((UINTPTR)image_buf, 784);

    XZynqdigit_accel_Start(&accel);

    int status = XAxiDma_SimpleTransfer(&dma, (UINTPTR)image_buf,
                                         784, XAXIDMA_DMA_TO_DEVICE);
    if (status != XST_SUCCESS) {
        xil_printf("[ERROR] DMA transfer failed (%d)\r\n", status);
        return -1;
    }

    timeout = POLL_TIMEOUT;
    while (XAxiDma_Busy(&dma, XAXIDMA_DMA_TO_DEVICE)) {
        if (--timeout == 0) { xil_printf("[ERROR] DMA timeout!\r\n"); return -1; }
    }

    timeout = POLL_TIMEOUT;
    while (!XZynqdigit_accel_IsDone(&accel)) {
        if (--timeout == 0) { xil_printf("[ERROR] Accel timeout!\r\n"); return -1; }
    }

    return (int)XZynqdigit_accel_Get_prediction(&accel);
}


/* ==================================================================
 * run_demo — scan /demo folder, infer each .bmp, print results
 * ================================================================== */
static void run_demo(void)
{
    DIR     dir;
    FILINFO fno;
    FRESULT fr;

    fr = f_opendir(&dir, "demo");
    if (fr != FR_OK) {
        xil_printf("  [ERROR] Cannot open /demo folder on SD (err=%d)\r\n", fr);
        return;
    }

    xil_printf("\r\n  ---- Demo Results ----\r\n");

    while (1) {
        fr = f_readdir(&dir, &fno);
        if (fr != FR_OK || fno.fname[0] == 0) break;
        if (fno.fattrib & AM_DIR) continue;

        /* Check .bmp extension */
        int len = strlen(fno.fname);
        if (len < 5) continue;
        if (fno.fname[len-4] != '.' ||
            (fno.fname[len-3] != 'b' && fno.fname[len-3] != 'B') ||
            (fno.fname[len-2] != 'm' && fno.fname[len-2] != 'M') ||
            (fno.fname[len-1] != 'p' && fno.fname[len-1] != 'P'))
            continue;

        /* Build path */
        char filepath[80];
        sprintf(filepath, "demo/%s", fno.fname);

        /* Read BMP */
        if (read_bmp_from_sd(filepath) != 0) {
            xil_printf("  [SKIP] '%s' — could not read BMP\r\n", fno.fname);
            continue;
        }

        /* Infer */
        int pred = run_inference();
        if (pred < 0) {
            xil_printf("  [FAIL] '%s' — inference error\r\n", fno.fname);
            continue;
        }

        xil_printf("  '%s' is %d\r\n", fno.fname, pred);
    }

    f_closedir(&dir);
    xil_printf("  ---- End of Demo ----\r\n\r\n");
}


/* ==================================================================
 * read_line — read a line from UART (blocking, with echo)
 * ================================================================== */
static void read_line(char *buf, int max_len)
{
    int i = 0;
    while (i < max_len - 1) {
        char c = inbyte();         /* blocking read from UART */
        if (c == '\r' || c == '\n') {
            outbyte('\r');
            outbyte('\n');
            break;
        }
        if (c == 0x08 || c == 0x7F) {  /* backspace / delete */
            if (i > 0) {
                i--;
                outbyte('\b'); outbyte(' '); outbyte('\b');
            }
            continue;
        }
        buf[i++] = c;
        outbyte(c);                /* echo */
    }
    buf[i] = '\0';
}


/* ==================================================================
 * main
 * ================================================================== */
int main(void)
{
    FATFS fatfs;
    char  cmd[16];

    xil_printf("\r\n");
    xil_printf("====================================================\r\n");
    xil_printf("  ZynqDigit-X  FPGA Inference — Interactive Demo\r\n");
    xil_printf("====================================================\r\n");

    /* Init HW */
    if (init_accel() != 0) return -1;
    if (init_dma()   != 0) return -1;

    /* Mount SD */
    FRESULT fr = f_mount(&fatfs, "0:/", 1);
    if (fr != FR_OK) {
        xil_printf("[ERROR] SD card mount failed (err=%d)\r\n", fr);
        return -1;
    }
    xil_printf("  SD card mounted\r\n\r\n");

    /* ── Interactive loop ── */
    while (1) {
        xil_printf("ZynqDigit> ");
        read_line(cmd, sizeof(cmd));

        if (strcmp(cmd, "run") == 0 || strcmp(cmd, "RUN") == 0) {
            run_demo();
        } else if (strcmp(cmd, "exit") == 0 || strcmp(cmd, "EXIT") == 0) {
            xil_printf("  Goodbye!\r\n");
            break;
        } else if (strlen(cmd) > 0) {
            xil_printf("  Unknown command. Type 'run' or 'exit'.\r\n");
        }
    }

    f_mount(NULL, "0:/", 0);
    return 0;
}
