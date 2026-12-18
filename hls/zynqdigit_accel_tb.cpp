/*
 * ZynqDigit-X — HLS C Simulation Testbench
 * ==========================================
 * Reads every .bmp file from the BMP dataset (testing split),
 * feeds each through the zynqdigit_accel() function, and
 * prints per-digit accuracy exactly like the Python test mode.
 *
 * BMP format assumptions (matches our converter output):
 *   - 8-bit indexed grayscale, 28×28 pixels
 *   - Data offset at byte 10 (uint32_t)
 *   - Width at byte 18, Height at byte 22
 *   - Rows stored bottom-to-top (standard BMP)
 *   - Pixel data: 784 bytes starting at data_offset
 */

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>

#include <hls_stream.h>
#include <ap_axi_sdata.h>

/* ── Forward-declare the DUT ── */
#include "model_weights.h"
#include "model_info.h"

typedef ap_axis<32, 0, 0, 0> stream_pkt_t;

void zynqdigit_accel(
    hls::stream<stream_pkt_t> &dma_input,
    int                       &prediction
);

/* ================================================================
 * Platform-specific directory listing
 * ================================================================ */
#ifdef _WIN32
  #include <windows.h>

  static std::vector<std::string> list_bmp_files(const std::string &dir)
  {
      std::vector<std::string> files;
      WIN32_FIND_DATAA fd;
      std::string pattern = dir + "\\*.bmp";
      HANDLE h = FindFirstFileA(pattern.c_str(), &fd);
      if (h == INVALID_HANDLE_VALUE) return files;
      do {
          if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY))
              files.push_back(dir + "\\" + fd.cFileName);
      } while (FindNextFileA(h, &fd));
      FindClose(h);
      return files;
  }
#else
  #include <dirent.h>

  static std::vector<std::string> list_bmp_files(const std::string &dir)
  {
      std::vector<std::string> files;
      DIR *d = opendir(dir.c_str());
      if (!d) return files;
      struct dirent *ent;
      while ((ent = readdir(d)) != NULL) {
          std::string name(ent->d_name);
          if (name.size() >= 4 && name.substr(name.size()-4) == ".bmp")
              files.push_back(dir + "/" + name);
      }
      closedir(d);
      return files;
  }
#endif

/* ================================================================
 * BMP reader — returns 784 raw grayscale pixels (top-to-bottom)
 * ================================================================ */
static bool read_bmp_28x28(const std::string &path, uint8_t pixels[784])
{
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) return false;

    /* Read header */
    uint8_t hdr[54];
    if (fread(hdr, 1, 54, f) != 54) { fclose(f); return false; }

    /* Verify BMP signature */
    if (hdr[0] != 'B' || hdr[1] != 'M') { fclose(f); return false; }

    uint32_t data_offset = *(uint32_t *)(hdr + 10);
    int32_t  width       = *(int32_t  *)(hdr + 18);
    int32_t  height      = *(int32_t  *)(hdr + 22);
    uint16_t bpp         = *(uint16_t *)(hdr + 28);

    if (width != 28 || height != 28 || bpp != 8) {
        fclose(f);
        return false;
    }

    /* Seek to pixel data */
    fseek(f, data_offset, SEEK_SET);

    /* BMP rows are stored bottom-to-top.
     * Each row is 28 bytes, padded to the nearest 4 bytes = 28 bytes
     * (28 is already a multiple of 4, so no padding). */
    uint8_t raw[784];
    if (fread(raw, 1, 784, f) != 784) { fclose(f); return false; }
    fclose(f);

    /* Flip vertically: BMP row 0 = bottom of image */
    for (int row = 0; row < 28; row++) {
        memcpy(&pixels[row * 28], &raw[(27 - row) * 28], 28);
    }
    return true;
}


/* ================================================================
 * Feed one image through the accelerator
 * ================================================================ */
static int run_inference(uint8_t pixels[784])
{
    hls::stream<stream_pkt_t> dma_stream("dma_input");
    int prediction = -1;

    /* Pack 784 bytes into 196 x 32-bit AXI-Stream beats */
    for (int i = 0; i < 196; i++) {
        stream_pkt_t pkt;
        uint32_t word = 0;
        word |= (uint32_t)pixels[i * 4 + 0];
        word |= (uint32_t)pixels[i * 4 + 1] << 8;
        word |= (uint32_t)pixels[i * 4 + 2] << 16;
        word |= (uint32_t)pixels[i * 4 + 3] << 24;
        pkt.data = word;
        pkt.keep = 0xF;
        pkt.strb = 0xF;
        pkt.last = (i == 195) ? 1 : 0;
        dma_stream.write(pkt);
    }

    /* Run the accelerator */
    zynqdigit_accel(dma_stream, prediction);

    return prediction;
}


/* ================================================================
 * Main — test all BMP images, print per-digit accuracy
 * ================================================================ */
int main()
{
    /* ── Path to dataset ── */
    /* HLS C-sim runs in a generated working directory, so the dataset path must be absolute.
     * Set ZYNQDIGIT_BMP_DIR to the folder that holds "MNIST - JPG - testing/0..9/". */
    const char *env_dir = getenv("ZYNQDIGIT_BMP_DIR");
    std::string base_dir = env_dir ? env_dir
                                   : "model/demo/MNIST Dataset BMP format";

    /* We test on the "testing" split to match Python */
    std::string splits[]  = { "MNIST - JPG - testing" };
    std::string labels[]  = { "Test" };
    int num_splits = 1;

    printf("====================================================\n");
    printf("  ZynqDigit-X  HLS C-Simulation Testbench\n");
    printf("====================================================\n");

    int global_pass = 0;  /* 0 = pass */

    for (int s = 0; s < num_splits; s++) {
        std::string split_dir = base_dir + "/" + splits[s];
        printf("\n  --- Testing on %s split ---\n", labels[s].c_str());

        int total_correct = 0;
        int total_samples = 0;
        int per_digit_correct[10] = {0};
        int per_digit_total[10]   = {0};

        for (int digit = 0; digit < 10; digit++) {
            char digit_path[1024];
            snprintf(digit_path, sizeof(digit_path), "%s/%d",
                     split_dir.c_str(), digit);

            std::vector<std::string> bmp_files = list_bmp_files(digit_path);

            if (bmp_files.empty()) {
                printf("    [WARN] No BMP files in: %s\n", digit_path);
                continue;
            }

            /* Sort for deterministic order */
            std::sort(bmp_files.begin(), bmp_files.end());

            int correct = 0;
            int count   = 0;

            for (size_t i = 0; i < bmp_files.size(); i++) {
                uint8_t pixels[784];
                if (!read_bmp_28x28(bmp_files[i], pixels)) {
                    continue;  /* skip unreadable files */
                }

                int pred = run_inference(pixels);
                if (pred == digit) correct++;
                count++;
            }

            per_digit_correct[digit] = correct;
            per_digit_total[digit]   = count;
            total_correct += correct;
            total_samples += count;

            /* Progress indicator */
            printf("    Digit %d: %d/%d correct\n", digit, correct, count);
            fflush(stdout);
        }

        /* ── Per-digit summary ── */
        printf("\n  Per-Digit Stats (%s):\n", labels[s].c_str());
        for (int d = 0; d < 10; d++) {
            int c = per_digit_correct[d];
            int t = per_digit_total[d];
            int w = t - c;
            if (t > 0) {
                printf("    Digit %d: %d/%d correct (%.2f%%) | %d wrong\n",
                       d, c, t, 100.0 * c / t, w);
            }
        }

        /* ── Overall ── */
        if (total_samples > 0) {
            double acc = 100.0 * total_correct / total_samples;
            printf("\n  Overall %s Accuracy: %.2f%% (%d/%d)\n",
                   labels[s].c_str(), acc, total_correct, total_samples);

            if (acc < 90.0) {
                printf("  [FAIL] Accuracy below 90%%!\n");
                global_pass = 1;
            }
        } else {
            printf("\n  [ERROR] No BMP files found in: %s\n",
                   split_dir.c_str());
            global_pass = 1;
        }
    }

    printf("\n====================================================\n");
    printf("  %s\n", global_pass == 0 ? "PASS" : "FAIL");
    printf("====================================================\n");

    return global_pass;
}
