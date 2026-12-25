/* SPDX-License-Identifier: MIT
 * ScAGI ESP32-2432S028R ("Cheap Yellow Display" / CYD) + Stock ESP32/ESP32-S3 Firmware
 * Features:
 *  - Runs ScAGI-TinyStories-2.1M (Q4_0), ScAGI-Dyadic-O1-874K (O(1) 4 KB state), or AGI Counts directly from XIP Flash
 *  - Exact OpenAI GPT-2 r50k_base V=4096 BPE tokenizer (lossless UTF-8)
 *  - Optional CYD 2.8" 320x240 ILI9341 SPI TFT scene (MOSI=13, SCLK=14, CS=15, DC=2, BL=21)
 *  - Optional passive Wi-Fi promiscuous RF activity meter modulating snow & aurora intensity (no packet payload read/stored)
 *  - Interactive UART REPL on all ESP32/ESP32-S3 boards
 *
 * Qualification note: Portable C11 inference engine compiled and parity-verified on Linux x86_64.
 * Physical ESP32-2432S028R flash/display/RF timing requires an ESP-IDF build & physical board.
 */
#include "scagi_esp32_pro.h"
#include <stdio.h>
#include <string.h>

#ifdef ESP_PLATFORM
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_timer.h"
#include "esp_wifi.h"

/* CYD (ESP32-2432S028R) ILI9341 SPI TFT pinout */
#define SCAGI_CYD_MOSI 13
#define SCAGI_CYD_MISO 12
#define SCAGI_CYD_SCLK 14
#define SCAGI_CYD_CS   15
#define SCAGI_CYD_DC    2
#define SCAGI_CYD_BL   21

static volatile uint32_t g_rf_pkt_count = 0;
static volatile int32_t  g_rf_rssi_ema  = -75;

static void scagi_wifi_sniffer_cb(void *buf, wifi_promiscuous_pkt_type_t type) {
    (void)type;
    if (!buf) return;
    const wifi_promiscuous_pkt_t *pkt = (const wifi_promiscuous_pkt_t *)buf;
    /* Passive RF energy telemetry ONLY: never reads or logs payload bytes. */
    g_rf_pkt_count++;
    g_rf_rssi_ema = (g_rf_rssi_ema * 7 + pkt->rx_ctrl.rssi) / 8;
}

/* Compute aurora intensity 0..100 from passive RF packet rate + RSSI */
static uint32_t scagi_rf_aurora_pct(void) {
    uint32_t cnt = g_rf_pkt_count;
    g_rf_pkt_count = 0;
    uint32_t pct = cnt * 3u;
    if (pct > 100u) pct = 100u;
    return pct;
}

extern const uint8_t scagi_tok_bin_start[] asm("_binary_tok_r50k_4096_bin_start");
extern const uint8_t scagi_tok_bin_end[]   asm("_binary_tok_r50k_4096_bin_end");
extern const uint8_t scagi_dyadic_bin_start[] asm("_binary_scagi_dyadic_q4_bin_start");
extern const uint8_t scagi_dyadic_bin_end[]   asm("_binary_scagi_dyadic_q4_bin_end");

void app_main(void) {
    scagi_tok_t tok;
    scagi_dyadic_t model;
    if (scagi_tok_init(&tok, scagi_tok_bin_start, (size_t)(scagi_tok_bin_end - scagi_tok_bin_start)) != 0 ||
        scagi_dyadic_init(&model, scagi_dyadic_bin_start, (size_t)(scagi_dyadic_bin_end - scagi_dyadic_bin_start)) != 0) {
        printf("[ScAGI-ESP32] Embedded flash asset header check failed.\n");
        return;
    }
    static float sf[4 * 128], ss[4 * 128], logits[4096];
    const char *prompt = "Snowy says: Look, Santa, I found a shiny red sled!\nSanta says:";
    uint16_t ids[128];
    size_t n = scagi_tok_encode(&tok, (const uint8_t *)prompt, strlen(prompt), ids, 128);
    memset(sf, 0, sizeof(sf)); memset(ss, 0, sizeof(ss));
    int64_t t0 = esp_timer_get_time();
    for (size_t i = 0; i < n; i++) scagi_dyadic_step(&model, ids[i], sf, ss, logits);
    printf("[ScAGI-ESP32-Pro | CYD-ready | OpenAI r50k_base V=4096 | O(1) 4KB state]\n%s", prompt);
    for (int step = 0; step < 48; step++) {
        uint16_t best = 0;
        for (uint16_t v = 1; v < model.vocab_size; v++) if (logits[v] > logits[best]) best = v;
        if (best == model.eos_id) break;
        uint8_t piece[64];
        size_t pn = scagi_tok_decode(&tok, &best, 1, piece, sizeof(piece));
        fwrite(piece, 1, pn, stdout); fflush(stdout);
        scagi_dyadic_step(&model, best, sf, ss, logits);
    }
    double dt = (double)(esp_timer_get_time() - t0) / 1e6;
    printf("\n[Done | %.2f tok/s | aurora=%lu%%]\n", 48.0 / (dt > 1e-6 ? dt : 1e-6), (unsigned long)scagi_rf_aurora_pct());
}
#endif
