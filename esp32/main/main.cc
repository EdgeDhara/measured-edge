// Measured Edge (EdgeDhara): small-model speed test for the ESP32.
// Method: 20 warm-up runs, then at least 200 inferences and 60 seconds, 3 repeats, settings interleaved.
// Only Invoke() is timed. One core is used. Wi-Fi, Bluetooth and LoRa are never started.
// Results are printed as lines that start with "ME:" and hold one JSON object each.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include "esp_app_desc.h"
#include "esp_chip_info.h"
#include "esp_clk_tree.h"
#include "esp_flash.h"
#include "esp_heap_caps.h"
#include "esp_idf_version.h"
#include "esp_psram.h"
#include "esp_rom_crc.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"

#define EMBED(n) extern const uint8_t n##_start[] asm("_binary_" #n "_tflite_start"); extern const uint8_t n##_end[] asm("_binary_" #n "_tflite_end");
EMBED(kws) EMBED(vww) EMBED(ic) EMBED(ad)
#define REAL(n) extern const int8_t real_##n[] asm("_binary_real_" #n "_bin_start");
REAL(kws) REAL(vww) REAL(ic) REAL(ad)

struct Model { const char* name; const uint8_t* data; const uint8_t* end; const int8_t* real; };
static const Model kModels[] = {{"kws", kws_start, kws_end, real_kws}, {"vww", vww_start, vww_end, real_vww}, {"ic", ic_start, ic_end, real_ic}, {"ad", ad_start, ad_end, real_ad}};
#ifdef ME_QUICK
constexpr int kWarmup = 1, kMinIters = 3, kRepeats = 1, kChecks = 8, kMaxLat = 60000;
constexpr int64_t kMinUs = 0;
#else
constexpr int kWarmup = 20, kMinIters = 200, kRepeats = 3, kChecks = 8, kMaxLat = 60000;
constexpr int64_t kMinUs = 60LL * 1000 * 1000;
#endif
constexpr int kReal = 20;  // real inputs per model
constexpr size_t kTrialArena = 512 * 1024;
using Resolver = tflite::MicroMutableOpResolver<7>;

// Same generator as tools/reference.py, so the laptop sees identical inputs.
static void fill(int8_t* p, size_t n, uint32_t seed) {
  uint32_t x = seed * 2654435761u + 1;
  for (size_t i = 0; i < n; i++) { x = x * 1664525u + 1013904223u; p[i] = static_cast<int8_t>(x >> 24); }
}

static size_t arena_needed(const Model& m, Resolver& r) {
  auto* a = static_cast<uint8_t*>(heap_caps_aligned_alloc(16, kTrialArena, MALLOC_CAP_SPIRAM));
  if (!a) return 0;
  size_t used = 0;
  { tflite::MicroInterpreter it(tflite::GetModel(m.data), r, a, kTrialArena); if (it.AllocateTensors() == kTfLiteOk) used = it.arena_used_bytes(); }
  heap_caps_free(a);
  return used;
}

static void run(const Model& m, Resolver& r, int repeat, int32_t* lat) {
  size_t need = arena_needed(m, r);
  if (!need) { printf("ME:{\"type\":\"error\",\"model\":\"%s\",\"what\":\"could not allocate tensors\"}\n", m.name); return; }
  size_t size = (need + 1024 + 15) & ~size_t(15);
  const char* where = "internal";
  auto* arena = static_cast<uint8_t*>(heap_caps_aligned_alloc(16, size, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
  if (!arena) { where = "psram"; arena = static_cast<uint8_t*>(heap_caps_aligned_alloc(16, size, MALLOC_CAP_SPIRAM)); }
  {
    tflite::MicroInterpreter it(tflite::GetModel(m.data), r, arena, size);
    if (!arena || it.AllocateTensors() != kTfLiteOk) { printf("ME:{\"type\":\"error\",\"model\":\"%s\",\"what\":\"arena\"}\n", m.name); heap_caps_free(arena); return; }
    TfLiteTensor *in = it.input(0), *out = it.output(0);
    if (repeat == 0) {
      for (int c = 0; c < kChecks + kReal; c++) {
        bool noise = c < kChecks;
        if (noise) fill(in->data.int8, in->bytes, c + 1); else memcpy(in->data.int8, m.real + (c - kChecks) * in->bytes, in->bytes);
        it.Invoke();
        printf("ME:{\"type\":\"check\",\"model\":\"%s\",\"set\":\"%s\",\"input\":%d,\"output\":\"", m.name, noise ? "noise" : "real", noise ? c + 1 : c - kChecks);
        for (size_t i = 0; i < out->bytes; i++) printf("%02x", static_cast<uint8_t>(out->data.int8[i]));
        printf("\"}\n");
      }
    }
    bool ok = true;
    // The input tensor can be reused as working memory, so it is refilled before every run (not timed).
    for (int i = 0; i < kWarmup; i++) { memcpy(in->data.int8, m.real + (i % kReal) * in->bytes, in->bytes); ok &= it.Invoke() == kTfLiteOk; }
    int n = 0; int64_t t0 = esp_timer_get_time();
    while (n < kMaxLat && (n < kMinIters || esp_timer_get_time() - t0 < kMinUs)) {
      memcpy(in->data.int8, m.real + (n % kReal) * in->bytes, in->bytes);
      int64_t a = esp_timer_get_time();
      TfLiteStatus s = it.Invoke();
      lat[n++] = static_cast<int32_t>(esp_timer_get_time() - a);
      ok &= s == kTfLiteOk;
      if (n % 64 == 0) vTaskDelay(1);
    }
    double secs = (esp_timer_get_time() - t0) / 1e6;
    printf("ME:{\"type\":\"run\",\"model\":\"%s\",\"repeat\":%d,\"ok\":%s,\"n\":%d,\"timed_seconds\":%.3f,\"warmup_iters\":%d,\"model_bytes\":%u,\"arena_used_bytes\":%u,\"arena_in\":\"%s\",\"latencies_us\":[",
           m.name, repeat + 1, ok ? "true" : "false", n, secs, kWarmup, unsigned(m.end - m.data), unsigned(it.arena_used_bytes()), where);
    for (int i = 0; i < n; i++) printf(i ? ",%ld" : "%ld", static_cast<long>(lat[i]));
    printf("]}\n");
  }
  heap_caps_free(arena);
}

extern "C" void app_main() {
  esp_chip_info_t chip; esp_chip_info(&chip);
  uint32_t flash = 0, hz = 0; esp_flash_get_size(nullptr, &flash);
  esp_clk_tree_src_get_freq_hz(SOC_MOD_CLK_CPU, ESP_CLK_TREE_SRC_FREQ_PRECISION_EXACT, &hz);
  vTaskDelay(pdMS_TO_TICKS(3000));
  printf("ME:{\"type\":\"boot\",\"chip\":\"ESP32\",\"chip_revision\":%d,\"cores\":%d,\"cpu_hz\":%lu,\"flash_bytes\":%lu,\"psram_bytes\":%u,\"free_internal_bytes\":%u,\"largest_internal_block\":%u,\"idf\":\"%s\",\"tflite_micro\":\"esp-tflite-micro 1.4.4\",\"firmware\":\"%s\"}\n",
         chip.revision, chip.cores, static_cast<unsigned long>(hz), static_cast<unsigned long>(flash), unsigned(esp_psram_get_size()),
         unsigned(heap_caps_get_free_size(MALLOC_CAP_INTERNAL)), unsigned(heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL)), esp_get_idf_version(), esp_app_get_description()->version);
  auto* lat = static_cast<int32_t*>(heap_caps_malloc(kMaxLat * sizeof(int32_t), MALLOC_CAP_SPIRAM));
  if (!lat) { printf("ME:{\"type\":\"error\",\"what\":\"no PSRAM\"}\n"); return; }
  static Resolver r;
  r.AddConv2D(); r.AddDepthwiseConv2D(); r.AddFullyConnected(); r.AddAveragePool2D(); r.AddSoftmax(); r.AddReshape(); r.AddAdd();
  for (int rep = 0; rep < kRepeats; rep++) for (const auto& m : kModels) run(m, r, rep, lat);
  printf("ME:{\"type\":\"done\"}\n");
}
