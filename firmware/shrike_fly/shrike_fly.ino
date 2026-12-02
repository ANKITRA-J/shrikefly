/*
 * ShrikeFly ESP32-S3 Main Sketch
 * Vicharak Shrike-Fi: ESP32-S3 @ 240 MHz (PSRAM disabled; FPGA unused in base build)
 *
 * Board settings in Arduino IDE / arduino-cli:
 *   Board:              esp32s3
 *   USB CDC On Boot:    Enabled
 *   Flash Size:         8 MB (64Mb)
 *   Partition Scheme:   default_8MB
 *   PSRAM:              Disabled
 */

#include <Arduino.h>
#include <LittleFS.h>
#include <esp_heap_caps.h>
#include <esp_timer.h>
#if __has_include(<HWCDC.h>)
#include <HWCDC.h>
#endif
#include "include/shrikefly_types.h"
#include "include/shrikefly_kernel.h"
#include "include/shrikefly_protocol.h"

#define PIN_MCU_LED 21
static const char* MODEL_PATH = "/model.sfly";

// ============================================================================
// GLOBAL STATE
// ============================================================================
static uint8_t*    g_model_buf = nullptr;
static size_t      g_model_len = 0;
static SfModel     g_model;
static SfSimState  g_sim;
static bool        g_model_ok  = false;
static char        g_boot_err[128] = "";

// Synchronization between Core 0 (I/O) and Core 1 (1 ms SNN engine)
static portMUX_TYPE            g_sensory_mux = portMUX_INITIALIZER_UNLOCKED;
static SfSensoryState          g_sensory = { SF_ABSENT_ANGLE_CDEG, 0, 0, SF_ABSENT_ANGLE_CDEG };
static uint32_t                g_last_sensory_ms = 0;
static volatile bool           g_sensory_seen = false;

static volatile uint16_t       g_flags        = 0;
static volatile bool           g_paused       = false;
static volatile bool           g_reset_req    = false;
static volatile bool           g_send_hello_on_reset = false;
static volatile uint32_t       g_reset_seq    = 0;
static volatile uint16_t       g_trace_interval = 0; // 0 = disabled
static volatile bool           g_trace_ready  = false;
static uint8_t                 g_trace_bitmap[SF_MAX_PAYLOAD];
static uint32_t                g_trace_tick   = 0;

// Protocol state
static volatile uint32_t g_session       = 0;
static uint32_t g_tx_seq                 = 0;
static volatile uint32_t g_missed_dl     = 0;
static uint32_t g_dropped_frames         = 0;

static SfStreamParser g_parser_uart;
static SfStreamParser g_parser_usb;
static uint8_t        g_tx_buf[SF_COBS_BUF_SIZE];
static uint8_t        g_payload_buf[SF_MAX_PAYLOAD];

#if SOC_USB_SERIAL_JTAG_SUPPORTED
#if defined(HWCDC_SERIAL_IS_DEFINED)
#define SF_USB_CDC HWCDCSerial
#else
static HWCDC g_hw_cdc;
#define SF_USB_CDC g_hw_cdc
#endif
#endif

static inline void transport_write(size_t flen) {
    if (flen == 0u) return;
    Serial0.write(g_tx_buf, flen);
#if SOC_USB_SERIAL_JTAG_SUPPORTED
    if (SF_USB_CDC.isPlugged()) {
        SF_USB_CDC.write(g_tx_buf, flen);
    }
#endif
}

static TaskHandle_t   g_snn_task_handle  = nullptr;
static TaskHandle_t   g_io_task_handle   = nullptr;

// Timing histogram (256-bucket, 10 us/bucket up to 2550 us)
static uint32_t          g_hist[256]    = {};
static volatile uint32_t g_hist_total   = 0;
static volatile uint32_t g_hist_max_us  = 0;
static volatile uint32_t g_latest_us    = 0;

static inline uint32_t read_u32le(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline uint16_t read_u16le(const uint8_t* p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

// ============================================================================
// LittleFS model loader (internal SRAM only, PSRAM disabled)
// ============================================================================
static bool load_model_from_fs() {
    if (!LittleFS.begin(false)) {
        snprintf(g_boot_err, sizeof(g_boot_err), "LittleFS mount failed");
        return false;
    }
    File f = LittleFS.open(MODEL_PATH, "r");
    if (!f) {
        snprintf(g_boot_err, sizeof(g_boot_err), "model %s not found in LittleFS", MODEL_PATH);
        return false;
    }
    g_model_len = f.size();
    if (g_model_len == 0u) {
        snprintf(g_boot_err, sizeof(g_boot_err), "model file empty");
        f.close();
        return false;
    }
    g_model_buf = (uint8_t*)heap_caps_malloc(g_model_len, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (!g_model_buf) {
        snprintf(g_boot_err, sizeof(g_boot_err), "internal SRAM alloc %u B failed", (unsigned)g_model_len);
        f.close();
        return false;
    }
    size_t nread = f.readBytes((char*)g_model_buf, g_model_len);
    f.close();
    LittleFS.end();
    if (nread != g_model_len) {
        snprintf(g_boot_err, sizeof(g_boot_err), "short read %u/%u", (unsigned)nread, (unsigned)g_model_len);
        return false;
    }
    if (!sf_load_sfly_from_buffer(g_model_buf, g_model_len, &g_model, g_boot_err, sizeof(g_boot_err))) {
        return false;
    }
    return true;
}

// ============================================================================
// Periodic 1 ms notification callback for deterministic tick pacing
// ============================================================================
static void IRAM_ATTR tick_timer_cb(void* /*arg*/) {
    if (g_snn_task_handle) {
        xTaskNotifyGive(g_snn_task_handle);
    }
}

// ============================================================================
// CORE 1 TASK - Deterministic SNN execution
// ============================================================================
static void snn_core1_task(void* /*pvParameters*/) {
    uint32_t dt_us = g_model_ok ? g_model.timestep_us : 1000u;

    esp_timer_create_args_t targs = {};
    targs.callback = &tick_timer_cb;
    targs.name     = "sf_tick";
    esp_timer_handle_t tick_timer = nullptr;
    esp_timer_create(&targs, &tick_timer);
    esp_timer_start_periodic(tick_timer, dt_us);

    uint64_t expected_next_us = (uint64_t)esp_timer_get_time() + dt_us;

    while (true) {
        // Wait for timer wakeups; avoid busy-wait so IDLE1/task watchdog stays healthy
        uint32_t missed_wakeups = ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(50));
        if (missed_wakeups == 0u) {
            continue;
        }
        if (missed_wakeups > 1u) {
            g_missed_dl += (missed_wakeups - 1u);
            g_flags |= SF_TFLAG_SLOW_TIME;
        } else {
            g_flags &= (uint16_t)~SF_TFLAG_SLOW_TIME;
        }

        if (g_reset_req) {
            if (g_model_ok) {
                sf_sim_reset(&g_sim, &g_model);
            }
            memset(g_hist, 0, sizeof(g_hist));
            g_hist_total = 0;
            g_hist_max_us = 0;
            g_latest_us = 0;
            g_missed_dl = 0;
            g_dropped_frames = 0;
            g_session = (uint32_t)esp_timer_get_time() ^ (g_session + 0x9E3779B9u);
            g_reset_req = false;
            g_send_hello_on_reset = true;
        }

        if (!g_model_ok) {
            g_flags |= SF_TFLAG_MODEL_ERROR;
            continue;
        }

        if (g_paused) {
            g_flags |= SF_TFLAG_PAUSED;
            continue;
        }
        g_flags &= (uint16_t)~SF_TFLAG_PAUSED;

        if (g_trace_interval > 0u) g_flags |= SF_TFLAG_TRACE_ACTIVE;
        else                       g_flags &= (uint16_t)~SF_TFLAG_TRACE_ACTIVE;

        if (g_sim.count_saturated) g_flags |= SF_TFLAG_COUNT_SATURATED;
        else                       g_flags &= (uint16_t)~SF_TFLAG_COUNT_SATURATED;

        uint64_t t0 = (uint64_t)esp_timer_get_time();

        SfSensoryState local_sensory;
        portENTER_CRITICAL(&g_sensory_mux);
        local_sensory = g_sensory;
        portEXIT_CRITICAL(&g_sensory_mux);

        sf_sim_step(&g_sim, &g_model, &local_sensory);

        uint16_t ti = g_trace_interval;
        if (ti > 0u && (g_sim.tick % ti) == 0u && !g_trace_ready && g_sim.bitmap_bytes <= (uint32_t)(SF_MAX_PAYLOAD - 10u)) {
            sf_pack_spike_bitmap(&g_sim, g_trace_bitmap);
            g_trace_tick = g_sim.tick;
            g_trace_ready = true;
        }

        uint32_t exec_us = (uint32_t)((uint64_t)esp_timer_get_time() - t0);
        g_latest_us = exec_us;
        if (exec_us > g_hist_max_us) g_hist_max_us = exec_us;
        uint32_t bucket = exec_us / 10u;
        if (bucket > 255u) bucket = 255u;
        g_hist[bucket]++;
        g_hist_total++;
        if (exec_us > dt_us) {
            g_missed_dl++;
            g_flags |= SF_TFLAG_SLOW_TIME;
        }
        (void)expected_next_us;
    }
}

// ============================================================================
// Telemetry & protocol emitters (Core 0 only)
// ============================================================================
static uint8_t current_profile_code() {
    if (!g_model_ok) return 0u;
    if (g_model.weight_bits == 8u && g_model.voltage_bits == 16u) return 1u;
    if (g_model.weight_bits == 4u && g_model.voltage_bits == 16u) return 2u;
    if (g_model.weight_bits == 8u && g_model.voltage_bits == 8u)  return 3u;
    if (g_model.weight_bits == 4u && g_model.voltage_bits == 8u)  return 4u;
    return 5u;
}

static void send_hello() {
    SfModel empty = {};
    const SfModel* m = g_model_ok ? &g_model : &empty;
    size_t plen = sf_build_hello_payload(g_session, m, current_profile_code(), 0u, g_payload_buf);
    size_t flen = sf_encode_frame(SF_MSG_HELLO, g_tx_seq++, g_payload_buf, (uint16_t)plen, g_tx_buf, sizeof(g_tx_buf));
    transport_write(flen);
}

static void send_error(uint16_t code, const char* msg) {
    size_t plen = sf_build_error_payload(g_session, code, msg, g_payload_buf);
    size_t flen = sf_encode_frame(SF_MSG_ERROR, g_tx_seq++, g_payload_buf, (uint16_t)plen, g_tx_buf, sizeof(g_tx_buf));
    transport_write(flen);
}

static void send_ack(uint32_t orig_seq, uint8_t status) {
    size_t plen = sf_build_ack_payload(g_session, orig_seq, status, g_sim.tick, g_payload_buf);
    size_t flen = sf_encode_frame(SF_MSG_ACK, g_tx_seq++, g_payload_buf, (uint16_t)plen, g_tx_buf, sizeof(g_tx_buf));
    transport_write(flen);
}

static void send_telemetry() {
    if (!g_model_ok) return;
    uint16_t flags = g_flags;
    if (g_sensory_seen && (millis() - g_last_sensory_ms > 250u)) {
        flags |= SF_TFLAG_STALE_CONTROL;
    }
    size_t plen = sf_build_telemetry_payload(
        g_session, &g_sim, &g_model, flags, g_latest_us,
        g_missed_dl, g_dropped_frames, g_payload_buf);
    if (plen > SF_MAX_PAYLOAD) { g_dropped_frames++; return; }
    size_t flen = sf_encode_frame(SF_MSG_TELEMETRY, g_tx_seq++, g_payload_buf, (uint16_t)plen, g_tx_buf, sizeof(g_tx_buf));
    if (flen > 0u) {
        transport_write(flen);
        sf_sim_clear_window_counts(&g_sim, &g_model);
    } else {
        g_dropped_frames++;
    }
}

static void send_trace_if_ready() {
    if (!g_trace_ready) return;
    uint32_t tick = g_trace_tick;
    uint16_t blen = (uint16_t)g_sim.bitmap_bytes;
    g_payload_buf[0] = (uint8_t)g_session;
    g_payload_buf[1] = (uint8_t)(g_session >> 8);
    g_payload_buf[2] = (uint8_t)(g_session >> 16);
    g_payload_buf[3] = (uint8_t)(g_session >> 24);
    g_payload_buf[4] = (uint8_t)tick;
    g_payload_buf[5] = (uint8_t)(tick >> 8);
    g_payload_buf[6] = (uint8_t)(tick >> 16);
    g_payload_buf[7] = (uint8_t)(tick >> 24);
    g_payload_buf[8] = (uint8_t)blen;
    g_payload_buf[9] = (uint8_t)(blen >> 8);
    memcpy(g_payload_buf + 10, g_trace_bitmap, blen);
    g_trace_ready = false;

    size_t flen = sf_encode_frame(SF_MSG_TRACE, g_tx_seq++, g_payload_buf, (uint16_t)(10u + blen), g_tx_buf, sizeof(g_tx_buf));
    transport_write(flen);
}

static void send_metrics() {
    uint32_t p50 = 0, p95 = 0, p99 = 0;
    uint32_t t = g_hist_total;
    if (t > 0u) {
        uint32_t acc = 0;
        for (int b = 0; b < 256; b++) {
            acc += g_hist[b];
            if (!p50 && acc * 2u >= t)         p50 = (uint32_t)b * 10u + 5u;
            if (!p95 && acc * 20u >= t * 19u)  p95 = (uint32_t)b * 10u + 5u;
            if (!p99 && acc * 100u >= t * 99u) p99 = (uint32_t)b * 10u + 5u;
        }
    }
    uint32_t free_h  = (uint32_t)heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    uint32_t min_h   = (uint32_t)heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL);
    uint16_t largest = (uint16_t)min(heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL), (size_t)65535);
    uint16_t hwm_sim = g_snn_task_handle ? (uint16_t)min((UBaseType_t)65535, uxTaskGetStackHighWaterMark(g_snn_task_handle)) : 0u;
    uint16_t hwm_io  = g_io_task_handle  ? (uint16_t)min((UBaseType_t)65535, uxTaskGetStackHighWaterMark(g_io_task_handle))  : 0u;

    size_t plen = sf_build_metrics_payload(
        g_session, g_sim.tick, p50, p95, p99, g_hist_max_us,
        g_sim.active_neurons_last, g_sim.edge_visits_last,
        free_h, min_h, largest, hwm_sim, hwm_io,
        0u, current_profile_code(), g_payload_buf);
    size_t flen = sf_encode_frame(SF_MSG_METRICS, g_tx_seq++, g_payload_buf, (uint16_t)plen, g_tx_buf, sizeof(g_tx_buf));
    transport_write(flen);
}

static void handle_control_frame(const SfFrame& frame) {
    if (frame.payload_len < 5u) { send_ack(frame.sequence, 2u); return; }
    uint32_t sess = read_u32le(frame.payload);
    if (sess != g_session) { send_ack(frame.sequence, 3u); return; }
    uint8_t opcode = frame.payload[4];
    switch (opcode) {
        case SF_CTRL_RESET:
            if (frame.payload_len != 5u) { send_ack(frame.sequence, 2u); return; }
            g_reset_seq = frame.sequence;
            g_reset_req = true;
            // ACK + new HELLO emitted after Core 1 executes reset boundary
            break;
        case SF_CTRL_PAUSE:
            if (frame.payload_len != 5u) { send_ack(frame.sequence, 2u); return; }
            g_paused = true;
            send_ack(frame.sequence, 0u);
            break;
        case SF_CTRL_RESUME:
            if (frame.payload_len != 5u) { send_ack(frame.sequence, 2u); return; }
            g_paused = false;
            send_ack(frame.sequence, 0u);
            break;
        case SF_CTRL_RESTORE_ALL:
            if (frame.payload_len != 5u) { send_ack(frame.sequence, 2u); return; }
            sf_sim_restore_all(&g_sim, &g_model);
            send_ack(frame.sequence, 0u);
            break;
        case SF_CTRL_ABLATE_GROUP:
        case SF_CTRL_RESTORE_GROUP: {
            if (frame.payload_len != 7u) { send_ack(frame.sequence, 2u); return; }
            uint16_t gid = read_u16le(frame.payload + 5);
            bool ok = (opcode == SF_CTRL_ABLATE_GROUP)
                ? sf_sim_ablate_group(&g_sim, &g_model, gid)
                : sf_sim_restore_group(&g_sim, &g_model, gid);
            send_ack(frame.sequence, ok ? 0u : 4u);
            break;
        }
        case SF_CTRL_ENABLE_TRACE: {
            if (frame.payload_len != 7u) { send_ack(frame.sequence, 2u); return; }
            uint16_t interval = read_u16le(frame.payload + 5);
            if (interval == 0u) { send_ack(frame.sequence, 2u); return; }
            g_trace_interval = interval;
            send_ack(frame.sequence, 0u);
            break;
        }
        case SF_CTRL_DISABLE_TRACE:
            if (frame.payload_len != 5u) { send_ack(frame.sequence, 2u); return; }
            g_trace_interval = 0u;
            g_trace_ready = false;
            send_ack(frame.sequence, 0u);
            break;
        default:
            send_ack(frame.sequence, 2u);
            break;
    }
}

static void handle_sensory_frame(const SfFrame& frame) {
    if (frame.payload_len != 16u) { send_ack(frame.sequence, 2u); return; }
    uint32_t sess = read_u32le(frame.payload);
    if (sess != g_session) { send_ack(frame.sequence, 3u); return; }

    int16_t  lm = (int16_t)read_u16le(frame.payload + 8);
    int16_t  av = (int16_t)read_u16le(frame.payload + 10);
    uint16_t lo = read_u16le(frame.payload + 12);
    int16_t  gl = (int16_t)read_u16le(frame.payload + 14);

    portENTER_CRITICAL(&g_sensory_mux);
    g_sensory.landmark_cdeg      = lm;
    g_sensory.angular_vel_cdeg_s = av;
    g_sensory.loom_u16           = lo;
    g_sensory.goal_cdeg          = gl;
    portEXIT_CRITICAL(&g_sensory_mux);

    g_last_sensory_ms = millis();
    g_sensory_seen = true;
    send_ack(frame.sequence, 0u);
}

// ============================================================================
// SETUP
// ============================================================================
void setup() {
    Serial0.setRxBufferSize(4096);
    Serial0.setTxBufferSize(4096);
    Serial0.begin(460800); // CH9102 USB-UART0 @ 460800 baud (reliable on macOS VCP)
#if SOC_USB_SERIAL_JTAG_SUPPORTED
    SF_USB_CDC.setRxBufferSize(2048);
    SF_USB_CDC.setTxBufferSize(2048);
    SF_USB_CDC.setTxTimeoutMs(0);
    SF_USB_CDC.begin(); // Also listen on Native USB-Serial/JTAG (GPIO 19/20)
#endif
    delay(250);

    pinMode(PIN_MCU_LED, OUTPUT);
    digitalWrite(PIN_MCU_LED, HIGH);
    g_io_task_handle = xTaskGetCurrentTaskHandle();

    g_model_ok = load_model_from_fs();
    if (g_model_ok) {
        g_model_ok = sf_sim_init(&g_sim, &g_model);
        if (!g_model_ok) {
            snprintf(g_boot_err, sizeof(g_boot_err), "SNN internal state alloc failed");
        }
    }
    if (!g_model_ok) {
        g_flags |= SF_TFLAG_MODEL_ERROR;
    }

    g_session = (uint32_t)esp_timer_get_time() | 1u;
    sf_parser_init(&g_parser_uart);
    sf_parser_init(&g_parser_usb);

    xTaskCreatePinnedToCore(
        snn_core1_task,
        "ShrikeFlyBrain",
        8192,
        nullptr,
        configMAX_PRIORITIES - 2,
        &g_snn_task_handle,
        1
    );

    send_hello();
    if (!g_model_ok && g_boot_err[0] != '\0') {
        send_error(1u, g_boot_err);
    }
    digitalWrite(PIN_MCU_LED, LOW);
}

// ============================================================================
// LOOP (Core 0) - Framed binary USB I/O & metrics
// ============================================================================
static uint32_t last_telem_ms   = 0;
static uint32_t last_metrics_ms = 0;

static SfFrame s_rx_frame;

static void poll_stream(Stream& port, SfStreamParser& parser) {
    while (port.available() > 0) {
        uint8_t b = (uint8_t)port.read();
        if (sf_parser_feed_byte(&parser, b, &s_rx_frame)) {
            switch (s_rx_frame.msg_type) {
                case SF_MSG_HELLO_REQ:
                    send_hello();
                    if (!g_model_ok && g_boot_err[0] != '\0') send_error(1u, g_boot_err);
                    break;
                case SF_MSG_SENSORY:
                    handle_sensory_frame(s_rx_frame);
                    break;
                case SF_MSG_CONTROL:
                    handle_control_frame(s_rx_frame);
                    break;
                default:
                    break;
            }
        }
    }
}

void loop() {
    poll_stream(Serial0, g_parser_uart);
#if SOC_USB_SERIAL_JTAG_SUPPORTED
    poll_stream(SF_USB_CDC, g_parser_usb);
#endif

    if (g_send_hello_on_reset) {
        g_send_hello_on_reset = false;
        send_ack(g_reset_seq, 0u);
        send_hello();
    }

    send_trace_if_ready();

    uint32_t now_ms = millis();
    uint32_t raw_period = (uint32_t)(g_model.timestep_us / 1000u) * 30u;
    uint32_t telem_period = g_model_ok ? (raw_period > 10u ? raw_period : 10u) : 250u;
    if (now_ms - last_telem_ms >= telem_period) {
        last_telem_ms = now_ms;
        send_telemetry();
        digitalWrite(PIN_MCU_LED, !digitalRead(PIN_MCU_LED));
    }

    if (now_ms - last_metrics_ms >= 5000u) {
        last_metrics_ms = now_ms;
        send_metrics();
    }
    vTaskDelay(1);
}
