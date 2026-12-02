#pragma once

#include "shrikefly_types.h"

#ifdef __cplusplus
extern "C" {
#endif

static constexpr size_t SF_COBS_BUF_SIZE = 4200;

struct SfFrame {
    uint8_t  msg_type;
    uint32_t sequence;
    uint16_t payload_len;
    uint8_t  payload[SF_MAX_PAYLOAD];
};

struct SfStreamParser {
    uint8_t  buf[SF_COBS_BUF_SIZE];
    size_t   len;
    bool     overflowed;
    uint32_t error_count;
};

void sf_parser_init(SfStreamParser* parser);
// Feeds one byte; returns true when a valid CRC-verified frame is decoded into out_frame.
bool sf_parser_feed_byte(SfStreamParser* parser, uint8_t b, SfFrame* out_frame);

// Encodes raw protocol v1 frame with COBS + trailing 0x00 into out_buf (size >= SF_COBS_BUF_SIZE).
// Returns total encoded byte length, or 0 on error.
size_t sf_encode_frame(
    uint8_t msg_type,
    uint32_t sequence,
    const uint8_t* payload,
    uint16_t payload_len,
    uint8_t* out_buf,
    size_t out_cap
);

size_t sf_build_hello_payload(
    uint32_t session,
    const SfModel* model,
    uint8_t profile_code,
    uint8_t backend_code,
    uint8_t* out_payload
);

size_t sf_build_ack_payload(
    uint32_t session,
    uint32_t orig_seq,
    uint8_t status,
    uint32_t effective_tick,
    uint8_t* out_payload
);

size_t sf_build_telemetry_payload(
    uint32_t session,
    const SfSimState* st,
    const SfModel* model,
    uint16_t flags,
    uint32_t latest_tick_us,
    uint32_t missed_deadlines,
    uint32_t dropped_frames,
    uint8_t* out_payload
);

size_t sf_build_trace_payload(
    uint32_t session,
    const SfSimState* st,
    const SfModel* model,
    uint8_t* out_payload
);

size_t sf_build_metrics_payload(
    uint32_t session,
    uint32_t tick,
    uint32_t p50_us,
    uint32_t p95_us,
    uint32_t p99_us,
    uint32_t max_us,
    uint32_t active_neurons,
    uint32_t edge_visits,
    uint32_t free_heap,
    uint32_t min_free_heap,
    uint16_t largest_block,
    uint16_t stack_hwm_sim,
    uint16_t stack_hwm_io,
    uint8_t backend_code,
    uint8_t profile_code,
    uint8_t* out_payload
);

size_t sf_build_error_payload(
    uint32_t session,
    uint16_t err_code,
    const char* msg,
    uint8_t* out_payload
);

#ifdef __cplusplus
}
#endif
