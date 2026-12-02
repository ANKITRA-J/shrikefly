#include "../include/shrikefly_protocol.h"
#include "../include/shrikefly_kernel.h"
#include <string.h>
#include <stdio.h>

static uint32_t prot_crc32(const uint8_t* d, size_t len) {
    return sf_crc32_hdlc(d, len);
}

// ---- COBS ----
static bool cobs_decode(const uint8_t* src, size_t src_len, uint8_t* dst, size_t* dst_len) {
    size_t out_i = 0;
    size_t i = 0;
    while (i < src_len) {
        uint8_t code = src[i++];
        if (code == 0) return false;
        uint8_t copy_len = code - 1;
        if (i + copy_len > src_len) return false;
        for (uint8_t k = 0; k < copy_len; k++) {
            if (src[i] == 0) return false;
            dst[out_i++] = src[i++];
        }
        if (code < 0xFF && i < src_len) {
            dst[out_i++] = 0;
        }
    }
    *dst_len = out_i;
    return true;
}

// ---- Streaming Frame encode (zero large stack buffers for 8 KB ESP32 task safety) ----
struct CobsWriter {
    uint8_t* out;
    size_t   cap;
    size_t   out_i;
    size_t   code_i;
    uint8_t  code;
    bool     ok;

    void begin(uint8_t* buf, size_t buf_cap) {
        out = buf;
        cap = buf_cap;
        out_i = 0;
        code_i = 0;
        code = 1;
        if (cap < 2u) { ok = false; return; }
        out[out_i++] = 0;
        ok = true;
    }

    void push(uint8_t b) {
        if (!ok) return;
        if (b == 0) {
            out[code_i] = code;
            if (out_i >= cap) { ok = false; return; }
            code_i = out_i++;
            out[code_i] = 0;
            code = 1;
        } else {
            if (out_i >= cap) { ok = false; return; }
            out[out_i++] = b;
            code++;
            if (code == 0xFF) {
                out[code_i] = code;
                if (out_i >= cap) { ok = false; return; }
                code_i = out_i++;
                out[code_i] = 0;
                code = 1;
            }
        }
    }

    void push_bytes(const uint8_t* src, size_t len) {
        for (size_t i = 0; i < len && ok; i++) {
            push(src[i]);
        }
    }

    size_t finish() {
        if (!ok || out_i >= cap) return 0;
        out[code_i] = code;
        out[out_i++] = 0x00;
        return out_i;
    }
};

size_t sf_encode_frame(
    uint8_t msg_type, uint32_t sequence,
    const uint8_t* payload, uint16_t payload_len,
    uint8_t* out_buf, size_t out_cap
) {
    if (payload_len > SF_MAX_PAYLOAD || !out_buf) return 0;
    if (payload_len > 0 && !payload) return 0;
    const size_t raw_len = 12u + (size_t)payload_len;
    if (out_cap < raw_len + raw_len / 254u + 2u) return 0;

    uint8_t hdr[8];
    hdr[0] = SF_PROTOCOL_VERSION;
    hdr[1] = msg_type;
    hdr[2] = (uint8_t)(payload_len & 0xFF);
    hdr[3] = (uint8_t)(payload_len >> 8);
    hdr[4] = (uint8_t)(sequence);
    hdr[5] = (uint8_t)(sequence >> 8);
    hdr[6] = (uint8_t)(sequence >> 16);
    hdr[7] = (uint8_t)(sequence >> 24);

    uint32_t crc_state = sf_crc32_hdlc_update(0xFFFFFFFFu, hdr, 8);
    if (payload && payload_len > 0) {
        crc_state = sf_crc32_hdlc_update(crc_state, payload, payload_len);
    }
    uint32_t crc = crc_state ^ 0xFFFFFFFFu;
    uint8_t crc_bytes[4] = {
        (uint8_t)(crc),
        (uint8_t)(crc >> 8),
        (uint8_t)(crc >> 16),
        (uint8_t)(crc >> 24),
    };

    CobsWriter cw;
    cw.begin(out_buf, out_cap);
    cw.push_bytes(hdr, 8);
    if (payload && payload_len > 0) {
        cw.push_bytes(payload, payload_len);
    }
    cw.push_bytes(crc_bytes, 4);
    return cw.finish();
}

// ---- Stream parser (in-place COBS decode avoids 4 KB stack allocation) ----
void sf_parser_init(SfStreamParser* p) {
    memset(p, 0, sizeof(*p));
}

bool sf_parser_feed_byte(SfStreamParser* p, uint8_t b, SfFrame* out) {
    if (b == 0x00) {
        bool result = false;
        if (!p->overflowed && p->len > 0) {
            size_t raw_len = 0;
            if (cobs_decode(p->buf, p->len, p->buf, &raw_len)) {
                const uint8_t* raw = p->buf;
                // 8-byte header + payload + 4 CRC
                if (raw_len >= 12 && raw_len <= SF_MAX_RAW_FRAME) {
                    uint16_t payload_len = (uint16_t)raw[2] | ((uint16_t)raw[3] << 8);
                    if (raw_len == (size_t)(8 + payload_len + 4)) {
                        uint32_t crc_stored = (uint32_t)raw[raw_len-4] |
                            ((uint32_t)raw[raw_len-3] << 8) |
                            ((uint32_t)raw[raw_len-2] << 16) |
                            ((uint32_t)raw[raw_len-1] << 24);
                        uint32_t crc_actual = prot_crc32(raw, raw_len - 4);
                        if (crc_stored == crc_actual && raw[0] == SF_PROTOCOL_VERSION) {
                            out->msg_type    = raw[1];
                            out->sequence    = (uint32_t)raw[4] | ((uint32_t)raw[5] << 8) |
                                               ((uint32_t)raw[6] << 16) | ((uint32_t)raw[7] << 24);
                            out->payload_len = payload_len;
                            if (payload_len <= SF_MAX_PAYLOAD) {
                                if (payload_len > 0) memcpy(out->payload, raw + 8, payload_len);
                                result = true;
                            }
                        }
                    }
                }
            }
            if (!result) p->error_count++;
        } else if (p->overflowed) {
            p->error_count++;
        }
        p->len = 0;
        p->overflowed = false;
        return result;
    }
    if (p->overflowed) return false;
    if (p->len >= SF_COBS_BUF_SIZE) {
        p->overflowed = true;
        p->len = 0;
        return false;
    }
    p->buf[p->len++] = b;
    return false;
}

// ---- Payload builders ----
size_t sf_build_hello_payload(uint32_t session, const SfModel* m, uint8_t profile, uint8_t backend, uint8_t* p) {
    // session(4) + n(4) + m(4) + dt_us(4) + clusters(2) + profile(1) + backend(1) + sha256(32) = 52
    p[0]=(uint8_t)session; p[1]=(uint8_t)(session>>8); p[2]=(uint8_t)(session>>16); p[3]=(uint8_t)(session>>24);
    p[4]=(uint8_t)m->n_neurons; p[5]=(uint8_t)(m->n_neurons>>8); p[6]=(uint8_t)(m->n_neurons>>16); p[7]=(uint8_t)(m->n_neurons>>24);
    p[8]=(uint8_t)m->n_edges; p[9]=(uint8_t)(m->n_edges>>8); p[10]=(uint8_t)(m->n_edges>>16); p[11]=(uint8_t)(m->n_edges>>24);
    p[12]=(uint8_t)m->timestep_us; p[13]=(uint8_t)(m->timestep_us>>8); p[14]=(uint8_t)(m->timestep_us>>16); p[15]=(uint8_t)(m->timestep_us>>24);
    p[16]=(uint8_t)m->cluster_count; p[17]=(uint8_t)(m->cluster_count>>8);
    p[18]=profile; p[19]=backend;
    memcpy(p+20, m->sha256, 32);
    return 52;
}

size_t sf_build_ack_payload(uint32_t session, uint32_t orig_seq, uint8_t status, uint32_t eff_tick, uint8_t* p) {
    // session(4) + orig_seq(4) + status(1) + eff_tick(4) = 13
    p[0]=(uint8_t)session; p[1]=(uint8_t)(session>>8); p[2]=(uint8_t)(session>>16); p[3]=(uint8_t)(session>>24);
    p[4]=(uint8_t)orig_seq; p[5]=(uint8_t)(orig_seq>>8); p[6]=(uint8_t)(orig_seq>>16); p[7]=(uint8_t)(orig_seq>>24);
    p[8]=status;
    p[9]=(uint8_t)eff_tick; p[10]=(uint8_t)(eff_tick>>8); p[11]=(uint8_t)(eff_tick>>16); p[12]=(uint8_t)(eff_tick>>24);
    return 13;
}

size_t sf_build_telemetry_payload(
    uint32_t session, const SfSimState* st, const SfModel* model,
    uint16_t flags, uint32_t latest_tick_us, uint32_t missed_dl,
    uint32_t dropped, uint8_t* p
) {
    uint8_t* b = p;
    // session(4) + tick(4) + window_ticks(2) + flags(2) + latest_tick_us(4) + missed(4) + dropped(4)
    // + escape(4) + motor_l(2) + motor_r(2) + heading(2) = 34 header
    b[0]=(uint8_t)session; b[1]=(uint8_t)(session>>8); b[2]=(uint8_t)(session>>16); b[3]=(uint8_t)(session>>24);
    b[4]=(uint8_t)st->tick; b[5]=(uint8_t)(st->tick>>8); b[6]=(uint8_t)(st->tick>>16); b[7]=(uint8_t)(st->tick>>24);
    b[8]=(uint8_t)st->window_ticks; b[9]=(uint8_t)(st->window_ticks>>8);
    b[10]=(uint8_t)flags; b[11]=(uint8_t)(flags>>8);
    b[12]=(uint8_t)latest_tick_us; b[13]=(uint8_t)(latest_tick_us>>8); b[14]=(uint8_t)(latest_tick_us>>16); b[15]=(uint8_t)(latest_tick_us>>24);
    b[16]=(uint8_t)missed_dl; b[17]=(uint8_t)(missed_dl>>8); b[18]=(uint8_t)(missed_dl>>16); b[19]=(uint8_t)(missed_dl>>24);
    b[20]=(uint8_t)dropped; b[21]=(uint8_t)(dropped>>8); b[22]=(uint8_t)(dropped>>16); b[23]=(uint8_t)(dropped>>24);
    b[24]=(uint8_t)st->escape_event_count; b[25]=(uint8_t)(st->escape_event_count>>8);
    b[26]=(uint8_t)(st->escape_event_count>>16); b[27]=(uint8_t)(st->escape_event_count>>24);

    // Decode motor & heading
    int16_t heading = SF_ABSENT_ANGLE_CDEG;
    int16_t ml = 0, mr = 0;
    if (model->cluster_meta) {
        sf_decode_outputs(st->cluster_counts, model->cluster_meta, model->cluster_count,
                         st->window_ticks, &heading, &ml, &mr);
    }
    b[28]=(uint8_t)(uint16_t)ml; b[29]=(uint8_t)((uint16_t)ml>>8);
    b[30]=(uint8_t)(uint16_t)mr; b[31]=(uint8_t)((uint16_t)mr>>8);
    b[32]=(uint8_t)(uint16_t)heading; b[33]=(uint8_t)((uint16_t)heading>>8);

    // Cluster counts (2 bytes each)
    for (uint16_t c = 0; c < model->cluster_count; c++) {
        b[34 + c*2] = (uint8_t)st->cluster_counts[c];
        b[35 + c*2] = (uint8_t)(st->cluster_counts[c] >> 8);
    }
    return 34 + (size_t)model->cluster_count * 2u;
}

size_t sf_build_trace_payload(uint32_t session, const SfSimState* st, const SfModel* model, uint8_t* p) {
    // session(4) + tick(4) + blen(2) + bitmap
    p[0]=(uint8_t)session; p[1]=(uint8_t)(session>>8); p[2]=(uint8_t)(session>>16); p[3]=(uint8_t)(session>>24);
    p[4]=(uint8_t)st->tick; p[5]=(uint8_t)(st->tick>>8); p[6]=(uint8_t)(st->tick>>16); p[7]=(uint8_t)(st->tick>>24);
    uint16_t blen = (uint16_t)st->bitmap_bytes;
    p[8]=(uint8_t)blen; p[9]=(uint8_t)(blen>>8);
    // Convert word bitmap to LSB-first byte bitmap
    for (uint32_t i = 0; i < model->n_neurons; i++) {
        uint32_t byte_i = i >> 3;
        uint32_t bit_i  = i & 7u;
        bool fired = (st->spikes_prev_words[i >> 5] & (1u << (i & 31u))) != 0u;
        if (fired) p[10 + byte_i] |= (1u << bit_i);
        else       p[10 + byte_i] &= ~(1u << bit_i);
    }
    return 10 + (size_t)blen;
}

size_t sf_build_metrics_payload(
    uint32_t session, uint32_t tick,
    uint32_t p50, uint32_t p95, uint32_t p99, uint32_t max_us,
    uint32_t active, uint32_t edges,
    uint32_t free_heap, uint32_t min_heap, uint16_t largest,
    uint16_t hwm_sim, uint16_t hwm_io,
    uint8_t backend, uint8_t profile, uint8_t* p
) {
    // 4+4+4+4+4+4+4+4+4+4+2+2+2+1+1+2 = 50 -> pad to 48 without last padding
    uint8_t* b = p;
    auto w32 = [&](uint32_t v) { *b++=(uint8_t)v; *b++=(uint8_t)(v>>8); *b++=(uint8_t)(v>>16); *b++=(uint8_t)(v>>24); };
    auto w16 = [&](uint16_t v) { *b++=(uint8_t)v; *b++=(uint8_t)(v>>8); };
    w32(session); w32(tick); w32(p50); w32(p95); w32(p99); w32(max_us);
    w32(active); w32(edges); w32(free_heap); w32(min_heap);
    w16(largest); w16(hwm_sim); w16(hwm_io);
    *b++=backend; *b++=profile; // Exact 48 bytes matching Python <IIIIIIIIIIHHHBB
    return (size_t)(b - p);
}

size_t sf_build_error_payload(uint32_t session, uint16_t err_code, const char* msg, uint8_t* p) {
    p[0]=(uint8_t)session; p[1]=(uint8_t)(session>>8); p[2]=(uint8_t)(session>>16); p[3]=(uint8_t)(session>>24);
    p[4]=(uint8_t)err_code; p[5]=(uint8_t)(err_code>>8);
    size_t mlen = msg ? strnlen(msg, SF_MAX_PAYLOAD - 6) : 0;
    if (mlen > 0) memcpy(p+6, msg, mlen);
    return 6 + mlen;
}
