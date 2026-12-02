#include "../shrike_fly/include/shrikefly_types.h"
#include "../shrike_fly/include/shrikefly_kernel.h"
#include "../shrike_fly/include/shrikefly_protocol.h"
#include <stdlib.h>
#include <string.h>

struct SfHostHandle {
    uint8_t*   raw_buf;
    size_t     raw_len;
    SfModel    model;
    SfSimState sim;
};

extern "C" {

void* sf_host_create(const uint8_t* sfly_bytes, size_t len, char* err_buf, size_t err_cap) {
    SfHostHandle* h = (SfHostHandle*)calloc(1, sizeof(SfHostHandle));
    if (!h) return nullptr;
    h->raw_buf = (uint8_t*)malloc(len);
    if (!h->raw_buf) {
        free(h);
        return nullptr;
    }
    memcpy(h->raw_buf, sfly_bytes, len);
    h->raw_len = len;
    if (!sf_load_sfly_from_buffer(h->raw_buf, h->raw_len, &h->model, err_buf, err_cap)) {
        free(h->raw_buf);
        free(h);
        return nullptr;
    }
    if (!sf_sim_init(&h->sim, &h->model)) {
        sf_free_model(&h->model);
        free(h->raw_buf);
        free(h);
        return nullptr;
    }
    return h;
}

void sf_host_destroy(void* ptr) {
    if (!ptr) return;
    SfHostHandle* h = (SfHostHandle*)ptr;
    sf_sim_free(&h->sim);
    sf_free_model(&h->model);
    free(h->raw_buf);
    free(h);
}

void sf_host_reset(void* ptr) {
    SfHostHandle* h = (SfHostHandle*)ptr;
    sf_sim_reset(&h->sim, &h->model);
}

bool sf_host_step(
    void* ptr,
    int16_t landmark_cdeg,
    int16_t angular_vel_cdeg_s,
    uint16_t loom_u16,
    int16_t goal_cdeg
) {
    SfHostHandle* h = (SfHostHandle*)ptr;
    SfSensoryState s = { landmark_cdeg, angular_vel_cdeg_s, loom_u16, goal_cdeg };
    return sf_sim_step(&h->sim, &h->model, &s);
}

void sf_host_seed_spike(void* ptr, uint32_t neuron_idx) {
    SfHostHandle* h = (SfHostHandle*)ptr;
    sf_sim_seed_spike(&h->sim, neuron_idx);
}

bool sf_host_ablate_group(void* ptr, uint16_t group_id) {
    SfHostHandle* h = (SfHostHandle*)ptr;
    return sf_sim_ablate_group(&h->sim, &h->model, group_id);
}

bool sf_host_restore_group(void* ptr, uint16_t group_id) {
    SfHostHandle* h = (SfHostHandle*)ptr;
    return sf_sim_restore_group(&h->sim, &h->model, group_id);
}

void sf_host_restore_all(void* ptr) {
    SfHostHandle* h = (SfHostHandle*)ptr;
    sf_sim_restore_all(&h->sim, &h->model);
}

void sf_host_clear_window_counts(void* ptr) {
    SfHostHandle* h = (SfHostHandle*)ptr;
    sf_sim_clear_window_counts(&h->sim, &h->model);
}

uint32_t sf_host_get_tick(void* ptr) {
    return ((SfHostHandle*)ptr)->sim.tick;
}

uint32_t sf_host_get_escape_count(void* ptr) {
    return ((SfHostHandle*)ptr)->sim.escape_event_count;
}

uint32_t sf_host_get_n_neurons(void* ptr) {
    return ((SfHostHandle*)ptr)->model.n_neurons;
}

uint16_t sf_host_get_cluster_count(void* ptr) {
    return ((SfHostHandle*)ptr)->model.cluster_count;
}

void sf_host_get_sha256(void* ptr, uint8_t out_hash[32]) {
    memcpy(out_hash, ((SfHostHandle*)ptr)->model.sha256, 32);
}

void sf_host_get_spikes(void* ptr, uint8_t* out_u8) {
    SfHostHandle* h = (SfHostHandle*)ptr;
    uint32_t n = h->model.n_neurons;
    for (uint32_t i = 0; i < n; i++) {
        out_u8[i] = (uint8_t)((h->sim.spikes_prev_words[i >> 5] >> (i & 31u)) & 1u);
    }
}

void sf_host_get_voltages_i32(void* ptr, int32_t* out_v) {
    SfHostHandle* h = (SfHostHandle*)ptr;
    uint32_t n = h->model.n_neurons;
    if (h->model.voltage_bits == 8) {
        for (uint32_t i = 0; i < n; i++) out_v[i] = (int32_t)h->sim.v_i8[i];
    } else {
        for (uint32_t i = 0; i < n; i++) out_v[i] = (int32_t)h->sim.v_i16[i];
    }
}

void sf_host_get_accum_i32(void* ptr, int32_t* out_a) {
    SfHostHandle* h = (SfHostHandle*)ptr;
    memcpy(out_a, h->sim.accum, h->model.n_neurons * sizeof(int32_t));
}

void sf_host_get_refractory_u8(void* ptr, uint8_t* out_r) {
    SfHostHandle* h = (SfHostHandle*)ptr;
    memcpy(out_r, h->sim.refractory, h->model.n_neurons * sizeof(uint8_t));
}

void sf_host_get_cluster_counts(void* ptr, uint16_t* out_c) {
    SfHostHandle* h = (SfHostHandle*)ptr;
    memcpy(out_c, h->sim.cluster_counts, h->model.cluster_count * sizeof(uint16_t));
}

void sf_host_decode_step(
    void* ptr,
    int16_t* out_heading_cdeg,
    int16_t* out_ml,
    int16_t* out_mr
) {
    SfHostHandle* h = (SfHostHandle*)ptr;
    sf_decode_outputs(
        h->sim.cluster_counts,
        h->model.cluster_meta,
        h->model.cluster_count,
        h->sim.window_ticks,
        out_heading_cdeg,
        out_ml,
        out_mr
    );
}

size_t sf_host_build_metrics(
    uint32_t session, uint32_t tick,
    uint32_t p50, uint32_t p95, uint32_t p99, uint32_t max_us,
    uint32_t active, uint32_t edges,
    uint32_t free_heap, uint32_t min_heap, uint16_t largest,
    uint16_t hwm_sim, uint16_t hwm_io,
    uint8_t backend, uint8_t profile,
    uint8_t* out_buf
) {
    return sf_build_metrics_payload(
        session, tick, p50, p95, p99, max_us, active, edges,
        free_heap, min_heap, largest, hwm_sim, hwm_io, backend, profile, out_buf
    );
}

size_t sf_host_encode_frame(
    uint8_t msg_type, uint32_t seq, const uint8_t* payload, uint16_t plen,
    uint8_t* out_buf, size_t out_cap
) {
    return sf_encode_frame(msg_type, seq, payload, plen, out_buf, out_cap);
}

bool sf_host_decode_stream(
    const uint8_t* bytes, size_t nbytes,
    uint8_t* out_msg_type, uint32_t* out_seq, uint16_t* out_plen, uint8_t* out_payload
) {
    SfStreamParser p;
    sf_parser_init(&p);
    SfFrame f;
    for (size_t i = 0; i < nbytes; i++) {
        if (sf_parser_feed_byte(&p, bytes[i], &f)) {
            *out_msg_type = f.msg_type;
            *out_seq = f.sequence;
            *out_plen = f.payload_len;
            if (f.payload_len > 0) memcpy(out_payload, f.payload, f.payload_len);
            return true;
        }
    }
    return false;
}

} // extern "C"
