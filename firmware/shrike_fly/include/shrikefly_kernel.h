#pragma once

#include "shrikefly_types.h"

#ifdef __cplusplus
extern "C" {
#endif

// Deterministic round-to-nearest, ties away from zero
static inline int64_t sf_round_away_div(int64_t num, int32_t den) {
    if (num >= 0) {
        return (num + (int64_t)(den / 2)) / (int64_t)den;
    }
    return -(((-num) + (int64_t)(den / 2)) / (int64_t)den);
}

// Graph weight decoding (src/graph.cpp)
int8_t sf_decode_weight(const SfModel* model, uint32_t edge_idx);

// Sensory computation (src/sensory.cpp)
int32_t sf_compute_driver(const SfSensoryRecord* rec, const SfSensoryState* input, bool* ok);
int32_t sf_compute_i_ext(const SfSensoryRecord* rec, const SfSensoryState* input, bool* ok);

// Decoder computation (src/decoder.cpp)
int16_t sf_cos_q12_cdeg(int32_t angle_cdeg);
int16_t sf_sin_q12_cdeg(int32_t angle_cdeg);
int16_t sf_atan2_cdeg(int64_t y, int64_t x);
void sf_decode_outputs(
    const uint16_t* cluster_counts,
    const SfClusterMeta* cluster_meta,
    uint16_t cluster_count,
    uint16_t window_ticks,
    int16_t* out_heading_cdeg,
    int16_t* out_motor_left,
    int16_t* out_motor_right
);

// Kernel lifecycle & simulation step (src/lif_kernel.cpp)
bool sf_sim_init(SfSimState* st, const SfModel* model);
void sf_sim_free(SfSimState* st);
void sf_sim_reset(SfSimState* st, const SfModel* model);
bool sf_sim_ablate_group(SfSimState* st, const SfModel* model, uint16_t group_id);
bool sf_sim_restore_group(SfSimState* st, const SfModel* model, uint16_t group_id);
void sf_sim_restore_all(SfSimState* st, const SfModel* model);
void sf_sim_seed_spike(SfSimState* st, uint32_t neuron_idx);
void sf_sim_clear_window_counts(SfSimState* st, const SfModel* model);
bool sf_sim_step(SfSimState* st, const SfModel* model, const SfSensoryState* sensory);
void sf_pack_spike_bitmap(const SfSimState* st, uint8_t* out_bytes);

// Model loading & validation (src/model_loader.cpp)
uint32_t sf_crc32_hdlc_update(uint32_t crc_state, const uint8_t* data, size_t len);
uint32_t sf_crc32_hdlc(const uint8_t* data, size_t len);
void sf_sha256(const uint8_t* data, size_t len, uint8_t out_hash[32]);
bool sf_load_sfly_from_buffer(const uint8_t* buf, size_t len, SfModel* out_model, char* err_msg, size_t err_cap);
void sf_free_model(SfModel* model);

#ifdef __cplusplus
}
#endif
