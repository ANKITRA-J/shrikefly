#if !defined(__clang__) && defined(__GNUC__)
#pragma GCC optimize("O3")
#endif

#include "../include/shrikefly_kernel.h"
#include <stdlib.h>
#include <string.h>

#if !defined(SHRIKEFLY_HOST_BUILD)
#include <esp_heap_caps.h>
static inline void* sf_alloc_internal(size_t bytes) {
    return heap_caps_malloc(bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
}
static inline void sf_free_internal(void* ptr) {
    heap_caps_free(ptr);
}
#else
static inline void* sf_alloc_internal(size_t bytes) {
    return malloc(bytes);
}
static inline void sf_free_internal(void* ptr) {
    free(ptr);
}
#endif

static inline void set_bit(uint32_t* words, uint32_t idx) {
    words[idx >> 5] |= (1u << (idx & 31u));
}

static inline void clear_bit(uint32_t* words, uint32_t idx) {
    words[idx >> 5] &= ~(1u << (idx & 31u));
}

static inline bool test_bit(const uint32_t* words, uint32_t idx) {
    return (words[idx >> 5] & (1u << (idx & 31u))) != 0u;
}

bool sf_sim_init(SfSimState* st, const SfModel* model) {
    memset(st, 0, sizeof(*st));
    uint32_t n = model->n_neurons;
    st->n_neurons    = n;
    st->spike_words  = (n + 31u) / 32u;
    st->bitmap_bytes = (n + 7u) / 8u;

    if (model->voltage_bits == 16) {
        st->v_i16 = static_cast<int16_t*>(sf_alloc_internal(n * sizeof(int16_t)));
        if (!st->v_i16) goto fail;
    } else if (model->voltage_bits == 8) {
        st->v_i8 = static_cast<int8_t*>(sf_alloc_internal(n * sizeof(int8_t)));
        if (!st->v_i8) goto fail;
    } else {
        goto fail;
    }

    st->accum             = static_cast<int32_t*>(sf_alloc_internal(n * sizeof(int32_t)));
    st->refractory        = static_cast<uint8_t*>(sf_alloc_internal(n * sizeof(uint8_t)));
    st->spikes_prev_words = static_cast<uint32_t*>(sf_alloc_internal(st->spike_words * sizeof(uint32_t)));
    st->spikes_next_words = static_cast<uint32_t*>(sf_alloc_internal(st->spike_words * sizeof(uint32_t)));
    st->ablated_words     = static_cast<uint32_t*>(sf_alloc_internal(st->spike_words * sizeof(uint32_t)));
    st->cluster_counts    = static_cast<uint16_t*>(sf_alloc_internal(model->cluster_count * sizeof(uint16_t)));
    if (model->sensory_count > 0) {
        st->sensory_i_ext = static_cast<int32_t*>(sf_alloc_internal(model->sensory_count * sizeof(int32_t)));
        if (!st->sensory_i_ext) goto fail;
    }

    if (!st->accum || !st->refractory || !st->spikes_prev_words ||
        !st->spikes_next_words || !st->ablated_words || !st->cluster_counts) {
        goto fail;
    }

    sf_sim_reset(st, model);
    return true;

fail:
    sf_sim_free(st);
    return false;
}

void sf_sim_free(SfSimState* st) {
    if (st->v_i16) sf_free_internal(st->v_i16);
    if (st->v_i8) sf_free_internal(st->v_i8);
    if (st->accum) sf_free_internal(st->accum);
    if (st->refractory) sf_free_internal(st->refractory);
    if (st->spikes_prev_words) sf_free_internal(st->spikes_prev_words);
    if (st->spikes_next_words) sf_free_internal(st->spikes_next_words);
    if (st->ablated_words) sf_free_internal(st->ablated_words);
    if (st->cluster_counts) sf_free_internal(st->cluster_counts);
    if (st->sensory_i_ext) sf_free_internal(st->sensory_i_ext);
    memset(st, 0, sizeof(*st));
}

void sf_sim_reset(SfSimState* st, const SfModel* model) {
    uint32_t n = model->n_neurons;
    st->tick = 0;
    st->escape_event_count = 0;
    st->active_neurons_last = 0;
    st->edge_visits_last = 0;
    st->window_ticks = 0;
    st->count_saturated = 0;
    if (st->v_i16) memset(st->v_i16, 0, n * sizeof(int16_t));
    if (st->v_i8)  memset(st->v_i8, 0, n * sizeof(int8_t));
    memset(st->accum, 0, n * sizeof(int32_t));
    memset(st->refractory, 0, n * sizeof(uint8_t));
    memset(st->spikes_prev_words, 0, st->spike_words * sizeof(uint32_t));
    memset(st->spikes_next_words, 0, st->spike_words * sizeof(uint32_t));
    memset(st->ablated_words, 0, st->spike_words * sizeof(uint32_t));
    memset(st->cluster_counts, 0, model->cluster_count * sizeof(uint16_t));
}

void sf_sim_clear_window_counts(SfSimState* st, const SfModel* model) {
    memset(st->cluster_counts, 0, model->cluster_count * sizeof(uint16_t));
    st->window_ticks = 0;
    st->count_saturated = 0;
}

static int32_t find_group_idx(const SfModel* model, uint16_t group_id) {
    if (!model->group_table || model->group_stride < 2u) return -1;
    for (uint16_t g = 0; g < model->group_count; g++) {
        const uint8_t* rec = model->group_table + ((size_t)g * model->group_stride);
        uint16_t gid = (uint16_t)rec[0] | ((uint16_t)rec[1] << 8);
        if (gid == group_id) return (int32_t)g;
    }
    return -1;
}

bool sf_sim_ablate_group(SfSimState* st, const SfModel* model, uint16_t group_id) {
    int32_t gidx = find_group_idx(model, group_id);
    if (gidx < 0) return false;
    const uint8_t* mask = model->group_table + ((size_t)gidx * model->group_stride) + 2u;
    for (uint32_t i = 0; i < model->n_neurons; i++) {
        if (mask[i >> 3] & (1u << (i & 7u))) {
            set_bit(st->ablated_words, i);
            clear_bit(st->spikes_prev_words, i);
            if (st->v_i16) st->v_i16[i] = 0;
            if (st->v_i8)  st->v_i8[i] = 0;
            st->refractory[i] = 0;
        }
    }
    return true;
}

bool sf_sim_restore_group(SfSimState* st, const SfModel* model, uint16_t group_id) {
    int32_t gidx = find_group_idx(model, group_id);
    if (gidx < 0) return false;
    const uint8_t* mask = model->group_table + ((size_t)gidx * model->group_stride) + 2u;
    for (uint32_t i = 0; i < model->n_neurons; i++) {
        if (mask[i >> 3] & (1u << (i & 7u))) {
            clear_bit(st->ablated_words, i);
            if (st->v_i16) st->v_i16[i] = 0;
            if (st->v_i8)  st->v_i8[i] = 0;
            st->refractory[i] = 0;
        }
    }
    return true;
}

void sf_sim_restore_all(SfSimState* st, const SfModel* model) {
    (void)model;
    memset(st->ablated_words, 0, st->spike_words * sizeof(uint32_t));
}

void sf_sim_seed_spike(SfSimState* st, uint32_t neuron_idx) {
    if (neuron_idx >= st->n_neurons) return;
    if (!test_bit(st->ablated_words, neuron_idx)) {
        set_bit(st->spikes_prev_words, neuron_idx);
    }
}

void sf_pack_spike_bitmap(const SfSimState* st, uint8_t* out_bytes) {
    memset(out_bytes, 0, st->bitmap_bytes);
    for (uint32_t i = 0; i < st->n_neurons; i++) {
        if (test_bit(st->spikes_prev_words, i)) {
            out_bytes[i >> 3] |= (uint8_t)(1u << (i & 7u));
        }
    }
}

static inline int32_t sf_round_away_32768_i32(int32_t num) {
    return (num >= 0) ? ((num + 16384) >> 15) : -(((-num) + 16384) >> 15);
}

static inline int64_t sf_round_away_32768_i64(int64_t num) {
    return (num >= 0) ? ((num + 16384LL) >> 15) : -(((-num) + 16384LL) >> 15);
}

template <int WB>
static inline int32_t sf_decode_weight_fast(const uint8_t* packed, uint32_t e) {
    if (WB == 8) {
        return static_cast<int32_t>(reinterpret_cast<const int8_t*>(packed)[e]);
    }
    if (WB == 4) {
        uint8_t byte_val = packed[e >> 1];
        uint8_t nib = (e & 1u) ? ((byte_val >> 4) & 0x0Fu) : (byte_val & 0x0Fu);
        return static_cast<int32_t>((nib & 0x08u) ? static_cast<int8_t>(nib | 0xF0u) : static_cast<int8_t>(nib));
    }
    uint8_t byte_val = packed[e >> 2];
    uint8_t shift = static_cast<uint8_t>((e & 3u) * 2u);
    uint8_t code = (byte_val >> shift) & 0x03u;
    return (code == 1u) ? 1 : ((code == 2u) ? -1 : 0);
}

template <int WB, bool AnyAblated>
static uint32_t propagate_spikes(SfSimState* st, const SfModel* model) {
    const uint32_t n = model->n_neurons;
    const uint32_t spike_words = st->spike_words;
    const uint32_t* prev_w = st->spikes_prev_words;
    const uint32_t* ablated_w = st->ablated_words;
    const uint32_t* row_ptr = model->row_ptr;
    const uint16_t* col_idx = model->col_idx;
    const uint8_t* packed = model->weights_packed;
    int32_t* accum = st->accum;

    uint32_t edge_visits = 0;
    for (uint32_t w_idx = 0; w_idx < spike_words; w_idx++) {
        uint32_t word = AnyAblated ? (prev_w[w_idx] & ~ablated_w[w_idx]) : prev_w[w_idx];
        while (word != 0u) {
            uint32_t bit = (uint32_t)__builtin_ctz(word);
            word &= (word - 1u);
            uint32_t u = (w_idx << 5) + bit;
            if (u >= n) break;
            uint32_t e_start = row_ptr[u];
            uint32_t e_end   = row_ptr[u + 1];
            edge_visits += (e_end - e_start);
            if (!AnyAblated) {
                for (uint32_t e = e_start; e < e_end; e++) {
                    accum[col_idx[e]] += sf_decode_weight_fast<WB>(packed, e);
                }
            } else {
                for (uint32_t e = e_start; e < e_end; e++) {
                    uint16_t dst = col_idx[e];
                    if (!test_bit(ablated_w, dst)) {
                        accum[dst] += sf_decode_weight_fast<WB>(packed, e);
                    }
                }
            }
        }
    }
    return edge_visits;
}

template <typename VType, bool AnyAblated>
static void update_neurons(
    SfSimState* st,
    const SfModel* model,
    VType* voltages,
    bool rest_stable,
    uint32_t* out_active_next,
    bool* out_gf_fired
) {
    const uint32_t n = model->n_neurons;
    const int64_t w_unit = (int64_t)model->weight_unit;
    const SfParamRecord* params = model->param_records;
    const uint8_t* p_ids = model->param_class_ids;
    const uint8_t* s_ids = model->sensory_ids;
    const uint8_t* c_ids = model->cluster_ids;
    const SfClusterMeta* c_meta = model->cluster_meta;
    const int32_t* accum = st->accum;
    const int32_t* s_i_ext = st->sensory_i_ext;
    uint8_t* refrac = st->refractory;
    const uint32_t* ablated_w = st->ablated_words;
    uint32_t* next_w = st->spikes_next_words;
    uint16_t* c_counts = st->cluster_counts;

    uint32_t active_next = 0;
    bool gf_fired = false;

    for (uint32_t i = 0; i < n; i++) {
        if (AnyAblated && ((ablated_w[i >> 5] & (1u << (i & 31u))) != 0u)) {
            voltages[i] = 0;
            refrac[i] = 0;
            continue;
        }
        uint8_t r = refrac[i];
        int32_t v_curr = (int32_t)voltages[i];
        int32_t acc = accum[i];
        uint8_t s_id = s_ids[i];

        // Zero-cost bit-exact skip when resting at v=0 with no input and non-spontaneous params
        if (((uint32_t)r | (uint32_t)v_curr | (uint32_t)acc) == 0u && s_id == 255u && rest_stable) {
            continue;
        }

        if (r > 0u) {
            voltages[i] = 0;
            refrac[i] = (uint8_t)(r - 1u);
            continue;
        }

        const SfParamRecord& p = params[p_ids[i]];
        int64_t leak = (p.alpha_q15 <= 32768u)
            ? (int64_t)sf_round_away_32768_i32(v_curr * (int32_t)p.alpha_q15)
            : sf_round_away_32768_i64((int64_t)v_curr * (int64_t)p.alpha_q15);
        int64_t syn = (acc == 0) ? 0LL : ((int64_t)acc * w_unit);
        int64_t i_ext = (s_id == 255u) ? 0LL : (int64_t)s_i_ext[s_id];
        int64_t candidate = leak + syn + i_ext;

        if (candidate >= (int64_t)p.threshold) {
            set_bit(next_w, i);
            active_next++;
            voltages[i] = 0;
            refrac[i] = p.refractory_steps;

            uint8_t cid = c_ids[i];
            if (c_counts[cid] < 65535u) {
                c_counts[cid]++;
            } else {
                st->count_saturated = 1;
            }
            if (c_meta && c_meta[cid].role == SF_ROLE_GF) {
                gf_fired = true;
            }
        } else {
            int64_t clamped = candidate;
            if (clamped < (int64_t)p.lower_bound) clamped = (int64_t)p.lower_bound;
            int64_t upper = (int64_t)p.threshold - 1LL;
            if (clamped > upper) clamped = upper;
            voltages[i] = (VType)clamped;
        }
    }

    *out_active_next = active_next;
    *out_gf_fired = gf_fired;
}

bool sf_sim_step(SfSimState* st, const SfModel* model, const SfSensoryState* sensory) {
    memset(st->accum, 0, model->n_neurons * sizeof(int32_t));

    // Precompute external currents per sensory table entry
    for (uint16_t s = 0; s < model->sensory_count; s++) {
        bool ok = true;
        st->sensory_i_ext[s] = sf_compute_i_ext(&model->sensory_table[s], sensory, &ok);
        if (!ok) return false;
    }

    bool any_ablated = false;
    for (uint32_t w_idx = 0; w_idx < st->spike_words; w_idx++) {
        if (st->ablated_words[w_idx] != 0u) {
            any_ablated = true;
            break;
        }
    }
    bool rest_stable = true;
    for (uint16_t pc = 0; pc < model->param_class_count; pc++) {
        if (model->param_records[pc].threshold <= 0 || model->param_records[pc].lower_bound > 0) {
            rest_stable = false;
            break;
        }
    }

    // 1. Word-level bit-scan of active spikes_prev -> accumulate synaptic weights
    uint32_t edge_visits = 0;
    if (model->weight_bits == 8) {
        edge_visits = any_ablated ? propagate_spikes<8, true>(st, model) : propagate_spikes<8, false>(st, model);
    } else if (model->weight_bits == 4) {
        edge_visits = any_ablated ? propagate_spikes<4, true>(st, model) : propagate_spikes<4, false>(st, model);
    } else {
        edge_visits = any_ablated ? propagate_spikes<2, true>(st, model) : propagate_spikes<2, false>(st, model);
    }

    // 2. LIF update over all neurons
    memset(st->spikes_next_words, 0, st->spike_words * sizeof(uint32_t));
    uint32_t active_next = 0;
    bool gf_fired_this_tick = false;
    if (model->voltage_bits == 8) {
        if (any_ablated) update_neurons<int8_t, true>(st, model, st->v_i8, rest_stable, &active_next, &gf_fired_this_tick);
        else             update_neurons<int8_t, false>(st, model, st->v_i8, rest_stable, &active_next, &gf_fired_this_tick);
    } else {
        if (any_ablated) update_neurons<int16_t, true>(st, model, st->v_i16, rest_stable, &active_next, &gf_fired_this_tick);
        else             update_neurons<int16_t, false>(st, model, st->v_i16, rest_stable, &active_next, &gf_fired_this_tick);
    }

    // 3. Commit spikes_next -> spikes_prev
    memcpy(st->spikes_prev_words, st->spikes_next_words, st->spike_words * sizeof(uint32_t));
    st->tick++;
    if (st->window_ticks < 65535u) {
        st->window_ticks++;
    }
    st->active_neurons_last = active_next;
    st->edge_visits_last    = edge_visits;
    if (gf_fired_this_tick) {
        st->escape_event_count++;
    }
    return true;
}
