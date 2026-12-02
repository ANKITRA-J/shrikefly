#include "../include/shrikefly_kernel.h"

int8_t sf_decode_weight(const SfModel* model, uint32_t edge_idx) {
    if (model->weight_bits == 8) {
        return reinterpret_cast<const int8_t*>(model->weights_packed)[edge_idx];
    }
    if (model->weight_bits == 4) {
        uint8_t byte_val = model->weights_packed[edge_idx >> 1];
        uint8_t nib = (edge_idx & 1u) ? ((byte_val >> 4) & 0x0Fu) : (byte_val & 0x0Fu);
        return (nib & 0x08u) ? static_cast<int8_t>(nib | 0xF0u) : static_cast<int8_t>(nib);
    }
    if (model->weight_bits == 2) {
        uint8_t byte_val = model->weights_packed[edge_idx >> 2];
        uint8_t shift = static_cast<uint8_t>((edge_idx & 3u) * 2u);
        uint8_t code = (byte_val >> shift) & 0x03u;
        if (code == 1u) return 1;
        if (code == 2u) return -1;
        return 0;
    }
    return 0;
}
