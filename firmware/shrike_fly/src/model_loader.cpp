#include "../include/shrikefly_kernel.h"
#include "../include/shrikefly_protocol.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ---- CRC-32/ISO-HDLC (ITU-T V.42, polynomial 0xEDB88320) ----
static const uint32_t SF_CRC_TABLE[256] = {
    0x00000000u, 0x77073096u, 0xEE0E612Cu, 0x990951BAu, 0x076DC419u, 0x706AF48Fu, 0xE963A535u, 0x9E6495A3u,
    0x0EDB8832u, 0x79DCB8A4u, 0xE0D5E91Eu, 0x97D2D988u, 0x09B64C2Bu, 0x7EB17CBDu, 0xE7B82D07u, 0x90BF1D91u,
    0x1DB71064u, 0x6AB020F2u, 0xF3B97148u, 0x84BE41DEu, 0x1ADAD47Du, 0x6DDDE4EBu, 0xF4D4B551u, 0x83D385C7u,
    0x136C9856u, 0x646BA8C0u, 0xFD62F97Au, 0x8A65C9ECu, 0x14015C4Fu, 0x63066CD9u, 0xFA0F3D63u, 0x8D080DF5u,
    0x3B6E20C8u, 0x4C69105Eu, 0xD56041E4u, 0xA2677172u, 0x3C03E4D1u, 0x4B04D447u, 0xD20D85FDu, 0xA50AB56Bu,
    0x35B5A8FAu, 0x42B2986Cu, 0xDBBBC9D6u, 0xACBCF940u, 0x32D86CE3u, 0x45DF5C75u, 0xDCD60DCFu, 0xABD13D59u,
    0x26D930ACu, 0x51DE003Au, 0xC8D75180u, 0xBFD06116u, 0x21B4F4B5u, 0x56B3C423u, 0xCFBA9599u, 0xB8BDA50Fu,
    0x2802B89Eu, 0x5F058808u, 0xC60CD9B2u, 0xB10BE924u, 0x2F6F7C87u, 0x58684C11u, 0xC1611DABu, 0xB6662D3Du,
    0x76DC4190u, 0x01DB7106u, 0x98D220BCu, 0xEFD5102Au, 0x71B18589u, 0x06B6B51Fu, 0x9FBFE4A5u, 0xE8B8D433u,
    0x7807C9A2u, 0x0F00F934u, 0x9609A88Eu, 0xE10E9818u, 0x7F6A0DBBu, 0x086D3D2Du, 0x91646C97u, 0xE6635C01u,
    0x6B6B51F4u, 0x1C6C6162u, 0x856530D8u, 0xF262004Eu, 0x6C0695EDu, 0x1B01A57Bu, 0x8208F4C1u, 0xF50FC457u,
    0x65B0D9C6u, 0x12B7E950u, 0x8BBEB8EAu, 0xFCB9887Cu, 0x62DD1DDFu, 0x15DA2D49u, 0x8CD37CF3u, 0xFBD44C65u,
    0x4DB26158u, 0x3AB551CEu, 0xA3BC0074u, 0xD4BB30E2u, 0x4ADFA541u, 0x3DD895D7u, 0xA4D1C46Du, 0xD3D6F4FBu,
    0x4369E96Au, 0x346ED9FCu, 0xAD678846u, 0xDA60B8D0u, 0x44042D73u, 0x33031DE5u, 0xAA0A4C5Fu, 0xDD0D7CC9u,
    0x5005713Cu, 0x270241AAu, 0xBE0B1010u, 0xC90C2086u, 0x5768B525u, 0x206F85B3u, 0xB966D409u, 0xCE61E49Fu,
    0x5EDEF90Eu, 0x29D9C998u, 0xB0D09822u, 0xC7D7A8B4u, 0x59B33D17u, 0x2EB40D81u, 0xB7BD5C3Bu, 0xC0BA6CADu,
    0xEDB88320u, 0x9ABFB3B6u, 0x03B6E20Cu, 0x74B1D29Au, 0xEAD54739u, 0x9DD277AFu, 0x04DB2615u, 0x73DC1683u,
    0xE3630B12u, 0x94643B84u, 0x0D6D6A3Eu, 0x7A6A5AA8u, 0xE40ECF0Bu, 0x9309FF9Du, 0x0A00AE27u, 0x7D079EB1u,
    0xF00F9344u, 0x8708A3D2u, 0x1E01F268u, 0x6906C2FEu, 0xF762575Du, 0x806567CBu, 0x196C3671u, 0x6E6B06E7u,
    0xFED41B76u, 0x89D32BE0u, 0x10DA7A5Au, 0x67DD4ACCu, 0xF9B9DF6Fu, 0x8EBEEFF9u, 0x17B7BE43u, 0x60B08ED5u,
    0xD6D6A3E8u, 0xA1D1937Eu, 0x38D8C2C4u, 0x4FDFF252u, 0xD1BB67F1u, 0xA6BC5767u, 0x3FB506DDu, 0x48B2364Bu,
    0xD80D2BDAu, 0xAF0A1B4Cu, 0x36034AF6u, 0x41047A60u, 0xDF60EFC3u, 0xA867DF55u, 0x316E8EEFu, 0x4669BE79u,
    0xCB61B38Cu, 0xBC66831Au, 0x256FD2A0u, 0x5268E236u, 0xCC0C7795u, 0xBB0B4703u, 0x220216B9u, 0x5505262Fu,
    0xC5BA3BBEu, 0xB2BD0B28u, 0x2BB45A92u, 0x5CB36A04u, 0xC2D7FFA7u, 0xB5D0CF31u, 0x2CD99E8Bu, 0x5BDEAE1Du,
    0x9B64C2B0u, 0xEC63F226u, 0x756AA39Cu, 0x026D930Au, 0x9C0906A9u, 0xEB0E363Fu, 0x72076785u, 0x05005713u,
    0x95BF4A82u, 0xE2B87A14u, 0x7BB12BAEu, 0x0CB61B38u, 0x92D28E9Bu, 0xE5D5BE0Du, 0x7CDCEFB7u, 0x0BDBDF21u,
    0x86D3D2D4u, 0xF1D4E242u, 0x68DDB3F8u, 0x1FDA836Eu, 0x81BE16CDu, 0xF6B9265Bu, 0x6FB077E1u, 0x18B74777u,
    0x88085AE6u, 0xFF0F6A70u, 0x66063BCAu, 0x11010B5Cu, 0x8F659EFFu, 0xF862AE69u, 0x616BFFD3u, 0x166CCF45u,
    0xA00AE278u, 0xD70DD2EEu, 0x4E048354u, 0x3903B3C2u, 0xA7672661u, 0xD06016F7u, 0x4969474Du, 0x3E6E77DBu,
    0xAED16A4Au, 0xD9D65ADCu, 0x40DF0B66u, 0x37D83BF0u, 0xA9BCAE53u, 0xDEBB9EC5u, 0x47B2CF7Fu, 0x30B5FFE9u,
    0xBDBDF21Cu, 0xCABAC28Au, 0x53B39330u, 0x24B4A3A6u, 0xBAD03605u, 0xCDD70693u, 0x54DE5729u, 0x23D967BFu,
    0xB3667A2Eu, 0xC4614AB8u, 0x5D681B02u, 0x2A6F2B94u, 0xB40BBE37u, 0xC30C8EA1u, 0x5A05DF1Bu, 0x2D02EF8Du
};

uint32_t sf_crc32_hdlc_update(uint32_t crc_state, const uint8_t* data, size_t len) {
    uint32_t crc = crc_state;
    for (size_t i = 0; i < len; i++) {
        crc = SF_CRC_TABLE[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    }
    return crc;
}

uint32_t sf_crc32_hdlc(const uint8_t* data, size_t len) {
    return sf_crc32_hdlc_update(0xFFFFFFFFu, data, len) ^ 0xFFFFFFFFu;
}

// ---- Compact FIPS 180-4 SHA-256 (zero external deps) ----
static inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

static const uint32_t SF_SHA256_K[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
    0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
    0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
    0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
};

static void sha256_compress(uint32_t state[8], const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)block[4*i] << 24) | ((uint32_t)block[4*i+1] << 16) |
               ((uint32_t)block[4*i+2] << 8) | (uint32_t)block[4*i+3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i-15], 7) ^ rotr32(w[i-15], 18) ^ (w[i-15] >> 3);
        uint32_t s1 = rotr32(w[i-2], 17) ^ rotr32(w[i-2], 19) ^ (w[i-2] >> 10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    uint32_t a=state[0], b=state[1], c=state[2], d=state[3];
    uint32_t e=state[4], f=state[5], g=state[6], h=state[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + SF_SHA256_K[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;
        h = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }
    state[0]+=a; state[1]+=b; state[2]+=c; state[3]+=d;
    state[4]+=e; state[5]+=f; state[6]+=g; state[7]+=h;
}

void sf_sha256(const uint8_t* data, size_t len, uint8_t out_hash[32]) {
    uint32_t state[8] = {
        0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
        0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u
    };
    size_t full = (len / 64u) * 64u;
    for (size_t off = 0; off < full; off += 64u) {
        sha256_compress(state, data + off);
    }
    uint8_t tail[128];
    memset(tail, 0, sizeof(tail));
    size_t rem = len - full;
    if (rem > 0) memcpy(tail, data + full, rem);
    tail[rem] = 0x80u;
    size_t total_tail = (rem + 9u <= 64u) ? 64u : 128u;
    uint64_t bitlen = (uint64_t)len * 8ULL;
    for (int i = 0; i < 8; i++) {
        tail[total_tail - 1u - (size_t)i] = (uint8_t)(bitlen >> (i * 8));
    }
    sha256_compress(state, tail);
    if (total_tail == 128u) sha256_compress(state, tail + 64);
    for (int i = 0; i < 8; i++) {
        out_hash[4*i]   = (uint8_t)(state[i] >> 24);
        out_hash[4*i+1] = (uint8_t)(state[i] >> 16);
        out_hash[4*i+2] = (uint8_t)(state[i] >> 8);
        out_hash[4*i+3] = (uint8_t)(state[i]);
    }
}

// ---- .sfly loader ----
#define SF_SFLY_HDR_SIZE 32
#define SF_DIR_ENTRY_SIZE 16

static inline uint32_t read_u32le(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline uint16_t read_u16le(const uint8_t* p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

#define SFLY_ERR(msg) do { if (err_msg && err_cap > 0) { snprintf(err_msg, err_cap, "%s", (msg)); } return false; } while(0)

bool sf_load_sfly_from_buffer(const uint8_t* buf, size_t len, SfModel* out, char* err_msg, size_t err_cap) {
    if (!buf || !out) { SFLY_ERR("null argument"); }
    if (len < SF_SFLY_HDR_SIZE + 4u) { SFLY_ERR("file too small"); }

    uint32_t file_crc_stored = read_u32le(buf + len - 4);
    uint32_t file_crc_actual = sf_crc32_hdlc(buf, len - 4);
    if (file_crc_stored != file_crc_actual) { SFLY_ERR("file CRC mismatch"); }

    if (read_u32le(buf) != SF_SFLY_MAGIC)       { SFLY_ERR("bad magic"); }
    if (read_u16le(buf + 4) != SF_SFLY_VERSION) { SFLY_ERR("unsupported version"); }
    uint8_t w_bits    = buf[6];
    uint8_t v_bits    = buf[7];
    uint32_t n        = read_u32le(buf + 8);
    uint32_t m        = read_u32le(buf + 12);
    uint32_t dt_us    = read_u32le(buf + 16);
    uint32_t w_unit   = read_u32le(buf + 20);
    uint16_t c_count  = read_u16le(buf + 24);
    uint16_t p_count  = read_u16le(buf + 26);
    uint32_t s_count  = read_u32le(buf + 28);

    if (w_bits != 8 && w_bits != 4 && w_bits != 2) { SFLY_ERR("bad weight_bits"); }
    if (v_bits != 16 && v_bits != 8)               { SFLY_ERR("bad voltage_bits"); }
    if (n == 0 || n > 65536u)                      { SFLY_ERR("n_neurons out of range"); }
    if (dt_us == 0u || w_unit == 0u)               { SFLY_ERR("zero dt_us or weight_unit"); }
    if (c_count == 0u || c_count > 256u)           { SFLY_ERR("cluster_count out of range"); }
    if (p_count == 0u || p_count > 256u)           { SFLY_ERR("param_class_count out of range"); }
    if (s_count > 64u)                             { SFLY_ERR("too many sections"); }

    size_t dir_end = SF_SFLY_HDR_SIZE + (size_t)s_count * SF_DIR_ENTRY_SIZE;
    if (dir_end + 4u > len) { SFLY_ERR("directory overflows file"); }

    const uint8_t* row_ptr_data   = nullptr; size_t row_ptr_len   = 0;
    const uint8_t* col_idx_data   = nullptr; size_t col_idx_len   = 0;
    const uint8_t* weights_data   = nullptr; size_t weights_len   = 0;
    const uint8_t* cids_data      = nullptr; size_t cids_len      = 0;
    const uint8_t* pcids_data     = nullptr; size_t pcids_len     = 0;
    const uint8_t* prec_data      = nullptr; size_t prec_len      = 0;
    const uint8_t* sids_data      = nullptr; size_t sids_len      = 0;
    const uint8_t* stab_data      = nullptr; size_t stab_len      = 0;
    const uint8_t* gmask_data     = nullptr; size_t gmask_len     = 0;
    const uint8_t* cmeta_data     = nullptr; size_t cmeta_len     = 0;

    uint32_t seen_mask = 0;
    for (uint32_t si = 0; si < s_count; si++) {
        const uint8_t* de = buf + SF_SFLY_HDR_SIZE + si * SF_DIR_ENTRY_SIZE;
        uint16_t sec_type = read_u16le(de);
        uint16_t reserved = read_u16le(de + 2);
        uint32_t offset   = read_u32le(de + 4);
        uint32_t slen     = read_u32le(de + 8);
        uint32_t sec_crc  = read_u32le(de + 12);
        if (reserved != 0u) { SFLY_ERR("non-zero directory reserved"); }
        if ((offset & 3u) != 0u) { SFLY_ERR("section offset not 4-byte aligned"); }
        if ((size_t)offset < dir_end || (size_t)offset > len - 4u || (size_t)slen > (len - 4u) - (size_t)offset) {
            SFLY_ERR("section out of bounds");
        }
        if (sf_crc32_hdlc(buf + offset, slen) != sec_crc) { SFLY_ERR("section CRC mismatch"); }
        if (sec_type >= 1u && sec_type <= 31u) {
            uint32_t bit = 1u << sec_type;
            if (seen_mask & bit) { SFLY_ERR("duplicate section type"); }
            seen_mask |= bit;
        }
        const uint8_t* p = buf + offset;
        switch (sec_type) {
            case SF_SEC_ROW_PTR:         row_ptr_data = p; row_ptr_len = slen; break;
            case SF_SEC_COL_IDX:         col_idx_data = p; col_idx_len = slen; break;
            case SF_SEC_WEIGHTS:         weights_data = p; weights_len = slen; break;
            case SF_SEC_CLUSTER_IDS:     cids_data = p;    cids_len = slen;    break;
            case SF_SEC_PARAM_CLASS_IDS: pcids_data = p;   pcids_len = slen;   break;
            case SF_SEC_PARAM_RECORDS:   prec_data = p;    prec_len = slen;    break;
            case SF_SEC_SENSORY_IDS:     sids_data = p;    sids_len = slen;    break;
            case SF_SEC_SENSORY_TABLE:   stab_data = p;    stab_len = slen;    break;
            case SF_SEC_GROUP_MASKS:     gmask_data = p;   gmask_len = slen;   break;
            case SF_SEC_CLUSTER_META:    cmeta_data = p;   cmeta_len = slen;   break;
            default: break;
        }
    }
    if (!row_ptr_data || !col_idx_data || !weights_data || !cids_data ||
        !pcids_data || !prec_data || !sids_data || !stab_data) {
        SFLY_ERR("missing mandatory section");
    }

    size_t w_bytes = (((size_t)m * (size_t)w_bits) + 7u) / 8u;
    if (row_ptr_len != 4u * ((size_t)n + 1u) || col_idx_len != 2u * (size_t)m || weights_len != w_bytes ||
        cids_len != (size_t)n || pcids_len != (size_t)n || prec_len != (size_t)p_count * 8u || sids_len != (size_t)n) {
        SFLY_ERR("section length mismatch");
    }
    if (stab_len < 2u) { SFLY_ERR("sensory table truncated"); }
    uint16_t s_tbl_count = read_u16le(stab_data);
    if (stab_len != 2u + (size_t)s_tbl_count * 8u || s_tbl_count > 255u) {
        SFLY_ERR("sensory table invalid");
    }

    // Validate CSR endpoints, monotonic row_ptr, strictly increasing col_idx per row
    const uint32_t* rp = (const uint32_t*)row_ptr_data;
    const uint16_t* ci = (const uint16_t*)col_idx_data;
    if (rp[0] != 0u || rp[n] != m) { SFLY_ERR("CSR endpoints invalid"); }
    for (uint32_t u = 0; u < n; u++) {
        uint32_t rs = rp[u];
        uint32_t re = rp[u + 1u];
        if (re < rs || re > m) { SFLY_ERR("row_ptr not monotonic"); }
        for (uint32_t e = rs; e < re; e++) {
            if ((uint32_t)ci[e] >= n) { SFLY_ERR("col_idx out of bounds"); }
            if (e > rs && ci[e] <= ci[e - 1u]) { SFLY_ERR("col_idx not strictly increasing"); }
        }
    }

    // Validate per-neuron IDs & parameter bounds
    for (uint32_t i = 0; i < n; i++) {
        if ((uint16_t)cids_data[i] >= c_count)  { SFLY_ERR("cluster_id out of range"); }
        if ((uint16_t)pcids_data[i] >= p_count) { SFLY_ERR("param_class_id out of range"); }
        if (sids_data[i] != 255u && (uint16_t)sids_data[i] >= s_tbl_count) {
            SFLY_ERR("sensory_id out of range");
        }
    }
    const SfParamRecord* precs = (const SfParamRecord*)prec_data;
    int32_t vmin = (v_bits == 8) ? -128 : -32768;
    int32_t vmax = (v_bits == 8) ?  127 :  32767;
    for (uint16_t p = 0; p < p_count; p++) {
        if (precs[p].alpha_q15 > 32768u || precs[p].threshold <= 0 ||
            precs[p].lower_bound >= precs[p].threshold ||
            (int32_t)precs[p].lower_bound < vmin || (int32_t)precs[p].threshold > vmax ||
            precs[p].reserved != 0u) {
            SFLY_ERR("invalid parameter record");
        }
    }

    memset(out, 0, sizeof(*out));
    out->weight_bits       = w_bits;
    out->voltage_bits      = v_bits;
    out->n_neurons         = n;
    out->n_edges           = m;
    out->timestep_us       = dt_us;
    out->weight_unit       = w_unit;
    out->cluster_count     = c_count;
    out->param_class_count = p_count;
    out->sensory_count     = s_tbl_count;
    sf_sha256(buf, len, out->sha256);

    out->row_ptr         = (uint32_t*)row_ptr_data;
    out->col_idx         = (uint16_t*)col_idx_data;
    out->weights_packed  = (uint8_t*)weights_data;
    out->cluster_ids     = (uint8_t*)cids_data;
    out->param_class_ids = (uint8_t*)pcids_data;
    out->param_records   = (SfParamRecord*)prec_data;
    out->sensory_ids     = (uint8_t*)sids_data;
    out->sensory_table   = (SfSensoryRecord*)(stab_data + 2);

    if (gmask_data) {
        if (gmask_len < 2u) { SFLY_ERR("group_masks truncated"); }
        uint16_t g_count = read_u16le(gmask_data);
        size_t bm = ((size_t)n + 7u) / 8u;
        size_t stride = 2u + bm;
        if (gmask_len != 2u + (size_t)g_count * stride) { SFLY_ERR("group_masks length mismatch"); }
        out->group_count  = g_count;
        out->group_stride = (uint32_t)stride;
        out->group_table  = gmask_data + 2;
    }
    if (cmeta_data) {
        if (cmeta_len != (size_t)c_count * 8u) { SFLY_ERR("cluster_meta length mismatch"); }
        out->cluster_meta = (SfClusterMeta*)cmeta_data;
    }
    return true;
}

void sf_free_model(SfModel* model) {
    // Zero-copy load: nothing to free, model points into the caller's buffer.
    memset(model, 0, sizeof(*model));
}
