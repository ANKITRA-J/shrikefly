#include "../include/shrikefly_kernel.h"

static const uint16_t SF_DEC_COS_Q12_LUT[91] = {
    4096, 4095, 4094, 4090, 4086, 4080, 4074, 4065, 4056, 4046,
    4034, 4021, 4006, 3991, 3974, 3956, 3937, 3917, 3896, 3873,
    3849, 3824, 3798, 3770, 3742, 3712, 3681, 3650, 3617, 3582,
    3547, 3511, 3474, 3435, 3396, 3355, 3314, 3271, 3228, 3183,
    3138, 3091, 3044, 2996, 2946, 2896, 2845, 2793, 2741, 2687,
    2633, 2578, 2522, 2465, 2408, 2349, 2290, 2231, 2171, 2110,
    2048, 1986, 1923, 1860, 1796, 1731, 1666, 1600, 1534, 1468,
    1401, 1334, 1266, 1198, 1129, 1060, 991,  921,  852,  782,
    711,  641,  570,  499,  428,  357,  286,  214,  143,  71,
    0
};

static const uint16_t SF_ATAN_Q100_CDEG_LUT[101] = {
    0,    57,   115,  172,  229,  286,  343,  400,  457,  514,
    571,  628,  684,  741,  797,  853,  909,  965,  1020, 1076,
    1131, 1186, 1241, 1295, 1350, 1404, 1457, 1511, 1564, 1617,
    1670, 1722, 1774, 1826, 1878, 1929, 1980, 2030, 2081, 2131,
    2180, 2229, 2278, 2327, 2375, 2423, 2470, 2517, 2564, 2610,
    2657, 2702, 2747, 2792, 2837, 2881, 2925, 2968, 3011, 3054,
    3096, 3138, 3180, 3221, 3262, 3302, 3342, 3382, 3422, 3461,
    3499, 3537, 3575, 3613, 3650, 3687, 3723, 3760, 3795, 3831,
    3866, 3901, 3935, 3969, 4003, 4036, 4070, 4102, 4135, 4167,
    4199, 4230, 4261, 4292, 4323, 4353, 4383, 4413, 4442, 4471,
    4500
};

static inline int32_t wrap_cdeg(int32_t angle_cdeg) {
    int32_t x = (angle_cdeg + 18000) % 36000;
    if (x < 0) x += 36000;
    return x - 18000;
}

int16_t sf_cos_q12_cdeg(int32_t angle_cdeg) {
    int32_t w = wrap_cdeg(angle_cdeg);
    int32_t a = w >= 0 ? w : -w;
    int32_t deg = (int32_t)sf_round_away_div(a, 100);
    if (deg <= 90) {
        return (int16_t)SF_DEC_COS_Q12_LUT[deg];
    }
    return (int16_t)(-static_cast<int32_t>(SF_DEC_COS_Q12_LUT[180 - deg]));
}

int16_t sf_sin_q12_cdeg(int32_t angle_cdeg) {
    return sf_cos_q12_cdeg(wrap_cdeg(angle_cdeg - 9000));
}

int16_t sf_atan2_cdeg(int64_t y, int64_t x) {
    if (x == 0 && y == 0) return 0;
    int64_t ax = x >= 0 ? x : -x;
    int64_t ay = y >= 0 ? y : -y;
    // Preserve >30-bit inputs safely without int32 divisor truncation
    while (ax > 10000000LL || ay > 10000000LL) {
        ax >>= 8;
        ay >>= 8;
    }
    if (ax == 0 && ay == 0) return 0;
    int32_t base = 0;
    if (ax >= ay) {
        int32_t idx = (int32_t)sf_round_away_div(ay * 100LL, (int32_t)ax);
        if (idx < 0) idx = 0;
        if (idx > 100) idx = 100;
        base = (int32_t)SF_ATAN_Q100_CDEG_LUT[idx];
    } else {
        int32_t idx = (int32_t)sf_round_away_div(ax * 100LL, (int32_t)ay);
        if (idx < 0) idx = 0;
        if (idx > 100) idx = 100;
        base = 9000 - (int32_t)SF_ATAN_Q100_CDEG_LUT[idx];
    }
    int32_t ang = 0;
    if (x >= 0 && y >= 0)      ang = base;
    else if (x < 0 && y >= 0)  ang = 18000 - base;
    else if (x < 0 && y < 0)   ang = -18000 + base;
    else                       ang = -base;
    return (int16_t)wrap_cdeg(ang);
}

static inline void sf_mul_u64_u128(uint64_t a, uint64_t b, uint64_t* out_hi, uint64_t* out_lo) {
    uint64_t a_lo = (uint32_t)a, a_hi = a >> 32;
    uint64_t b_lo = (uint32_t)b, b_hi = b >> 32;
    uint64_t p0 = a_lo * b_lo;
    uint64_t p1 = a_lo * b_hi;
    uint64_t p2 = a_hi * b_lo;
    uint64_t p3 = a_hi * b_hi;
    uint64_t mid = (p0 >> 32) + (uint32_t)p1 + (uint32_t)p2;
    *out_lo = (p0 & 0xFFFFFFFFULL) | (mid << 32);
    *out_hi = p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32);
}

static inline void sf_add_u128(uint64_t a_hi, uint64_t a_lo, uint64_t b_hi, uint64_t b_lo, uint64_t* s_hi, uint64_t* s_lo) {
    uint64_t lo = a_lo + b_lo;
    uint64_t carry = (lo < a_lo) ? 1ULL : 0ULL;
    *s_lo = lo;
    *s_hi = a_hi + b_hi + carry;
}

static inline bool sf_ge_u128(uint64_t a_hi, uint64_t a_lo, uint64_t b_hi, uint64_t b_lo) {
    return (a_hi > b_hi) || (a_hi == b_hi && a_lo >= b_lo);
}

void sf_decode_outputs(
    const uint16_t* cluster_counts,
    const SfClusterMeta* cluster_meta,
    uint16_t cluster_count,
    uint16_t window_ticks,
    int16_t* out_heading_cdeg,
    int16_t* out_motor_left,
    int16_t* out_motor_right
) {
    int64_t vx = 0;
    int64_t vy = 0;
    int64_t total_epg = 0;
    int64_t pfl_l = 0;
    int64_t pfl_r = 0;

    if (cluster_meta != nullptr) {
        for (uint16_t c = 0; c < cluster_count; c++) {
            uint16_t cnt = cluster_counts[c];
            uint8_t role = cluster_meta[c].role;
            if (role == SF_ROLE_EPG && cnt > 0) {
                vx += (int64_t)cnt * (int64_t)sf_cos_q12_cdeg(cluster_meta[c].preferred_angle_cdeg);
                vy += (int64_t)cnt * (int64_t)sf_sin_q12_cdeg(cluster_meta[c].preferred_angle_cdeg);
                total_epg += (int64_t)cnt;
            } else if (role == SF_ROLE_PFL_L) {
                pfl_l += (int64_t)cnt;
            } else if (role == SF_ROLE_PFL_R) {
                pfl_r += (int64_t)cnt;
            }
        }
    }

    int16_t heading = SF_ABSENT_ANGLE_CDEG;
    if (total_epg >= 4) {
        // Check (vx^2 + vy^2) * 10000 >= 25^2 * denom^2 <=> 16 * (vx^2 + vy^2) >= (total_epg * 4096)^2
        // Use portable 128-bit arithmetic (Xtensa 32-bit lacks __int128)
        uint64_t ax = (uint64_t)(vx >= 0 ? vx : -vx);
        uint64_t ay = (uint64_t)(vy >= 0 ? vy : -vy);
        uint64_t denom = (uint64_t)total_epg * 4096ULL;
        uint64_t vx2_hi, vx2_lo, vy2_hi, vy2_lo, sum_hi, sum_lo, den_hi, den_lo;
        sf_mul_u64_u128(ax * 4ULL, ax * 4ULL, &vx2_hi, &vx2_lo);
        sf_mul_u64_u128(ay * 4ULL, ay * 4ULL, &vy2_hi, &vy2_lo);
        sf_add_u128(vx2_hi, vx2_lo, vy2_hi, vy2_lo, &sum_hi, &sum_lo);
        sf_mul_u64_u128(denom, denom, &den_hi, &den_lo);
        if (sf_ge_u128(sum_hi, sum_lo, den_hi, den_lo)) {
            heading = sf_atan2_cdeg(vy, vx);
        }
    }

    int64_t scale = (window_ticks > 0) ? (int64_t)window_ticks : 1LL;
    int64_t ml = (pfl_l * 100LL) / scale;
    int64_t mr = (pfl_r * 100LL) / scale;
    if (ml > 32767) ml = 32767;
    if (mr > 32767) mr = 32767;

    *out_heading_cdeg = heading;
    *out_motor_left   = (int16_t)ml;
    *out_motor_right  = (int16_t)mr;
}
