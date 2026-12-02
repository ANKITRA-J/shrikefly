#include "../include/shrikefly_kernel.h"

static const uint16_t SF_COS_Q12_LUT[91] = {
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

static inline int32_t sf_wrap_angle_cdeg(int32_t angle_cdeg) {
    int32_t x = (angle_cdeg + 18000) % 36000;
    if (x < 0) x += 36000;
    return x - 18000;
}

static int32_t sf_angular_driver_q12(int16_t target_cdeg, int16_t preferred_cdeg, bool wide) {
    if (target_cdeg == SF_ABSENT_ANGLE_CDEG) {
        return 0;
    }
    int32_t diff = sf_wrap_angle_cdeg((int32_t)target_cdeg - (int32_t)preferred_cdeg);
    int32_t abs_d = diff >= 0 ? diff : -diff;
    int32_t deg_idx = 0;
    if (wide) {
        if (abs_d >= 9000) return 0;
        deg_idx = (int32_t)sf_round_away_div(abs_d, 100);
    } else {
        if (abs_d >= 4500) return 0;
        deg_idx = (int32_t)sf_round_away_div(abs_d, 50);
    }
    if (deg_idx < 0) deg_idx = 0;
    if (deg_idx > 90) deg_idx = 90;
    return (int32_t)SF_COS_Q12_LUT[deg_idx];
}

int32_t sf_compute_driver(const SfSensoryRecord* rec, const SfSensoryState* input, bool* ok) {
    if (ok) *ok = true;
    if ((rec->flags & ~SF_VALID_FLAGS_MASK) != 0) {
        if (ok) *ok = false;
        return 0;
    }
    switch (rec->input_kind) {
        case SF_INPUT_TONIC:
            return 0;
        case SF_INPUT_LANDMARK:
            return sf_angular_driver_q12(
                input->landmark_cdeg,
                rec->preferred_angle_cdeg,
                (rec->flags & SF_FLAG_ANGULAR_WIDE) != 0
            );
        case SF_INPUT_ANGULAR_VEL: {
            int64_t scaled = sf_round_away_div((int64_t)input->angular_vel_cdeg_s * 4096LL, SF_VEL_FULL_SCALE);
            if (scaled > 4096) scaled = 4096;
            if (scaled < -4096) scaled = -4096;
            bool pos_cw  = (rec->flags & SF_FLAG_VEL_POSITIVE_CW) != 0;
            bool neg_ccw = (rec->flags & SF_FLAG_VEL_NEGATIVE_CCW) != 0;
            if (pos_cw && neg_ccw) {
                if (ok) *ok = false;
                return 0;
            }
            if (pos_cw)  return (scaled > 0) ? (int32_t)scaled : 0;
            if (neg_ccw) return (scaled < 0) ? (int32_t)(-scaled) : 0;
            return (int32_t)scaled;
        }
        case SF_INPUT_LOOMING:
            return (int32_t)sf_round_away_div((int64_t)input->loom_u16 * 4096LL, 65535);
        case SF_INPUT_GOAL:
            return sf_angular_driver_q12(
                input->goal_cdeg,
                rec->preferred_angle_cdeg,
                (rec->flags & SF_FLAG_ANGULAR_WIDE) != 0
            );
        default:
            if (ok) *ok = false;
            return 0;
    }
}

int32_t sf_compute_i_ext(const SfSensoryRecord* rec, const SfSensoryState* input, bool* ok) {
    int32_t driver = sf_compute_driver(rec, input, ok);
    return (int32_t)rec->bias + (int32_t)sf_round_away_div((int64_t)rec->gain * (int64_t)driver, 4096);
}
