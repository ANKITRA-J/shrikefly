#pragma once

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

static constexpr uint8_t  SF_PROTOCOL_VERSION   = 1;
static constexpr uint16_t SF_MAX_RAW_FRAME      = 4096;
static constexpr uint16_t SF_MAX_PAYLOAD        = 4084;
static constexpr int16_t  SF_ABSENT_ANGLE_CDEG  = -32768;
static constexpr int32_t  SF_VEL_FULL_SCALE     = 36000;

static constexpr uint32_t SF_SFLY_MAGIC         = 0x594C4653u; // "SFLY" little-endian
static constexpr uint16_t SF_SFLY_VERSION       = 1;

// Model section types
enum SfSectionType : uint16_t {
    SF_SEC_ROW_PTR         = 1,
    SF_SEC_COL_IDX         = 2,
    SF_SEC_WEIGHTS         = 3,
    SF_SEC_CLUSTER_IDS     = 4,
    SF_SEC_PARAM_CLASS_IDS = 5,
    SF_SEC_PARAM_RECORDS   = 6,
    SF_SEC_SENSORY_IDS     = 7,
    SF_SEC_SENSORY_TABLE   = 8,
    SF_SEC_GROUP_MASKS     = 9,
    SF_SEC_CLUSTER_META    = 10,
};

// Sensory input kinds
enum SfInputKind : uint8_t {
    SF_INPUT_TONIC       = 0,
    SF_INPUT_LANDMARK    = 1,
    SF_INPUT_ANGULAR_VEL = 2,
    SF_INPUT_LOOMING     = 3,
    SF_INPUT_GOAL        = 4,
};

// Sensory flags
static constexpr uint8_t SF_FLAG_VEL_POSITIVE_CW  = 0x01;
static constexpr uint8_t SF_FLAG_VEL_NEGATIVE_CCW = 0x02;
static constexpr uint8_t SF_FLAG_ANGULAR_WIDE     = 0x04;
static constexpr uint8_t SF_VALID_FLAGS_MASK      = 0x07;

// Cluster readout roles
enum SfClusterRole : uint8_t {
    SF_ROLE_OTHER  = 0,
    SF_ROLE_EPG    = 1,
    SF_ROLE_PEN    = 2,
    SF_ROLE_DELTA7 = 3,
    SF_ROLE_PFL_L  = 4,
    SF_ROLE_PFL_R  = 5,
    SF_ROLE_LPLC2  = 6,
    SF_ROLE_GF     = 7,
};

// Protocol message IDs
enum SfMsgType : uint8_t {
    SF_MSG_HELLO_REQ = 0x01,
    SF_MSG_HELLO     = 0x02,
    SF_MSG_SENSORY   = 0x10,
    SF_MSG_CONTROL   = 0x11,
    SF_MSG_ACK       = 0x12,
    SF_MSG_TELEMETRY = 0x20,
    SF_MSG_TRACE     = 0x21,
    SF_MSG_METRICS   = 0x22,
    SF_MSG_ERROR     = 0x7F,
};

// Control opcodes
enum SfControlOpcode : uint8_t {
    SF_CTRL_RESET         = 0,
    SF_CTRL_PAUSE         = 1,
    SF_CTRL_RESUME        = 2,
    SF_CTRL_ABLATE_GROUP  = 3,
    SF_CTRL_RESTORE_GROUP = 4,
    SF_CTRL_ENABLE_TRACE  = 5,
    SF_CTRL_DISABLE_TRACE = 6,
    SF_CTRL_RESTORE_ALL   = 7,
};

// Telemetry flags
static constexpr uint16_t SF_TFLAG_PAUSED            = (1u << 0);
static constexpr uint16_t SF_TFLAG_SLOW_TIME         = (1u << 1);
static constexpr uint16_t SF_TFLAG_COUNT_SATURATED   = (1u << 2);
static constexpr uint16_t SF_TFLAG_STALE_CONTROL     = (1u << 3);
static constexpr uint16_t SF_TFLAG_TRACE_ACTIVE      = (1u << 4);
static constexpr uint16_t SF_TFLAG_MODEL_ERROR       = (1u << 5);
static constexpr uint16_t SF_TFLAG_SYNTHETIC_FIXTURE = (1u << 6);
static constexpr uint16_t SF_TFLAG_FPGA_ACTIVE       = (1u << 7);

struct SfParamRecord {
    uint16_t alpha_q15;
    int16_t  threshold;
    int16_t  lower_bound;
    uint8_t  refractory_steps;
    uint8_t  reserved;
};

struct SfSensoryRecord {
    uint8_t input_kind;
    uint8_t flags;
    int16_t preferred_angle_cdeg;
    int16_t gain;
    int16_t bias;
};

struct SfClusterMeta {
    uint8_t  role;
    uint8_t  side;
    int16_t  preferred_angle_cdeg;
    uint32_t neuron_count;
};

struct SfSensoryState {
    int16_t  landmark_cdeg;
    int16_t  angular_vel_cdeg_s;
    uint16_t loom_u16;
    int16_t  goal_cdeg;
};

struct SfModel {
    uint8_t   weight_bits;
    uint8_t   voltage_bits;
    uint32_t  n_neurons;
    uint32_t  n_edges;
    uint32_t  timestep_us;
    uint32_t  weight_unit;
    uint16_t  cluster_count;
    uint16_t  param_class_count;
    uint16_t  sensory_count;
    uint16_t  group_count;
    uint8_t   sha256[32];

    uint32_t*        row_ptr;         // [N + 1]
    uint16_t*        col_idx;         // [M]
    uint8_t*         weights_packed;  // [ceil(M * weight_bits / 8)]
    uint8_t*         cluster_ids;     // [N]
    uint8_t*         param_class_ids; // [N]
    SfParamRecord*   param_records;   // [P]
    uint8_t*         sensory_ids;     // [N]
    SfSensoryRecord* sensory_table;   // [sensory_count]
    const uint8_t*   group_table;     // [group_count * group_stride]: LE u16 gid + ceil(N/8) bitmap
    uint32_t         group_stride;    // 2 + ceil(N / 8)
    SfClusterMeta*   cluster_meta;    // [cluster_count] or nullptr
};

struct SfSimState {
    uint32_t  n_neurons;
    uint32_t  tick;
    uint32_t  spike_words;        // (N + 31) / 32
    uint32_t  bitmap_bytes;       // (N + 7) / 8
    uint32_t  escape_event_count;
    uint32_t  active_neurons_last;
    uint32_t  edge_visits_last;
    uint16_t  window_ticks;
    uint8_t   count_saturated;

    int16_t*  v_i16;              // Used when voltage_bits == 16
    int8_t*   v_i8;               // Used when voltage_bits == 8
    int32_t*  accum;              // [N]
    uint8_t*  refractory;         // [N]
    uint32_t* spikes_prev_words;  // [spike_words]
    uint32_t* spikes_next_words;  // [spike_words]
    uint32_t* ablated_words;      // [spike_words]
    uint16_t* cluster_counts;     // [cluster_count]
    int32_t*  sensory_i_ext;      // [sensory_count] scratch
};

#ifdef __cplusplus
}
#endif
