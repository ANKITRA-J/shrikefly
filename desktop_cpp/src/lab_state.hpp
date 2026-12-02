#pragma once

#include <array>
#include <cstdint>
#include <deque>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "serial_transport.hpp"

namespace sf_app {

struct NeuronPoint {
    uint32_t id = 0;
    uint16_t cluster = 0;
    uint8_t role = 0;
    uint8_t side = 0;
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    std::string type;
};

struct TractEdge {
    uint32_t src = 0;
    uint32_t dst = 0;
    uint8_t role_src = 0;
    uint8_t role_dst = 0;
};

struct AblationGroupInfo {
    std::string name;
    uint16_t gid = 0;
    uint32_t neuron_count = 0;
    bool ablated = false;
};

struct PredatorState {
    bool active = false;
    float attack_angle_deg = 0.0f;  // egocentric offset relative to fly facing (0=front, -90=left, +90=right)
    float speed = 5.5f;
    float radius = 0.50f;
    float distance = 4.2f;
    float prev_theta = 0.0f;
    bool has_prev_theta = false;
    uint16_t loom_u16 = 0;
    float world_x = 0.0f;
    float world_z = 2.0f;
    float ttc_ms = 0.0f;

    // Per-trial measurement
    bool jump_seen_in_trial = false;
    uint32_t trial_start_tick = 0;
    uint32_t first_gf_tick = 0;
    float peak_lplc2 = 0.0f;
    float jump_margin_ms = 0.0f;
    int gf_events_at_start = 0;
};

struct TrialResult {
    int trial_num = 0;
    float attack_angle_deg = 0.0f;
    float speed = 0.0f;
    float peak_lplc2 = 0.0f;
    int gf_spikes = 0;
    float reaction_ms = -1.0f;
    float margin_ms = -1.0f;
    bool evaded = false;
    std::string note;
};

struct ReplayFrame {
    uint32_t tick = 0;
    int16_t lm_cdeg = 0;
    int16_t vel_cdeg_s = 0;
    uint16_t loom_u16 = 0;
    int16_t heading_cdeg = SF_ABSENT_ANGLE_CDEG;
    float heading_conf = 0.0f;
    int16_t motor_left = 0;
    int16_t motor_right = 0;
    uint32_t escape_count = 0;
    uint32_t escape_delta = 0;
    float latest_tick_us = 0.0f;
    float p99_tick_us = 0.0f;
    uint32_t missed = 0;
    uint32_t free_heap = 0;
    std::array<float, 37> cluster_rates{};
};

enum class LabMode {
    Hardware = 0,
    Replay = 1,
};

enum class AutoProtocol {
    None = 0,
    EscapeCheck = 1,
    CueStep = 2,
    DarknessHold = 3,
    GfLesionProof = 4,
};

enum class StrokeType {
    CxCompassMotor = 0,  // EPG + PEN + Delta7 + PFL (nav + motor paralysis)
    EscapeReflex = 1,    // LPLC2 + GF (loom blindness + takeoff failure)
    RingDisinhibit = 2,  // Delta7 + ER (ring regulation collapse)
    MassiveTotal = 3,    // All 7 compiled functional circuits
};

struct ScopeSample {
    float lplc2_l = 0.0f;
    float lplc2_r = 0.0f;
    float gf = 0.0f;
    float epg = 0.0f;
    float pen = 0.0f;
    float delta7 = 0.0f;
    float pfl_l = 0.0f;
    float pfl_r = 0.0f;
    float heading_err_deg = 0.0f;
    float loom = 0.0f;
};

class LabState {
public:
    static constexpr size_t HISTORY_CAP = 320;
    static constexpr size_t RASTER_COLS = 180;
    static constexpr size_t RASTER_BINS = 96;

    LabState() = default;
    ~LabState();

    bool load_assets(const std::string& project_root);
    bool connect_hardware(const std::string& preferred_port = "");
    void disconnect_hardware();

    bool load_replay_file(const std::string& path);
    std::vector<std::string> scan_replay_files() const;

    void start_recording();
    void stop_recording();

    void launch_predator(float angle_deg, float speed, float radius);
    void start_auto_protocol(AutoProtocol proto);

    void toggle_pause();
    void single_step_note();
    void reset_simulation();
    void clear_compass_bump();
    void toggle_ablation(size_t idx);
    void restore_all_ablations();
    void trigger_stroke(StrokeType st);
    void recover_stroke();
    void refresh_ablation_mask();
    void set_live_spike_trace(bool enabled);

    void update(float dt_s);

    // Loaded static connectome asset data
    std::string root_dir;
    std::string model_sha_hex;
    std::string data_provenance = "flywire_v783";
    std::string coord_provenance = "centered_flywire_voxel_nm";
    SfModel model{};
    std::vector<uint8_t> model_bytes;
    std::vector<NeuronPoint> neurons;
    std::vector<TractEdge> tract_edges;
    std::vector<float> cluster_sizes;
    std::vector<AblationGroupInfo> ablation_groups;

    // Live transport & mode
    LabMode mode = LabMode::Hardware;
    SerialTransport serial;
    TransportSnapshot net{};
    std::string ui_status = "Initializing...";
    bool paused = false;
    bool live_spike_trace_enabled = false;
    bool stale_or_fault = false;
    std::string fault_message;

    // Sensory sliders & arena toggles
    float sun_angle_deg = 0.0f;
    float angular_vel_deg_s = 0.0f;
    bool darkness = false;
    bool walk_enabled = true;
    bool auto_threat = false;
    float auto_threat_timer = 0.0f;
    bool random_attack_angle = false;
    float selected_attack_angle_deg = 0.0f;
    float predator_speed = 5.8f;
    float predator_radius = 0.50f;

    // 3D Brain view controls
    float brain_yaw_deg = 18.0f;
    float brain_pitch_deg = 12.0f;
    float brain_zoom = 1.0f;
    float brain_pan_x = 0.0f;
    float brain_pan_y = 0.0f;
    float brain_time_s = 0.0f;
    bool brain_auto_orbit = true;
    bool show_tracts = true;
    int circuit_filter = 0;  // 0=All, 1=Compass, 2=Escape, 3=Steering

    // Fly kinematics & stroke motor posture
    float fly_x = 0.0f;
    float fly_z = 0.0f;
    float fly_yaw_deg = 0.0f;
    float fly_roll_deg = 0.0f;
    float fly_pitch_deg = 0.0f;
    float fly_height_offset = 0.0f;
    float fly_leg_curl = 0.0f;
    float fly_tremor = 0.0f;
    float fly_wing_spasm_l = 0.0f;
    float fly_wing_spasm_r = 0.0f;
    float fly_jump_y = 0.0f;
    float jump_timer = 0.0f;
    float gait_phase = 0.0f;
    float wing_flare = 0.0f;
    float knockback_timer = 0.0f;
    std::deque<std::array<float, 3>> fly_trail;

    // Decoded behavioral state & outcome banner
    uint32_t current_tick = 0;
    int16_t heading_cdeg = SF_ABSENT_ANGLE_CDEG;
    float heading_conf = 0.0f;
    int16_t motor_left = 0;
    int16_t motor_right = 0;
    uint32_t escape_total = 0;
    uint32_t last_seen_escape = 0;
    uint32_t missed_deadlines = 0;
    float latest_tick_us = 0.0f;
    float p99_tick_us = 0.0f;
    uint32_t free_heap_bytes = 0;
    std::array<float, 37> cluster_rates{};
    std::vector<float> neuron_glow;
    std::vector<uint8_t> neuron_ablated;

    // Stroke simulator state (runs real ablation masks on ESP32-S3)
    StrokeType selected_stroke = StrokeType::CxCompassMotor;
    bool stroke_active = false;
    float stroke_flash_timer = 0.0f;
    uint32_t stroke_pre_active_n = 0;
    std::string stroke_status;

    PredatorState predator{};
    std::deque<TrialResult> trial_history;
    int trial_counter = 0;
    std::string outcome_banner;
    float outcome_banner_timer = 0.0f;
    bool outcome_banner_evaded = false;

    // Telemetry history scopes & 4800-neuron raster
    std::deque<ScopeSample> scope_history;
    std::deque<std::array<float, RASTER_BINS>> raster_history;
    uint64_t last_trace_seq_seen = 0;

    // Auto experiment state machine
    AutoProtocol active_proto = AutoProtocol::None;
    float proto_timer = 0.0f;
    int proto_stage = 0;
    float proto_plus90_deg_ = 999.0f;
    std::string proto_report;

    // Recording & Replay
    bool recording = false;
    std::string recording_path;
    std::ofstream rec_file;
    std::vector<ReplayFrame> replay_frames;
    std::string replay_name;
    size_t replay_idx = 0;
    float replay_accum_s = 0.0f;
    float replay_speed = 1.0f;

private:
    uint32_t last_seen_session_ = 0;
    double last_tx_s_ = 0.0;
    std::array<int32_t, 4> last_tx_sig_{};
    bool has_last_tx_ = false;
    uint16_t trace_interval_ = 30;
    float scope_accum_s_ = 0.0f;

    void step_predator_and_fly(float dt_s, int16_t sens_lm_cdeg);
    void push_history(float dt_s);
    void step_auto_protocol(float dt_s);
    void write_recording_row(int16_t sens_lm_cdeg, int16_t sens_vel, uint16_t sens_loom, uint32_t esc_delta);
};

}  // namespace sf_app
