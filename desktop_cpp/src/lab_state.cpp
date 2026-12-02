#include "lab_state.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <dirent.h>
#include <sstream>

#include "json.hpp"
#include "shrikefly_kernel.h"

using json = nlohmann::json;

namespace sf_app {

namespace {

constexpr float kPi = 3.14159265358979323846f;

double monotonic_s() {
    using namespace std::chrono;
    return duration_cast<duration<double>>(steady_clock::now().time_since_epoch()).count();
}

int16_t wrap_cdeg(int32_t cdeg) {
    int32_t x = (cdeg + 18000) % 36000;
    if (x < 0) x += 36000;
    return static_cast<int16_t>(x - 18000);
}

float wrap_deg(float d) {
    float x = std::fmod(d + 180.0f, 360.0f);
    if (x < 0.0f) x += 360.0f;
    return x - 180.0f;
}

uint16_t compute_loom_intensity(float r, float dist, float& prev_theta, bool& has_prev, float dt_s) {
    float clamped_dist = std::max(0.25f, dist);
    float theta = 2.0f * std::atan(r / clamped_dist);
    float u16_f = 0.0f;
    if (has_prev) {
        float dtheta = std::max(0.0f, theta - prev_theta) / std::max(dt_s, 0.001f);
        u16_f = std::min(65535.0f, (dtheta / 8.0f) * 65535.0f);
    }
    prev_theta = theta;
    has_prev = true;
    return static_cast<uint16_t>(std::lround(u16_f));
}

float compute_epg_conf(const uint16_t* counts, const SfClusterMeta* meta, uint16_t count) {
    double vx = 0.0, vy = 0.0, tot = 0.0;
    for (uint16_t c = 0; c < count; c++) {
        if (meta[c].role == SF_ROLE_EPG) {
            double rad = static_cast<double>(meta[c].preferred_angle_cdeg) * (kPi / 18000.0);
            vx += counts[c] * std::cos(rad);
            vy += counts[c] * std::sin(rad);
            tot += counts[c];
        }
    }
    if (tot <= 0.0) return 0.0f;
    return static_cast<float>(std::min(1.0, std::hypot(vx, vy) / tot));
}

std::string hex_sha(const uint8_t sha[32]) {
    static const char* kHex = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < 32; i++) {
        out[i * 2] = kHex[(sha[i] >> 4) & 0xF];
        out[i * 2 + 1] = kHex[sha[i] & 0xF];
    }
    return out;
}

}  // namespace

LabState::~LabState() {
    stop_recording();
    disconnect_hardware();
    sf_free_model(&model);
}

bool LabState::load_assets(const std::string& project_root) {
    root_dir = project_root;
    std::string sfly_path = root_dir + "/build/model_q8v16.sfly";
    std::string brain_path = root_dir + "/build/brain_3d.json";
    std::string man_path = root_dir + "/data/processed/manifest.json";

    // 1. Load .sfly via firmware's own parser
    std::ifstream fs(sfly_path, std::ios::binary | std::ios::ate);
    if (!fs) {
        ui_status = "Missing " + sfly_path;
        return false;
    }
    size_t sz = static_cast<size_t>(fs.tellg());
    fs.seekg(0, std::ios::beg);
    model_bytes.resize(sz);
    fs.read(reinterpret_cast<char*>(model_bytes.data()), static_cast<std::streamsize>(sz));

    char err[128]{};
    sf_free_model(&model);
    if (!sf_load_sfly_from_buffer(model_bytes.data(), model_bytes.size(), &model, err, sizeof(err))) {
        ui_status = std::string("sfly parse failed: ") + err;
        return false;
    }
    model_sha_hex = hex_sha(model.sha256);

    cluster_sizes.assign(model.cluster_count, 1.0f);
    for (uint16_t c = 0; c < model.cluster_count; c++) {
        cluster_sizes[c] = std::max(1.0f, static_cast<float>(model.cluster_meta[c].neuron_count));
    }

    // 2. Load brain_3d.json
    std::ifstream bf(brain_path);
    if (!bf) {
        ui_status = "Missing " + brain_path;
        return false;
    }
    json bj = json::parse(bf);
    data_provenance = bj.value("provenance_mode", "flywire_v783");
    coord_provenance = bj.value("coordinate_provenance", "centered_flywire_voxel_nm");
    const auto& jpts = bj["neurons"];

    neurons.clear();
    neurons.reserve(jpts.size());
    std::vector<float> xs, ys, zs;
    xs.reserve(jpts.size());
    ys.reserve(jpts.size());
    zs.reserve(jpts.size());
    for (const auto& jp : jpts) {
        NeuronPoint np;
        np.id = jp.value("id", 0u);
        np.cluster = jp.value("c", static_cast<uint16_t>(0));
        np.role = jp.value("role", static_cast<uint8_t>(0));
        np.type = jp.value("type", "");
        std::string side_str = jp.value("side", "");
        np.side = (side_str == "left") ? 1 : (side_str == "right" ? 2 : 0);
        np.x = jp.value("x", 0.0f);
        np.y = jp.value("y", 0.0f);
        np.z = jp.value("z", 0.0f);
        xs.push_back(np.x);
        ys.push_back(np.y);
        zs.push_back(np.z);
        neurons.push_back(std::move(np));
    }

    auto median_of = [](std::vector<float> v) {
        if (v.empty()) return 0.0f;
        std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
        return v[v.size() / 2];
    };
    float mx = median_of(xs), my = median_of(ys), mz = median_of(zs);
    std::vector<float> abs_d;
    abs_d.reserve(neurons.size() * 3);
    for (auto& p : neurons) {
        p.x -= mx;
        p.y -= my;
        p.z -= mz;
        abs_d.push_back(std::abs(p.x));
        abs_d.push_back(std::abs(p.y));
        abs_d.push_back(std::abs(p.z));
    }
    float span = 1.0f;
    if (!abs_d.empty()) {
        size_t idx99 = static_cast<size_t>(abs_d.size() * 0.99);
        if (idx99 >= abs_d.size()) idx99 = abs_d.size() - 1;
        std::nth_element(abs_d.begin(), abs_d.begin() + idx99, abs_d.end());
        span = std::max(abs_d[idx99], 1e-3f);
    }
    for (auto& p : neurons) {
        p.x = (p.x / span) * 2.20f;
        p.y = (p.y / span) * 2.20f;
        p.z = (p.z / span) * 2.20f;
    }
    neuron_glow.assign(neurons.size(), 0.0f);
    neuron_ablated.assign(neurons.size(), 0);

    // 3. Extract core circuit synaptic tract lines directly from CSR matrix
    tract_edges.clear();
    if (model.n_neurons == neurons.size()) {
        for (uint32_t u = 0; u < model.n_neurons; u++) {
            uint8_t ru = neurons[u].role;
            if (ru == SF_ROLE_OTHER) continue;
            uint32_t e0 = model.row_ptr[u], e1 = model.row_ptr[u + 1];
            for (uint32_t e = e0; e < e1; e++) {
                uint32_t v = model.col_idx[e];
                if (v >= neurons.size()) continue;
                uint8_t rv = neurons[v].role;
                if (rv == SF_ROLE_OTHER) continue;
                int8_t w = sf_decode_weight(&model, e);
                if (std::abs(w) < 12) continue;
                tract_edges.push_back({u, v, ru, rv});
                if (tract_edges.size() >= 650) break;
            }
            if (tract_edges.size() >= 650) break;
        }
    }

    // 4. Load manifest ablation groups (including PFL and ER!)
    ablation_groups.clear();
    std::ifstream mf(man_path);
    if (mf) {
        json mj = json::parse(mf);
        if (mj.contains("ablation_groups")) {
            std::vector<std::pair<uint16_t, std::string>> pairs;
            for (auto& [k, val] : mj["ablation_groups"].items()) {
                pairs.emplace_back(val.get<uint16_t>(), k);
            }
            std::sort(pairs.begin(), pairs.end());
            for (const auto& [gid, name] : pairs) {
                uint32_t cnt = 0;
                if (gid < model.group_count && model.group_table) {
                    // match exact group ID row in .sfly
                    for (uint16_t g = 0; g < model.group_count; g++) {
                        const uint8_t* rec = model.group_table + static_cast<size_t>(g) * model.group_stride;
                        uint16_t row_gid = static_cast<uint16_t>(rec[0]) | (static_cast<uint16_t>(rec[1]) << 8);
                        if (row_gid == gid) {
                            const uint8_t* mask = rec + 2;
                            for (uint32_t ni = 0; ni < model.n_neurons; ni++) {
                                if (mask[ni >> 3] & (1u << (ni & 7u))) cnt++;
                            }
                            break;
                        }
                    }
                }
                ablation_groups.push_back({name, gid, cnt, false});
            }
        }
    }
    return true;
}

bool LabState::connect_hardware(const std::string& preferred_port) {
    mode = LabMode::Hardware;
    std::vector<SerialPortInfo> cands;
    if (!preferred_port.empty()) {
        cands.push_back({preferred_port, preferred_port.find("usbmodem") != std::string::npos ? "cdc" : "uart"});
    } else {
        cands = list_serial_ports("cdc");
    }
    if (cands.empty()) {
        ui_status = "No ESP32-S3 USB port found — connect Shrike-Fi or pick Replay";
        stale_or_fault = true;
        fault_message = "NO HARDWARE PORT FOUND";
        return false;
    }

    for (const auto& c : cands) {
        if (serial.connect(c.device, model.sha256, 3.0)) {
            net = serial.snapshot();
            last_seen_session_ = net.hello.session;
            trace_interval_ = (c.kind == "cdc") ? 20 : 38;
            if (live_spike_trace_enabled) {
                serial.send_control(SF_CTRL_ENABLE_TRACE, trace_interval_, true);
            } else {
                serial.send_control(SF_CTRL_DISABLE_TRACE);
            }
            has_last_tx_ = false;
            last_seen_escape = 0;
            paused = false;
            stale_or_fault = false;
            fault_message.clear();
            ui_status = "Connected live to " + c.device;
            return true;
        }
    }
    ui_status = "Handshake timed out on " + cands.front().device;
    stale_or_fault = true;
    fault_message = "HANDSHAKE TIMEOUT";
    return false;
}

void LabState::disconnect_hardware() {
    if (serial.is_connected()) {
        serial.send_control(SF_CTRL_DISABLE_TRACE);
        serial.disconnect();
    }
}

std::vector<std::string> LabState::scan_replay_files() const {
    std::vector<std::string> out;
    std::string dir_path = root_dir + "/results/behavior";
    DIR* dir = opendir(dir_path.c_str());
    if (!dir) return out;
    while (dirent* ent = readdir(dir)) {
        std::string n = ent->d_name;
        if (n.size() > 6 && n.substr(n.size() - 6) == ".jsonl") {
            out.push_back(n);
        }
    }
    closedir(dir);
    std::sort(out.rbegin(), out.rend());
    return out;
}

bool LabState::load_replay_file(const std::string& filename) {
    std::string full = (filename.find('/') != std::string::npos)
                           ? filename
                           : (root_dir + "/results/behavior/" + filename);
    std::ifstream rf(full);
    if (!rf) return false;

    replay_frames.clear();
    std::string line;
    while (std::getline(rf, line)) {
        if (line.empty()) continue;
        try {
            json j = json::parse(line);
            ReplayFrame f;
            f.tick = j.value("tick", 0u);
            if (j.contains("sensory")) {
                f.lm_cdeg = static_cast<int16_t>(j["sensory"].value("landmark_cdeg", 0));
                f.vel_cdeg_s = static_cast<int16_t>(j["sensory"].value("angular_vel_cdeg_s", 0));
                f.loom_u16 = static_cast<uint16_t>(j["sensory"].value("loom_u16", 0));
            }
            f.heading_cdeg = static_cast<int16_t>(j.value("heading_cdeg", static_cast<int>(SF_ABSENT_ANGLE_CDEG)));
            f.heading_conf = j.value("heading_conf", 0.0f);
            f.motor_left = static_cast<int16_t>(j.value("motor_left", 0));
            f.motor_right = static_cast<int16_t>(j.value("motor_right", 0));
            f.escape_count = j.value("escape_event_count", 0u);
            f.escape_delta = j.value("escape_delta", 0u);
            f.latest_tick_us = j.value("latest_tick_us", 0.0f);
            f.p99_tick_us = j.value("p99_tick_us", 0.0f);
            f.missed = j.value("missed_deadlines", 0u);
            f.free_heap = j.value("free_heap_bytes", 0u);
            if (j.contains("cluster_rates")) {
                const auto& cr = j["cluster_rates"];
                for (size_t i = 0; i < std::min<size_t>(37, cr.size()); i++) {
                    f.cluster_rates[i] = cr[i].get<float>();
                }
            }
            replay_frames.push_back(std::move(f));
        } catch (...) {
        }
    }
    if (replay_frames.empty()) return false;
    mode = LabMode::Replay;
    replay_name = filename;
    replay_idx = 0;
    replay_accum_s = 0.0f;
    paused = false;
    stale_or_fault = false;
    fault_message.clear();
    ui_status = "Replaying " + replay_name;
    return true;
}

void LabState::start_recording() {
    stop_recording();
    std::time_t t = std::time(nullptr);
    std::tm tm_now{};
    localtime_r(&t, &tm_now);
    char buf[64];
    std::snprintf(buf, sizeof(buf), "shrikefly_session_%04d%02d%02d_%02d%02d%02d.jsonl",
                  tm_now.tm_year + 1900, tm_now.tm_mon + 1, tm_now.tm_mday,
                  tm_now.tm_hour, tm_now.tm_min, tm_now.tm_sec);
    recording_path = root_dir + "/results/behavior/" + buf;
    rec_file.open(recording_path);
    recording = rec_file.is_open();
}

void LabState::stop_recording() {
    if (rec_file.is_open()) {
        rec_file.close();
    }
    recording = false;
}

void LabState::launch_predator(float angle_deg, float speed, float radius) {
    predator.active = true;
    predator.attack_angle_deg = angle_deg;
    predator.speed = speed;
    predator.radius = radius;
    predator.distance = 4.2f;
    predator.has_prev_theta = false;
    predator.loom_u16 = 0;
    predator.ttc_ms = (4.2f / std::max(0.5f, speed)) * 1000.0f;
    predator.jump_seen_in_trial = false;
    predator.trial_start_tick = current_tick;
    predator.first_gf_tick = 0;
    predator.peak_lplc2 = 0.0f;
    predator.jump_margin_ms = -1.0f;
    predator.gf_events_at_start = static_cast<int>(escape_total);
}

void LabState::start_auto_protocol(AutoProtocol proto) {
    active_proto = proto;
    proto_timer = 0.0f;
    proto_stage = 0;
    proto_plus90_deg_ = 999.0f;
    proto_report = "Running protocol...";
    if (mode != LabMode::Hardware || !serial.is_connected()) {
        active_proto = AutoProtocol::None;
        proto_report = "Hardware not connected";
        return;
    }
    if (proto == AutoProtocol::CueStep) {
        clear_compass_bump();
        darkness = false;
        sun_angle_deg = 90.0f;
        angular_vel_deg_s = 0.0f;
        fly_yaw_deg = 0.0f;
        walk_enabled = false;
        proto_report = "Cue +90 deg: resetting bump & locking...";
    }
}

void LabState::toggle_pause() {
    paused = !paused;
    if (mode == LabMode::Hardware && serial.is_connected()) {
        serial.send_control(paused ? SF_CTRL_PAUSE : SF_CTRL_RESUME);
    }
}

void LabState::single_step_note() {
    paused = true;
    if (mode == LabMode::Hardware && serial.is_connected()) {
        serial.send_control(SF_CTRL_PAUSE);
    }
}

void LabState::reset_simulation() {
    fly_x = 0.0f;
    fly_z = 0.0f;
    fly_yaw_deg = 0.0f;
    fly_roll_deg = 0.0f;
    fly_pitch_deg = 0.0f;
    fly_height_offset = 0.0f;
    fly_leg_curl = 0.0f;
    fly_tremor = 0.0f;
    fly_wing_spasm_l = 0.0f;
    fly_wing_spasm_r = 0.0f;
    fly_jump_y = 0.0f;
    jump_timer = 0.0f;
    wing_flare = 0.0f;
    knockback_timer = 0.0f;
    fly_trail.clear();
    predator.active = false;
    predator.loom_u16 = 0;
    last_seen_escape = 0;
    paused = false;

    for (auto& g : ablation_groups) g.ablated = false;
    stroke_active = false;
    stroke_flash_timer = 0.0f;
    stroke_status.clear();
    refresh_ablation_mask();
    std::fill(neuron_glow.begin(), neuron_glow.end(), 0.0f);

    if (mode == LabMode::Hardware && serial.is_connected()) {
        serial.send_control(SF_CTRL_RESET);
        has_last_tx_ = false;
    } else if (mode == LabMode::Replay) {
        replay_idx = 0;
    }
}

void LabState::clear_compass_bump() {
    std::fill(neuron_glow.begin(), neuron_glow.end(), 0.0f);
    if (mode == LabMode::Hardware && serial.is_connected()) {
        serial.send_control(SF_CTRL_RESET);
        has_last_tx_ = false;
    } else if (mode == LabMode::Replay) {
        replay_idx = 0;
    }
}

void LabState::set_live_spike_trace(bool enabled) {
    live_spike_trace_enabled = enabled;
    if (mode == LabMode::Hardware && serial.is_connected()) {
        if (enabled) {
            serial.send_control(SF_CTRL_ENABLE_TRACE, trace_interval_, true);
        } else {
            serial.send_control(SF_CTRL_DISABLE_TRACE);
        }
    }
}

void LabState::refresh_ablation_mask() {
    neuron_ablated.assign(neurons.size(), 0);
    bool any = false;
    if (!model.group_table) {
        stroke_active = false;
        return;
    }
    for (const auto& ag : ablation_groups) {
        if (!ag.ablated) continue;
        any = true;
        for (uint16_t g = 0; g < model.group_count; g++) {
            const uint8_t* rec = model.group_table + static_cast<size_t>(g) * model.group_stride;
            uint16_t row_gid = static_cast<uint16_t>(rec[0]) | (static_cast<uint16_t>(rec[1]) << 8);
            if (row_gid == ag.gid) {
                const uint8_t* mask = rec + 2;
                for (size_t ni = 0; ni < neurons.size() && ni < model.n_neurons; ni++) {
                    if (mask[ni >> 3] & (1u << (ni & 7u))) {
                        neuron_ablated[ni] = 1;
                    }
                }
                break;
            }
        }
    }
    stroke_active = any;
}

void LabState::toggle_ablation(size_t idx) {
    if (idx >= ablation_groups.size()) return;
    auto& g = ablation_groups[idx];
    g.ablated = !g.ablated;
    if (mode == LabMode::Hardware && serial.is_connected()) {
        serial.send_control(g.ablated ? SF_CTRL_ABLATE_GROUP : SF_CTRL_RESTORE_GROUP, g.gid, true);
    }
    refresh_ablation_mask();
    if (g.ablated) {
        stroke_flash_timer = 1.0f;
        char buf[96];
        std::snprintf(buf, sizeof(buf), "Lesioned %s (%u cells)", g.name.c_str(), g.neuron_count);
        stroke_status = buf;
    } else if (!stroke_active) {
        stroke_status = "All lesions cleared";
    }
}

void LabState::restore_all_ablations() {
    for (auto& g : ablation_groups) g.ablated = false;
    if (mode == LabMode::Hardware && serial.is_connected()) {
        serial.send_control(SF_CTRL_RESTORE_ALL);
    }
    stroke_active = false;
    stroke_flash_timer = 0.0f;
    refresh_ablation_mask();
}

void LabState::trigger_stroke(StrokeType st) {
    selected_stroke = st;
    for (auto& g : ablation_groups) g.ablated = false;
    if (mode == LabMode::Hardware && serial.is_connected()) {
        serial.send_control(SF_CTRL_RESTORE_ALL);
    }

    auto match_group = [&](const std::string& nm) -> bool {
        switch (st) {
            case StrokeType::CxCompassMotor:
                return nm == "EPG" || nm == "PEN" || nm == "Delta7" || nm == "PFL";
            case StrokeType::EscapeReflex:
                return nm == "LPLC2" || nm == "GF";
            case StrokeType::RingDisinhibit:
                return nm == "Delta7" || nm == "ER";
            case StrokeType::MassiveTotal:
                return true;
        }
        return false;
    };

    uint32_t total_cells = 0;
    for (auto& g : ablation_groups) {
        if (match_group(g.name)) {
            g.ablated = true;
            total_cells += g.neuron_count;
            if (mode == LabMode::Hardware && serial.is_connected()) {
                serial.send_control(SF_CTRL_ABLATE_GROUP, g.gid, true);
            }
        }
    }
    refresh_ablation_mask();
    for (size_t i = 0; i < neurons.size() && i < neuron_ablated.size(); i++) {
        if (neuron_ablated[i]) neuron_glow[i] = 0.0f;
    }

    stroke_pre_active_n = net.metrics.valid ? net.metrics.active_neurons_last : 0;
    stroke_flash_timer = 2.0f;
    const char* label = "MASSIVE STROKE";
    if (st == StrokeType::CxCompassMotor) label = "CX + MOTOR STROKE";
    else if (st == StrokeType::EscapeReflex) label = "ESCAPE REFLEX STROKE";
    else if (st == StrokeType::RingDisinhibit) label = "RING EXCITOTOXIC STROKE";
    char buf[128];
    std::snprintf(buf, sizeof(buf), "%s: %u neurons silenced on ESP32", label, total_cells);
    stroke_status = buf;
}

void LabState::recover_stroke() {
    restore_all_ablations();
    stroke_status = "Reperfused: all neural groups restored";
}

void LabState::step_predator_and_fly(float dt_s, int16_t sens_lm_cdeg) {
    (void)sens_lm_cdeg;
    if (outcome_banner_timer > 0.0f) {
        outcome_banner_timer = std::max(0.0f, outcome_banner_timer - dt_s);
    }
    if (stroke_flash_timer > 0.0f) {
        stroke_flash_timer = std::max(0.0f, stroke_flash_timer - dt_s);
    }
    if (knockback_timer > 0.0f) {
        knockback_timer = std::max(0.0f, knockback_timer - dt_s);
    }

    if (auto_threat && !predator.active && mode == LabMode::Hardware) {
        auto_threat_timer += dt_s;
        if (auto_threat_timer >= 4.2f) {
            auto_threat_timer = 0.0f;
            float ang = random_attack_angle ? static_cast<float>((std::rand() % 5 - 2) * 45) : selected_attack_angle_deg;
            launch_predator(ang, predator_speed, predator_radius);
        }
    }

    auto is_grp_abl = [&](const char* nm) -> bool {
        for (const auto& g : ablation_groups) {
            if (g.name == nm) return g.ablated;
        }
        return false;
    };
    int abl_cnt = 0;
    for (const auto& g : ablation_groups) {
        if (g.ablated) abl_cnt++;
    }
    bool abl_pfl = is_grp_abl("PFL");
    bool abl_gf = is_grp_abl("GF");
    bool abl_lplc = is_grp_abl("LPLC2");
    bool abl_d7 = is_grp_abl("Delta7");
    bool abl_er = is_grp_abl("ER");
    bool abl_epg = is_grp_abl("EPG");
    bool abl_pen = is_grp_abl("PEN");

    // Closed-loop steering from real ESP32 PFL left/right motor imbalance
    float motor_sum = static_cast<float>(std::max(0, static_cast<int>(motor_left) + static_cast<int>(motor_right)));
    float motor_diff = static_cast<float>(static_cast<int>(motor_right) - static_cast<int>(motor_left));
    float snn_turn = walk_enabled ? (motor_diff * 0.08f) : 0.0f;

    float stagger_yaw = 0.0f;
    if (abl_d7 || abl_er) {
        stagger_yaw = 135.0f * std::sin(brain_time_s * 3.8f);
    } else if ((abl_epg || abl_pen) && !abl_pfl && abl_cnt < 5) {
        stagger_yaw = 45.0f * std::sin(brain_time_s * 2.2f);
    }

    float r_cur = std::hypot(fly_x, fly_z);
    float wall_turn = 0.0f;
    if (walk_enabled && r_cur > 1.45f) {
        float to_center = std::atan2(-fly_x, -fly_z) * (180.0f / kPi);
        float err = wrap_deg(to_center - fly_yaw_deg);
        wall_turn = std::max(-145.0f, std::min(145.0f, err * 2.2f));
    }
    if (!abl_pfl && abl_cnt < 5) {
        fly_yaw_deg = wrap_deg(fly_yaw_deg + (angular_vel_deg_s + snn_turn + wall_turn + stagger_yaw) * dt_s);
    }

    float walk_speed = 0.0f;
    if (walk_enabled && jump_timer <= 0.0f && knockback_timer <= 0.0f && motor_sum > 20.0f && !abl_pfl && abl_cnt < 5) {
        walk_speed = 0.10f + std::min(0.58f, motor_sum * 0.00028f);
        float yaw_rad = fly_yaw_deg * (kPi / 180.0f);
        fly_x += walk_speed * std::sin(yaw_rad) * dt_s;
        fly_z += walk_speed * std::cos(yaw_rad) * dt_s;
        float r_new = std::hypot(fly_x, fly_z);
        if (r_new > 1.75f) {
            fly_x *= (1.75f / r_new);
            fly_z *= (1.75f / r_new);
        }
        gait_phase += dt_s * (10.0f + walk_speed * 20.0f);
    }

    // Distinct physiological motor collapse, ataxia, or seizure tremor during strokes/lesions
    float target_roll = 0.0f;
    float target_pitch = 0.0f;
    float target_y = 0.0f;
    float target_curl = 0.0f;
    float target_tremor = 0.0f;
    float spasm_l = 0.0f;
    float spasm_r = 0.0f;

    if (abl_cnt >= 5) {
        // Massive Total Stroke: dorsal flip collapse + rhythmic agonal shudder bursts
        target_roll = 164.0f;
        target_pitch = -10.0f;
        target_y = -0.14f;
        target_curl = 1.0f;
        float burst = std::max(0.0f, std::sin(brain_time_s * 4.4f));
        target_tremor = 0.25f + 0.85f * burst * burst;
        spasm_l = 14.0f + 22.0f * burst * std::sin(brain_time_s * 48.0f);
        spasm_r = 18.0f + 22.0f * burst * std::cos(brain_time_s * 51.0f);
    } else if (abl_pfl) {
        // CX + Motor Paralysis Stroke: collapsed on side with tonic-clonic seizure convulsions
        target_roll = 82.0f;
        target_pitch = 16.0f;
        target_y = -0.145f;
        target_curl = 0.85f;
        float clonic = 0.5f + 0.5f * std::sin(brain_time_s * 5.0f);
        target_tremor = 0.55f + 0.45f * clonic;
        spasm_l = 24.0f + 16.0f * std::sin(brain_time_s * 42.0f);
        spasm_r = -10.0f + 18.0f * std::sin(brain_time_s * 39.0f + 1.2f);
    } else if (abl_d7 || abl_er) {
        // Ring Excitotoxicity Stroke: swaying ataxia & wing buzz
        target_roll = 34.0f * std::sin(brain_time_s * 5.2f);
        target_pitch = 12.0f * std::cos(brain_time_s * 4.1f);
        target_y = -0.04f;
        target_curl = 0.28f;
        target_tremor = 0.65f;
        spasm_l = 20.0f * std::sin(brain_time_s * 46.0f);
        spasm_r = 20.0f * std::sin(brain_time_s * 46.0f + 0.7f);
    } else if (abl_gf || abl_lplc) {
        // Brainstem Escape Stroke (2 GF cells or LPLC2): spastic forward crouch + splayed trembling wings
        target_roll = abl_gf ? 26.0f : 14.0f;
        target_pitch = -20.0f;
        target_y = -0.075f;
        target_curl = 0.48f;
        target_tremor = 0.55f;
        spasm_l = 32.0f + 10.0f * std::sin(brain_time_s * 40.0f);
        spasm_r = 32.0f + 10.0f * std::cos(brain_time_s * 43.0f);
    } else if (abl_epg || abl_pen) {
        // Compass Loss: dizzy head tilt & confused search wobble
        target_roll = 12.0f * std::sin(brain_time_s * 3.0f);
        target_pitch = 6.0f * std::cos(brain_time_s * 2.5f);
        target_tremor = 0.20f;
    }

    if (knockback_timer > 0.0f) {
        target_roll += 35.0f * (knockback_timer / 0.28f);
        target_pitch -= 22.0f * (knockback_timer / 0.28f);
    }

    float blend = 1.0f - std::exp(-dt_s * 8.5f);
    fly_roll_deg += (target_roll - fly_roll_deg) * blend;
    fly_pitch_deg += (target_pitch - fly_pitch_deg) * blend;
    fly_height_offset += (target_y - fly_height_offset) * blend;
    fly_leg_curl += (target_curl - fly_leg_curl) * blend;
    fly_tremor += (target_tremor - fly_tremor) * blend;
    fly_wing_spasm_l += (spasm_l - fly_wing_spasm_l) * blend;
    fly_wing_spasm_r += (spasm_r - fly_wing_spasm_r) * blend;

    if (jump_timer > 0.0f) {
        jump_timer = std::max(0.0f, jump_timer - dt_s);
        fly_jump_y = std::sin((jump_timer / 0.45f) * kPi) * 1.45f;
        wing_flare = 28.0f;
    } else {
        fly_jump_y = 0.0f;
        wing_flare = (walk_speed > 0.05f) ? (std::sin(gait_phase * 2.5f) * 4.0f) : 0.0f;
    }

    if (fly_trail.empty() ||
        std::hypot(fly_x - fly_trail.back()[0], fly_z - fly_trail.back()[2]) > 0.035f ||
        fly_jump_y > 0.1f) {
        fly_trail.push_back({fly_x, -0.52f + fly_jump_y * 0.65f, fly_z});
        if (fly_trail.size() > 260) fly_trail.pop_front();
    }

    // Update predator trajectory & hit/evade evaluation
    if (predator.active) {
        predator.loom_u16 = compute_loom_intensity(predator.radius, predator.distance, predator.prev_theta, predator.has_prev_theta, dt_s);
        predator.distance = std::max(0.20f, predator.distance - predator.speed * dt_s);
        predator.ttc_ms = (std::max(0.0f, predator.distance - 0.35f) / std::max(0.5f, predator.speed)) * 1000.0f;

        float lplc_now = std::max({cluster_rates[3], cluster_rates[8], cluster_rates[31], cluster_rates[33]});
        predator.peak_lplc2 = std::max(predator.peak_lplc2, lplc_now);

        float attack_world_rad = (fly_yaw_deg + predator.attack_angle_deg) * (kPi / 180.0f);
        float d_vis = std::min(2.6f, predator.distance * 0.58f);
        predator.world_x = fly_x + d_vis * std::sin(attack_world_rad);
        predator.world_z = fly_z + d_vis * std::cos(attack_world_rad);

        if (predator.distance <= 0.36f) {
            // Evaluate outcome strictly from whether GF escape occurred before impact
            bool evaded = predator.jump_seen_in_trial || (fly_jump_y > 0.25f);
            TrialResult tr;
            tr.trial_num = ++trial_counter;
            tr.attack_angle_deg = predator.attack_angle_deg;
            tr.speed = predator.speed;
            tr.peak_lplc2 = predator.peak_lplc2;
            tr.gf_spikes = static_cast<int>(escape_total) - predator.gf_events_at_start;
            tr.reaction_ms = (predator.first_gf_tick > predator.trial_start_tick)
                                 ? static_cast<float>(predator.first_gf_tick - predator.trial_start_tick)
                                 : -1.0f;
            tr.margin_ms = predator.jump_margin_ms;
            tr.evaded = evaded;
            tr.note = evaded ? "EVADED" : "STRUCK";
            trial_history.push_front(tr);
            if (trial_history.size() > 30) trial_history.pop_back();

            outcome_banner_evaded = evaded;
            if (evaded) {
                char msg[96];
                std::snprintf(msg, sizeof(msg), "EVADED! GF React %.0f ms | Margin +%.0f ms",
                              std::max(0.0f, tr.reaction_ms), std::max(0.0f, tr.margin_ms));
                outcome_banner = msg;
            } else {
                outcome_banner = "STRUCK BY PREDATOR! (No timely GF escape)";
                knockback_timer = 0.28f;
            }
            outcome_banner_timer = 2.6f;

            predator.active = false;
            predator.loom_u16 = 0;
        }
    }
}

void LabState::push_history(float dt_s) {
    scope_accum_s_ += dt_s;
    if (scope_accum_s_ < 0.025f) return;
    scope_accum_s_ = 0.0f;

    ScopeSample s;
    s.lplc2_l = (cluster_rates[3] + cluster_rates[33] + cluster_rates[34]) / 3.0f;
    s.lplc2_r = (cluster_rates[8] + cluster_rates[31] + cluster_rates[32]) / 3.0f;
    s.gf = std::max(cluster_rates[28], cluster_rates[30]);
    double epg_sum = 0.0;
    int epg_n = 0;
    for (uint16_t c = 0; c < model.cluster_count; c++) {
        if (model.cluster_meta[c].role == SF_ROLE_EPG) {
            epg_sum += cluster_rates[c];
            epg_n++;
        }
    }
    s.epg = (epg_n > 0) ? static_cast<float>(epg_sum / epg_n) : 0.0f;
    s.pen = (cluster_rates[2] + cluster_rates[6] + cluster_rates[10] + cluster_rates[12]) * 0.25f;
    s.delta7 = (cluster_rates[4] + cluster_rates[13]) * 0.5f;
    s.pfl_l = (cluster_rates[17] + cluster_rates[23] + cluster_rates[35]) / 3.0f;
    s.pfl_r = (cluster_rates[7] + cluster_rates[27] + cluster_rates[36]) / 3.0f;
    s.loom = static_cast<float>(predator.loom_u16) / 65535.0f;
    if (heading_cdeg != SF_ABSENT_ANGLE_CDEG && !darkness) {
        float rel_cue = wrap_deg(sun_angle_deg - fly_yaw_deg);
        s.heading_err_deg = wrap_deg((static_cast<float>(heading_cdeg) / 100.0f) - rel_cue);
    } else {
        s.heading_err_deg = 0.0f;
    }

    scope_history.push_back(s);
    if (scope_history.size() > HISTORY_CAP) scope_history.pop_front();

    // Downsample 4800 neuron glows into 96 raster bins using mean bin intensity
    std::array<float, RASTER_BINS> bin{};
    std::array<uint16_t, RASTER_BINS> counts{};
    if (!neuron_glow.empty()) {
        size_t n = neuron_glow.size();
        for (size_t i = 0; i < n; i++) {
            size_t b = (i * RASTER_BINS) / n;
            bin[b] += neuron_glow[i];
            counts[b]++;
        }
        for (size_t b = 0; b < RASTER_BINS; b++) {
            if (counts[b] > 0) {
                bin[b] = std::min(1.0f, (bin[b] / static_cast<float>(counts[b])) * 1.35f);
            }
        }
    }
    raster_history.push_back(bin);
    if (raster_history.size() > RASTER_COLS) raster_history.pop_front();
}

void LabState::step_auto_protocol(float dt_s) {
    if (active_proto == AutoProtocol::None) return;
    proto_timer += dt_s;

    if (active_proto == AutoProtocol::EscapeCheck) {
        if (proto_stage == 0) {
            restore_all_ablations();
            launch_predator(selected_attack_angle_deg, predator_speed, predator_radius);
            proto_stage = 1;
        } else if (proto_stage == 1 && !predator.active) {
            proto_report = trial_history.empty()
                               ? "Escape trial complete"
                               : (trial_history.front().evaded ? "PASS: Fly evaded predator" : "FAIL: Struck (check GF/LPLC2)");
            active_proto = AutoProtocol::None;
        }
    } else if (active_proto == AutoProtocol::CueStep) {
        if (proto_stage == 0) {
            darkness = false;
            sun_angle_deg = 90.0f;
            angular_vel_deg_s = 0.0f;
            fly_yaw_deg = 0.0f;
            walk_enabled = false;
            if (proto_timer >= 1.2f) {
                proto_plus90_deg_ = (heading_cdeg != SF_ABSENT_ANGLE_CDEG)
                                        ? (static_cast<float>(heading_cdeg) / 100.0f)
                                        : 999.0f;
                clear_compass_bump();
                proto_stage = 1;
                proto_timer = 0.0f;
                sun_angle_deg = -90.0f;
                proto_report = "Cue -90 deg: resetting bump & locking...";
            }
        } else if (proto_stage == 1) {
            darkness = false;
            sun_angle_deg = -90.0f;
            angular_vel_deg_s = 0.0f;
            fly_yaw_deg = 0.0f;
            walk_enabled = false;
            if (proto_timer >= 1.2f) {
                bool p_ok = (proto_plus90_deg_ < 360.0f);
                bool m_ok = (heading_cdeg != SF_ABSENT_ANGLE_CDEG);
                float m90 = m_ok ? (static_cast<float>(heading_cdeg) / 100.0f) : 0.0f;
                char pbuf[48], mbuf[48], out[128];
                if (p_ok) {
                    std::snprintf(pbuf, sizeof(pbuf), "+90->%.1f (e%.1f)", proto_plus90_deg_,
                                  std::fabs(wrap_deg(proto_plus90_deg_ - 90.0f)));
                } else {
                    std::snprintf(pbuf, sizeof(pbuf), "+90->NO LOCK");
                }
                if (m_ok) {
                    std::snprintf(mbuf, sizeof(mbuf), "-90->%.1f (e%.1f)", m90,
                                  std::fabs(wrap_deg(m90 + 90.0f)));
                } else {
                    std::snprintf(mbuf, sizeof(mbuf), "-90->NO LOCK");
                }
                std::snprintf(out, sizeof(out), "Cue %s | %s", pbuf, mbuf);
                proto_report = out;
                active_proto = AutoProtocol::None;
            }
        }
    } else if (active_proto == AutoProtocol::DarknessHold) {
        if (proto_stage == 0) {
            darkness = false;
            walk_enabled = false;
            sun_angle_deg = 45.0f;
            if (proto_timer >= 1.2f) {
                proto_stage = 1;
                proto_timer = 0.0f;
                darkness = true;
            }
        } else if (proto_stage == 1 && proto_timer >= 2.5f) {
            char buf[96];
            std::snprintf(buf, sizeof(buf), "Darkness 2.5s -> EPG=%.1f deg (conf=%.2f)", heading_cdeg / 100.0f, heading_conf);
            proto_report = buf;
            darkness = false;
            active_proto = AutoProtocol::None;
        }
    } else if (active_proto == AutoProtocol::GfLesionProof) {
        auto set_gf_ablate = [&](bool ab) {
            for (size_t i = 0; i < ablation_groups.size(); i++) {
                if (ablation_groups[i].name == "GF" && ablation_groups[i].ablated != ab) {
                    toggle_ablation(i);
                }
            }
        };
        if (proto_stage == 0) {
            restore_all_ablations();
            launch_predator(0.0f, 5.8f, 0.5f);
            proto_stage = 1;
        } else if (proto_stage == 1 && !predator.active) {
            set_gf_ablate(true);
            proto_stage = 2;
            proto_timer = 0.0f;
        } else if (proto_stage == 2 && proto_timer >= 0.4f) {
            launch_predator(0.0f, 5.8f, 0.5f);
            proto_stage = 3;
        } else if (proto_stage == 3 && !predator.active) {
            set_gf_ablate(false);
            proto_report = "GF Lesion Proof done (see Trial Ledger)";
            active_proto = AutoProtocol::None;
        }
    }
}

void LabState::write_recording_row(int16_t sens_lm_cdeg, int16_t sens_vel, uint16_t sens_loom, uint32_t esc_delta) {
    if (!recording || !rec_file.is_open()) return;
    json r;
    r["tick"] = current_tick;
    r["sensory"] = {
        {"landmark_cdeg", sens_lm_cdeg},
        {"angular_vel_cdeg_s", sens_vel},
        {"loom_u16", sens_loom},
    };
    r["heading_cdeg"] = heading_cdeg;
    r["heading_conf"] = heading_conf;
    r["motor_left"] = motor_left;
    r["motor_right"] = motor_right;
    r["escape_event_count"] = escape_total;
    r["escape_delta"] = esc_delta;
    r["cluster_rates"] = std::vector<float>(cluster_rates.begin(), cluster_rates.end());
    r["latest_tick_us"] = latest_tick_us;
    r["p99_tick_us"] = p99_tick_us;
    r["missed_deadlines"] = missed_deadlines;
    r["free_heap_bytes"] = free_heap_bytes;
    r["n_neurons"] = model.n_neurons;
    r["n_edges"] = model.n_edges;
    r["model_sha256"] = model_sha_hex;
    rec_file << r.dump() << "\n";
}

void LabState::update(float dt_s) {
    dt_s = std::max(0.001f, std::min(dt_s, 0.05f));
    brain_time_s += dt_s;

    if (brain_auto_orbit) {
        brain_yaw_deg = std::fmod(brain_yaw_deg + 11.0f * dt_s, 360.0f);
    }

    // Smooth calcium decay on all 4,800 neurons (~220 ms GCaMP6f)
    float decay = std::exp(-dt_s / 0.22f);
    for (float& g : neuron_glow) g *= decay;

    step_auto_protocol(dt_s);

    int16_t rel_lm_cdeg = darkness
                              ? SF_ABSENT_ANGLE_CDEG
                              : wrap_cdeg(static_cast<int32_t>(std::lround((sun_angle_deg - fly_yaw_deg) * 100.0f)));
    int16_t vel_cdeg_s = static_cast<int16_t>(std::lround(angular_vel_deg_s * 100.0f));
    uint32_t esc_delta = 0;

    if (mode == LabMode::Hardware) {
        net = serial.snapshot();
        if (net.hello.valid && net.hello.session != last_seen_session_) {
            last_seen_session_ = net.hello.session;
            has_last_tx_ = false;
            last_seen_escape = 0;
            if (live_spike_trace_enabled) {
                serial.send_control(SF_CTRL_ENABLE_TRACE, trace_interval_, true);
            } else {
                serial.send_control(SF_CTRL_DISABLE_TRACE);
            }
            for (const auto& ag : ablation_groups) {
                if (ag.ablated) {
                    serial.send_control(SF_CTRL_ABLATE_GROUP, ag.gid, true);
                }
            }
        }

        double now = monotonic_s();
        std::array<int32_t, 4> sig = {rel_lm_cdeg, vel_cdeg_s, predator.loom_u16, SF_ABSENT_ANGLE_CDEG};
        if (net.connected && !paused) {
            if (!has_last_tx_ || (sig != last_tx_sig_ && (now - last_tx_s_) >= 0.015) || (now - last_tx_s_) >= 0.05) {
                serial.send_sensory(rel_lm_cdeg, vel_cdeg_s, predator.loom_u16, SF_ABSENT_ANGLE_CDEG);
                last_tx_s_ = now;
                last_tx_sig_ = sig;
                has_last_tx_ = true;
            }
        }

        stale_or_fault = (!net.connected) || (net.seconds_since_rx > 1.5) || net.sha_mismatch;
        if (net.sha_mismatch) {
            fault_message = "MODEL SHA-256 MISMATCH";
        } else if (!net.connected) {
            fault_message = net.last_error.empty() ? "DISCONNECTED" : net.last_error;
        } else if (net.seconds_since_rx > 1.5) {
            fault_message = "STALE TELEMETRY (>1.5s)";
        } else {
            fault_message.clear();
        }

        if (net.telemetry.valid) {
            current_tick = net.telemetry.tick;
            heading_cdeg = net.telemetry.decoded_heading_cdeg;
            motor_left = net.telemetry.motor_left;
            motor_right = net.telemetry.motor_right;
            escape_total = net.telemetry.escape_event_count;
            if (escape_total >= last_seen_escape) {
                esc_delta = escape_total - last_seen_escape;
            }
            last_seen_escape = escape_total;
            missed_deadlines = net.telemetry.missed_deadlines;
            latest_tick_us = static_cast<float>(net.telemetry.latest_tick_us);

            uint16_t wt = std::max<uint16_t>(1, net.telemetry.window_ticks);
            for (size_t c = 0; c < std::min<size_t>(37, net.telemetry.cluster_counts.size()); c++) {
                float sz = (c < cluster_sizes.size()) ? cluster_sizes[c] : 1.0f;
                cluster_rates[c] = std::min(1.0f, static_cast<float>(net.telemetry.cluster_counts[c]) / (sz * wt * 0.20f));
            }
            heading_conf = compute_epg_conf(net.telemetry.cluster_counts.data(),
                                            model.cluster_meta,
                                            static_cast<uint16_t>(std::min<size_t>(model.cluster_count, net.telemetry.cluster_counts.size())));
        }
        if (net.metrics.valid) {
            p99_tick_us = static_cast<float>(net.metrics.p99_us);
            free_heap_bytes = net.metrics.free_internal_heap;
        }

        if (net.trace_seq != last_trace_seq_seen && net.trace_spikes.size() >= neurons.size()) {
            last_trace_seq_seen = net.trace_seq;
            for (size_t i = 0; i < neurons.size(); i++) {
                if (net.trace_spikes[i]) neuron_glow[i] = 1.0f;
            }
        } else {
            for (size_t i = 0; i < neurons.size(); i++) {
                uint16_t c = neurons[i].cluster;
                if (c < 37) {
                    float boost = std::sqrt(std::max(0.0f, cluster_rates[c]));
                    if (boost > neuron_glow[i]) neuron_glow[i] = boost;
                }
            }
        }
    } else if (mode == LabMode::Replay && !replay_frames.empty()) {
        if (!paused) {
            replay_accum_s += dt_s * replay_speed;
            while (replay_accum_s >= 0.030f) {
                replay_accum_s -= 0.030f;
                replay_idx = (replay_idx + 1) % replay_frames.size();
            }
        }
        const auto& rf = replay_frames[replay_idx];
        current_tick = rf.tick;
        heading_cdeg = rf.heading_cdeg;
        heading_conf = rf.heading_conf;
        motor_left = rf.motor_left;
        motor_right = rf.motor_right;
        escape_total = rf.escape_count;
        esc_delta = rf.escape_delta;
        latest_tick_us = rf.latest_tick_us;
        p99_tick_us = rf.p99_tick_us;
        missed_deadlines = rf.missed;
        free_heap_bytes = rf.free_heap;
        cluster_rates = rf.cluster_rates;
        for (size_t i = 0; i < neurons.size(); i++) {
            uint16_t c = neurons[i].cluster;
            if (c < 37) {
                float boost = std::sqrt(std::max(0.0f, cluster_rates[c]));
                if (boost > neuron_glow[i]) neuron_glow[i] = boost;
            }
        }
    }

    if (esc_delta > 0) {
        jump_timer = 0.45f;
        if (predator.active) {
            if (!predator.jump_seen_in_trial) {
                predator.first_gf_tick = current_tick;
                predator.jump_margin_ms = predator.ttc_ms;
            }
            predator.jump_seen_in_trial = true;
        }
    }

    if (!paused) {
        step_predator_and_fly(dt_s, rel_lm_cdeg);
    }
    push_history(dt_s);
    write_recording_row(rel_lm_cdeg, vel_cdeg_s, predator.loom_u16, esc_delta);
}

}  // namespace sf_app
