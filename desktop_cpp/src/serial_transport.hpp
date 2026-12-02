#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "shrikefly_protocol.h"
#include "shrikefly_types.h"

namespace sf_app {

struct SerialPortInfo {
    std::string device;
    std::string kind;  // "cdc" or "uart"
};

struct HelloData {
    bool valid = false;
    uint32_t session = 0;
    uint32_t n_neurons = 0;
    uint32_t n_edges = 0;
    uint32_t dt_us = 1000;
    uint16_t clusters = 0;
    uint8_t profile = 0;
    uint8_t backend = 0;
    uint8_t sha256[32] = {};
};

struct TelemetryData {
    bool valid = false;
    uint32_t session = 0;
    uint32_t tick = 0;
    uint16_t window_ticks = 0;
    uint16_t flags = 0;
    uint32_t latest_tick_us = 0;
    uint32_t missed_deadlines = 0;
    uint32_t dropped_frames = 0;
    uint32_t escape_event_count = 0;
    int16_t motor_left = 0;
    int16_t motor_right = 0;
    int16_t decoded_heading_cdeg = SF_ABSENT_ANGLE_CDEG;
    std::vector<uint16_t> cluster_counts;
};

struct MetricsData {
    bool valid = false;
    uint32_t session = 0;
    uint32_t tick = 0;
    uint32_t p50_us = 0;
    uint32_t p95_us = 0;
    uint32_t p99_us = 0;
    uint32_t max_us = 0;
    uint32_t active_neurons_last = 0;
    uint32_t edge_visits_last = 0;
    uint32_t free_internal_heap = 0;
    uint32_t min_free_internal_heap = 0;
    uint16_t largest_free_block = 0;
    uint16_t stack_hwm_sim = 0;
    uint16_t stack_hwm_io = 0;
    uint8_t backend = 0;
    uint8_t profile = 0;
};

struct TransportSnapshot {
    bool connected = false;
    std::string port;
    std::string kind;
    int baud = 0;
    bool sha_mismatch = false;
    double seconds_since_rx = 999.0;
    uint64_t rx_frames = 0;
    uint64_t tx_frames = 0;
    uint32_t rx_crc_errors = 0;
    std::string last_error;
    HelloData hello;
    TelemetryData telemetry;
    MetricsData metrics;
    uint64_t trace_seq = 0;
    uint32_t trace_tick = 0;
    uint32_t trace_active_count = 0;
    std::vector<uint8_t> trace_spikes;
};

std::vector<SerialPortInfo> list_serial_ports(const std::string& prefer = "cdc");

class SerialTransport {
public:
    SerialTransport() = default;
    ~SerialTransport();

    SerialTransport(const SerialTransport&) = delete;
    SerialTransport& operator=(const SerialTransport&) = delete;

    bool connect(const std::string& port, const uint8_t* expected_sha256, double timeout_s = 3.0);
    void disconnect();
    bool is_connected() const { return connected_.load(); }

    void send_hello_req();
    void send_sensory(int16_t landmark_cdeg, int16_t angular_vel_cdeg_s, uint16_t loom_u16, int16_t goal_cdeg);
    void send_control(uint8_t opcode, uint16_t arg_u16 = 0, bool has_arg = false);

    TransportSnapshot snapshot() const;

private:
    struct PendingControl {
        uint8_t msg_type = 0;
        std::vector<uint8_t> payload;
    };
    struct PendingSensory {
        int16_t landmark_cdeg = SF_ABSENT_ANGLE_CDEG;
        int16_t angular_vel_cdeg_s = 0;
        uint16_t loom_u16 = 0;
        int16_t goal_cdeg = SF_ABSENT_ANGLE_CDEG;
    };

    bool send_frame(uint8_t msg_type, const uint8_t* payload, uint16_t payload_len);
    void rx_thread_func();
    void tx_thread_func();
    void dispatch_frame_locked(const SfFrame& frame, double now_s);

    mutable std::mutex mutex_;
    std::mutex tx_mutex_;
    std::mutex tx_q_mutex_;
    std::condition_variable tx_cv_;
    std::deque<PendingControl> ctrl_queue_;
    bool has_pending_sensory_ = false;
    PendingSensory pending_sensory_{};

    int fd_ = -1;
    std::atomic<bool> stop_{false};
    std::atomic<bool> connected_{false};
    std::thread rx_thread_;
    std::thread tx_thread_;

    std::string port_;
    std::string kind_;
    int baud_ = 0;
    uint32_t tx_seq_ = 1;
    bool has_expected_sha_ = false;
    uint8_t expected_sha256_[32] = {};
    bool sha_mismatch_ = false;
    bool need_rehello_ = false;
    double last_rehello_req_s_ = 0.0;

    SfStreamParser parser_{};
    uint64_t rx_frames_ = 0;
    uint64_t tx_frames_ = 0;
    double last_rx_s_ = 0.0;
    std::string last_error_;

    HelloData hello_{};
    TelemetryData telemetry_{};
    MetricsData metrics_{};
    uint64_t trace_seq_ = 0;
    uint32_t trace_tick_ = 0;
    uint32_t trace_active_count_ = 0;
    std::vector<uint8_t> trace_spikes_;
};

}  // namespace sf_app
