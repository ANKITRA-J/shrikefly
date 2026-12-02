#include "serial_transport.hpp"

#include <IOKit/serial/ioss.h>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>

namespace sf_app {

namespace {

double monotonic_seconds() {
    using namespace std::chrono;
    return duration_cast<duration<double>>(steady_clock::now().time_since_epoch()).count();
}

uint16_t rd_u16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

int16_t rd_i16(const uint8_t* p) {
    return static_cast<int16_t>(rd_u16(p));
}

uint32_t rd_u32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

void wr_u16(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFF);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFF);
}

void wr_u32(uint8_t* p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFF);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFF);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFF);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFF);
}

bool configure_serial_port(int fd, bool is_cdc, int baud) {
    termios tio{};
    if (tcgetattr(fd, &tio) != 0) return false;

    cfmakeraw(&tio);
    tio.c_cflag |= (CLOCAL | CREAD | CS8);
    tio.c_cflag &= ~(PARENB | CSTOPB | CRTSCTS | HUPCL);
    tio.c_cc[VMIN] = 0;
    tio.c_cc[VTIME] = 0;
    cfsetispeed(&tio, B115200);
    cfsetospeed(&tio, B115200);
    if (tcsetattr(fd, TCSANOW, &tio) != 0) return false;

    speed_t speed = static_cast<speed_t>(baud);
    ioctl(fd, IOSSIOSPEED, &speed);

    int mflags = 0;
    if (ioctl(fd, TIOCMGET, &mflags) == 0) {
        if (is_cdc) {
            mflags |= TIOCM_DTR;
            mflags &= ~TIOCM_RTS;
        } else {
            mflags &= ~(TIOCM_DTR | TIOCM_RTS);
        }
        ioctl(fd, TIOCMSET, &mflags);
    }
    return true;
}

}  // namespace

std::vector<SerialPortInfo> list_serial_ports(const std::string& prefer) {
    std::vector<SerialPortInfo> cdc;
    std::vector<SerialPortInfo> uart;
    DIR* dir = opendir("/dev");
    if (!dir) return {};
    while (dirent* ent = readdir(dir)) {
        std::string name = ent->d_name;
        if (name.rfind("cu.", 0) != 0) continue;
        std::string low = name;
        std::transform(low.begin(), low.end(), low.begin(), ::tolower);
        if (low.find("bluetooth") != std::string::npos ||
            low.find("debug-console") != std::string::npos ||
            low.find("htws") != std::string::npos) {
            continue;
        }
        if (low.find("usbmodem") != std::string::npos) {
            cdc.push_back({"/dev/" + name, "cdc"});
        } else if (low.find("usbserial") != std::string::npos ||
                   low.find("wchusb") != std::string::npos ||
                   low.find("slab") != std::string::npos) {
            uart.push_back({"/dev/" + name, "uart"});
        }
    }
    closedir(dir);
    auto cmp = [](const SerialPortInfo& a, const SerialPortInfo& b) { return a.device < b.device; };
    std::sort(cdc.begin(), cdc.end(), cmp);
    std::sort(uart.begin(), uart.end(), cmp);

    std::vector<SerialPortInfo> out;
    if (prefer == "uart") {
        out.insert(out.end(), uart.begin(), uart.end());
        out.insert(out.end(), cdc.begin(), cdc.end());
    } else {
        out.insert(out.end(), cdc.begin(), cdc.end());
        out.insert(out.end(), uart.begin(), uart.end());
    }
    return out;
}

SerialTransport::~SerialTransport() {
    disconnect();
}

bool SerialTransport::connect(const std::string& port, const uint8_t* expected_sha256, double timeout_s) {
    disconnect();

    std::string low = port;
    std::transform(low.begin(), low.end(), low.begin(), ::tolower);
    bool is_cdc = (low.find("usbmodem") != std::string::npos);
    int baud = is_cdc ? 921600 : 460800;

    int fd = open(port.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
    if (fd < 0) {
        std::lock_guard<std::mutex> lk(mutex_);
        last_error_ = std::string("open(") + port + ") failed: " + strerror(errno);
        return false;
    }

    if (!configure_serial_port(fd, is_cdc, baud)) {
        std::lock_guard<std::mutex> lk(mutex_);
        last_error_ = std::string("termios config failed on ") + port;
        close(fd);
        return false;
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    tcflush(fd, TCIFLUSH);

    {
        std::lock_guard<std::mutex> lk(mutex_);
        fd_ = fd;
        port_ = port;
        kind_ = is_cdc ? "cdc" : "uart";
        baud_ = baud;
        has_expected_sha_ = (expected_sha256 != nullptr);
        if (has_expected_sha_) {
            std::memcpy(expected_sha256_, expected_sha256, 32);
        }
        sha_mismatch_ = false;
        need_rehello_ = false;
        last_rehello_req_s_ = 0.0;
        sf_parser_init(&parser_);
        rx_frames_ = 0;
        tx_frames_ = 0;
        last_rx_s_ = 0.0;
        last_error_.clear();
        hello_ = HelloData{};
        telemetry_ = TelemetryData{};
        metrics_ = MetricsData{};
        trace_seq_ = 0;
        trace_spikes_.clear();
    }

    stop_.store(false);
    connected_.store(true);
    {
        std::lock_guard<std::mutex> qlk(tx_q_mutex_);
        ctrl_queue_.clear();
        has_pending_sensory_ = false;
    }
    rx_thread_ = std::thread(&SerialTransport::rx_thread_func, this);
    tx_thread_ = std::thread(&SerialTransport::tx_thread_func, this);

    double deadline = monotonic_seconds() + timeout_s;
    double next_req = 0.0;
    while (monotonic_seconds() < deadline) {
        {
            std::lock_guard<std::mutex> lk(mutex_);
            if (hello_.valid) {
                return true;
            }
        }
        double now = monotonic_seconds();
        if (now >= next_req) {
            send_hello_req();
            next_req = now + 0.30;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
    }

    std::string err = "HELLO handshake timeout on " + port;
    disconnect();
    {
        std::lock_guard<std::mutex> lk(mutex_);
        last_error_ = err;
    }
    return false;
}

void SerialTransport::disconnect() {
    stop_.store(true);
    connected_.store(false);
    tx_cv_.notify_all();
    if (tx_thread_.joinable()) {
        tx_thread_.join();
    }
    if (rx_thread_.joinable()) {
        rx_thread_.join();
    }
    std::lock_guard<std::mutex> lk(mutex_);
    if (fd_ >= 0) {
        close(fd_);
        fd_ = -1;
    }
}

bool SerialTransport::send_frame(uint8_t msg_type, const uint8_t* payload, uint16_t payload_len) {
    std::lock_guard<std::mutex> tx_lk(tx_mutex_);
    if (fd_ < 0 || !connected_.load()) return false;

    uint8_t wire[SF_COBS_BUF_SIZE];
    uint32_t seq = tx_seq_++;
    size_t flen = sf_encode_frame(msg_type, seq, payload, payload_len, wire, sizeof(wire));
    if (flen == 0) return false;

    size_t off = 0;
    double deadline = monotonic_seconds() + 0.15;
    while (off < flen) {
        ssize_t w = write(fd_, wire + off, flen - off);
        if (w > 0) {
            off += static_cast<size_t>(w);
            continue;
        }
        if (w < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            if (monotonic_seconds() >= deadline) return false;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            continue;
        }
        return false;
    }
    std::lock_guard<std::mutex> lk(mutex_);
    tx_frames_++;
    return true;
}

void SerialTransport::send_hello_req() {
    std::lock_guard<std::mutex> qlk(tx_q_mutex_);
    ctrl_queue_.push_back({SF_MSG_HELLO_REQ, {}});
    tx_cv_.notify_one();
}

void SerialTransport::send_sensory(int16_t landmark_cdeg, int16_t angular_vel_cdeg_s, uint16_t loom_u16, int16_t goal_cdeg) {
    std::lock_guard<std::mutex> qlk(tx_q_mutex_);
    pending_sensory_ = {landmark_cdeg, angular_vel_cdeg_s, loom_u16, goal_cdeg};
    has_pending_sensory_ = true;
    tx_cv_.notify_one();
}

void SerialTransport::send_control(uint8_t opcode, uint16_t arg_u16, bool has_arg) {
    std::vector<uint8_t> p(has_arg ? 7u : 5u, 0);
    p[4] = opcode;
    if (has_arg) {
        wr_u16(p.data() + 5, arg_u16);
    }
    std::lock_guard<std::mutex> qlk(tx_q_mutex_);
    ctrl_queue_.push_back({SF_MSG_CONTROL, std::move(p)});
    tx_cv_.notify_one();
}

void SerialTransport::tx_thread_func() {
    while (!stop_.load()) {
        PendingControl ctrl{};
        bool do_ctrl = false;
        PendingSensory sens{};
        bool do_sens = false;

        {
            std::unique_lock<std::mutex> qlk(tx_q_mutex_);
            tx_cv_.wait(qlk, [&]() {
                return stop_.load() || !ctrl_queue_.empty() || has_pending_sensory_;
            });
            if (stop_.load()) break;
            if (!ctrl_queue_.empty()) {
                ctrl = std::move(ctrl_queue_.front());
                ctrl_queue_.pop_front();
                do_ctrl = true;
            } else if (has_pending_sensory_) {
                sens = pending_sensory_;
                has_pending_sensory_ = false;
                do_sens = true;
            }
        }

        if (do_ctrl) {
            if (ctrl.msg_type == SF_MSG_HELLO_REQ) {
                send_frame(SF_MSG_HELLO_REQ, nullptr, 0);
            } else if (ctrl.msg_type == SF_MSG_CONTROL && ctrl.payload.size() >= 5) {
                uint32_t sess = 0;
                {
                    std::lock_guard<std::mutex> lk(mutex_);
                    sess = hello_.session;
                }
                wr_u32(ctrl.payload.data(), sess);
                send_frame(SF_MSG_CONTROL, ctrl.payload.data(), static_cast<uint16_t>(ctrl.payload.size()));
            }
        } else if (do_sens) {
            uint32_t sess = 0;
            {
                std::lock_guard<std::mutex> lk(mutex_);
                sess = hello_.session;
            }
            uint8_t p[16]{};
            wr_u32(p + 0, sess);
            wr_u32(p + 4, 0);
            wr_u16(p + 8, static_cast<uint16_t>(sens.landmark_cdeg));
            wr_u16(p + 10, static_cast<uint16_t>(sens.angular_vel_cdeg_s));
            wr_u16(p + 12, sens.loom_u16);
            wr_u16(p + 14, static_cast<uint16_t>(sens.goal_cdeg));
            send_frame(SF_MSG_SENSORY, p, sizeof(p));
        }
    }
}

void SerialTransport::rx_thread_func() {
    uint8_t buf[4096];
    SfFrame frame{};
    while (!stop_.load()) {
        int fd_local = -1;
        {
            std::lock_guard<std::mutex> lk(mutex_);
            fd_local = fd_;
        }
        if (fd_local < 0) break;

        pollfd pfd{};
        pfd.fd = fd_local;
        pfd.events = POLLIN;
        int pr = poll(&pfd, 1, 10);
        if (pr < 0) {
            if (errno == EINTR) continue;
            std::lock_guard<std::mutex> lk(mutex_);
            last_error_ = std::string("poll error: ") + strerror(errno);
            connected_.store(false);
            break;
        }
        if (pr == 0) continue;
        if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) {
            std::lock_guard<std::mutex> lk(mutex_);
            last_error_ = "Serial device disconnected";
            connected_.store(false);
            break;
        }
        if (!(pfd.revents & POLLIN)) continue;

        bool trigger_rehello = false;
        while (!stop_.load()) {
            ssize_t n = read(fd_local, buf, sizeof(buf));
            if (n < 0) {
                if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                if (errno == EINTR) continue;
                std::lock_guard<std::mutex> lk(mutex_);
                last_error_ = std::string("read error: ") + strerror(errno);
                connected_.store(false);
                trigger_rehello = false;
                goto exit_rx_loop;
            }
            if (n == 0) break;

            double now = monotonic_seconds();
            std::lock_guard<std::mutex> lk(mutex_);
            for (ssize_t i = 0; i < n; i++) {
                if (sf_parser_feed_byte(&parser_, buf[i], &frame)) {
                    rx_frames_++;
                    last_rx_s_ = now;
                    dispatch_frame_locked(frame, now);
                }
            }
            if (need_rehello_ && (now - last_rehello_req_s_) >= 0.25) {
                need_rehello_ = false;
                last_rehello_req_s_ = now;
                trigger_rehello = true;
            }
            if (static_cast<size_t>(n) < sizeof(buf)) break;
        }
        if (trigger_rehello) {
            send_hello_req();
        }
    }
exit_rx_loop:
    return;
}

void SerialTransport::dispatch_frame_locked(const SfFrame& frame, double /*now_s*/) {
    switch (frame.msg_type) {
        case SF_MSG_HELLO: {
            if (frame.payload_len < 52) return;
            hello_.valid = true;
            hello_.session = rd_u32(frame.payload + 0);
            hello_.n_neurons = rd_u32(frame.payload + 4);
            hello_.n_edges = rd_u32(frame.payload + 8);
            hello_.dt_us = rd_u32(frame.payload + 12);
            hello_.clusters = rd_u16(frame.payload + 16);
            hello_.profile = frame.payload[18];
            hello_.backend = frame.payload[19];
            std::memcpy(hello_.sha256, frame.payload + 20, 32);
            need_rehello_ = false;
            if (has_expected_sha_) {
                sha_mismatch_ = (std::memcmp(hello_.sha256, expected_sha256_, 32) != 0);
            }
            break;
        }
        case SF_MSG_TELEMETRY: {
            if (frame.payload_len < 34) return;
            TelemetryData t;
            t.valid = true;
            t.session = rd_u32(frame.payload + 0);
            t.tick = rd_u32(frame.payload + 4);
            t.window_ticks = rd_u16(frame.payload + 8);
            t.flags = rd_u16(frame.payload + 10);
            t.latest_tick_us = rd_u32(frame.payload + 12);
            t.missed_deadlines = rd_u32(frame.payload + 16);
            t.dropped_frames = rd_u32(frame.payload + 20);
            t.escape_event_count = rd_u32(frame.payload + 24);
            t.motor_left = rd_i16(frame.payload + 28);
            t.motor_right = rd_i16(frame.payload + 30);
            t.decoded_heading_cdeg = rd_i16(frame.payload + 32);
            size_t ccount = (frame.payload_len - 34) / 2;
            t.cluster_counts.resize(ccount);
            for (size_t c = 0; c < ccount; c++) {
                t.cluster_counts[c] = rd_u16(frame.payload + 34 + c * 2);
            }
            if (hello_.valid && t.session != hello_.session) {
                need_rehello_ = true;
            }
            telemetry_ = std::move(t);
            break;
        }
        case SF_MSG_METRICS: {
            if (frame.payload_len < 48) return;
            MetricsData m;
            m.valid = true;
            m.session = rd_u32(frame.payload + 0);
            m.tick = rd_u32(frame.payload + 4);
            m.p50_us = rd_u32(frame.payload + 8);
            m.p95_us = rd_u32(frame.payload + 12);
            m.p99_us = rd_u32(frame.payload + 16);
            m.max_us = rd_u32(frame.payload + 20);
            m.active_neurons_last = rd_u32(frame.payload + 24);
            m.edge_visits_last = rd_u32(frame.payload + 28);
            m.free_internal_heap = rd_u32(frame.payload + 32);
            m.min_free_internal_heap = rd_u32(frame.payload + 36);
            m.largest_free_block = rd_u16(frame.payload + 40);
            m.stack_hwm_sim = rd_u16(frame.payload + 42);
            m.stack_hwm_io = rd_u16(frame.payload + 44);
            m.backend = frame.payload[46];
            m.profile = frame.payload[47];
            metrics_ = m;
            break;
        }
        case SF_MSG_TRACE: {
            if (frame.payload_len < 10) return;
            uint32_t tick = rd_u32(frame.payload + 4);
            uint16_t blen = rd_u16(frame.payload + 8);
            if (frame.payload_len < static_cast<uint16_t>(10 + blen)) return;
            uint32_t n = hello_.valid ? hello_.n_neurons : static_cast<uint32_t>(blen) * 8u;
            trace_spikes_.assign(n, 0);
            uint32_t active = 0;
            for (uint32_t i = 0; i < n; i++) {
                uint32_t byte_i = i >> 3;
                if (byte_i >= blen) break;
                if (frame.payload[10 + byte_i] & (1u << (i & 7u))) {
                    trace_spikes_[i] = 1;
                    active++;
                }
            }
            trace_tick_ = tick;
            trace_active_count_ = active;
            trace_seq_++;
            break;
        }
        case SF_MSG_ACK: {
            if (frame.payload_len >= 9 && frame.payload[8] == 3) {
                need_rehello_ = true;
            }
            break;
        }
        case SF_MSG_ERROR: {
            if (frame.payload_len >= 6) {
                last_error_.assign(reinterpret_cast<const char*>(frame.payload + 6), frame.payload_len - 6);
            }
            break;
        }
        default:
            break;
    }
}

TransportSnapshot SerialTransport::snapshot() const {
    double now = monotonic_seconds();
    std::lock_guard<std::mutex> lk(mutex_);
    TransportSnapshot s;
    s.connected = connected_.load();
    s.port = port_;
    s.kind = kind_;
    s.baud = baud_;
    s.sha_mismatch = sha_mismatch_;
    s.seconds_since_rx = (last_rx_s_ > 0.0) ? (now - last_rx_s_) : 999.0;
    s.rx_frames = rx_frames_;
    s.tx_frames = tx_frames_;
    s.rx_crc_errors = parser_.error_count;
    s.last_error = last_error_;
    s.hello = hello_;
    s.telemetry = telemetry_;
    s.metrics = metrics_;
    s.trace_seq = trace_seq_;
    s.trace_tick = trace_tick_;
    s.trace_active_count = trace_active_count_;
    s.trace_spikes = trace_spikes_;
    return s;
}

}  // namespace sf_app
