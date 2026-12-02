#include "ui_panels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "imgui.h"

namespace sf_app {

namespace {

constexpr float kPi = 3.14159265358979323846f;

ImU32 rgba(int r, int g, int b, int a = 255) {
    return IM_COL32(r, g, b, a);
}

ImVec4 rgba_f(int r, int g, int b, int a = 255) {
    return ImVec4(r / 255.0f, g / 255.0f, b / 255.0f, a / 255.0f);
}

void draw_section_label(const char* title, const ImVec4& accent = ImVec4(0.22f, 0.74f, 0.97f, 1.0f)) {
    ImGui::TextColored(accent, "%s", title);
}

void draw_rate_bar(const char* label, float val, const ImVec4& fill_col, const char* right_txt = nullptr) {
    float clamped = std::clamp(val, 0.0f, 1.0f);
    ImGui::PushStyleColor(ImGuiCol_PlotHistogram, fill_col);
    ImGui::PushStyleColor(ImGuiCol_FrameBg, ImVec4(0.08f, 0.11f, 0.18f, 1.0f));
    char overlay[64];
    if (right_txt) {
        std::snprintf(overlay, sizeof(overlay), "%s  (%s)", label, right_txt);
    } else {
        std::snprintf(overlay, sizeof(overlay), "%s  %3.0f%%", label, clamped * 100.0f);
    }
    ImGui::ProgressBar(clamped, ImVec2(-1.0f, 16.0f), overlay);
    ImGui::PopStyleColor(2);
}

struct LesionMeta {
    const char* title;
    const char* controls;
    const char* effect;
};

const LesionMeta& lesion_meta(const std::string& name) {
    static const LesionMeta kEpg = {
        "Heading Compass (16 EPG Wedges)",
        "Controls: Internal head-direction ('sun' compass) ring",
        "Stroke effect: Loses direction lock; compass stalls or jumps randomly"};
    static const LesionMeta kPen = {
        "Turn Velocity Integrator (PEN)",
        "Controls: Angular turn updates during rotation & darkness",
        "Stroke effect: Compass stops tracking turns and drifts off in darkness"};
    static const LesionMeta kDelta7 = {
        "Compass Ring Inhibitor (Delta7)",
        "Controls: Winner-take-all lateral inhibition sharpening the compass bump",
        "Stroke effect: Multiple compass wedges fire together; blurry direction sense"};
    static const LesionMeta kLplc2 = {
        "Optic Looming Detector (LPLC2 Eyes)",
        "Controls: Bilateral eye vision detecting approaching predator loom",
        "Stroke effect: Blind to looming threats; fly fails to see attacks coming"};
    static const LesionMeta kGf = {
        "Giant Fiber Escape Command (GF Legs/Wings)",
        "Controls: High-speed jump-and-takeoff reflex to wing & jump legs",
        "Stroke effect: Paralyzed escape jump; fly remains grounded on predator strike"};
    static const LesionMeta kPfl = {
        "Walking & Steering Output (PFL Legs)",
        "Controls: Left/right descending steering drive to walking legs",
        "Stroke effect: Loses voluntary walking/steering; tremor and motor collapse"};
    static const LesionMeta kEr = {
        "Visual Landmark Input (ER Sun Gate)",
        "Controls: Feeds visual sun/landmark angle from retina into EPG ring",
        "Stroke effect: Blind to sun cue; compass behaves as if in total darkness"};
    static const LesionMeta kOther = {
        "Neural Population",
        "Controls: FlyWire connectome sub-circuit",
        "Stroke effect: Silences this neuron group on ESP32 in real time"};

    if (name == "EPG") return kEpg;
    if (name == "PEN") return kPen;
    if (name == "Delta7") return kDelta7;
    if (name == "LPLC2") return kLplc2;
    if (name == "GF") return kGf;
    if (name == "PFL") return kPfl;
    if (name == "ER") return kEr;
    return kOther;
}

float wrap_deg_ui(float a) {
    while (a > 180.0f) a -= 360.0f;
    while (a <= -180.0f) a += 360.0f;
    return a;
}

void draw_polar_compass(const LabState& lab, float avail_h) {
    ImDrawList* dl = ImGui::GetWindowDrawList();
    ImVec2 p0 = ImGui::GetCursorScreenPos();
    float w = ImGui::GetContentRegionAvail().x;
    float h = std::max(122.0f, avail_h);
    ImVec2 size(w, h);
    ImGui::Dummy(size);

    ImVec2 center(p0.x + w * 0.5f, p0.y + h * 0.50f);
    float R = std::min(w * 0.36f, h * 0.41f);
    if (R < 26.0f) return;

    // Background rings and 16 glomeruli radial dividers + cardinal ticks
    dl->AddCircleFilled(center, R, rgba(11, 16, 28, 255), 48);
    dl->AddCircle(center, R, rgba(44, 62, 92, 255), 48, 1.4f);
    dl->AddCircle(center, R * 0.66f, rgba(30, 44, 68, 200), 48, 1.0f);
    dl->AddCircle(center, R * 0.34f, rgba(26, 38, 60, 200), 48, 1.0f);

    for (int i = 0; i < 16; i++) {
        float ang = (i * 22.5f - 90.0f + 11.25f) * (kPi / 180.0f);
        dl->AddLine(
            ImVec2(center.x + std::cos(ang) * (R * 0.35f), center.y + std::sin(ang) * (R * 0.35f)),
            ImVec2(center.x + std::cos(ang) * (R * 0.98f), center.y + std::sin(ang) * (R * 0.98f)),
            rgba(30, 44, 68, 110), 0.8f);
    }
    for (int i = 0; i < 4; i++) {
        float ang = (i * 90.0f - 90.0f) * (kPi / 180.0f);
        dl->AddLine(
            ImVec2(center.x + std::cos(ang) * (R * 0.30f), center.y + std::sin(ang) * (R * 0.30f)),
            ImVec2(center.x + std::cos(ang) * R, center.y + std::sin(ang) * R),
            rgba(54, 76, 112, 185), 1.1f);
    }

    // Cardinal labels (0 deg top = Fly Nose / Head-Centered North)
    dl->AddText(ImVec2(center.x - 4.0f, center.y - R - 14.0f), rgba(148, 163, 184, 220), "0");
    dl->AddText(ImVec2(center.x + R + 5.0f, center.y - 6.0f), rgba(148, 163, 184, 180), "+90");
    dl->AddText(ImVec2(center.x - 14.0f, center.y + R + 1.0f), rgba(148, 163, 184, 180), "180");
    dl->AddText(ImVec2(center.x - R - 26.0f, center.y - 6.0f), rgba(148, 163, 184, 180), "-90");

    // 16 EPG wedges dynamically pulled from model.cluster_meta
    float half_w = (11.25f * 0.86f) * (kPi / 180.0f);
    int peak_c = -1;
    float peak_rate = 0.05f;
    for (uint16_t c = 0; c < lab.model.cluster_count && c < 37; c++) {
        const auto& cm = lab.model.cluster_meta[c];
        if (cm.role != SF_ROLE_EPG) continue;
        float rate = std::clamp(lab.cluster_rates[c], 0.0f, 1.0f);
        if (rate > peak_rate) {
            peak_rate = rate;
            peak_c = static_cast<int>(c);
        }

        float deg = static_cast<float>(cm.preferred_angle_cdeg) * 0.01f;
        float theta = (deg - 90.0f) * (kPi / 180.0f);
        float r_in = R * 0.35f;
        float r_out = R * (0.37f + 0.60f * rate);

        ImVec2 pts[4] = {
            ImVec2(center.x + std::cos(theta - half_w) * r_in, center.y + std::sin(theta - half_w) * r_in),
            ImVec2(center.x + std::cos(theta - half_w) * r_out, center.y + std::sin(theta - half_w) * r_out),
            ImVec2(center.x + std::cos(theta + half_w) * r_out, center.y + std::sin(theta + half_w) * r_out),
            ImVec2(center.x + std::cos(theta + half_w) * r_in, center.y + std::sin(theta + half_w) * r_in),
        };
        int alpha = 75 + static_cast<int>(180.0f * rate);
        int rr = 22 + static_cast<int>(38.0f * rate);
        int gg = 135 + static_cast<int>(115.0f * rate);
        int bb = 205 + static_cast<int>(50.0f * rate);
        dl->AddConvexPolyFilled(pts, 4, rgba(rr, gg, bb, alpha));
        dl->AddPolyline(pts, 4, rgba(56, 189, 248, 120), ImDrawFlags_Closed, 1.0f);
    }

    if (peak_c >= 0) {
        float deg = static_cast<float>(lab.model.cluster_meta[peak_c].preferred_angle_cdeg) * 0.01f;
        float theta = (deg - 90.0f) * (kPi / 180.0f);
        float r_in = R * 0.35f;
        float r_out = R * (0.37f + 0.60f * peak_rate);
        ImVec2 pts[4] = {
            ImVec2(center.x + std::cos(theta - half_w) * r_in, center.y + std::sin(theta - half_w) * r_in),
            ImVec2(center.x + std::cos(theta - half_w) * r_out, center.y + std::sin(theta - half_w) * r_out),
            ImVec2(center.x + std::cos(theta + half_w) * r_out, center.y + std::sin(theta + half_w) * r_out),
            ImVec2(center.x + std::cos(theta + half_w) * r_in, center.y + std::sin(theta + half_w) * r_in),
        };
        dl->AddPolyline(pts, 4, rgba(224, 242, 254, 235), ImDrawFlags_Closed, 1.6f);
    }

    // Head-centered landmark cue (Sun - FlyYaw) & angular error arc
    float rel_sun_deg = wrap_deg_ui(lab.sun_angle_deg - lab.fly_yaw_deg);
    if (!lab.darkness) {
        float sun_rad = (rel_sun_deg - 90.0f) * (kPi / 180.0f);
        ImVec2 sun_in(center.x + std::cos(sun_rad) * (R * 0.36f), center.y + std::sin(sun_rad) * (R * 0.36f));
        ImVec2 sun_pos(center.x + std::cos(sun_rad) * (R + 6.0f), center.y + std::sin(sun_rad) * (R + 6.0f));
        dl->AddLine(sun_in, sun_pos, rgba(250, 204, 21, 130), 1.4f);
        dl->AddCircleFilled(sun_pos, 5.2f, rgba(250, 204, 21, 255));
        dl->AddCircle(sun_pos, 7.6f, rgba(250, 204, 21, 130), 16, 1.4f);

        if (lab.heading_cdeg != SF_ABSENT_ANGLE_CDEG) {
            float h_deg = static_cast<float>(lab.heading_cdeg) * 0.01f;
            float err_deg = wrap_deg_ui(h_deg - rel_sun_deg);
            float abs_err = std::fabs(err_deg);
            ImU32 arc_col = (abs_err <= 20.0f) ? rgba(52, 211, 153, 210)
                            : ((abs_err <= 45.0f) ? rgba(250, 204, 21, 210) : rgba(248, 113, 113, 220));
            if (abs_err > 1.5f) {
                const int segs = 20;
                float a0 = (rel_sun_deg - 90.0f) * (kPi / 180.0f);
                float da = (err_deg * (kPi / 180.0f)) / segs;
                for (int s = 0; s < segs; s++) {
                    float t0 = a0 + s * da;
                    float t1 = a0 + (s + 1) * da;
                    dl->AddLine(
                        ImVec2(center.x + std::cos(t0) * (R * 1.02f), center.y + std::sin(t0) * (R * 1.02f)),
                        ImVec2(center.x + std::cos(t1) * (R * 1.02f), center.y + std::sin(t1) * (R * 1.02f)),
                        arc_col, 2.6f);
                }
            }
        }
    } else {
        dl->AddText(ImVec2(p0.x + 6.0f, p0.y + 4.0f), rgba(148, 163, 184, 210), "DARKNESS");
    }

    // Decoded heading vector needle
    if (lab.heading_cdeg != SF_ABSENT_ANGLE_CDEG) {
        float h_deg = static_cast<float>(lab.heading_cdeg) * 0.01f;
        float h_rad = (h_deg - 90.0f) * (kPi / 180.0f);
        float len = R * (0.45f + 0.50f * std::clamp(lab.heading_conf, 0.2f, 1.0f));
        ImVec2 tip(center.x + std::cos(h_rad) * len, center.y + std::sin(h_rad) * len);
        dl->AddLine(center, tip, rgba(34, 211, 238, 255), 2.8f);
        dl->AddCircleFilled(tip, 4.0f, rgba(255, 255, 255, 255));
        dl->AddCircleFilled(center, R * 0.33f, rgba(10, 15, 26, 240), 32);
        dl->AddCircle(center, R * 0.33f, rgba(46, 65, 96, 220), 32, 1.0f);
        char deg_buf[32];
        std::snprintf(deg_buf, sizeof(deg_buf), "%.0f°", h_deg);
        ImVec2 ds = ImGui::CalcTextSize(deg_buf);
        dl->AddText(ImVec2(center.x - ds.x * 0.5f, center.y - ds.y - 1.0f), rgba(224, 242, 254, 255), deg_buf);
        char conf_buf[32];
        std::snprintf(conf_buf, sizeof(conf_buf), "C %.2f", lab.heading_conf);
        ImVec2 cs = ImGui::CalcTextSize(conf_buf);
        dl->AddText(ImVec2(center.x - cs.x * 0.5f, center.y + 2.0f), rgba(125, 211, 252, 220), conf_buf);
    } else {
        dl->AddCircleFilled(center, R * 0.33f, rgba(10, 15, 26, 240), 32);
        dl->AddCircle(center, R * 0.33f, rgba(46, 65, 96, 220), 32, 1.0f);
        ImVec2 ns = ImGui::CalcTextSize("NO LOCK");
        dl->AddText(ImVec2(center.x - ns.x * 0.5f, center.y - ns.y * 0.5f), rgba(148, 163, 184, 220), "NO LOCK");
    }
}

void draw_oscilloscope(const LabState& lab, float height) {
    ImDrawList* dl = ImGui::GetWindowDrawList();
    ImVec2 p0 = ImGui::GetCursorScreenPos();
    float w = ImGui::GetContentRegionAvail().x;
    ImVec2 size(w, std::max(80.0f, height));
    ImGui::Dummy(size);

    ImVec2 p1(p0.x + size.x, p0.y + size.y);
    dl->AddRectFilled(p0, p1, rgba(9, 13, 23, 255), 4.0f);
    dl->AddRect(p0, p1, rgba(34, 48, 72, 255), 4.0f);

    for (int g = 1; g < 4; g++) {
        float y = p0.y + size.y * (g * 0.25f);
        dl->AddLine(ImVec2(p0.x + 2.0f, y), ImVec2(p1.x - 2.0f, y), rgba(28, 40, 62, 180), 1.0f);
    }

    if (lab.scope_history.size() < 2) {
        dl->AddText(ImVec2(p0.x + 10.0f, p0.y + 8.0f), rgba(148, 163, 184, 200), "Waiting for telemetry samples...");
        return;
    }

    struct TraceSpec {
        const char* name;
        ImU32 color;
        float (*getter)(const ScopeSample&);
    };
    const TraceSpec specs[] = {
        {"LPLC2", rgba(251, 146, 60, 240), [](const ScopeSample& s) { return std::max(s.lplc2_l, s.lplc2_r); }},
        {"GF",    rgba(248, 113, 113, 255), [](const ScopeSample& s) { return s.gf; }},
        {"EPG",   rgba(56, 189, 248, 240), [](const ScopeSample& s) { return s.epg; }},
        {"PFL_L", rgba(52, 211, 153, 220), [](const ScopeSample& s) { return s.pfl_l; }},
        {"PFL_R", rgba(167, 139, 250, 220), [](const ScopeSample& s) { return s.pfl_r; }},
        {"Loom",  rgba(250, 204, 21, 180), [](const ScopeSample& s) { return s.loom; }},
    };

    const size_t n = lab.scope_history.size();
    float pad_top = 18.0f;
    float pad_bot = 6.0f;
    float plot_h = std::max(20.0f, size.y - pad_top - pad_bot);
    float x_step = (size.x - 6.0f) / static_cast<float>(std::max<size_t>(1, LabState::HISTORY_CAP - 1));
    float x_start = p1.x - 3.0f - static_cast<float>(n - 1) * x_step;

    std::vector<ImVec2> pts(n);
    for (const auto& sp : specs) {
        for (size_t i = 0; i < n; i++) {
            float v = std::clamp(sp.getter(lab.scope_history[i]), 0.0f, 1.0f);
            pts[i] = ImVec2(x_start + static_cast<float>(i) * x_step,
                            p0.y + pad_top + (1.0f - v) * plot_h);
        }
        dl->AddPolyline(pts.data(), static_cast<int>(n), sp.color, ImDrawFlags_None, 1.7f);
    }

    // Inline legend strip at top inside scope box
    float lx = p0.x + 8.0f;
    for (const auto& sp : specs) {
        float val = sp.getter(lab.scope_history.back());
        char lbl[32];
        std::snprintf(lbl, sizeof(lbl), "%s:%.0f%%", sp.name, std::clamp(val, 0.0f, 1.0f) * 100.0f);
        dl->AddCircleFilled(ImVec2(lx + 4.0f, p0.y + 9.0f), 3.5f, sp.color);
        dl->AddText(ImVec2(lx + 10.0f, p0.y + 2.0f), sp.color, lbl);
        lx += ImGui::CalcTextSize(lbl).x + 18.0f;
    }
}

void draw_spike_raster(const LabState& lab, float height) {
    ImDrawList* dl = ImGui::GetWindowDrawList();
    ImVec2 p0 = ImGui::GetCursorScreenPos();
    float w = ImGui::GetContentRegionAvail().x;
    ImVec2 size(w, std::max(64.0f, height));
    ImGui::Dummy(size);

    ImVec2 p1(p0.x + size.x, p0.y + size.y);
    dl->AddRectFilled(p0, p1, rgba(8, 12, 21, 255), 4.0f);
    dl->AddRect(p0, p1, rgba(34, 48, 72, 255), 4.0f);

    float pad_top = 16.0f;
    float plot_h = std::max(20.0f, size.y - pad_top - 4.0f);
    float plot_w = std::max(20.0f, size.x - 6.0f);

    if (!lab.raster_history.empty()) {
        size_t cols = lab.raster_history.size();
        float cw = plot_w / static_cast<float>(LabState::RASTER_COLS);
        float rh = plot_h / static_cast<float>(LabState::RASTER_BINS);
        float x_origin = p1.x - 3.0f - static_cast<float>(cols) * cw;

        for (size_t c = 0; c < cols; c++) {
            const auto& col = lab.raster_history[c];
            float x0 = x_origin + static_cast<float>(c) * cw;
            float x1 = x0 + std::max(1.2f, cw);
            for (size_t b = 0; b < LabState::RASTER_BINS; b++) {
                float v = col[b];
                if (v <= 0.04f) continue;
                float y0 = p0.y + pad_top + static_cast<float>(b) * rh;
                float y1 = y0 + std::max(1.2f, rh);
                float intensity = std::clamp(v, 0.0f, 1.0f);
                int alpha = 75 + static_cast<int>(180.0f * intensity);
                // Spectral color gradient across functional bands
                ImU32 col_px;
                if (b < 20) {
                    col_px = rgba(56, 189, 248, alpha);   // EPG / Compass band
                } else if (b < 42) {
                    col_px = rgba(251, 146, 60, alpha);   // Optic / Escape band
                } else if (b < 64) {
                    col_px = rgba(52, 211, 153, alpha);   // Steering band
                } else {
                    col_px = rgba(129, 140, 248, alpha);  // FlyWire recurrent background
                }
                dl->AddRectFilled(ImVec2(x0, y0), ImVec2(x1, y1), col_px);
            }
        }
    }

    char header[96];
    if (lab.net.trace_seq > 0 && lab.mode == LabMode::Hardware) {
        std::snprintf(header, sizeof(header), "LIVE 4,800-NEURON TRACE RASTER  |  %u active neurons  |  seq #%llu",
                      lab.net.trace_active_count,
                      static_cast<unsigned long long>(lab.net.trace_seq));
    } else {
        std::snprintf(header, sizeof(header), "4,800-NEURON RASTER  |  Cluster Activity Map");
    }
    dl->AddText(ImVec2(p0.x + 8.0f, p0.y + 2.0f), rgba(186, 230, 253, 230), header);
}

void draw_profiler_strip(const LabState& lab) {
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.05f, 0.08f, 0.14f, 1.0f));
    if (ImGui::BeginChild("##hw_profiler", ImVec2(-1.0f, -1.0f), ImGuiChildFlags_Border)) {
        const auto& m = lab.net.metrics;
        const auto& t = lab.net.telemetry;
        float budget_frac = std::clamp(lab.latest_tick_us / 1000.0f, 0.0f, 1.0f);
        ImVec4 budget_col = (lab.p99_tick_us < 750.0f)
                                ? ImVec4(0.13f, 0.77f, 0.37f, 1.0f)
                                : (lab.p99_tick_us < 980.0f ? ImVec4(0.96f, 0.62f, 0.04f, 1.0f)
                                                            : ImVec4(0.94f, 0.27f, 0.27f, 1.0f));

        char buf[96];
        std::snprintf(buf, sizeof(buf), "ESP32 1ms Budget: latest %.0f us | p99 %.0f us",
                      lab.latest_tick_us, lab.p99_tick_us);
        draw_rate_bar(buf, budget_frac, budget_col, (lab.p99_tick_us <= 1000.0f) ? "REAL-TIME OK" : "OVERRUN");

        if (ImGui::BeginTable("##prof_tbl", 4, ImGuiTableFlags_SizingStretchSame)) {
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::Text("p50/p95: %u/%u us", m.valid ? m.p50_us : 0u, m.valid ? m.p95_us : 0u);
            ImGui::TableSetColumnIndex(1);
            ImGui::Text("max: %u us", m.valid ? m.max_us : 0u);
            ImGui::TableSetColumnIndex(2);
            ImGui::Text("Active N: %u", m.valid ? m.active_neurons_last : 0u);
            ImGui::TableSetColumnIndex(3);
            ImGui::Text("Edges/tick: %u", m.valid ? m.edge_visits_last : 0u);

            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::Text("Heap: %.1f KB", lab.free_heap_bytes / 1024.0f);
            ImGui::TableSetColumnIndex(1);
            ImGui::Text("MinHeap: %.1f KB", m.valid ? (m.min_free_internal_heap / 1024.0f) : 0.0f);
            ImGui::TableSetColumnIndex(2);
            ImGui::Text("Miss/Drop: %u/%u", lab.missed_deadlines, t.valid ? t.dropped_frames : 0u);
            ImGui::TableSetColumnIndex(3);
            ImGui::Text("Stack S/IO: %u/%u", m.valid ? m.stack_hwm_sim : 0u, m.valid ? m.stack_hwm_io : 0u);
            ImGui::EndTable();
        }
    }
    ImGui::EndChild();
    ImGui::PopStyleColor();
}

}  // namespace

void apply_scientific_theme() {
    ImGuiStyle& st = ImGui::GetStyle();
    st.WindowPadding = ImVec2(8.0f, 6.0f);
    st.FramePadding = ImVec2(7.0f, 4.0f);
    st.CellPadding = ImVec2(4.0f, 3.0f);
    st.ItemSpacing = ImVec2(6.0f, 5.0f);
    st.ScrollbarSize = 10.0f;
    st.WindowRounding = 0.0f;
    st.ChildRounding = 6.0f;
    st.FrameRounding = 4.0f;
    st.GrabRounding = 4.0f;
    st.TabRounding = 4.0f;
    st.ChildBorderSize = 1.0f;
    st.FrameBorderSize = 1.0f;

    ImVec4* c = st.Colors;
    c[ImGuiCol_WindowBg]         = rgba_f(9, 13, 23);
    c[ImGuiCol_ChildBg]          = rgba_f(14, 21, 36);
    c[ImGuiCol_PopupBg]          = rgba_f(15, 23, 42);
    c[ImGuiCol_Border]           = rgba_f(33, 48, 74);
    c[ImGuiCol_FrameBg]          = rgba_f(20, 30, 50);
    c[ImGuiCol_FrameBgHovered]   = rgba_f(30, 44, 72);
    c[ImGuiCol_FrameBgActive]    = rgba_f(39, 57, 90);
    c[ImGuiCol_TitleBgActive]    = rgba_f(14, 21, 36);
    c[ImGuiCol_Button]           = rgba_f(28, 43, 70);
    c[ImGuiCol_ButtonHovered]    = rgba_f(41, 65, 104);
    c[ImGuiCol_ButtonActive]     = rgba_f(56, 139, 205);
    c[ImGuiCol_Header]           = rgba_f(28, 46, 78);
    c[ImGuiCol_HeaderHovered]    = rgba_f(38, 66, 112);
    c[ImGuiCol_HeaderActive]     = rgba_f(56, 139, 205);
    c[ImGuiCol_SliderGrab]       = rgba_f(56, 189, 248);
    c[ImGuiCol_SliderGrabActive] = rgba_f(125, 211, 252);
    c[ImGuiCol_CheckMark]        = rgba_f(56, 189, 248);
    c[ImGuiCol_Text]             = rgba_f(226, 232, 240);
    c[ImGuiCol_TextDisabled]     = rgba_f(130, 148, 174);
    c[ImGuiCol_TableHeaderBg]    = rgba_f(21, 32, 54);
    c[ImGuiCol_TableBorderLight] = rgba_f(32, 46, 70);
}

void draw_control_center(LabState& lab, GlViewports& viewports, float dpi_scale) {
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(vp->WorkPos);
    ImGui::SetNextWindowSize(vp->WorkSize);

    ImGuiWindowFlags root_flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                                  ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoBringToFrontOnFocus |
                                  ImGuiWindowFlags_NoSavedSettings;

    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    ImGui::Begin("##ShrikeFlyRoot", nullptr, root_flags);
    ImGui::PopStyleVar();

    // Global keyboard shortcuts (when not typing inside text widgets)
    if (!ImGui::GetIO().WantTextInput) {
        if (ImGui::IsKeyPressed(ImGuiKey_Space, false)) lab.toggle_pause();
        if (ImGui::IsKeyPressed(ImGuiKey_R, false)) lab.reset_simulation();
        if (ImGui::IsKeyPressed(ImGuiKey_L, false)) {
            float ang = lab.selected_attack_angle_deg;
            lab.launch_predator(ang, lab.predator_speed, lab.predator_radius);
        }
        if (ImGui::IsKeyPressed(ImGuiKey_K, false)) lab.trigger_stroke(lab.selected_stroke);
        if (ImGui::IsKeyPressed(ImGuiKey_J, false)) lab.recover_stroke();
    }

    // =========================================================================
    // TOP CONTROL & TELEMETRY HEADER BAR
    // =========================================================================
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.06f, 0.09f, 0.16f, 1.0f));
    if (ImGui::BeginChild("##top_bar", ImVec2(-1.0f, 44.0f), ImGuiChildFlags_Border)) {
        static std::vector<SerialPortInfo> cached_ports;
        static double last_port_scan = -10.0;
        static int port_sel_idx = 0;  // 0 = Auto
        if (ImGui::GetTime() - last_port_scan > 2.5) {
            cached_ports = list_serial_ports("cdc");
            last_port_scan = ImGui::GetTime();
        }

        if (ImGui::BeginTable("##top_split", 2, ImGuiTableFlags_NoPadOuterX)) {
            ImGui::TableSetupColumn("Left", ImGuiTableColumnFlags_WidthStretch);
            ImGui::TableSetupColumn("Right", ImGuiTableColumnFlags_WidthFixed, 625.0f);
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);

            ImGui::AlignTextToFramePadding();
            ImGui::TextColored(rgba_f(56, 189, 248), "SHRIKEFLY C++");
            ImGui::SameLine();

            if (lab.mode == LabMode::Hardware) {
                if (!lab.stale_or_fault && lab.net.connected) {
                    ImGui::PushStyleColor(ImGuiCol_Button, rgba_f(22, 101, 52));
                    ImGui::SmallButton("LIVE USB");
                    ImGui::PopStyleColor();
                } else {
                    ImGui::PushStyleColor(ImGuiCol_Button, rgba_f(153, 27, 27));
                    ImGui::SmallButton("USB FAULT");
                    ImGui::PopStyleColor();
                }
            } else {
                ImGui::PushStyleColor(ImGuiCol_Button, rgba_f(30, 64, 175));
                ImGui::SmallButton("REPLAY");
                ImGui::PopStyleColor();
            }

            ImGui::SameLine();
            if (lab.mode == LabMode::Hardware) {
                std::string short_port = lab.net.port.empty() ? "none" : lab.net.port;
                if (short_port.rfind("/dev/", 0) == 0) short_port = short_port.substr(5);
                if (lab.stale_or_fault && !lab.fault_message.empty()) {
                    ImGui::Text("%s |", short_port.c_str());
                    ImGui::SameLine();
                    ImGui::TextColored(rgba_f(248, 113, 113), "[%s]", lab.fault_message.c_str());
                    if (ImGui::IsItemHovered() && !lab.net.port.empty()) {
                        ImGui::SetTooltip("Port: %s\nStatus: %s", lab.net.port.c_str(), lab.fault_message.c_str());
                    }
                } else {
                    ImGui::Text("Port: %s | Tick: %u | dt: %.0f us | Rx/Tx: %llu/%llu | CRC: %u",
                                short_port.c_str(),
                                lab.current_tick,
                                lab.latest_tick_us,
                                static_cast<unsigned long long>(lab.net.rx_frames),
                                static_cast<unsigned long long>(lab.net.tx_frames),
                                lab.net.rx_crc_errors);
                }
            } else {
                ImGui::Text("Log: %s (%zu / %zu) | Tick: %u",
                            lab.replay_name.c_str(),
                            lab.replay_frames.empty() ? 0 : (lab.replay_idx + 1),
                            lab.replay_frames.size(),
                            lab.current_tick);
            }

            ImGui::TableSetColumnIndex(1);
            if (ImGui::Button(lab.paused ? "Resume" : "Pause")) lab.toggle_pause();
            ImGui::SameLine();
            if (ImGui::Button("Step")) {
                lab.single_step_note();
                if (lab.mode == LabMode::Replay && !lab.replay_frames.empty()) {
                    lab.replay_idx = (lab.replay_idx + 1) % lab.replay_frames.size();
                }
            }
            ImGui::SameLine();
            if (ImGui::Button("Reset")) lab.reset_simulation();
            ImGui::SameLine();

            if (lab.recording) {
                ImGui::PushStyleColor(ImGuiCol_Button, rgba_f(185, 28, 28));
                if (ImGui::Button("Stop Rec")) lab.stop_recording();
                ImGui::PopStyleColor();
            } else {
                if (ImGui::Button("Record Log")) lab.start_recording();
            }
            ImGui::SameLine();

            // Port selector
            int max_psel = static_cast<int>(cached_ports.size());
            if (port_sel_idx > max_psel) port_sel_idx = 0;
            const char* cur_port_lbl = (port_sel_idx == 0 || cached_ports.empty())
                                           ? "Auto USB"
                                           : cached_ports[port_sel_idx - 1].device.c_str();
            ImGui::SetNextItemWidth(135.0f);
            if (ImGui::BeginCombo("##port_sel", cur_port_lbl)) {
                if (ImGui::Selectable("Auto USB", port_sel_idx == 0)) port_sel_idx = 0;
                for (int pi = 0; pi < static_cast<int>(cached_ports.size()); pi++) {
                    char plbl[128];
                    std::snprintf(plbl, sizeof(plbl), "%s (%s)", cached_ports[pi].device.c_str(), cached_ports[pi].kind.c_str());
                    if (ImGui::Selectable(plbl, port_sel_idx == pi + 1)) port_sel_idx = pi + 1;
                }
                ImGui::EndCombo();
            }
            ImGui::SameLine();

            if (lab.mode == LabMode::Hardware && lab.net.connected) {
                if (ImGui::Button("Disconnect")) lab.disconnect_hardware();
            } else {
                ImGui::PushStyleColor(ImGuiCol_Button, rgba_f(14, 116, 144));
                if (ImGui::Button("Connect USB")) {
                    std::string chosen = (port_sel_idx > 0 && port_sel_idx <= static_cast<int>(cached_ports.size()))
                                             ? cached_ports[port_sel_idx - 1].device
                                             : "";
                    lab.connect_hardware(chosen);
                }
                ImGui::PopStyleColor();
            }
            ImGui::SameLine();
            ImGui::TextDisabled("Q8V16 %.6s", lab.model_sha_hex.c_str());
            ImGui::EndTable();
        }
    }
    ImGui::EndChild();
    ImGui::PopStyleColor();

    float avail_h = ImGui::GetContentRegionAvail().y;
    float top_h = std::max(270.0f, avail_h * 0.56f);
    float bot_h = std::max(210.0f, avail_h - top_h - 6.0f);
    float total_w = ImGui::GetContentRegionAvail().x;
    float left_stage_w = std::max(360.0f, total_w * 0.49f);
    float right_stage_w = std::max(360.0f, total_w - left_stage_w - 6.0f);

    // =========================================================================
    // TOP STAGE: BEHAVIORAL ARENA (LEFT) + 3D CONNECTOME OBSERVATORY (RIGHT)
    // =========================================================================
    if (ImGui::BeginChild("##arena_panel", ImVec2(left_stage_w, top_h), ImGuiChildFlags_Border)) {
        draw_section_label("BEHAVIORAL ARENA");
        ImGui::SameLine();
        float h_deg = (lab.heading_cdeg != SF_ABSENT_ANGLE_CDEG) ? (lab.heading_cdeg * 0.01f) : 0.0f;
        ImGui::TextDisabled("Pose (%.2f, %.2f) | Yaw %.0f° | EPG %s | Motor L/R %d/%d | Esc %u",
                            lab.fly_x, lab.fly_z, lab.fly_yaw_deg,
                            (lab.heading_cdeg != SF_ABSENT_ANGLE_CDEG) ? (std::to_string(static_cast<int>(h_deg)) + "°").c_str() : "---",
                            lab.motor_left, lab.motor_right, lab.escape_total);

        // Sensory sliders row
        ImGui::SetNextItemWidth(115.0f);
        ImGui::SliderFloat("Sun°", &lab.sun_angle_deg, -180.0f, 180.0f, "%.0f°");
        ImGui::SameLine();
        ImGui::SetNextItemWidth(105.0f);
        ImGui::SliderFloat("Drift°/s", &lab.angular_vel_deg_s, -220.0f, 220.0f, "%.0f");
        ImGui::SameLine();
        ImGui::Checkbox("Dark", &lab.darkness);
        ImGui::SameLine();
        ImGui::Checkbox("Walk", &lab.walk_enabled);
        ImGui::SameLine();
        ImGui::Checkbox("AutoThreat", &lab.auto_threat);

        // Predator controls row
        ImGui::SetNextItemWidth(115.0f);
        ImGui::SliderFloat("Attack°", &lab.selected_attack_angle_deg, -180.0f, 180.0f, "%.0f°");
        ImGui::SameLine();
        ImGui::SetNextItemWidth(95.0f);
        ImGui::SliderFloat("Speed", &lab.predator_speed, 3.0f, 10.0f, "%.1f m/s");
        ImGui::SameLine();
        ImGui::Checkbox("Rnd°", &lab.random_attack_angle);
        ImGui::SameLine();
        ImGui::PushStyleColor(ImGuiCol_Button, rgba_f(185, 28, 28));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, rgba_f(220, 38, 38));
        if (ImGui::Button("LAUNCH PREDATOR (L)", ImVec2(-1.0f, 0.0f))) {
            float ang = lab.selected_attack_angle_deg;
            if (lab.random_attack_angle) {
                static const float kAngles[] = {0.0f, -45.0f, 45.0f, -90.0f, 90.0f, 180.0f};
                ang = kAngles[lab.trial_counter % 6];
                lab.selected_attack_angle_deg = ang;
            }
            lab.launch_predator(ang, lab.predator_speed, lab.predator_radius);
        }
        ImGui::PopStyleColor(2);

        // Acute Stroke Trigger row
        const char* stroke_names[] = {
            "CX + Walk (Compass/Legs; GF Jump Intact)",
            "Escape Reflex (LPLC2+GF Blind/No Jump)",
            "Ring Collapse (Delta7 + ER Ataxia)",
            "Massive Total Stroke (All 7 Circuits)"
        };
        int st_idx = static_cast<int>(lab.selected_stroke);
        ImGui::SetNextItemWidth(252.0f);
        if (ImGui::Combo("##stroke_type", &st_idx, stroke_names, 4)) {
            lab.selected_stroke = static_cast<StrokeType>(std::clamp(st_idx, 0, 3));
        }
        ImGui::SameLine();
        ImGui::PushStyleColor(ImGuiCol_Button, lab.stroke_active ? rgba_f(147, 51, 234) : rgba_f(180, 83, 9));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, rgba_f(217, 119, 6));
        if (ImGui::Button("TRIGGER STROKE (K)")) {
            lab.trigger_stroke(lab.selected_stroke);
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip(
                "Silences the selected circuit on the live ESP32-S3 SNN:\n"
                "- CX + Walk: cuts EPG/PEN/Delta7/PFL (loses compass & walking, but fast LPLC2->GF jump reflex stays intact)\n"
                "- Escape Reflex: cuts LPLC2 + GF (blind to looms / cannot jump -> STRUCK)\n"
                "- Ring Collapse: cuts Delta7 + ER (disinhibited compass ataxia)\n"
                "- Massive Total: cuts all 7 circuits (collapse + no jump)");
        }
        ImGui::PopStyleColor(2);
        ImGui::SameLine();
        ImGui::PushStyleColor(ImGuiCol_Button, rgba_f(21, 128, 61));
        if (ImGui::Button("Recover (J)", ImVec2(-1.0f, 0.0f))) {
            lab.recover_stroke();
        }
        ImGui::PopStyleColor();

        ImVec2 vp_avail = ImGui::GetContentRegionAvail();
        int fb_w = std::max(64, static_cast<int>(vp_avail.x * dpi_scale));
        int fb_h = std::max(64, static_cast<int>(vp_avail.y * dpi_scale));
        viewports.render_arena(lab, fb_w, fb_h);

        ImVec2 img_p0 = ImGui::GetCursorScreenPos();
        ImGui::Image((ImTextureID)(intptr_t)viewports.arena_texture(), vp_avail, ImVec2(0, 1), ImVec2(1, 0));

        // HUD Overlays on Arena canvas
        ImDrawList* dl = ImGui::GetWindowDrawList();
        if (lab.stroke_active) {
            const char* s_msg = lab.stroke_status.empty() ? "STROKE ACTIVE" : lab.stroke_status.c_str();
            ImVec2 st_sz = ImGui::CalcTextSize(s_msg);
            ImVec2 sb0(img_p0.x + 8.0f, img_p0.y + vp_avail.y - 30.0f);
            ImVec2 sb1(sb0.x + st_sz.x + 18.0f, sb0.y + 24.0f);
            dl->AddRectFilled(sb0, sb1, rgba(92, 16, 28, 225), 5.0f);
            dl->AddRect(sb0, sb1, rgba(248, 113, 113, 240), 5.0f, 0, 1.4f);
            dl->AddText(ImVec2(sb0.x + 9.0f, sb0.y + 5.0f), rgba(254, 202, 202, 255), s_msg);
        }
        if (lab.predator.active) {
            float loom_pct = static_cast<float>(lab.predator.loom_u16) / 65535.0f;
            ImVec2 box_p1(img_p0.x + 250.0f, img_p0.y + 44.0f);
            dl->AddRectFilled(ImVec2(img_p0.x + 8.0f, img_p0.y + 8.0f), box_p1, rgba(30, 10, 15, 215), 5.0f);
            dl->AddRect(ImVec2(img_p0.x + 8.0f, img_p0.y + 8.0f), box_p1, rgba(239, 68, 68, 220), 5.0f);
            char threat_buf[96];
            std::snprintf(threat_buf, sizeof(threat_buf), "PREDATOR %+.0f° | TTC %.0f ms | Loom %.0f%%",
                          lab.predator.attack_angle_deg, lab.predator.ttc_ms, loom_pct * 100.0f);
            dl->AddText(ImVec2(img_p0.x + 16.0f, img_p0.y + 13.0f), rgba(254, 202, 202, 255), threat_buf);
            dl->AddRectFilled(ImVec2(img_p0.x + 16.0f, img_p0.y + 32.0f),
                              ImVec2(img_p0.x + 16.0f + 224.0f * loom_pct, img_p0.y + 38.0f),
                              rgba(239, 68, 68, 255), 2.0f);
        }

        if (lab.outcome_banner_timer > 0.0f && !lab.outcome_banner.empty()) {
            ImVec2 ts = ImGui::CalcTextSize(lab.outcome_banner.c_str());
            float cx = img_p0.x + vp_avail.x * 0.5f;
            ImVec2 b0(cx - ts.x * 0.5f - 16.0f, img_p0.y + 12.0f);
            ImVec2 b1(cx + ts.x * 0.5f + 16.0f, img_p0.y + 38.0f);
            ImU32 bg = lab.outcome_banner_evaded ? rgba(16, 78, 42, 235) : rgba(127, 29, 29, 235);
            ImU32 bd = lab.outcome_banner_evaded ? rgba(52, 211, 153, 255) : rgba(248, 113, 113, 255);
            dl->AddRectFilled(b0, b1, bg, 6.0f);
            dl->AddRect(b0, b1, bd, 6.0f, 0, 1.5f);
            dl->AddText(ImVec2(cx - ts.x * 0.5f, img_p0.y + 18.0f), rgba(255, 255, 255, 255), lab.outcome_banner.c_str());
        }
    }
    ImGui::EndChild();

    ImGui::SameLine();

    if (ImGui::BeginChild("##brain_panel", ImVec2(right_stage_w, top_h), ImGuiChildFlags_Border)) {
        draw_section_label("3D CONNECTOME");
        ImGui::SameLine();
        ImGui::TextDisabled("(%zuN)", lab.neurons.size());
        ImGui::SameLine();

        const char* foci[] = {"All", "Compass", "Escape", "Steering"};
        for (int f = 0; f < 4; f++) {
            if (f > 0) ImGui::SameLine();
            bool sel = (lab.circuit_filter == f);
            if (sel) ImGui::PushStyleColor(ImGuiCol_Button, rgba_f(2, 132, 199));
            if (ImGui::SmallButton(foci[f])) lab.circuit_filter = f;
            if (sel) ImGui::PopStyleColor();
        }
        ImGui::SameLine();
        ImGui::Checkbox("Tracts", &lab.show_tracts);
        ImGui::SameLine();
        ImGui::Checkbox("Orbit", &lab.brain_auto_orbit);
        ImGui::SameLine();
        if (ImGui::SmallButton("Reset")) {
            lab.brain_yaw_deg = 18.0f;
            lab.brain_pitch_deg = 12.0f;
            lab.brain_zoom = 1.0f;
            lab.brain_pan_x = 0.0f;
            lab.brain_pan_y = 0.0f;
            lab.brain_auto_orbit = true;
        }

        // Row 2: Eye-level stop-orbit preset + deep Zoom/Pan controls for inspecting tracts & neurons
        if (ImGui::SmallButton("Level")) {
            lab.brain_yaw_deg = 0.0f;
            lab.brain_pitch_deg = 0.0f;
            lab.brain_pan_x = 0.0f;
            lab.brain_pan_y = 0.0f;
            lab.brain_auto_orbit = false;
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Stop orbiting and snap camera straight eye-level");
        ImGui::SameLine();
        if (ImGui::SmallButton("Zoom CX")) {
            lab.brain_yaw_deg = 0.0f;
            lab.brain_pitch_deg = 6.0f;
            lab.brain_pan_x = 0.0f;
            lab.brain_pan_y = -0.15f;
            lab.brain_zoom = 4.6f;
            lab.brain_auto_orbit = false;
            lab.show_tracts = true;
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Stop orbit & zoom deep into Central Complex tracts & neurons");
        ImGui::SameLine();
        if (ImGui::SmallButton(" - ")) {
            lab.brain_zoom = std::clamp(lab.brain_zoom * 0.78f, 0.45f, 10.0f);
        }
        ImGui::SameLine();
        ImGui::SetNextItemWidth(135.0f);
        ImGui::SliderFloat("Zoom##brain_z", &lab.brain_zoom, 0.45f, 10.0f, "%.2fx");
        ImGui::SameLine();
        if (ImGui::SmallButton(" + ")) {
            lab.brain_zoom = std::clamp(lab.brain_zoom * 1.28f, 0.45f, 10.0f);
        }
        ImGui::SameLine();
        ImGui::TextDisabled("Pan (%.1f,%.1f)", lab.brain_pan_x, lab.brain_pan_y);

        // Leave bottom strip for the 7 ablation lesion buttons
        float lesion_bar_h = 30.0f;
        ImVec2 vp_avail = ImGui::GetContentRegionAvail();
        float img_h = std::max(64.0f, vp_avail.y - lesion_bar_h - 4.0f);
        ImVec2 img_size(vp_avail.x, img_h);

        int fb_w = std::max(64, static_cast<int>(img_size.x * dpi_scale));
        int fb_h = std::max(64, static_cast<int>(img_size.y * dpi_scale));
        viewports.render_brain(lab, fb_w, fb_h);

        ImVec2 img_p0 = ImGui::GetCursorScreenPos();
        ImGui::Image((ImTextureID)(intptr_t)viewports.brain_texture(), img_size, ImVec2(0, 1), ImVec2(1, 0));

        // Capture orbit (left drag), pan (right drag or Shift+left drag), deep wheel zoom, & click-to-lesion
        ImGui::SetCursorScreenPos(img_p0);
        ImGui::InvisibleButton("##brain_orbit_hit", img_size, ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight);
        static bool brain_dragged = false;
        if (ImGui::IsItemActivated()) {
            brain_dragged = false;
        }
        if (ImGui::IsItemActive()) {
            ImVec2 delta = ImGui::GetIO().MouseDelta;
            if (ImGui::IsMouseDragging(ImGuiMouseButton_Left, 4.0f) ||
                ImGui::IsMouseDragging(ImGuiMouseButton_Right, 4.0f)) {
                brain_dragged = true;
            }
            bool pan_mode = ImGui::IsMouseDragging(ImGuiMouseButton_Right) ||
                            (ImGui::IsMouseDragging(ImGuiMouseButton_Left) && ImGui::GetIO().KeyShift);
            if (pan_mode) {
                float pan_scale = 0.0085f / std::max(0.45f, lab.brain_zoom);
                lab.brain_pan_x = std::clamp(lab.brain_pan_x + delta.x * pan_scale, -2.5f, 2.5f);
                lab.brain_pan_y = std::clamp(lab.brain_pan_y + delta.y * pan_scale, -2.5f, 2.5f);
            } else if (ImGui::IsMouseDragging(ImGuiMouseButton_Left)) {
                lab.brain_yaw_deg += delta.x * 0.45f;
                lab.brain_pitch_deg = std::clamp(lab.brain_pitch_deg + delta.y * 0.35f, -75.0f, 75.0f);
                lab.brain_auto_orbit = false;
            }
        }

        auto role_to_group_idx = [&](uint8_t role) -> int {
            const char* target = nullptr;
            if (role == SF_ROLE_EPG) target = "EPG";
            else if (role == SF_ROLE_PEN) target = "PEN";
            else if (role == SF_ROLE_DELTA7) target = "Delta7";
            else if (role == SF_ROLE_LPLC2) target = "LPLC2";
            else if (role == SF_ROLE_GF) target = "GF";
            else if (role == SF_ROLE_PFL_L || role == SF_ROLE_PFL_R) target = "PFL";
            if (!target) return -1;
            for (size_t i = 0; i < lab.ablation_groups.size(); i++) {
                if (lab.ablation_groups[i].name == target) return static_cast<int>(i);
            }
            return -1;
        };

        int hovered_neuron = -1;
        if (ImGui::IsItemHovered() && img_size.x > 4.0f && img_size.y > 4.0f) {
            if (ImGui::GetIO().MouseWheel != 0.0f) {
                lab.brain_zoom = std::clamp(lab.brain_zoom * (1.0f + ImGui::GetIO().MouseWheel * 0.12f), 0.45f, 10.0f);
            }
            ImVec2 mp = ImGui::GetIO().MousePos;
            float ndc_x = ((mp.x - img_p0.x) / img_size.x) * 2.0f - 1.0f;
            float ndc_y = 1.0f - ((mp.y - img_p0.y) / img_size.y) * 2.0f;
            hovered_neuron = viewports.pick_brain_neuron(lab, ndc_x, ndc_y);
            if (hovered_neuron >= 0 && static_cast<size_t>(hovered_neuron) < lab.neurons.size()) {
                int gi = role_to_group_idx(lab.neurons[hovered_neuron].role);
                if (gi >= 0) {
                    const auto& ag = lab.ablation_groups[gi];
                    const auto& lm = lesion_meta(ag.name);
                    ImGui::SetTooltip("Click cell to %s %s (%u cells)\n%s\n%s\n%s",
                                      ag.ablated ? "restore" : "stroke/lesion",
                                      ag.name.c_str(), ag.neuron_count,
                                      lm.title, lm.controls, lm.effect);
                }
            }
        }
        if (ImGui::IsItemDeactivated() && !brain_dragged && hovered_neuron >= 0) {
            int gi = role_to_group_idx(lab.neurons[hovered_neuron].role);
            if (gi >= 0) {
                lab.toggle_ablation(static_cast<size_t>(gi));
            }
        }

        // Role Legend overlay in top-left of brain canvas
        ImDrawList* dl = ImGui::GetWindowDrawList();
        struct LegItem { const char* name; ImU32 col; };
        const LegItem legend[] = {
            {"EPG", rgba(56, 211, 255)},
            {"PEN", rgba(192, 132, 252)},
            {"d7",  rgba(250, 204, 21)},
            {"LPLC2", rgba(251, 146, 60)},
            {"GF",  rgba(245, 75, 225)},
            {"PFL", rgba(52, 211, 153)},
        };
        float lx = img_p0.x + 10.0f;
        float ly = img_p0.y + 8.0f;
        dl->AddRectFilled(ImVec2(lx - 4.0f, ly - 3.0f), ImVec2(lx + 275.0f, ly + 17.0f), rgba(10, 14, 24, 195), 4.0f);
        for (const auto& item : legend) {
            dl->AddCircleFilled(ImVec2(lx + 5.0f, ly + 7.0f), 3.5f, item.col);
            dl->AddText(ImVec2(lx + 11.0f, ly), item.col, item.name);
            lx += ImGui::CalcTextSize(item.name).x + 18.0f;
        }
        char cam_buf[96];
        std::snprintf(cam_buf, sizeof(cam_buf), "Click Cell:Lesion | Orbit/Pan | Zoom (%.2fx)", lab.brain_zoom);
        float cam_w = ImGui::CalcTextSize(cam_buf).x;
        dl->AddText(ImVec2(img_p0.x + img_size.x - cam_w - 10.0f, img_p0.y + 8.0f), rgba(148, 163, 184, 190), cam_buf);
        if (lab.stroke_active) {
            const char* inf_txt = "X = STROKED DEAD CELLS / SEVERED AXONS";
            float inf_w = ImGui::CalcTextSize(inf_txt).x;
            dl->AddRectFilled(ImVec2(img_p0.x + 10.0f, img_p0.y + img_size.y - 24.0f),
                              ImVec2(img_p0.x + 22.0f + inf_w, img_p0.y + img_size.y - 6.0f),
                              rgba(110, 14, 24, 215), 4.0f);
            dl->AddText(ImVec2(img_p0.x + 16.0f, img_p0.y + img_size.y - 22.0f),
                        rgba(254, 202, 202, 255), inf_txt);
        }

        // Lesion controls bar (all 7 compiled ablation groups + Restore All)
        ImGui::TextDisabled("Lesions:");
        for (size_t i = 0; i < lab.ablation_groups.size(); i++) {
            ImGui::SameLine();
            const auto& g = lab.ablation_groups[i];
            const bool was_ablated = g.ablated;
            if (was_ablated) {
                ImGui::PushStyleColor(ImGuiCol_Button, rgba_f(185, 28, 28));
                ImGui::PushStyleColor(ImGuiCol_ButtonHovered, rgba_f(220, 38, 38));
            }
            char blabel[48];
            std::snprintf(blabel, sizeof(blabel), was_ablated ? "[X] %s##abl_%zu" : "%s##abl_%zu", g.name.c_str(), i);
            if (ImGui::SmallButton(blabel)) {
                lab.toggle_ablation(i);
            }
            if (ImGui::IsItemHovered()) {
                const auto& lm = lesion_meta(g.name);
                ImGui::SetTooltip("%s (%s | %u neurons, gid=%u)\n%s\n%s\nStatus: %s",
                                  lm.title, g.name.c_str(), g.neuron_count, g.gid,
                                  lm.controls, lm.effect,
                                  lab.ablation_groups[i].ablated ? "LESIONED (click to restore)" : "Healthy (click to silence)");
            }
            if (was_ablated) ImGui::PopStyleColor(2);
        }
        ImGui::SameLine();
        if (ImGui::SmallButton("Restore All")) {
            lab.restore_all_ablations();
        }
    }
    ImGui::EndChild();

    // =========================================================================
    // BOTTOM OBSERVATORY: COMPASS | OSCILLOSCOPE + RASTER + PROFILER | LEDGER
    // =========================================================================
    float col1_w = std::max(240.0f, total_w * 0.25f);
    float col2_w = std::max(340.0f, total_w * 0.45f);
    float col3_w = std::max(260.0f, total_w - col1_w - col2_w - 12.0f);

    // Col 1: EPG Polar Compass Dial + Bilateral Optic/GF/Motor Meters
    if (ImGui::BeginChild("##compass_col", ImVec2(col1_w, bot_h), ImGuiChildFlags_Border)) {
        draw_section_label("EPG COMPASS & CIRCUITS");
        ImGui::SameLine();
        float bump_btn_x = std::max(ImGui::GetCursorPosX(), ImGui::GetCursorPosX() + ImGui::GetContentRegionAvail().x - 76.0f);
        ImGui::SetCursorPosX(bump_btn_x);
        if (ImGui::SmallButton("Clear Bump")) {
            lab.clear_compass_bump();
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Reset SNN compass membrane potential so EPG immediately re-locks onto the Sun cue (preserves lesions)");
        }
        float dial_h = std::max(106.0f, ImGui::GetContentRegionAvail().y - 126.0f);
        draw_polar_compass(lab, dial_h);

        float rel_sun = wrap_deg_ui(lab.sun_angle_deg - lab.fly_yaw_deg);
        if (lab.darkness) {
            ImGui::TextColored(rgba_f(148, 163, 184), "Cue: DARKNESS | Memory Hold");
        } else if (lab.heading_cdeg != SF_ABSENT_ANGLE_CDEG) {
            float err = wrap_deg_ui(static_cast<float>(lab.heading_cdeg) * 0.01f - rel_sun);
            ImVec4 ecol = (std::fabs(err) <= 20.0f) ? rgba_f(52, 211, 153)
                          : ((std::fabs(err) <= 45.0f) ? rgba_f(250, 204, 21) : rgba_f(248, 113, 113));
            ImGui::TextColored(ecol, "Head-Sun %+.0f° | Err %+.1f°", rel_sun, err);
        } else {
            ImGui::TextColored(rgba_f(250, 204, 21), "Head-Sun %+.0f° | Ring unlocked", rel_sun);
        }

        float lplc_l = (lab.cluster_rates[3] + lab.cluster_rates[33] + lab.cluster_rates[34]) / 3.0f;
        float lplc_r = (lab.cluster_rates[8] + lab.cluster_rates[31] + lab.cluster_rates[32]) / 3.0f;
        float gf_l = lab.cluster_rates[28];
        float gf_r = lab.cluster_rates[30];
        float pfl_l = (lab.cluster_rates[17] + lab.cluster_rates[23] + lab.cluster_rates[35]) / 3.0f;
        float pfl_r = (lab.cluster_rates[7] + lab.cluster_rates[27] + lab.cluster_rates[36]) / 3.0f;

        draw_rate_bar("LPLC2 Left", lplc_l, rgba_f(249, 115, 22));
        draw_rate_bar("LPLC2 Right", lplc_r, rgba_f(251, 146, 60));
        draw_rate_bar("GF Escape L/R", std::max(gf_l, gf_r), rgba_f(239, 68, 68),
                      (gf_l > 0.1f || gf_r > 0.1f) ? "FIRING" : "idle");

        char ml_txt[24], mr_txt[24];
        std::snprintf(ml_txt, sizeof(ml_txt), "m=%d", lab.motor_left);
        std::snprintf(mr_txt, sizeof(mr_txt), "m=%d", lab.motor_right);
        draw_rate_bar("PFL Left", pfl_l, rgba_f(16, 185, 129), ml_txt);
        draw_rate_bar("PFL Right", pfl_r, rgba_f(52, 211, 153), mr_txt);
    }
    ImGui::EndChild();

    ImGui::SameLine();

    // Col 2: Oscilloscope + Live 4800-Neuron Spike Raster + ESP32 Profiler
    if (ImGui::BeginChild("##scope_col", ImVec2(col2_w, bot_h), ImGuiChildFlags_Border)) {
        ImGui::AlignTextToFramePadding();
        draw_section_label("REAL-TIME OSCILLOSCOPE & SPIKE RASTER");
        ImGui::SameLine();
        bool trace_on = lab.live_spike_trace_enabled;
        if (ImGui::Checkbox("4800b Trace", &trace_on)) {
            lab.set_live_spike_trace(trace_on);
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Stream full 4,800-bit per-neuron spike packets from ESP32 (requires patched firmware)");
        }
        float inner_h = ImGui::GetContentRegionAvail().y;
        float scope_h = std::max(72.0f, inner_h * 0.38f);
        float raster_h = std::max(64.0f, inner_h * 0.32f);
        draw_oscilloscope(lab, scope_h);
        draw_spike_raster(lab, raster_h);
        draw_profiler_strip(lab);
    }
    ImGui::EndChild();

    ImGui::SameLine();

    // Col 3: Auto-Protocols + Predator Trial Ledger + JSONL Replay
    if (ImGui::BeginChild("##exp_col", ImVec2(col3_w, bot_h), ImGuiChildFlags_Border)) {
        draw_section_label("AUTO PROTOCOLS & ESCAPE LEDGER");
        float half_w = (ImGui::GetContentRegionAvail().x - 6.0f) * 0.5f;

        if (ImGui::Button("Escape Check", ImVec2(half_w, 0.0f))) lab.start_auto_protocol(AutoProtocol::EscapeCheck);
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Restores lesions and launches a predator loom to verify intact LPLC2->GF takeoff");
        }
        ImGui::SameLine();
        if (ImGui::Button("Cue +90/-90", ImVec2(half_w, 0.0f))) lab.start_auto_protocol(AutoProtocol::CueStep);
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Tests EPG compass landmark tracking at +90° (right) then -90° (left).\nResets the attractor bump before each angle so old memory cannot trap the needle.");
        }

        if (ImGui::Button("Darkness Hold", ImVec2(half_w, 0.0f))) lab.start_auto_protocol(AutoProtocol::DarknessHold);
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Locks compass onto +45° sun, then switches to total darkness for 2.5s to verify ring memory persistence");
        }
        ImGui::SameLine();
        if (ImGui::Button("GF 2-Cell Proof", ImVec2(half_w, 0.0f))) lab.start_auto_protocol(AutoProtocol::GfLesionProof);
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Runs predator strike before and after silencing ONLY the 2 Giant Fiber cells (proves causality)");
        }

        if (!lab.proto_report.empty()) {
            ImVec4 pcol = (lab.active_proto != AutoProtocol::None) ? rgba_f(250, 204, 21) : rgba_f(110, 231, 183);
            ImGui::TextWrapped("%s", lab.proto_report.c_str());
            if (lab.active_proto != AutoProtocol::None) {
                ImGui::SameLine();
                if (ImGui::SmallButton("Abort")) lab.active_proto = AutoProtocol::None;
            }
            (void)pcol;
        }

        // Trial summary
        int evaded_cnt = 0;
        for (const auto& tr : lab.trial_history) {
            if (tr.evaded) evaded_cnt++;
        }
        ImGui::Separator();
        ImGui::Text("Predator Trials (%zu) | Evaded: %d/%zu",
                    lab.trial_history.size(), evaded_cnt, lab.trial_history.size());

        float replay_footer_h = 54.0f;
        float tbl_h = std::max(70.0f, ImGui::GetContentRegionAvail().y - replay_footer_h - 6.0f);
        if (ImGui::BeginTable("##trials", 5, ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_ScrollY | ImGuiTableFlags_RowBg,
                              ImVec2(-1.0f, tbl_h))) {
            ImGui::TableSetupColumn("#", ImGuiTableColumnFlags_WidthFixed, 26.0f);
            ImGui::TableSetupColumn("Az°", ImGuiTableColumnFlags_WidthFixed, 38.0f);
            ImGui::TableSetupColumn("LPLC", ImGuiTableColumnFlags_WidthFixed, 42.0f);
            ImGui::TableSetupColumn("Margin", ImGuiTableColumnFlags_WidthFixed, 54.0f);
            ImGui::TableSetupColumn("Outcome", ImGuiTableColumnFlags_WidthStretch);
            ImGui::TableHeadersRow();

            for (const auto& tr : lab.trial_history) {
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                ImGui::Text("%d", tr.trial_num);
                ImGui::TableSetColumnIndex(1);
                ImGui::Text("%+.0f", tr.attack_angle_deg);
                ImGui::TableSetColumnIndex(2);
                ImGui::Text("%.0f%%", tr.peak_lplc2 * 100.0f);
                ImGui::TableSetColumnIndex(3);
                if (tr.margin_ms >= 0.0f) {
                    ImGui::Text("+%.0fms", tr.margin_ms);
                } else {
                    ImGui::TextDisabled("--");
                }
                ImGui::TableSetColumnIndex(4);
                ImGui::TextColored(tr.evaded ? rgba_f(52, 211, 153) : rgba_f(248, 113, 113),
                                   "%s", tr.note.c_str());
            }
            ImGui::EndTable();
        }

        // JSONL Replay Footer
        ImGui::Separator();
        static std::vector<std::string> cached_files;
        static double last_scan_t = -10.0;
        double now_t = ImGui::GetTime();
        if (now_t - last_scan_t > 2.0) {
            cached_files = lab.scan_replay_files();
            last_scan_t = now_t;
        }
        static int selected_file = -1;
        if (!cached_files.empty()) {
            if (selected_file >= static_cast<int>(cached_files.size())) {
                selected_file = -1;
            }
            std::string disp = "Select session log...";
            if (selected_file >= 0) {
                disp = cached_files[selected_file];
                auto slash = disp.find_last_of('/');
                if (slash != std::string::npos) disp = disp.substr(slash + 1);
            }
            ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x - 108.0f);
            if (ImGui::BeginCombo("##replay_pick", disp.c_str())) {
                for (int i = 0; i < static_cast<int>(cached_files.size()); i++) {
                    std::string fn = cached_files[i];
                    auto s = fn.find_last_of('/');
                    if (s != std::string::npos) fn = fn.substr(s + 1);
                    if (ImGui::Selectable(fn.c_str(), i == selected_file)) {
                        selected_file = i;
                        lab.load_replay_file(cached_files[i]);
                    }
                }
                ImGui::EndCombo();
            }
            ImGui::SameLine();
            ImGui::BeginDisabled(selected_file < 0);
            if (ImGui::Button("Load Log", ImVec2(-1.0f, 0.0f))) {
                lab.load_replay_file(cached_files[selected_file]);
            }
            ImGui::EndDisabled();
        } else {
            selected_file = -1;
            ImGui::TextDisabled("No saved logs in results/behavior/");
        }

        if (lab.mode == LabMode::Replay && !lab.replay_frames.empty()) {
            int idx_i = static_cast<int>(lab.replay_idx);
            int max_i = static_cast<int>(lab.replay_frames.size()) - 1;
            ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x - 115.0f);
            if (ImGui::SliderInt("##r_scrub", &idx_i, 0, std::max(0, max_i), "Frame %d")) {
                lab.replay_idx = static_cast<size_t>(std::clamp(idx_i, 0, max_i));
            }
            ImGui::SameLine();
            ImGui::SetNextItemWidth(52.0f);
            ImGui::DragFloat("##r_spd", &lab.replay_speed, 0.1f, 0.2f, 5.0f, "%.1fx");
            ImGui::SameLine();
            if (ImGui::SmallButton("USB")) lab.connect_hardware();
        }
    }
    ImGui::EndChild();

    ImGui::End();
}

}  // namespace sf_app
