#include "gl_viewports.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace sf_app {

namespace {

constexpr float kPi = 3.14159265358979323846f;

void mat4_identity(float m[16]) {
    std::fill(m, m + 16, 0.0f);
    m[0] = m[5] = m[10] = m[15] = 1.0f;
}

void mat4_mul(const float a[16], const float b[16], float out[16]) {
    float r[16];
    for (int c = 0; c < 4; c++) {
        for (int row = 0; row < 4; row++) {
            r[c * 4 + row] = a[0 * 4 + row] * b[c * 4 + 0] +
                             a[1 * 4 + row] * b[c * 4 + 1] +
                             a[2 * 4 + row] * b[c * 4 + 2] +
                             a[3 * 4 + row] * b[c * 4 + 3];
        }
    }
    std::copy(r, r + 16, out);
}

void mat4_perspective(float fov_deg, float aspect, float zn, float zf, float m[16]) {
    std::fill(m, m + 16, 0.0f);
    float f = 1.0f / std::tan((fov_deg * kPi / 180.0f) * 0.5f);
    m[0] = f / std::max(0.01f, aspect);
    m[5] = f;
    m[10] = (zf + zn) / (zn - zf);
    m[11] = -1.0f;
    m[14] = (2.0f * zf * zn) / (zn - zf);
}

void mat4_look_at(float ex, float ey, float ez, float cx, float cy, float cz, float m[16]) {
    float fx = cx - ex, fy = cy - ey, fz = cz - ez;
    float fl = std::sqrt(fx * fx + fy * fy + fz * fz);
    fx /= fl; fy /= fl; fz /= fl;

    float ux = 0.0f, uy = 1.0f, uz = 0.0f;
    float sx = fy * uz - fz * uy;
    float sy = fz * ux - fx * uz;
    float sz = fx * uy - fy * ux;
    float sl = std::sqrt(sx * sx + sy * sy + sz * sz);
    sx /= sl; sy /= sl; sz /= sl;

    float vx = sy * fz - sz * fy;
    float vy = sz * fx - sx * fz;
    float vz = sx * fy - sy * fx;

    mat4_identity(m);
    m[0] = sx;  m[4] = sy;  m[8]  = sz;  m[12] = -(sx * ex + sy * ey + sz * ez);
    m[1] = vx;  m[5] = vy;  m[9]  = vz;  m[13] = -(vx * ex + vy * ey + vz * ez);
    m[2] = -fx; m[6] = -fy; m[10] = -fz; m[14] = (fx * ex + fy * ey + fz * ez);
}

void mat4_trs(float tx, float ty, float tz, float rx_deg, float ry_deg, float rz_deg, float sx, float sy, float sz, float out[16]) {
    float t[16]; mat4_identity(t);
    t[12] = tx; t[13] = ty; t[14] = tz;

    auto rot_y = [&](float deg, float r[16]) {
        mat4_identity(r);
        float a = deg * kPi / 180.0f;
        r[0] = std::cos(a); r[8] = std::sin(a);
        r[2] = -std::sin(a); r[10] = std::cos(a);
    };
    auto rot_x = [&](float deg, float r[16]) {
        mat4_identity(r);
        float a = deg * kPi / 180.0f;
        r[5] = std::cos(a); r[9] = -std::sin(a);
        r[6] = std::sin(a); r[10] = std::cos(a);
    };
    auto rot_z = [&](float deg, float r[16]) {
        mat4_identity(r);
        float a = deg * kPi / 180.0f;
        r[0] = std::cos(a); r[4] = -std::sin(a);
        r[1] = std::sin(a); r[5] = std::cos(a);
    };

    float ry[16], rx[16], rz[16], s[16];
    rot_y(ry_deg, ry);
    rot_x(rx_deg, rx);
    rot_z(rz_deg, rz);
    mat4_identity(s);
    s[0] = sx; s[5] = sy; s[10] = sz;

    float a[16], b[16], c[16];
    mat4_mul(t, ry, a);
    mat4_mul(a, rx, b);
    mat4_mul(b, rz, c);
    mat4_mul(c, s, out);
}

GLuint compile_program(const char* vs_src, const char* fs_src) {
    auto compile = [](GLenum type, const char* src) -> GLuint {
        GLuint sh = glCreateShader(type);
        glShaderSource(sh, 1, &src, nullptr);
        glCompileShader(sh);
        GLint ok = 0;
        glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
        if (!ok) {
            char log[512];
            glGetShaderInfoLog(sh, sizeof(log), nullptr, log);
            std::fprintf(stderr, "GL shader error: %s\n", log);
        }
        return sh;
    };
    GLuint vs = compile(GL_VERTEX_SHADER, vs_src);
    GLuint fs = compile(GL_FRAGMENT_SHADER, fs_src);
    GLuint prog = glCreateProgram();
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    glLinkProgram(prog);
    glDeleteShader(vs);
    glDeleteShader(fs);
    return prog;
}

std::array<float, 4> base_role_color(uint8_t role) {
    switch (role) {
        case SF_ROLE_EPG:    return {0.08f, 0.45f, 0.72f, 0.48f};  // Cyan
        case SF_ROLE_PEN:    return {0.46f, 0.24f, 0.72f, 0.45f};  // Violet
        case SF_ROLE_DELTA7: return {0.65f, 0.50f, 0.08f, 0.45f};  // Gold
        case SF_ROLE_PFL_L:  return {0.08f, 0.55f, 0.36f, 0.48f};  // Emerald
        case SF_ROLE_PFL_R:  return {0.10f, 0.62f, 0.42f, 0.48f};  // Emerald
        case SF_ROLE_LPLC2:  return {0.72f, 0.34f, 0.10f, 0.48f};  // Orange
        case SF_ROLE_GF:     return {0.96f, 0.24f, 0.85f, 0.94f};  // Electric Magenta (distinct from dead red)
        default:             return {0.14f, 0.22f, 0.38f, 0.06f};  // Subtle background atlas
    }
}

std::array<float, 4> active_role_color(uint8_t role) {
    switch (role) {
        case SF_ROLE_EPG:    return {0.22f, 0.88f, 1.00f, 1.00f};  // Bright EPG cyan
        case SF_ROLE_PEN:    return {0.75f, 0.52f, 0.99f, 1.00f};  // Bright PEN purple
        case SF_ROLE_DELTA7: return {0.98f, 0.82f, 0.14f, 1.00f};  // Bright Delta7 gold
        case SF_ROLE_PFL_L:  return {0.20f, 0.88f, 0.62f, 1.00f};  // Bright PFL emerald
        case SF_ROLE_PFL_R:  return {0.32f, 0.96f, 0.72f, 1.00f};  // Bright PFL emerald
        case SF_ROLE_LPLC2:  return {1.00f, 0.56f, 0.18f, 1.00f};  // Bright LPLC2 orange
        case SF_ROLE_GF:     return {1.00f, 0.78f, 1.00f, 1.00f};  // Glowing Magenta-White GF
        default:             return {0.22f, 0.38f, 0.66f, 0.26f};  // Keep OTHER subtle so core circuits stand out
    }
}

}  // namespace

void GlFbo::ensure_size(int w, int h) {
    w = std::max(64, w);
    h = std::max(64, h);
    if (fbo != 0 && width == w && height == h) return;
    destroy();
    width = w;
    height = h;

    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);

    glGenTextures(1, &color_tex);
    glBindTexture(GL_TEXTURE_2D, color_tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, color_tex, 0);

    glGenRenderbuffers(1, &depth_rbo);
    glBindRenderbuffer(GL_RENDERBUFFER, depth_rbo);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8, w, h);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, depth_rbo);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

void GlFbo::destroy() {
    if (depth_rbo) { glDeleteRenderbuffers(1, &depth_rbo); depth_rbo = 0; }
    if (color_tex) { glDeleteTextures(1, &color_tex); color_tex = 0; }
    if (fbo) { glDeleteFramebuffers(1, &fbo); fbo = 0; }
}

GlViewports::~GlViewports() {
    arena_fbo_.destroy();
    brain_fbo_.destroy();
    if (mesh_prog_) glDeleteProgram(mesh_prog_);
    if (line_prog_) glDeleteProgram(line_prog_);
    if (point_prog_) glDeleteProgram(point_prog_);
    if (dyn_line_vao_) glDeleteVertexArrays(1, &dyn_line_vao_);
    if (dyn_line_vbo_) glDeleteBuffers(1, &dyn_line_vbo_);
    if (brain_vao_) glDeleteVertexArrays(1, &brain_vao_);
    if (brain_vbo_) glDeleteBuffers(1, &brain_vbo_);
}

bool GlViewports::init(const LabState& lab) {
    static const char* kMeshVS = R"(
        #version 150 core
        in vec3 aPos;
        in vec3 aNorm;
        uniform mat4 uMVP;
        uniform mat4 uModel;
        out vec3 vNorm;
        void main() {
            vNorm = mat3(uModel) * aNorm;
            gl_Position = uMVP * vec4(aPos, 1.0);
        }
    )";
    static const char* kMeshFS = R"(
        #version 150 core
        in vec3 vNorm;
        uniform vec4 uColor;
        uniform int uUnlit;
        out vec4 FragColor;
        void main() {
            if (uUnlit != 0) {
                FragColor = uColor;
                return;
            }
            vec3 n = normalize(vNorm);
            vec3 l1 = normalize(vec3(0.45, 0.85, 0.35));
            vec3 l2 = normalize(vec3(-0.6, 0.3, -0.7));
            float diff = max(dot(n, l1), 0.0) * 0.72 + max(dot(n, l2), 0.0) * 0.22;
            float amb = 0.28;
            FragColor = vec4(uColor.rgb * min(1.15, amb + diff), uColor.a);
        }
    )";

    static const char* kLineVS = R"(
        #version 150 core
        in vec3 aPos;
        in vec4 aCol;
        uniform mat4 uMVP;
        out vec4 vCol;
        void main() {
            vCol = aCol;
            gl_Position = uMVP * vec4(aPos, 1.0);
        }
    )";
    static const char* kLineFS = R"(
        #version 150 core
        in vec4 vCol;
        out vec4 FragColor;
        void main() {
            FragColor = vCol;
        }
    )";

    static const char* kPointVS = R"(
        #version 150 core
        in vec3 aPos;
        in vec4 aCol;
        in float aSize;
        uniform mat4 uMVP;
        uniform float uScale;
        out vec4 vCol;
        void main() {
            vCol = aCol;
            gl_Position = uMVP * vec4(aPos, 1.0);
            gl_PointSize = clamp(aSize * uScale / max(0.32, gl_Position.w * 0.16), 2.5, 42.0);
        }
    )";
    static const char* kPointFS = R"(
        #version 150 core
        in vec4 vCol;
        out vec4 FragColor;
        void main() {
            vec2 d = gl_PointCoord * 2.0 - vec2(1.0);
            float r2 = dot(d, d);
            if (r2 > 1.0) discard;
            float halo = pow(1.0 - r2, 1.65);
            float core = smoothstep(0.35, 0.0, r2) * 0.30;
            FragColor = vec4(vCol.rgb + vec3(core * vCol.a), vCol.a * halo);
        }
    )";

    mesh_prog_ = compile_program(kMeshVS, kMeshFS);
    mesh_u_mvp_ = glGetUniformLocation(mesh_prog_, "uMVP");
    mesh_u_model_ = glGetUniformLocation(mesh_prog_, "uModel");
    mesh_u_color_ = glGetUniformLocation(mesh_prog_, "uColor");
    mesh_u_unlit_ = glGetUniformLocation(mesh_prog_, "uUnlit");

    line_prog_ = compile_program(kLineVS, kLineFS);
    line_u_mvp_ = glGetUniformLocation(line_prog_, "uMVP");

    point_prog_ = compile_program(kPointVS, kPointFS);
    point_u_mvp_ = glGetUniformLocation(point_prog_, "uMVP");
    point_u_scale_ = glGetUniformLocation(point_prog_, "uScale");

    glGenVertexArrays(1, &dyn_line_vao_);
    glBindVertexArray(dyn_line_vao_);
    glGenBuffers(1, &dyn_line_vbo_);
    glBindBuffer(GL_ARRAY_BUFFER, dyn_line_vbo_);
    glBufferData(GL_ARRAY_BUFFER, 128 * 1024, nullptr, GL_DYNAMIC_DRAW);
    GLint loc_p = glGetAttribLocation(line_prog_, "aPos");
    GLint loc_c = glGetAttribLocation(line_prog_, "aCol");
    glEnableVertexAttribArray(loc_p);
    glVertexAttribPointer(loc_p, 3, GL_FLOAT, GL_FALSE, 7 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(loc_c);
    glVertexAttribPointer(loc_c, 4, GL_FLOAT, GL_FALSE, 7 * sizeof(float), (void*)(3 * sizeof(float)));
    glBindVertexArray(0);

    build_primitives();
    build_brain_buffers(lab);
    return true;
}

void GlViewports::build_primitives() {
    auto upload = [&](GlMesh& gm, const std::vector<VertexPCN>& verts) {
        glGenVertexArrays(1, &gm.vao);
        glBindVertexArray(gm.vao);
        glGenBuffers(1, &gm.vbo);
        glBindBuffer(GL_ARRAY_BUFFER, gm.vbo);
        glBufferData(GL_ARRAY_BUFFER, verts.size() * sizeof(VertexPCN), verts.data(), GL_STATIC_DRAW);
        GLint lp = glGetAttribLocation(mesh_prog_, "aPos");
        GLint ln = glGetAttribLocation(mesh_prog_, "aNorm");
        glEnableVertexAttribArray(lp);
        glVertexAttribPointer(lp, 3, GL_FLOAT, GL_FALSE, sizeof(VertexPCN), (void*)0);
        glEnableVertexAttribArray(ln);
        glVertexAttribPointer(ln, 3, GL_FLOAT, GL_FALSE, sizeof(VertexPCN), (void*)(3 * sizeof(float)));
        glBindVertexArray(0);
        gm.vertex_count = static_cast<GLsizei>(verts.size());
    };

    // Unit cube [-0.5, 0.5]
    {
        std::vector<VertexPCN> v;
        auto face = [&](float nx, float ny, float nz,
                        float ax, float ay, float az,
                        float bx, float by, float bz,
                        float cx, float cy, float cz,
                        float dx, float dy, float dz) {
            v.push_back({ax,ay,az,nx,ny,nz}); v.push_back({bx,by,bz,nx,ny,nz}); v.push_back({cx,cy,cz,nx,ny,nz});
            v.push_back({ax,ay,az,nx,ny,nz}); v.push_back({cx,cy,cz,nx,ny,nz}); v.push_back({dx,dy,dz,nx,ny,nz});
        };
        face(0,0,1,  -0.5f,-0.5f,0.5f,  0.5f,-0.5f,0.5f,  0.5f,0.5f,0.5f,  -0.5f,0.5f,0.5f);
        face(0,0,-1,  0.5f,-0.5f,-0.5f,-0.5f,-0.5f,-0.5f,-0.5f,0.5f,-0.5f, 0.5f,0.5f,-0.5f);
        face(1,0,0,   0.5f,-0.5f,0.5f,  0.5f,-0.5f,-0.5f, 0.5f,0.5f,-0.5f, 0.5f,0.5f,0.5f);
        face(-1,0,0, -0.5f,-0.5f,-0.5f,-0.5f,-0.5f,0.5f, -0.5f,0.5f,0.5f, -0.5f,0.5f,-0.5f);
        face(0,1,0,  -0.5f,0.5f,0.5f,   0.5f,0.5f,0.5f,   0.5f,0.5f,-0.5f, -0.5f,0.5f,-0.5f);
        face(0,-1,0, -0.5f,-0.5f,-0.5f, 0.5f,-0.5f,-0.5f, 0.5f,-0.5f,0.5f, -0.5f,-0.5f,0.5f);
        upload(cube_mesh_, v);
    }

    // Unit sphere radius 0.5
    {
        std::vector<VertexPCN> v;
        const int stacks = 14, slices = 20;
        for (int i = 0; i < stacks; i++) {
            float t0 = kPi * i / stacks, t1 = kPi * (i + 1) / stacks;
            for (int j = 0; j < slices; j++) {
                float p0 = 2.0f * kPi * j / slices, p1 = 2.0f * kPi * (j + 1) / slices;
                auto pt = [](float t, float p) -> VertexPCN {
                    float nx = std::sin(t) * std::cos(p);
                    float ny = std::cos(t);
                    float nz = std::sin(t) * std::sin(p);
                    return {nx * 0.5f, ny * 0.5f, nz * 0.5f, nx, ny, nz};
                };
                VertexPCN a = pt(t0, p0), b = pt(t1, p0), c = pt(t1, p1), d = pt(t0, p1);
                v.push_back(a); v.push_back(b); v.push_back(c);
                v.push_back(a); v.push_back(c); v.push_back(d);
            }
        }
        upload(sphere_mesh_, v);
    }

    // Unit XZ disc radius 0.5 at y=0
    {
        std::vector<VertexPCN> v;
        const int segs = 64;
        for (int i = 0; i < segs; i++) {
            float a0 = 2.0f * kPi * i / segs;
            float a1 = 2.0f * kPi * (i + 1) / segs;
            v.push_back({0, 0, 0, 0, 1, 0});
            v.push_back({0.5f * std::sin(a0), 0, 0.5f * std::cos(a0), 0, 1, 0});
            v.push_back({0.5f * std::sin(a1), 0, 0.5f * std::cos(a1), 0, 1, 0});
        }
        upload(disc_mesh_, v);
    }
}

void GlViewports::build_brain_buffers(const LabState& lab) {
    ordered_ids_.clear();
    n_bg_ = 0;
    n_fg_ = 0;
    for (size_t i = 0; i < lab.neurons.size(); i++) {
        if (lab.neurons[i].role == SF_ROLE_OTHER) {
            ordered_ids_.push_back(static_cast<uint32_t>(i));
            n_bg_++;
        }
    }
    for (size_t i = 0; i < lab.neurons.size(); i++) {
        if (lab.neurons[i].role != SF_ROLE_OTHER) {
            ordered_ids_.push_back(static_cast<uint32_t>(i));
            n_fg_++;
        }
    }
    brain_point_count_ = ordered_ids_.size();
    brain_cpu_buf_.resize(brain_point_count_);

    glGenVertexArrays(1, &brain_vao_);
    glBindVertexArray(brain_vao_);
    glGenBuffers(1, &brain_vbo_);
    glBindBuffer(GL_ARRAY_BUFFER, brain_vbo_);
    glBufferData(GL_ARRAY_BUFFER, brain_point_count_ * sizeof(BrainGpuVertex), nullptr, GL_DYNAMIC_DRAW);

    GLint lp = glGetAttribLocation(point_prog_, "aPos");
    GLint lc = glGetAttribLocation(point_prog_, "aCol");
    GLint ls = glGetAttribLocation(point_prog_, "aSize");
    glEnableVertexAttribArray(lp);
    glVertexAttribPointer(lp, 3, GL_FLOAT, GL_FALSE, sizeof(BrainGpuVertex), (void*)offsetof(BrainGpuVertex, x));
    glEnableVertexAttribArray(lc);
    glVertexAttribPointer(lc, 4, GL_FLOAT, GL_FALSE, sizeof(BrainGpuVertex), (void*)offsetof(BrainGpuVertex, r));
    glEnableVertexAttribArray(ls);
    glVertexAttribPointer(ls, 1, GL_FLOAT, GL_FALSE, sizeof(BrainGpuVertex), (void*)offsetof(BrainGpuVertex, size));
    glBindVertexArray(0);
}

void GlViewports::draw_mesh(const GlMesh& m, const float vp[16], const float model[16], float r, float g, float b, float a, bool unlit) {
    float mvp[16];
    mat4_mul(vp, model, mvp);
    glUseProgram(mesh_prog_);
    glUniformMatrix4fv(mesh_u_mvp_, 1, GL_FALSE, mvp);
    glUniformMatrix4fv(mesh_u_model_, 1, GL_FALSE, model);
    glUniform4f(mesh_u_color_, r, g, b, a);
    glUniform1i(mesh_u_unlit_, unlit ? 1 : 0);
    glBindVertexArray(m.vao);
    glDrawArrays(GL_TRIANGLES, 0, m.vertex_count);
}

void GlViewports::render_arena(const LabState& lab, int width, int height) {
    arena_fbo_.ensure_size(width, height);
    glBindFramebuffer(GL_FRAMEBUFFER, arena_fbo_.fbo);
    glViewport(0, 0, arena_fbo_.width, arena_fbo_.height);
    glEnable(GL_DEPTH_TEST);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glClearColor(0.039f, 0.055f, 0.086f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    float aspect = static_cast<float>(arena_fbo_.width) / static_cast<float>(arena_fbo_.height);
    float proj[16], view[16], vp[16];
    mat4_perspective(42.0f, aspect, 0.1f, 50.0f, proj);
    mat4_look_at(0.0f, 3.35f, -5.75f, 0.0f, -0.25f, 0.0f, view);
    mat4_mul(proj, view, vp);

    float model[16];
    // Arena floor disc
    mat4_trs(0.0f, -0.55f, 0.0f, 0, 0, 0, 4.20f, 1.0f, 4.20f, model);
    draw_mesh(disc_mesh_, vp, model, 0.08f, 0.11f, 0.17f, 1.0f, true);

    // Compass ring lines + radial spokes
    std::vector<float> lines;
    auto push_seg = [&](float x0, float y0, float z0, float x1, float y1, float z1, float r, float g, float b, float a) {
        lines.insert(lines.end(), {x0, y0, z0, r, g, b, a, x1, y1, z1, r, g, b, a});
    };
    auto push_circle = [&](float cx, float cy, float cz, float rad, float r, float g, float b, float a) {
        const int segs = 64;
        for (int i = 0; i < segs; i++) {
            float a0 = 2.0f * kPi * i / segs;
            float a1 = 2.0f * kPi * (i + 1) / segs;
            push_seg(cx + rad * std::sin(a0), cy, cz + rad * std::cos(a0),
                     cx + rad * std::sin(a1), cy, cz + rad * std::cos(a1), r, g, b, a);
        }
    };
    push_circle(0.0f, -0.545f, 0.0f, 2.10f, 0.30f, 0.58f, 0.88f, 0.90f);
    push_circle(0.0f, -0.545f, 0.0f, 1.15f, 0.18f, 0.30f, 0.45f, 0.65f);
    for (int deg = 0; deg < 360; deg += 45) {
        float rad = deg * kPi / 180.0f;
        float r0 = (deg % 90 == 0) ? 1.82f : 1.94f;
        float col_b = (deg == 0) ? 1.0f : 0.6f;
        push_seg(r0 * std::sin(rad), -0.542f, r0 * std::cos(rad),
                 2.10f * std::sin(rad), -0.542f, 2.10f * std::cos(rad),
                 deg == 0 ? 0.45f : 0.22f, deg == 0 ? 0.85f : 0.36f, col_b, 0.9f);
    }

    // Walking breadcrumb ribbon
    for (size_t i = 1; i < lab.fly_trail.size(); i++) {
        float t = static_cast<float>(i) / static_cast<float>(lab.fly_trail.size());
        const auto& p0 = lab.fly_trail[i - 1];
        const auto& p1 = lab.fly_trail[i];
        push_seg(p0[0], p0[1], p0[2], p1[0], p1[1], p1[2], 0.18f, 0.78f, 0.95f, t * 0.75f);
    }

    // Visual sun cue orb + floor beam
    if (!lab.darkness) {
        float sr = lab.sun_angle_deg * kPi / 180.0f;
        float sx = 1.98f * std::sin(sr), sz = 1.98f * std::cos(sr);
        mat4_trs(sx, 0.72f, sz, 0, 0, 0, 0.32f, 0.32f, 0.32f, model);
        draw_mesh(sphere_mesh_, vp, model, 1.0f, 0.88f, 0.32f, 1.0f, true);
        push_seg(lab.fly_x, -0.535f, lab.fly_z, sx, -0.535f, sz, 1.0f, 0.85f, 0.28f, 0.35f);
        push_seg(sx, 0.72f, sz, sx, -0.54f, sz, 1.0f, 0.85f, 0.28f, 0.25f);
    }

    // EPG Decoded Heading Arrow (centered around fly)
    if (lab.heading_cdeg != SF_ABSENT_ANGLE_CDEG && lab.heading_conf >= 0.20f) {
        float world_head_deg = lab.fly_yaw_deg + (static_cast<float>(lab.heading_cdeg) / 100.0f);
        mat4_trs(lab.fly_x, -0.52f, lab.fly_z, 0, world_head_deg, 0, 1, 1, 1, model);
        float tip_m[16], full_m[16];
        mat4_trs(0.0f, 0.0f, 0.62f, 0, 0, 0, 0.045f, 0.025f, 0.72f, tip_m);
        mat4_mul(model, tip_m, full_m);
        draw_mesh(cube_mesh_, vp, full_m, 0.15f, 0.96f, 1.0f, 1.0f, true);
        mat4_trs(0.0f, 0.0f, 1.02f, 0, 0, 0, 0.13f, 0.06f, 0.15f, tip_m);
        mat4_mul(model, tip_m, full_m);
        draw_mesh(sphere_mesh_, vp, full_m, 0.50f, 1.0f, 1.0f, 1.0f, true);
    }

    // Predator orb + strike corridor + TTC danger ring
    if (lab.predator.active) {
        float sc = std::max(0.24f, std::min(1.35f, 1.25f * lab.predator.radius / std::max(0.25f, lab.predator.distance)));
        mat4_trs(lab.predator.world_x, 0.28f, lab.predator.world_z, 0, 0, 0, sc, sc, sc, model);
        draw_mesh(sphere_mesh_, vp, model, 1.0f, 0.22f, 0.20f, 0.95f, false);
        push_seg(lab.fly_x, -0.525f, lab.fly_z, lab.predator.world_x, 0.28f, lab.predator.world_z, 1.0f, 0.30f, 0.22f, 0.78f);
        float ring_r = std::max(0.32f, std::min(1.6f, lab.predator.distance * 0.35f));
        push_circle(lab.fly_x, -0.530f, lab.fly_z, ring_r, 1.0f, 0.25f, 0.20f, 0.85f);
    }

    // Acute stroke ischemic warning halo around fly
    if (lab.stroke_active) {
        float pulse = 0.5f + 0.5f * std::sin(lab.brain_time_s * 6.5f);
        float sr = 0.44f + 0.14f * pulse;
        push_circle(lab.fly_x, -0.526f, lab.fly_z, sr, 0.98f, 0.22f + 0.25f * pulse, 0.22f, 0.85f);
        push_circle(lab.fly_x, -0.526f, lab.fly_z, sr * 1.28f, 0.90f, 0.15f, 0.45f, 0.45f);
    }

    // Drop shadow underneath fly
    float sh_s = std::max(0.20f, 0.56f - lab.fly_jump_y * 0.22f);
    mat4_trs(lab.fly_x, -0.536f, lab.fly_z, 0, 0, 0, sh_s, 1.0f, sh_s, model);
    draw_mesh(disc_mesh_, vp, model, 0.01f, 0.02f, 0.04f, 0.60f, true);

    // Drosophila articulated body with realistic stroke collapse, curl, & convulsive tremors
    float vib_x = std::sin(lab.brain_time_s * 165.0f) * 0.032f * lab.fly_tremor;
    float vib_y = std::cos(lab.brain_time_s * 210.0f) * 0.018f * lab.fly_tremor;
    float vib_z = std::sin(lab.brain_time_s * 185.0f + 1.1f) * 0.032f * lab.fly_tremor;
    float vib_roll = std::sin(lab.brain_time_s * 130.0f) * 8.5f * lab.fly_tremor;
    float vib_pitch = std::cos(lab.brain_time_s * 145.0f) * 6.5f * lab.fly_tremor;

    float fly_base[16];
    mat4_trs(lab.fly_x + vib_x,
             -0.26f + lab.fly_height_offset + lab.fly_jump_y + vib_y,
             lab.fly_z + vib_z,
             lab.fly_pitch_deg + vib_pitch,
             lab.fly_yaw_deg,
             lab.fly_roll_deg + vib_roll,
             1, 1, 1, fly_base);
    auto draw_fly_part = [&](const GlMesh& m, float tx, float ty, float tz, float rx, float ry, float rz, float sx, float sy, float sz,
                             float r, float g, float b, float a = 1.0f, bool unlit = false) {
        float loc[16], full[16];
        mat4_trs(tx, ty, tz, rx, ry, rz, sx, sy, sz, loc);
        mat4_mul(fly_base, loc, full);
        draw_mesh(m, vp, full, r, g, b, a, unlit);
    };

    // Thorax + Abdomen + 4 dark dorsal stripes
    draw_fly_part(sphere_mesh_, 0, 0.02f, 0.04f, 0, 0, 0, 0.26f, 0.22f, 0.36f, 0.76f, 0.54f, 0.30f);
    draw_fly_part(sphere_mesh_, 0, -0.02f, -0.32f, 0, 0, 0, 0.28f, 0.22f, 0.46f, 0.66f, 0.44f, 0.22f);
    for (int st = 0; st < 4; st++) {
        float z = -0.22f - st * 0.09f;
        float s = 0.27f - st * 0.036f;
        draw_fly_part(sphere_mesh_, 0, -0.01f, z, 0, 0, 0, s, 0.21f - st * 0.02f, 0.068f, 0.20f, 0.12f, 0.07f);
    }
    // Head + compound eyes + antennae
    draw_fly_part(sphere_mesh_, 0, 0.05f, 0.25f, 0, 0, 0, 0.22f, 0.20f, 0.18f, 0.68f, 0.46f, 0.26f);
    for (int side : {-1, 1}) {
        draw_fly_part(sphere_mesh_, side * 0.095f, 0.065f, 0.27f, 0, 0, 0, 0.105f, 0.115f, 0.10f, 0.88f, 0.16f, 0.16f);
        draw_fly_part(cube_mesh_, side * 0.04f, 0.09f, 0.35f, -20, side * 16, 0, 0.015f, 0.015f, 0.08f, 0.25f, 0.16f, 0.10f);

        // Rounded translucent wings (independent left/right spasm flare during strokes)
        float spasm = (side < 0) ? lab.fly_wing_spasm_l : lab.fly_wing_spasm_r;
        float w_pitch = -8.0f + (lab.wing_flare + std::abs(spasm)) * 0.35f;
        float w_yaw = side * (22.0f + lab.wing_flare) + spasm;
        draw_fly_part(disc_mesh_, side * 0.16f, 0.15f, -0.20f, w_pitch, w_yaw, side * 8.0f, 0.23f, 1.0f, 0.56f, 0.84f, 0.94f, 1.0f, 0.46f, true);

        // 3 jointed walking legs per side (curls & twitches spastically during stroke collapse)
        const float lz[3] = {0.10f, -0.03f, -0.17f};
        const float ly[3] = {32.0f, 0.0f, -32.0f};
        for (int l = 0; l < 3; l++) {
            float phase = ((l + (side < 0 ? 0 : 1)) % 2 == 0) ? 0.0f : kPi;
            float stride = (lab.fly_jump_y <= 0.02f && lab.walk_enabled && lab.fly_leg_curl < 0.2f)
                               ? std::sin(lab.gait_phase + phase) * 0.04f
                               : 0.0f;
            float twitch = std::sin(lab.brain_time_s * 62.0f + l * 1.7f + side) * 18.0f * lab.fly_tremor;
            float fem_rz = side * (-44.0f + 56.0f * lab.fly_leg_curl) + twitch;
            float tib_rz = side * (-12.0f + 78.0f * lab.fly_leg_curl) - twitch * 1.3f;
            float tib_x = side * (0.23f - 0.08f * lab.fly_leg_curl);
            float tib_y = -0.21f + 0.09f * lab.fly_leg_curl;
            draw_fly_part(cube_mesh_, side * 0.17f, -0.11f, lz[l] + stride, 0, side * ly[l], fem_rz, 0.022f, 0.15f, 0.022f, 0.30f, 0.19f, 0.11f);
            draw_fly_part(cube_mesh_, tib_x, tib_y, lz[l] + stride * 1.4f, 0, side * ly[l], tib_rz, 0.018f, 0.14f, 0.018f, 0.22f, 0.14f, 0.08f);
        }
    }

    // Draw line overlays last
    if (!lines.empty()) {
        glUseProgram(line_prog_);
        glUniformMatrix4fv(line_u_mvp_, 1, GL_FALSE, vp);
        glBindVertexArray(dyn_line_vao_);
        glBindBuffer(GL_ARRAY_BUFFER, dyn_line_vbo_);
        glBufferData(GL_ARRAY_BUFFER, lines.size() * sizeof(float), lines.data(), GL_DYNAMIC_DRAW);
        glDrawArrays(GL_LINES, 0, static_cast<GLsizei>(lines.size() / 7));
    }

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

void GlViewports::render_brain(const LabState& lab, int width, int height) {
    brain_fbo_.ensure_size(width, height);
    glBindFramebuffer(GL_FRAMEBUFFER, brain_fbo_.fbo);
    glViewport(0, 0, brain_fbo_.width, brain_fbo_.height);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glDisable(GL_DEPTH_TEST);
    glClearColor(0.031f, 0.043f, 0.071f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    float aspect = static_cast<float>(brain_fbo_.width) / static_cast<float>(brain_fbo_.height);
    float proj[16], view[16], rot_m[16], vp[16], mvp[16];
    mat4_perspective(40.0f, aspect, 0.05f, 40.0f, proj);
    float cam_dist = 6.2f / std::max(0.45f, lab.brain_zoom);
    mat4_look_at(lab.brain_pan_x, 0.15f + lab.brain_pan_y, -cam_dist,
                 lab.brain_pan_x, lab.brain_pan_y, 0.0f, view);
    mat4_trs(0, 0, 0, lab.brain_pitch_deg, lab.brain_yaw_deg, 0, 1, 1, 1, rot_m);
    mat4_mul(proj, view, vp);
    mat4_mul(vp, rot_m, mvp);
    std::copy(mvp, mvp + 16, last_brain_mvp_);
    has_brain_mvp_ = true;

    auto role_selected = [&](uint8_t r) -> bool {
        if (lab.circuit_filter == 0) return true;
        if (lab.circuit_filter == 1) return (r == SF_ROLE_EPG || r == SF_ROLE_PEN || r == SF_ROLE_DELTA7);
        if (lab.circuit_filter == 2) return (r == SF_ROLE_LPLC2 || r == SF_ROLE_GF);
        if (lab.circuit_filter == 3) return (r == SF_ROLE_PFL_L || r == SF_ROLE_PFL_R);
        return true;
    };

    float stroke_pulse = 0.5f + 0.5f * std::sin(lab.brain_time_s * 6.5f);

    // 1. Structural synaptic tracts, traveling flow pulses, & dead-cell infarct X-markers
    tract_cpu_buf_.clear();
    if (lab.show_tracts && !lab.tract_edges.empty() && lab.neuron_glow.size() >= lab.neurons.size()) {
        tract_cpu_buf_.reserve(lab.tract_edges.size() * 28);
        for (size_t ti = 0; ti < lab.tract_edges.size(); ti++) {
            const auto& te = lab.tract_edges[ti];
            if (lab.circuit_filter != 0 && !(role_selected(te.role_src) || role_selected(te.role_dst))) continue;
            bool src_dead = (te.src < lab.neuron_ablated.size() && lab.neuron_ablated[te.src] != 0);
            bool dst_dead = (te.dst < lab.neuron_ablated.size() && lab.neuron_ablated[te.dst] != 0);
            const auto& u = lab.neurons[te.src];
            const auto& v = lab.neurons[te.dst];
            if (src_dead || dst_dead) {
                tract_cpu_buf_.insert(tract_cpu_buf_.end(), {u.x, u.y, u.z, 0.72f, 0.10f, 0.14f, 0.26f,
                                                              v.x, v.y, v.z, 0.45f, 0.08f, 0.10f, 0.16f});
                continue;
            }
            float gs = lab.neuron_glow[te.src];
            float gd = lab.neuron_glow[te.dst];
            float g = 0.65f * gs + 0.35f * gd;
            float base_alpha = (lab.circuit_filter != 0 ? 0.10f : 0.05f) + g * 0.34f;
            auto col = active_role_color(te.role_src);
            tract_cpu_buf_.insert(tract_cpu_buf_.end(), {u.x, u.y, u.z, col[0], col[1], col[2], base_alpha,
                                                          v.x, v.y, v.z, col[0], col[1], col[2], base_alpha * 0.7f});

            // Traveling directional flow packet along active axon tracts
            if (gs > 0.06f || lab.circuit_filter != 0) {
                float phase = std::fmod(lab.brain_time_s * (0.75f + 1.35f * gs) + static_cast<float>(ti) * 0.137f, 1.0f);
                float t0 = std::max(0.0f, phase - 0.16f);
                float t1 = phase;
                float px0 = u.x + (v.x - u.x) * t0;
                float py0 = u.y + (v.y - u.y) * t0;
                float pz0 = u.z + (v.z - u.z) * t0;
                float px1 = u.x + (v.x - u.x) * t1;
                float py1 = u.y + (v.y - u.y) * t1;
                float pz1 = u.z + (v.z - u.z) * t1;
                float pa = std::min(1.0f, 0.22f + gs * 0.85f);
                float pr = std::min(1.0f, col[0] + 0.35f * gs);
                float pg = std::min(1.0f, col[1] + 0.35f * gs);
                float pb = std::min(1.0f, col[2] + 0.35f * gs);
                tract_cpu_buf_.insert(tract_cpu_buf_.end(), {px0, py0, pz0, col[0], col[1], col[2], pa * 0.25f,
                                                              px1, py1, pz1, pr, pg, pb, pa});
            }
        }
    }

    // Draw crisp pulsing crimson X-crosshairs on every stroked/ablated functional neuron
    if (lab.stroke_active && !lab.neuron_ablated.empty()) {
        float xr = 0.055f / std::sqrt(std::max(0.6f, lab.brain_zoom));
        float xa = 0.65f + 0.35f * stroke_pulse;
        for (size_t i = 0; i < lab.neurons.size() && i < lab.neuron_ablated.size(); i++) {
            if (!lab.neuron_ablated[i]) continue;
            const auto& np = lab.neurons[i];
            if (np.role == SF_ROLE_OTHER) continue;
            tract_cpu_buf_.insert(tract_cpu_buf_.end(), {
                np.x - xr, np.y - xr, np.z, 1.0f, 0.18f, 0.18f, xa,
                np.x + xr, np.y + xr, np.z, 1.0f, 0.18f, 0.18f, xa,
                np.x - xr, np.y + xr, np.z, 1.0f, 0.18f, 0.18f, xa,
                np.x + xr, np.y - xr, np.z, 1.0f, 0.18f, 0.18f, xa,
            });
        }
    }

    if (!tract_cpu_buf_.empty()) {
        glUseProgram(line_prog_);
        glUniformMatrix4fv(line_u_mvp_, 1, GL_FALSE, mvp);
        glBindVertexArray(dyn_line_vao_);
        glBindBuffer(GL_ARRAY_BUFFER, dyn_line_vbo_);
        glBufferData(GL_ARRAY_BUFFER, tract_cpu_buf_.size() * sizeof(float), tract_cpu_buf_.data(), GL_DYNAMIC_DRAW);
        glDrawArrays(GL_LINES, 0, static_cast<GLsizei>(tract_cpu_buf_.size() / 7));
    }

    // 2. Two-pass soft radial-glow neurons (4,800 single dynamic VBO upload)
    for (size_t k = 0; k < brain_point_count_; k++) {
        uint32_t idx = ordered_ids_[k];
        const auto& np = lab.neurons[idx];
        bool dead = (idx < lab.neuron_ablated.size() && lab.neuron_ablated[idx] != 0);
        float dim = role_selected(np.role) ? 1.0f : 0.22f;

        BrainGpuVertex gv;
        gv.x = np.x; gv.y = np.y; gv.z = np.z;
        if (dead) {
            // Distinct burnt dark-ash cell body (contrasts cleanly with bright magenta GF & cyan EPG)
            gv.r = 0.22f + 0.12f * stroke_pulse;
            gv.g = 0.10f;
            gv.b = 0.12f;
            gv.a = 0.85f * dim;
            gv.size = (np.role == SF_ROLE_GF ? 16.0f : 10.5f);
        } else {
            float a = (idx < lab.neuron_glow.size()) ? lab.neuron_glow[idx] : 0.0f;
            auto bc = base_role_color(np.role);
            auto ac = active_role_color(np.role);
            gv.r = bc[0] * (1.0f - a) + ac[0] * a;
            gv.g = bc[1] * (1.0f - a) + ac[1] * a;
            gv.b = bc[2] * (1.0f - a) + ac[2] * a;
            gv.a = (bc[3] * (1.0f - a) + ac[3] * a) * dim;
            gv.size = (np.role == SF_ROLE_OTHER) ? (4.5f + a * 3.0f)
                      : ((np.role == SF_ROLE_GF) ? (13.0f + a * 8.0f) : (7.5f + a * 4.5f));
        }
        brain_cpu_buf_[k] = gv;
    }

    glEnable(GL_PROGRAM_POINT_SIZE);
    glUseProgram(point_prog_);
    glUniformMatrix4fv(point_u_mvp_, 1, GL_FALSE, mvp);
    glUniform1f(point_u_scale_, static_cast<float>(brain_fbo_.height) / 620.0f);

    glBindVertexArray(brain_vao_);
    glBindBuffer(GL_ARRAY_BUFFER, brain_vbo_);
    glBufferSubData(GL_ARRAY_BUFFER, 0, brain_point_count_ * sizeof(BrainGpuVertex), brain_cpu_buf_.data());
    glDrawArrays(GL_POINTS, 0, static_cast<GLsizei>(brain_point_count_));
    glBindVertexArray(0);
    glDisable(GL_PROGRAM_POINT_SIZE);
    glEnable(GL_DEPTH_TEST);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

int GlViewports::pick_brain_neuron(const LabState& lab, float ndc_x, float ndc_y) const {
    if (!has_brain_mvp_ || lab.neurons.empty()) return -1;
    auto role_selected = [&](uint8_t r) -> bool {
        if (lab.circuit_filter == 0) return true;
        if (lab.circuit_filter == 1) return (r == SF_ROLE_EPG || r == SF_ROLE_PEN || r == SF_ROLE_DELTA7);
        if (lab.circuit_filter == 2) return (r == SF_ROLE_LPLC2 || r == SF_ROLE_GF);
        if (lab.circuit_filter == 3) return (r == SF_ROLE_PFL_L || r == SF_ROLE_PFL_R);
        return true;
    };

    const float* m = last_brain_mvp_;
    float best_d2 = 0.08f * 0.08f;
    int best_idx = -1;
    for (size_t i = 0; i < lab.neurons.size(); i++) {
        const auto& np = lab.neurons[i];
        if (np.role == SF_ROLE_OTHER || !role_selected(np.role)) continue;
        float cx = m[0] * np.x + m[4] * np.y + m[8]  * np.z + m[12];
        float cy = m[1] * np.x + m[5] * np.y + m[9]  * np.z + m[13];
        float cw = m[3] * np.x + m[7] * np.y + m[11] * np.z + m[15];
        if (cw <= 0.05f) continue;
        float sx = cx / cw;
        float sy = cy / cw;
        float dx = sx - ndc_x;
        float dy = sy - ndc_y;
        float d2 = dx * dx + dy * dy;
        if (d2 < best_d2) {
            best_d2 = d2;
            best_idx = static_cast<int>(i);
        }
    }
    return best_idx;
}

}  // namespace sf_app
