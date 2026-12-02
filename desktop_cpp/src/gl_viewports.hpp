#pragma once

#include <OpenGL/gl3.h>
#include <array>
#include <vector>

#include "lab_state.hpp"

namespace sf_app {

struct GlFbo {
    GLuint fbo = 0;
    GLuint color_tex = 0;
    GLuint depth_rbo = 0;
    int width = 0;
    int height = 0;

    void ensure_size(int w, int h);
    void destroy();
};

class GlViewports {
public:
    GlViewports() = default;
    ~GlViewports();

    bool init(const LabState& lab);
    void render_arena(const LabState& lab, int width, int height);
    void render_brain(const LabState& lab, int width, int height);

    GLuint arena_texture() const { return arena_fbo_.color_tex; }
    GLuint brain_texture() const { return brain_fbo_.color_tex; }
    int pick_brain_neuron(const LabState& lab, float ndc_x, float ndc_y) const;

private:
    struct VertexPCN {
        float x, y, z;
        float nx, ny, nz;
    };
    struct GlMesh {
        GLuint vao = 0;
        GLuint vbo = 0;
        GLsizei vertex_count = 0;
    };

    GlFbo arena_fbo_{};
    GlFbo brain_fbo_{};

    // Arena shaders & reusable meshes
    GLuint mesh_prog_ = 0;
    GLint mesh_u_mvp_ = -1;
    GLint mesh_u_model_ = -1;
    GLint mesh_u_color_ = -1;
    GLint mesh_u_unlit_ = -1;

    GLuint line_prog_ = 0;
    GLint line_u_mvp_ = -1;
    GLuint dyn_line_vao_ = 0;
    GLuint dyn_line_vbo_ = 0;

    GlMesh cube_mesh_{};
    GlMesh sphere_mesh_{};
    GlMesh disc_mesh_{};

    // Brain point cloud & tracts
    GLuint point_prog_ = 0;
    GLint point_u_mvp_ = -1;
    GLint point_u_scale_ = -1;
    GLuint brain_vao_ = 0;
    GLuint brain_vbo_ = 0;
    size_t brain_point_count_ = 0;

    struct BrainGpuVertex {
        float x, y, z;
        float r, g, b, a;
        float size;
    };
    std::vector<BrainGpuVertex> brain_cpu_buf_;
    std::vector<float> tract_cpu_buf_;  // x,y,z, r,g,b,a per vertex
    size_t n_bg_ = 0;
    size_t n_fg_ = 0;
    std::vector<uint32_t> ordered_ids_;  // bg first, fg second
    mutable float last_brain_mvp_[16]{};
    mutable bool has_brain_mvp_ = false;

    void build_primitives();
    void build_brain_buffers(const LabState& lab);
    void draw_mesh(const GlMesh& m, const float mvp[16], const float model[16], float r, float g, float b, float a, bool unlit = false);
};

}  // namespace sf_app
