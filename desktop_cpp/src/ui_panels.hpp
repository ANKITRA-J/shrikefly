#pragma once

#include "gl_viewports.hpp"
#include "lab_state.hpp"

namespace sf_app {

void apply_scientific_theme();
void draw_control_center(LabState& lab, GlViewports& viewports, float dpi_scale);

}  // namespace sf_app
