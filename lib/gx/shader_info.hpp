#pragma once

#include "gx.hpp"

namespace aurora::gx {
// The TEV stage that blends the light of AURORA_LIGHT_GLOWING_LINES over the surface, or -1
int find_glowing_lines(const ShaderConfig& config);
ShaderInfo build_shader_info(const ShaderConfig& config) noexcept;
void validate_shader_config(const ShaderConfig& config, const ShaderInfo& info, u32 numTexGens) noexcept;
gfx::Range build_uniform(const ShaderInfo& info) noexcept;
u8 color_channel(GXChannelID id) noexcept;
}; // namespace aurora::gx
