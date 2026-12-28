#pragma once

#include "types.hpp"

namespace aurora::gfx {
inline constexpr bool UseTextureBuffer = true;
inline constexpr uint64_t TextureUploadSize = 25165824; // 24 MiB

// The sizes of the buffers for what is drawn in a frame. They only change between frames, while the render worker is
// idle.
struct DrawBufferSizes {
  uint32_t scale = 1;

  [[nodiscard]] uint64_t uniforms() const noexcept { return scale * 25165824ull; } // 24 MiB
  [[nodiscard]] uint64_t verts() const noexcept { return scale * 8388608ull; }     // 8 MiB
  [[nodiscard]] uint64_t indices() const noexcept { return scale * 4194304ull; }   // 4 MiB
  [[nodiscard]] uint64_t storage() const noexcept { return scale * 16777216ull; }  // 16 MiB
  [[nodiscard]] uint64_t staging() const noexcept {
    return verts() + uniforms() + indices() + storage() + (UseTextureBuffer ? TextureUploadSize : 0);
  }
};

namespace detail {
struct Resources {
  wgpu::Buffer vertexBuffer;
  wgpu::Buffer uniformBuffer;
  wgpu::Buffer indexBuffer;
  wgpu::Buffer storageBuffer;
  wgpu::BindGroupLayout staticBindGroupLayout;
  wgpu::BindGroup staticBindGroup;
  wgpu::BindGroupLayout uniformBindGroupLayout;
  wgpu::BindGroup uniformBindGroup;
  DrawBufferSizes drawBufferSizes;
  wgpu::Limits limits;
  AuroraStats stats{};
};

Resources& resources() noexcept;
} // namespace detail
} // namespace aurora::gfx
