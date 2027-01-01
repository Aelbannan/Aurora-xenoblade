#pragma once

#include "resources.hpp"
#include "frame_packet.hpp"

#include <optional>

namespace aurora::gfx::detail {

inline constexpr size_t FrameSlotCount = 2;
inline constexpr size_t StagingBufferCount = FrameSlotCount + 3;

const wgpu::Buffer& staging_buffer(size_t slot);

struct RegisteredDrawType {
  DrawCallback draw = nullptr;
  void* userdata = nullptr;
};

struct RegisteredEncoderTaskType {
  EncoderTaskCallback callback = nullptr;
  void* userdata = nullptr;
  EncoderTaskCompletionCallback afterSubmit = nullptr;
  bool beforePass = false;
};

std::optional<RegisteredDrawType> find_runtime_draw_type(DrawTypeId id);
std::string runtime_draw_type_label(DrawTypeId id);
std::optional<RegisteredEncoderTaskType> find_runtime_encoder_task_type(EncoderTaskId id);

} // namespace aurora::gfx::detail

namespace aurora::gfx {
void initialize();
void shutdown();
bool begin_frame();
void end_frame(EndFrameCallback callback);
uint32_t current_frame() noexcept;
void gpu_synchronize();
// Makes the buffers for what is drawn this many times as large as at the start, unless they already are.
void reserve_draw_buffers(uint32_t scale) noexcept;
void after_present() noexcept;
float calculate_fps() noexcept;
void set_skip_render(bool skip) noexcept;
bool want_skip_render() noexcept;
bool is_frame_skipped() noexcept;
void begin_skipped_frame() noexcept;
void end_skipped_frame() noexcept;
} // namespace aurora::gfx
