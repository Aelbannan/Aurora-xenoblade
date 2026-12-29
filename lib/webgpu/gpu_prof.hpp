#pragma once

#include <chrono>
#include <string_view>

#include <webgpu/webgpu_cpp.h>

namespace aurora::webgpu::gpu_prof {

void initialize();
void shutdown();

void frame_begin(const wgpu::CommandEncoder& encoder);
void frame_end();
void after_submit();
const wgpu::PassTimestampWrites* pass_writes(std::string_view name);

/// Whether passes of this frame are timed. For the render worker.
bool is_recording() noexcept;

/// Adds the time it exists to Timings::encodeMs. For the render worker.
class EncodeTimer {
public:
  EncodeTimer();
  ~EncodeTimer();
  EncodeTimer(const EncodeTimer&) = delete;
  EncodeTimer& operator=(const EncodeTimer&) = delete;

private:
  std::chrono::steady_clock::time_point m_start;
  bool m_isOn;
};

class Zone {
public:
  Zone(const wgpu::CommandEncoder& encoder, std::string_view name);
  ~Zone();
  Zone(const Zone&) = delete;
  Zone& operator=(const Zone&) = delete;

private:
  const wgpu::CommandEncoder* m_encoder = nullptr;
  uint32_t m_endQuery = 0;
};

} // namespace aurora::webgpu::gpu_prof
