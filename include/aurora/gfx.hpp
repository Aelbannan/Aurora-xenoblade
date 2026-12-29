#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <webgpu/webgpu_cpp.h>

namespace aurora::gfx {

using PresentTargetId = uint64_t;
inline constexpr PresentTargetId InvalidPresentTarget = 0;

enum class PresentTargetStatus : uint8_t {
  Pending,
  Ready,
  TransientUnavailable,
  Lost,
  Error,
};

struct PresentTargetDesc {
  const char* label = nullptr;
  /// Aurora takes ownership of the surface and will destroy it when the target is destroyed.
  /// Move the surface into the descriptor and don't hold any other references to it.
  wgpu::Surface surface;
  uint32_t width = 0;
  uint32_t height = 0;
  float scale = 1.f;
  wgpu::TextureUsage usage = wgpu::TextureUsage::RenderAttachment;
  wgpu::TextureFormat preferredFormat = wgpu::TextureFormat::Undefined;
  wgpu::CompositeAlphaMode preferredAlphaMode = wgpu::CompositeAlphaMode::Auto;
  bool vsync = true;
};

PresentTargetId create_present_target(PresentTargetDesc&& desc);
/// Waits for a target's last GPU submission, then releases its resources.
void destroy_present_target(PresentTargetId target) noexcept;
PresentTargetStatus present_target_status(PresentTargetId target) noexcept;
void resize_present_target(PresentTargetId target, uint32_t width, uint32_t height, float scale) noexcept;
/// Sets the primary XFB for upcoming frames. Zero switches to headless rendering.
bool set_xfb_target(PresentTargetId target) noexcept;
PresentTargetId xfb_target() noexcept;
/// Snapshots and resamples the current EFB/offscreen pass.
/// A target can be presented once per frame.
/// The primary XFB is presented automatically by aurora_end_frame.
bool present_to(PresentTargetId target);

inline constexpr size_t InlineDrawPayloadSize = 128;
inline constexpr size_t MaxColorAttachments = 8;
inline constexpr uint32_t SceneColorAttachmentIndex = 0;

enum class ColorAttachmentSemantic : uint8_t {
  SceneColor,
  Normal,
  Auxiliary,
};

struct ColorAttachmentLayout {
  ColorAttachmentSemantic semantic = ColorAttachmentSemantic::Auxiliary;
  wgpu::TextureFormat format = wgpu::TextureFormat::Undefined;
  uint32_t width = 0;
  uint32_t height = 0;
};

struct RenderTargetLayout {
  uint64_t key = 0;
  uint32_t colorAttachmentCount = 0;
  std::array<ColorAttachmentLayout, MaxColorAttachments> colorAttachments{};
  wgpu::TextureFormat depthStencilFormat = wgpu::TextureFormat::Undefined;
  uint32_t sampleCount = 1;
};

/// Generational handle: 0 is never valid, and IDs are not reused after unregister_draw_type.
using DrawTypeId = uint64_t;
inline constexpr DrawTypeId InvalidDrawType = 0;

struct Range {
  uint32_t offset = 0;
  uint32_t size = 0;

  bool operator==(const Range& rhs) const { return offset == rhs.offset && size == rhs.size; }
  bool operator!=(const Range& rhs) const { return !(*this == rhs); }
};

struct DrawContext {
  wgpu::Device device;
  wgpu::Queue queue;
  wgpu::Buffer vertexBuffer;
  wgpu::Buffer indexBuffer;
  wgpu::Buffer uniformBuffer;
  wgpu::Buffer storageBuffer;
  RenderTargetLayout layout;
};

/// Invoked on the render worker thread while replaying the pass the draw was
/// recorded into. The encoder's pipeline/bind-group/viewport/scissor state is
/// restored after the callback returns. Handles in the context are borrowed and
/// valid only for the duration of the call. targetLayout and target dimensions
/// describe the containing pass.
using DrawCallback = void (*)(const DrawContext& ctx, const wgpu::RenderPassEncoder& pass, const void* payload,
                              size_t payloadSize, void* userdata);

struct DrawTypeDescriptor {
  const char* label = nullptr;
  DrawCallback draw = nullptr;
  void* userdata = nullptr;
};

wgpu::Device device() noexcept;
wgpu::Queue queue() noexcept;
wgpu::TextureFormat color_format() noexcept;
wgpu::TextureFormat depth_format() noexcept;
uint32_t sample_count() noexcept;
RenderTargetLayout scene_render_target_layout() noexcept;
bool uses_reversed_z() noexcept;

DrawTypeId register_draw_type(const DrawTypeDescriptor& desc);
void unregister_draw_type(DrawTypeId type) noexcept;
/// Records an inline custom draw into the currently open render pass at the
/// current position in the command stream. Payload (<= InlineDrawPayloadSize)
/// is copied. Returns false (with a warning) outside an active render pass.
bool push_custom_draw(DrawTypeId type, const void* payload, size_t payloadSize);

/// Generational handle: 0 is never valid, and IDs are not reused after unregister_encoder_task_type.
using EncoderTaskId = uint64_t;
inline constexpr EncoderTaskId InvalidEncoderTask = 0;

struct EncoderTaskContext {
  wgpu::Device device;
  wgpu::Queue queue;
  wgpu::Buffer vertexBuffer;
  wgpu::Buffer indexBuffer;
  wgpu::Buffer uniformBuffer;
  wgpu::Buffer storageBuffer;
};

struct EncoderTaskCompletionContext {
  wgpu::Device device;
  wgpu::Queue queue;
};

/// Invoked on the render worker thread with the frame's command encoder,
/// positioned between two render passes. The callback may begin/end compute
/// passes and record copies on the encoder; it must leave no pass open when it
/// returns and must not Finish the encoder. Handles in the context are borrowed
/// and valid only for the duration of the call. Data appended to the streaming
/// buffers before the task was pushed is GPU-visible inside it.
using EncoderTaskCallback = void (*)(const EncoderTaskContext& ctx, const wgpu::CommandEncoder& cmd,
                                     const void* payload, size_t payloadSize, void* userdata);

/// Invoked on the render worker after the frame command buffer containing the
/// encoder task has been submitted. This can be used to e.g. call present on
/// an externally managed surface rendered to by the task.
using EncoderTaskCompletionCallback = void (*)(const EncoderTaskCompletionContext& ctx, const void* payload,
                                               size_t payloadSize, void* userdata);

struct EncoderTaskDescriptor {
  const char* label = nullptr;
  EncoderTaskCallback callback = nullptr;
  void* userdata = nullptr;
  EncoderTaskCompletionCallback afterSubmit = nullptr;
  /// The task neither needs what the current EFB pass has drawn so far, nor changes anything that pass uses. It then
  /// runs before that pass, which stays open: a break would store and load the whole EFB.
  bool beforePass = false;
};

EncoderTaskId register_encoder_task_type(const EncoderTaskDescriptor& desc);
void unregister_encoder_task_type(EncoderTaskId type) noexcept;
/// Seals the current EFB pass, records an encoder task to execute on the frame
/// encoder at this point, and resumes rendering on a pass that loads the
/// existing contents. Tasks with beforePass set run before the current EFB pass
/// instead, without a break. Payload semantics match push_custom_draw. Returns false
/// (with a warning) outside an active render pass or while an offscreen pass
/// is open.
bool push_encoder_task(EncoderTaskId type, const void* payload, size_t payloadSize);

/// Append transient data to the shared per-frame streaming buffers. Returned
/// ranges are valid for the current frame only. Returns an empty Range (with a
/// warning) outside an active recording frame.
Range push_verts(const uint8_t* data, size_t length, size_t alignment);
Range push_indices(const uint8_t* data, size_t length, size_t alignment);
Range push_uniform(const uint8_t* data, size_t length);
Range push_storage(const uint8_t* data, size_t length);

struct ResolveDesc {
  bool color = true;
  bool depth = false;
  bool normal = false;
};

struct ResolvedTargets {
  // single-sample snapshot; null if not requested
  wgpu::Texture colorTexture;
  wgpu::TextureView color;
  // single-sample R32Float depth snapshot; null if not requested
  wgpu::Texture depthTexture;
  wgpu::TextureView depth;
  // RGB10A2Unorm snapshot; null when not requested or unavailable
  wgpu::Texture normalTexture;
  wgpu::TextureView normal;
  wgpu::TextureFormat colorFormat = wgpu::TextureFormat::Undefined;
  uint32_t width = 0;
  uint32_t height = 0;
};

/// Snapshots the current pass targets into pooled textures (valid for the
/// current frame), then: on the EFB, continues rendering on a fresh EFB pass
/// (GXCopyTex semantics); in an offscreen pass created by create_pass, ends it
/// and restores the suspended EFB pass (GXRestoreFrameBuffer semantics).
/// Requesting no attachments is a plain pass break (or offscreen close,
/// discarding its output). Depth is left null when unsupported by the device.
/// Returns false (with a warning) outside an active render pass. Scene pipelines
/// must rebuild based on layout.key, which can change at runtime.
///
/// **Normals:**
/// The first resolve with normals will enable the normal attachment at the start
/// of the next frame and stay enabled until shutdown. Before the normal buffer
/// gets enabled, the resolved normal buffer will be null. Resolved normals will
/// also be null in offscreen passes and when unsupported by the device.
bool resolve_pass(const ResolveDesc& desc, ResolvedTargets& out);

/// Opens an offscreen render pass (GXCreateFrameBuffer semantics): cleared
/// single-sample color+depth at (width, height) with full-target
/// viewport/scissor. Subsequent draws target it until resolve_pass restores the
/// EFB. Nesting is unsupported: returns false (with a warning) outside an
/// active render pass or while any offscreen pass is already open.
/// GX viewports, scissors and copies count in pixels of the pass, or in units of
/// (logicalWidth, logicalHeight) that cover all of it if those are not 0.
bool create_pass(uint32_t width, uint32_t height, uint32_t logicalWidth = 0, uint32_t logicalHeight = 0);

/// True while an offscreen pass (create_pass or GXCreateFrameBuffer) is open.
bool is_offscreen() noexcept;

/// How long the GPU was busy with one pass, not counting what it was still doing for the passes before it. The times of
/// a frame therefore add up to its total, although GPUs work on several passes at once.
struct PassTime {
  std::string name;
  double ms = 0.0;
};
struct FrameTime {
  std::vector<PassTime> passes; // in the order they were encoded
  double gpuMs = 0.0;
};
struct Timings {
  std::vector<FrameTime> frames;
  double encodeMs = 0.0; // CPU time of the render worker for encoding and submitting
};

/// Whether the device can time passes. Without that, Timings only has encodeMs.
bool can_time_gpu() noexcept;
/// Off by default, when nothing is measured. Takes effect with the next frame.
void set_timing(bool enabled) noexcept;
/// What has been measured since the last call. The GPU's times arrive some frames late.
Timings take_timings();
/// Names the open pass for the timings. Without a name it has those of its custom draws.
void name_pass(const char* name);
/// For the timestampWrites of a pass that an encoder task begins, right before it does. Null while nothing is measured.
const wgpu::PassTimestampWrites* time_pass(const char* name);

/// Increments on aurora_end_frame.
uint32_t current_frame() noexcept;

/// Blocks until the render worker has drained its queue. After this returns,
/// no draw callback is executing or queued to execute; used before unloading
/// code that registered draw types. Callable from the game thread only.
void synchronize();

} // namespace aurora::gfx
