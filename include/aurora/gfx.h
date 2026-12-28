#ifndef AURORA_GFX_H
#define AURORA_GFX_H

#ifdef __cplusplus
#include <cstdint>

extern "C" {
#else
#include "stdint.h"
#endif

#if !defined(NDEBUG) && !defined(AURORA_GFX_DEBUG_GROUPS)
#define AURORA_GFX_DEBUG_GROUPS
#endif

void push_debug_group(const char* label);
void pop_debug_group();

typedef struct {
  uint32_t queuedPipelines;
  uint32_t createdPipelines;
  uint32_t drawCallCount;
  uint32_t mergedDrawCallCount;
  uint32_t lastVertSize;
  uint32_t lastUniformSize;
  uint32_t lastIndexSize;
  uint32_t lastStorageSize;
  uint32_t lastTextureUploadSize;
  float drawBufferShare; // how full the fullest buffer for vertices, uniforms and such was in the last frame, 0 to 1
} AuroraStats;

const AuroraStats* aurora_get_stats();
float aurora_get_fps();

// The buffers for what is drawn grow when a frame has nearly filled them, but not while it is recorded: more than they
// hold is fatal. This makes room ahead of time, from the next frame on: `scale` times the size at the start.
void aurora_reserve_draw_buffers(uint32_t scale);

void aurora_enable_vsync(bool enabled);

#ifdef __cplusplus
}
#endif

#endif
