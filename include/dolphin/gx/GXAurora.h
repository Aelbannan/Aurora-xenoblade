#ifndef DOLPHIN_GXAURORA_H
#define DOLPHIN_GXAURORA_H

#include <dolphin/types.h>
#include <dolphin/gx/GXEnum.h>
#include <dolphin/gx/GXStruct.h>

#if __cplusplus
extern "C" {
#endif

//
// Subcommands for GX_AURORA.
//

/**
 * Sets the actual render viewport in native framebuffer coordinates.
 * Must be followed by six f32 values: left, top, width, height, nearz, farz.
 */
#define GX_AURORA_LOAD_VIEWPORT_RENDER 0x0001

/**
 * Sets the actual render scissor in native framebuffer coordinates.
 * Must be followed by four u32 values: left, top, width, height.
 */
#define GX_AURORA_LOAD_SCISSOR_RENDER 0x0002

/**
 * Loads a full 4x4 projection matrix, bypassing GXSetProjection's 6-parameter
 * hardware encoding. Must be followed by sixteen f32 values in row-major order.
 */
#define GX_AURORA_LOAD_PROJECTION_FULL 0x0003

/**
 * Aurora equivalent of CP_REG_ARRAYBASE_ID: sets the base address and size of a vertex array.
 * This command must be followed by a 64-bit memory address, 32-bit size, and 1-byte little-endian flag.
 * The index of the vertex array is given by the lowest 4 bits of the command ID,
 * e.g. writing GX_AURORA_LOAD_ARRAYBASE + 5 will set the vertex array for the sixth vertex attribute.
 * To set strides, use the normal CP_REG_ARRAYSTRIDE_ID register.
 */
#define GX_AURORA_LOAD_ARRAYBASE 0x0010

/**
 * Pushes a debug group to the backend graphics API. These may show in debugging tools such as RenderDoc.
 * Must be followed by a u16 string length and that many UTF-8 characters (no null terminator required).
 * It is considered an error to have unpopped debug groups at the end of the frame. They will be automatically cleared.
 */
#define GX_AURORA_DEBUG_GROUP_PUSH 0x0020

/**
 * Pops a previously pushed debug group.
 * Followed by nothing.
 */
#define GX_AURORA_DEBUG_GROUP_POP 0x0021

/**
 * Sends a debug marker to the backend graphics API.
 * Must be followed by a u16 string length and that many UTF-8 characters (no null terminator required).
 */
#define GX_AURORA_DEBUG_MARKER_INSERT 0x0022

#define GX_AURORA_LOAD_TEXOBJ 0x0030

#define GX_AURORA_LOAD_TLUT 0x0031

#define GX_AURORA_DESTROY_TEXOBJ 0x0032

#define GX_AURORA_DESTROY_TLUT 0x0033

#define GX_AURORA_DESTROY_COPY_TEX 0x0034

#define GX_AURORA_LOAD_COPY_SRC 0x0035

#define GX_AURORA_LOAD_COPY_DST 0x0036

#define GX_AURORA_LOAD_COPY_DEST 0x0037

/**
 * Sets the image data pointer of a texture map, replacing TX_SETIMAGE3 (used by GDSetTexImgPtr).
 * The texture's size, format and other settings are unchanged.
 *
 * Command format:
 *   u8  texture map ID
 *   u64 image data pointer
 */
#define GX_AURORA_SET_TEX_IMG_PTR 0x0038

#define GX_AURORA_BEGIN_OFFSCREEN 0x0039

#define GX_AURORA_END_OFFSCREEN 0x003A

#define GX_AURORA_LOAD_DISP_COPY_SRC 0x003B

/**
 * Draw primitives with the vertex count derived from a byte length, as written by
 * GXBegin(prim, fmt, GX_AUTO). Must be followed by a u8 draw opcode (vtxfmt|prim),
 * a u32 vertex data byte length, then that many bytes of vertex data. The byte length
 * must be a whole multiple of the current vertex size or zero (no draw).
 */
#define GX_AURORA_DRAW_SIZED 0x0040

/**
 * Draw pre-merged triangles with a prebuilt index buffer, as written by the display
 * list optimizer (aurora::gx::dl::optimize). Must be followed by a u8 draw opcode
 * (vtxfmt | GX_TRIANGLES), a u16 vertex count, a u32 index count, that many u16
 * indices, then vertex count * vertex size bytes of packed vertex data. Index data
 * is always host-endian regardless of stream endianness.
 */
#define GX_AURORA_DRAW_INDEXED 0x0041

/** Sets whether subsequent draws wait for pipeline compilation. Followed by a u8 boolean. */
#define GX_AURORA_SET_DRAWS_BLOCKING 0x0042

/** Sets how subsequent draws are lit. Followed by a u8 of AuroraLightOption flags. */
#define GX_AURORA_SET_LIGHT_OPTIONS 0x0043

/** Sets how strong AURORA_LIGHT_RELIEF and AURORA_LIGHT_METAL are. Followed by the six f32 of AuroraSurface. */
#define GX_AURORA_SET_SURFACE 0x004F
#define GX_AURORA_SET_DULL_BALL 0x006F
/** Sets which variant of replaced textures subsequent draws use. Followed by a u8. */
#define GX_AURORA_SET_TEXTURE_VARIANT 0x0044

/**
 * Draws triangles that bulge. Followed by a u8 draw opcode (GX_TRIANGLES | vtxfmt), a u32 triangle count, a u32 count of
 * moves, the three vertices of each triangle (big-endian, in the current vertex format), the AuroraCurveMoves from the
 * last to the first, and an AuroraCurve for each triangle (both host-endian).
 * See aurora::gx::dl::append_curved.
 */
#define GX_AURORA_DRAW_CURVED 0x0045
/** Into how many parts the edges of such triangles are split. Followed by a u8. */
#define GX_AURORA_SET_CURVE_STEPS 0x0046

/**
 * Asynchronous readback of EFB points.
 *
 * Command format:
 *   u64 stream
 *   u64 sequence
 *   u32 count
 *   u8  alphaReadMode            GXAlphaReadMode
 *   count times:
 *     u64 key
 *     u8  kind                   AuroraReadbackPeekKind
 *     u16 x
 *     u16 y
 */
#define GX_AURORA_READBACK_CAPTURE_PEEKS 0x0050

/**
 * Asynchronous readback of texture copies.
 *
 * Command format:
 *   u64 stream
 *   u64 sequence
 *   u32 count
 *   count times:
 *     u64 key
 *     u64 src                    GXCopyTex dest address
 */
#define GX_AURORA_READBACK_CAPTURE_COPIES 0x0051

/**
 * Clears the current EFB, or a rectangle of it.
 *
 * Command format:
 *   u8  flags (0x01 = color, 0x02 = alpha, 0x04 = depth, 0x08 = whole target)
 *   u32 left, top, width, height (EFB coordinates; ignored for the whole target)
 *   u8  r, g, b, a
 *   u32 z (24-bit, as in GXSetCopyClear)
 */
#define GX_AURORA_CLEAR 0x0052

#define GX2_SET_POLYGON_OFFSET 0x1000

/*
 * Debug marker stuff
 */

/**
 * Pushes a debug group to the backend graphics API. These may show in debugging tools such as RenderDoc.
 * It is considered an error to have unpopped debug groups at the end of the frame. They will be automatically cleared.
 */
void GXPushDebugGroup(const char* label);

/**
 * Pop a debug group previously pushed via GXPushDebugGroup().
 */
void GXPopDebugGroup();

/**
 * Sends a debug marker to the backend graphics API. These may show in debugging tools such as RenderDoc.
 */
void GXInsertDebugMarker(const char* label);

typedef enum _AuroraViewportPolicy {
  AURORA_VIEWPORT_FIT = 0,     // Preserve logical aspect in the content framebuffer
  AURORA_VIEWPORT_STRETCH = 1, // Match content framebuffer aspect to the native surface
  AURORA_VIEWPORT_NATIVE = 2,  // Use active framebuffer pixels directly
} AuroraViewportPolicy;

/**
 * Configures content framebuffer sizing and how GXSetViewport/GXSetScissor parameters are applied to rendering.
 * When AURORA_VIEWPORT_NATIVE is used, GXSetTexCopySrc/GXSetTexCopyDst will use native framebuffer resolution.
 */
void AuroraSetViewportPolicy(AuroraViewportPolicy policy);

/**
 * Retrieves the current content framebuffer size.
 */
void AuroraGetRenderSize(u32* width, u32* height);

/**
 * Flush pending GX state and wait for FIFO processing without signaling a draw-done callback.
 */
void AuroraGXSync(void);

/**
 * When true, GX draws block and wait for their pipeline compilation to complete, if not already done.
 * When false, GX draws are skipped if their pipeline is not yet compiled.
 * Defaults to false ("async pipelines"). Applies to all future draws.
 */
void AuroraSetDrawsBlocking(bool blocking);

/** Deviations from the lighting of the hardware. They only change draws with GX lighting. */
typedef enum _AuroraLightOption {
  /** Evaluate the color channels per pixel instead of per vertex. */
  AURORA_LIGHT_PER_PIXEL = 1 << 0,
  /** Where a TEV stage scales up the light, roll bright colors off towards 1 instead of clamping each component. */
  AURORA_LIGHT_SOFT_HIGHLIGHTS = 1 << 1,
  /** The first texture of an opaque lit draw gives its surface depth: what is dark lies lower. See AuroraSetSurface. */
  AURORA_LIGHT_RELIEF = 1 << 2,
  /** Such surfaces shine like metal. Marks them in the normals: see AuroraSetSurface. */
  AURORA_LIGHT_METAL = 1 << 3,
  /** The model is of polished metal. Marks it in the normals: see AuroraSetSurface. */
  AURORA_LIGHT_POLISHED = 1 << 4,
  /**
   * The draw has lines on which light runs along: one TEV stage blends the light over the surface by a mask. That
   * light is brighter then. In the normals of resolve_pass it has its color in their place, and an alpha of 1/3. Does nothing for draws without such a stage.
   */
  AURORA_LIGHT_GLOWING_LINES = 1 << 5,
  /** Only for AuroraPrecompileLightOptions: the models are drawn with GX_AURORA_DRAW_CURVED. */
  AURORA_LIGHT_CURVED = 1 << 6,
} AuroraLightOption;

/**
 * Sets the AuroraLightOption flags for all future draws. Defaults to 0, which matches the hardware.
 */
void AuroraSetLightOptions(u8 options);

/** The strengths are from 0 to 1. */
typedef struct AuroraSurface {
  f32 up[3]; /**< Which way is up in view space: walls get half of the depth */
  f32 depth; /**< How far the dark parts of the texture seem to lie below the bright ones (parallax) */
  f32 shade; /**< How dark the shadows in that depth are */
  f32 shine; /**< How bright the highlights on metal are */
  f32 lines; /**< How bright the light on glowing lines is */
} AuroraSurface;

/**
 * Sets the variant of replaced textures for all future draws, see aurora::texture::register_replacement_variant.
 * Defaults to 0, the replacements themselves.
 */
void AuroraSetTextureVariant(u8 variant);

#define AURORA_MAX_CURVE_STEPS 8

/**
 * How the edges of a triangle bend. Each is a cubic Bezier curve between its corners. Its two inner points are given by
 * their distance from the next corner, and move with the matrix of that corner. Both triangles at an edge have to give it
 * the same points, and say the same about its direction; then there is never a gap between them.
 */
typedef struct AuroraCurve {
  u16 handles[6][3]; /**< As half floats: at corner 0 towards 1, 1 to 0, 1 to 2, 2 to 1, 2 to 0, 0 to 2 */
  /**
   * Bit n: the edge from corner n to the next one is worked out from its end. And 9 bits from 3 + 9 * n on: which of the
   * moves corner n has, from 1 on, or 0 if it stays. The handles are still given from where it would be without.
   */
  u32 corners;
} AuroraCurve;

#define AURORA_MAX_CURVE_MOVES 511

/** From where a vertex is to where it ought to be, as half floats. */
typedef struct AuroraCurveMove {
  u16 by[3];
  u16 pad;
} AuroraCurveMove;

/** For all future GX_AURORA_DRAW_CURVED. With 1 the triangles are flat, and cost no more than others. */
void AuroraSetCurveSteps(u8 steps);

/**
 * For all future draws with AURORA_LIGHT_RELIEF, _METAL, _POLISHED or _GLOWING_LINES. In the normals of
 * resolve_pass, metal has an alpha of 2/3. AURORA_LIGHT_POLISHED has it too, with normals that are half as
 * long, and two thirds as long on gold.
 */
void AuroraSetSurface(AuroraSurface surface);

/**
 * For all future draws with AURORA_LIGHT_POLISHED: what is in this ball in view space is no metal. A radius of 0 for none.
 */
void AuroraSetDullBall(f32 x, f32 y, f32 z, f32 radius);

/**
 * Tells which AuroraLightOption flags draws of models, of scenery and of those of metal are going to use. In the background, compiles
 * pipelines with them for all known pipelines that can light one, so that they are ready before their first draw.
 * Compiles nothing for a kind whose flags are 0.
 */
void AuroraPrecompileLightOptions(u8 models, u8 scenery, u8 metalModels, u8 metalScenery);

/**
 * Sets the actual render viewport in native framebuffer coordinates.
 * Overrides the automatically scaled values set by the logical GXSetViewport.
 */
void GXSetViewportRender(f32 left, f32 top, f32 wd, f32 ht, f32 nearz, f32 farz);

/**
 * Sets the actual render scissor in native framebuffer coordinates.
 * Overrides the automatically scaled values set by the logical GXSetScissor.
 */
void GXSetScissorRender(u32 left, u32 top, u32 wd, u32 ht);

void GX2SetPolygonOffset(f32 mFrontOffset, f32 mFrontScale, f32 mBackOffset, f32 mBackScale, f32 mClamp);

/**
 * Load an arbitrary 4x4 projection matrix, avoiding the 6-parameter hardware encoding.
 */
void GXSetProjectionFull(const void* mtx);

/**
 * Create an offscreen framebuffer and switch rendering to it.
 * All subsequent GX rendering will target this framebuffer until GXRestoreFrameBuffer() is called.
 * Use GXCopyTex to resolve the offscreen content into a texture.
 */
void GXCreateFrameBuffer(u32 width, u32 height);

/**
 * Restore rendering to the main EFB framebuffer.
 * Must be called after GXCreateFrameBuffer() to resume normal rendering.
 */
void GXRestoreFrameBuffer(void);

/**
 * Clears the current EFB or offscreen framebuffer like GXCopyTex/GXCopyDisp with clear = true.
 * The color and z values match GXSetCopyClear.
 */
void GXClear(GXBool color, GXBool alpha, GXBool depth, GXColor clearColor, u32 clearZ);
/** Same as GXClear, limited to a rectangle in EFB coordinates. */
void GXClearSubrect(GXBool color, GXBool alpha, GXBool depth, GXColor clearColor, u32 clearZ, u32 left, u32 top,
                    u32 width, u32 height);

/*
 * Asynchronous readback APIs
 *
 * On original hardware, GXPeekZ and GXPeekARGB read the EFB contents directly, and GXCopyTex writes directly to
 * CPU-visible memory. On modern hardware, GPU work is broadly asynchronous and attempting to read data back right away
 * would stall our main thread until the GPU finishes all of its current work and writes the results, leaving the GPU
 * idle while we finish our current frame.
 *
 * Instead of trying to replicate the original behavior, Aurora's readback APIs request data and then allow it to be
 * read a few frames later, whenever the GPU has finished the work. For most cases, the delay is imperceptible: a
 * GXPeekZ that determines whether a lens flare is visible will simply have the visibility change delayed by a frame or
 * two.
 *
 * For simplicity's sake, the API is designed for multiple "peeks" or copies to be requested at once, where some games
 * may call GXPeekZ or GXCopyTex back-to-back for different points or formats/regions. Aurora will dispatch and deliver
 * the results in one go.
 *
 * To use it:
 * 1. Create a stream for each logical consumer, such as a lens flare probe.
 * 2. Where the game reads the data, first collect the results of an earlier capture with Get, then
 *    request a new one with Capture. A capture uses the EFB's contents at that point in the frame.
 * 3. Expect no results at first. Keep the previous value or use a default.
 *
 * Each item has a key that you choose and keep stable across frames, such as an actor ID. Results are
 * looked up by key. A stream only holds the results (and therefore keys) of its most recent completed capture.
 *
 *   // Once:
 *   AuroraReadbackStream stream = AuroraReadbackCreateStream();
 *
 *   // Each frame, where the game used to call GXPeekZ:
 *   u32 depth[2];
 *   AuroraReadbackDest results[] = {
 *       {0, &depth[0], sizeof(u32)},
 *       {1, &depth[1], sizeof(u32)},
 *   };
 *   if (AuroraReadbackGet(stream, results, 2)) {
 *     for (int i = 0; i < 2; ++i) {
 *       if (results[i].found) {
 *         visible[i] = depth[i] == 0xFFFFFF;
 *       }
 *     }
 *   }
 *   const AuroraReadbackPeekRequest points[] = {
 *       {0, AURORA_READBACK_PEEK_Z, x[0], y[0]},
 *       {1, AURORA_READBACK_PEEK_Z, x[1], y[1]},
 *   };
 *   AuroraReadbackCapturePeeks(stream, points, 2);
 */

/** Identifies a readback stream. 0 is never a valid stream. */
typedef u64 AuroraReadbackStream;

typedef enum _AuroraReadbackPeekKind {
  AURORA_READBACK_PEEK_Z,    // Depth (GXPeekZ)
  AURORA_READBACK_PEEK_ARGB, // Color (GXPeekARGB w/ alpha from GXPokeAlphaRead)
} AuroraReadbackPeekKind;

typedef struct {
  u64 key;
  AuroraReadbackPeekKind kind;
  u16 x;
  u16 y;
} AuroraReadbackPeekRequest;

typedef struct {
  u64 key;
  const void* src; // dest passed to GXCopyTex (unique identifier; not a real pointer)
} AuroraReadbackCopySrc;

typedef struct {
  u64 key;
  void* dest;   // Written when key found in the latest completed capture
  u32 size;     // Exact size of the result: sizeof(u32) for a peek, or the copy's size (see GXGetTexBufferSize)
  GXBool found; // Set to GX_TRUE when found & written
} AuroraReadbackDest;

/** Creates a stream for one consumer of readback results. */
AuroraReadbackStream AuroraReadbackCreateStream();
void AuroraReadbackDestroyStream(AuroraReadbackStream stream);

/**
 * Requests EFB values at this point in the frame's rendering.
 * Values are read back asynchronously and can be retrieved later with AuroraReadbackGet.
 *
 * Returns GX_TRUE if the capture was accepted. If GX_FALSE, either readback is unavailable (on this GPU, or with MSAA
 * enabled), or the request was invalid (and logged).
 */
GXBool AuroraReadbackCapturePeeks(AuroraReadbackStream stream, const AuroraReadbackPeekRequest* requests, u32 count);

/**
 * Requests the data of earlier GXCopyTex calls, as the hardware would have written it to main memory.
 * Texture data is read back asynchronously and can be retrieved later with AuroraReadbackGet.
 *
 * Returns GX_TRUE if the capture was accepted. If GX_FALSE, either readback is unavailable (on this GPU, or with MSAA
 * enabled), or the request was invalid (and logged).
 */
GXBool AuroraReadbackCaptureCopies(AuroraReadbackStream stream, const AuroraReadbackCopySrc* srcs, u32 count);

/**
 * Captures the current EFB/offscreen pass contents at full resolution RGBA8.
 * Texture data is read back asynchronously and can be retrieved later with AuroraReadbackGet.
 *
 * Returns GX_TRUE if the capture was accepted. If GX_FALSE, the request was invalid (and logged).
 */
GXBool AuroraReadbackCaptureColor(AuroraReadbackStream stream, u64 key, u32* width, u32* height);

/**
 * Retrieves results from the stream's most recent completed capture. A peek result is a u32, as GXPeekZ or GXPeekARGB
 * returns it; a copy result is the texture data as GXCopyTex would have written it to main memory.
 *
 * Returns GX_TRUE if any were found. Each destination's `found` allows you to check individual results. A destination
 * whose size doesn't match its result is not found (and logged).
 */
GXBool AuroraReadbackGet(AuroraReadbackStream stream, AuroraReadbackDest* dests, u32 count);

#if __cplusplus
}
#endif

#endif
