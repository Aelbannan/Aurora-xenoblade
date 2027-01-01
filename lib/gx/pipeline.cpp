#include "pipeline.hpp"

#include "../gfx/encoding.hpp"
#include "../gfx/resources.hpp"
#include "../gfx/pipeline_cache.hpp"
#include "../gfx/resource_cache.hpp"

#include "gx_fmt.hpp"
#include "shader_info.hpp"

#include <tracy/Tracy.hpp>

namespace aurora::gx {

// Color by the first channel alone, with lights that depend on the normal
static bool has_lit_color(const ShaderConfig& shader) {
  const auto& channels = shader.colorChannels;
  return shader.lineMode == 0 && channels[0].lightingEnabled && channels[0].ambSrc == GX_SRC_REG &&
         channels[0].diffFn == GX_DF_CLAMP && !channels[1].lightingEnabled && !channels[3].lightingEnabled;
}

bool can_light_model(const PipelineConfig& config) {
  const auto& shader = config.shaderConfig;
  return has_lit_color(shader) && shader.colorChannels[0].matSrc == GX_SRC_VTX &&
         shader.colorChannels[0].attnFn == GX_AF_SPOT && shader.colorChannels[1].matSrc == GX_SRC_REG &&
         !shader.colorChannels[2].lightingEnabled;
}

bool can_light_scenery(const PipelineConfig& config) {
  const auto& shader = config.shaderConfig;
  // While it fades, its alpha is lit too, but only by the ambient color
  const auto& alpha = shader.colorChannels[2];
  const bool hasEvenAlpha = !alpha.lightingEnabled || (alpha.ambSrc == GX_SRC_REG && alpha.diffFn == GX_DF_NONE &&
                                                       alpha.attnFn == GX_AF_NONE);
  return has_lit_color(shader) && hasEvenAlpha &&
         (shader.colorChannels[0].attnFn == GX_AF_SPOT || shader.colorChannels[0].attnFn == GX_AF_NONE);
}

PipelineConfig with_light_options(const PipelineConfig& config, u8 options) {
  PipelineConfig result = config;
  result.shaderConfig.pixelLighting = (options & AURORA_LIGHT_PER_PIXEL) != 0;
  result.shaderConfig.softHighlights = (options & AURORA_LIGHT_SOFT_HIGHLIGHTS) != 0;
  result.shaderConfig.curved = (options & AURORA_LIGHT_CURVED) != 0;
  // As in populate_pipeline_config
  const bool isOpaque = !config.shaderConfig.alphaCompare && config.blendMode == GX_BM_NONE;
  result.shaderConfig.relief = isOpaque && (options & AURORA_LIGHT_RELIEF) != 0;
  result.shaderConfig.metal = isOpaque && (options & AURORA_LIGHT_METAL) != 0;
  result.shaderConfig.polished = config.blendMode == GX_BM_NONE && (options & AURORA_LIGHT_POLISHED) != 0;
  result.shaderConfig.glowingLines =
      (options & AURORA_LIGHT_GLOWING_LINES) != 0 && find_glowing_lines(config.shaderConfig) >= 0;
  return result;
}

gfx::CompiledPipeline create_pipeline(const PipelineConfig& config, const gfx::RenderTargetLayout& layout) {
  ZoneScoped;
  const auto hash = xxh3_hash(layout.key, xxh3_hash(config, static_cast<HashType>(gfx::ShaderType::GX)));
  const auto create = [&](const PipelineOptions& options, const char* passName) {
    const auto shader = build_shader(config.shaderConfig, layout, options.dstAlphaMode);
    const auto label = fmt::format("GX Pipeline {:x} {}", hash, passName);
    return build_pipeline(config, layout, options, {}, shader, label.c_str());
  };

  PipelineOptions options{
      .colorUpdate = config.colorUpdate,
      .alphaUpdate = config.alphaUpdate,
      .depthUpdate = config.depthUpdate,
  };
  gfx::CompiledPipeline pipeline;
  if (config.alphaUpdate && config.dstAlpha != UINT32_MAX && config.dstAlpha != 0) {
    const auto usesSourceAlpha = [](GXBlendFactor factor) {
      return factor == GX_BL_SRCALPHA || factor == GX_BL_INVSRCALPHA;
    };
    const bool needsSourceAlpha = config.colorUpdate && config.blendMode == GX_BM_BLEND &&
                                  (usesSourceAlpha(config.blendFacSrc) || usesSourceAlpha(config.blendFacDst));
    if (!needsSourceAlpha) {
      options.dstAlphaMode = DstAlphaMode::Replace;
    } else if (webgpu::g_dualSourceBlendingSupported && layout.colorAttachmentCount == 1) {
      options.dstAlphaMode = DstAlphaMode::DualSource;
    } else {
      // Write alpha before RGB, no depth write
      auto alpha = options;
      alpha.dstAlphaMode = DstAlphaMode::Replace;
      alpha.colorUpdate = false;
      alpha.depthUpdate = false;
      pipeline.prepass = create(alpha, "alpha");
      if (!pipeline.prepass) {
        return {};
      }
      options.alphaUpdate = false;
    }
  }
  pipeline.main = create(options, "main");
  if (!pipeline.main) {
    return {};
  }
  return pipeline;
}

void render(const DrawData& data, const wgpu::RenderPassEncoder& pass) {
  gfx::CompiledPipeline pipeline;
  if (!gfx::get_pipeline(data.pipeline, pipeline)) {
    return;
  }
  const auto& resources = gfx::detail::resources();
  pass.SetImmediates(0, &data.immediateData, sizeof(data.immediateData));
  const std::array offsets{data.uniformRange.offset};
  pass.SetBindGroup(1, resources.uniformBindGroup, offsets.size(), offsets.data());
  if (data.bindGroups.textureBindGroup) {
    pass.SetBindGroup(2, gfx::find_bind_group(data.bindGroups.textureBindGroup));
  }
  pass.SetIndexBuffer(resources.indexBuffer, wgpu::IndexFormat::Uint16, data.idxRange.offset, data.idxRange.size);
  if (data.dstAlpha != UINT32_MAX) {
    const wgpu::Color color{0.f, 0.f, 0.f, data.dstAlpha / 255.f};
    pass.SetBlendConstant(&color);
  }
  const auto draw = [&] {
    if (data.indexCount == 0) {
      pass.Draw(data.vtxCount, data.instanceCount);
    } else {
      pass.DrawIndexed(data.indexCount, data.instanceCount);
    }
  };
  if (pipeline.prepass) {
    gfx::bind_pipeline(pipeline.prepass, pass);
    draw();
  }
  gfx::bind_pipeline(pipeline.main, pass);
  draw();
}

} // namespace aurora::gx
