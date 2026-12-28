// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <cstdlib>
#include <mutex>
#include <set>
#include <unordered_set>

#include <xxhash.h>
#include "common/cpu_prof.h"

#include "common/debug.h"
#include "common/hash.h"
#include "core/debug_state.h"
#include "core/emulator_settings.h"
#include "core/memory.h"
#include "shader_recompiler/resource.h"
#include "shader_recompiler/runtime_info.h"
#include "video_core/amdgpu/liverpool.h"
#include "video_core/buffer_cache/buffer.h"
#include "video_core/buffer_cache/buffer_cache.h"
#include "video_core/renderer_vulkan/liverpool_to_vk.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_pipeline_cache.h"
#include "video_core/renderer_vulkan/vk_rasterizer.h"
#include "video_core/renderer_vulkan/vk_runtime.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_shader_hle.h"
#include "video_core/texture_cache/image_view.h"
#include "video_core/texture_cache/texture_cache.h"
#include "video_core/watch_addr.h"

namespace Vulkan {

static std::optional<vk::Rect2D> DrawCoverageRect(const AmdGpu::Regs& regs, u32 w, u32 h);

static Shader::PushData MakeUserData(const AmdGpu::Regs& regs) {
    // TODO(roamic): Add support for multiple viewports and geometry shaders when ViewportIndex
    // is encountered and implemented in the recompiler.
    Shader::PushData push_data{};
    push_data.xoffset = regs.viewport_control.xoffset_enable ? regs.viewports[0].xoffset : 0.f;
    push_data.xscale = regs.viewport_control.xscale_enable ? regs.viewports[0].xscale : 1.f;
    push_data.yoffset = regs.viewport_control.yoffset_enable ? regs.viewports[0].yoffset : 0.f;
    push_data.yscale = regs.viewport_control.yscale_enable ? regs.viewports[0].yscale : 1.f;
    push_data.frag_coord_scale = 1.f;
    push_data.image_scale = EmulatorSettings.GetResolutionScale();
    return push_data;
}

Rasterizer::Rasterizer(const Instance& instance_, Scheduler& scheduler_, Runtime& runtime_,
                       AmdGpu::Liverpool* liverpool_)
    : instance{instance_}, scheduler{scheduler_}, runtime{runtime_}, page_manager{this},
      buffer_cache{instance, scheduler, runtime, liverpool_, texture_cache, page_manager},
      texture_cache{instance, scheduler, runtime, liverpool_, buffer_cache, page_manager},
      liverpool{liverpool_}, memory{Core::Memory::Instance()},
      pipeline_cache{instance, scheduler, liverpool, buffer_cache.GetSparsePageShift()},
      host_markers_enabled{EmulatorSettings.IsVkHostMarkersEnabled()},
      guest_markers_enabled{EmulatorSettings.IsVkGuestMarkersEnabled()} {
    if (!EmulatorSettings.IsNullGPU()) {
        liverpool->BindRasterizer(this);
    }
    memory->SetRasterizer(this);

    scheduler.SetSubmitCallback([this](Vulkan::SubmitInfo& info) {
        runtime.FlushBarriers();
        buffer_cache.SubmitPendingArenaBinds(info);
    });
}

Rasterizer::~Rasterizer() = default;

bool Rasterizer::FilterDraw() {
    const auto& regs = liverpool->regs;
    if (regs.color_control.mode == AmdGpu::ColorControl::OperationMode::EliminateFastClear) {
        // Clears the render target if FCE is launched before any draws
        EliminateFastClear();
        return false;
    }
    if (regs.color_control.mode == AmdGpu::ColorControl::OperationMode::FmaskDecompress) {
        // TODO: check for a valid MRT1 to promote the draw to the resolve pass.
        LOG_TRACE(Render_Vulkan, "FMask decompression pass skipped");
        ScopedMarkerInsert("FmaskDecompress");
        EliminateFastClear();
        return false;
    }
    if (regs.color_control.mode == AmdGpu::ColorControl::OperationMode::Resolve) {
        LOG_TRACE(Render_Vulkan, "Resolve pass");
        Resolve();
        return false;
    }
    if (regs.primitive_type == AmdGpu::PrimitiveType::None) {
        LOG_TRACE(Render_Vulkan, "Primitive type 'None' skipped");
        ScopedMarkerInsert("PrimitiveTypeNone");
        return false;
    }

    const bool cb_disabled =
        regs.color_control.mode == AmdGpu::ColorControl::OperationMode::Disable;
    const auto depth_copy =
        regs.depth_render_override.force_z_dirty && regs.depth_render_override.force_z_valid &&
        regs.depth_buffer.DepthValid() && regs.depth_buffer.DepthWriteValid() &&
        regs.depth_buffer.DepthAddress() != regs.depth_buffer.DepthWriteAddress();
    const auto stencil_copy =
        regs.depth_render_override.force_stencil_dirty &&
        regs.depth_render_override.force_stencil_valid && regs.depth_buffer.StencilValid() &&
        regs.depth_buffer.StencilWriteValid() &&
        regs.depth_buffer.StencilAddress() != regs.depth_buffer.StencilWriteAddress();
    if (cb_disabled && (depth_copy || stencil_copy)) {
        // Games may disable color buffer and enable force depth/stencil dirty and valid to
        // do a copy from one depth-stencil surface to another, without a pixel shader.
        // We need to detect this case and perform the copy, otherwise it will have no effect.
        LOG_TRACE(Render_Vulkan, "Performing depth-stencil override copy");
        DepthStencilCopy(depth_copy, stencil_copy);
        return false;
    }

    return true;
}

void Rasterizer::PrepareRenderState(const GraphicsPipeline* pipeline) {
    // Prefetch render targets to handle overlaps with bound textures (e.g. mipgen)
    const auto& key = pipeline->GetGraphicsKey();
    const auto& regs = liverpool->regs;
    if (regs.color_control.degamma_enable) {
        LOG_WARNING(Render_Vulkan, "Color buffers require gamma correction");
    }

    const bool skip_cb_binding =
        regs.color_control.mode == AmdGpu::ColorControl::OperationMode::Disable;
    for (s32 cb = 0; cb < std::bit_width(key.mrt_mask); ++cb) {
        auto& [image_id, desc] = cb_descs[cb];
        const auto& col_buf = regs.color_buffers[cb];
        const u32 target_mask = regs.color_target_mask.GetMask(cb);
        if (skip_cb_binding || !col_buf || !target_mask || (key.mrt_mask & (1 << cb)) == 0) {
            image_id = {};
            continue;
        }
        const auto& hint = liverpool->last_cb_extent[cb];
        std::construct_at(&desc, col_buf, hint);
        image_id = bound_images.emplace_back(texture_cache.FindImage(desc));
        auto& image = texture_cache.GetImage(image_id);
        image.binding.is_target = 1u;
    }

    if ((regs.depth_control.depth_enable && regs.depth_buffer.DepthValid()) ||
        (regs.depth_control.stencil_enable && regs.depth_buffer.StencilValid())) {
        const auto htile_address = regs.depth_htile_data_base.GetAddress();
        const auto& hint = liverpool->last_db_extent;
        auto& [image_id, desc] = db_desc;
        std::construct_at(&desc, regs.depth_buffer, regs.depth_view, regs.depth_control,
                          htile_address, hint);
        image_id = bound_images.emplace_back(texture_cache.FindImage(desc));
        auto& image = texture_cache.GetImage(image_id);
        image.binding.is_target = 1u;
    } else {
        db_desc.image_id = {};
    }
}

static std::pair<u32, u32> GetDrawOffsets(const AmdGpu::Regs& regs, const Shader::Info& info,
                                          const Shader::Gcn::FetchShaderData& fetch_shader) {
    u32 vertex_offset = regs.index_offset;
    u32 instance_offset = 0;
    if (!fetch_shader.Empty()) {
        if (vertex_offset == 0 && fetch_shader.vertex_offset_sgpr != -1) {
            vertex_offset = info.user_data[fetch_shader.vertex_offset_sgpr];
        }
        if (fetch_shader.instance_offset_sgpr != -1) {
            instance_offset = info.user_data[fetch_shader.instance_offset_sgpr];
        }
    }
    return {vertex_offset, instance_offset};
}

void Rasterizer::EliminateFastClear() {
    auto& col_buf = liverpool->regs.color_buffers[0];
    if (!col_buf || !col_buf.info.fast_clear) {
        return;
    }
    VideoCore::TextureCache::ImageDesc desc(col_buf, liverpool->last_cb_extent[0]);
    const auto image_id = texture_cache.FindImage(desc);
    const auto& image_view = texture_cache.FindRenderTarget(image_id, desc);
    if (!texture_cache.IsMetaCleared(col_buf.CmaskAddress(), col_buf.view.slice_start)) {
        return;
    }
    for (u32 slice = col_buf.view.slice_start; slice <= col_buf.view.slice_max; ++slice) {
        texture_cache.TouchMeta(col_buf.CmaskAddress(), slice, false);
    }
    auto& image = texture_cache.GetImage(image_id);
    const auto clear_value = LiverpoolToVK::ColorBufferClearValue(col_buf);

    ScopeMarkerBegin(fmt::format("EliminateFastClear:MRT={:#x}:M={:#x}", col_buf.Address(),
                                 col_buf.CmaskAddress()));
    runtime.ClearImage(&image, desc.view_info.range, clear_value);
    ScopeMarkerEnd();
}

void Rasterizer::Draw(bool is_indexed, u32 index_offset) {
    RENDERER_TRACE;
    CPU_PROF(0, "Draw");
    CpuProf::ctx = 1;

    scheduler.PopPendingOperations();

    if (!FilterDraw()) {
        return;
    }

    const auto& regs = liverpool->regs;
    const GraphicsPipeline* pipeline;
    {
        CPU_PROF(8, "GFX SyncShader+GetPipeline");
        SyncGraphicsShaderCode();
        pipeline = pipeline_cache.GetGraphicsPipeline();
    }
    if (!pipeline) {
        return;
    }

    PrepareRenderState(pipeline);
    if (!BindResources(pipeline)) {
        return;
    }
    const auto state = BeginRendering(pipeline);
    push_data.frag_coord_scale = 1.f / static_cast<float>(render_scale);

    BindVertexBuffers(pipeline);
    if (is_indexed) {
        BindIndexBuffer(index_offset);
    }
    const bool use_xfb = PrepareTransformFeedback(pipeline);

    if (needs_barrier) {
        CPU_PROF(6, "FlushBarriers");
        runtime.FlushBarriers();
    }

    {
        CPU_PROF(9, "Pipeline::BindResources");
        pipeline->BindResources(set_writes, push_data);
    }
    UpdateDynamicState(pipeline, is_indexed);
    scheduler.BeginRendering(state);
    FlushPendingDepthClear();

    const auto& vs_info = pipeline->GetStage(Shader::SwStage::Vertex);
    const auto& fetch_shader = pipeline->GetFetchShader();
    const auto [vertex_offset, instance_offset] = GetDrawOffsets(regs, vs_info, fetch_shader);

    const auto cmdbuf = scheduler.CommandBuffer();
    cmdbuf.bindPipeline(vk::PipelineBindPoint::eGraphics, pipeline->Handle());
    if (use_xfb) {
        BeginTransformFeedback();
    }

    const u32 prof_q = scheduler.ProfBegin();
    if (is_indexed) {
        cmdbuf.drawIndexed(regs.num_indices, regs.num_instances.NumInstances(), 0,
                           s32(vertex_offset), instance_offset);
    } else {
        cmdbuf.draw(regs.num_indices, regs.num_instances.NumInstances(), vertex_offset,
                    instance_offset);
    }
    if (scheduler.GpuProf()) {
        const auto stages = pipeline->GetStages();
        const auto* ps = stages[u32(Shader::SwStage::Fragment)];
        const u64 label = ps ? ps->pgm_hash : vs_info.pgm_hash;
        scheduler.ProfEnd(prof_q, label, 0);
    }
    if (use_xfb) {
        EndTransformFeedback();
    }
    DebugState.IncDrawCall();

    ResetBindings(false);
}

void Rasterizer::DrawIndirect(bool is_indexed, VAddr arg_address, u32 offset, u32 stride,
                              u32 max_count, VAddr count_address, u16 vertex_sgpr_offset,
                              u16 instance_sgpr_offset) {
    RENDERER_TRACE;

    scheduler.PopPendingOperations();

    if (!FilterDraw()) {
        return;
    }

    const DrawIndirectParams params = {
        .vertex_sgpr_offset = vertex_sgpr_offset,
        .instance_sgpr_offset = instance_sgpr_offset,
        .is_indirect = true,
    };
    SyncGraphicsShaderCode();
    const GraphicsPipeline* pipeline = pipeline_cache.GetGraphicsPipeline(params);
    if (!pipeline) {
        return;
    }

    PrepareRenderState(pipeline);
    if (!BindResources(pipeline)) {
        return;
    }
    const auto state = BeginRendering(pipeline);
    push_data.frag_coord_scale = 1.f / static_cast<float>(render_scale);

    BindVertexBuffers(pipeline);
    if (is_indexed) {
        BindIndexBuffer(0, true);
    }

    const auto size = stride * max_count;
    const auto [buffer, base] = buffer_cache.ObtainBuffer(arg_address + offset, size);
    needs_barrier |= runtime.IsBufferAccessed(buffer, base, size);
    bound_buffers.emplace_back(buffer, base, size, vk::AccessFlagBits2::eIndirectCommandRead);

    const VideoCore::Buffer* count_buffer;
    u64 count_offset;
    if (count_address != 0) {
        std::tie(count_buffer, count_offset) = buffer_cache.ObtainBuffer(count_address, 4);
        needs_barrier |= runtime.IsBufferAccessed(count_buffer, count_offset, 4);
        bound_buffers.emplace_back(count_buffer, count_offset, 4,
                                   vk::AccessFlagBits2::eIndirectCommandRead);
    }
    const bool use_xfb = PrepareTransformFeedback(pipeline);

    if (needs_barrier) {
        CPU_PROF(6, "FlushBarriers");
        runtime.FlushBarriers();
    }

    {
        CPU_PROF(9, "Pipeline::BindResources");
        pipeline->BindResources(set_writes, push_data);
    }
    UpdateDynamicState(pipeline, is_indexed);
    scheduler.BeginRendering(state);
    FlushPendingDepthClear();

    const auto cmdbuf = scheduler.CommandBuffer();
    cmdbuf.bindPipeline(vk::PipelineBindPoint::eGraphics, pipeline->Handle());
    if (use_xfb) {
        BeginTransformFeedback();
    }

    if (is_indexed) {
        ASSERT(sizeof(VkDrawIndexedIndirectCommand) == stride);

        if (count_address != 0) {
            cmdbuf.drawIndexedIndirectCount(buffer->Handle(), base, count_buffer->Handle(),
                                            count_offset, max_count, stride);
        } else {
            cmdbuf.drawIndexedIndirect(buffer->Handle(), base, max_count, stride);
        }
        DebugState.IncDrawCall();
    } else {
        ASSERT(sizeof(VkDrawIndirectCommand) == stride);

        if (count_address != 0) {
            cmdbuf.drawIndirectCount(buffer->Handle(), base, count_buffer->Handle(), count_offset,
                                     max_count, stride);
        } else {
            cmdbuf.drawIndirect(buffer->Handle(), base, max_count, stride);
        }
        DebugState.IncDrawCall();
    }
    if (use_xfb) {
        EndTransformFeedback();
    }

    ResetBindings(false);
}

void Rasterizer::DispatchDirect() {
    RENDERER_TRACE;
    CPU_PROF(1, "DispatchDirect");
    CpuProf::ctx = 2;

    scheduler.PopPendingOperations();

    const auto& cs_program = liverpool->GetCsRegs();
    const ComputePipeline* pipeline;
    {
        CPU_PROF(7, "CS SyncShader+GetPipeline");
        SyncShaderCode(cs_program.Address<VAddr>());
        pipeline = pipeline_cache.GetComputePipeline();
    }
    if (!pipeline) {
        return;
    }

    const auto& cs = pipeline->GetStage(Shader::SwStage::Compute);
    if (ExecuteShaderHLE(cs, liverpool->regs, cs_program, *this)) {
        return;
    }

    if (!BindResources(pipeline)) {
        return;
    }

    if (needs_barrier) {
        CPU_PROF(6, "FlushBarriers");
        runtime.FlushBarriers();
    }

    scheduler.EndRendering();
    {
        CPU_PROF(9, "Pipeline::BindResources");
        pipeline->BindResources(set_writes, push_data);
    }

    const auto cmdbuf = scheduler.CommandBuffer();
    cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline->Handle());
    const u32 prof_q = scheduler.ProfBegin();
    cmdbuf.dispatch(cs_program.dim_x, cs_program.dim_y, cs_program.dim_z);
    scheduler.ProfEnd(prof_q, cs.pgm_hash, 1);
    DebugState.IncDispatch();

    // Diagnostic: with SHADPS4_WATCH_ADDR set, read back what a watched buffer write produced.
    if (VideoCore::Watch::Enabled()) {
        for (const auto& desc : cs.buffers) {
            if (!desc.is_written || desc.buffer_type != Shader::BufferType::Guest) {
                continue;
            }
            const auto vs = desc.GetSharp(cs);
            const u64 size = std::min<u64>(vs.GetSize(), 64_KB * 4);
            if (vs.base_address == 0 || size == 0) {
                continue;
            }
            if (const VAddr wb = VideoCore::Watch::Hit(vs.base_address, size)) {
                buffer_cache.ReadMemory(vs.base_address, size, false, false, true);
                u64 nz = 0;
                const auto* q = reinterpret_cast<const u64*>(vs.base_address);
                for (u64 i = 0; i < size / 8; ++i) {
                    nz += q[i] != 0;
                }
                VideoCore::Watch::Log("dispatch_result", wb,
                                      "shader {:#x} dims=({},{},{}) [{:#x},+{:#x}) nonzero_qwords={} of {}",
                                      cs.pgm_hash, cs_program.dim_x, cs_program.dim_y,
                                      cs_program.dim_z, vs.base_address, size, nz, size / 8);
            }
        }
    }

    ResetBindings(true);
}

void Rasterizer::DispatchIndirect(VAddr address, u32 offset, u32 size) {
    RENDERER_TRACE;

    scheduler.PopPendingOperations();

    const auto& cs_program = liverpool->GetCsRegs();
    SyncShaderCode(cs_program.Address<VAddr>());
    const ComputePipeline* pipeline = pipeline_cache.GetComputePipeline();
    if (!pipeline) {
        return;
    }

    if (!BindResources(pipeline)) {
        return;
    }

    const auto [buffer, base] = buffer_cache.ObtainBuffer(address + offset, size);
    needs_barrier |= runtime.IsBufferAccessed(buffer, base, size);
    bound_buffers.emplace_back(buffer, base, size, vk::AccessFlagBits2::eIndirectCommandRead);

    if (needs_barrier) {
        CPU_PROF(6, "FlushBarriers");
        runtime.FlushBarriers();
    }

    scheduler.EndRendering();
    {
        CPU_PROF(9, "Pipeline::BindResources");
        pipeline->BindResources(set_writes, push_data);
    }

    const auto cmdbuf = scheduler.CommandBuffer();
    cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline->Handle());
    const u32 prof_q = scheduler.ProfBegin();
    cmdbuf.dispatchIndirect(buffer->Handle(), base);
    scheduler.ProfEnd(prof_q, pipeline->GetStage(Shader::SwStage::Compute).pgm_hash, 1);
    DebugState.IncDispatch();

    ResetBindings(true);
}

u64 Rasterizer::Flush() {
    const u64 current_tick = scheduler.CurrentTick();
    SubmitInfo info{};
    scheduler.Flush(info);
    return current_tick;
}

void Rasterizer::Finish() {
    scheduler.Finish();
}

void Rasterizer::OnSubmit() {
    buffer_cache.TickFrame();
    texture_cache.ProcessDownloadImages();
    texture_cache.RunGarbageCollector();
    runtime.TickFrame();
}

void Rasterizer::OnWriteData() {
    texture_cache.ProcessDownloadImages();
}

void Rasterizer::OnFence() {
    buffer_cache.RetrackReleasedPages();
    texture_cache.ProcessDownloadImages();
    // Fence values are still written right away: delaying them until the GPU caught up made
    // the game wait on the GPU at every fence and cost more than the readbacks it saved.
    buffer_cache.PrefetchHotReadbacks();
}

void Rasterizer::ProcessPendingReads() {
    buffer_cache.ProcessPendingReads();
}

bool Rasterizer::HasPendingReads() const {
    return buffer_cache.HasPendingReads();
}

bool Rasterizer::BindResources(const Pipeline* pipeline) {
    CPU_PROF(2, "BindResources");
    if (IsComputeImageCopy(pipeline) || IsComputeMetaClear(pipeline) ||
        IsComputeImageClear(pipeline)) {
        return false;
    }

    set_write_index = 0;
    set_writes.clear();
    buffer_infos.clear();
    image_infos.clear();
    snapshot_used = 0;

    bool uses_dma = false;

    // Bind resource buffers and textures.
    Shader::Backend::Bindings binding{};
    push_data = MakeUserData(liverpool->regs);
    for (const auto* stage : pipeline->GetStages()) {
        if (!stage) {
            continue;
        }
        set_writes.resize(set_writes.size() + stage->buffers.size() + stage->images.size() +
                          stage->samplers.size());
        {
            CPU_PROF(3, "BindBuffers");
            BindBuffers(*stage, binding, push_data);
        }
        {
            CPU_PROF(4, "BindTextures");
            BindTextures(*stage, binding);
        }
        uses_dma |= stage->uses_dma;
    }

    if (uses_dma) {
        CPU_PROF(13, "SynchronizeDmaBuffers");
        buffer_cache.SynchronizeDmaBuffers();
    }

    return true;
}

void Rasterizer::BindVertexBuffers(const GraphicsPipeline* pipeline) {
    CPU_PROF(5, "BindVertexBuffers");
    const auto& regs = liverpool->regs;
    VertexInputs<vk::VertexInputAttributeDescription2EXT> attributes;
    VertexInputs<vk::VertexInputBindingDescription2EXT> bindings;
    VertexInputs<vk::VertexInputBindingDivisorDescriptionEXT> divisors;
    VertexInputs<AmdGpu::Buffer> guest_buffers;
    pipeline->GetVertexInputs(attributes, bindings, divisors, guest_buffers,
                              regs.vgt_instance_step_rate_0, regs.vgt_instance_step_rate_1);

    if (instance.IsVertexInputDynamicState()) {
        // Update current vertex inputs.
        const auto cmdbuf = scheduler.CommandBuffer();
        cmdbuf.setVertexInputEXT(bindings, attributes);
    }

    if (bindings.empty()) {
        // If there are no bindings, there is nothing further to do.
        return;
    }

    struct BufferRange {
        VAddr base_address;
        VAddr end_address;
        const VideoCore::Buffer* buffer;
        u64 offset;

        [[nodiscard]] size_t GetSize() const {
            return end_address - base_address;
        }
    };

    // Build list of ranges covering the requested buffers
    VertexInputs<BufferRange> ranges{};
    for (const auto& buffer : guest_buffers) {
        if (buffer.base_address != 0 && buffer.GetSize() > 0) {
            ranges.emplace_back(buffer.base_address, buffer.base_address + buffer.GetSize());
        }
    }

    // Merge connecting ranges together
    VertexInputs<BufferRange> ranges_merged{};
    if (!ranges.empty()) {
        std::ranges::sort(ranges, [](const BufferRange& lhv, const BufferRange& rhv) {
            return lhv.base_address < rhv.base_address;
        });
        ranges_merged.emplace_back(ranges[0]);
        for (auto range : ranges) {
            auto& prev_range = ranges_merged.back();
            if (prev_range.end_address < range.base_address) {
                ranges_merged.emplace_back(range);
            } else {
                prev_range.end_address = std::max(prev_range.end_address, range.end_address);
            }
        }
    }

    // Map buffers for merged ranges
    for (auto& range : ranges_merged) {
        const u64 size = memory->ClampRangeSize(range.base_address, range.GetSize());
        std::tie(range.buffer, range.offset) = buffer_cache.ObtainBuffer(range.base_address, size);
        needs_barrier |= runtime.IsBufferAccessed(range.buffer, range.offset, size);
        bound_buffers.emplace_back(range.buffer, range.offset, size,
                                   vk::AccessFlagBits2::eVertexAttributeRead);
    }

    // Bind vertex buffers
    VertexInputs<vk::Buffer> host_buffers;
    VertexInputs<vk::DeviceSize> host_offsets;
    VertexInputs<vk::DeviceSize> host_sizes;
    VertexInputs<vk::DeviceSize> host_strides;
    for (const auto& buffer : guest_buffers) {
        if (buffer.base_address != 0 && buffer.GetSize() > 0) {
            const auto host_buffer_info =
                std::ranges::find_if(ranges_merged, [&](const BufferRange& range) {
                    return buffer.base_address >= range.base_address &&
                           buffer.base_address < range.end_address;
                });
            ASSERT(host_buffer_info != ranges_merged.cend());
            host_buffers.emplace_back(host_buffer_info->buffer->Handle());
            host_offsets.push_back(host_buffer_info->offset + buffer.base_address -
                                   host_buffer_info->base_address);
        } else {
            host_buffers.emplace_back(VK_NULL_HANDLE);
            host_offsets.push_back(0);
        }
        host_sizes.push_back(buffer.GetSize());
        host_strides.push_back(buffer.GetStride());
    }

    const auto cmdbuf = scheduler.CommandBuffer();
    const auto num_buffers = guest_buffers.size();
    if (instance.IsVertexInputDynamicState()) {
        cmdbuf.bindVertexBuffers(0, num_buffers, host_buffers.data(), host_offsets.data());
    } else {
        cmdbuf.bindVertexBuffers2(0, num_buffers, host_buffers.data(), host_offsets.data(),
                                  host_sizes.data(), host_strides.data());
    }
}

void Rasterizer::BindIndexBuffer(u32 index_offset, bool is_indirect) {
    const auto& regs = liverpool->regs;

    // Figure out index type and size.
    const bool is_index16 = regs.index_buffer_type.index_type == AmdGpu::IndexType::Index16;
    const vk::IndexType index_type = is_index16 ? vk::IndexType::eUint16 : vk::IndexType::eUint32;
    const u32 index_size = is_index16 ? sizeof(u16) : sizeof(u32);
    const VAddr base_address = regs.index_base_address.Address<VAddr>();
    const VAddr index_address = base_address + u64(index_offset) * index_size;

    // Bind index buffer.
    const u32 num_indices =
        is_indirect ? regs.max_index_size : std::min(regs.num_indices, regs.max_index_size);
    const u64 requested_size = u64(num_indices) * index_size;
    const u64 mapped_size =
        base_address != 0 ? memory->ClampRangeSize(index_address, requested_size) : 0;
    u32 index_buffer_size = static_cast<u32>(Common::AlignDown(mapped_size, index_size));
    vk::Buffer index_buffer{};
    u64 buffer_offset{};
    if (index_buffer_size != 0) {
        const auto [buffer, offset] = buffer_cache.ObtainBuffer(index_address, index_buffer_size);
        needs_barrier |= runtime.IsBufferAccessed(buffer, offset, index_buffer_size);
        bound_buffers.emplace_back(buffer, offset, index_buffer_size,
                                   vk::AccessFlagBits2::eIndexRead);
        index_buffer = buffer->Handle();
        buffer_offset = offset;
    } else if (!instance.IsMaintenance6Supported()) {
        const auto* null_buffer = buffer_cache.GetNullIndexBuffer();
        index_buffer_size = static_cast<u32>(null_buffer->SizeBytes());
        needs_barrier |= runtime.IsBufferAccessed(null_buffer, 0, index_buffer_size);
        bound_buffers.emplace_back(null_buffer, 0, index_buffer_size,
                                   vk::AccessFlagBits2::eIndexRead);
        index_buffer = null_buffer->Handle();
    }

    const auto cmdbuf = scheduler.CommandBuffer();
    if (instance.IsMaintenance5Supported()) {
        cmdbuf.bindIndexBuffer2KHR(index_buffer, buffer_offset, index_buffer_size, index_type);
    } else {
        cmdbuf.bindIndexBuffer(index_buffer, buffer_offset, index_type);
    }
}

void Rasterizer::ResetBindings(bool is_compute) {
    for (auto& image_id : bound_images) {
        texture_cache.GetImage(image_id).binding = {};
    }
    for (const auto [buffer, offset, size, src_access, writer] : bound_buffers) {
        const auto dst_stage = is_compute ? vk::PipelineStageFlagBits2::eComputeShader
                                          : vk::PipelineStageFlagBits2::eAllGraphics;
        runtime.AccessBuffer(buffer, offset, size, dst_stage, src_access);
        if (src_access & (vk::AccessFlagBits2::eShaderWrite |
                          vk::AccessFlagBits2::eTransformFeedbackWriteEXT)) {
            // Binding other resources may have submitted the commands recorded before this one.
            buffer_cache.TrackArenaWrite(buffer->CpuAddr() + offset, size, writer);
        }
    }
    bound_images.clear();
    bound_buffers.clear();
    needs_barrier = false;
}

bool Rasterizer::IsComputeMetaClear(const Pipeline* pipeline) {
    if (!pipeline->IsCompute()) {
        return false;
    }

    // Most of the time when a metadata is updated with a shader it gets cleared. It means
    // we can skip the whole dispatch and update the tracked state instead. Also, it is not
    // intended to be consumed and in such rare cases (e.g. HTile introspection, CRAA) we
    // will need its full emulation anyways.
    const auto& info = pipeline->GetStage(Shader::SwStage::Compute);

    // Assume if a shader reads metadata, it is a copy shader.
    for (const auto& desc : info.buffers) {
        const VAddr address = desc.GetSharp(info).base_address;
        if (!desc.IsSpecial() && !desc.is_written && texture_cache.IsMeta(address)) {
            return false;
        }
    }

    // Metadata surfaces are tiled and thus need address calculation to be written properly.
    // If a shader wants to encode HTILE, for example, from a depth image it will have to compute
    // proper tile address from dispatch invocation id. This address calculation contains an xor
    // operation so use it as a heuristic for metadata writes that are probably not clears.
    if (!info.has_bitwise_xor) {
        // Assume if a shader writes metadata without address calculation, it is a clear shader.
        for (const auto& desc : info.buffers) {
            const VAddr address = desc.GetSharp(info).base_address;
            if (!desc.IsSpecial() && desc.is_written && texture_cache.ClearMeta(address)) {
                // Assume all slices were updates
                LOG_TRACE(Render_Vulkan, "Metadata update skipped");
                return true;
            }
        }
    }
    return false;
}

bool Rasterizer::IsComputeImageCopy(const Pipeline* pipeline) {
    if (!pipeline->IsCompute()) {
        return false;
    }

    // Ensure shader only has 2 bound buffers
    const auto& cs_pgm = liverpool->GetCsRegs();
    const auto& info = pipeline->GetStage(Shader::SwStage::Compute);
    if (cs_pgm.num_thread_x.full != 64 || info.buffers.size() < 2 || info.buffers.size() > 3 ||
        !info.images.empty()) {
        return false;
    }

    // Those 2 buffers must both be formatted. One must be source and another destination.
    const auto& desc0 = info.buffers[0];
    const auto& desc1 = info.buffers[1];
    if (!desc0.is_formatted || !desc1.is_formatted || desc0.is_written == desc1.is_written) {
        return false;
    }
    if (info.buffers.size() == 3 && info.buffers[2].buffer_type != Shader::BufferType::Flatbuf) {
        return false;
    }

    // Buffers must have the same size and each thread of the dispatch must copy 1 dword of data
    const AmdGpu::Buffer buf0 = desc0.GetSharp(info);
    const AmdGpu::Buffer buf1 = desc1.GetSharp(info);
    if (buf0.GetSize() != buf1.GetSize() || cs_pgm.dim_x != (buf0.GetSize() / 256)) {
        return false;
    }

    // Find images the buffer alias
    const auto image0_id = texture_cache.FindImageFromRange(buf0.base_address, buf0.GetSize());
    if (!image0_id) {
        return false;
    }
    const auto image1_id =
        texture_cache.FindImageFromRange(buf1.base_address, buf1.GetSize(), false);
    if (!image1_id) {
        return false;
    }

    // Image copy must be valid
    VideoCore::Image& image0 = texture_cache.GetImage(image0_id);
    VideoCore::Image& image1 = texture_cache.GetImage(image1_id);
    if (image0.info.guest_size != image1.info.guest_size ||
        image0.info.pitch != image1.info.pitch || image0.info.guest_size != buf0.GetSize() ||
        image0.info.num_bits != image1.info.num_bits) {
        return false;
    }

    // Perform image copy
    VideoCore::Image& src_image = desc0.is_written ? image1 : image0;
    VideoCore::Image& dst_image = desc0.is_written ? image0 : image1;
    runtime.CopyColorAndDepth(&src_image, &dst_image);
    return true;
}

bool Rasterizer::IsComputeImageClear(const Pipeline* pipeline) {
    if (!pipeline->IsCompute()) {
        return false;
    }

    // Ensure shader only has 2 bound buffers
    const auto& cs_pgm = liverpool->GetCsRegs();
    const auto& info = pipeline->GetStage(Shader::SwStage::Compute);
    if (cs_pgm.num_thread_x.full != 64 || info.buffers.size() < 2 || info.buffers.size() > 3 ||
        !info.images.empty()) {
        return false;
    }

    // From those 2 buffers, first must hold the clear vector and second the image being cleared
    const auto& desc0 = info.buffers[0];
    const auto& desc1 = info.buffers[1];
    if (desc0.is_formatted || !desc1.is_formatted || desc0.is_written || !desc1.is_written) {
        return false;
    }
    if (info.buffers.size() == 3 && info.buffers[2].buffer_type != Shader::BufferType::Flatbuf) {
        return false;
    }

    // First buffer must have size of vec4 and second the size of a single layer
    const AmdGpu::Buffer buf0 = desc0.GetSharp(info);
    const AmdGpu::Buffer buf1 = desc1.GetSharp(info);
    const u32 buf1_bpp = AmdGpu::NumBitsPerBlock(buf1.GetDataFmt());
    if (buf0.GetSize() != 16 || (cs_pgm.dim_x * 128ULL * (buf1_bpp / 8)) != buf1.GetSize()) {
        return false;
    }

    // Find image the buffer alias
    const auto image1_id =
        texture_cache.FindImageFromRange(buf1.base_address, buf1.GetSize(), false);
    if (!image1_id) {
        return false;
    }

    // Image clear must be valid
    VideoCore::Image& image1 = texture_cache.GetImage(image1_id);
    if (image1.info.guest_size != buf1.GetSize() || image1.info.num_bits != buf1_bpp ||
        image1.info.props.is_depth) {
        return false;
    }

    // Perform image clear
    const float* values = reinterpret_cast<float*>(buf0.base_address);
    const vk::ClearValue clear = {
        .color = {.float32 = std::array<float, 4>{values[0], values[1], values[2], values[3]}},
    };
    const VideoCore::SubresourceRange range = {
        .base =
            {
                .level = 0,
                .layer = 0,
            },
        .extent = image1.info.resources,
    };
    runtime.ClearImage(&image1, range, clear);
    return true;
}

std::pair<const VideoCore::Buffer*, u64> Rasterizer::SnapshotBuffer(const VideoCore::Buffer* src,
                                                                    u64 src_offset, u64 size) {
    constexpr u64 SnapshotSize = 64_MB;
    if (size > SnapshotSize) {
        LOG_WARNING(Render_Vulkan, "Overlapping buffer read of {:#x} bytes too large to snapshot",
                    size);
        return {src, src_offset};
    }
    if (!snapshot_buffer) {
        snapshot_buffer = std::make_unique<VideoCore::Buffer>(
            instance, 0, SnapshotSize, VideoCore::MemoryType::DeviceLocal, "Overlap Snapshot");
    }
    const u64 align = std::max<u64>(instance.StorageMinAlignment(), 256);
    if (snapshot_used + size > SnapshotSize) {
        snapshot_used = 0; // Reuse is ordered by the runtime's buffer barriers.
    }
    const u64 dst_offset = snapshot_used;
    snapshot_used = Common::AlignUp(snapshot_used + size, align);
    const vk::BufferCopy copy{.srcOffset = src_offset, .dstOffset = dst_offset, .size = size};
    runtime.CopyBuffer(src, snapshot_buffer.get(), std::span{&copy, 1});
    return {snapshot_buffer.get(), dst_offset};
}

void Rasterizer::BindDynamicBuffers(const Shader::Info& stage) {
    static constexpr u32 MaxTableEntries = 64;
    static constexpr u64 MaxEntrySize = 64_MB;
    for (const auto& desc : stage.dynamic_buffers) {
        const VAddr table = desc.GetTableAddress(stage);
        const u32 stride = desc.stride_dw * sizeof(u32);
        std::optional<AmdGpu::Buffer> first;
        u32 num_entries = 0;
        for (; num_entries < MaxTableEntries; ++num_entries) {
            const VAddr entry = table + u64{num_entries} * stride;
            if (!memory->IsRangeMapped(entry, sizeof(AmdGpu::Buffer))) {
                break;
            }
            AmdGpu::Buffer vsharp;
            std::memcpy(&vsharp, reinterpret_cast<const void*>(entry), sizeof(vsharp));
            if (vsharp.base_address == 0 && vsharp.num_records == 0) {
                continue;
            }
            // The table has no known size. Its entries describe the same kind of buffer, so it
            // ends where the data stops looking like the first one.
            if (!vsharp.Valid() ||
                (first && (vsharp.stride != first->stride ||
                           vsharp.data_format != first->data_format ||
                           vsharp.num_format != first->num_format))) {
                break;
            }
            const u64 size = std::min<u64>(vsharp.GetSize(), MaxEntrySize);
            if (size == 0) {
                continue;
            }
            if (!memory->IsRangeMapped(vsharp.base_address, size)) {
                break;
            }
            if (!first) {
                first = vsharp;
            }
            auto flags = VideoCore::ObtainBufferFlags::IgnoreStreamBuffer;
            vk::AccessFlags2 access = vk::AccessFlagBits2::eShaderRead;
            if (desc.is_written) {
                flags |= VideoCore::ObtainBufferFlags::IsWritten;
                access |= vk::AccessFlagBits2::eShaderWrite;
            }
            const auto [buffer, offset] =
                buffer_cache.ObtainBuffer(vsharp.base_address, size, flags);
            needs_barrier |= runtime.IsBufferAccessed(buffer, offset, size, desc.is_written);
            const u64 writer =
                desc.is_written
                    ? HashCombine(stage.pgm_hash, Shader::NUM_BUFFERS +
                                                      u64(&desc - stage.dynamic_buffers.data()))
                    : 0;
            bound_buffers.emplace_back(buffer, offset, size, access, writer);
            if (desc.is_written) {
                texture_cache.InvalidateMemoryFromGPU(vsharp.base_address, size);
            }
        }
        if (num_entries != 0) {
            const u32 size = num_entries * stride;
            const auto [buffer, offset] = buffer_cache.ObtainBuffer(
                table, size, VideoCore::ObtainBufferFlags::IgnoreStreamBuffer);
            needs_barrier |= runtime.IsBufferAccessed(buffer, offset, size);
            bound_buffers.emplace_back(buffer, offset, size, vk::AccessFlagBits2::eShaderRead);
        }
    }
}

void Rasterizer::BindBuffers(const Shader::Info& stage, Shader::Backend::Bindings& binding,
                             Shader::PushData& push_data) {
    const u64 alignment = instance.StorageMinAlignment();
    if (stage.uses_dma) {
        BindDynamicBuffers(stage);
    }
    // Ranges this stage writes through buffer bindings. A read-only binding that overlaps one of
    // them at a different base is an overlapping move (e.g. Horizon Zero Dawn compacts its
    // texture pool with a compute "memmove" by a few KB). GCN runs such dispatches in order so
    // every element is read before it is overwritten; Vulkan gives no such order, so the read side
    // gets a snapshot copy taken before the dispatch.
    boost::container::small_vector<std::pair<VAddr, u64>, 8> written_ranges;
    for (const auto& desc : stage.buffers) {
        if (desc.is_written && desc.buffer_type == Shader::BufferType::Guest) {
            const auto vs = desc.GetSharp(stage);
            if (vs.base_address != 0 && vs.GetSize() != 0) {
                written_ranges.emplace_back(vs.base_address, vs.GetSize());
            }
        }
    }
    for (const auto& desc : stage.buffers) {
        const auto src_access =
            vk::AccessFlagBits2::eShaderRead |
            (desc.is_written ? vk::AccessFlagBits2::eShaderWrite : vk::AccessFlagBits2::eNone);
        if (desc.IsSpecial()) {
            if (desc.buffer_type == Shader::BufferType::GdsBuffer) {
                const auto* gds_buf = buffer_cache.GetGdsBuffer();
                buffer_infos.emplace_back(gds_buf->Handle(), 0, gds_buf->SizeBytes());
                needs_barrier |=
                    runtime.IsBufferAccessed(gds_buf, 0, gds_buf->SizeBytes(), desc.is_written);
                bound_buffers.emplace_back(gds_buf, 0, gds_buf->SizeBytes(), src_access);
            } else if (desc.buffer_type == Shader::BufferType::Flatbuf) {
                auto& vk_buffer = buffer_cache.GetStreamBuffer();
                const u32 ubo_size = stage.flattened_ud_buf.size() * sizeof(u32);
                const u64 offset =
                    vk_buffer.Copy(stage.flattened_ud_buf.data(), ubo_size, alignment);
                buffer_infos.emplace_back(vk_buffer.Handle(), offset, ubo_size);
            } else if (desc.buffer_type == Shader::BufferType::ClipPlanes) {
                // Permutations compiled without enabled planes never read the buffer, so the
                // declared binding is satisfied with a null descriptor instead of a copy.
                if (liverpool->regs.clipper_control.user_clip_plane_enable == 0) {
                    buffer_infos.emplace_back(VK_NULL_HANDLE, 0, VK_WHOLE_SIZE);
                } else {
                    auto& vk_buffer = buffer_cache.GetStreamBuffer();
                    std::array<float, AmdGpu::NUM_CLIP_PLANES * 4> planes{};
                    for (u32 i = 0; i < AmdGpu::NUM_CLIP_PLANES; ++i) {
                        const auto& plane = liverpool->regs.clip_user_data[i];
                        planes[i * 4 + 0] = std::bit_cast<float>(plane.data_x);
                        planes[i * 4 + 1] = std::bit_cast<float>(plane.data_y);
                        planes[i * 4 + 2] = std::bit_cast<float>(plane.data_z);
                        planes[i * 4 + 3] = std::bit_cast<float>(plane.data_w);
                    }
                    const u32 ubo_size = static_cast<u32>(sizeof(planes));
                    const u64 offset = vk_buffer.Copy(planes.data(), ubo_size, alignment);
                    buffer_infos.emplace_back(vk_buffer.Handle(), offset, ubo_size);
                }
            } else if (desc.buffer_type == Shader::BufferType::BdaPagetable) {
                const auto* bda_buffer = buffer_cache.GetBdaPageTableBuffer();
                buffer_infos.emplace_back(bda_buffer->Handle(), 0, bda_buffer->SizeBytes());
                needs_barrier |= runtime.IsBufferAccessed(bda_buffer, 0, bda_buffer->SizeBytes());
            } else if (desc.buffer_type == Shader::BufferType::FaultBuffer) {
                const auto* fault_buffer = buffer_cache.GetFaultBuffer();
                buffer_infos.emplace_back(fault_buffer->Handle(), 0, fault_buffer->SizeBytes());
            } else if (desc.buffer_type == Shader::BufferType::SharedMemory) {
                auto& lds_buffer = buffer_cache.GetStreamBuffer();
                const auto& cs_program = liverpool->GetCsRegs();
                const auto lds_size = cs_program.SharedMemSize() * cs_program.NumWorkgroups();
                const auto [data, offset] = lds_buffer.Map(lds_size, alignment);
                std::memset(data, 0, lds_size);
                lds_buffer.Commit();
                buffer_infos.emplace_back(lds_buffer.Handle(), offset, lds_size);
            } else {
                UNREACHABLE_MSG("Unexpected buffer type {}", u32(desc.buffer_type));
            }
        } else {
            const auto vsharp = desc.GetSharp(stage);
            if (vsharp.base_address == 0 || vsharp.GetSize() == 0) {
                buffer_infos.emplace_back(VK_NULL_HANDLE, 0, VK_WHOLE_SIZE);
            } else {
                u64 size = memory->ClampRangeSize(vsharp.base_address, vsharp.GetSize());
                // Games use "unbounded" V#s (num_records ~0xFFFFFFFF) to address memory freely.
                // Binding the whole mapping (often hundreds of MB) through the buffer cache makes
                // every draw re-validate that range, which can drop a game to ~0 FPS. Limit the
                // window; out-of-window reads return zero by robust buffer access.
                static const u64 unbounded_cap = [] {
                    const char* env = std::getenv("SHADPS4_UNBOUNDED_CAP_MB");
                    return (env ? std::strtoull(env, nullptr, 10) : 64ULL) * 1_MB;
                }();
                const bool unbounded = vsharp.GetSize() >= 0xF0000000ULL;
                if (unbounded && unbounded_cap != 0 && size > unbounded_cap) {
                    size = unbounded_cap;
                }
                if (size != vsharp.GetSize()) {
                    // Some games hit this on every draw; report each shader once so the log
                    // does not cost frame time.
                    static std::mutex clamp_log_mutex;
                    static std::unordered_set<u64> clamp_logged;
                    std::scoped_lock lk{clamp_log_mutex};
                    if (clamp_logged.insert(stage.pgm_hash).second) {
                        LOG_WARNING(Render,
                                    "Clamped size from {} to {} for stage {:#x} base {:#x}",
                                    vsharp.GetSize(), size, stage.pgm_hash,
                                    vsharp.base_address);
                    }
                }
                VideoCore::ObtainBufferFlags flags = {};
                if (desc.is_written) {
                    flags |= VideoCore::ObtainBufferFlags::IsWritten;
                }
                if (desc.is_formatted) {
                    flags |= VideoCore::ObtainBufferFlags::IsTexelBuffer;
                }
                if (VideoCore::Watch::Enabled()) {
                    if (const VAddr wb = VideoCore::Watch::Hit(vsharp.base_address, size)) {
                        u64 nz = 0;
                        u32 cpu_pages = 0, gpu_pages = 0;
                        const auto* q = reinterpret_cast<const u64*>(vsharp.base_address);
                        for (u64 i = 0; i < size / 8; ++i) {
                            nz += q[i] != 0;
                        }
                        for (u64 off = 0; off < size; off += 4_KB) {
                            cpu_pages += buffer_cache.IsRegionCpuModified(vsharp.base_address + off, 4_KB);
                            gpu_pages += buffer_cache.IsRegionGpuModified(vsharp.base_address + off, 4_KB);
                        }
                        std::string blocks;
                        if (size >= 1_MB) {
                            for (u64 b = 0; b < size; b += 64_KB) {
                                u64 bnz = 0;
                                for (u64 i = b / 8; i < std::min<u64>(size, b + 64_KB) / 8; ++i) {
                                    bnz += q[i] != 0;
                                }
                                blocks += fmt::format("{}", bnz == 0 ? '0' : (bnz < 4096 ? 'p' : 'F'));
                            }
                        }
                        VideoCore::Watch::Log("bind_state", wb, "cpu_nonzero_qwords={} of {} cpu_pages={} gpu_pages={} blocks64k={}",
                                              nz, size / 8, cpu_pages, gpu_pages, blocks);
                        VideoCore::Watch::Log(desc.is_written ? "bind_buffer_rw" : "bind_buffer_ro",
                                              wb, "shader {:#x} stage={} [{:#x},+{:#x}) fmt={} stride={} dfmt={} nfmt={}",
                                              stage.pgm_hash, magic_enum::enum_name(stage.hw_stage),
                                              vsharp.base_address, size, desc.is_formatted,
                                              vsharp.GetStride(),
                                              magic_enum::enum_name(vsharp.GetDataFmt()),
                                              magic_enum::enum_name(vsharp.GetNumberFmt()));
                    }
                }
                auto [buffer, offset] = buffer_cache.ObtainBuffer(vsharp.base_address, size, flags);
                if (!desc.is_written && !written_ranges.empty()) {
                    const bool overlaps = std::ranges::any_of(written_ranges, [&](const auto& w) {
                        return w.first != vsharp.base_address &&
                               w.first < vsharp.base_address + size &&
                               vsharp.base_address < w.first + w.second;
                    });
                    if (overlaps) {
                        std::tie(buffer, offset) = SnapshotBuffer(buffer, offset, size);
                    }
                }
                const u64 offset_aligned = Common::AlignDown(offset, alignment);
                const u64 adjust = offset - offset_aligned;
                if (adjust % 4 != 0) {
                    LOG_WARNING(Render_Vulkan, "Buffer binding in shader {:#x} isn't dword aligned",
                                stage.pgm_hash);
                }
                push_data.AddOffset(binding.buffer, adjust);
                buffer_infos.emplace_back(buffer->Handle(), offset_aligned, size + adjust);
                const u64 writer =
                    desc.is_written ? HashCombine(stage.pgm_hash, u64(&desc - stage.buffers.data()))
                                    : 0;
                bound_buffers.emplace_back(buffer, offset, size, src_access, writer);
                if (desc.is_written) {
                    // Raw storage-buffer writes can also make an aliased cached image stale.
                    texture_cache.InvalidateMemoryFromGPU(vsharp.base_address, size);
                }
                needs_barrier |= runtime.IsBufferAccessed(buffer, offset, size, desc.is_written);
            }
        }

        auto& set_write = set_writes[set_write_index++];
        set_write.dstSet = VK_NULL_HANDLE;
        set_write.dstBinding = binding.unified++;
        set_write.dstArrayElement = 0;
        set_write.descriptorCount = 1;
        set_write.descriptorType = vk::DescriptorType::eStorageBuffer;
        set_write.pBufferInfo = &buffer_infos.back();
        ++binding.buffer;
    }
}

void Rasterizer::BindTextures(const Shader::Info& stage, Shader::Backend::Bindings& binding) {
    const u32 first_image_idx = image_infos.size();
    // To emulate storing to explicit mip levels, build a descriptor array with each mip level.
    boost::container::small_vector<u32, 8> image_descriptor_array_sizes;

    u32 num_images{};
    // Shader image (descriptor) index of each binding, used for the scaled image mask.
    std::array<u8, Shader::NUM_IMAGES> binding_desc_index{};
    u32 desc_index = 0;
    for (const auto& image_desc : stage.images) {
        const u32 this_desc_index = desc_index++;
        const auto tsharp = image_desc.GetSharp(stage);
        const auto data_fmt = tsharp.GetDataFmt();
        const auto num_fmt = tsharp.GetNumberFmt();
        // An FMask T# has no Vulkan format; shaders that read it are specialized to an
        // identity mapping, so a binding that still sees one gets a null image instead.
        if (tsharp.Address() == 0 || data_fmt == AmdGpu::DataFormat::FormatInvalid ||
            AmdGpu::IsFmask(data_fmt)) {
            binding_desc_index[num_images] = static_cast<u8>(this_desc_index);
            image_bindings[num_images++].image_id = {};
            image_descriptor_array_sizes.push_back(1);
            continue;
        }

        if (!memory->IsValidGpuMapping(tsharp.Address(), 0) ||
            !magic_enum::enum_contains(data_fmt) || !magic_enum::enum_contains(num_fmt)) {
            LOG_WARNING(Render_Vulkan,
                        "Rejecting invalid T# address={:#x}, pitch={}, width={}, "
                        "data_format={}, num_format={}",
                        tsharp.Address(), tsharp.pitch, tsharp.width, static_cast<u32>(data_fmt),
                        static_cast<u32>(num_fmt));
            binding_desc_index[num_images] = static_cast<u8>(this_desc_index);
            image_bindings[num_images++].image_id = {};
            image_descriptor_array_sizes.push_back(1);
            continue;
        }

        const Shader::MipStorageFallbackMode mip_fallback_mode = image_desc.mip_fallback_mode;
        const u32 num_bindings = image_desc.NumBindings(stage);

        for (auto i = 0; i < num_bindings; i++) {
            binding_desc_index[num_images] = static_cast<u8>(this_desc_index);
            auto& [image_id, desc] = image_bindings[num_images++];
            std::construct_at(&desc, tsharp, image_desc);

            if (mip_fallback_mode == Shader::MipStorageFallbackMode::ConstantIndex) {
                ASSERT(num_bindings == 1);
                desc.view_info.range.base.level += image_desc.constant_mip_index;
                desc.view_info.range.extent.levels = 1;
            } else if (mip_fallback_mode == Shader::MipStorageFallbackMode::DynamicIndex) {
                desc.view_info.range.base.level += i;
                desc.view_info.range.extent.levels = 1;
            }

            image_id = texture_cache.FindImage(desc);
            auto* image = &texture_cache.GetImage(image_id);
            if (auto depth_image_id = texture_cache.GetAssociatedDepth(*image)) {
                // If this image has an associated depth image, it's a stencil attachment.
                // Redirect the access to the actual depth-stencil buffer.
                image_id = depth_image_id;
                image = &texture_cache.GetImage(image_id);

                const bool float_class =
                    AmdGpu::GetNumberClass(num_fmt) == AmdGpu::NumberClass::Float;
                {
                    static std::mutex logged_mutex;
                    static std::set<std::pair<u32, u32>> logged;
                    std::scoped_lock lk{logged_mutex};
                    if (logged.emplace(static_cast<u32>(data_fmt), static_cast<u32>(num_fmt))
                            .second) {
                        LOG_INFO(Render_Vulkan,
                                 "Stencil read through T# address={:#x} data_format={} "
                                 "num_format={} view_format={} storage={} depth_samples={}",
                                 tsharp.Address(), magic_enum::enum_name(data_fmt),
                                 magic_enum::enum_name(num_fmt),
                                 vk::to_string(desc.view_info.format), image_desc.is_written,
                                 image->info.num_samples);
                    }
                }
                // Vulkan only allows reading the stencil aspect with an unsigned integer sampled
                // type, but a float-class T# makes the shader declare a float image, which gives
                // undefined results. Bind an R8 color copy of the stencil plane instead.
                if (float_class && !image_desc.is_written && image->info.num_samples == 1 &&
                    (image->aspect_mask & vk::ImageAspectFlagBits::eStencil) &&
                    Vulkan::LiverpoolToVK::IsFormatStencilCompatible(desc.view_info.format)) {
                    image_id = texture_cache.GetStencilColorCopy(image_id);
                    image = &texture_cache.GetImage(image_id);
                }
            }
            if (image->binding.is_bound) {
                // The image is already bound. In case if it is about to be used as storage we
                // need to force general layout on it.
                image->binding.force_general |= image_desc.is_written;
            }
            image->binding.is_bound = 1u;
        }

        image_descriptor_array_sizes.push_back(num_bindings);
    }

    // Second pass to re-bind images that were updated after binding
    for (u32 i = 0; i < num_images; ++i) {
        auto& [image_id, desc] = image_bindings[i];
        bool is_storage = desc.type == VideoCore::TextureCache::BindingType::Storage;
        if (!image_id) {
            image_infos.emplace_back(VK_NULL_HANDLE, VK_NULL_HANDLE, vk::ImageLayout::eGeneral);
        } else {
            if (auto& old_image = texture_cache.GetImage(image_id);
                old_image.binding.needs_rebind) {
                old_image.binding = {};
                image_id = texture_cache.FindImage(desc);
            }

            bound_images.emplace_back(image_id);

            auto& image = texture_cache.GetImage(image_id);
            auto& image_view = texture_cache.FindTexture(image_id, desc);
            const auto binding = image.binding;

            // The image is either bound as storage in a separate descriptor or bound as render
            // target in feedback loop. Depth images are excluded because they can't be bound as
            // storage and feedback loop doesn't make sense for them
            if ((binding.force_general || binding.is_target) && !image.info.props.is_depth) {
                if (instance.IsAttachmentFeedbackLoopLayoutSupported() && image.binding.is_target) {
                    needs_barrier |= runtime.Transit(
                        &image, vk::ImageLayout::eAttachmentFeedbackLoopOptimalEXT,
                        vk::PipelineStageFlagBits2::eAllGraphics, vk::AccessFlagBits2::eShaderRead);
                } else {
                    needs_barrier |= runtime.Transit(
                        &image, vk::ImageLayout::eGeneral, vk::PipelineStageFlagBits2::eAllCommands,
                        vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite,
                        desc.view_info.range);
                }
            } else {
                if (is_storage) {
                    needs_barrier |= runtime.Transit(
                        &image, vk::ImageLayout::eGeneral, vk::PipelineStageFlagBits2::eAllCommands,
                        vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite,
                        desc.view_info.range);
                } else {
                    const auto new_layout = image.info.props.is_depth
                                                ? vk::ImageLayout::eDepthStencilReadOnlyOptimal
                                                : vk::ImageLayout::eShaderReadOnlyOptimal;
                    needs_barrier |= runtime.Transit(
                        &image, new_layout, vk::PipelineStageFlagBits2::eAllCommands,
                        vk::AccessFlagBits2::eShaderRead, desc.view_info.range);
                }
            }
            image.usage.storage |= is_storage;
            image.usage.texture |= !is_storage;
            if (image.IsScaled()) {
                // Integer coordinate accesses and size queries in the shader get rescaled.
                const u32 slot = stage.hw_stage == Shader::HwStage::Fragment ? 2 : 0;
                const u32 index = binding_desc_index[i];
                push_data.scaled_images[slot + index / 32] |= 1u << (index % 32);
            }

            image_infos.emplace_back(VK_NULL_HANDLE, *image_view.image_view,
                                     image.backing->state.layout);
        }
    }

    u32 image_info_idx = first_image_idx;
    u32 image_binding_idx = 0;
    for (u32 array_size : image_descriptor_array_sizes) {
        const auto& [_, desc] = image_bindings[image_binding_idx];
        const bool is_storage = desc.type == VideoCore::TextureCache::BindingType::Storage;
        auto& set_write = set_writes[set_write_index++];
        set_write.dstSet = VK_NULL_HANDLE;
        set_write.dstBinding = binding.unified;
        set_write.dstArrayElement = 0;
        set_write.descriptorCount = array_size;
        set_write.descriptorType =
            is_storage ? vk::DescriptorType::eStorageImage : vk::DescriptorType::eSampledImage;
        set_write.pImageInfo = &image_infos[image_info_idx];

        image_info_idx += array_size;
        image_binding_idx += array_size;
        binding.unified += array_size;
    }

    for (const auto& sampler : stage.samplers) {
        auto ssharp = sampler.GetSharp(stage);
        if (!ssharp.Valid() || (ssharp.border_color_type.Value() == AmdGpu::BorderColor::Custom &&
                                liverpool->regs.ta_bc_base.Address() == 0)) {
            LOG_WARNING(Render_Vulkan,
                        "Rejecting invalid S# max_aniso={}, filter_mode={}, mip_filter={}, "
                        "border_color_type={}, border_color_base={:#x}",
                        static_cast<u32>(ssharp.max_aniso.Value()),
                        static_cast<u32>(ssharp.filter_mode.Value()),
                        static_cast<u32>(ssharp.mip_filter.Value()),
                        static_cast<u32>(ssharp.border_color_type.Value()),
                        liverpool->regs.ta_bc_base.Address());
            ssharp = AmdGpu::Sampler{};
        }
        const auto vk_sampler =
            texture_cache.GetSampler(ssharp, liverpool->regs.ta_bc_base, sampler.is_depth);
        image_infos.emplace_back(vk_sampler, VK_NULL_HANDLE, vk::ImageLayout::eGeneral);
        auto& set_write = set_writes[set_write_index++];
        set_write.dstSet = VK_NULL_HANDLE;
        set_write.dstBinding = binding.unified++;
        set_write.dstArrayElement = 0;
        set_write.descriptorCount = 1;
        set_write.descriptorType = vk::DescriptorType::eSampler;
        set_write.pImageInfo = &image_infos.back();
    }
}

RenderState Rasterizer::BeginRendering(const GraphicsPipeline* pipeline) {
    attachment_feedback_loop = false;
    const auto& regs = liverpool->regs;
    const auto& key = pipeline->GetGraphicsKey();
    RenderState state;
    state.width = instance.GetMaxFramebufferWidth();
    state.height = instance.GetMaxFramebufferHeight();
    state.num_layers = std::numeric_limits<u16>::max();
    state.num_color_attachments = std::bit_width(key.mrt_mask);
    // Give every attachment of this pass the same host scale before rendering, otherwise the
    // pass has to fall back to native size and only covers a corner of the scaled attachments.
    u32 pass_scale = 0;
    for (auto cb = 0u; cb < state.num_color_attachments; ++cb) {
        auto& [image_id, desc] = cb_descs[cb];
        if (!image_id) {
            continue;
        }
        if (texture_cache.GetImage(image_id).binding.needs_rebind) {
            image_id = bound_images.emplace_back(texture_cache.FindImage(desc));
        }
        pass_scale = std::max(pass_scale, texture_cache.GetImage(image_id).scale);
    }
    const auto rebind_depth = [&] {
        // The image may have been merged into another one while binding textures or other targets.
        if (db_desc.image_id && texture_cache.GetImage(db_desc.image_id).binding.needs_rebind) {
            db_desc.image_id = bound_images.emplace_back(texture_cache.FindImage(db_desc.desc));
        }
    };
    rebind_depth();
    if (db_desc.image_id) {
        pass_scale = std::max(pass_scale, texture_cache.GetImage(db_desc.image_id).scale);
    }
    if (pass_scale > 1) {
        for (auto cb = 0u; cb < state.num_color_attachments; ++cb) {
            if (auto& image_id = cb_descs[cb].image_id; image_id) {
                image_id = texture_cache.MatchTargetScale(image_id, pass_scale);
            }
        }
        if (db_desc.image_id) {
            db_desc.image_id = texture_cache.MatchTargetScale(db_desc.image_id, pass_scale);
        }
    }

    u32 min_scale = std::numeric_limits<u32>::max();
    u32 max_scale = 0;
    boost::container::static_vector<const VideoCore::Image*, AmdGpu::NUM_COLOR_BUFFERS + 1>
        attachments;
    for (auto cb = 0u; cb < state.num_color_attachments; ++cb) {
        auto& [image_id, desc] = cb_descs[cb];
        if (!image_id) {
            state.color_attachments[cb] = {};
            continue;
        }
        auto* image = &texture_cache.GetImage(image_id);
        if (image->binding.needs_rebind) {
            image_id = bound_images.emplace_back(texture_cache.FindImage(desc));
            image = &texture_cache.GetImage(image_id);
        }
        texture_cache.UpdateImage(image_id);
        runtime.SetBackingSamples(image, key.color_samples[cb]);
        const auto& image_view = texture_cache.FindRenderTarget(image_id, desc);
        const auto slice = image_view.info.range.base.layer;
        const auto mip = image_view.info.range.base.level;

        const auto& col_buf = regs.color_buffers[cb];
        const bool is_clear = texture_cache.IsMetaCleared(col_buf.CmaskAddress(), slice);
        texture_cache.TouchMeta(col_buf.CmaskAddress(), slice, false);

        if (image->binding.is_bound) {
            ASSERT_MSG(!image->binding.force_general,
                       "Having image both as storage and render target is unsupported");
            runtime.FlushBarriers();
            needs_barrier |=
                runtime.Transit(image,
                                instance.IsAttachmentFeedbackLoopLayoutSupported()
                                    ? vk::ImageLayout::eAttachmentFeedbackLoopOptimalEXT
                                    : vk::ImageLayout::eGeneral,
                                vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                                vk::AccessFlagBits2::eColorAttachmentWrite |
                                    vk::AccessFlagBits2::eColorAttachmentRead);
            attachment_feedback_loop = true;
        } else {
            needs_barrier |= runtime.Transit(image, vk::ImageLayout::eColorAttachmentOptimal,
                                             vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                                             vk::AccessFlagBits2::eColorAttachmentWrite |
                                                 vk::AccessFlagBits2::eColorAttachmentRead,
                                             desc.view_info.range);
        }

        state.width = std::min<u32>(state.width, image->HostWidth(mip));
        state.height = std::min<u32>(state.height, image->HostHeight(mip));
        state.num_layers = std::min<u32>(state.num_layers, image_view.info.range.extent.layers);
        min_scale = std::min(min_scale, image->scale);
        max_scale = std::max(max_scale, image->scale);
        attachments.push_back(image);

        const auto clear_value =
            is_clear ? LiverpoolToVK::ColorBufferClearValue(col_buf) : vk::ClearValue{};
        auto& attachment = state.color_attachments[cb];
        attachment.image_view = *image_view.image_view;
        attachment.image_layout = image->backing->state.layout;
        attachment.clear_value = clear_value.color.uint32;
        attachment.is_clear = is_clear;

        image->usage.render_target = 1u;
    }
    for (u32 cb = state.num_color_attachments; cb < state.color_attachments.size(); ++cb) {
        state.color_attachments[cb] = {};
    }

    rebind_depth();
    if (auto image_id = db_desc.image_id; image_id) {
        auto& desc = db_desc.desc;
        const auto htile_address = regs.depth_htile_data_base.GetAddress();
        const auto& image_view = texture_cache.FindDepthTarget(image_id, desc);
        auto& image = texture_cache.GetImage(image_id);

        const auto slice = image_view.info.range.base.layer;
        const bool is_depth_clear =
            (regs.depth_render_control.depth_clear_enable && regs.depth_control.depth_enable &&
             regs.depth_control.depth_write_enable) ||
            texture_cache.IsMetaCleared(htile_address, slice);
        const bool is_stencil_clear = regs.depth_render_control.stencil_clear_enable;
        if (VideoCore::Watch::Enabled()) {
            if (const VAddr wb =
                    VideoCore::Watch::Hit(image.info.guest_address, image.info.guest_size)) {
                VideoCore::Watch::Log(is_depth_clear ? "depth_target_clear" : "depth_target", wb,
                                      "uid={} htile={:#x} meta_cleared={} slice={} write={} "
                                      "view_layers={}",
                                      image.image_uid, htile_address,
                                      texture_cache.IsMetaCleared(htile_address, slice), slice,
                                      bool(regs.depth_control.depth_write_enable),
                                      image_view.info.range.extent.layers);
            }
        }
        texture_cache.TouchMeta(htile_address, slice, false);
        ASSERT(desc.view_info.range.extent.levels == 1 && !image.binding.needs_rebind);

        const bool has_stencil = image.info.props.has_stencil;
        // Stencil writes can be enabled while depth writes are off.
        const bool stencil_write =
            has_stencil && regs.depth_control.stencil_enable && !desc.view_info.is_storage;
        const auto new_layout = desc.view_info.is_storage
                                    ? has_stencil ? vk::ImageLayout::eDepthStencilAttachmentOptimal
                                                  : vk::ImageLayout::eDepthAttachmentOptimal
                                : stencil_write
                                    ? vk::ImageLayout::eDepthReadOnlyStencilAttachmentOptimal
                                : has_stencil ? vk::ImageLayout::eDepthStencilReadOnlyOptimal
                                              : vk::ImageLayout::eDepthReadOnlyOptimal;
        needs_barrier |= runtime.Transit(&image, new_layout,
                                         vk::PipelineStageFlagBits2::eEarlyFragmentTests |
                                             vk::PipelineStageFlagBits2::eLateFragmentTests,
                                         vk::AccessFlagBits2::eDepthStencilAttachmentWrite |
                                             vk::AccessFlagBits2::eDepthStencilAttachmentRead,
                                         desc.view_info.range);

        const u32 mip = desc.view_info.range.base.level;
        state.width = std::min<u32>(state.width, image.HostWidth(mip));
        state.height = std::min<u32>(state.height, image.HostHeight(mip));
        state.num_layers = std::min<u32>(state.num_layers, image_view.info.range.extent.layers);
        min_scale = std::min(min_scale, image.scale);
        max_scale = std::max(max_scale, image.scale);
        attachments.push_back(&image);

        auto& attachment = state.depth_stencil_attachment;
        attachment.image_view = *image_view.image_view;
        attachment.image_layout = image.backing->state.layout;
        attachment.clear_value = {};
        attachment.is_clear = 0;

        if (regs.depth_buffer.DepthValid()) {
            attachment.clear_value[0] = is_depth_clear ? std::bit_cast<u32>(regs.depth_clear) : 0u;
            attachment.has_depth = true;
            attachment.depth_clear = is_depth_clear;
            // A DB clear issued through a draw (DEPTH_CLEAR_ENABLE) only clears the pixels the
            // draw covers. Nioh clears and redraws one tile of a shadow atlas this way; a
            // render-pass clear of the whole attachment would wipe the other tiles. Clear only
            // the covered rectangle inside the pass instead. SHADPS4_DEPTHCLEAR_FULL=1 = old.
            static const bool full_clear = [] {
                const char* env = std::getenv("SHADPS4_DEPTHCLEAR_FULL");
                return env && env[0] == '1';
            }();
            if (is_depth_clear && regs.depth_render_control.depth_clear_enable && !full_clear &&
                !texture_cache.IsMetaCleared(htile_address, slice)) {
                if (const auto rect =
                        DrawCoverageRect(regs, image.info.size.width, image.info.size.height)) {
                    const u32 s = image.scale;
                    attachment.depth_clear = false;
                    attachment.clear_value[0] = 0u;
                    pending_depth_clear = vk::ClearRect{
                        .rect = {{rect->offset.x * static_cast<s32>(s),
                                  rect->offset.y * static_cast<s32>(s)},
                                 {rect->extent.width * s, rect->extent.height * s}},
                        .baseArrayLayer = 0,
                        .layerCount = image_view.info.range.extent.layers,
                    };
                    pending_depth_clear_value = std::bit_cast<float>(regs.depth_clear);
                    if (VideoCore::Watch::Enabled()) {
                        if (const VAddr wb = VideoCore::Watch::Hit(image.info.guest_address,
                                                                   image.info.guest_size)) {
                            VideoCore::Watch::Log("depth_clear_rect", wb,
                                                  "uid={} rect={},{} {}x{} value={}",
                                                  image.image_uid, rect->offset.x,
                                                  rect->offset.y, rect->extent.width,
                                                  rect->extent.height,
                                                  pending_depth_clear_value);
                        }
                    }
                }
            }
        }
        if (regs.depth_buffer.StencilValid()) {
            attachment.clear_value[1] = is_stencil_clear ? regs.stencil_clear : 0u;
            attachment.has_stencil = true;
            attachment.stencil_clear = is_stencil_clear;
        }

        image.usage.depth_target = true;
    } else {
        state.depth_stencil_attachment = {};
    }

    if (state.num_layers == std::numeric_limits<u16>::max()) {
        state.num_layers = 1;
    }

    // Draw in the host space of the attachments. With mixed scales the smallest one wins so
    // every attachment stays in bounds; the larger ones only get their native-sized corner.
    render_scale = max_scale == 0 ? 1u : min_scale;
    if (max_scale != 0 && min_scale != max_scale) {
        // Describe each distinct mix once so the offending targets can be identified.
        static std::unordered_set<std::string> reported;
        std::string desc;
        for (const auto* image : attachments) {
            desc += fmt::format(" [{:#x} {}x{} {} x{}]", image->info.guest_address,
                                image->info.size.width, image->info.size.height,
                                vk::to_string(image->info.pixel_format), image->scale);
        }
        if (reported.insert(desc).second) {
            LOG_WARNING(Render_Vulkan, "Render pass mixes attachment scales, using {}:{}",
                        min_scale, desc);
        }
    }

    return state;
}

void Rasterizer::FlushPendingDepthClear() {
    if (!pending_depth_clear) {
        return;
    }
    const vk::ClearAttachment clear{
        .aspectMask = vk::ImageAspectFlagBits::eDepth,
        .clearValue = vk::ClearValue{.depthStencil = {.depth = pending_depth_clear_value}},
    };
    scheduler.CommandBuffer().clearAttachments(clear, *pending_depth_clear);
    pending_depth_clear.reset();
}

void Rasterizer::Resolve() {
    const auto& mrt0_hint = liverpool->last_cb_extent[0];
    const auto& mrt1_hint = liverpool->last_cb_extent[1];
    VideoCore::TextureCache::ImageDesc mrt0_desc{liverpool->regs.color_buffers[0], mrt0_hint};
    VideoCore::TextureCache::ImageDesc mrt1_desc{liverpool->regs.color_buffers[1], mrt1_hint};
    auto& mrt0_image = texture_cache.GetImage(texture_cache.FindImage(mrt0_desc, true));
    auto& mrt1_image = texture_cache.GetImage(texture_cache.FindImage(mrt1_desc, true));

    ScopeMarkerBegin(fmt::format("Resolve:MRT0={:#x}:MRT1={:#x}",
                                 liverpool->regs.color_buffers[0].Address(),
                                 liverpool->regs.color_buffers[1].Address()));
    runtime.ResolveImage(&mrt0_image, &mrt1_image, mrt0_desc.view_info.range,
                         mrt1_desc.view_info.range);
    ScopeMarkerEnd();
}

/// Approximates the pixels a draw covers by viewport 0 clipped by the screen/window/generic
/// (and viewport) scissors, in guest pixels of a w x h surface. Returns nullopt when that covers
/// the whole surface or nothing sensible can be derived (callers then act on the whole surface).
static std::optional<vk::Rect2D> DrawCoverageRect(const AmdGpu::Regs& regs, u32 w, u32 h) {
    s32 x0 = 0, y0 = 0, x1 = static_cast<s32>(w), y1 = static_cast<s32>(h);
    const auto clip = [&](s32 l, s32 t, s32 r, s32 b) {
        x0 = std::max(x0, l);
        y0 = std::max(y0, t);
        x1 = std::min(x1, r);
        y1 = std::min(y1, b);
    };
    clip(regs.screen_scissor.top_left_x, regs.screen_scissor.top_left_y,
         regs.screen_scissor.bottom_right_x, regs.screen_scissor.bottom_right_y);
    clip(s16(regs.window_scissor.top_left_x), s16(regs.window_scissor.top_left_y),
         regs.window_scissor.bottom_right_x, regs.window_scissor.bottom_right_y);
    clip(s16(regs.generic_scissor.top_left_x), s16(regs.generic_scissor.top_left_y),
         regs.generic_scissor.bottom_right_x, regs.generic_scissor.bottom_right_y);
    if (regs.mode_control.vport_scissor_enable) {
        clip(s16(regs.viewport_scissors[0].top_left_x), s16(regs.viewport_scissors[0].top_left_y),
             regs.viewport_scissors[0].bottom_right_x, regs.viewport_scissors[0].bottom_right_y);
    }
    const auto& vp = regs.viewports[0];
    if (vp.xscale != 0.f && !regs.IsClipDisabled()) {
        const auto& vp_ctl = regs.viewport_control;
        const float xo = vp_ctl.xoffset_enable ? vp.xoffset : 0.f;
        const float xs = std::abs(vp_ctl.xscale_enable ? vp.xscale : 1.f);
        const float yo = vp_ctl.yoffset_enable ? vp.yoffset : 0.f;
        const float ys = std::abs(vp_ctl.yscale_enable ? vp.yscale : 1.f);
        clip(static_cast<s32>(std::floor(xo - xs)), static_cast<s32>(std::floor(yo - ys)),
             static_cast<s32>(std::ceil(xo + xs)), static_cast<s32>(std::ceil(yo + ys)));
    }
    if (x1 <= x0 || y1 <= y0) {
        return std::nullopt;
    }
    if (x0 == 0 && y0 == 0 && x1 >= static_cast<s32>(w) && y1 >= static_cast<s32>(h)) {
        return std::nullopt;
    }
    return vk::Rect2D{{x0, y0}, {static_cast<u32>(x1 - x0), static_cast<u32>(y1 - y0)}};
}

void Rasterizer::DepthStencilCopy(bool is_depth, bool is_stencil) {
    auto& regs = liverpool->regs;

    auto read_desc = VideoCore::TextureCache::ImageDesc(
        regs.depth_buffer, regs.depth_view, regs.depth_control,
        regs.depth_htile_data_base.GetAddress(), liverpool->last_db_extent, false);
    auto write_desc = VideoCore::TextureCache::ImageDesc(
        regs.depth_buffer, regs.depth_view, regs.depth_control,
        regs.depth_htile_data_base.GetAddress(), liverpool->last_db_extent, true);

    auto& read_image = texture_cache.GetImage(texture_cache.FindImage(read_desc));
    const auto write_id = texture_cache.FindImage(write_desc);
    auto& write_image = texture_cache.GetImage(write_id);
    // The copy destination is never bound as a target, so its stencil plane is linked here.
    texture_cache.AssociateStencil(write_id, write_desc.info);

    VideoCore::SubresourceRange sub_range;
    sub_range.base.layer = liverpool->regs.depth_view.slice_start;
    sub_range.extent.layers = liverpool->regs.depth_view.NumSlices() - sub_range.base.layer;

    ScopeMarkerBegin(fmt::format(
        "DepthStencilCopy:DR={:#x}:SR={:#x}:DW={:#x}:SW={:#x}", regs.depth_buffer.DepthAddress(),
        regs.depth_buffer.StencilAddress(), regs.depth_buffer.DepthWriteAddress(),
        regs.depth_buffer.StencilWriteAddress()));

    if (VideoCore::Watch::Enabled()) {
        const VAddr r = read_image.info.guest_address;
        const VAddr w = write_image.info.guest_address;
        VAddr wb = VideoCore::Watch::Hit(r, read_image.info.guest_size);
        if (!wb) {
            wb = VideoCore::Watch::Hit(w, write_image.info.guest_size);
        }
        if (wb) {
            VideoCore::Watch::Log("db_copy", wb,
                                  "depth={} stencil={} read {:#x} uid={} -> write {:#x} uid={} "
                                  "layers {}+{}",
                                  is_depth, is_stencil, r, read_image.image_uid, w,
                                  write_image.image_uid, sub_range.base.layer,
                                  sub_range.extent.layers);
        }
    }
    runtime.CopyDepthStencil(&read_image, &write_image, sub_range);

    ScopeMarkerEnd();
}

void Rasterizer::FillBuffer(VAddr address, u32 num_bytes, u32 value, bool is_gds) {
    ASSERT_MSG(address % 4 == 0 && num_bytes % 4 == 0,
               "FillBuffer address and size must be a multiple of 4 bytes");
    if (!is_gds) {
        const bool meta_cleared = texture_cache.ClearMeta(address);
        if (VideoCore::Watch::Enabled()) {
            if (const VAddr wb = VideoCore::Watch::Hit(address, num_bytes)) {
                VideoCore::Watch::Log("fill", wb, "[{:#x},+{:#x}) value={:#x}", address,
                                      num_bytes, value);
            }
            if (meta_cleared) {
                if (const auto meta = texture_cache.GetMetaInfo(address)) {
                    const auto& owner = texture_cache.GetImage(meta->owner_id);
                    if (const VAddr wb = VideoCore::Watch::Hit(owner.info.guest_address,
                                                               owner.info.guest_size)) {
                        VideoCore::Watch::Log(
                            "meta_fast_clear", wb,
                            "fill of meta {:#x} (+{:#x}) value={:#x} owner uid={}", address,
                            num_bytes, value, owner.image_uid);
                    }
                }
            }
        }
        if (!buffer_cache.IsRegionGpuModified(address, num_bytes)) {
            u32* buffer = std::bit_cast<u32*>(address);
            std::fill(buffer, buffer + (num_bytes / sizeof(u32)), value);
            return;
        }
    }
    const auto [buffer, offset] = [&] -> std::pair<const VideoCore::Buffer*, u64> {
        if (is_gds) {
            return {buffer_cache.GetGdsBuffer(), address};
        }
        return buffer_cache.ObtainBuffer(address, num_bytes,
                                         VideoCore::ObtainBufferFlags::IsWritten);
    }();
    runtime.FillBuffer(buffer, offset, num_bytes, value);
}

void Rasterizer::CopyBuffer(VAddr dst, VAddr src, u32 num_bytes, bool dst_gds, bool src_gds) {
    CPU_PROF(11, "Rasterizer::CopyBuffer");
    if (VideoCore::Watch::Enabled()) {
        const VAddr wd = dst_gds ? 0 : VideoCore::Watch::Hit(dst, num_bytes);
        const VAddr ws = src_gds ? 0 : VideoCore::Watch::Hit(src, num_bytes);
        if (wd || ws) {
            VideoCore::Watch::Log(
                wd ? "dma_copy_dst" : "dma_copy_src", wd ? wd : ws,
                "dst={:#x}{} src={:#x}{} bytes={:#x} dst_gpu_mod={} src_gpu_mod={} src_img={}",
                dst, dst_gds ? "(gds)" : "", src, src_gds ? "(gds)" : "", num_bytes,
                !dst_gds && buffer_cache.IsRegionGpuModified(dst, num_bytes),
                !src_gds && buffer_cache.IsRegionGpuModified(src, num_bytes),
                !src_gds && bool(texture_cache.FindImageFromRange(src, num_bytes)));
        }
    }
    if (!dst_gds && !buffer_cache.IsRegionGpuModified(dst, num_bytes)) {
        if (!src_gds && !buffer_cache.IsRegionGpuModified(src, num_bytes) &&
            !texture_cache.FindImageFromRange(src, num_bytes)) {
            // Both buffers were not transferred to GPU yet. Can safely copy in host memory.
            std::memcpy(std::bit_cast<void*>(dst), std::bit_cast<void*>(src), num_bytes);
            return;
        }
    }
    texture_cache.InvalidateMemoryFromGPU(dst, num_bytes);
    const auto* gds_buffer = buffer_cache.GetGdsBuffer();
    const auto [src_buffer, src_offset] = [&] -> std::pair<const VideoCore::Buffer*, u64> {
        if (src_gds) {
            return {gds_buffer, src};
        }
        return buffer_cache.ObtainBuffer(src, num_bytes,
                                         VideoCore::ObtainBufferFlags::IsTexelBuffer);
    }();
    const auto [dst_buffer, dst_offset] = [&] -> std::pair<const VideoCore::Buffer*, u64> {
        if (dst_gds) {
            return {gds_buffer, dst};
        }
        return buffer_cache.ObtainBuffer(dst, num_bytes,
                                         VideoCore::ObtainBufferFlags::IsWritten |
                                             VideoCore::ObtainBufferFlags::IsTexelBuffer);
    }();
    const vk::BufferCopy copy = {
        .srcOffset = src_offset,
        .dstOffset = dst_offset,
        .size = num_bytes,
    };
    runtime.CopyBuffer(src_buffer, dst_buffer, std::span{&copy, 1});
}

u32 Rasterizer::ReadDataFromGds(u32 gds_offset) {
    auto* gds_buf = buffer_cache.GetGdsBuffer();
    u32 value;
    std::memcpy(&value, gds_buf->mapped_data.data() + gds_offset, sizeof(u32));
    return value;
}

bool Rasterizer::InvalidateMemory(VAddr addr, u64 size, bool assume_locks) {
    if (!IsMapped(addr, size)) {
        // Not GPU mapped memory, can skip invalidation logic entirely.
        return false;
    }
    buffer_cache.InvalidateMemory(addr, size, assume_locks);
    texture_cache.InvalidateMemory(addr, size);
    return true;
}

void Rasterizer::WriteMemory(void* address, const void* data, u32 size) {
    const VAddr addr = std::bit_cast<VAddr>(address);
    if (size == 0 || !IsMapped(addr, size)) {
        // Labels can also be in host memory.
        std::memcpy(address, data, size);
        return;
    }
    if (buffer_cache.InlineWrite(addr, data, size)) {
        texture_cache.InvalidateMemory(addr, size);
        return;
    }
    // Does what the page fault of a plain store would do.
    InvalidateMemory(addr, size, /*assume_locks=*/true);
    if (!memory->TryWriteBacking(address, data, size)) {
        std::memcpy(address, data, size);
    }
}

static u64 ShaderCodeSize(VAddr code_addr, u64 max_size) {
    const auto* code = reinterpret_cast<const u32*>(code_addr);
    if (code[0] != AmdGpu::TokenMovVccHi) {
        return 0;
    }
    const u64 info_off = (static_cast<u64>(code[1]) + 1) * 2 * sizeof(u32);
    if (info_off + sizeof(AmdGpu::BinaryInfo) > max_size) {
        return 0;
    }
    const auto* info = reinterpret_cast<const AmdGpu::BinaryInfo*>(code_addr + info_off);
    const u64 code_size = info->Valid() ? std::min<u64>(info->length, max_size) : 0;
    return std::max<u64>(code_size, info_off + sizeof(AmdGpu::BinaryInfo));
}

void Rasterizer::SyncShaderCode(VAddr code_addr) {
    // Some games (e.g. Horizon Zero Dawn) copy shader programs into place with the GPU (DMA).
    // Without precise readbacks guest memory still holds the old bytes, so the recompiler would
    // parse stale code and assert. Flush GPU-written program bytes back first.
    constexpr u64 ProbeSize = 256;
    constexpr u64 MaxCodeSize = 64_KB;
    if (code_addr == 0 || !IsMapped(code_addr, ProbeSize)) {
        return;
    }
    u64 size = ProbeSize;
    if (!buffer_cache.HasUnreadGpuData(code_addr, ProbeSize)) {
        // The start is current; check the rest of the program as described by its header.
        size = ShaderCodeSize(code_addr, MaxCodeSize);
        if (size == 0 || !IsMapped(code_addr, size) ||
            !buffer_cache.HasUnreadGpuData(code_addr, size)) {
            return;
        }
    } else {
        size = IsMapped(code_addr, MaxCodeSize) ? MaxCodeSize : ProbeSize;
    }

    // Other games bind most of their memory as one writable buffer, which makes all programs in it
    // look written over and over. Check programs that never change less and less often.
    constexpr u32 MinUnchangedReads = 8;
    constexpr auto MinInterval = std::chrono::milliseconds{1};
    constexpr auto MaxInterval = std::chrono::milliseconds{1000};
    const auto now = std::chrono::steady_clock::now();
    auto& check = shader_code_checks[code_addr];
    if (check.unchanged_reads >= MinUnchangedReads && now < check.next_read) {
        return;
    }
    buffer_cache.ReadMemory(code_addr, size, false, false, /*assume_locks=*/true);

    const u64 code_size = ShaderCodeSize(code_addr, size);
    const u64 hash = XXH3_64bits(reinterpret_cast<const void*>(code_addr), code_size);
    if (code_size == 0 || hash != check.hash) {
        check = {.hash = hash};
        return;
    }
    if (++check.unchanged_reads >= MinUnchangedReads) {
        check.interval = std::clamp(check.interval * 2, MinInterval, MaxInterval);
        check.next_read = now + check.interval;
    }
}

void Rasterizer::SyncGraphicsShaderCode() {
    const auto& regs = liverpool->regs;
    for (u32 i = 0; i < 6; ++i) {
        if (const auto* pgm = regs.ProgramForStage(i); pgm && pgm->address != 0) {
            SyncShaderCode(pgm->Address<VAddr>());
        }
    }
}

bool Rasterizer::ReadMemory(VAddr addr, u64 size, bool assume_locks) {
    if (!IsMapped(addr, size)) {
        // Not GPU mapped memory, can skip invalidation logic entirely.
        return false;
    }
    if (assume_locks && buffer_cache.ReleaseUnwrittenPage(addr)) {
        return true;
    }
    buffer_cache.ReadMemory(addr, size, false, false, assume_locks);
    return true;
}

void Rasterizer::SyncGpuWrittenMemory(VAddr addr, u64 size) {
    if (EmulatorSettings.GetReadbacksMode() == GpuReadbacksMode::Disabled ||
        !IsMapped(addr, size) || !buffer_cache.IsRegionGpuModified(addr, size)) {
        return;
    }
    buffer_cache.ReadMemory(addr, size, false, false, /*assume_locks=*/true);
}

bool Rasterizer::IsMapped(VAddr addr, u64 size) {
    if (size == 0) {
        // There is no memory, so not mapped.
        return false;
    }
    if (static_cast<u64>(addr) > std::numeric_limits<u64>::max() - size) {
        // Memory range wrapped the address space, cannot be mapped.
        return false;
    }
    const auto range = decltype(mapped_ranges)::interval_type::right_open(addr, addr + size);

    Common::RecursiveSharedLock lock{mapped_ranges_mutex};
    return boost::icl::contains(mapped_ranges, range);
}

void Rasterizer::MapMemory(VAddr addr, u64 size) {
    {
        std::scoped_lock lock{mapped_ranges_mutex};
        mapped_ranges += decltype(mapped_ranges)::interval_type::right_open(addr, addr + size);
    }
}

void Rasterizer::RegisterMemory(VAddr addr, u64 size) {
    page_manager.OnGpuMap(addr, size);
}

void Rasterizer::SetMemoryCpuCached(VAddr addr, u64 size, bool is_cached) {
    page_manager.SetCpuCached(addr, size, is_cached);
}

void Rasterizer::UnmapMemory(VAddr addr, u64 size) {
    buffer_cache.InvalidateMemory(addr, size);
    texture_cache.UnmapMemory(addr, size);
    {
        std::scoped_lock lock{mapped_ranges_mutex};
        mapped_ranges -= decltype(mapped_ranges)::interval_type::right_open(addr, addr + size);
    }
}

void Rasterizer::UpdateDynamicState(const GraphicsPipeline* pipeline, const bool is_indexed) const {
    UpdateViewportScissorState();
    UpdateDepthStencilState();
    UpdatePrimitiveState(is_indexed);
    UpdateRasterizationState();
    UpdateColorBlendingState(pipeline);

    auto& dynamic_state = scheduler.GetDynamicState();
    dynamic_state.Commit(instance, scheduler.CommandBuffer());
}

void Rasterizer::UpdateViewportScissorState() const {
    const auto& regs = liverpool->regs;

    const auto combined_scissor_value_tl = [](s16 scr, s16 win, s16 gen, s16 win_offset) {
        return std::max({scr, s16(win + win_offset), s16(gen + win_offset)});
    };
    const auto combined_scissor_value_br = [](s16 scr, s16 win, s16 gen, s16 win_offset) {
        return std::min({scr, s16(win + win_offset), s16(gen + win_offset)});
    };
    const bool enable_offset = !regs.window_scissor.window_offset_disable;

    AmdGpu::Scissor scsr{};
    scsr.top_left_x = combined_scissor_value_tl(
        regs.screen_scissor.top_left_x, s16(regs.window_scissor.top_left_x),
        s16(regs.generic_scissor.top_left_x),
        enable_offset ? regs.window_offset.window_x_offset : 0);
    scsr.top_left_y = combined_scissor_value_tl(
        regs.screen_scissor.top_left_y, s16(regs.window_scissor.top_left_y),
        s16(regs.generic_scissor.top_left_y),
        enable_offset ? regs.window_offset.window_y_offset : 0);
    scsr.bottom_right_x = combined_scissor_value_br(
        regs.screen_scissor.bottom_right_x, regs.window_scissor.bottom_right_x,
        regs.generic_scissor.bottom_right_x,
        enable_offset ? regs.window_offset.window_x_offset : 0);
    scsr.bottom_right_y = combined_scissor_value_br(
        regs.screen_scissor.bottom_right_y, regs.window_scissor.bottom_right_y,
        regs.generic_scissor.bottom_right_y,
        enable_offset ? regs.window_offset.window_y_offset : 0);

    boost::container::static_vector<vk::Viewport, AmdGpu::NUM_VIEWPORTS> viewports;
    boost::container::static_vector<vk::Rect2D, AmdGpu::NUM_VIEWPORTS> scissors;

    if (regs.polygon_control.enable_window_offset &&
        (regs.window_offset.window_x_offset != 0 || regs.window_offset.window_y_offset != 0)) {
        LOG_ERROR(Render_Vulkan,
                  "PA_SU_SC_MODE_CNTL.VTX_WINDOW_OFFSET_ENABLE support is not yet implemented.");
    }

    const auto& vp_ctl = regs.viewport_control;
    for (u32 i = 0; i < AmdGpu::NUM_VIEWPORTS; i++) {
        const auto& vp = regs.viewports[i];
        const auto& vp_d = regs.viewport_depths[i];
        if (vp.xscale == 0) {
            continue;
        }

        const auto zoffset = vp_ctl.zoffset_enable ? vp.zoffset : 0.f;
        const auto zscale = vp_ctl.zscale_enable ? vp.zscale : 1.f;

        vk::Viewport viewport{};

        // https://gitlab.freedesktop.org/mesa/mesa/-/blob/209a0ed/src/amd/vulkan/radv_pipeline_graphics.c#L688-689
        // https://gitlab.freedesktop.org/mesa/mesa/-/blob/209a0ed/src/amd/vulkan/radv_cmd_buffer.c#L3103-3109
        // When the clip space is ranged [-1...1], the zoffset is centered.
        // By reversing the above viewport calculations, we get the following:
        if (regs.clipper_control.clip_space == AmdGpu::ClipSpace::MinusWToW) {
            viewport.minDepth = zoffset - zscale;
            viewport.maxDepth = zoffset + zscale;
        } else {
            viewport.minDepth = zoffset;
            viewport.maxDepth = zoffset + zscale;
        }

        if (!instance.IsDepthRangeUnrestrictedSupported()) {
            // Unrestricted depth range not supported by device. Restrict to valid range.
            viewport.minDepth = std::max(viewport.minDepth, 0.f);
            viewport.maxDepth = std::min(viewport.maxDepth, 1.f);
        }

        if (regs.IsClipDisabled()) {
            // In case if clipping is disabled we patch the shader to convert vertex position
            // from screen space coordinates to NDC by defining a render space as full hardware
            // window range [0..16383, 0..16383] and setting the viewport to its size.
            viewport.x = 0.f;
            viewport.y = 0.f;
            viewport.width =
                float(std::min<u32>(instance.GetMaxViewportWidth(), 16_KB * render_scale));
            viewport.height =
                float(std::min<u32>(instance.GetMaxViewportHeight(), 16_KB * render_scale));
        } else {
            const auto xoffset = vp_ctl.xoffset_enable ? vp.xoffset : 0.f;
            const auto xscale = vp_ctl.xscale_enable ? vp.xscale : 1.f;
            const auto yoffset = vp_ctl.yoffset_enable ? vp.yoffset : 0.f;
            const auto yscale = vp_ctl.yscale_enable ? vp.yscale : 1.f;

            const float scale = static_cast<float>(render_scale);
            viewport.x = (xoffset - xscale) * scale;
            viewport.y = (yoffset - yscale) * scale;
            viewport.width = xscale * 2.0f * scale;
            viewport.height = yscale * 2.0f * scale;
        }

        viewports.push_back(viewport);

        auto vp_scsr = scsr;
        if (regs.mode_control.vport_scissor_enable) {
            vp_scsr.top_left_x =
                std::max(vp_scsr.top_left_x, s16(regs.viewport_scissors[i].top_left_x));
            vp_scsr.top_left_y =
                std::max(vp_scsr.top_left_y, s16(regs.viewport_scissors[i].top_left_y));
            vp_scsr.bottom_right_x = std::min(AmdGpu::Scissor::Clamp(vp_scsr.bottom_right_x),
                                              regs.viewport_scissors[i].bottom_right_x);
            vp_scsr.bottom_right_y = std::min(AmdGpu::Scissor::Clamp(vp_scsr.bottom_right_y),
                                              regs.viewport_scissors[i].bottom_right_y);
        }
        const s32 scale = static_cast<s32>(render_scale);
        scissors.push_back({
            .offset = {vp_scsr.top_left_x * scale, vp_scsr.top_left_y * scale},
            .extent = {vp_scsr.GetWidth() * render_scale, vp_scsr.GetHeight() * render_scale},
        });
    }

    if (viewports.empty()) {
        // Vulkan requires providing at least one viewport.
        constexpr vk::Viewport empty_viewport = {
            .x = -1.0f,
            .y = -1.0f,
            .width = 1.0f,
            .height = 1.0f,
            .minDepth = 0.0f,
            .maxDepth = 1.0f,
        };
        constexpr vk::Rect2D empty_scissor = {
            .offset = {0, 0},
            .extent = {1, 1},
        };
        viewports.push_back(empty_viewport);
        scissors.push_back(empty_scissor);
    }

    auto& dynamic_state = scheduler.GetDynamicState();
    dynamic_state.SetViewports(viewports);
    dynamic_state.SetScissors(scissors);
}

void Rasterizer::UpdateDepthStencilState() const {
    const auto& regs = liverpool->regs;
    auto& dynamic_state = scheduler.GetDynamicState();

    const auto depth_test_enabled =
        regs.depth_control.depth_enable && regs.depth_buffer.DepthValid();
    dynamic_state.SetDepthTestEnabled(depth_test_enabled);
    if (depth_test_enabled) {
        dynamic_state.SetDepthWriteEnabled(regs.depth_control.depth_write_enable &&
                                           !regs.depth_render_control.depth_clear_enable);
        dynamic_state.SetDepthCompareOp(LiverpoolToVK::CompareOp(regs.depth_control.depth_func));
    }

    const auto depth_bounds_test_enabled = regs.depth_control.depth_bounds_enable;
    dynamic_state.SetDepthBoundsTestEnabled(depth_bounds_test_enabled);
    if (depth_bounds_test_enabled) {
        dynamic_state.SetDepthBounds(regs.depth_bounds_min, regs.depth_bounds_max);
    }

    const auto depth_bias_enabled = regs.polygon_control.NeedsBias();
    dynamic_state.SetDepthBiasEnabled(depth_bias_enabled);
    if (depth_bias_enabled) {
        const bool front = regs.polygon_control.enable_polygon_offset_front;
        dynamic_state.SetDepthBias(
            front ? regs.poly_offset.front_offset : regs.poly_offset.back_offset,
            regs.poly_offset.depth_bias,
            (front ? regs.poly_offset.front_scale : regs.poly_offset.back_scale) / 16.f);
    }

    const auto stencil_test_enabled =
        regs.depth_control.stencil_enable && regs.depth_buffer.StencilValid();
    dynamic_state.SetStencilTestEnabled(stencil_test_enabled);
    if (stencil_test_enabled) {
        const StencilOps front_ops{
            .fail_op = LiverpoolToVK::StencilOp(regs.stencil_control.stencil_fail_front),
            .pass_op = LiverpoolToVK::StencilOp(regs.stencil_control.stencil_zpass_front),
            .depth_fail_op = LiverpoolToVK::StencilOp(regs.stencil_control.stencil_zfail_front),
            .compare_op = LiverpoolToVK::CompareOp(regs.depth_control.stencil_ref_func),
        };
        const StencilOps back_ops = regs.depth_control.backface_enable ? StencilOps{
            .fail_op = LiverpoolToVK::StencilOp(regs.stencil_control.stencil_fail_back),
            .pass_op = LiverpoolToVK::StencilOp(regs.stencil_control.stencil_zpass_back),
            .depth_fail_op = LiverpoolToVK::StencilOp(regs.stencil_control.stencil_zfail_back),
            .compare_op = LiverpoolToVK::CompareOp(regs.depth_control.stencil_bf_func),
        } : front_ops;
        dynamic_state.SetStencilOps(front_ops, back_ops);

        const bool stencil_clear = regs.depth_render_control.stencil_clear_enable;
        const auto front = regs.stencil_ref_front;
        const auto back =
            regs.depth_control.backface_enable ? regs.stencil_ref_back : regs.stencil_ref_front;
        // GCN REPLACE_OP writes DB_STENCILREFMASK.STENCILOPVAL, so a face whose stencil ops
        // include ReplaceOp takes its Vulkan reference from op_val.
        const auto& sc = regs.stencil_control;
        const auto uses_op_val = [](AmdGpu::StencilFunc fail, AmdGpu::StencilFunc zpass,
                                    AmdGpu::StencilFunc zfail) {
            return fail == AmdGpu::StencilFunc::ReplaceOp ||
                   zpass == AmdGpu::StencilFunc::ReplaceOp ||
                   zfail == AmdGpu::StencilFunc::ReplaceOp;
        };
        const bool front_op =
            uses_op_val(sc.stencil_fail_front, sc.stencil_zpass_front, sc.stencil_zfail_front);
        const bool back_op =
            regs.depth_control.backface_enable
                ? uses_op_val(sc.stencil_fail_back, sc.stencil_zpass_back, sc.stencil_zfail_back)
                : front_op;
        const auto ref_conflict = [](AmdGpu::CompareFunc func, const AmdGpu::StencilRefMask& ref) {
            return func != AmdGpu::CompareFunc::Always && func != AmdGpu::CompareFunc::Never &&
                   ref.stencil_test_val != ref.stencil_op_val;
        };
        if ((front_op && ref_conflict(regs.depth_control.stencil_ref_func, front)) ||
            (back_op && regs.depth_control.backface_enable &&
             ref_conflict(regs.depth_control.stencil_bf_func, back))) {
            LOG_WARNING(Render_Vulkan, "Stencil test requires test_val while ReplaceOp requires "
                                       "op_val; the stencil test will use op_val");
        }
        dynamic_state.SetStencilReferences(front_op ? front.stencil_op_val : front.stencil_test_val,
                                           back_op ? back.stencil_op_val : back.stencil_test_val);
        dynamic_state.SetStencilWriteMasks(!stencil_clear ? front.stencil_write_mask : 0U,
                                           !stencil_clear ? back.stencil_write_mask : 0U);
        dynamic_state.SetStencilCompareMasks(front.stencil_mask, back.stencil_mask);
    }
}

void Rasterizer::UpdatePrimitiveState(const bool is_indexed) const {
    const auto& regs = liverpool->regs;
    auto& dynamic_state = scheduler.GetDynamicState();

    const auto is_list_topology = [](const AmdGpu::PrimitiveType type) {
        const auto topology = LiverpoolToVK::PrimitiveType(type);
        return topology == vk::PrimitiveTopology::ePointList ||
               topology == vk::PrimitiveTopology::eLineList ||
               topology == vk::PrimitiveTopology::eTriangleList ||
               topology == vk::PrimitiveTopology::eLineListWithAdjacency ||
               topology == vk::PrimitiveTopology::eTriangleListWithAdjacency;
    };
    const auto is_patch_list_topology = [](const AmdGpu::PrimitiveType type) {
        // Quad and rect lists are emulated using tessellation.
        return type == AmdGpu::PrimitiveType::PatchPrimitive ||
               type == AmdGpu::PrimitiveType::QuadList || type == AmdGpu::PrimitiveType::RectList;
    };

    const auto prim_restart =
        (regs.enable_primitive_restart & 1) != 0 &&
        (instance.IsListRestartSupported() || !is_list_topology(regs.primitive_type)) &&
        (instance.IsPatchListRestartSupported() || !is_patch_list_topology(regs.primitive_type));
    ASSERT_MSG(!is_indexed || !prim_restart || regs.primitive_restart_index == 0xFFFF ||
                   regs.primitive_restart_index == 0xFFFFFFFF,
               "Primitive restart index other than -1 is not supported yet");

    const auto cull_mode = LiverpoolToVK::IsPrimitiveCulled(regs.primitive_type)
                               ? LiverpoolToVK::CullMode(regs.polygon_control.CullingMode())
                               : vk::CullModeFlagBits::eNone;
    const auto front_face = LiverpoolToVK::FrontFace(regs.polygon_control.front_face);

    dynamic_state.SetPrimitiveRestartEnabled(prim_restart);
    dynamic_state.SetRasterizerDiscardEnabled(regs.clipper_control.dx_rasterization_kill);
    dynamic_state.SetCullMode(cull_mode);
    dynamic_state.SetFrontFace(front_face);
}

void Rasterizer::UpdateRasterizationState() const {
    const auto& regs = liverpool->regs;
    auto& dynamic_state = scheduler.GetDynamicState();
    dynamic_state.SetLineWidth(regs.line_control.Width());
}

void Rasterizer::UpdateColorBlendingState(const GraphicsPipeline* pipeline) const {
    const auto& regs = liverpool->regs;
    auto& dynamic_state = scheduler.GetDynamicState();
    dynamic_state.SetBlendConstants(regs.blend_constants);
    dynamic_state.SetColorWriteMasks(pipeline->GetGraphicsKey().write_masks);
    dynamic_state.SetAttachmentFeedbackLoopEnabled(attachment_feedback_loop);
}

void Rasterizer::ScopeMarkerBegin(const std::string_view& str, bool from_guest) {
    if ((from_guest && !EmulatorSettings.IsVkGuestMarkersEnabled()) ||
        (!from_guest && !EmulatorSettings.IsVkHostMarkersEnabled())) {
        return;
    }
    const auto cmdbuf = scheduler.CommandBuffer();
    cmdbuf.beginDebugUtilsLabelEXT(vk::DebugUtilsLabelEXT{
        .pLabelName = str.data(),
    });
}

void Rasterizer::ScopeMarkerEnd(bool from_guest) {
    if ((from_guest && !EmulatorSettings.IsVkGuestMarkersEnabled()) ||
        (!from_guest && !EmulatorSettings.IsVkHostMarkersEnabled())) {
        return;
    }
    const auto cmdbuf = scheduler.CommandBuffer();
    cmdbuf.endDebugUtilsLabelEXT();
}

void Rasterizer::ScopedMarkerInsert(const std::string_view& str, bool from_guest) {
    if ((from_guest && !EmulatorSettings.IsVkGuestMarkersEnabled()) ||
        (!from_guest && !EmulatorSettings.IsVkHostMarkersEnabled())) {
        return;
    }
    const auto cmdbuf = scheduler.CommandBuffer();
    cmdbuf.insertDebugUtilsLabelEXT(vk::DebugUtilsLabelEXT{
        .pLabelName = str.data(),
    });
}

void Rasterizer::ScopedMarkerInsertColor(const std::string_view& str, const u32 color,
                                         bool from_guest) {
    if ((from_guest && !EmulatorSettings.IsVkGuestMarkersEnabled()) ||
        (!from_guest && !EmulatorSettings.IsVkHostMarkersEnabled())) {
        return;
    }
    const auto cmdbuf = scheduler.CommandBuffer();
    cmdbuf.insertDebugUtilsLabelEXT(vk::DebugUtilsLabelEXT{
        .pLabelName = str.data(),
        .color = std::array<f32, 4>(
            {(f32)((color >> 16) & 0xff) / 255.0f, (f32)((color >> 8) & 0xff) / 255.0f,
             (f32)(color & 0xff) / 255.0f, (f32)((color >> 24) & 0xff) / 255.0f})});
}

std::thread::id Rasterizer::GetGpuCommandProcessorThread() {
    return liverpool->GetGpuCommandProcessorThread();
}

#ifdef __linux__
u32 Rasterizer::GetGpuCommandProcessorThreadId() {
    return liverpool->GetGpuCommandProcessorThreadId();
}
#endif

VideoCore::Buffer* Rasterizer::GetXfbCounterBuffer() {
    if (!xfb_counter_buffer) {
        xfb_counter_buffer = std::make_unique<VideoCore::Buffer>(instance, 0, 4 * sizeof(u32),
                                                                 VideoCore::MemoryType::DeviceLocal,
                                                                 "Stream-out counters");
    }
    return xfb_counter_buffer.get();
}

bool Rasterizer::PrepareTransformFeedback(const GraphicsPipeline* pipeline) {
    xfb_active_mask = 0;
    const u32 mask = pipeline->GetXfbBufferMask();
    if (!mask) {
        static bool warned = false;
        if (!warned && liverpool->regs.vgt_strmout_config.raw &&
            pipeline->GetGraphicsKey().stage_hashes[u32(Shader::SwStage::Geometry)] != 0) {
            warned = true;
            Shader::XfbTrace("WARNING: stream-out draw with a pipeline that has no xfb mask");
            LOG_ERROR(Render_Vulkan, "Stream-out draw with a pipeline that has no xfb mask");
        }
        return false;
    }
    const auto& regs = liverpool->regs;

    // The copy shader tells where the stream-out V#s come from (cached by hash).
    const auto vc = AmdGpu::GetParams(regs.vs_program);
    auto it = xfb_copy_shaders.find(vc.hash);
    if (it == xfb_copy_shaders.end()) {
        it = xfb_copy_shaders.emplace(vc.hash, Shader::ParseCopyShader(vc.code)).first;
        const auto& data = it->second;
        LOG_INFO(Render_Vulkan,
                 "Stream-out copy shader {:#x}: buffers={:#x} outputs={} attrs={} failed={}",
                 vc.hash, data.xfb_buffer_mask, data.xfb_outputs.size(), data.num_attrs,
                 data.xfb_parse_failed);
        for (const auto& out : data.xfb_outputs) {
            LOG_INFO(Render_Vulkan, "  buf{} +{}: {} ring {:#x}/{:#x}", out.buffer, out.offset,
                     out.pack_half ? "pkrtz" : "dword", out.src[0], out.src[1]);
        }
        for (u32 i = 0; i < 4; i++) {
            const auto& b = data.xfb_buffers[i];
            if (data.xfb_buffer_mask & (1u << i)) {
                LOG_INFO(Render_Vulkan, "  buf{} V#: table_sgpr={} dword_off={} direct_sgpr={}", i,
                         b.table_sgpr, b.table_dword_offset, b.direct_sgpr);
            }
        }
    }
    const auto& copy_data = it->second;
    if (copy_data.xfb_parse_failed || copy_data.xfb_outputs.empty() ||
        copy_data.num_attrs + copy_data.xfb_outputs.size() > Shader::IR::NumParams) {
        return false;
    }

    auto* counter = GetXfbCounterBuffer();
    for (u32 i = 0; i < 4; i++) {
        if (!(mask & copy_data.xfb_buffer_mask & (1u << i))) {
            continue;
        }
        const auto& src = copy_data.xfb_buffers[i];
        AmdGpu::Buffer vsharp{};
        if (src.table_sgpr >= 0 && src.table_sgpr + 1 < 16) {
            const u64 table = (u64(regs.vs_program.user_data[src.table_sgpr]) |
                               (u64(regs.vs_program.user_data[src.table_sgpr + 1]) << 32)) &
                              0xFFFFFFFFFFull;
            const VAddr sharp_addr = table + src.table_dword_offset * sizeof(u32);
            if (!table || !memory->IsValidMapping(sharp_addr, sizeof(vsharp))) {
                Shader::XfbTrace(fmt::format("xfb buf{}: bad V# table {:#x}", i, table));
                continue;
            }
            std::memcpy(&vsharp, reinterpret_cast<const void*>(sharp_addr), sizeof(vsharp));
        } else if (src.direct_sgpr >= 0 && src.direct_sgpr + 4 <= 16) {
            std::memcpy(&vsharp, &regs.vs_program.user_data[src.direct_sgpr], sizeof(vsharp));
        } else {
            continue;
        }
        const VAddr base = vsharp.base_address;
        const u32 size_reg = regs.reg_array[AmdGpu::Regs::VgtStrmoutBufferSize0 + i * 4] * 4;
        u64 size = size_reg ? size_reg : vsharp.GetSize();
        if (!base || !size) {
            continue;
        }
        size = memory->ClampRangeSize(base, size) & ~3ull;
        if (!size) {
            continue;
        }
        static std::unordered_set<u64> logged;
        if (logged.insert(base ^ (u64(i) << 60)).second) {
            Shader::XfbTrace(fmt::format("xfb buf{}: base={:#x} size={:#x} reg={:#x} v#size={:#x} "
                                         "stride={}",
                                         i, base, size, size_reg, vsharp.GetSize(),
                                         pipeline->GetXfbStrides()[i]));
            LOG_INFO(Render_Vulkan,
                     "Stream-out buffer {}: base={:#x} size={:#x} (reg {:#x}, v# {:#x}) "
                     "stride={} bytes",
                     i, base, size, size_reg, vsharp.GetSize(), pipeline->GetXfbStrides()[i]);
        }
        const auto [buffer, offset] = buffer_cache.ObtainBuffer(
            base, static_cast<u32>(size), VideoCore::ObtainBufferFlags::IsWritten);
        texture_cache.InvalidateMemoryFromGPU(base, size);
        needs_barrier |= runtime.IsBufferAccessed(buffer, offset, size, true);
        bound_buffers.emplace_back(buffer, offset, static_cast<u32>(size),
                                   vk::AccessFlagBits2::eTransformFeedbackWriteEXT);
        xfb_bindings[i] = {buffer->Handle(), offset, size};

        if (xfb_counter_init_mask & (1u << i)) {
            runtime.InlineData(counter, i * sizeof(u32), xfb_counter_init_value[i]);
            xfb_counter_init_mask &= ~(1u << i);
        }
        needs_barrier |= runtime.IsBufferAccessed(counter, i * sizeof(u32), sizeof(u32), true);
        xfb_active_mask |= 1u << i;
    }
    return xfb_active_mask != 0;
}

static u32 xfb_trace_draws = 0;

void Rasterizer::BeginTransformFeedback() {
    if (xfb_trace_draws < 16) {
        Shader::XfbTrace(fmt::format("xfb draw {} begin mask={:#x} off={:#x} size={:#x}",
                                     xfb_trace_draws, xfb_active_mask, xfb_bindings[0].offset,
                                     xfb_bindings[0].size));
    }
    const auto cmdbuf = scheduler.CommandBuffer();
    const vk::Buffer counter = GetXfbCounterBuffer()->Handle();
    std::array<vk::Buffer, 4> counters{};
    std::array<vk::DeviceSize, 4> counter_offsets{};
    u32 count = 0;
    for (u32 i = 0; i < 4; i++) {
        if (!(xfb_active_mask & (1u << i))) {
            continue;
        }
        const auto& b = xfb_bindings[i];
        cmdbuf.bindTransformFeedbackBuffersEXT(i, 1, &b.buffer, &b.offset, &b.size);
        counters[i] = counter;
        counter_offsets[i] = i * sizeof(u32);
        count = i + 1;
    }
    cmdbuf.beginTransformFeedbackEXT(0, count, counters.data(), counter_offsets.data());
}

void Rasterizer::EndTransformFeedback() {
    const auto cmdbuf = scheduler.CommandBuffer();
    auto* counter = GetXfbCounterBuffer();
    const vk::Buffer counter_handle = counter->Handle();
    std::array<vk::Buffer, 4> counters{};
    std::array<vk::DeviceSize, 4> counter_offsets{};
    u32 count = 0;
    for (u32 i = 0; i < 4; i++) {
        if (!(xfb_active_mask & (1u << i))) {
            continue;
        }
        counters[i] = counter_handle;
        counter_offsets[i] = i * sizeof(u32);
        count = i + 1;
    }
    cmdbuf.endTransformFeedbackEXT(0, count, counters.data(), counter_offsets.data());
    if (xfb_trace_draws < 16) {
        Shader::XfbTrace(fmt::format("xfb draw {} end", xfb_trace_draws));
        ++xfb_trace_draws;
    }
    for (u32 i = 0; i < 4; i++) {
        if (xfb_active_mask & (1u << i)) {
            runtime.AccessBuffer(counter, i * sizeof(u32), sizeof(u32),
                                 vk::PipelineStageFlagBits2::eTransformFeedbackEXT,
                                 vk::AccessFlagBits2::eTransformFeedbackCounterWriteEXT);
        }
    }
    xfb_active_mask = 0;
}

void Rasterizer::StreamoutBufferUpdate(u32 buffer, u32 source_select, bool update_memory,
                                       VAddr dst_addr, VAddr src_addr, u32 offset_dw) {
    if (!instance.IsTransformFeedbackSupported() || buffer >= 4) {
        return;
    }
    static u32 traced = 0;
    if (traced < 16) {
        ++traced;
        Shader::XfbTrace(fmt::format("STRMOUT_BUFFER_UPDATE buf={} src={} mem={} dst={:#x} "
                                     "src_addr={:#x} offset_dw={:#x}",
                                     buffer, source_select, update_memory, dst_addr, src_addr,
                                     offset_dw));
    }
    auto* counter = GetXfbCounterBuffer();
    if (update_memory && dst_addr) {
        // BUFFER_FILLED_SIZE (bytes) as tracked by the transform feedback counter.
        if (xfb_counter_init_mask & (1u << buffer)) {
            runtime.InlineData(counter, buffer * sizeof(u32), xfb_counter_init_value[buffer]);
            xfb_counter_init_mask &= ~(1u << buffer);
        }
        texture_cache.InvalidateMemoryFromGPU(dst_addr, sizeof(u32));
        const auto [dst_buffer, dst_offset] = buffer_cache.ObtainBuffer(
            dst_addr, sizeof(u32),
            VideoCore::ObtainBufferFlags::IsWritten | VideoCore::ObtainBufferFlags::IsTexelBuffer);
        const vk::BufferCopy copy = {
            .srcOffset = buffer * sizeof(u32),
            .dstOffset = dst_offset,
            .size = sizeof(u32),
        };
        runtime.CopyBuffer(counter, dst_buffer, std::span{&copy, 1});
    }
    switch (source_select) {
    case 0: // BufferOffset: offset from the packet, in dwords.
        xfb_counter_init_value[buffer] = offset_dw * 4;
        xfb_counter_init_mask |= 1u << buffer;
        break;
    case 1: // VgtStrmoutBufferFilledSize: keep appending after the previous data.
        break;
    case 2: { // SrcAddress: offset read from memory.
        if (!buffer_cache.IsRegionGpuModified(src_addr, sizeof(u32))) {
            xfb_counter_init_value[buffer] = *reinterpret_cast<const u32*>(src_addr);
            xfb_counter_init_mask |= 1u << buffer;
        } else {
            const auto [src_buffer, src_offset] = buffer_cache.ObtainBuffer(
                src_addr, sizeof(u32), VideoCore::ObtainBufferFlags::IsTexelBuffer);
            const vk::BufferCopy copy = {
                .srcOffset = src_offset,
                .dstOffset = buffer * sizeof(u32),
                .size = sizeof(u32),
            };
            runtime.CopyBuffer(src_buffer, counter, std::span{&copy, 1});
            xfb_counter_init_mask &= ~(1u << buffer);
        }
        break;
    }
    default:
        break;
    }
}

} // namespace Vulkan
