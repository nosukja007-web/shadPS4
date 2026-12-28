// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <chrono>
#include <optional>
#include <unordered_map>
#include "common/recursive_lock.h"
#include "common/shared_first_mutex.h"
#include "shader_recompiler/frontend/copy_shader.h"
#include "video_core/buffer_cache/buffer_cache.h"
#include "video_core/page_manager.h"
#include "video_core/renderer_vulkan/vk_pipeline_cache.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/texture_cache/texture_cache.h"

namespace AmdGpu {
struct Liverpool;
}

namespace Core {
class MemoryManager;
}

namespace Vulkan {

class GraphicsPipeline;
class Runtime;

class Rasterizer {
public:
    explicit Rasterizer(const Instance& instance, Scheduler& scheduler, Runtime& runtime,
                        AmdGpu::Liverpool* liverpool);
    ~Rasterizer();

    [[nodiscard]] Scheduler& GetScheduler() noexcept {
        return scheduler;
    }

    [[nodiscard]] Runtime& GetRuntime() noexcept {
        return runtime;
    }

    [[nodiscard]] VideoCore::BufferCache& GetBufferCache() noexcept {
        return buffer_cache;
    }

    [[nodiscard]] VideoCore::TextureCache& GetTextureCache() noexcept {
        return texture_cache;
    }

    void Draw(bool is_indexed, u32 index_offset = 0);
    void DrawIndirect(bool is_indexed, VAddr arg_address, u32 offset, u32 size, u32 max_count,
                      VAddr count_address, u16 vertex_sgpr_offset, u16 instance_sgpr_offset);

    void DispatchDirect();
    void DispatchIndirect(VAddr address, u32 offset, u32 size);

    void ScopeMarker(fmt::string_view fmt, fmt::format_args args, auto&& func) {
        if (host_markers_enabled) {
            ScopeMarkerBegin(fmt::vformat(fmt, args));
            func();
            ScopeMarkerEnd();
        } else {
            func();
        }
    }

    void ScopeMarkerBegin(const std::string_view& str, bool from_guest = false);
    void ScopeMarkerEnd(bool from_guest = false);
    void ScopedMarkerInsert(const std::string_view& str, bool from_guest = false);
    void ScopedMarkerInsertColor(const std::string_view& str, const u32 color,
                                 bool from_guest = false);

    void FillBuffer(VAddr address, u32 num_bytes, u32 value, bool is_gds);
    void CopyBuffer(VAddr dst, VAddr src, u32 num_bytes, bool dst_gds, bool src_gds);
    /// Handles IT_STRMOUT_BUFFER_UPDATE for GS stream-out emulated with transform feedback.
    void StreamoutBufferUpdate(u32 buffer, u32 source_select, bool update_memory, VAddr dst_addr,
                               VAddr src_addr, u32 offset_dw);
    u32 ReadDataFromGds(u32 gsd_offset);
    bool InvalidateMemory(VAddr addr, u64 size, bool assume_locks = false);
    bool ReadMemory(VAddr addr, u64 size, bool assume_locks = false);
    /// Flushes GPU-written shader code back to guest memory before it is parsed.
    void SyncShaderCode(VAddr code_addr);
    void SyncGraphicsShaderCode();
    /// Copies [src_offset, +size) of src to a scratch buffer and returns the copy.
    std::pair<const VideoCore::Buffer*, u64> SnapshotBuffer(const VideoCore::Buffer* src,
                                                           u64 src_offset, u64 size);
    bool IsMapped(VAddr addr, u64 size);
    /// Copies GPU-written data in the range back to guest memory, if there is any.
    /// Command processor thread only.
    void SyncGpuWrittenMemory(VAddr addr, u64 size);
    void MapMemory(VAddr addr, u64 size);
    void RegisterMemory(VAddr addr, u64 size);
    /// Stores data from a command packet to memory. Command processor thread only.
    void WriteMemory(void* address, const void* data, u32 size);
    void SetMemoryCpuCached(VAddr addr, u64 size, bool is_cached);
    void UnmapMemory(VAddr addr, u64 size);

    u64 Flush();
    void Finish();
    void OnSubmit();
    /// Runs at a WRITE_DATA packet: finishes pending image downloads, prefetches nothing.
    void OnWriteData();
    /// Runs at every GPU fence (EOP / EOS / RELEASE_MEM): finishes pending image downloads and
    /// starts readback prefetches.
    void OnFence();
    /// Resumes guest threads whose reads of GPU written memory have finished.
    void ProcessPendingReads();
    /// Command processor thread only.
    [[nodiscard]] bool HasPendingReads() const;

    PipelineCache& GetPipelineCache() {
        return pipeline_cache;
    }

    template <typename Func>
    void ForEachMappedRangeInRange(VAddr addr, u64 size, Func&& func) {
        const auto range = decltype(mapped_ranges)::interval_type::right_open(addr, addr + size);
        Common::RecursiveSharedLock lock{mapped_ranges_mutex};
        for (const auto& mapped_range : (mapped_ranges & range)) {
            func(mapped_range);
        }
    }

    std::thread::id GetGpuCommandProcessorThread();
#ifdef __linux__
    u32 GetGpuCommandProcessorThreadId();
#endif

private:
    void PrepareRenderState(const GraphicsPipeline* pipeline);
    RenderState BeginRendering(const GraphicsPipeline* pipeline);
    void Resolve();
    void DepthStencilCopy(bool is_depth, bool is_stencil);
    void EliminateFastClear();

    void UpdateDynamicState(const GraphicsPipeline* pipeline, bool is_indexed) const;
    void UpdateViewportScissorState() const;
    void UpdateDepthStencilState() const;
    void UpdatePrimitiveState(bool is_indexed) const;
    void UpdateRasterizationState() const;
    void UpdateColorBlendingState(const GraphicsPipeline* pipeline) const;

    bool FilterDraw();

    void BindDynamicBuffers(const Shader::Info& stage);

    void BindBuffers(const Shader::Info& stage, Shader::Backend::Bindings& binding,
                     Shader::PushData& push_data);
    void BindTextures(const Shader::Info& stage, Shader::Backend::Bindings& binding);
    bool BindResources(const Pipeline* pipeline);

    void BindVertexBuffers(const GraphicsPipeline* pipeline);
    void BindIndexBuffer(u32 index_offset = 0, bool is_indirect = false);

    void ResetBindings(bool is_compute);

    /// Binds the guest stream-out buffers of a stream-out pipeline. Must run before rendering
    /// begins (may record transfers). Returns true when transform feedback is active.
    bool PrepareTransformFeedback(const GraphicsPipeline* pipeline);
    void BeginTransformFeedback();
    void EndTransformFeedback();
    VideoCore::Buffer* GetXfbCounterBuffer();

    bool IsComputeMetaClear(const Pipeline* pipeline);
    bool IsComputeImageCopy(const Pipeline* pipeline);
    bool IsComputeImageClear(const Pipeline* pipeline);

private:
    friend class VideoCore::BufferCache;

    const Instance& instance;
    Scheduler& scheduler;
    Runtime& runtime;
    VideoCore::PageManager page_manager;
    VideoCore::BufferCache buffer_cache;
    VideoCore::TextureCache texture_cache;
    AmdGpu::Liverpool* liverpool;
    Core::MemoryManager* memory;
    boost::icl::interval_set<VAddr> mapped_ranges;
    Common::SharedFirstMutex mapped_ranges_mutex;
    PipelineCache pipeline_cache;
    const bool host_markers_enabled;
    const bool guest_markers_enabled;

    struct ImageBinding {
        VideoCore::ImageId image_id;
        VideoCore::TextureCache::ImageDesc desc;
    };
    std::array<ImageBinding, Shader::NUM_IMAGES> image_bindings;
    std::array<ImageBinding, AmdGpu::NUM_COLOR_BUFFERS> cb_descs;
    ImageBinding db_desc;

    // Shared by every stage of a draw (images, per-mip storage arrays and samplers), so it needs
    // room for several stages; pointers into it must stay stable, hence the fixed capacity.
    std::unique_ptr<VideoCore::Buffer> snapshot_buffer;
    u64 snapshot_used = 0;
    static constexpr size_t MaxImageInfos = Shader::NUM_IMAGES * 4;
    static constexpr size_t MaxBufferInfos = Shader::NUM_BUFFERS * 4;
    boost::container::static_vector<vk::DescriptorImageInfo, MaxImageInfos> image_infos;
    boost::container::static_vector<vk::DescriptorBufferInfo, MaxBufferInfos> buffer_infos;

    struct BoundBuffer {
        const VideoCore::Buffer* buffer;
        u64 offset;
        u32 size;
        vk::AccessFlags2 src_access;
        /// Identifies the shader binding that writes the buffer.
        u64 writer = 0;
    };
    std::vector<BoundBuffer> bound_buffers;
    std::vector<VideoCore::ImageId> bound_images;

    u32 set_write_index{};
    Pipeline::DescriptorWrites set_writes;
    Shader::PushData push_data;

    struct XfbBinding {
        vk::Buffer buffer;
        vk::DeviceSize offset;
        vk::DeviceSize size;
    };
    std::array<XfbBinding, 4> xfb_bindings{};
    u32 xfb_active_mask{};
    u32 xfb_counter_init_mask{0xF};              ///< Counters that must be (re)initialized
    std::array<u32, 4> xfb_counter_init_value{}; ///< Byte offsets for those counters
    std::unique_ptr<VideoCore::Buffer> xfb_counter_buffer;
    std::unordered_map<u64, Shader::CopyShaderData> xfb_copy_shaders;

    bool attachment_feedback_loop{};
    bool needs_barrier{};

    struct ShaderCodeCheck {
        u64 hash{};
        u32 unchanged_reads{};
        std::chrono::milliseconds interval{};
        std::chrono::steady_clock::time_point next_read{};
    };
    /// GPU written programs that were read back, by address (see SyncShaderCode).
    std::unordered_map<VAddr, ShaderCodeCheck> shader_code_checks;
    u32 render_scale{1}; ///< Host resolution multiplier of the current render pass attachments.
    /// Depth clear limited to the clearing draw's area, recorded once the pass has begun.
    std::optional<vk::ClearRect> pending_depth_clear{};
    float pending_depth_clear_value{};

    void FlushPendingDepthClear();
};

} // namespace Vulkan
