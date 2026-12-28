// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <atomic>
#include <chrono>
#include <deque>
#include <mutex>
#include <semaphore>
#include <span>
#include <unordered_set>
#include <vector>
#include <boost/container/small_vector.hpp>

#include "common/enum.h"
#include "common/interval_set.h"
#include "common/types.h"
#include "video_core/buffer_cache/buffer.h"
#include "video_core/buffer_cache/fault_manager.h"
#include "video_core/buffer_cache/range_set.h"
#include "video_core/renderer_vulkan/vk_semaphore.h"
#include "video_core/renderer_vulkan/vk_staging_buffer_pool.h"
#include "video_core/texture_cache/image.h"

namespace AmdGpu {
struct Liverpool;
}

namespace Core {
class MemoryManager;
}

namespace Vulkan {
class GraphicsPipeline;
struct SubmitInfo;
class Runtime;
class StagingBufferPool;
struct StagingBufferRef;
class TransferQueue;
} // namespace Vulkan

namespace VideoCore {

class TextureCache;
class MemoryTracker;
class PageManager;

enum class ObtainBufferFlags {
    None = 0,
    IsWritten = 1 << 0,
    IsTexelBuffer = 1 << 1,
    IgnoreStreamBuffer = 1 << 2,
    InvalidateTextureCache = 1 << 3,
};
DECLARE_ENUM_FLAG_OPERATORS(ObtainBufferFlags)

class BufferCache {
    static constexpr u64 ADDRESS_SPACE_BITS = 40;
    static constexpr u64 ARENA_PAGE_BITS = 32;
    static constexpr u64 ARENA_PAGE_SIZE = u64{1} << ARENA_PAGE_BITS;
    static constexpr u64 NUM_ARENA_PAGES = u64{1} << (ADDRESS_SPACE_BITS - ARENA_PAGE_BITS);
    static constexpr u64 MIN_BLOCK_SIZE = 16_KB;
    static constexpr u64 STREAM_THRESHOLD = 16_KB;

public:
    explicit BufferCache(const Vulkan::Instance& instance, Vulkan::Scheduler& scheduler,
                         Vulkan::Runtime& runtime, AmdGpu::Liverpool* liverpool,
                         TextureCache& texture_cache, PageManager& tracker);
    ~BufferCache();

    /// Returns a pointer to GDS device local buffer.
    [[nodiscard]] const Buffer* GetGdsBuffer() const noexcept {
        return &gds_buffer;
    }

    [[nodiscard]] const Buffer* GetNullIndexBuffer() const noexcept {
        return null_index_buffer.get();
    }

    /// Retrieves the device local DBA page table buffer.
    [[nodiscard]] Buffer* GetBdaPageTableBuffer() noexcept {
        return bda_pagetable_buffer.get();
    }

    /// Retrieves the fault buffer.
    [[nodiscard]] Buffer* GetFaultBuffer() noexcept {
        return fault_manager->GetFaultBuffer();
    }

    /// Retrieves the stream buffer.
    [[nodiscard]] StreamBuffer& GetStreamBuffer() noexcept {
        return stream_buffer;
    }

    /// Returns minimum granularity of a sparse memory bind.
    u32 GetSparsePageShift() const noexcept {
        return block_shift;
    }

    void TickFrame();

    /// Invalidates any buffer in the logical page range.
    void InvalidateMemory(VAddr device_addr, u64 size, bool assume_locks = false);

    /// Unmark a region as modified from the GPU.
    void UnmarkRegionAsGpuModified(VAddr device_addr, u64 size, bool is_write = false);

    /// Flushes any GPU modified buffer in the logical page range back to CPU memory.
    void ReadMemory(VAddr device_addr, u64 size, bool is_write = false, bool async = false,
                    bool assume_locks = false);

    /// Stores data written by a command packet both to guest memory and, in order with the
    /// recorded commands, to the arena. Avoids reading back the GPU written page the data lands on.
    /// Returns false if the page is not GPU modified or this is not possible.
    bool InlineWrite(VAddr device_addr, const void* data, u32 size);

    /// Handles a command processor read fault on a page the GPU wrote elsewhere: lets the page be
    /// read until the GPU writes it again or signals a fence. Returns false if the data at the
    /// address itself has to be read back.
    bool ReleaseUnwrittenPage(VAddr device_addr);

    /// Traps reads of the released pages in the range again.
    void RetrackReleasedPages(VAddr device_addr = 0, u64 size = ~0ULL);

    /// Returns true if guest memory lacks data the GPU wrote to the range. Unlike
    /// IsRegionGpuModified this is exact to the byte. Command processor thread only.
    [[nodiscard]] bool HasUnreadGpuData(VAddr device_addr, u64 size) const;

    /// Records that the commands being recorded write the range of the arena. The writer
    /// identifies the shader binding used, if any.
    void TrackArenaWrite(VAddr device_addr, u64 size, u64 writer = 0);

    /// Finishes the reads of guest threads whose data has arrived. Command processor thread.
    void ProcessPendingReads();

    [[nodiscard]] bool HasPendingReads() const noexcept {
        return !pending_reads.empty();
    }

    /// Starts copying, at a GPU fence, the GPU-written memory that the CPU has been reading
    /// after fences, and applies earlier copies that have finished. Command processor thread.
    /// Returns true if a copy was queued.
    bool PrefetchHotReadbacks();

    /// Stores GPU-written contents of an image that guest memory doesn't hold yet into the
    /// buffer arena and marks the range GPU-modified. Returns true if anything was stored.
    bool StoreImageToArena(Image& image);

    /// Flushes GPU modified ranges of the uncovered part of the edge pages of an image.
    void ReadEdgeImagePages(const Image& image);

    /// Finds a buffer for the specified region.
    [[nodiscard]] std::pair<const Buffer*, u64> ObtainBuffer(
        VAddr device_addr, u32 size, ObtainBufferFlags flags = ObtainBufferFlags::None);

    /// Attempts to obtain a buffer without modifying the cache contents.
    [[nodiscard]] std::pair<const Buffer*, u64> ObtainBufferForImage(VAddr device_addr, u32 size);

    /// Return true when a region is modified from the CPU
    [[nodiscard]] bool IsRegionCpuModified(VAddr addr, size_t size);

    /// Return true when a region is modified from the GPU
    [[nodiscard]] bool IsRegionGpuModified(VAddr addr, size_t size);

    /// Mark region as modified from the GPU
    void MarkRegionAsGpuModified(VAddr addr, size_t size);

    /// Synchronizes all buffers needed for DMA.
    void SynchronizeDmaBuffers();

    /// Commits pending sparse buffer memory binds. Must be called before every scheduler submit.
    void SubmitPendingArenaBinds(Vulkan::SubmitInfo& info);

private:
    struct ArenaBinds {
        const Buffer* arena;
        boost::container::small_vector<vk::SparseMemoryBind, 32> binds;
    };

    ArenaBinds* BindsForArena(const Buffer* arena) {
        auto it = std::ranges::find(pending_binds, arena, &ArenaBinds::arena);
        if (it != pending_binds.end()) {
            return std::addressof(*it);
        }
        return &pending_binds.emplace_back(arena);
    }

    const Buffer* GetArena(u64 first_block, u64 last_block);

    void EnsureResident(const Buffer* arena, u64 first_block, u64 last_block);

    void DownloadMemory(const Buffer* arena, VAddr device_addr, u64 size, bool async);

    /// Remembers which shader bindings wrote the pages being read back.
    void MarkHotWriters(VAddr page_start, VAddr page_end);

    /// A guest thread waiting for GPU written memory.
    struct ReadRequest {
        VAddr device_addr;
        u64 size;
        bool is_write;
        bool started{};
        std::binary_semaphore done{0};
    };

    /// Advances the request without waiting for the GPU. Returns true once memory is up to date.
    bool AdvanceRead(ReadRequest& request);

    /// Reads back the memory, waiting for the GPU.
    void ReadMemoryBlocking(VAddr device_addr, u64 size, bool is_write, bool async);

    /// Range downloaded for a request, wider since GPU writes come as many small islands.
    std::pair<VAddr, VAddr> ReadWindow(const Buffer* arena, VAddr device_addr, u64 size) const;

    /// Starts copying the pages, and whatever else in the window the GPU is done with, waiting
    /// only for the commands that wrote them. Returns false if this is not possible.
    bool StartTransfer(VAddr device_addr, u64 size);

    /// Writes finished transfers to guest memory. Waits for the ones overlapping the range first.
    void ResolveTransfers(VAddr wait_addr = 0, u64 wait_size = 0);

    /// Returns true if a transfer that has not been written to guest memory overlaps the range.
    [[nodiscard]] bool IsTransferPending(VAddr device_addr, u64 size) const;

    /// Returns the tick of the last commands still running that write the range, or 0.
    u64 PendingWriteTick(VAddr device_addr, u64 size);

    static bool FenceReadbackEnabled();
    static bool TransferReadbackEnabled();

    struct PrefetchIsland {
        const Buffer* arena;
        VAddr addr;
        u64 size;
        u64 dst_offset;
    };

    struct PendingReadback;

    /// Writes downloaded data to guest memory and unprotects the pages it completes.
    void LandIslands(const PendingReadback& readback);

    /// Writes finished prefetch copies to guest memory and unprotects them, except the parts
    /// the GPU wrote again since. Waits for the copies up to wait_tick first.
    void ResolvePrefetchedReadbacks(u64 wait_tick);

    /// Returns the tick of the last pending prefetch with data in the range, or 0.
    u64 PrefetchTick(VAddr device_addr, u64 size) const;

    bool SynchronizeMemory(const Buffer* arena, VAddr device_addr, u32 size, bool is_written,
                           bool is_texel_buffer);

    bool SynchronizeMemoryFromImage(const Buffer* arena, VAddr device_addr, u32 size);
    /// Copies GPU-written images overlapping [device_addr, +size) into the arena, so buffer reads
    /// of render target / storage image memory see what the GPU drew.
    bool SyncStaleImagesToArena(const Buffer* arena, VAddr device_addr, u64 size);

    const Vulkan::Instance& instance;
    Vulkan::Scheduler& scheduler;
    Vulkan::Runtime& runtime;
    Vulkan::StagingBufferPool& staging_pool;
    AmdGpu::Liverpool* liverpool;
    Core::MemoryManager* memory;
    TextureCache& texture_cache;
    std::unique_ptr<MemoryTracker> memory_tracker;

    StreamBuffer stream_buffer;
    Buffer gds_buffer;
    std::unique_ptr<Buffer> null_index_buffer;
    RangeSet gpu_modified_ranges;
    /// Memory windows the CPU read back from the GPU through access faults (see
    /// PrefetchHotReadbacks). Forgotten every HotReadbackLifetime fences so it follows the
    /// game's current working set.
    RangeSet hot_readback_ranges;
    /// Shader binding that last wrote each range, and the ones whose results were read back. What
    /// those write is prefetched wherever they write it, as games keep moving to new memory.
    RangeMap<u64> range_writers;
    std::unordered_set<u64> hot_writers;
    RangeSet hot_writes;
    bool has_hot_readbacks{};
    u64 hot_readback_fences{};
    struct PendingReadback {
        u64 tick{};
        Vulkan::StagingBufferRef download{};
        std::vector<PrefetchIsland> islands;
        /// Written by command packets after the copy was made.
        RangeSet newer_writes;
    };
    /// Prefetch copies not yet written to guest memory, oldest first.
    std::deque<PendingReadback> pending_prefetches;
    /// Copies on the transfer queue not yet written to guest memory. These never overlap each
    /// other or the prefetches.
    std::vector<PendingReadback> pending_transfers;
    std::vector<ReadRequest*> pending_reads;
    std::chrono::steady_clock::time_point last_read_poll{};
    std::chrono::steady_clock::time_point last_prefetch{};
    struct ArenaWrites {
        u64 tick;
        RangeSet ranges;
    };
    /// Arena ranges written by commands that may not have finished, oldest first.
    std::deque<ArenaWrites> arena_writes;
    std::unique_ptr<Vulkan::TransferQueue> transfer_queue;
    /// GPU modified pages whose reads are not trapped for now (see ReleaseUnwrittenPage).
    std::vector<VAddr> released_pages;

    std::unique_ptr<FaultManager> fault_manager;
    std::unique_ptr<Buffer> bda_pagetable_buffer;
    bool fault_process_pending{};

    std::array<const Buffer*, NUM_ARENA_PAGES> address_space{};
    std::deque<Buffer> arenas;
    std::vector<ArenaBinds> pending_binds;
    Vulkan::Semaphore memory_semaphore;

    struct Backing : public Interval {
        vk::DeviceMemory memory;
        u64 offset;
        constexpr bool CanMergeWith(const Backing& other) const noexcept {
            return memory == other.memory && offset + (end - start) == other.offset;
        }
        constexpr Backing SubRange(u64 a, u64 b) const noexcept {
            return {{a, b}, memory, offset + (a - start)};
        }
    };
    IntervalList<Backing> resident_ranges;

    u32 arena_memory_type_index{};
    u32 block_size{};
    u32 block_shift{};
    u32 blocks_per_arena_page{};
    u32 blocks_per_arena_page_shift{};
};

} // namespace VideoCore
