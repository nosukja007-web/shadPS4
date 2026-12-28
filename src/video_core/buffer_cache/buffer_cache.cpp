// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <limits>
#include <ranges>
#include <magic_enum/magic_enum.hpp>
#include <xxhash.h>

#include "common/alignment.h"
#include "common/cpu_prof.h"
#include "core/debug_state.h"
#include "core/memory.h"
#include "video_core/amdgpu/liverpool.h"
#include "video_core/buffer_cache/buffer.h"
#include "video_core/buffer_cache/buffer_cache.h"
#include "video_core/watch_addr.h"
#include "video_core/buffer_cache/memory_tracker.h"
#include "video_core/buffer_cache/region_definitions.h"
#include "video_core/renderer_vulkan/vk_graphics_pipeline.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_runtime.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_transfer_queue.h"
#include "video_core/texture_cache/texture_cache.h"

#include <vk_mem_alloc.h>

namespace VideoCore {

static constexpr size_t GDS_BUFFER_SIZE = 64_KB;
static constexpr size_t NULL_INDEX_BUFFER_SIZE = 16;
static constexpr size_t STREAM_BUFFER_SIZE = 128_MB;
constexpr std::optional<u32> CmaskColorExpandedValue(u32 num_samples) {
    switch (num_samples) {
    case 1:
        return 0xFFFFFFFF;
    case 2:
        return 0xDDDDDDDD;
    case 4:
        return 0xEEEEEEEE;
    case 8:
        return 0xFFFFFFFF;
    default:
        return 0;
    }
}
static_assert(CmaskColorExpandedValue(1) == 0xFFFFFFFF);
static_assert(CmaskColorExpandedValue(2) == 0xDDDDDDDD);
static_assert(CmaskColorExpandedValue(4) == 0xEEEEEEEE);
static_assert(CmaskColorExpandedValue(8) == 0xFFFFFFFF);

static constexpr auto ARENA_USAGE =
    vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eTransferDst |
    vk::BufferUsageFlagBits::eUniformBuffer | vk::BufferUsageFlagBits::eStorageBuffer |
    vk::BufferUsageFlagBits::eIndexBuffer | vk::BufferUsageFlagBits::eVertexBuffer |
    vk::BufferUsageFlagBits::eIndirectBuffer | vk::BufferUsageFlagBits::eShaderDeviceAddress;

std::optional<u32> FindMemoryType(const vk::PhysicalDeviceMemoryProperties& properties,
                                  vk::MemoryPropertyFlags wanted, u32 memory_type_bits) {
    for (u32 i = 0; i < properties.memoryTypeCount; ++i) {
        if (((memory_type_bits >> i) & 1) == 0) {
            continue;
        }
        const auto flags = properties.memoryTypes[i].propertyFlags;
        if ((flags & wanted) == wanted) {
            return i;
        }
    }
    return std::nullopt;
}

BufferCache::BufferCache(const Vulkan::Instance& instance_, Vulkan::Scheduler& scheduler_,
                         Vulkan::Runtime& runtime_, AmdGpu::Liverpool* liverpool_,
                         TextureCache& texture_cache_, PageManager& tracker)
    : instance{instance_}, scheduler{scheduler_}, runtime{runtime_},
      staging_pool{runtime_.GetStagingPool()}, liverpool{liverpool_},
      memory{Core::Memory::Instance()}, texture_cache{texture_cache_},
      memory_tracker{std::make_unique<MemoryTracker>(tracker)},
      stream_buffer{instance, scheduler, MemoryType::Stream, STREAM_BUFFER_SIZE},
      gds_buffer{instance, 0, GDS_BUFFER_SIZE, MemoryType::Stream, "GDS Buffer"},
      memory_semaphore{instance} {
    const vk::BufferCreateInfo probe_ci = {
        .flags =
            vk::BufferCreateFlagBits::eSparseBinding | vk::BufferCreateFlagBits::eSparseResidency,
        .size = ARENA_PAGE_SIZE,
        .usage = SupportedUsage(instance, ARENA_USAGE),
        .sharingMode = vk::SharingMode::eExclusive,
    };
    const vk::DeviceBufferMemoryRequirements req_info = {
        .pCreateInfo = &probe_ci,
    };
    const auto device = instance.GetDevice();
    const auto reqs = device.getBufferMemoryRequirements(req_info).memoryRequirements;
    block_size = Common::AlignUp(std::max<u64>(reqs.alignment, MIN_BLOCK_SIZE), reqs.alignment);
    ASSERT_MSG(std::popcount(block_size) == 1, "Sparse block size {} is not a power of 2",
               block_size);
    block_shift = std::bit_width(block_size) - 1;
    blocks_per_arena_page = ARENA_PAGE_SIZE / block_size;
    blocks_per_arena_page_shift = ARENA_PAGE_BITS - block_shift;
    arena_memory_type_index =
        FindMemoryType(instance.GetMemoryProperties(), vk::MemoryPropertyFlagBits::eDeviceLocal,
                       reqs.memoryTypeBits)
            .value();

    const u64 bda_pagetable_size =
        (blocks_per_arena_page * NUM_ARENA_PAGES) * sizeof(vk::DeviceAddress);
    fault_manager = std::make_unique<FaultManager>(instance, scheduler, *this, block_shift,
                                                   blocks_per_arena_page * NUM_ARENA_PAGES);
    bda_pagetable_buffer = std::make_unique<Buffer>(
        instance, 0, bda_pagetable_size, MemoryType::DeviceLocal, "BDA Page Table Buffer");
    runtime.FillBuffer(bda_pagetable_buffer.get(), 0u, bda_pagetable_size, 0u);
    if (instance.HasTransferQueue()) {
        transfer_queue = std::make_unique<Vulkan::TransferQueue>(instance);
    }
    if (!instance.IsMaintenance6Supported()) {
        null_index_buffer = std::make_unique<Buffer>(instance, 0, NULL_INDEX_BUFFER_SIZE,
                                                     MemoryType::DeviceLocal, "Null Index Buffer");
        runtime.FillBuffer(null_index_buffer.get(), 0u, NULL_INDEX_BUFFER_SIZE, 0u);
    }
}

BufferCache::~BufferCache() = default;

void BufferCache::TickFrame() {
    if (std::exchange(fault_process_pending, false)) {
        fault_manager->ProcessFaultBuffer();
    }
}

void BufferCache::InvalidateMemory(VAddr device_addr, u64 size, bool assume_locks) {
    memory_tracker->InvalidateRegion(device_addr, size, [this, device_addr, size, assume_locks] {
        ReadMemory(device_addr, size, true, false, assume_locks);
    });
}

void BufferCache::UnmarkRegionAsGpuModified(VAddr device_addr, u64 size, bool is_write) {
    memory_tracker->UnmarkRegionAsGpuModified(device_addr, size, is_write);
    gpu_modified_ranges.Subtract(device_addr, size);
}

void BufferCache::ReadMemory(VAddr device_addr, u64 size, bool is_write, bool async,
                             bool assume_locks) {
    static const bool trace = std::getenv("SHADPS4_READBACK_TRACE") != nullptr;
    if (trace) {
        LOG_INFO(Render, "RBT addr={:#x} size={:#x} write={} async={}", device_addr, size, is_write,
                 async);
    }
    if (assume_locks) {
        ReadMemoryBlocking(device_addr, size, is_write, async);
        return;
    }
    // The command processor starts the copy and keeps going until it has arrived.
    ReadRequest request{.device_addr = device_addr, .size = size, .is_write = is_write};
    liverpool->SendCommand([this, &request] {
        if (AdvanceRead(request)) {
            request.done.release();
        } else {
            pending_reads.push_back(&request);
        }
    });
    request.done.acquire();
}

void BufferCache::ProcessPendingReads() {
    // Called between all packets, but querying the semaphores is not free.
    constexpr auto PollInterval = std::chrono::microseconds{20};
    const auto now = std::chrono::steady_clock::now();
    if (now - last_read_poll < PollInterval) {
        return;
    }
    last_read_poll = now;
    std::erase_if(pending_reads, [this](ReadRequest* request) {
        if (!AdvanceRead(*request)) {
            return false;
        }
        request->done.release();
        return true;
    });
}

bool BufferCache::AdvanceRead(ReadRequest& request) {
    const auto [device_addr, size, is_write] =
        std::tie(request.device_addr, request.size, request.is_write);
    const VAddr page_start = PageManager::GetPageAddr(device_addr);
    const u64 page_size = PageManager::GetNextPageAddr(device_addr + size - 1) - page_start;
    // A prefetch may already hold all the GPU wrote to these pages. Then only that copy has to
    // finish, not everything recorded since.
    if (const u64 tick = PrefetchTick(page_start, page_size)) {
        if (!scheduler.IsFree(tick)) {
            return false;
        }
        ResolvePrefetchedReadbacks(tick);
    }
    if (IsTransferPending(page_start, page_size)) {
        ResolveTransfers();
        if (IsTransferPending(page_start, page_size)) {
            return false;
        }
    }
    if (memory_tracker->IsRegionGpuModified(device_addr, size)) {
        // If the GPU wrote the pages again in the meantime, don't chase it.
        if (!request.started && StartTransfer(device_addr, size)) {
            request.started = true;
            return AdvanceRead(request);
        }
        ReadMemoryBlocking(device_addr, size, is_write, false);
        return true;
    }
    if (is_write) {
        // A write fault also needs the GPU results, since the CPU only replaces part of the page.
        memory_tracker->MarkRegionAsCpuModified(device_addr, size);
    }
    return true;
}

void BufferCache::ReadMemoryBlocking(VAddr device_addr, u64 size, bool is_write, bool async) {
    const VAddr page_start = PageManager::GetPageAddr(device_addr);
    const u64 page_size = PageManager::GetNextPageAddr(device_addr + size - 1) - page_start;
    ResolvePrefetchedReadbacks(PrefetchTick(page_start, page_size));
    ResolveTransfers(page_start, page_size);
    if (memory_tracker->IsRegionGpuModified(device_addr, size)) {
        if (!async && StartTransfer(device_addr, size)) {
            ResolveTransfers(page_start, page_size);
        } else {
            const u64 first_block = device_addr >> block_shift;
            const u64 last_block = (device_addr + size - 1) >> block_shift;
            const auto* arena = GetArena(first_block, last_block);
            const auto [window_start, window_end] = ReadWindow(arena, device_addr, size);
            // A prefetch may hold this window's data (no longer in gpu_modified_ranges) on its way
            // to guest memory: let it land before the pages are unprotected.
            ResolvePrefetchedReadbacks(std::numeric_limits<u64>::max());
            ResolveTransfers(window_start, window_end - window_start);
            DownloadMemory(arena, window_start, window_end - window_start, async);
        }
    }
    if (is_write) {
        memory_tracker->MarkRegionAsCpuModified(device_addr, size);
    }
}

std::pair<VAddr, VAddr> BufferCache::ReadWindow(const Buffer* arena, VAddr device_addr,
                                                u64 size) const {
    constexpr u64 WindowSize = 512_KB;
    const VAddr arena_end = arena->cpu_addr + arena->size_bytes;
    const VAddr start =
        std::max<VAddr>(Common::AlignDown(device_addr, WindowSize), arena->cpu_addr);
    return {start, std::min<VAddr>(std::max<VAddr>(start + WindowSize, device_addr + size),
                                   arena_end)};
}

bool BufferCache::HasUnreadGpuData(VAddr device_addr, u64 size) const {
    if (gpu_modified_ranges.Intersects(device_addr, size)) {
        return true;
    }
    return PrefetchTick(device_addr, size) != 0 || IsTransferPending(device_addr, size);
}

u64 BufferCache::PrefetchTick(VAddr device_addr, u64 size) const {
    for (const auto& prefetch : pending_prefetches | std::views::reverse) {
        if (std::ranges::any_of(prefetch.islands, [&](const PrefetchIsland& island) {
                return device_addr < island.addr + island.size && island.addr < device_addr + size;
            })) {
            return prefetch.tick;
        }
    }
    return 0;
}

bool BufferCache::InlineWrite(VAddr device_addr, const void* data, u32 size) {
    // With a CPU modified page the arena copy is stale and gets uploaded before its next use.
    if (!IsRegionGpuModified(device_addr, size) || IsRegionCpuModified(device_addr, size)) {
        return false;
    }
    const auto* arena =
        GetArena(device_addr >> block_shift, (device_addr + size - 1) >> block_shift);
    if (!memory->TryWriteBacking(std::bit_cast<void*>(device_addr), data, size)) {
        return false;
    }
    // Copies on their way to guest memory were made before this write.
    const auto add_newer_write = [&](PendingReadback& readback) {
        readback.newer_writes.Add(device_addr, size);
    };
    std::ranges::for_each(pending_prefetches, add_newer_write);
    std::ranges::for_each(pending_transfers, add_newer_write);
    const vk::BufferCopy copy = {
        .srcOffset = stream_buffer.Copy(data, size, 4),
        .dstOffset = arena->Offset(device_addr),
        .size = size,
    };
    runtime.CopyBuffer(&stream_buffer, arena, std::span{&copy, 1});
    gpu_modified_ranges.Subtract(device_addr, size);
    const VAddr page_start = PageManager::GetPageAddr(device_addr);
    const u64 page_size = PageManager::GetNextPageAddr(device_addr + size - 1) - page_start;
    if (!HasUnreadGpuData(page_start, page_size)) {
        memory_tracker->UnmarkRegionAsGpuModified(page_start, page_size, false);
    }
    return true;
}

bool BufferCache::ReleaseUnwrittenPage(VAddr device_addr) {
    // Shader resource tables often share a page with the end of a buffer the GPU writes. Reading
    // those must not wait for the GPU. The rest of a table is read without faulting again, so
    // require that what follows is unwritten too.
    constexpr u64 LookAhead = 256;
    const VAddr page = PageManager::GetPageAddr(device_addr);
    const u64 size = std::min(LookAhead, page + BYTES_PER_PAGE - device_addr);
    if (HasUnreadGpuData(device_addr, size) || !memory_tracker->SetReadTracking(page, false)) {
        return false;
    }
    released_pages.push_back(page);
    return true;
}

void BufferCache::RetrackReleasedPages(VAddr device_addr, u64 size) {
    std::erase_if(released_pages, [&](VAddr page) {
        if (page + BYTES_PER_PAGE <= device_addr || page - std::min(page, device_addr) >= size) {
            return false;
        }
        memory_tracker->SetReadTracking(page, true);
        return true;
    });
}

bool BufferCache::FenceReadbackEnabled() {
    // SHADPS4_FENCE_READBACK=0 turns fence-time readback prefetching off.
    static const bool enabled = [] {
        const char* env = std::getenv("SHADPS4_FENCE_READBACK");
        return !(env && env[0] == '0');
    }();
    return enabled;
}

bool BufferCache::TransferReadbackEnabled() {
    // SHADPS4_TRANSFER_READBACK=0 makes readbacks wait for all recorded commands.
    static const bool enabled = [] {
        const char* env = std::getenv("SHADPS4_TRANSFER_READBACK");
        return !(env && env[0] == '0');
    }();
    return enabled;
}

bool BufferCache::PrefetchHotReadbacks() {
    // Without this, every CPU read of GPU-written memory faults, hops to the command processor
    // and drains the whole GPU (Scheduler::Finish) before copying one window back.
    // Games read back the same memory frame after frame, after waiting on a fence, so at each
    // fence the GPU-written parts of the windows that faulted before are copied to a staging
    // buffer right away, behind the work they come from. The fence itself is not delayed.
    // When the CPU then faults on them, only that copy has to be finished (usually it already
    // is), and copies that finish before the CPU gets there are applied at the next fence, so
    // the read does not fault at all.
    ResolvePrefetchedReadbacks(0);
    ResolveTransfers();
    if (!has_hot_readbacks) {
        return false;
    }
    constexpr u64 HotReadbackLifetime = 65536;
    if (++hot_readback_fences >= HotReadbackLifetime) {
        hot_readback_fences = 0;
        hot_readback_ranges.Clear();
        range_writers.Clear();
        hot_writers.clear();
        hot_writes.Clear();
        has_hot_readbacks = false;
        return false;
    }

    // Games signal thousands of fences per second. Every prefetch costs a submission, so batch
    // the ones close together; reads that come before the batch are fetched on fault.
    constexpr auto PrefetchInterval = std::chrono::microseconds{500};
    const auto now = std::chrono::steady_clock::now();
    if (now - last_prefetch < PrefetchInterval) {
        return false;
    }

    // Bounds the copy done per fence; whatever is left is still fetched on fault.
    constexpr u64 MaxPrefetchBytes = 64_MB;
    PendingReadback prefetch;
    u64 total_size_bytes = 0;
    std::exchange(hot_writes, RangeSet{}).ForEach([&](VAddr hot_start, VAddr hot_end) {
        gpu_modified_ranges.ForEachInRange(
            hot_start, hot_end - hot_start, [&](VAddr start, VAddr end) {
                const Buffer* arena = address_space[start >> ARENA_PAGE_BITS];
                if (!arena || end > arena->cpu_addr + arena->size_bytes ||
                    IsTransferPending(start, end - start) ||
                    total_size_bytes + (end - start) > MaxPrefetchBytes) {
                    return;
                }
                prefetch.islands.push_back({arena, start, end - start, total_size_bytes});
                total_size_bytes += Common::AlignUp(end - start, 64);
            });
    });
    if (prefetch.islands.empty()) {
        return false;
    }
    last_prefetch = now;

    prefetch.download =
        staging_pool.Request(total_size_bytes, VideoCore::MemoryType::HostCached, 16, true);
    boost::container::small_vector<vk::BufferCopy, 16> copies;
    for (size_t i = 0; i < prefetch.islands.size(); ++i) {
        const auto& island = prefetch.islands[i];
        copies.push_back(vk::BufferCopy{
            .srcOffset = island.addr - island.arena->cpu_addr,
            .dstOffset = prefetch.download.offset + island.dst_offset,
            .size = island.size,
        });
        if (i + 1 == prefetch.islands.size() || prefetch.islands[i + 1].arena != island.arena) {
            runtime.CopyBuffer(island.arena, prefetch.download.buffer, copies);
            copies.clear();
        }
        // The download now holds this data: a GPU write recorded after this point marks the
        // range again. The pages stay protected until the data is in guest memory.
        gpu_modified_ranges.Subtract(island.addr, island.size);
    }
    prefetch.tick = scheduler.CurrentTick();
    pending_prefetches.push_back(std::move(prefetch));
    // Start the copy now so it is done by the time the CPU reads.
    scheduler.Flush();
    return true;
}

void BufferCache::ResolvePrefetchedReadbacks(u64 wait_tick) {
    // Command processor thread only, like everything that touches gpu_modified_ranges.
    while (!pending_prefetches.empty()) {
        if (pending_prefetches.front().tick <= wait_tick) {
            scheduler.Wait(pending_prefetches.front().tick);
        } else if (!scheduler.IsFree(pending_prefetches.front().tick)) {
            break;
        }
        const auto prefetch = std::move(pending_prefetches.front());
        pending_prefetches.pop_front();
        prefetch.download.Invalidate();
        LandIslands(prefetch);
        staging_pool.FreeDeferred(prefetch.download);
    }
}

void BufferCache::LandIslands(const PendingReadback& readback) {
    const auto& islands = readback.islands;
    RangeSet landed_pages;
    // Protection covers whole pages. A page is released once nothing on it is missing from
    // guest memory: neither newer GPU writes, nor data in copies that are still pending.
    const auto for_pages = [](VAddr start, VAddr end, auto&& func) {
        const VAddr page_start = Common::AlignDown(start, BYTES_PER_PAGE);
        func(page_start, Common::AlignUp(end, BYTES_PER_PAGE) - page_start);
    };
    for (const auto& island : islands) {
        const u8* data = readback.download.mapped + island.dst_offset;
        readback.newer_writes.ForEachNotInRange(island.addr, island.size, [&](VAddr start, u64 n) {
            memory->TryWriteBacking(std::bit_cast<u8*>(start), data + (start - island.addr), n);
        });
        for_pages(island.addr, island.addr + island.size,
                  [&](VAddr start, u64 size) { landed_pages.Add(start, size); });
    }
    for (const auto& island : islands) {
        for_pages(island.addr, island.addr + island.size, [&](VAddr start, u64 size) {
            gpu_modified_ranges.ForEachInRange(start, size, [&](VAddr lo, VAddr hi) {
                for_pages(lo, hi, [&](VAddr s, u64 n) { landed_pages.Subtract(s, n); });
            });
        });
    }
    const auto subtract_pending = [&](const auto& readbacks) {
        for (const auto& pending : readbacks) {
            for (const auto& island : pending.islands) {
                for_pages(island.addr, island.addr + island.size,
                          [&](VAddr start, u64 size) { landed_pages.Subtract(start, size); });
            }
        }
    };
    subtract_pending(pending_prefetches);
    subtract_pending(pending_transfers);
    landed_pages.ForEach([&](VAddr start, VAddr end) {
        memory_tracker->UnmarkRegionAsGpuModified(start, end - start, false);
    });
}

void BufferCache::MarkHotWriters(VAddr page_start, VAddr page_end) {
    gpu_modified_ranges.ForEachInRange(
        page_start, page_end - page_start, [&](VAddr start, VAddr end) {
            range_writers.ForEachInRange(start, end - start, [&](VAddr, VAddr, u64 writer) {
                hot_writers.insert(writer);
                has_hot_readbacks = true;
            });
        });
}

void BufferCache::TrackArenaWrite(VAddr device_addr, u64 size, u64 writer) {
    // Bindings are often much larger than what is written, leave those to the fault path.
    constexpr u64 MaxHotWriteSize = 1_MB;
    if (writer != 0 && size != 0 && size <= MaxHotWriteSize && FenceReadbackEnabled()) {
        if (hot_writers.contains(writer)) {
            hot_writes.Add(device_addr, size);
        } else {
            range_writers.Subtract(device_addr, size);
            range_writers.Add(device_addr, size, writer);
        }
    }
    if (has_hot_readbacks) {
        hot_readback_ranges.ForEachInRange(
            device_addr, size, [&](VAddr start, VAddr end) { hot_writes.Add(start, end - start); });
    }
    if (!transfer_queue || size == 0) {
        return;
    }
    const u64 tick = scheduler.CurrentTick();
    if (arena_writes.empty() || arena_writes.back().tick != tick) {
        while (!arena_writes.empty() && scheduler.IsFree(arena_writes.front().tick)) {
            arena_writes.pop_front();
        }
        arena_writes.push_back({tick, RangeSet{}});
    }
    arena_writes.back().ranges.Add(device_addr, size);
}

u64 BufferCache::PendingWriteTick(VAddr device_addr, u64 size) {
    for (const auto& writes : arena_writes | std::views::reverse) {
        if (writes.ranges.Intersects(device_addr, size)) {
            return scheduler.IsFree(writes.tick) ? 0 : writes.tick;
        }
    }
    return 0;
}

bool BufferCache::IsTransferPending(VAddr device_addr, u64 size) const {
    return std::ranges::any_of(pending_transfers, [&](const PendingReadback& transfer) {
        return std::ranges::any_of(transfer.islands, [&](const PrefetchIsland& island) {
            return device_addr < island.addr + island.size && island.addr < device_addr + size;
        });
    });
}

void BufferCache::ResolveTransfers(VAddr wait_addr, u64 wait_size) {
    for (size_t i = 0; i < pending_transfers.size();) {
        const bool needed =
            wait_size != 0 && std::ranges::any_of(pending_transfers[i].islands,
                                                  [&](const PrefetchIsland& island) {
                                                      return wait_addr < island.addr + island.size &&
                                                             island.addr < wait_addr + wait_size;
                                                  });
        if (needed) {
            transfer_queue->Wait(pending_transfers[i].tick);
        } else if (!transfer_queue->IsFree(pending_transfers[i].tick)) {
            ++i;
            continue;
        }
        const auto transfer = std::move(pending_transfers[i]);
        pending_transfers.erase(pending_transfers.begin() + i);
        transfer.download.Invalidate();
        LandIslands(transfer);
        staging_pool.FreeDeferred(transfer.download);
    }
}

bool BufferCache::StartTransfer(VAddr device_addr, u64 size) {
    // Finish() waits for everything recorded so far, but the CPU mostly reads what the GPU wrote
    // long ago. The transfer queue can copy that while the graphics queue is busy.
    if (!transfer_queue || !TransferReadbackEnabled()) {
        return false;
    }
    const auto* arena =
        GetArena(device_addr >> block_shift, (device_addr + size - 1) >> block_shift);
    if (!pending_binds.empty()) {
        // Arena binds are only waited for by the graphics queue.
        return false;
    }
    const auto [window_start, window_end] = ReadWindow(arena, device_addr, size);
    const VAddr page_start = PageManager::GetPageAddr(device_addr);
    const VAddr page_end = PageManager::GetNextPageAddr(device_addr + size - 1);
    if (FenceReadbackEnabled()) {
        MarkHotWriters(page_start, page_end);
        hot_readback_ranges.Add(window_start, window_end - window_start);
        has_hot_readbacks = true;
    }

    PendingReadback transfer;
    u64 total_size_bytes = 0;
    u64 wait_tick = 0;
    const auto add_island = [&](VAddr start, VAddr end) {
        transfer.islands.push_back({arena, start, end - start, total_size_bytes});
        total_size_bytes += Common::AlignUp(end - start, 64);
    };
    gpu_modified_ranges.ForEachInRange(
        page_start, page_end - page_start, [&](VAddr start, VAddr end) {
            add_island(start, end);
            wait_tick = std::max(wait_tick, PendingWriteTick(start, end - start));
        });
    if (transfer.islands.empty()) {
        // Nothing is missing from guest memory, stop trapping accesses.
        memory_tracker->UnmarkRegionAsGpuModified(page_start, page_end - page_start, false);
        return true;
    }
    const auto add_finished = [&](VAddr start, VAddr end) {
        if (PendingWriteTick(start, end - start) <= wait_tick &&
            PrefetchTick(start, end - start) == 0 && !IsTransferPending(start, end - start)) {
            add_island(start, end);
        }
    };
    if (window_start < page_start) {
        gpu_modified_ranges.ForEachInRange(window_start, page_start - window_start, add_finished);
    }
    if (page_end < window_end) {
        gpu_modified_ranges.ForEachInRange(page_end, window_end - page_end, add_finished);
    }

    transfer.download =
        staging_pool.Request(total_size_bytes, VideoCore::MemoryType::HostCached, 16, true);
    boost::container::small_vector<vk::BufferCopy, 16> copies;
    for (const auto& island : transfer.islands) {
        copies.push_back(vk::BufferCopy{
            .srcOffset = arena->Offset(island.addr),
            .dstOffset = transfer.download.offset + island.dst_offset,
            .size = island.size,
        });
        gpu_modified_ranges.Subtract(island.addr, island.size);
    }
    if (wait_tick >= scheduler.CurrentTick()) {
        scheduler.Flush();
    }
    // Waiting on the semaphore also makes the finished writes visible to the transfer queue.
    const auto* work_semaphore = scheduler.GetWorkSemaphore();
    transfer.tick = transfer_queue->CopyBuffer(
        arena->Handle(), transfer.download.buffer->Handle(), copies, work_semaphore->Handle(),
        std::max(wait_tick, work_semaphore->KnownGpuTick()));
    pending_transfers.push_back(std::move(transfer));
    return true;
}

void BufferCache::DownloadMemory(const Buffer* arena, VAddr device_addr, u64 size, bool async) {
    boost::container::small_vector<vk::BufferCopy, 1> copies;
    u64 total_size_bytes = 0;
    const VAddr arena_base = arena->cpu_addr;
    memory_tracker->ForEachDownloadRange<false>(device_addr, size, [&](u64 address, u64 size) {
        const auto add_download = [&](VAddr start, VAddr end) {
            const u64 new_offset = start - arena_base;
            const u64 new_size = end - start;
            copies.push_back(vk::BufferCopy{
                .srcOffset = new_offset,
                .dstOffset = total_size_bytes,
                .size = new_size,
            });
            // Align up to avoid cache conflicts
            constexpr u64 align = 64ULL;
            constexpr u64 mask = ~(align - 1ULL);
            total_size_bytes += (new_size + align - 1) & mask;
        };
        gpu_modified_ranges.ForEachInRange(address, size, add_download);
        gpu_modified_ranges.Subtract(address, size);
    });
    if (total_size_bytes == 0) {
        // Nothing is missing from guest memory, stop trapping accesses.
        memory_tracker->UnmarkRegionAsGpuModified(device_addr, size, false);
        return;
    }
    const auto download =
        staging_pool.Request(total_size_bytes, VideoCore::MemoryType::HostCached, 16, async);
    for (auto& copy : copies) {
        copy.dstOffset += download.offset;
    }
    runtime.CopyBuffer(arena, download.buffer, copies);

    const auto write_data = [this, arena_base, device_addr, size, download, async,
                             copies = std::move(copies)] {
        download.Invalidate();
        for (const auto& copy : copies) {
            auto* dst_addr = std::bit_cast<u8*>(arena_base + copy.srcOffset);
            memory->TryWriteBacking(dst_addr, download.mapped + (copy.dstOffset - download.offset),
                                    copy.size);
        }
        memory_tracker->UnmarkRegionAsGpuModified(device_addr, size, false);

        if (async) {
            staging_pool.FreeDeferred(download);
        }
    };

    if (async) {
        scheduler.DeferOperation(std::move(write_data));
    } else {
        static const bool trace = std::getenv("SHADPS4_READBACK_TRACE") != nullptr;
        if (trace) {
            scheduler.FinishTraced(total_size_bytes);
        } else {
            scheduler.Finish();
        }
        write_data();
    }
}

std::pair<const Buffer*, u64> BufferCache::ObtainBuffer(VAddr device_addr, u32 size,
                                                        ObtainBufferFlags flags) {
    const bool is_written = True(flags & ObtainBufferFlags::IsWritten);
    const bool is_texel_buffer = True(flags & ObtainBufferFlags::IsTexelBuffer);
    const bool skip_stream_buffer = True(flags & ObtainBufferFlags::IgnoreStreamBuffer);
    // For read-only buffers use device local stream buffer to reduce renderpass breaks.
    const auto has_stale_image = [&] {
        bool found = false;
        texture_cache.ForEachImageInRegion(device_addr, size, [&](ImageId, Image& image) {
            found = True(image.flags & ImageFlagBits::ArenaStale);
            return found;
        });
        return found;
    };
    if (!is_written && !skip_stream_buffer && size <= STREAM_THRESHOLD &&
        !IsRegionGpuModified(device_addr, size) && !has_stale_image()) {
        const auto [data, offset] = stream_buffer.Map(size, instance.UniformMinAlignment());
        memory->CopySparseMemory(device_addr, data, size);
        stream_buffer.Commit();
        return {&stream_buffer, offset};
    }
    const u64 first_block = device_addr >> block_shift;
    const u64 last_block = (device_addr + size - 1) >> block_shift;
    const auto* arena = GetArena(first_block, last_block);
    EnsureResident(arena, first_block, last_block);
    if (is_written) {
        texture_cache.MarkAsMaybeGpuDirty(device_addr, size);
        if (const VAddr wb = Watch::Hit(device_addr, size)) {
            Watch::Log("buffer_written", wb, "[{:#x},+{:#x}) texel={}", device_addr, size,
                       is_texel_buffer);
        }
    }
    SynchronizeMemory(arena, device_addr, size, is_written, is_texel_buffer);
    // Read-only texel buffers that alias an image are handled by SynchronizeBufferFromImage.
    // Storing every GPU-written image overlapping a large read-only texel range back to memory
    // on each bind is costly (e.g. a tile pool read while its tiles are rendered one by one)
    // and only raw or written views need it. SHADPS4_IMAGE_TO_BUFFER=2 includes them anyway.
    static const bool sync_ro_texel = [] {
        const char* env = std::getenv("SHADPS4_IMAGE_TO_BUFFER");
        return env && env[0] == '2';
    }();
    if ((is_written || !is_texel_buffer || sync_ro_texel) &&
        SyncStaleImagesToArena(arena, device_addr, size)) {
        CpuProf::Count(CpuProf::ctx == 1 ? 28 : 29, CpuProf::ctx == 1 ? "stale-sync in draw" : "stale-sync in dispatch/other");
        CpuProf::Count(is_written ? 20 : (is_texel_buffer ? 21 : 22),
                       is_written ? "stale-sync bind RW" : (is_texel_buffer ? "stale-sync bind RO texel" : "stale-sync bind RO raw"));
    }
    if (is_written) {
        gpu_modified_ranges.Add(device_addr, size);
        TrackArenaWrite(device_addr, size);
        RetrackReleasedPages(device_addr, size);
    }
    return {arena, arena->Offset(device_addr)};
}

bool BufferCache::SyncStaleImagesToArena(const Buffer* arena, VAddr device_addr, u64 size) {
    static const bool disabled = [] {
        const char* env = std::getenv("SHADPS4_IMAGE_TO_BUFFER");
        return env && env[0] == '0';
    }();
    if (disabled) {
        return false;
    }
    boost::container::small_vector<ImageId, 4> stale;
    texture_cache.ForEachImageInRegion(device_addr, size, [&](ImageId image_id, Image& image) {
        if (True(image.flags & ImageFlagBits::ArenaStale)) {
            stale.push_back(image_id);
        }
    });
    bool synced = false;
    for (const ImageId image_id : stale) {
        Image& image = texture_cache.GetImage(image_id);
        const VAddr image_addr = image.info.guest_address;
        const u64 image_size = image.info.guest_size;
        // Only images whose contents are newer than memory and can be stored back bit-exact.
        // A Dirty image is older than memory (it is about to be re-uploaded from it).
        if (!image.CanBeDownloaded() || image.IsScaled() || image_size == 0 ||
            True(image.flags & ImageFlagBits::Dirty) ||
            image_addr < arena->cpu_addr ||
            image_addr + image_size > arena->cpu_addr + arena->size_bytes) {
            image.flags &= ~ImageFlagBits::ArenaStale;
            continue;
        }
        image.flags &= ~ImageFlagBits::ArenaStale;

        const u64 first_block = image_addr >> block_shift;
        const u64 last_block = (image_addr + image_size - 1) >> block_shift;
        EnsureResident(arena, first_block, last_block);
        // Upload pending CPU writes in the image range first so they don't overwrite the copy.
        SynchronizeMemory(arena, image_addr, static_cast<u32>(image_size), false, false);

        boost::container::small_vector<vk::BufferImageCopy, 8> copies;
        for (u32 mip = 0; mip < image.info.resources.levels; ++mip) {
            const u32 width = std::max(image.info.size.width >> mip, 1u);
            const u32 height = std::max(image.info.size.height >> mip, 1u);
            const u32 depth =
                image.info.props.is_volume ? std::max(image.info.size.depth >> mip, 1u) : 1u;
            const auto [mip_size, mip_pitch, mip_height, mip_offset] = image.info.mips_layout[mip];
            copies.push_back(vk::BufferImageCopy{
                .bufferOffset = mip_offset,
                .bufferRowLength = mip_pitch,
                .bufferImageHeight = mip_height,
                .imageSubresource{
                    .aspectMask = image.aspect_mask & ~vk::ImageAspectFlagBits::eStencil,
                    .mipLevel = mip,
                    .baseArrayLayer = 0,
                    .layerCount = image.info.resources.layers,
                },
                .imageOffset = {0, 0, 0},
                .imageExtent = {mip_pitch ? std::min<u32>(mip_pitch, width) : width,
                                mip_height ? std::min<u32>(mip_height, height) : height, depth},
            });
        }
        static u32 log_count = 0;
        if (log_count < 32) {
            ++log_count;
            LOG_INFO(Render_Vulkan,
                     "Image->buffer sync {:#x} size={:#x} {}x{} {} tiled={} (bind [{:#x},+{:#x}))",
                     image_addr, image_size, image.info.size.width, image.info.size.height,
                     vk::to_string(image.info.pixel_format), static_cast<bool>(image.info.props.is_tiled), device_addr, size);
        }
        const u32 pq_337 = scheduler.ProfBegin();
        texture_cache.GetTileManager().TileImage(image, copies, arena, arena->Offset(image_addr));
        scheduler.ProfEnd(pq_337, 4000337, 3);
        TrackArenaWrite(image_addr, image_size);
        synced = true;
        CpuProf::Count(23, "stale-sync images");
    }
    return synced;
}

bool BufferCache::StoreImageToArena(Image& image) {
    const VAddr image_addr = image.info.guest_address;
    const u64 image_size = image.info.guest_size;
    // Same conditions as SyncStaleImagesToArena: GPU contents newer than memory that can be
    // stored back bit-exact.
    if (False(image.flags & ImageFlagBits::ArenaStale) || !image.CanBeDownloaded() ||
        image.IsScaled() || image_size == 0) {
        return false;
    }
    const u64 first_block = image_addr >> block_shift;
    const u64 last_block = (image_addr + image_size - 1) >> block_shift;
    const auto* arena = GetArena(first_block, last_block);
    if (!SyncStaleImagesToArena(arena, image_addr, image_size)) {
        return false;
    }
    // The arena is now newer than guest memory here: CPU reads must fetch it and new images
    // created over this memory must be filled from it.
    MarkRegionAsGpuModified(image_addr, image_size);
    CpuProf::Count(30, "evicted image stored");
    return true;
}

std::pair<const Buffer*, u64> BufferCache::ObtainBufferForImage(VAddr device_addr, u32 size) {
    // Another image the GPU wrote into this memory (e.g. one mip of a chain bound on its own)
    // has to be stored to the arena first, or the upload reads stale guest memory.
    bool has_stale_image = false;
    texture_cache.ForEachImageInRegion(device_addr, size, [&](ImageId, Image& image) {
        has_stale_image = True(image.flags & ImageFlagBits::ArenaStale) &&
                          False(image.flags & ImageFlagBits::Dirty);
        return has_stale_image;
    });
    if (has_stale_image || IsRegionGpuModified(device_addr, size)) {
        return ObtainBuffer(device_addr, size);
    }
    const auto staging = staging_pool.Request(size, VideoCore::MemoryType::HostUncached,
                                              instance.StorageMinAlignment());
    memory->CopySparseMemory(device_addr, staging.mapped, staging.size);
    staging.Flush();
    return {staging.buffer, staging.offset};
}

bool BufferCache::IsRegionCpuModified(VAddr addr, size_t size) {
    return memory_tracker->IsRegionCpuModified(addr, size);
}

bool BufferCache::IsRegionGpuModified(VAddr addr, size_t size) {
    return memory_tracker->IsRegionGpuModified(addr, size);
}

void BufferCache::MarkRegionAsGpuModified(VAddr addr, size_t size) {
    texture_cache.MarkAsMaybeGpuDirty(addr, size);
    memory_tracker->MarkRegionAsGpuModified(addr, size);
    gpu_modified_ranges.Add(addr, size);
    TrackArenaWrite(addr, size);
    RetrackReleasedPages(addr, size);
}

void BufferCache::ReadEdgeImagePages(const Image& image) {
    // May happen that after downloading the image and invalidating region,
    // that there were GPU modified ranges that are lost due to CPU reuploading.
    // This doesn't change tracker state and it is spected to call DownloadImageMemory after this.
    const VAddr image_addr = image.info.guest_address;
    const u64 image_size = image.info.guest_size;
    const VAddr image_end = image_addr + image_size;
    const VAddr page_start = PageManager::GetPageAddr(image_addr);
    const VAddr page_end = PageManager::GetNextPageAddr(image_end - 1);
    boost::container::small_vector<vk::BufferCopy, 2> copies;
    u64 total_size_bytes = 0;
    const auto [buffer, offset] = ObtainBuffer(page_start, page_end - page_start);
    const auto add_download = [&](VAddr start, VAddr end) {
        const u64 new_offset = start - buffer->CpuAddr();
        const u64 new_size = end - start;
        copies.push_back(vk::BufferCopy{
            .srcOffset = new_offset,
            .dstOffset = total_size_bytes,
            .size = new_size,
        });
        // Align up to avoid cache conflicts
        constexpr u64 align = 64ULL;
        constexpr u64 mask = ~(align - 1ULL);
        total_size_bytes += (new_size + align - 1) & mask;
    };
    gpu_modified_ranges.ForEachInRange(page_start, image_addr - page_start, add_download);
    gpu_modified_ranges.ForEachInRange(image_end, page_end - image_end, add_download);
    gpu_modified_ranges.Subtract(page_start, page_end - page_start);
    if (total_size_bytes == 0) {
        return;
    }
    const auto download =
        staging_pool.Request(total_size_bytes, VideoCore::MemoryType::HostCached, 16, true);
    for (auto& copy : copies) {
        // Modify copies to have the staging offset in mind
        copy.dstOffset += download.offset;
    }
    scheduler.EndRendering();
    runtime.CopyBuffer(buffer, download.buffer, copies);
    scheduler.DeferOperation(
        [this, base = buffer->CpuAddr(), download, copies = std::move(copies)]() {
            download.Invalidate();
            auto* memory = Core::Memory::Instance();
            for (const auto& copy : copies) {
                const VAddr copy_device_addr = base + copy.srcOffset;
                const u64 dst_offset = copy.dstOffset - download.offset;
                memory->TryWriteBacking(std::bit_cast<u8*>(copy_device_addr),
                                        download.mapped + dst_offset, copy.size);
            }
            staging_pool.FreeDeferred(download);
        });
}

void BufferCache::SynchronizeDmaBuffers() {
    fault_process_pending = true;
    memory_tracker->ForEachDirtyRegion([this](VAddr region) {
        const u64 first_block = region >> block_shift;
        const u64 end_block = (region + HIGHER_PAGE_SIZE) >> block_shift;
        // Neighbouring blocks are usually resident too, only with different backing memory.
        u64 start = first_block;
        u64 end = first_block;
        const auto synchronize = [&] {
            if (start != end) {
                SynchronizeMemory(address_space[region >> ARENA_PAGE_BITS], start << block_shift,
                                  static_cast<u32>((end - start) << block_shift), false, false);
            }
        };
        resident_ranges.ForEachInRange(first_block, end_block, [&](const Backing& range) {
            if (range.start > end) {
                synchronize();
                start = range.start;
            }
            end = std::min(range.end, end_block);
        });
        synchronize();
    });
}

const Buffer* BufferCache::GetArena(u64 first_block, u64 last_block) {
    const u64 first_page = first_block >> blocks_per_arena_page_shift;
    const u64 last_page = last_block >> blocks_per_arena_page_shift;
    ASSERT_MSG(last_page - first_page <= 1,
               "Buffer request cannot span more than two VA arena pages");

    const auto* first_arena = address_space[first_page];
    const auto* last_arena = address_space[last_page];
    if (first_arena == last_arena) {
        if (!first_arena) {
            const u64 base_block = Common::AlignDownPow2<u64>(first_block, blocks_per_arena_page);
            const u64 num_pages = last_page - first_page + 1;
            const auto* new_arena =
                &arenas.emplace_back(instance, base_block << block_shift,
                                     num_pages << ARENA_PAGE_BITS, MemoryType::Sparse);
            address_space[first_page] = new_arena;
            address_space[last_page] = new_arena;
        }
        return address_space[first_page];
    }

    LOG_WARNING(Render, "Migrating arena");

    const u64 first_addr = first_arena ? first_arena->cpu_addr : (first_page << ARENA_PAGE_BITS);
    const u64 first_size = first_arena ? first_arena->size_bytes : ARENA_PAGE_SIZE;
    const u64 last_size = last_arena ? last_arena->size_bytes : ARENA_PAGE_SIZE;

    const u64 base_block = first_addr >> block_shift;
    const u64 total_size = first_size + last_size;
    const u64 end_block = (first_addr + total_size) >> block_shift;
    auto* new_arena = &arenas.emplace_back(instance, first_addr, total_size, MemoryType::Sparse);
    auto* bind = BindsForArena(new_arena);
    resident_ranges.ForEachInRange(base_block, end_block, [&](const Backing& backing) {
        const u64 start = std::max(base_block, backing.start);
        const u64 end = std::min(end_block, backing.end);
        bind->binds.push_back(vk::SparseMemoryBind{
            .resourceOffset = (start - base_block) << block_shift,
            .size = (end - start) << block_shift,
            .memory = backing.memory,
            .memoryOffset = (backing.offset + start - backing.start) << block_shift,
        });
    });

    u64 base_page = first_addr >> ARENA_PAGE_BITS;
    for (u32 page = 0; page < (first_size >> ARENA_PAGE_BITS); ++page) {
        address_space[base_page + page] = new_arena;
    }
    base_page = last_page;
    for (u32 page = 0; page < (last_size >> ARENA_PAGE_BITS); ++page) {
        address_space[base_page + page] = new_arena;
    }
    return new_arena;
}

void BufferCache::EnsureResident(const Buffer* arena, u64 first_block, u64 last_block) {
    u32 resident_blocks{};
    IntervalList bind_ranges;
    resident_ranges.ForEachGap(first_block, last_block + 1, [&](u64 start, u64 end) {
        resident_blocks += end - start;
        bind_ranges.Add({start, end});
    });

    if (bind_ranges.Empty()) {
        return;
    }

    const bool has_bda = instance.IsBufferDeviceAddressSupported();
    const vk::MemoryAllocateFlagsInfo alloc_flags = {
        .flags = vk::MemoryAllocateFlagBits::eDeviceAddress,
    };
    const vk::MemoryAllocateInfo alloc_info = {
        .pNext = has_bda ? &alloc_flags : nullptr,
        .allocationSize = resident_blocks << block_shift,
        .memoryTypeIndex = arena_memory_type_index,
    };
    ++Vulkan::WaitTrace::arena_allocs;
    const auto device_memory = Vulkan::Check(instance.GetDevice().allocateMemory(alloc_info));

    boost::container::small_vector<vk::BufferCopy, 8> copies;
    const auto staging =
        staging_pool.Request(resident_blocks * sizeof(vk::DeviceAddress), MemoryType::HostUncached);

    u64 memory_offset{};
    ArenaBinds* binds = BindsForArena(arena);
    auto* bda_addrs = reinterpret_cast<vk::DeviceAddress*>(staging.mapped);
    u64 offset = staging.offset;
    for (const auto& range : bind_ranges) {
        Backing backing;
        backing.start = range.start;
        backing.end = range.end;
        backing.memory = device_memory;
        backing.offset = memory_offset >> block_shift;
        resident_ranges.Add(backing);
        memory_tracker->MarkRegionAsDirty(range.start << block_shift,
                                          (range.end - range.start) << block_shift);

        const auto& bind = binds->binds.emplace_back(vk::SparseMemoryBind{
            .resourceOffset = (range.start << block_shift) - arena->cpu_addr,
            .size = (range.end - range.start) << block_shift,
            .memory = device_memory,
            .memoryOffset = memory_offset,
        });

        const u64 gpu_base = arena->BufferDeviceAddress() + bind.resourceOffset;
        LOG_INFO(Render, "Making range start={}, end={} resident gpu=[{:#x}, {:#x})", backing.start,
                 backing.end, gpu_base, gpu_base + bind.size);
        memory_offset += bind.size;

        if (!has_bda) {
            continue;
        }
        for (u32 block = 0; block < bind.size; block += block_size) {
            *(bda_addrs++) = arena->BufferDeviceAddress() + bind.resourceOffset + block;
        }
        const u64 copy_size = (backing.end - backing.start) * sizeof(vk::DeviceAddress);
        copies.emplace_back(offset, backing.start * sizeof(vk::DeviceAddress), copy_size);
        offset += copy_size;
    }

    if (has_bda) {
        staging.Flush();
        runtime.CopyBuffer(staging.buffer, bda_pagetable_buffer.get(), copies);
    }
}

bool BufferCache::SynchronizeMemory(const Buffer* arena, VAddr device_addr, u32 size,
                                    bool is_written, bool is_texel_buffer) {
    boost::container::small_vector<vk::BufferCopy, 4> copies;
    size_t total_size_bytes{};
    memory_tracker->ForEachUploadRange(device_addr, size, is_written, [&](u64 addr, u64 size) {
        copies.emplace_back(total_size_bytes, addr, size);
        total_size_bytes += size;
    });
    if (!copies.empty()) {
        const auto staging = staging_pool.Request(total_size_bytes, MemoryType::HostUncached);
        for (auto& copy : copies) {
            memory->CopySparseMemory(copy.dstOffset, staging.mapped + copy.srcOffset, copy.size);
            copy.srcOffset += staging.offset;
            copy.dstOffset -= arena->cpu_addr;
        }
        staging.Flush();
        runtime.CopyBuffer(staging.buffer, arena, copies);
    }
    if (is_texel_buffer && !is_written) {
        return SynchronizeMemoryFromImage(arena, device_addr, size);
    }
    return false;
}

bool BufferCache::SynchronizeMemoryFromImage(const Buffer* arena, VAddr device_addr, u32 size) {
    if (const auto meta = texture_cache.GetMetaInfo(device_addr)) {
        if (meta->type == TextureCache::MetaType::HTile) {
            static constexpr u32 ZmaskUncompressed = 0xf;
            runtime.FillBuffer(arena, arena->Offset(device_addr), size, ZmaskUncompressed);
            TrackArenaWrite(device_addr, size);
            return true;
        } else if (meta->type == TextureCache::MetaType::CMask) {
            const auto expanded_value = CmaskColorExpandedValue(meta->num_samples);
            if (!expanded_value) {
                LOG_WARNING(Render_Vulkan,
                            "Unsupported CMask sample count: address={:#x}, size={:#x}, "
                            "samples={}, owner={}:{}",
                            device_addr, size, meta->num_samples, meta->owner_id.index,
                            meta->owner_uid);
                return false;
            }
            runtime.FillBuffer(arena, arena->Offset(device_addr), size, *expanded_value);
            TrackArenaWrite(device_addr, size);
            return true;
        } else {
            LOG_WARNING(Render_Vulkan, "Unhandled metadata type {}",
                        magic_enum::enum_name(meta->type));
        }
    }
    const ImageId image_id = texture_cache.FindImageFromRange(device_addr, size);
    if (!image_id) {
        return false;
    }
    Image& image = texture_cache.GetImage(image_id);
    ASSERT_MSG(device_addr == image.info.guest_address,
               "Texel buffer aliases image subresources {:x} : {:x}", device_addr,
               image.info.guest_address);
    const u64 arena_offset = arena->Offset(device_addr);
    boost::container::small_vector<vk::BufferImageCopy, 8> buffer_copies;
    for (u32 mip = 0; mip < image.info.resources.levels; mip++) {
        const auto& mip_info = image.info.mips_layout[mip];
        const u32 width = std::max(image.info.size.width >> mip, 1u);
        const u32 height = std::max(image.info.size.height >> mip, 1u);
        const u32 depth = std::max(image.info.size.depth >> mip, 1u);
        if (arena_offset + mip_info.offset + mip_info.size > arena->size_bytes) {
            break;
        }
        buffer_copies.push_back(vk::BufferImageCopy{
            .bufferOffset = mip_info.offset,
            .bufferRowLength = mip_info.pitch,
            .bufferImageHeight = mip_info.height,
            .imageSubresource{
                .aspectMask = image.aspect_mask & ~vk::ImageAspectFlagBits::eStencil,
                .mipLevel = mip,
                .baseArrayLayer = 0,
                .layerCount = image.info.resources.layers,
            },
            .imageOffset = {0, 0, 0},
            .imageExtent = {width, height, depth},
        });
    }
    if (buffer_copies.empty()) {
        return false;
    }
    auto& tile_manager = texture_cache.GetTileManager();
    const u32 pq_644 = scheduler.ProfBegin();
    tile_manager.TileImage(image, buffer_copies, arena, arena_offset);
    scheduler.ProfEnd(pq_644, 4000644, 3);
    TrackArenaWrite(device_addr, size);
    return true;
}

void BufferCache::SubmitPendingArenaBinds(Vulkan::SubmitInfo& info) {
    if (pending_binds.empty()) {
        return;
    }

    std::vector<vk::SparseBufferMemoryBindInfo> buffer_binds;
    buffer_binds.reserve(pending_binds.size());

    u64 num_binds{};
    u64 bind_bytes{};
    for (const auto& binds : pending_binds) {
        num_binds += binds.binds.size();
        for (const auto& bind : binds.binds) {
            bind_bytes += bind.size;
        }
        buffer_binds.emplace_back(vk::SparseBufferMemoryBindInfo{
            .buffer = binds.arena->Handle(),
            .bindCount = static_cast<u32>(binds.binds.size()),
            .pBinds = binds.binds.data(),
        });
    }

    const u64 signal_tick = memory_semaphore.NextTick();
    const auto signal_sema = memory_semaphore.Handle();

    const vk::TimelineSemaphoreSubmitInfo timeline_si = {
        .signalSemaphoreValueCount = 1u,
        .pSignalSemaphoreValues = &signal_tick,
    };

    const vk::BindSparseInfo sparse_info = {
        .pNext = &timeline_si,
        .bufferBindCount = static_cast<u32>(buffer_binds.size()),
        .pBufferBinds = buffer_binds.data(),
        .signalSemaphoreCount = 1u,
        .pSignalSemaphores = &signal_sema,
    };

    LOG_INFO(Render, "Sparse bind tick={} arenas={} binds={} bytes={:#x}", signal_tick,
             buffer_binds.size(), num_binds, bind_bytes);

    auto submit_result = instance.GetGraphicsQueue().bindSparse(sparse_info);
    if (submit_result == vk::Result::eErrorDeviceLost) {
        instance.ReportDeviceFault();
    }
    ASSERT_MSG(submit_result != vk::Result::eErrorDeviceLost, "Device lost during submit");

    // Diagnostic/workaround: wait for the bind on the host instead of making the next
    // submission wait for it on the GPU.
    static const bool host_wait = std::getenv("SHADPS4_SPARSE_HOST_WAIT") != nullptr;
    if (host_wait) {
        const vk::SemaphoreWaitInfo wait_info = {
            .semaphoreCount = 1,
            .pSemaphores = &signal_sema,
            .pValues = &signal_tick,
        };
        constexpr u64 HostWaitTimeoutNs = 5'000'000'000ULL;
        const auto wait_result = instance.GetDevice().waitSemaphores(&wait_info, HostWaitTimeoutNs);
        if (wait_result == vk::Result::eErrorDeviceLost) {
            instance.ReportDeviceFault();
        }
        ASSERT_MSG(wait_result == vk::Result::eSuccess,
                   "Sparse bind tick={} did not complete on host wait: {}", signal_tick,
                   vk::to_string(wait_result));
    } else {
        info.AddWait(signal_sema, signal_tick);
    }

    pending_binds.clear();
}

} // namespace VideoCore
