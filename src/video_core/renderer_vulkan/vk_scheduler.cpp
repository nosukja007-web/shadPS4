// SPDX-FileCopyrightText: Copyright 2025 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include "common/assert.h"
#include "common/debug.h"
#include "common/logging/log.h"
#include "common/thread.h"
#include "imgui/renderer/texture_manager.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"

#ifdef _WIN32
#include <windows.h>
#endif

namespace Vulkan {

std::mutex Scheduler::submit_mutex;

static constexpr u32 ProfPoolSize = 1u << 16;

u32 Scheduler::ProfBegin() {
    if (!gpu_prof) {
        return 0;
    }
    const u32 q = prof_next;
    prof_next = (prof_next + 2) % ProfPoolSize;
    CommandBuffer().writeTimestamp2(vk::PipelineStageFlagBits2::eAllCommands, prof_pool, q);
    return q;
}

void Scheduler::ProfEnd(u32 query, u64 label, u8 kind) {
    if (!gpu_prof) {
        return;
    }
    CommandBuffer().writeTimestamp2(vk::PipelineStageFlagBits2::eAllCommands, prof_pool, query + 1);
    prof_recs.push_back({query, kind, label});
}

/// Host clock in the units of the calibrated host time domain.
static u64 HostTicks() {
#ifdef _WIN32
    LARGE_INTEGER ticks;
    QueryPerformanceCounter(&ticks);
    return static_cast<u64>(ticks.QuadPart);
#else
    return 0;
#endif
}

static double HostTicksToMs(s64 ticks) {
#ifdef _WIN32
    LARGE_INTEGER frequency;
    QueryPerformanceFrequency(&frequency);
    return static_cast<double>(ticks) * 1000.0 / static_cast<double>(frequency.QuadPart);
#else
    return 0.0;
#endif
}

void Scheduler::ProfDescribe(u64 tick, double total_ms, u64 submitted, u64 woken) {
    const auto batch = std::ranges::find(prof_batches, tick, &ProfBatch::tick);
    if (batch == prof_batches.end()) {
        return;
    }
    const double period = instance.GetPhysicalDevice().getProperties().limits.timestampPeriod;
    struct Span {
        u64 begin;
        u64 end;
        u8 kind;
        u64 label;
    };
    std::vector<Span> spans;
    u64 session_begin = 0;
    u64 session_end = 0;
    for (const auto& r : batch->recs) {
        std::array<u64, 2> ts{};
        const auto res = instance.GetDevice().getQueryPoolResults(
            prof_pool, r.query, 2, sizeof(ts), ts.data(), sizeof(u64),
            vk::QueryResultFlagBits::e64 | vk::QueryResultFlagBits::eWait);
        if (res != vk::Result::eSuccess) {
            continue;
        }
        if (r.kind == 3 && r.label == 0) {
            session_begin = session_begin ? std::min(session_begin, ts[0]) : ts[0];
            session_end = std::max(session_end, ts[1]);
        } else {
            spans.push_back({ts[0], ts[1], r.kind, r.label});
        }
    }
    const auto ms = [period](u64 from, u64 to) {
        return static_cast<double>(static_cast<s64>(to - from)) * period / 1e6;
    };
    std::ranges::sort(spans, {}, &Span::begin);
    double busy = 0.0;
    double gap = 0.0;
    std::size_t gap_index = 0;
    u64 last_end = session_begin;
    for (std::size_t i = 0; i < spans.size(); ++i) {
        busy += ms(spans[i].begin, spans[i].end);
        if (spans[i].begin > last_end && ms(last_end, spans[i].begin) > gap) {
            gap = ms(last_end, spans[i].begin);
            gap_index = i;
        }
        last_end = std::max(last_end, spans[i].end);
    }
    const double session = ms(session_begin, session_end);
    LOG_INFO(Render,
             "RBT slow total={:.3f} gpu_session={:.3f} outside={:.3f} cmds={} busy={:.3f} "
             "tail={:.3f} gap={:.3f} at {} before kind={} label={:#x}",
             total_ms, session, total_ms - session, spans.size(), busy, ms(last_end, session_end),
             gap, gap_index, spans.empty() ? 0 : spans[gap_index].kind,
             spans.empty() ? 0 : spans[gap_index].label);
    if (VULKAN_HPP_DEFAULT_DISPATCHER.vkGetCalibratedTimestampsEXT) {
        const std::array<vk::CalibratedTimestampInfoEXT, 2> infos = {{
            {.timeDomain = vk::TimeDomainEXT::eDevice},
            {.timeDomain = vk::TimeDomainEXT::eQueryPerformanceCounter},
        }};
        std::array<u64, 2> now{};
        u64 deviation{};
        const auto res = instance.GetDevice().getCalibratedTimestampsEXT(
            static_cast<u32>(infos.size()), infos.data(), now.data(), &deviation);
        if (res == vk::Result::eSuccess) {
            const auto host_ago = [&](u64 ticks) {
                return HostTicksToMs(static_cast<s64>(now[1] - ticks));
            };
            LOG_INFO(Render, "RBT slow start_delay={:.3f} wake_delay={:.3f}",
                     host_ago(submitted) - ms(session_begin, now[0]),
                     ms(session_end, now[0]) - host_ago(woken));
        }
    }
    std::ranges::sort(spans, std::greater{}, [](const Span& s) { return s.end - s.begin; });
    for (std::size_t i = 0; i < std::min<std::size_t>(spans.size(), 3); ++i) {
        LOG_INFO(Render, "RBT slow   {:.3f} ms kind={} label={:#x}",
                 ms(spans[i].begin, spans[i].end), spans[i].kind, spans[i].label);
    }
}

void Scheduler::ProfCollect(bool wait) {
    const auto device = instance.GetDevice();
    const double period = instance.GetPhysicalDevice().getProperties().limits.timestampPeriod;
    work_semaphore.Refresh();
    std::size_t done = 0;
    for (auto& batch : prof_batches) {
        if (!wait && !work_semaphore.IsFree(batch.tick)) {
            break;
        }
        for (const auto& r : batch.recs) {
            std::array<u64, 2> ts{};
            const auto res = device.getQueryPoolResults(
                prof_pool, r.query, 2, sizeof(ts), ts.data(), sizeof(u64),
                vk::QueryResultFlagBits::e64 | vk::QueryResultFlagBits::eWait);
            device.resetQueryPool(prof_pool, r.query, 2);
            if (res != vk::Result::eSuccess || ts[1] < ts[0]) {
                continue;
            }
            const u64 ns = static_cast<u64>((ts[1] - ts[0]) * period);
            auto& e = prof_acc[r.kind & 3][r.label];
            e.first += ns;
            e.second++;
            prof_busy_ns += ns;
        }
        ++done;
    }
    prof_batches.erase(prof_batches.begin(), prof_batches.begin() + done);

    const u64 now = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count();
    if (prof_window_start == 0) {
        prof_window_start = now;
    }
    if (now - prof_window_start < 1000) {
        return;
    }
    static constexpr const char* kinds[4] = {"draw", "dispatch", "copy", "other"};
    LOG_INFO(Render_Vulkan, "GPUPROF window={}ms cmd_ns_total={:.2f}ms", now - prof_window_start,
             prof_busy_ns / 1e6);
    struct Row {
        u64 ns;
        u32 cnt;
        u8 kind;
        u64 label;
    };
    std::vector<Row> rows;
    for (u8 k = 0; k < 4; ++k) {
        u64 kind_ns = 0;
        u32 kind_cnt = 0;
        for (const auto& [label, v] : prof_acc[k]) {
            rows.push_back({v.first, v.second, k, label});
            kind_ns += v.first;
            kind_cnt += v.second;
        }
        if (kind_cnt) {
            LOG_INFO(Render_Vulkan, "GPUPROF  {} total={:.2f}ms n={}", kinds[k], kind_ns / 1e6,
                     kind_cnt);
        }
        prof_acc[k].clear();
    }
    std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return a.ns > b.ns; });
    for (std::size_t i = 0; i < std::min<std::size_t>(rows.size(), 12); ++i) {
        LOG_INFO(Render_Vulkan, "GPUPROF   {:8.2f}ms n={:5} {} {:#018x}", rows[i].ns / 1e6,
                 rows[i].cnt, kinds[rows[i].kind], rows[i].label);
    }
    prof_busy_ns = 0;
    prof_window_start = now;
}

Scheduler::Scheduler(const Instance& instance)
    : instance{instance}, work_semaphore{instance}, command_pool{instance, &work_semaphore} {
#if TRACY_GPU_ENABLED
    profiler_scope = reinterpret_cast<tracy::VkCtxScope*>(std::malloc(sizeof(tracy::VkCtxScope)));
#endif
    if (std::getenv("SHADPS4_GPU_PROF")) {
        const vk::QueryPoolCreateInfo qci = {
            .queryType = vk::QueryType::eTimestamp,
            .queryCount = ProfPoolSize,
        };
        auto [res, pool] = instance.GetDevice().createQueryPool(qci);
        if (res == vk::Result::eSuccess) {
            prof_pool = pool;
            instance.GetDevice().resetQueryPool(prof_pool, 0, ProfPoolSize);
            gpu_prof = true;
        }
    }
    BeginSession();
    priority_pending_ops_thread =
        std::jthread(std::bind_front(&Scheduler::PriorityPendingOpsThread, this));
}

Scheduler::~Scheduler() {
#if TRACY_GPU_ENABLED
    std::free(profiler_scope);
#endif
}

void Scheduler::BeginRendering(const RenderState& new_state) {
    if (is_rendering && render_state == new_state) {
        return;
    }
    EndRendering();
    is_rendering = true;
    render_state = new_state;

    std::array<vk::RenderingAttachmentInfo, 8> color_attachments;
    for (u32 i = 0; i < render_state.num_color_attachments; ++i) {
        const auto& cb = render_state.color_attachments[i];
        color_attachments[i] = vk::RenderingAttachmentInfo{
            .imageView = cb.image_view,
            .imageLayout = cb.image_layout,
            .loadOp = cb.is_clear ? vk::AttachmentLoadOp::eClear : vk::AttachmentLoadOp::eLoad,
            .storeOp = vk::AttachmentStoreOp::eStore,
            .clearValue = vk::ClearValue{.color = vk::ClearColorValue{.uint32 = cb.clear_value}},
        };
    }

    const auto& db = render_state.depth_stencil_attachment;
    const vk::RenderingAttachmentInfo depth_attachment = {
        .imageView = db.image_view,
        .imageLayout = db.image_layout,
        .loadOp = db.depth_clear ? vk::AttachmentLoadOp::eClear : vk::AttachmentLoadOp::eLoad,
        .storeOp = vk::AttachmentStoreOp::eStore,
        .clearValue =
            vk::ClearValue{.depthStencil = vk::ClearDepthStencilValue{.depth = std::bit_cast<float>(
                                                                          db.clear_value[0])}},
    };
    const vk::RenderingAttachmentInfo stencil_attachment = {
        .imageView = db.image_view,
        .imageLayout = db.image_layout,
        .loadOp = db.stencil_clear ? vk::AttachmentLoadOp::eClear : vk::AttachmentLoadOp::eLoad,
        .storeOp = vk::AttachmentStoreOp::eStore,
        .clearValue = vk::ClearValue{.depthStencil =
                                         vk::ClearDepthStencilValue{.stencil = db.clear_value[1]}},
    };

    const vk::RenderingInfo rendering_info = {
        .renderArea =
            {
                .offset = {0, 0},
                .extent = {render_state.width, render_state.height},
            },
        .layerCount = render_state.num_layers,
        .colorAttachmentCount = render_state.num_color_attachments,
        .pColorAttachments = color_attachments.data(),
        .pDepthAttachment = db.has_depth ? &depth_attachment : nullptr,
        .pStencilAttachment = db.has_stencil ? &stencil_attachment : nullptr,
    };

    CommandBuffer().beginRendering(rendering_info);
}

void Scheduler::EndRendering() {
    if (!is_rendering) {
        return;
    }
    is_rendering = false;
    CommandBuffer().endRendering();
}

vk::CommandBuffer Scheduler::UploadCommandBuffer() {
    auto& upload_cmdbuf = sessions.back().upload;
    if (upload_cmdbuf) {
        return upload_cmdbuf;
    }
    const vk::CommandBufferBeginInfo begin_info = {
        .flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit,
    };
    upload_cmdbuf = command_pool.Commit();
    Check(upload_cmdbuf.begin(begin_info));
    return upload_cmdbuf;
}

void Scheduler::Flush(SubmitInfo& info) {
    // When flushing, we only send data to the driver; no waiting is necessary.
    SubmitExecution(info);
}

void Scheduler::Flush() {
    SubmitInfo info{};
    Flush(info);
}

void Scheduler::Finish() {
    // When finishing, we need to wait for the submission to have executed on the device.
    const u64 presubmit_tick = CurrentTick();
    SubmitInfo info{};
    SubmitExecution(info);
    Wait(presubmit_tick);
}

void Scheduler::FinishTraced(u64 bytes) {
    using Clock = std::chrono::steady_clock;
    const auto ms = [](Clock::time_point from) {
        return std::chrono::duration<double, std::milli>(Clock::now() - from).count();
    };
    const auto query = [this] {
        return instance.GetDevice().getSemaphoreCounterValue(work_semaphore.Handle()).value;
    };
    static const bool poll = std::getenv("SHADPS4_READBACK_POLL") != nullptr;
    const u64 tick = CurrentTick();
    const auto start = Clock::now();
    const u64 pending = tick - 1 - std::min(query(), tick - 1);
    SubmitInfo info{};
    SubmitExecution(info);
    const double submit_ms = ms(start);
    const u64 submitted = HostTicks();
    double previous_ms = -1.0;
    double stall_ms = 0.0;
    if (poll) {
        auto last = Clock::now();
        for (u64 value = query(); value < tick; value = query()) {
            if (previous_ms < 0.0 && value >= tick - 1) {
                previous_ms = ms(start);
            }
            std::this_thread::yield();
            // Long steps mean this thread lost its core.
            stall_ms = std::max(stall_ms, ms(last));
            last = Clock::now();
        }
    }
    Wait(tick);
    const u64 woken = HostTicks();
    const double total_ms = ms(start);
    LOG_INFO(Render,
             "RBT finish {:.3f} ms bytes={:#x} submit={:.3f} previous={:.3f} stall={:.3f} pending={} "
             "submits={} "
             "img_alloc={} img_free={} arena_alloc={} pipelines={}",
             total_ms, bytes, submit_ms, previous_ms, stall_ms, pending, WaitTrace::submits.exchange(0),
             WaitTrace::image_allocs.exchange(0), WaitTrace::image_frees.exchange(0),
             WaitTrace::arena_allocs.exchange(0), WaitTrace::pipelines.exchange(0));
    if (gpu_prof && total_ms > 20.0) {
        ProfDescribe(tick, total_ms - submit_ms, submitted, woken);
    }
}

void Scheduler::Wait(u64 tick) {
    if (tick >= work_semaphore.CurrentTick()) {
        // Make sure we are not waiting for the current tick without signalling
        SubmitInfo info{};
        Flush(info);
    }
    work_semaphore.Wait(tick);
}

void Scheduler::PopPendingOperations() {
    std::unique_lock lk(pending_ops_mutex);
    work_semaphore.Refresh();
    while (!pending_ops.empty() && work_semaphore.IsFree(pending_ops.front().gpu_tick)) {
        pending_ops.front().callback();
        pending_ops.pop();
    }
}

void Scheduler::BeginSession() {
    EndSession();

    auto& session = sessions.emplace_back();

    const vk::CommandBufferBeginInfo begin_info = {
        .flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit,
    };
    session.primary = command_pool.Commit();
    Check(session.primary.begin(begin_info));
    if (gpu_prof) {
        session_prof_q = ProfBegin();
    }

    // Invalidate dynamic state so it gets applied to the new command buffer.
    dynamic_state.Invalidate();

#if TRACY_GPU_ENABLED
    auto* profiler_ctx = instance.GetProfilerContext();
    if (profiler_ctx) {
        static const auto scope_loc =
            GPU_SCOPE_LOCATION("Guest Frame", MarkersPalette::GpuMarkerColor);
        new (profiler_scope) tracy::VkCtxScope{profiler_ctx, &scope_loc, current_cmdbuf, true};
    }
#endif
}

void Scheduler::EndSession() {
    if (sessions.empty()) {
        return;
    }

    if (on_session) {
        on_session();
    }

    const auto& session = sessions.back();
    if (session.upload) {
        Check(session.upload.end());
    }

    EndRendering();
    if (gpu_prof) {
        ProfEnd(session_prof_q, 0, 3);
    }
    Check(session.primary.end());
}

void Scheduler::SubmitExecution(SubmitInfo& info) {
    std::scoped_lock lk{submit_mutex};
    const u64 signal_value = work_semaphore.NextTick();
    ++WaitTrace::submits;

#if TRACY_GPU_ENABLED
    auto* profiler_ctx = instance.GetProfilerContext();
    if (profiler_ctx) {
        profiler_scope->~VkCtxScope();
        TracyVkCollect(profiler_ctx, current_cmdbuf);
    }
#endif

    if (on_submit) {
        on_submit(info);
    }

    EndSession();

    std::vector<vk::CommandBuffer> cmd_buffers;
    cmd_buffers.reserve(sessions.size() * 2);

    for (const auto& session : sessions) {
        if (session.upload) {
            cmd_buffers.push_back(session.upload);
        }
        cmd_buffers.push_back(session.primary);
    }
    sessions.clear();

    const vk::Semaphore timeline = work_semaphore.Handle();
    info.AddSignal(timeline, signal_value);

    std::array<vk::PipelineStageFlags, std::tuple_size_v<decltype(info.wait_semas)>>
        wait_stage_masks;
    wait_stage_masks.fill(vk::PipelineStageFlagBits::eAllCommands);

    const vk::TimelineSemaphoreSubmitInfo timeline_si = {
        .waitSemaphoreValueCount = info.num_wait_semas,
        .pWaitSemaphoreValues = info.wait_ticks.data(),
        .signalSemaphoreValueCount = info.num_signal_semas,
        .pSignalSemaphoreValues = info.signal_ticks.data(),
    };

    const vk::SubmitInfo submit_info = {
        .pNext = &timeline_si,
        .waitSemaphoreCount = info.num_wait_semas,
        .pWaitSemaphores = info.wait_semas.data(),
        .pWaitDstStageMask = wait_stage_masks.data(),
        .commandBufferCount = static_cast<u32>(cmd_buffers.size()),
        .pCommandBuffers = cmd_buffers.data(),
        .signalSemaphoreCount = info.num_signal_semas,
        .pSignalSemaphores = info.signal_semas.data(),
    };

    ImGui::Core::TextureManager::Submit();
    auto submit_result = instance.GetGraphicsQueue().submit(submit_info, info.fence);
    if (submit_result == vk::Result::eErrorDeviceLost) {
        instance.ReportDeviceFault();
    }
    ASSERT_MSG(submit_result != vk::Result::eErrorDeviceLost, "Device lost during submit");

    work_semaphore.Refresh();
    if (gpu_prof) {
        if (!prof_recs.empty()) {
            prof_batches.push_back({signal_value, std::move(prof_recs)});
            prof_recs.clear();
        }
        // Keep the ring from wrapping onto unread queries.
        ProfCollect(prof_batches.size() > 64);
    }
    BeginSession();

    // Apply pending operations
    PopPendingOperations();
}

void Scheduler::PriorityPendingOpsThread(std::stop_token stoken) {
    Common::SetCurrentThreadName("shadPS4:GpuSchedPriorityPendingOpsRunner");

    while (!stoken.stop_requested()) {
        PendingOp op;
        {
            std::unique_lock lk(priority_pending_ops_mutex);
            priority_pending_ops_cv.wait(lk, stoken,
                                         [this] { return !priority_pending_ops.empty(); });
            if (stoken.stop_requested()) {
                break;
            }

            op = std::move(priority_pending_ops.front());
            priority_pending_ops.pop();
        }

        work_semaphore.Wait(op.gpu_tick);
        if (stoken.stop_requested()) {
            break;
        }

        op.callback();
    }
}

void DynamicState::Commit(const Instance& instance, const vk::CommandBuffer& cmdbuf) {
    if (dirty_state.viewports) {
        dirty_state.viewports = false;
        cmdbuf.setViewportWithCount(viewports);
    }
    if (dirty_state.scissors) {
        dirty_state.scissors = false;
        cmdbuf.setScissorWithCount(scissors);
    }
    if (dirty_state.depth_test_enabled) {
        dirty_state.depth_test_enabled = false;
        cmdbuf.setDepthTestEnable(depth_test_enabled);
    }
    if (dirty_state.depth_write_enabled) {
        dirty_state.depth_write_enabled = false;
        // Note that this must be set in a command buffer even if depth test is disabled.
        cmdbuf.setDepthWriteEnable(depth_write_enabled);
    }
    if (depth_test_enabled && dirty_state.depth_compare_op) {
        dirty_state.depth_compare_op = false;
        cmdbuf.setDepthCompareOp(depth_compare_op);
    }
    if (dirty_state.depth_bounds_test_enabled) {
        dirty_state.depth_bounds_test_enabled = false;
        if (instance.IsDepthBoundsSupported()) {
            cmdbuf.setDepthBoundsTestEnable(depth_bounds_test_enabled);
        }
    }
    if (depth_bounds_test_enabled && dirty_state.depth_bounds) {
        dirty_state.depth_bounds = false;
        if (instance.IsDepthBoundsSupported()) {
            cmdbuf.setDepthBounds(depth_bounds_min, depth_bounds_max);
        }
    }
    if (dirty_state.depth_bias_enabled) {
        dirty_state.depth_bias_enabled = false;
        cmdbuf.setDepthBiasEnable(depth_bias_enabled);
    }
    if (depth_bias_enabled && dirty_state.depth_bias) {
        dirty_state.depth_bias = false;
        cmdbuf.setDepthBias(depth_bias_constant, depth_bias_clamp, depth_bias_slope);
    }
    if (dirty_state.stencil_test_enabled) {
        dirty_state.stencil_test_enabled = false;
        cmdbuf.setStencilTestEnable(stencil_test_enabled);
    }
    if (stencil_test_enabled) {
        if (dirty_state.stencil_front_ops && dirty_state.stencil_back_ops &&
            stencil_front_ops == stencil_back_ops) {
            dirty_state.stencil_front_ops = false;
            dirty_state.stencil_back_ops = false;
            cmdbuf.setStencilOp(vk::StencilFaceFlagBits::eFrontAndBack, stencil_front_ops.fail_op,
                                stencil_front_ops.pass_op, stencil_front_ops.depth_fail_op,
                                stencil_front_ops.compare_op);
        } else {
            if (dirty_state.stencil_front_ops) {
                dirty_state.stencil_front_ops = false;
                cmdbuf.setStencilOp(vk::StencilFaceFlagBits::eFront, stencil_front_ops.fail_op,
                                    stencil_front_ops.pass_op, stencil_front_ops.depth_fail_op,
                                    stencil_front_ops.compare_op);
            }
            if (dirty_state.stencil_back_ops) {
                dirty_state.stencil_back_ops = false;
                cmdbuf.setStencilOp(vk::StencilFaceFlagBits::eBack, stencil_back_ops.fail_op,
                                    stencil_back_ops.pass_op, stencil_back_ops.depth_fail_op,
                                    stencil_back_ops.compare_op);
            }
        }
        if (dirty_state.stencil_front_reference && dirty_state.stencil_back_reference &&
            stencil_front_reference == stencil_back_reference) {
            dirty_state.stencil_front_reference = false;
            dirty_state.stencil_back_reference = false;
            cmdbuf.setStencilReference(vk::StencilFaceFlagBits::eFrontAndBack,
                                       stencil_front_reference);
        } else {
            if (dirty_state.stencil_front_reference) {
                dirty_state.stencil_front_reference = false;
                cmdbuf.setStencilReference(vk::StencilFaceFlagBits::eFront,
                                           stencil_front_reference);
            }
            if (dirty_state.stencil_back_reference) {
                dirty_state.stencil_back_reference = false;
                cmdbuf.setStencilReference(vk::StencilFaceFlagBits::eBack, stencil_back_reference);
            }
        }
        if (dirty_state.stencil_front_write_mask && dirty_state.stencil_back_write_mask &&
            stencil_front_write_mask == stencil_back_write_mask) {
            dirty_state.stencil_front_write_mask = false;
            dirty_state.stencil_back_write_mask = false;
            cmdbuf.setStencilWriteMask(vk::StencilFaceFlagBits::eFrontAndBack,
                                       stencil_front_write_mask);
        } else {
            if (dirty_state.stencil_front_write_mask) {
                dirty_state.stencil_front_write_mask = false;
                cmdbuf.setStencilWriteMask(vk::StencilFaceFlagBits::eFront,
                                           stencil_front_write_mask);
            }
            if (dirty_state.stencil_back_write_mask) {
                dirty_state.stencil_back_write_mask = false;
                cmdbuf.setStencilWriteMask(vk::StencilFaceFlagBits::eBack, stencil_back_write_mask);
            }
        }
        if (dirty_state.stencil_front_compare_mask && dirty_state.stencil_back_compare_mask &&
            stencil_front_compare_mask == stencil_back_compare_mask) {
            dirty_state.stencil_front_compare_mask = false;
            dirty_state.stencil_back_compare_mask = false;
            cmdbuf.setStencilCompareMask(vk::StencilFaceFlagBits::eFrontAndBack,
                                         stencil_front_compare_mask);
        } else {
            if (dirty_state.stencil_front_compare_mask) {
                dirty_state.stencil_front_compare_mask = false;
                cmdbuf.setStencilCompareMask(vk::StencilFaceFlagBits::eFront,
                                             stencil_front_compare_mask);
            }
            if (dirty_state.stencil_back_compare_mask) {
                dirty_state.stencil_back_compare_mask = false;
                cmdbuf.setStencilCompareMask(vk::StencilFaceFlagBits::eBack,
                                             stencil_back_compare_mask);
            }
        }
    }
    if (dirty_state.primitive_restart_enable) {
        dirty_state.primitive_restart_enable = false;
        cmdbuf.setPrimitiveRestartEnable(primitive_restart_enable);
    }
    if (dirty_state.rasterizer_discard_enable) {
        dirty_state.rasterizer_discard_enable = false;
        cmdbuf.setRasterizerDiscardEnable(rasterizer_discard_enable);
    }
    if (dirty_state.cull_mode) {
        dirty_state.cull_mode = false;
        cmdbuf.setCullMode(cull_mode);
    }
    if (dirty_state.front_face) {
        dirty_state.front_face = false;
        cmdbuf.setFrontFace(front_face);
    }
    if (dirty_state.blend_constants) {
        dirty_state.blend_constants = false;
        cmdbuf.setBlendConstants(blend_constants.data());
    }
    if (dirty_state.color_write_masks) {
        dirty_state.color_write_masks = false;
        if (instance.IsDynamicColorWriteMaskSupported()) {
            cmdbuf.setColorWriteMaskEXT(0, color_write_masks);
        }
    }
    if (dirty_state.line_width) {
        dirty_state.line_width = false;
        cmdbuf.setLineWidth(line_width);
    }
    if (dirty_state.feedback_loop_enabled && instance.IsAttachmentFeedbackLoopLayoutSupported()) {
        dirty_state.feedback_loop_enabled = false;
        cmdbuf.setAttachmentFeedbackLoopEnableEXT(feedback_loop_enabled
                                                      ? vk::ImageAspectFlagBits::eColor
                                                      : vk::ImageAspectFlagBits::eNone);
    }
}

} // namespace Vulkan
