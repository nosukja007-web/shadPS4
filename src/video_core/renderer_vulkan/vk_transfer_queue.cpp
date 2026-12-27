// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <mutex>

#include "common/assert.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_platform.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_transfer_queue.h"

namespace Vulkan {

TransferQueue::TransferQueue(const Instance& instance_)
    : instance{instance_}, semaphore{instance_} {
    const auto device = instance.GetDevice();
    const vk::CommandPoolCreateInfo pool_ci = {
        .flags = vk::CommandPoolCreateFlagBits::eTransient |
                 vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
        .queueFamilyIndex = instance.GetTransferQueueFamilyIndex(),
    };
    command_pool = Check<"create transfer command pool">(device.createCommandPoolUnique(pool_ci));
}

TransferQueue::~TransferQueue() {
    if (!commands.empty()) {
        Wait(commands.back().tick);
    }
}

u64 TransferQueue::CopyBuffer(vk::Buffer src, vk::Buffer dst,
                              std::span<const vk::BufferCopy> copies, vk::Semaphore wait_semaphore,
                              u64 wait_value) {
    vk::CommandBuffer cmdbuf;
    if (!commands.empty() && IsFree(commands.front().tick)) {
        cmdbuf = commands.front().cmdbuf;
        commands.pop_front();
    } else {
        const vk::CommandBufferAllocateInfo alloc_info = {
            .commandPool = *command_pool,
            .level = vk::CommandBufferLevel::ePrimary,
            .commandBufferCount = 1,
        };
        cmdbuf = Check<"allocate transfer command buffer">(
                     instance.GetDevice().allocateCommandBuffers(alloc_info))
                     .front();
    }
    Check(cmdbuf.begin({.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit}));
    cmdbuf.copyBuffer(src, dst, copies);
    const vk::MemoryBarrier host_barrier = {
        .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
        .dstAccessMask = vk::AccessFlagBits::eHostRead,
    };
    cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eHost,
                           {}, host_barrier, {}, {});
    Check(cmdbuf.end());

    const u64 signal_value = semaphore.NextTick();
    const vk::Semaphore signal_semaphore = semaphore.Handle();
    const vk::PipelineStageFlags wait_stage = vk::PipelineStageFlagBits::eTransfer;
    const vk::TimelineSemaphoreSubmitInfo timeline_si = {
        .waitSemaphoreValueCount = 1u,
        .pWaitSemaphoreValues = &wait_value,
        .signalSemaphoreValueCount = 1u,
        .pSignalSemaphoreValues = &signal_value,
    };
    const vk::SubmitInfo submit_info = {
        .pNext = &timeline_si,
        .waitSemaphoreCount = 1u,
        .pWaitSemaphores = &wait_semaphore,
        .pWaitDstStageMask = &wait_stage,
        .commandBufferCount = 1u,
        .pCommandBuffers = &cmdbuf,
        .signalSemaphoreCount = 1u,
        .pSignalSemaphores = &signal_semaphore,
    };
    {
        std::scoped_lock lk{Scheduler::submit_mutex};
        const auto submit_result = instance.GetTransferQueue().submit(submit_info);
        if (submit_result == vk::Result::eErrorDeviceLost) {
            instance.ReportDeviceFault();
        }
        ASSERT_MSG(submit_result == vk::Result::eSuccess, "Transfer queue submit failed: {}",
                   vk::to_string(submit_result));
    }
    commands.push_back({cmdbuf, signal_value});
    return signal_value;
}

} // namespace Vulkan
