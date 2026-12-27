// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <deque>
#include <span>
#include "common/types.h"
#include "video_core/renderer_vulkan/vk_common.h"
#include "video_core/renderer_vulkan/vk_semaphore.h"

namespace Vulkan {

class Instance;

/// Copies buffers on the dedicated transfer queue, so that the copy does not have to wait for work
/// queued on the graphics queue that it does not depend on.
class TransferQueue {
public:
    explicit TransferQueue(const Instance& instance);
    ~TransferQueue();

    TransferQueue(const TransferQueue&) = delete;
    TransferQueue& operator=(const TransferQueue&) = delete;

    /// Copies the regions once the timeline semaphore reaches the value, which must have been
    /// submitted already. Returns the tick at which the copy has finished.
    u64 CopyBuffer(vk::Buffer src, vk::Buffer dst, std::span<const vk::BufferCopy> copies,
                   vk::Semaphore wait_semaphore, u64 wait_value);

    [[nodiscard]] bool IsFree(u64 tick) {
        if (!semaphore.IsFree(tick)) {
            semaphore.Refresh();
        }
        return semaphore.IsFree(tick);
    }

    void Wait(u64 tick) {
        semaphore.Wait(tick);
    }

private:
    struct Commands {
        vk::CommandBuffer cmdbuf;
        u64 tick;
    };

    const Instance& instance;
    Semaphore semaphore;
    vk::UniqueCommandPool command_pool;
    std::deque<Commands> commands;
};

} // namespace Vulkan
