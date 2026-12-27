// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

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
    /// submitted already, and waits for the copy to finish.
    void CopyBuffer(vk::Buffer src, vk::Buffer dst, std::span<const vk::BufferCopy> copies,
                    vk::Semaphore wait_semaphore, u64 wait_value);

private:
    const Instance& instance;
    Semaphore semaphore;
    vk::UniqueCommandPool command_pool;
    vk::CommandBuffer cmdbuf;
};

} // namespace Vulkan
