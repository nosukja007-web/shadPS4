// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include "core/file_sys/ifile.h"

namespace Core::FileSys {

class HostFsBackend;

/// Read-only backend placed after the dumped system font directory.
/// When a game asks for a PS4 system font (e.g. SST-Roman.otf, SCEPS4Yoongd-Medium.otf)
/// that was not dumped, it serves a host font that covers the same script, so text such as
/// the Korean entry of a language menu is still drawn instead of silently missing.
class FontFallbackBackend final : public IBackend {
public:
    explicit FontFallbackBackend(std::filesystem::path host_font_dir);
    ~FontFallbackBackend() override;

    /// Returns nullptr when no usable host font directory exists or the fallback is disabled
    /// (SHADPS4_NO_FONT_FALLBACK=1).
    static std::shared_ptr<FontFallbackBackend> Create();

    bool Exists(std::string_view rel_path) override;
    bool IsDirectory(std::string_view rel_path) override;
    bool Stat(std::string_view rel_path, FileStat& out) override;
    std::unique_ptr<IFile> Open(std::string_view rel_path,
                                Common::FS::FileAccessMode mode) override;
    std::unique_ptr<IDirectory> OpenDir(std::string_view rel_path) override;

    bool IsReadOnly() const override {
        return true;
    }

    std::filesystem::path RootPath() const override;
    std::optional<std::vector<u8>> ReadFile(std::string_view rel_path) const override;

private:
    /// Host font file name (inside the host font dir) to use for a guest font file name.
    std::optional<std::string> Map(std::string_view rel_path) const;

    std::filesystem::path m_dir;
    std::unique_ptr<HostFsBackend> m_host;
};

} // namespace Core::FileSys
