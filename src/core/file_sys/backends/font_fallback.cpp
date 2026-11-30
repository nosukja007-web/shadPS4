// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <array>
#include <cstdlib>
#include <mutex>
#include <unordered_set>
#include "common/logging/log.h"
#include "common/string_util.h"
#include "core/file_sys/backends/font_fallback.h"
#include "core/file_sys/backends/host_fs.h"

namespace Core::FileSys {

namespace {

bool Contains(const std::string& s, std::string_view needle) {
    return s.find(needle) != std::string::npos;
}

enum class Weight { Light, Regular, Medium, Bold };

Weight GuessWeight(const std::string& name) {
    if (Contains(name, "bold") || Contains(name, "-bd") || Contains(name, "heavy") ||
        Contains(name, "black")) {
        return Weight::Bold;
    }
    if (Contains(name, "medium") || Contains(name, "-md")) {
        return Weight::Medium;
    }
    if (Contains(name, "light") || Contains(name, "-lt") || Contains(name, "thin")) {
        return Weight::Light;
    }
    return Weight::Regular;
}

bool IsFontFile(const std::string& name) {
    return name.ends_with(".otf") || name.ends_with(".ttf") || name.ends_with(".ttc") ||
           name.ends_with(".pfb");
}

} // namespace

FontFallbackBackend::FontFallbackBackend(std::filesystem::path host_font_dir)
    : m_dir{std::move(host_font_dir)},
      m_host{std::make_unique<HostFsBackend>(m_dir, /*read_only=*/true)} {}

FontFallbackBackend::~FontFallbackBackend() = default;

std::shared_ptr<FontFallbackBackend> FontFallbackBackend::Create() {
    if (const char* env = std::getenv("SHADPS4_NO_FONT_FALLBACK"); env && env[0] == '1') {
        return nullptr;
    }
#ifdef _WIN32
    std::filesystem::path dir;
    if (const char* windir = std::getenv("WINDIR"); windir && windir[0]) {
        dir = std::filesystem::path{windir} / "Fonts";
    } else {
        dir = "C:\\Windows\\Fonts";
    }
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec)) {
        return nullptr;
    }
    return std::make_shared<FontFallbackBackend>(dir);
#else
    return nullptr;
#endif
}

std::optional<std::string> FontFallbackBackend::Map(std::string_view rel_path) const {
    // Only plain file names directly inside the font directory.
    if (rel_path.empty() || rel_path.find('/') != std::string_view::npos ||
        rel_path.find('\\') != std::string_view::npos) {
        return std::nullopt;
    }
    const std::string name = Common::ToLower(std::string{rel_path});
    if (!IsFontFile(name)) {
        return std::nullopt;
    }
    const Weight w = GuessWeight(name);
    const bool italic = Contains(name, "italic") || Contains(name, "oblique");

    // Candidates in order of preference; the first one present on the host wins.
    std::vector<std::string_view> c;
    if (Contains(name, "yoon") || Contains(name, "kor") || Contains(name, "hangul") ||
        Contains(name, "hangl") || Contains(name, "-yg-")) {
        // Korean (PS4: SCEPS4Yoongd-*.otf)
        if (w == Weight::Bold) {
            c = {"malgunbd.ttf", "malgun.ttf"};
        } else if (w == Weight::Light) {
            c = {"malgunsl.ttf", "malgun.ttf"};
        } else {
            c = {"malgun.ttf"};
        }
    } else if (Contains(name, "jppro") || Contains(name, "jpgothic") || Contains(name, "jp-") ||
               Contains(name, "jpn")) {
        // Japanese (PS4: SSTJpPro-*.otf). Malgun Gothic carries Latin + Hangul + common kanji;
        // Japanese faces come first so kana are covered.
        c = {"YuGothM.ttc", "meiryo.ttc", "msgothic.ttc", "malgun.ttf"};
    } else if (Contains(name, "dfhei") || Contains(name, "gb18030") || Contains(name, "dfgb") ||
               Contains(name, "chinese") || Contains(name, "dfhk")) {
        // Simplified/Traditional Chinese (PS4: DFHEI5-SONY.TTF)
        c = {"msyh.ttc", "simsun.ttc", "malgun.ttf"};
    } else if (Contains(name, "arabic")) {
        c = {w == Weight::Bold ? "arialbd.ttf" : "arial.ttf", "tahoma.ttf", "segoeui.ttf"};
    } else if (Contains(name, "thai")) {
        c = {w == Weight::Bold ? "LeelaUIb.ttf" : "LeelawUI.ttf", "tahoma.ttf", "segoeui.ttf"};
    } else if (Contains(name, "typewriter") || Contains(name, "mono")) {
        c = {w == Weight::Bold ? "consolab.ttf" : "consola.ttf", "cour.ttf", "segoeui.ttf"};
    } else {
        // Latin / default (PS4: SST-Roman.otf, SST-Light.otf, SSTVietnamese-*.otf, ...)
        if (italic) {
            c = {w == Weight::Bold ? "segoeuiz.ttf" : "segoeuii.ttf", "ariali.ttf"};
        } else {
            switch (w) {
            case Weight::Light:
                c = {"segoeuil.ttf", "segoeui.ttf"};
                break;
            case Weight::Medium:
                c = {"seguisb.ttf", "segoeui.ttf"};
                break;
            case Weight::Bold:
                c = {"segoeuib.ttf", "arialbd.ttf"};
                break;
            default:
                c = {"segoeui.ttf"};
                break;
            }
        }
    }
    // Last resorts: something that covers Latin and Hangul.
    c.push_back("arial.ttf");
    c.push_back("malgun.ttf");

    for (const auto candidate : c) {
        if (m_host->Exists(candidate) && !m_host->IsDirectory(candidate)) {
            return std::string{candidate};
        }
    }
    return std::nullopt;
}

bool FontFallbackBackend::Exists(std::string_view rel_path) {
    return Map(rel_path).has_value();
}

bool FontFallbackBackend::IsDirectory(std::string_view) {
    return false;
}

bool FontFallbackBackend::Stat(std::string_view rel_path, FileStat& out) {
    const auto mapped = Map(rel_path);
    return mapped && m_host->Stat(*mapped, out);
}

std::unique_ptr<IFile> FontFallbackBackend::Open(std::string_view rel_path,
                                                 Common::FS::FileAccessMode mode) {
    if (mode != Common::FS::FileAccessMode::Read) {
        return nullptr;
    }
    const auto mapped = Map(rel_path);
    if (!mapped) {
        return nullptr;
    }
    {
        static std::mutex mutex;
        static std::unordered_set<std::string> logged;
        std::scoped_lock lk{mutex};
        if (logged.emplace(rel_path).second) {
            LOG_WARNING(Kernel_Fs, "System font {} was not dumped, using host font {} instead",
                        rel_path, (m_dir / *mapped).string());
        }
    }
    return m_host->Open(*mapped, mode);
}

std::unique_ptr<IDirectory> FontFallbackBackend::OpenDir(std::string_view) {
    return nullptr;
}

std::filesystem::path FontFallbackBackend::RootPath() const {
    return m_dir;
}

std::optional<std::vector<u8>> FontFallbackBackend::ReadFile(std::string_view rel_path) const {
    const auto mapped = Map(rel_path);
    if (!mapped) {
        return std::nullopt;
    }
    return m_host->ReadFile(*mapped);
}

} // namespace Core::FileSys
