#pragma once

#include <cstdio>
#include <format>
#include <string_view>

namespace slime::log {

enum class Level {
    Info,
    Warn,
    Error,
    Vulkan,
};

inline const char* levelTag(Level level) noexcept {
    switch (level) {
        case Level::Info:   return "[INFO]  ";
        case Level::Warn:   return "[WARN]  ";
        case Level::Error:  return "[ERROR] ";
        case Level::Vulkan: return "[VULKAN]";
    }
    return "[LOG]   ";
}

template <typename... Args>
inline void write(Level level, std::format_string<Args...> fmt, Args&&... args) {
    const auto msg = std::format(fmt, std::forward<Args>(args)...);
    std::FILE* stream = (level == Level::Error) ? stderr : stdout;
    std::fprintf(stream, "%s %s\n", levelTag(level), msg.c_str());
    std::fflush(stream);
}

template <typename... Args>
inline void info(std::format_string<Args...> fmt, Args&&... args) {
    write(Level::Info, fmt, std::forward<Args>(args)...);
}

template <typename... Args>
inline void warn(std::format_string<Args...> fmt, Args&&... args) {
    write(Level::Warn, fmt, std::forward<Args>(args)...);
}

template <typename... Args>
inline void error(std::format_string<Args...> fmt, Args&&... args) {
    write(Level::Error, fmt, std::forward<Args>(args)...);
}

template <typename... Args>
inline void vulkan(std::format_string<Args...> fmt, Args&&... args) {
    write(Level::Vulkan, fmt, std::forward<Args>(args)...);
}

} // namespace slime::log
