#pragma once

#include "core/Types.hpp"

#include <string_view>
#include <vector>

#include <vulkan/vulkan.h>

struct SDL_Window;

namespace slime {

struct WindowDesc {
    std::string_view title  = "SlimeEngine — Phase 2 (El Reto del Slime Perfecto)";
    u32              width  = 1280;
    u32              height = 720;
    bool             hidden = false;
};

struct FrameInput {
    f32  mouseDeltaX        = 0.0f;
    f32  mouseDeltaY        = 0.0f;
    f32  wheelDelta         = 0.0f;
    bool leftMouseDown      = false;
    bool rightMouseDown     = false;
    bool pressedLeftMouse   = false;
    bool pressedRightMouse  = false;
    bool keyW               = false;
    bool keyA               = false;
    bool keyS               = false;
    bool keyD               = false;
    bool keyQ               = false;
    bool keyE               = false;
    bool keyShift           = false;
    bool keySpace           = false;
    bool pressedSpace       = false;
    bool pressedE           = false;
    bool pressedTab         = false;
    bool pressedResetCam    = false; // R
    bool pressedTogglePause = false; // Space (used by Phase 2 viewer)
    bool pressedScreenshot  = false; // F12
    bool pressedF1          = false; // +500 slimes
    bool pressedF2          = false; // 5000 slimes stress
    bool pressedF3          = false; // reset slimes
    i32  pressedExpression  = -1;    // 0..3 ('1'..'4')
};

class Window {
public:
    Window() = default;
    ~Window();

    Window(const Window&)            = delete;
    Window& operator=(const Window&) = delete;

    [[nodiscard]] bool init(const WindowDesc& desc);
    void shutdown();

    void pollEvents();
    void setTitle(std::string_view title);
    void setRelativeMouseMode(bool enabled);
    [[nodiscard]] bool isRelativeMouseMode() const noexcept { return m_relativeMouse; }

    [[nodiscard]] bool shouldClose() const noexcept { return m_shouldClose; }
    [[nodiscard]] bool consumeResizedFlag() noexcept;
    [[nodiscard]] bool isMinimized() const noexcept { return m_pixelWidth == 0 || m_pixelHeight == 0; }

    [[nodiscard]] u32 pixelWidth() const noexcept { return m_pixelWidth; }
    [[nodiscard]] u32 pixelHeight() const noexcept { return m_pixelHeight; }

    [[nodiscard]] const FrameInput& input() const noexcept { return m_input; }

    [[nodiscard]] std::vector<const char*> requiredVulkanInstanceExtensions() const;
    [[nodiscard]] bool createVulkanSurface(VkInstance instance, VkSurfaceKHR& outSurface) const;

private:
    SDL_Window* m_window       = nullptr;
    bool        m_sdlInit      = false;
    bool        m_shouldClose  = false;
    bool        m_resized      = false;
    u32         m_pixelWidth   = 0;
    u32         m_pixelHeight  = 0;
    bool        m_relativeMouse = false;
    FrameInput  m_input{};
};

} // namespace slime
