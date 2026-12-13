#include "platform/Window.hpp"
#include "core/Log.hpp"

#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>

#include <string>

namespace slime {

Window::~Window() {
    shutdown();
}

bool Window::init(const WindowDesc& desc) {
    if (!SDL_Init(SDL_INIT_VIDEO)) {
        log::error("SDL_Init(SDL_INIT_VIDEO) failed: {}", SDL_GetError());
        return false;
    }
    m_sdlInit = true;

    SDL_WindowFlags flags = SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE;
    if (desc.hidden) {
        flags |= SDL_WINDOW_HIDDEN;
    }

    const std::string titleStr(desc.title);
    m_window = SDL_CreateWindow(
        titleStr.c_str(),
        static_cast<int>(desc.width),
        static_cast<int>(desc.height),
        flags
    );
    if (!m_window) {
        log::error("SDL_CreateWindow failed: {}", SDL_GetError());
        shutdown();
        return false;
    }

    int pxW = 0;
    int pxH = 0;
    if (SDL_GetWindowSizeInPixels(m_window, &pxW, &pxH)) {
        m_pixelWidth  = static_cast<u32>(pxW > 0 ? pxW : 0);
        m_pixelHeight = static_cast<u32>(pxH > 0 ? pxH : 0);
    }

    log::info("SDL3 Window created ({}x{} px)", m_pixelWidth, m_pixelHeight);
    return true;
}

void Window::shutdown() {
    if (m_window) {
        SDL_DestroyWindow(m_window);
        m_window = nullptr;
    }
    if (m_sdlInit) {
        SDL_Quit();
        m_sdlInit = false;
    }
}

void Window::setTitle(std::string_view title) {
    if (m_window) {
        const std::string s(title);
        SDL_SetWindowTitle(m_window, s.c_str());
    }
}

void Window::setRelativeMouseMode(bool enabled) {
    if (m_window && m_relativeMouse != enabled) {
        if (SDL_SetWindowRelativeMouseMode(m_window, enabled)) {
            m_relativeMouse = enabled;
        }
    }
}

void Window::pollEvents() {
    // Reset per-frame edge/delta inputs
    m_input.mouseDeltaX        = 0.0f;
    m_input.mouseDeltaY        = 0.0f;
    m_input.wheelDelta         = 0.0f;
    m_input.pressedLeftMouse   = false;
    m_input.pressedRightMouse  = false;
    m_input.pressedSpace       = false;
    m_input.pressedE           = false;
    m_input.pressedTab         = false;
    m_input.pressedResetCam    = false;
    m_input.pressedTogglePause = false;
    m_input.pressedScreenshot  = false;
    m_input.pressedF1          = false;
    m_input.pressedF2          = false;
    m_input.pressedF3          = false;
    m_input.pressedExpression  = -1;

    SDL_Event event{};
    while (SDL_PollEvent(&event)) {
        switch (event.type) {
            case SDL_EVENT_QUIT:
            case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
                m_shouldClose = true;
                break;

            case SDL_EVENT_WINDOW_RESIZED:
            case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED: {
                int pxW = 0;
                int pxH = 0;
                if (SDL_GetWindowSizeInPixels(m_window, &pxW, &pxH)) {
                    const u32 newW = static_cast<u32>(pxW > 0 ? pxW : 0);
                    const u32 newH = static_cast<u32>(pxH > 0 ? pxH : 0);
                    if (newW != m_pixelWidth || newH != m_pixelHeight) {
                        m_pixelWidth  = newW;
                        m_pixelHeight = newH;
                        m_resized     = true;
                    }
                }
                break;
            }

            case SDL_EVENT_MOUSE_BUTTON_DOWN:
                if (event.button.button == SDL_BUTTON_LEFT) {
                    if (!m_input.leftMouseDown) m_input.pressedLeftMouse = true;
                    m_input.leftMouseDown = true;
                }
                if (event.button.button == SDL_BUTTON_RIGHT) {
                    if (!m_input.rightMouseDown) m_input.pressedRightMouse = true;
                    m_input.rightMouseDown = true;
                }
                break;

            case SDL_EVENT_MOUSE_BUTTON_UP:
                if (event.button.button == SDL_BUTTON_LEFT)  m_input.leftMouseDown  = false;
                if (event.button.button == SDL_BUTTON_RIGHT) m_input.rightMouseDown = false;
                break;

            case SDL_EVENT_MOUSE_MOTION:
                m_input.mouseDeltaX += event.motion.xrel;
                m_input.mouseDeltaY += event.motion.yrel;
                break;

            case SDL_EVENT_MOUSE_WHEEL:
                m_input.wheelDelta += event.wheel.y;
                break;

            case SDL_EVENT_KEY_DOWN: {
                const bool isRepeat = event.key.repeat;
                switch (event.key.scancode) {
                    case SDL_SCANCODE_ESCAPE: m_shouldClose = true; break;
                    case SDL_SCANCODE_W:      m_input.keyW = true; break;
                    case SDL_SCANCODE_A:      m_input.keyA = true; break;
                    case SDL_SCANCODE_S:      m_input.keyS = true; break;
                    case SDL_SCANCODE_D:      m_input.keyD = true; break;
                    case SDL_SCANCODE_Q:      m_input.keyQ = true; break;
                    case SDL_SCANCODE_E:
                        m_input.keyE = true;
                        if (!isRepeat) m_input.pressedE = true;
                        break;
                    case SDL_SCANCODE_LSHIFT:
                    case SDL_SCANCODE_RSHIFT: m_input.keyShift = true; break;
                    case SDL_SCANCODE_SPACE:
                        m_input.keySpace = true;
                        if (!isRepeat) {
                            m_input.pressedSpace       = true;
                            m_input.pressedTogglePause = true;
                        }
                        break;
                    case SDL_SCANCODE_TAB:    if (!isRepeat) m_input.pressedTab = true; break;
                    case SDL_SCANCODE_R:      if (!isRepeat) m_input.pressedResetCam = true; break;
                    case SDL_SCANCODE_F1:     if (!isRepeat) m_input.pressedF1 = true; break;
                    case SDL_SCANCODE_F2:     if (!isRepeat) m_input.pressedF2 = true; break;
                    case SDL_SCANCODE_F3:     if (!isRepeat) m_input.pressedF3 = true; break;
                    case SDL_SCANCODE_F12:    if (!isRepeat) m_input.pressedScreenshot = true; break;
                    case SDL_SCANCODE_1:      if (!isRepeat) m_input.pressedExpression = 0; break;
                    case SDL_SCANCODE_2:      if (!isRepeat) m_input.pressedExpression = 1; break;
                    case SDL_SCANCODE_3:      if (!isRepeat) m_input.pressedExpression = 2; break;
                    case SDL_SCANCODE_4:      if (!isRepeat) m_input.pressedExpression = 3; break;
                    default: break;
                }
                break;
            }

            case SDL_EVENT_KEY_UP:
                switch (event.key.scancode) {
                    case SDL_SCANCODE_W:      m_input.keyW = false; break;
                    case SDL_SCANCODE_A:      m_input.keyA = false; break;
                    case SDL_SCANCODE_S:      m_input.keyS = false; break;
                    case SDL_SCANCODE_D:      m_input.keyD = false; break;
                    case SDL_SCANCODE_Q:      m_input.keyQ = false; break;
                    case SDL_SCANCODE_E:      m_input.keyE = false; break;
                    case SDL_SCANCODE_LSHIFT:
                    case SDL_SCANCODE_RSHIFT: m_input.keyShift = false; break;
                    case SDL_SCANCODE_SPACE:  m_input.keySpace = false; break;
                    default: break;
                }
                break;

            default:
                break;
        }
    }
}

bool Window::consumeResizedFlag() noexcept {
    const bool wasResized = m_resized;
    m_resized = false;
    return wasResized;
}

std::vector<const char*> Window::requiredVulkanInstanceExtensions() const {
    Uint32 count = 0;
    const char* const* exts = SDL_Vulkan_GetInstanceExtensions(&count);
    if (!exts || count == 0) {
        log::error("SDL_Vulkan_GetInstanceExtensions failed: {}", SDL_GetError());
        return {};
    }
    return std::vector<const char*>(exts, exts + count);
}

bool Window::createVulkanSurface(VkInstance instance, VkSurfaceKHR& outSurface) const {
    if (!m_window) {
        log::error("Cannot create Vulkan surface: SDL window is null");
        return false;
    }
    if (!SDL_Vulkan_CreateSurface(m_window, instance, nullptr, &outSurface)) {
        log::error("SDL_Vulkan_CreateSurface failed: {}", SDL_GetError());
        return false;
    }
    return true;
}

} // namespace slime
