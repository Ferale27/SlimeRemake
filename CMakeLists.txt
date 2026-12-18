cmake_minimum_required(VERSION 3.28)
project(SlimeEngine VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(SLIME_ENABLE_VALIDATION "Enable Vulkan Validation Layers in Debug builds" ON)

# ==============================================================================
# Dependencies (Vulkan SDK + vcpkg)
# ==============================================================================
find_package(Vulkan REQUIRED)
find_package(SDL3 CONFIG REQUIRED)
find_package(VulkanMemoryAllocator CONFIG REQUIRED)
find_package(glm CONFIG REQUIRED)
find_package(Jolt CONFIG REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)
find_path(MINIAUDIO_INCLUDE_DIRS "miniaudio.h" REQUIRED)
find_path(STB_INCLUDE_DIRS "stb_image.h" REQUIRED)

find_program(DXC_EXECUTABLE
    NAMES dxc dxc.exe
    HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin"
    REQUIRED
)
message(STATUS "SlimeEngine: Found DXC -> ${DXC_EXECUTABLE}")
message(STATUS "SlimeEngine: Found Vulkan -> ${Vulkan_INCLUDE_DIRS}")

# ==============================================================================
# HLSL -> SPIR-V Shader Pipeline (dxc, Vulkan 1.3 / SPIR-V 1.6)
# ==============================================================================
file(GLOB_RECURSE SLIME_SHADER_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/engine/shaders/*.hlsl"
)

set(SLIME_SHADER_OUTPUTS "")
set(SLIME_SHADER_OUT_DIR "${CMAKE_BINARY_DIR}/shaders")
file(MAKE_DIRECTORY "${SLIME_SHADER_OUT_DIR}")

file(GLOB_RECURSE SLIME_SHADER_HEADERS CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/engine/shaders/*.hlsli"
)

foreach(SHADER_SRC ${SLIME_SHADER_SOURCES})
    get_filename_component(SHADER_NAME "${SHADER_SRC}" NAME)
    set(SHADER_OUT "${SLIME_SHADER_OUT_DIR}/${SHADER_NAME}.spv")

    if(SHADER_NAME MATCHES "\\.vert\\.hlsl$")
        set(SHADER_PROFILE "vs_6_6")
        set(SHADER_ENTRY "VSMain")
    elseif(SHADER_NAME MATCHES "\\.frag\\.hlsl$")
        set(SHADER_PROFILE "ps_6_6")
        set(SHADER_ENTRY "PSMain")
    elseif(SHADER_NAME MATCHES "\\.comp\\.hlsl$")
        set(SHADER_PROFILE "cs_6_6")
        set(SHADER_ENTRY "CSMain")
    else()
        message(FATAL_ERROR "Unsupported HLSL shader suffix for '${SHADER_NAME}'. Expected .vert.hlsl, .frag.hlsl, or .comp.hlsl")
    endif()

    add_custom_command(
        OUTPUT "${SHADER_OUT}"
        COMMAND "${DXC_EXECUTABLE}"
            -spirv
            -fspv-target-env=vulkan1.3
            -I "${CMAKE_CURRENT_SOURCE_DIR}/engine/shaders"
            -T ${SHADER_PROFILE}
            -E ${SHADER_ENTRY}
            -HV 2021
            -WX
            "$<$<CONFIG:Debug>:-Zi>"
            "$<$<CONFIG:Debug>:-Od>"
            "$<$<NOT:$<CONFIG:Debug>>:-O3>"
            -Fo "${SHADER_OUT}"
            "${SHADER_SRC}"
        DEPENDS "${SHADER_SRC}" ${SLIME_SHADER_HEADERS}
        COMMENT "Compiling HLSL (${SHADER_PROFILE}) -> ${SHADER_NAME}.spv"
        VERBATIM
    )
    list(APPEND SLIME_SHADER_OUTPUTS "${SHADER_OUT}")
endforeach()

# Dedicated Alpha-Cutout variant of ranch_world.frag.hlsl (clip() before CSM shadow)
set(RANCH_CUTOUT_SRC "${CMAKE_CURRENT_SOURCE_DIR}/engine/shaders/ranch_world.frag.hlsl")
set(RANCH_CUTOUT_OUT "${SLIME_SHADER_OUT_DIR}/ranch_world_cutout.frag.hlsl.spv")
add_custom_command(
    OUTPUT "${RANCH_CUTOUT_OUT}"
    COMMAND "${DXC_EXECUTABLE}"
        -spirv
        -fspv-target-env=vulkan1.3
        -I "${CMAKE_CURRENT_SOURCE_DIR}/engine/shaders"
        -T ps_6_6
        -E PSMain
        -HV 2021
        -DRANCH_CUTOUT=1
        -WX
        "$<$<CONFIG:Debug>:-Zi>"
        "$<$<CONFIG:Debug>:-Od>"
        "$<$<NOT:$<CONFIG:Debug>>:-O3>"
        -Fo "${RANCH_CUTOUT_OUT}"
        "${RANCH_CUTOUT_SRC}"
    DEPENDS "${RANCH_CUTOUT_SRC}" ${SLIME_SHADER_HEADERS}
    COMMENT "Compiling HLSL (ps_6_6 -DRANCH_CUTOUT=1) -> ranch_world_cutout.frag.hlsl.spv"
    VERBATIM
)
list(APPEND SLIME_SHADER_OUTPUTS "${RANCH_CUTOUT_OUT}")

add_custom_target(SlimeShaders ALL DEPENDS ${SLIME_SHADER_OUTPUTS})

# ==============================================================================
# SlimeEngine Executable
# ==============================================================================
set(SLIME_ENGINE_SOURCES
    engine/main.cpp
    engine/platform/Window.cpp
    engine/rhi/VulkanContext.cpp
    engine/rhi/Swapchain.cpp
    engine/rhi/Buffer.cpp
    engine/rhi/Texture.cpp
    engine/rhi/BindlessHeap.cpp
    engine/rhi/Pipeline.cpp
    engine/rhi/PostProcess.cpp
    engine/assets/MeshLoader.cpp
    engine/assets/MaterialLoader.cpp
    engine/world/RanchWorld.cpp
    engine/physics/PhysicsWorld.cpp
    engine/gameplay/PlayerController.cpp
    engine/gameplay/VacpackViewmodel.cpp
    engine/audio/AudioEngine.cpp
    engine/ui/HudOverlay.cpp
    engine/sim/SlimeSolver.cpp
    engine/scene/ShowcaseScene.cpp
    engine/scene/RanchScene.cpp
)

set(SLIME_ENGINE_HEADERS
    engine/core/Types.hpp
    engine/core/Log.hpp
    engine/core/Arena.hpp
    engine/platform/Window.hpp
    engine/rhi/VulkanContext.hpp
    engine/rhi/Swapchain.hpp
    engine/rhi/Buffer.hpp
    engine/rhi/Texture.hpp
    engine/rhi/BindlessHeap.hpp
    engine/rhi/Pipeline.hpp
    engine/rhi/PostProcess.hpp
    engine/assets/MeshLoader.hpp
    engine/assets/MaterialLoader.hpp
    engine/world/RanchWorld.hpp
    engine/physics/PhysicsWorld.hpp
    engine/gameplay/PlayerController.hpp
    engine/gameplay/PhysicsParityTest.hpp
    engine/gameplay/VacpackViewmodel.hpp
    engine/audio/AudioEngine.hpp
    engine/ui/HudOverlay.hpp
    engine/sim/SlimeECS.hpp
    engine/scene/SceneTypes.hpp
    engine/scene/ShowcaseScene.hpp
    engine/scene/RanchScene.hpp
)

add_executable(SlimeEngine
    ${SLIME_ENGINE_SOURCES}
    ${SLIME_ENGINE_HEADERS}
)

add_dependencies(SlimeEngine SlimeShaders)

target_include_directories(SlimeEngine PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/engine"
    "${MINIAUDIO_INCLUDE_DIRS}"
    "${STB_INCLUDE_DIRS}"
)

target_link_libraries(SlimeEngine PRIVATE
    Vulkan::Vulkan
    SDL3::SDL3
    GPUOpen::VulkanMemoryAllocator
    glm::glm
    Jolt::Jolt
    nlohmann_json::nlohmann_json
)

target_compile_definitions(SlimeEngine PRIVATE
    GLM_FORCE_RADIANS
    GLM_FORCE_DEPTH_ZERO_TO_ONE
    # Right-Handed is GLM's default (never define GLM_FORCE_LEFT_HANDED; GLM checks #ifdef)
    $<$<AND:$<BOOL:${SLIME_ENABLE_VALIDATION}>,$<CONFIG:Debug>>:SLIME_VALIDATION_DEFAULT=1>
    $<$<NOT:$<AND:$<BOOL:${SLIME_ENABLE_VALIDATION}>,$<CONFIG:Debug>>>:SLIME_VALIDATION_DEFAULT=0>
)

if(WIN32)
    target_compile_definitions(SlimeEngine PRIVATE
        NOMINMAX
        WIN32_LEAN_AND_MEAN
        VK_USE_PLATFORM_WIN32_KHR
    )
endif()

if(MSVC)
    target_compile_options(SlimeEngine PRIVATE
        /W4
        /permissive-
        /Zc:__cplusplus
        /utf-8
        /arch:AVX2
        $<$<CONFIG:Release>:/Oi>
        $<$<CONFIG:Release>:/Ot>
        $<$<CONFIG:Release>:/GL>
    )
    target_link_options(SlimeEngine PRIVATE
        $<$<CONFIG:Release>:/LTCG>
    )
else()
    target_compile_options(SlimeEngine PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()
