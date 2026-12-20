
cmake_minimum_required(VERSION 3.25)

project(Diver
    VERSION 0.1.0
    LANGUAGES CXX
)

# --------------------------------------------------
# C++ configuration
# --------------------------------------------------

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# --------------------------------------------------
# Output directories
# --------------------------------------------------

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY
    "${CMAKE_BINARY_DIR}/bin"
)

set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY
    "${CMAKE_BINARY_DIR}/lib"
)

set(CMAKE_LIBRARY_OUTPUT_DIRECTORY
    "${CMAKE_BINARY_DIR}/lib"
)

# --------------------------------------------------
# Build options
# --------------------------------------------------

option(DIVER_ENABLE_VALIDATION
    "Enable Vulkan validation in Debug builds"
    ON
)

# --------------------------------------------------
# Dependencies
# --------------------------------------------------

# Populate dependencies directly when supported, without generator-specific sub-builds.
if(POLICY CMP0168)
    cmake_policy(SET CMP0168 NEW)
endif()
include(FetchContent)

find_package(Vulkan 1.3 REQUIRED COMPONENTS glslc)

# SDL3

set(SDL_TEST_LIBRARY OFF CACHE BOOL "" FORCE)
set(SDL_TESTS OFF CACHE BOOL "" FORCE)
set(SDL_RENDER OFF CACHE BOOL "" FORCE)

FetchContent_Declare(
    SDL3
    GIT_REPOSITORY https://github.com/libsdl-org/SDL.git
    GIT_TAG release-3.4.20
    GIT_SHALLOW TRUE
)

FetchContent_MakeAvailable(SDL3)

# volk

FetchContent_Declare(
    volk
    GIT_REPOSITORY https://github.com/zeux/volk.git
    GIT_TAG 1.4.304
    GIT_SHALLOW TRUE
)

FetchContent_MakeAvailable(volk)

# Vulkan Memory Allocator

FetchContent_Declare(
    VMA
    GIT_REPOSITORY https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator.git
    GIT_TAG v3.3.0
    GIT_SHALLOW TRUE
    SOURCE_SUBDIR cmake/diver-no-cmakelists
)

FetchContent_MakeAvailable(VMA)

add_library(DiverVMA INTERFACE)

target_include_directories(DiverVMA
    SYSTEM INTERFACE
        "${vma_SOURCE_DIR}/include"
)

# Dear ImGui

FetchContent_Declare(
    imgui
    GIT_REPOSITORY https://github.com/ocornut/imgui.git
    GIT_TAG v1.92.5
    GIT_SHALLOW TRUE
)

FetchContent_MakeAvailable(imgui)

add_library(DiverImGui STATIC
    "${imgui_SOURCE_DIR}/imgui.cpp"
    "${imgui_SOURCE_DIR}/imgui_draw.cpp"
    "${imgui_SOURCE_DIR}/imgui_tables.cpp"
    "${imgui_SOURCE_DIR}/imgui_widgets.cpp"
    "${imgui_SOURCE_DIR}/backends/imgui_impl_sdl3.cpp"
    "${imgui_SOURCE_DIR}/backends/imgui_impl_vulkan.cpp"
)
target_include_directories(DiverImGui SYSTEM PUBLIC "${imgui_SOURCE_DIR}")
target_compile_definitions(DiverImGui PRIVATE IMGUI_IMPL_VULKAN_NO_PROTOTYPES)
target_link_libraries(DiverImGui PRIVATE SDL3::SDL3 Vulkan::Headers)

# --------------------------------------------------
# Shaders
# --------------------------------------------------

include(cmake/CompileShaders.cmake)

diver_compile_shaders(
    DIVER_SHADER_OUTPUTS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders"
)

add_custom_target(DiverShaders
    DEPENDS ${DIVER_SHADER_OUTPUTS}
)

# --------------------------------------------------
# Compiler warnings
# --------------------------------------------------

function(diver_set_warnings target)
    if(MSVC)
        target_compile_options(${target}
            PRIVATE
                /W4
                /permissive-
                /Zc:__cplusplus
        )
    else()
        target_compile_options(${target}
            PRIVATE
                -Wall
                -Wextra
                -Wpedantic
        )
    endif()
endfunction()

# --------------------------------------------------
# Engine
# --------------------------------------------------

add_library(DiverEngine STATIC
    src/engine/assets/cooked_model.cpp
    src/engine/assets/resources.cpp
    src/engine/scene/scene.cpp
    src/engine/engine.cpp
    src/engine/engine.hpp
    src/engine/math/mat4.hpp
    src/engine/audio/audio_mixer.cpp
    src/engine/platform/window.cpp
    src/engine/platform/window.hpp
    src/engine/render/renderer.hpp
    src/engine/render/vulkan/allocator.cpp
    src/engine/render/vulkan/context.cpp
    src/engine/render/vulkan/context.hpp
    src/engine/render/vulkan/pipeline.cpp
    src/engine/render/vulkan/pipeline.hpp
    src/engine/render/vulkan/renderer.cpp
    src/engine/render/vulkan/swapchain.cpp
    src/engine/render/vulkan/swapchain.hpp
)

add_dependencies(DiverEngine DiverShaders)

target_compile_features(DiverEngine
    PUBLIC cxx_std_20
)

target_include_directories(DiverEngine
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
    PRIVATE
        "${CMAKE_CURRENT_BINARY_DIR}/shaders/$<CONFIG>"
)

target_link_libraries(DiverEngine
    PRIVATE
        volk
        DiverVMA
        DiverImGui
        Vulkan::Headers
        SDL3::SDL3
)

target_compile_definitions(DiverEngine
    PRIVATE
        VK_NO_PROTOTYPES
        VMA_STATIC_VULKAN_FUNCTIONS=0
        VMA_DYNAMIC_VULKAN_FUNCTIONS=0

        $<$<AND:$<CONFIG:Debug>,$<BOOL:${DIVER_ENABLE_VALIDATION}>>:DIVER_ENABLE_VALIDATION=1>

        $<$<PLATFORM_ID:Windows>:WIN32_LEAN_AND_MEAN>
        $<$<PLATFORM_ID:Windows>:NOMINMAX>
        $<$<PLATFORM_ID:Windows>:UNICODE>
        $<$<PLATFORM_ID:Windows>:_UNICODE>
)

diver_set_warnings(DiverEngine)

add_executable(DiverCook
    src/tools/cook.cpp
    src/engine/assets/cooked_model.cpp
    src/engine/assets/resources.cpp
)
target_include_directories(DiverCook PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_include_directories(DiverCook SYSTEM PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/cgltf"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/stb"
)
diver_set_warnings(DiverCook)

# --------------------------------------------------
# Application
# --------------------------------------------------

add_executable(Diver
    src/main.cpp
    src/samples/cube_demo.cpp
    src/samples/light_controls.cpp
    src/samples/pump_station.cpp
    src/samples/station_audio.cpp
    src/samples/station_challenge.cpp
    src/samples/tunnel_rush.cpp
)

target_link_libraries(Diver
    PRIVATE
        DiverEngine
        DiverImGui
        SDL3::SDL3
)

diver_set_warnings(Diver)

set(DIVER_STATION_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/assets/source/pump_station.gltf")
set(DIVER_STATION_COOKED "${CMAKE_CURRENT_BINARY_DIR}/assets/$<CONFIG>/pump_station.diver")
file(GLOB DIVER_STATION_TEXTURES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/source/station-textures/*.png")
add_custom_command(
    OUTPUT "${DIVER_STATION_COOKED}" "${DIVER_STATION_COOKED}.manifest"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/assets/$<CONFIG>"
    COMMAND DiverCook "${DIVER_STATION_SOURCE}" "${DIVER_STATION_COOKED}" --max-dimension=4096 --budget-mib=512 --no-compression
    DEPENDS DiverCook "${DIVER_STATION_SOURCE}" "${CMAKE_CURRENT_SOURCE_DIR}/assets/source/pump_station.bin"
        ${DIVER_STATION_TEXTURES}
    COMMENT "Cooking the pumping station asset"
    VERBATIM
)
add_custom_target(DiverAssets
    COMMAND "${CMAKE_COMMAND}" -E make_directory "$<TARGET_FILE_DIR:Diver>/assets"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${DIVER_STATION_COOKED}"
        "$<TARGET_FILE_DIR:Diver>/assets/pump_station.diver"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${DIVER_STATION_COOKED}.manifest"
        "$<TARGET_FILE_DIR:Diver>/assets/pump_station.diver.manifest"
    DEPENDS "${DIVER_STATION_COOKED}" "${DIVER_STATION_COOKED}.manifest"
    VERBATIM
)
add_dependencies(Diver DiverAssets)

# --------------------------------------------------
# Windows SDL3 runtime
# --------------------------------------------------

if(WIN32 AND TARGET SDL3::SDL3-shared)
    add_custom_command(TARGET Diver POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "$<TARGET_FILE:SDL3::SDL3-shared>"
            "$<TARGET_FILE_DIR:Diver>"
        VERBATIM
    )
endif()
