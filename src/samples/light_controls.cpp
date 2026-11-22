#include "samples/light_controls.hpp"
#include "engine/engine.hpp"

#include <imgui.h>

#include <algorithm>
#include <string>

namespace diver::samples {
namespace {

constexpr const char* lightNames[]{"Port work light", "Starboard work light",
                                   "Warning beacon", "Flashlight", "Ceiling lights"};
static_assert(std::size(lightNames) == localLightCount + 1);
constexpr ImVec4 accent{0.14f, 0.74f, 0.65f, 1.0f};

std::string resolutionLabel(Resolution resolution) {
    return std::to_string(resolution.width) + " x " + std::to_string(resolution.height);
}

void drawDisplayControls(FrameControls& controls) {
    constexpr const char* modeNames[]{"Windowed", "Borderless fullscreen", "Exclusive fullscreen"};
    const auto current = controls.display;
    int mode = static_cast<int>(current.mode);
    ImGui::TextUnformatted("Display mode");
    ImGui::SetNextItemWidth(-1.0f);
    if (ImGui::BeginCombo("##windowMode", modeNames[mode])) {
        for (int index = 0; index < IM_ARRAYSIZE(modeNames); ++index) {
            const auto option = static_cast<WindowMode>(index);
            const bool exclusive = option == WindowMode::ExclusiveFullscreen;
            if (ImGui::Selectable(modeNames[index], index == mode,
                                  exclusive && controls.displayOptions.exclusive.empty()
                                      ? ImGuiSelectableFlags_Disabled : ImGuiSelectableFlags_None) &&
                index != mode) {
                controls.requestedDisplay = DisplaySettings{
                    option, exclusive ? controls.displayOptions.exclusive.back() : Resolution{}};
            }
        }
        ImGui::EndCombo();
    }

    const bool borderless = current.mode == WindowMode::BorderlessFullscreen;
    const auto& resolutions = current.mode == WindowMode::ExclusiveFullscreen
        ? controls.displayOptions.exclusive : controls.displayOptions.windowed;
    ImGui::TextUnformatted("Resolution");
    ImGui::BeginDisabled(borderless || resolutions.empty());
    ImGui::SetNextItemWidth(-1.0f);
    const auto preview = resolutionLabel(current.resolution);
    if (ImGui::BeginCombo("##resolution", preview.c_str())) {
        for (const auto resolution : resolutions) {
            const bool selected = resolution == current.resolution;
            if (ImGui::Selectable(resolutionLabel(resolution).c_str(), selected) && !selected) {
                controls.requestedDisplay = DisplaySettings{current.mode, resolution};
            }
            if (selected) {
                ImGui::SetItemDefaultFocus();
            }
        }
        ImGui::EndCombo();
    }
    ImGui::EndDisabled();
    if (borderless) {
        ImGui::TextDisabled("Uses the desktop resolution");
    }
    if (!controls.displayError.empty()) {
        ImGui::TextWrapped("Display change failed: %s", controls.displayError.c_str());
    }
}

void styleOverlay() {
    auto& style = ImGui::GetStyle();
    style.FontSizeBase = 17.0f;
    style.WindowPadding = {14.0f, 12.0f};
    style.FramePadding = {8.0f, 5.0f};
    style.ItemSpacing = {9.0f, 8.0f};
    style.WindowRounding = 10.0f;
    style.FrameRounding = 5.0f;
    style.PopupRounding = 7.0f;
    auto& colors = style.Colors;
    colors[ImGuiCol_Text] = {0.83f, 0.90f, 0.92f, 1.0f};
    colors[ImGuiCol_TextDisabled] = {0.38f, 0.48f, 0.51f, 1.0f};
    colors[ImGuiCol_WindowBg] = {0.009f, 0.016f, 0.023f, 0.97f};
    colors[ImGuiCol_PopupBg] = colors[ImGuiCol_WindowBg];
    colors[ImGuiCol_Border] = {0.057f, 0.10f, 0.12f, 1.0f};
    colors[ImGuiCol_Separator] = colors[ImGuiCol_Border];
    colors[ImGuiCol_FrameBg] = {0.022f, 0.041f, 0.053f, 1.0f};
    colors[ImGuiCol_Button] = colors[ImGuiCol_FrameBg];
    colors[ImGuiCol_FrameBgHovered] = {0.042f, 0.10f, 0.12f, 1.0f};
    colors[ImGuiCol_ButtonHovered] = colors[ImGuiCol_FrameBgHovered];
    colors[ImGuiCol_HeaderHovered] = colors[ImGuiCol_FrameBgHovered];
    colors[ImGuiCol_FrameBgActive] = {0.075f, 0.22f, 0.23f, 1.0f};
    colors[ImGuiCol_ButtonActive] = colors[ImGuiCol_FrameBgActive];
    colors[ImGuiCol_Header] = colors[ImGuiCol_FrameBgActive];
    colors[ImGuiCol_HeaderActive] = colors[ImGuiCol_FrameBgActive];
    colors[ImGuiCol_CheckMark] = accent;
    colors[ImGuiCol_NavCursor] = accent;
}

bool drawLightColor(std::array<float, 3>& color) {
    ImGui::PushStyleVar(ImGuiStyleVar_ButtonTextAlign, {0.0f, 0.5f});
    if (ImGui::Button("Edit color##lightColor", {-1.0f, 0.0f})) {
        ImGui::OpenPopup("Light color");
    }
    ImGui::PopStyleVar();

    const auto topLeft = ImGui::GetItemRectMin();
    const auto bottomRight = ImGui::GetItemRectMax();
    const float swatchWidth = std::min(48.0f, (bottomRight.x - topLeft.x) * 0.25f);
    if (swatchWidth > 0.0f) {
        ImGui::GetWindowDrawList()->AddRectFilled(
            {bottomRight.x - swatchWidth, topLeft.y}, bottomRight,
            ImGui::GetColorU32({color[0], color[1], color[2], 1.0f}),
            ImGui::GetStyle().FrameRounding, ImDrawFlags_RoundCornersRight);
    }

    bool changed = false;
    ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 1.0f);
    if (ImGui::BeginPopup("Light color")) {
        constexpr ImGuiColorEditFlags pickerFlags = ImGuiColorEditFlags_PickerHueBar |
            ImGuiColorEditFlags_NoInputs | ImGuiColorEditFlags_NoSidePreview |
            ImGuiColorEditFlags_NoOptions | ImGuiColorEditFlags_NoSmallPreview;
        const float width = std::min(220.0f, ImGui::GetMainViewport()->WorkSize.x * 0.75f);
        ImGui::SetNextItemWidth(width);
        changed |= ImGui::ColorPicker3("##picker", color.data(), pickerFlags);

        ImGui::SetNextItemWidth(width);
        changed |= ImGui::ColorEdit3("##hex", color.data(), ImGuiColorEditFlags_DisplayHex |
            ImGuiColorEditFlags_NoOptions | ImGuiColorEditFlags_NoSmallPreview);

        constexpr struct {
            const char* name;
            std::array<float, 3> color;
        } presets[]{
            {"Station teal", {0.14f, 0.74f, 0.65f}},
            {"Work light blue", {0.54f, 0.81f, 1.0f}},
            {"Safety amber", {1.0f, 0.60f, 0.23f}},
            {"Beacon red", {1.0f, 0.16f, 0.075f}},
            {"Inspection white", {0.90f, 0.96f, 1.0f}},
        };
        const float spacing = ImGui::GetStyle().ItemSpacing.x;
        const float count = static_cast<float>(std::size(presets));
        const float presetWidth = std::max(1.0f, (width - (count - 1.0f) * spacing) / count);
        for (const auto& preset : presets) {
            if (&preset != presets) {
                ImGui::SameLine();
            }
            const auto [r, g, b] = preset.color;
            if (ImGui::ColorButton(preset.name, {r, g, b, 1.0f},
                                   ImGuiColorEditFlags_NoTooltip, {presetWidth, 22.0f})) {
                color = preset.color;
                changed = true;
            }
            ImGui::SetItemTooltip("%s", preset.name);
        }
        ImGui::EndPopup();
    }
    ImGui::PopStyleVar();
    return changed;
}

}

bool LightControls::draw(const Scene& scene, float fps, bool panelOpen, bool mouseCaptured,
                         FrameControls& controls, const Engine& engine, bool offerCinematic) {
    if (!styleReady_) {
        styleOverlay();
        styleReady_ = true;
    }

    const auto& viewport = *ImGui::GetMainViewport();
    constexpr float margin = 14.0f;
    constexpr ImGuiWindowFlags fixed = ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoMove |
        ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoSavedSettings;
    const float width = std::min(360.0f, viewport.WorkSize.x - 2.0f * margin);
    const float height = viewport.WorkSize.y - 2.0f * margin;
    if (width < 1.0f || height < 1.0f) {
        return false;
    }
    bool playCinematic = false;
    ImGui::SetNextWindowPos({viewport.WorkPos.x + margin, viewport.WorkPos.y + margin});
    ImGui::SetNextWindowSizeConstraints({panelOpen ? width : 0.0f, 0.0f}, {width, height});
    const auto inputFlags = panelOpen && !mouseCaptured ? ImGuiWindowFlags_None : ImGuiWindowFlags_NoInputs;
    if (ImGui::Begin("Station menu", nullptr, fixed | ImGuiWindowFlags_AlwaysAutoResize | inputFlags)) {
        if (fps > 0.0f) {
            ImGui::TextColored(accent, "%.0f FPS", fps);
        } else {
            ImGui::TextColored(accent, "-- FPS");
        }
        ImGui::SameLine();
        ImGui::TextDisabled(panelOpen ? "F1  Close menu" : "F1  Menu");
        if (panelOpen && mouseCaptured) {
            ImGui::TextDisabled("Esc  Use menu cursor");
        }
        if (panelOpen && offerCinematic) {
            playCinematic = ImGui::Button("Play room cinematic", {-1.0f, 0.0f});
            ImGui::SetItemTooltip("Start or skip with %s.", engine.bindingName(InputAction::Cinematic).c_str());
        }
        if (panelOpen && ImGui::BeginTabBar("Station settings")) {
            if (ImGui::BeginTabItem("Lighting")) {
                constexpr const char* views[]{"Shaded", "Normals", "Roughness", "Camera depth", "Shadow visibility",
                                              "Ambient occlusion"};
                ImGui::TextUnformatted("Render view");
                ImGui::SetNextItemWidth(-1.0f);
                ImGui::Combo("##renderView", &renderView_, views, IM_ARRAYSIZE(views));
                ImGui::Separator();
                drawLighting(scene);
                ImGui::EndTabItem();
            }
            if (ImGui::BeginTabItem("Controls")) {
                ImGui::TextUnformatted("FPS cap");
                constexpr int unlimited = 241;
                int capSlider = controls.frameRateCap == 0 ? unlimited : controls.frameRateCap;
                ImGui::SetNextItemWidth(-1.0f);
                if (ImGui::SliderInt("##fpsCap", &capSlider, 30, unlimited,
                                     capSlider == unlimited ? "Unlimited" : "%d FPS",
                                     ImGuiSliderFlags_NoInput)) {
                    controls.frameRateCap = capSlider == unlimited ? 0 : capSlider;
                }
                ImGui::SetItemTooltip("Limit rendering from 30 to 240 FPS, or choose Unlimited.");

                ImGui::TextUnformatted("Mouse sensitivity");
                ImGui::SetNextItemWidth(-1.0f);
                ImGui::SliderFloat("##mouseSensitivity", &controls.mouseSensitivity,
                                   0.1f, 5.0f, "%.2fx", ImGuiSliderFlags_AlwaysClamp);

                drawDisplayControls(controls);
                ImGui::Separator();
                ImGui::TextWrapped("Move  %s, %s, %s, %s", engine.bindingName(InputAction::Forward).c_str(),
                                   engine.bindingName(InputAction::Left).c_str(),
                                   engine.bindingName(InputAction::Back).c_str(),
                                   engine.bindingName(InputAction::Right).c_str());
                ImGui::TextUnformatted("Click scene     Capture mouse");
                ImGui::TextUnformatted("Esc             Release mouse");
                ImGui::Text("%s  Jump on deck", engine.bindingName(InputAction::Jump).c_str());
                ImGui::Text("%s  Console power", engine.bindingName(InputAction::Interact).c_str());
                ImGui::Text("%s  Flashlight", engine.bindingName(InputAction::Flashlight).c_str());
                ImGui::Text("%s  Restart", engine.bindingName(InputAction::Restart).c_str());
                if (offerCinematic) {
                    ImGui::Text("%s  Room cinematic", engine.bindingName(InputAction::Cinematic).c_str());
                }
                ImGui::EndTabItem();
            }
            if (ImGui::BeginTabItem("Performance")) {
                ImGui::TextWrapped("%s", engine.deviceName().c_str());
                if (const auto& frame = controls.lastFrame) {
                    ImGui::Text("%d x %d drawable", frame->drawable.width, frame->drawable.height);
                    ImGui::Text("CPU %.2f ms", frame->cpuMs);
                    if (frame->gpuMs) ImGui::Text("GPU %.2f ms", *frame->gpuMs);
                    if (frame->shadowGpuMs) ImGui::Text("Shadow GPU %.2f ms", *frame->shadowGpuMs);
                    ImGui::TextWrapped("%zu forward and %zu shadow draws", frame->draws, frame->shadowDraws);
                    ImGui::TextWrapped("%zu objects, %zu parts, %zu materials",
                                       frame->visibleObjects, frame->visibleParts, frame->visibleMaterials);
                    ImGui::Text("%.2f MiB resident textures", static_cast<double>(frame->textureBytes) / 1048576);
                }
                ImGui::Separator();
                const auto uploads = engine.uploadStats();
                ImGui::Text("Scene load %.1f ms", sceneLoadMs_);
                ImGui::Text("First frame %.1f ms from startup", firstFrameMs_);
                ImGui::TextWrapped("%.2f MiB uploaded in %zu submissions",
                                   static_cast<double>(uploads.bytes) / 1048576, uploads.submissions);
                ImGui::Text("Upload %.1f ms, materials %.1f ms", uploads.transferMs, uploads.materialMs);
                ImGui::EndTabItem();
            }
            ImGui::EndTabBar();
        }
    }
    ImGui::End();
    return playCinematic;
}

void LightControls::drawLighting(const Scene& scene) {
    ImGui::SetNextItemWidth(-1.0f);
    ImGui::Combo("##light", &selected_, lightNames, IM_ARRAYSIZE(lightNames));
    ImGui::PushID(selected_);
    const auto index = static_cast<std::size_t>(selected_);
    auto& settings = settings_[index];
    ImGui::TextUnformatted("Power");
    ImGui::SameLine();
    if (ImGui::RadioButton("Auto", settings.power == Power::Automatic)) {
        settings.power = Power::Automatic;
    }
    ImGui::SetItemTooltip("Follow the station or flashlight controls");
    ImGui::SameLine();
    if (ImGui::RadioButton("On", settings.power == Power::On)) {
        settings.power = Power::On;
    }
    ImGui::SameLine();
    if (ImGui::RadioButton("Off", settings.power == Power::Off)) {
        settings.power = Power::Off;
    }

    ImGui::TextUnformatted("Intensity");
    float intensityPercent = settings.intensityScale * 100.0f;
    ImGui::SetNextItemWidth(-1.0f);
    if (ImGui::SliderFloat("##intensity", &intensityPercent, 0.0f, 200.0f, "%.0f%%",
                           ImGuiSliderFlags_AlwaysClamp)) {
        settings.intensityScale = intensityPercent / 100.0f;
    }
    ImGui::SetItemTooltip("100%% uses the default intensity. Auto still follows station power and pulsing.");

    ImGui::TextUnformatted("Color");
    auto color = settings.color.value_or(index == localLightCount ? scene.light.color
                                                                  : scene.localLights[index].color);
    if (drawLightColor(color)) {
        settings.color = color;
    }

    ImGui::Separator();
    if (ImGui::Button("Reset this light")) {
        settings = {};
    }
    ImGui::PopID();
}

void LightControls::apply(Scene& scene, const std::array<float, localLightCount>& fullPower,
                          float overheadFullPower, float overheadOutput) const {
    scene.atmosphere.view = static_cast<RenderView>(renderView_);
    for (std::size_t index = 0; index < localLightCount; ++index) {
        auto& light = scene.localLights[index];
        const auto& settings = settings_[index];
        light.color = settings.color.value_or(light.color);
        if (settings.power != Power::Automatic) {
            light.intensity = settings.power == Power::On ? fullPower[index] : 0.0f;
        }
        light.intensity *= settings.intensityScale;
    }

    auto& light = scene.light;
    const auto& settings = settings_.back();
    light.color = settings.color.value_or(light.color);
    if (settings.power == Power::Automatic) {
        light.intensity *= overheadOutput;
    } else {
        light.intensity = settings.power == Power::On ? overheadFullPower : 0.0f;
    }
    light.intensity *= settings.intensityScale;
}

}
