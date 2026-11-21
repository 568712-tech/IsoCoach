#include "samples/light_controls.hpp"

#include <imgui.h>

#include <algorithm>

namespace diver::samples {
namespace {

constexpr const char* lightNames[]{"Port work light", "Starboard work light",
                                   "Warning beacon", "Flashlight", "Overhead light"};
static_assert(std::size(lightNames) == localLightCount + 1);
constexpr ImVec4 accent{0.14f, 0.74f, 0.65f, 1.0f};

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

}

void LightControls::draw(const Scene& scene, float fps, bool panelOpen, bool mouseCaptured) {
    if (!styleReady_) {
        styleOverlay();
        styleReady_ = true;
    }

    const auto& viewport = *ImGui::GetMainViewport();
    constexpr float margin = 14.0f;
    constexpr ImGuiWindowFlags fixed = ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoMove |
        ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoSavedSettings;
    const float width = std::min(320.0f, viewport.WorkSize.x - 2.0f * margin);
    const float height = viewport.WorkSize.y - 2.0f * margin;
    if (width < 1.0f || height < 1.0f) {
        return;
    }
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
        if (panelOpen && ImGui::BeginTabBar("Station settings")) {
            if (ImGui::BeginTabItem("Lighting")) {
                drawLighting(scene);
                ImGui::EndTabItem();
            }
            if (ImGui::BeginTabItem("Controls")) {
                ImGui::TextUnformatted("WASD / Arrows   Move");
                ImGui::TextUnformatted("Click scene     Capture mouse");
                ImGui::TextUnformatted("Esc             Release mouse");
                ImGui::TextUnformatted("Tab             Deck / Overview");
                ImGui::TextUnformatted("E               Console power");
                ImGui::TextUnformatted("F               Flashlight");
                ImGui::EndTabItem();
            }
            ImGui::EndTabBar();
        }
    }
    ImGui::End();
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
    ImGui::SetNextItemWidth(-1.0f);
    if (ImGui::ColorEdit3("##color", color.data(), ImGuiColorEditFlags_DisplayHex |
                                                  ImGuiColorEditFlags_NoOptions)) {
        settings.color = color;
    }

    ImGui::Separator();
    if (ImGui::Button("Reset this light")) {
        settings = {};
    }
    ImGui::PopID();
}

void LightControls::apply(Scene& scene, const std::array<float, localLightCount>& fullPower,
                          float overheadFullPower) const {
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
    if (settings.power != Power::Automatic) {
        light.intensity = settings.power == Power::On ? overheadFullPower : 0.0f;
    }
    light.intensity *= settings.intensityScale;
}

}
