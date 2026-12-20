#include "samples/light_controls.hpp"
#include "engine/engine.hpp"

#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <numbers>
#include <string>

namespace diver::samples {
namespace {

constexpr const char* lightNames[]{"Port work light", "Starboard work light",
                                   "Warning beacon", "Rear ceiling tubes",
                                   "Front ceiling tubes", "Sun / moon"};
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
    colors[ImGuiCol_Tab] = colors[ImGuiCol_FrameBg];
    colors[ImGuiCol_TabHovered] = colors[ImGuiCol_FrameBgHovered];
    colors[ImGuiCol_TabSelected] = colors[ImGuiCol_FrameBgActive];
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

constexpr float radians = std::numbers::pi_v<float> / 180.0f;
constexpr ImGuiSliderFlags clampInput = ImGuiSliderFlags_AlwaysClamp;
constexpr const char* qualities[]{"Off", "Low", "Medium", "High", "Very High"};

bool slider(const char* label, float& value, float minimum, float maximum, const char* format = "%.2f") {
    ImGui::PushID(label);
    ImGui::TextUnformatted(label);
    ImGui::SetNextItemWidth(-1.0f);
    const bool changed = ImGui::SliderFloat("##value", &value, minimum, maximum, format, clampInput);
    ImGui::PopID();
    return changed;
}

void overrideSlider(const char* label, std::optional<float>& value, float fallback,
                    float minimum, float maximum, const char* format = "%.2f") {
    float current = value.value_or(fallback);
    if (slider(label, current, minimum, maximum, format)) value = current;
}

bool combo(const char* label, int& index, const char* const* options, int count) {
    ImGui::PushID(label);
    ImGui::TextUnformatted(label);
    ImGui::SetNextItemWidth(-1.0f);
    const bool changed = ImGui::Combo("##choice", &index, options, count);
    ImGui::PopID();
    return changed;
}

template<class Enum, std::size_t Count>
bool enumCombo(const char* label, Enum& value, const char* const (&names)[Count]) {
    int index = static_cast<int>(value);
    if (!combo(label, index, names, static_cast<int>(Count))) return false;
    value = static_cast<Enum>(index);
    return true;
}

void colorControl(const char* label, std::array<float, 3>& color) {
    ImGui::PushID(label);
    ImGui::TextUnformatted(label);
    ImGui::SetNextItemWidth(-1.0f);
    if (ImGui::ColorEdit3("##color", color.data(), ImGuiColorEditFlags_Float | ImGuiColorEditFlags_NoOptions |
                                                 ImGuiColorEditFlags_HDR)) {
        for (auto& channel : color) channel = std::clamp(channel, 0.0f, 4.0f);
    }
    ImGui::PopID();
}

void applyPower(auto& light, const auto& settings, float fullPower) {
    light.color = settings.color.value_or(light.color);
    light.castsShadow = settings.castsShadow.value_or(light.castsShadow);
    if (settings.power != decltype(settings.power)::Automatic) {
        light.intensity = settings.power == decltype(settings.power)::On ? fullPower : 0.0f;
    }
    light.intensity *= settings.intensityScale;
}

}

LightControls::LightControls(const Atmosphere& atmosphere)
    : defaults_(atmosphere), graphics_(atmosphere.graphics), fogColor_(atmosphere.color),
      fogDensity_(atmosphere.density), aoIntensity_(atmosphere.post.ambientOcclusion),
      contactEnabled_(graphics_.shadows.contactLength > 0.0f),
      contactLength_(contactEnabled_ ? graphics_.shadows.contactLength : 0.45f),
      selected_(localLightCount) {}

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
    const float width = std::min(452.0f, viewport.WorkSize.x - 2.0f * margin);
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
                drawLighting(scene, offerCinematic);
                ImGui::EndTabItem();
            }
            if (ImGui::BeginTabItem("Graphics")) {
                drawGraphics(scene.atmosphere.interior.enabled);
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
                ImGui::Text("%s  Restart", engine.bindingName(InputAction::Restart).c_str());
                if (offerCinematic) {
                    ImGui::Text("%s  Room cinematic", engine.bindingName(InputAction::Cinematic).c_str());
                }
                ImGui::EndTabItem();
            }
            if (ImGui::BeginTabItem("Dev")) {
                constexpr const char* views[]{"Final lit", "Normals", "Roughness", "Camera depth",
                    "Shadow visibility", "Ambient occlusion", "Direct only", "Indirect + AO",
                    "Shadow cascades", "Local light overlap", "Volumetrics only"};
                combo("Debug view", renderView_, views, IM_ARRAYSIZE(views));
                if (renderView_ == static_cast<int>(RenderView::LightHeatmap)) {
                    ImGui::TextWrapped("Blue 0   Green 2-3   Red 5+");
                }
                ImGui::Separator();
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
                    ImGui::Text("%.2f MiB render targets", static_cast<double>(frame->renderTargetBytes) / 1048576);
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

void LightControls::drawLighting(const Scene& scene, bool station) {
    const auto lightName = [station](std::size_t index) {
        return !station && index == materialTestSpotlight ? "Studio spotlight" : lightNames[index];
    };
    ImGui::TextUnformatted("Light");
    ImGui::SetNextItemWidth(-1.0f);
    if (ImGui::BeginCombo("##light", lightName(selected_))) {
        if (ImGui::Selectable(lightNames[localLightCount], selected_ == localLightCount)) selected_ = localLightCount;
        for (int i = 0; i < static_cast<int>(localLightCount); ++i) {
            if (!station && i != materialTestSpotlight) continue;
            if (ImGui::Selectable(lightName(i), i == selected_)) selected_ = i;
        }
        ImGui::EndCombo();
    }

    ImGui::PushID(selected_);
    const bool directional = selected_ == localLightCount;
    auto& settings = directional ? static_cast<Settings&>(sun_) : lights_[selected_];
    ImGui::TextUnformatted("Power");
    ImGui::SameLine();
    if (ImGui::RadioButton("Auto", settings.power == Power::Automatic)) settings.power = Power::Automatic;
    ImGui::SetItemTooltip("Follow the scene's lighting and gameplay");
    ImGui::SameLine();
    if (ImGui::RadioButton("On", settings.power == Power::On)) settings.power = Power::On;
    ImGui::SameLine();
    if (ImGui::RadioButton("Off", settings.power == Power::Off)) settings.power = Power::Off;

    float percent = settings.intensityScale * 100.0f;
    if (slider("Intensity", percent, 0.0f, 300.0f, "%.0f%%")) settings.intensityScale = percent / 100.0f;
    ImGui::TextUnformatted("Color");
    auto color = settings.color.value_or(directional ? scene.light.color : scene.localLights[selected_].color);
    if (drawLightColor(color)) settings.color = color;

    if (directional) {
        bool shadow = settings.castsShadow.value_or(scene.light.castsShadow);
        if (ImGui::Checkbox("Cast directional shadows", &shadow)) settings.castsShadow = shadow;
        const auto& light = scene.light;
        overrideSlider("Angular diameter", sun_.diameter, light.angularDiameter, 0.01f, 20.0f, "%.2f deg");
        overrideSlider("Specular multiplier", sun_.specular, light.specular, 0.0f, 3.0f);
        overrideSlider("Volumetric multiplier", sun_.scattering, light.scattering, 0.0f, 6.0f);
        overrideSlider("Ambient intensity", sun_.ambient, light.ambient, 0.0f, 1.0f);
    } else {
        const auto& light = scene.localLights[selected_];
        auto& local = lights_[selected_];
        constexpr const char* types[]{"Scene default", "Point", "Spot", "Tube / capsule"};
        enumCombo("Light type", local.type, types);
        const bool authored = local.type == LocalLightType::Authored;
        const bool spot = local.type == LocalLightType::Spot || (authored && light.outerConeCos > -1.0f);
        const float tubeLength = 2.0f * std::hypot(light.halfExtent[0], light.halfExtent[1], light.halfExtent[2]);
        overrideSlider("Range", local.range, light.range, 0.1f, 50.0f, "%.1f m");
        if (spot) {
            float outer = local.outer.value_or(light.outerConeCos > -1.0f ? std::acos(light.outerConeCos) / radians : 36.0f);
            float inner = local.inner.value_or(light.outerConeCos > -1.0f ? std::acos(light.innerConeCos) / radians : 20.0f);
            if (slider("Inner cone half-angle", inner, 0.0f, outer - 0.5f, "%.1f deg")) local.inner = inner;
            if (slider("Outer cone half-angle", outer, std::max(1.5f, inner + 0.5f), 85.0f, "%.1f deg")) local.outer = outer;
            bool shadow = settings.castsShadow.value_or(light.castsShadow);
            if (ImGui::Checkbox("Cast local shadows", &shadow)) settings.castsShadow = shadow;
            if (shadow) {
                overrideSlider("Shadow emitter radius", local.shadowRadius, light.shadowRadius,
                               0.0f, 0.40f, "%.3f m");
                ImGui::SetItemTooltip("Controls how much a soft shadow widens with distance from its caster.");
            }
        }
        if (local.type == LocalLightType::Tube || (authored && tubeLength > 0.0f)) {
            overrideSlider("Tube length", local.tubeLength, tubeLength > 0.0f ? tubeLength : 1.5f,
                           0.05f, 5.0f, "%.2f m");
        }
        overrideSlider("Volumetric scattering", local.scattering, light.scattering, 0.0f, 6.0f);
    }
    if (ImGui::Button("Reset this light")) {
        if (directional) sun_ = {};
        else lights_[selected_] = {};
    }
    ImGui::PopID();
}

void LightControls::selectPreset(int preset) {
    if (preset == 0) return;
    struct Preset {
        ShadowFilter filter;
        int resolution, cascades, localLimit;
        OcclusionMethod occlusion;
        RenderQuality quality, volume;
        bool contact;
    };
    constexpr Preset presets[]{
        {ShadowFilter::Off, 512, 1, 0, OcclusionMethod::Off, RenderQuality::Off, RenderQuality::Off, false},
        {ShadowFilter::Hard, 512, 1, 2, OcclusionMethod::Ssao, RenderQuality::Low, RenderQuality::Off, false},
        {ShadowFilter::SoftLocal, 1024, 2, 2, OcclusionMethod::Ssao, RenderQuality::Medium, RenderQuality::Low, false},
        {ShadowFilter::Pcss, 2048, 3, 4, OcclusionMethod::Gtao, RenderQuality::High, RenderQuality::High, true},
        {ShadowFilter::Pcss, 4096, 4, 8, OcclusionMethod::Gtao, RenderQuality::VeryHigh, RenderQuality::VeryHigh, true},
    };
    const auto& choice = presets[preset - 1];
    constexpr Multisampling sampling[]{Multisampling::Off, Multisampling::X2, Multisampling::X4,
                                      Multisampling::X4, Multisampling::X4PerSample};
    graphics_.multisampling = sampling[preset - 1];
    auto& shadow = graphics_.shadows;
    shadow.filter = choice.filter;
    shadow.resolution = choice.resolution;
    shadow.cascades = choice.cascades;
    shadow.localLimit = choice.localLimit;
    graphics_.ambient.occlusion = choice.occlusion;
    graphics_.ambient.quality = choice.quality;
    graphics_.fog.quality = choice.volume;
    contactEnabled_ = choice.contact;
    bloom_ = preset <= 2 ? std::optional<float>{0.0f} : std::nullopt;
}

void LightControls::drawGraphics(bool hasInterior) {
    constexpr const char* presets[]{"Custom", "Off", "Low", "Medium", "High", "Very High"};
    if (combo("Quality preset", preset_, presets, IM_ARRAYSIZE(presets))) selectPreset(preset_);
    if (ImGui::Button("Restore scene defaults")) {
        graphics_ = defaults_.graphics;
        fogColor_ = defaults_.color;
        fogDensity_ = defaults_.density;
        aoIntensity_ = defaults_.post.ambientOcclusion;
        bloom_.reset();
        contactEnabled_ = graphics_.shadows.contactLength > 0.0f;
        contactLength_ = contactEnabled_ ? graphics_.shadows.contactLength : 0.45f;
        preset_ = 0;
    }
    constexpr const char* sampling[]{"Off", "2x MSAA", "4x MSAA", "4x MSAA + sample shading"};
    if (enumCombo("Anti-aliasing", graphics_.multisampling, sampling)) preset_ = 0;

    if (ImGui::CollapsingHeader("Shadows & contact")) {
        auto& shadow = graphics_.shadows;
        constexpr const char* filters[]{"Off", "Hard", "PCF", "PCSS", "Soft local shadows"};
        if (enumCombo("Shadow filter", shadow.filter, filters)) preset_ = 0;
        ImGui::SetItemTooltip("Soft local shadows use distance-dependent blur for fixtures, with PCF for the sun.");
        ImGui::BeginDisabled(shadow.filter == ShadowFilter::Off);
        constexpr const char* resolutions[]{"512", "1024", "2048", "4096"};
        const int sizes[]{512, 1024, 2048, 4096};
        int size = static_cast<int>(std::lower_bound(std::begin(sizes), std::end(sizes) - 1,
                                                     shadow.resolution) - std::begin(sizes));
        if (combo("Map resolution", size, resolutions, IM_ARRAYSIZE(resolutions))) {
            shadow.resolution = sizes[size];
            preset_ = 0;
        }
        ImGui::SetItemTooltip("Directional maps use this size. Local maps are capped at 2048.");
        constexpr const char* cascades[]{"1", "2", "3", "4"};
        int count = shadow.cascades - 1;
        if (combo("Directional cascades", count, cascades, IM_ARRAYSIZE(cascades))) {
            shadow.cascades = count + 1;
            preset_ = 0;
        }
        slider("Shadow distance", shadow.distance, 2.0f, 120.0f, "%.0f m");
        slider("Cascade split lambda", shadow.splitLambda, 0.0f, 1.0f);
        slider("Depth bias", shadow.depthBias, 0.0f, 0.002f, "%.5f");
        slider("Normal bias", shadow.normalBias, 0.0f, 0.08f, "%.3f m");
        constexpr const char* limits[]{"Off", "2", "4", "8"};
        constexpr int values[]{0, 2, 4, 8};
        int limit = shadow.localLimit == 8 ? 3 : shadow.localLimit == 4 ? 2 : shadow.localLimit == 0 ? 0 : 1;
        if (combo("Shadow-casting local lights", limit, limits, IM_ARRAYSIZE(limits))) {
            shadow.localLimit = values[limit];
            preset_ = 0;
        }
        ImGui::SetItemTooltip("Eligible spotlights and aimed scene tubes use these slots.");
        ImGui::EndDisabled();
        if (ImGui::Checkbox("Screen-space contact shadows", &contactEnabled_)) preset_ = 0;
        if (contactEnabled_) slider("Contact ray length", contactLength_, 0.05f, 1.5f, "%.2f m");
    }

    if (ImGui::CollapsingHeader("Environment & ambient occlusion")) {
        auto& ambient = graphics_.ambient;
        slider("Environment cubemap intensity", ambient.environment, 0.0f, 4.0f);
        colorControl("Sky hemisphere", ambient.sky);
        colorControl("Ground hemisphere", ambient.ground);
        if (hasInterior) {
            slider("Reflection / irradiance probe intensity", ambient.probeIntensity, 0.0f, 3.0f);
            slider("Probe blend distance", ambient.probeBlend, 0.01f, 5.0f, "%.2f m");
        }
        constexpr const char* methods[]{"Off", "SSAO", "GTAO"};
        if (enumCombo("Occlusion method", ambient.occlusion, methods)) preset_ = 0;
        ImGui::BeginDisabled(ambient.occlusion == OcclusionMethod::Off);
        if (enumCombo("Occlusion quality", ambient.quality, qualities)) preset_ = 0;
        slider("Occlusion radius", ambient.radius, 0.05f, 3.0f, "%.2f m");
        slider("Occlusion intensity", aoIntensity_, 0.0f, 1.0f);
        slider("Direct light influence", ambient.directInfluence, 0.0f, 1.0f);
        ImGui::EndDisabled();
    }

    if (ImGui::CollapsingHeader("Volumetrics & height fog")) {
        if (enumCombo("Volumetric quality", graphics_.fog.quality, qualities)) preset_ = 0;
        ImGui::SetItemTooltip("Off uses analytic height fog. Low through Very High use 8, 12, 20, or 32 steps.");
        slider("Fog density", fogDensity_, 0.0f, 0.24f, "%.3f");
        slider("Height falloff", graphics_.fog.heightFalloff, 0.0f, 2.0f, "%.2f / m");
        colorControl("Fog color", fogColor_);
        colorControl("Sun scattering tint", graphics_.fog.sunTint);
        slider("Anisotropy (g)", graphics_.fog.anisotropy, -0.85f, 0.85f);
    }

    if (ImGui::CollapsingHeader("Exposure & emissives")) {
        auto& exposure = graphics_.exposure;
        constexpr const char* mappers[]{"Scene default", "Linear", "Filmic", "Reinhard"};
        enumCombo("Tone mapping", exposure.toneMapping, mappers);
        constexpr const char* modes[]{"Manual EV100", "Auto exposure"};
        int mode = exposure.automatic ? 1 : 0;
        if (combo("Exposure mode", mode, modes, IM_ARRAYSIZE(modes))) exposure.automatic = mode != 0;
        if (exposure.automatic) {
            slider("Minimum EV", exposure.minimumEV, -8.0f, exposure.maximumEV, "%.2f EV");
            slider("Maximum EV", exposure.maximumEV, exposure.minimumEV, 8.0f, "%.2f EV");
            slider("Adaptation speed", exposure.speed, 0.1f, 8.0f, "%.2f / s");
        } else {
            slider("Manual EV100", exposure.manualEV100, -6.0f, 6.0f, "%+.2f EV");
            ImGui::SetItemTooltip("Relative to the scene exposure. Raising this by one stop halves exposure.");
        }
        slider("Exposure compensation", exposure.compensation, -4.0f, 4.0f, "%+.2f EV");
        slider("Emissive multiplier", exposure.emissive, 0.0f, 5.0f);
        overrideSlider("Bloom intensity", bloom_, defaults_.post.bloom, 0.0f, 1.0f);
    }
}

void LightControls::applyGraphics(Scene& scene, bool cinematic) const {
    auto& atmosphere = scene.atmosphere;
    atmosphere.graphics = graphics_;
    atmosphere.graphics.shadows.contactLength = contactEnabled_ ? contactLength_ : 0.0f;
    atmosphere.color = fogColor_;
    atmosphere.density = fogDensity_;
    atmosphere.post.ambientOcclusion = aoIntensity_;
    atmosphere.post.bloom = bloom_.value_or(atmosphere.post.bloom);
    atmosphere.view = cinematic ? RenderView::Shaded : static_cast<RenderView>(renderView_);
}

void LightControls::applyLighting(Scene& scene, const std::array<float, localLightCount>& fullPower,
                                  float sunFullPower) const {
    for (std::size_t index = 0; index < lights_.size(); ++index) {
        auto& light = scene.localLights[index];
        const auto& settings = lights_[index];
        const bool authoredCone = light.outerConeCos > -1.0f;
        applyPower(light, settings, fullPower[index]);
        light.type = settings.type;
        light.range = settings.range.value_or(light.range);
        light.scattering = settings.scattering.value_or(light.scattering);
        light.shadowRadius = settings.shadowRadius.value_or(light.shadowRadius);
        if (light.type == LocalLightType::Spot && !authoredCone) {
            light.direction = {0.0f, -1.0f, 0.0f};
            light.innerConeCos = std::cos(20.0f * radians);
            light.outerConeCos = std::cos(36.0f * radians);
        }
        if (settings.inner) light.innerConeCos = std::cos(*settings.inner * radians);
        if (settings.outer) light.outerConeCos = std::cos(*settings.outer * radians);
        if (settings.tubeLength || light.type == LocalLightType::Tube) {
            const float length = std::hypot(light.halfExtent[0], light.halfExtent[1], light.halfExtent[2]);
            const float extent = settings.tubeLength.value_or(length > 0.0f ? 2.0f * length : 1.5f) * 0.5f;
            if (length > 0.0f) {
                for (auto& component : light.halfExtent) component *= extent / length;
            } else {
                light.halfExtent = {extent, 0.0f, 0.0f};
            }
        }
    }

    auto& sun = scene.light;
    applyPower(sun, sun_, sunFullPower);
    sun.angularDiameter = sun_.diameter.value_or(sun.angularDiameter);
    sun.specular = sun_.specular.value_or(sun.specular);
    sun.scattering = sun_.scattering.value_or(sun.scattering);
    sun.ambient = sun_.ambient.value_or(sun.ambient);
}

}
