# Diver Engine Development Game Plan

## Purpose and target

Diver is a C++20 real-time 3D engine foundation using SDL3 for windowing and input, Vulkan for rendering, volk for Vulkan entry points, and Vulkan Memory Allocator (VMA) for GPU memory. This plan takes the existing renderer prototype toward a practical engine for building rasterized 3D games with imported, non-primitive geometry and detailed, memory-conscious textures.

The goal is not to implement every feature found in a commercial engine. The goal is a maintainable engine that can load a small game scene, render it predictably, support a useful asset workflow, and meet measured performance targets on explicitly chosen hardware.

## Current project inventory

The repository currently has a compact structure:

- `src/main.cpp` starts the pump station by default and selects the cube demo or benchmark by argument.
- `src/engine/engine.*` owns resource upload, input sampling, scene update, and render submission.
- `src/engine/assets/` defines CPU resources and their typed handles. `src/engine/scene/` defines scene components and transforms.
- `src/engine/platform/window.*`: SDL3 window wrapper and drawable-size access.
- `src/engine/math/mat4.hpp`: a small column-major matrix type, transform helpers, and Vulkan-style perspective projection.
- `src/engine/render/renderer.hpp` defines the engine's renderer interface, GPU mesh handles, and draw packets.
- `src/engine/render/vulkan/*`: Vulkan context/device setup, VMA-backed allocation, swapchain, pipeline, mesh upload, depth targets, and frame submission.
- `src/shaders/vertex_color.*`: the forward shaders for legacy vertex-color and textured metallic-roughness materials.
- `CMakeLists.txt`, `CMakePresets.json`, and `cmake/CompileShaders.cmake`: CMake configuration, dependency declarations, presets, and shader compilation.
- `assets/source/`: the Blender-exported pump asset. `src/tools/cook.cpp` builds the cooked archive staged beside the application.
- Dependencies fetched at configure time include SDL3, volk, and VMA; Vulkan headers and glslc are found on the host.

The current renderer supports depth-tested static triangles, unlit and lit materials, one directional light, and up to six local lights. It culls mesh parts, batches shared mesh-and-material pairs, and reports CPU/GPU frame timing and texture residency. The station loads cooked models, uploads shared resources, and submits model instances through a scene.

The demo opens in the original pump station room with its overview and deck views. It includes Pump Pulse, a material test scene, and an automated performance check. Hardware acceptance still requires a run on the minimum specification below.

## Guiding decisions

### Keep game concepts independent of Vulkan

Game code should describe scenes, transforms, models, materials, and cameras. Vulkan-specific buffers, image views, descriptors, command buffers, and pipelines should stay behind renderer and resource implementation boundaries. This makes it possible to revise GPU storage and rendering paths without rewriting game logic.

### Build a vertical slice early

Prioritize one small scene using a real imported model and real textures over implementing many disconnected systems. This proves the complete path from source asset to visible game result and exposes pipeline problems while they are still inexpensive to change.

### Select a target before optimizing

Write down the minimum supported GPU, operating systems, display resolution, frame-rate target, and memory budget. Those choices affect texture formats, descriptor strategies, synchronization, shader features, and how aggressively assets need to be reduced or streamed.

### Measure before adding advanced techniques

Record CPU and GPU frame times, draw counts, upload volumes, and memory use for representative content. Add instancing, indirect drawing, occlusion, streaming, or advanced lighting only when measurements show a real need.

## Milestone 0: Define the first game target

**Purpose:** Bound the engine's first useful scope.

**Decisions to record:**

- First target game type and representative scene contents.
- Minimum GPU and CPU, operating system, resolution, and frame-rate goal.
- Expected scene scale: visible objects, unique materials, lights, and texture memory.
- Whether the first content is static only, or requires skeletal animation.
- Whether assets are loaded only at startup or need runtime/level streaming.
- Visual direction: realistic PBR, stylized, or another defined material model.

**Deliverables:**

- A short target hardware and scene specification.
- A representative benchmark scene or clearly defined content list.
- Performance budgets for frame time and GPU texture memory.

**Completion criteria:** The team can evaluate each proposed feature against an actual game target rather than an abstract wish list.

### Adopted first game target

Diver's first game is a single-player, first-person exploration puzzle in a compact coastal pumping station. The player walks through the station, inspects machinery, and operates three controls to restore power and open the exit. The environment and props use static meshes. Switches and doors can change state or move as rigid objects. The complete level and its textures load at startup and remain resident until exit.

| Target | Minimum or budget |
| --- | --- |
| Platform | Windows 11 x64, Vulkan 1.3 with dynamic rendering and synchronization2 |
| CPU and GPU | Ryzen 5 3600 and GeForce GTX 1660 with 6 GiB VRAM |
| System memory | 16 GiB |
| Display | 1920 × 1080 drawable pixels at 60 Hz |
| Release frame time | 60 FPS, with p95 frame interval ≤ 16.67 ms (allow 0.25 ms measurement tolerance at 60 Hz) |
| CPU and GPU headroom | p95 CPU update and render submission ≤ 6 ms excluding deliberate presentation waits. p95 GPU rendering ≤ 12 ms |
| Peak visible scene | ≤ 250 objects, ≤ 32 unique materials, one directional light and up to four local lights, with at most one shadow-casting light |
| Resident textures | ≤ 512 MiB of GPU texture allocations including mip levels. Typical surfaces use 1K–2K textures, with a 4K allowance for major machinery |

Use stylized industrial surfaces with metallic-roughness PBR, baked ambient detail and emissive status indicators. Use opaque materials for the first slice. Evaluate new features against the traversal and puzzle, the content list below, and the measured budgets on the minimum configuration.

The benchmark content list comprises an exterior approach and service yard, a pump hall, a control room, an exit corridor, two pump assemblies, three control stations, and repeated pipes, railings, grates and cabinets. The pump hall sightline should exercise the peak visible-object and material budgets. The benchmark uses a fixed 90-second camera route from the yard through the hall and control room to the exit. Include a slow turn across the hall, a close pass over the machinery and a view with all local lights visible. In Release at 1080p, discard the first 10 seconds, then record p95 frame interval, CPU and GPU frame times, peak visible objects and materials, draw calls, and peak resident GPU texture bytes. These are acceptance targets for the future imported benchmark.

## Milestone 1: Stabilize the existing foundation

**Purpose:** Make the current Vulkan baseline trustworthy before major expansion.

**Work:**

1. Exercise startup, rendering, resize/minimize/restore, input focus, and clean shutdown.
2. Keep Vulkan validation enabled in development and fix reported issues.
3. Improve failure messages around missing device features, unsupported formats, shader compilation, and asset paths.
4. Add Vulkan debug names and labels for major resources and frame passes.
5. Record selected physical device, driver, enabled features, swapchain format, and relevant limits at startup.
6. Define consistent ownership and destruction ordering for Vulkan resources.
7. Add a small fixed reference scene and record its expected behavior and target frame-time range.
8. Keep Debug and Release configure/build workflows reproducible with the existing CMake presets.

**Completion criteria:**

- The sample renders consistently through resize and restore.
- Normal operation is free of validation errors.
- Startup reports enough device information to diagnose capability problems.
- The reference scene has a recorded baseline.

### Build and run the baseline

Use CMake 3.25 or later, a C++20 compiler, and a Vulkan SDK with Vulkan 1.3 or later headers, `glslc`, and the Khronos validation layer. Ninja presets use the compiler on the shell's PATH. First-time configuration fetches the dependency versions pinned in `CMakeLists.txt`.

CMake 3.30 and later fetch dependencies during the main configure step. If GitHub is unavailable and the pinned checkouts already exist, point CMake at them with `FETCHCONTENT_SOURCE_DIR_SDL3`, `FETCHCONTENT_SOURCE_DIR_VOLK`, `FETCHCONTENT_SOURCE_DIR_VMA`, and `FETCHCONTENT_SOURCE_DIR_IMGUI`. Each value should be the absolute path to the corresponding source checkout.

```powershell
cmake --preset debug
cmake --build --preset debug
cmake --preset release
cmake --build --preset release

# Use the Visual Studio 2022 generator if preferred.
cmake --preset vs2022
cmake --build --preset vs-debug
cmake --build --preset vs-release
```

The executables are `build/<debug|release>/bin/Diver.exe` with Ninja and `build/vs2022/bin/<Debug|Release>/Diver.exe` with Visual Studio. Debug requires validation by default. Install or register the SDK validation layer if Debug cannot find it. From PowerShell, set `$env:VK_LAYER_VALIDATE_SYNC = 'true'` before a Debug run to exercise synchronization validation. CMake invokes SDK `glslc` with the source path in the build log. The executable embeds the compiled shaders and the sample meshes are procedural, so the sample can start from any working directory.

Launch with `--cube` for the interactive foundation smoke test. Look for a color-faced cube lit by a directional light and a small yellow marker orbiting the cube. Resize the window, minimize it, and restore it. The view tracks the drawable aspect ratio and resumes on restore. Click to capture the mouse, look around, and use WASD or the arrow keys to move. Escape, focus loss, and minimize release capture. Returning to the window takes another click to capture. Close the window and check the Debug log for validation warnings or errors.

Launch with `--reference` for the fixed 1920 × 1080 scene. It has a stationary camera, two overlapping color-faced cubes, and a fixed yellow directional-light marker. The nearer cube should occlude part of the farther one. The current renderer batches the three visible parts and 32 triangles into two draws. The renderer's 1 × 1 fallback texture is the only texture allocation. Leave the window visible and at its initial size. The run discards 60 queued presentations, reports p50 and p95 for the next 360 frame intervals, and exits. FIFO pacing is part of the interval. At 60 Hz expect a median near 16.67 ms and a p95 at or under 16.92 ms. At other refresh rates compare against the display period shown in the log.

### Vulkan resource ownership

The engine owns the window and renderer, and it destroys the renderer before the window and SDL. The renderer waits for the device before teardown, then releases frame and upload synchronization objects, the command pool and its command buffers, mesh buffers, the pipeline and layout, depth targets, and the swapchain. Each frame slot uses its own acquire semaphore, completion fence, command buffer, and depth target. Each swapchain image has its own view and present-ready semaphore, which is reused after that image is acquired again. The swapchain owns those views and semaphores and releases them before its handle. Swapchain replacement waits for outstanding graphics and presentation work. Upload staging lives through the upload fence. The Vulkan context outlives its resources and destroys VMA, the device, the surface, the debug messenger, and the instance in that order.

### Recorded verification

Debug and Release configured and built with the Ninja and Visual Studio 2022 presets using local copies of the pinned dependencies. The Debug desktop smoke test confirmed rendered colors at 960 × 640 on startup and at 1228 × 724 after resize and restore. Click capture, Escape release, focus loss and regain, minimize and restore, and window-close shutdown passed with no validation warnings or errors.

Reference runs used a Core Ultra 9 275HX, GeForce RTX 5060 Laptop GPU, NVIDIA driver 621.01, and a 240 Hz display. Both ran from outside the checkout with a 1920 × 1080 swapchain. Debug ran with synchronization validation enabled and reported no validation warnings or errors.

| Preset | Queued-present interval p50 | Queued-present interval p95 |
| --- | ---: | ---: |
| Debug | 4.159 ms | 4.299 ms |
| Release | 4.165 ms | 4.273 ms |

These measurements establish the local baseline for the primitive reference scene. The Milestone 0 minimum hardware and imported pumping-station scene are the acceptance configuration for later performance work.

## Milestone 2: Establish engine-facing resource and scene types

**Purpose:** Stop requiring application code to construct raw geometry and manage renderer-specific details.

**Work:**

1. Define CPU-side resource descriptions for meshes, materials, textures, and models.
2. Define scene concepts such as Transform, Camera, ModelInstance, and light components.
3. Introduce a scene or render-world submission path that gathers visible renderables.
4. Give resources stable handles and explicit lifetime rules. Decide whether handles use generations to detect stale references.
5. Keep CPU descriptions separate from GPU allocations. Resource loading and GPU upload should be separate steps.
6. Move the cube and camera controller out of `main.cpp` into a demo/sample area.
7. Replace the callback's growing responsibility with clear input, update, and render phases while preserving a simple entry point.
8. Establish coordinate, unit, winding, tangent, and color-space conventions.

**Suggested organization as the code grows:**

```text
src/
  engine/
    core/       # IDs, logging, timing, configuration
    math/       # vectors, matrices, transforms, bounds
    platform/   # SDL window and input
    render/     # renderer-facing resources and API
      vulkan/   # Vulkan implementation details
    assets/     # import, cache, resource lookup
    scene/      # objects and components
    runtime/    # game loop and game-facing systems
  shaders/
  samples/
assets/
  source/
  cooked/
```

This is a target organization, not a requirement to move every file immediately. Refactor when a milestone needs a new boundary.

**Completion criteria:** The demo can instantiate multiple reusable model resources in a scene without hand-authoring vertex arrays in the application entry point.

### Scene and resource workflow

Register mesh, material, texture, and model descriptions with `Resources::add`. A model contains one or more mesh and material pairs in a common local coordinate space. Descriptions are immutable, and handles and lookup references are stable for the life of their store. Handles are typed and validated against their owning store. CPU entries are append-only, so indices are never reused and generations are unnecessary. Resource registration, upload, release, and scene changes happen on the engine thread.

Call `Engine::upload(model)` after registering each model that will render. Upload is idempotent and shares GPU geometry, images, and material descriptors across models using the same CPU handles. Hide or remove a model's instances before calling `Engine::unload(model)`. CPU descriptions and handles stay valid for a later upload. Materials multiply linear vertex RGB by the material RGB factor, instance tint, and optional base-color sample. They support unlit, directional, and metallic-roughness shading.

Populate a `Scene` with a camera, lights, and model instances. A child instance can inherit an earlier instance's transform and visibility by setting its parent index. Keep those indices stable while the scene is loaded. `Engine::run` samples input, invokes the optional update callback, then gathers the parts of each visible instance. The renderer culls part bounds and batches by material and mesh. The optional presentation callback receives counts and timing after a queued presentation. The reference sample uses one cube model for two visible instances, one hidden instance, and one instance outside the frustum.

### Coordinate and color conventions

- Use a right-handed coordinate system with +X right, +Y up, and camera-local −Z forward. Use meters for distances and radians for angles. Matrices are column-major and act on column vectors.
- Instance transforms apply scale, Z rotation, X rotation, Y rotation, then translation. Scales must be positive. The camera stores a world-to-view matrix, and the perspective projection maps depth to [0, 1] and flips Y for the Vulkan viewport.
- Author outward-facing triangles counterclockwise when viewed from the front. Normals and tangent XYZ are local-space unit vectors, with the tangent orthogonal to the normal. Tangent W is +1 or −1 and reconstructs the bitangent as `cross(normal, tangent.xyz) * tangent.w`. A zero tangent denotes a missing tangent. A zero normal bypasses directional shading in the current pipeline.
- Author vertex colors and material RGB factors in linear space. Store RGBA8 texels in row order from the upper left, with UV (0, 0) at the upper left. Encode color textures as sRGB and data textures as linear. Alpha is linear. The preferred sRGB swapchain encodes linear shader output for SDR presentation. The UNORM fallback applies the sRGB transfer function to the forward pass and clear color.

### Recorded verification

Both passes built and verified the scene path. The first Debug run completed all 360 measured intervals with three draws, 32 triangles, and no validation messages. CPU checks exercised stable handles and references, cross-store rejection, malformed descriptions, and transform composition.

The second pass built Debug and Release with Ninja and Visual Studio 2022 and ran the reference from outside the checkout in all four configurations. A separate Debug scene check exercised repeated upload, shared geometry across models, multiple parts, hidden instances, rejection before upload, and update ordering. The interactive Debug check verified rendered colors at startup, after resize, and after restore. Keyboard movement, mouse look, click capture, Escape release, focus changes, minimize, and window-close shutdown passed. Debug runs with synchronization validation reported no warnings or errors.

The 1920 × 1080 Debug reference frame matched the Milestone 1 executable pixel for pixel. Sequential reference runs on the RTX 5060 Laptop GPU at 240 Hz measured p50 of 4.050–4.169 ms and p95 of 5.219–5.456 ms across the four builds. The Milestone 1 Debug executable measured 4.171 ms p50 and 5.497 ms p95 in the same run series. The Milestone 0 performance targets still require the specified minimum hardware and pumping-station scene.

## Milestone 3: Import real non-primitive meshes

**Purpose:** Make externally authored geometry a first-class part of the engine.

**Initial format recommendation:** glTF 2.0 is a practical first format for static meshes, transforms, material assignments, and common texture references. Keep import behind an adapter so the engine resource format is not permanently tied to the source format.

**Work:**

1. Select an importer library and record its version, license, and supported glTF features.
2. Support indexed triangle geometry, positions, normals, texture coordinates, tangents, node transforms, material slots, and scene hierarchy.
3. Validate index ranges, missing attributes, degenerate geometry, invalid transforms, and unsupported primitives.
4. Decide how to generate missing normals and tangents, and document those rules.
5. Normalize coordinate handedness, up axis, winding, and unit scale at import time.
6. Preserve source file and node names for diagnostics and later debugging.
7. Start with static meshes. Add skinning and animation only if the target game needs them.
8. Add an offline asset cooking command that reads source files and emits engine-ready data plus a manifest.
9. Include import settings and source timestamps or content hashes in cache invalidation.
10. Provide useful errors for missing files, malformed data, unsupported extensions, and missing textures.

**Completion criteria:**

- A sample scene authored in a DCC tool loads with correct geometry, hierarchy, transforms, UVs, normals, and material assignments.
- Re-importing unchanged input produces stable output or a valid cache hit.
- Invalid input produces actionable diagnostics, not a renderer crash.

### Static asset workflow

`DiverCook` uses vendored cgltf 1.15 (MIT, release tag `v1.15`) to import glTF 2.0 and GLB. It reads the default scene, or the first scene when no default is set. It handles indexed and implicit-index triangles, positions, normals, UV0, tangents, vertex color, opaque material slots, and core PNG/JPEG images from GLB, relative files, or base64 data URIs. The source and full node path are recorded in cooked data and node paths appear in the manifest. Required extensions other than `KHR_materials_unlit`, sparse indices, skinning, animation, morph targets, non-triangle primitives, non-opaque or double-sided materials, and UV sets other than UV0 for textures produce errors.

glTF and Diver use right-handed, +Y-up coordinates in meters. The cooker bakes parent and child transforms into each part, uses inverse-transpose normals, and reverses triangle winding and tangent handedness for mirrored nodes. It generates area-weighted normals from shared indices where normals are absent. A missing tangent on a normal-mapped part is derived from the UV gradients, with splits for mirrored UVs. Degenerate UVs use the geometric normal. Tangents from the source are preferred when supplied.

```powershell
build/debug/bin/DiverCook.exe assets/source/pump_station.gltf build/pump_station.diver
build/debug/bin/DiverCook.exe source.gltf model.diver --max-dimension=2048 --budget-mib=128
```

The cooker emits a versioned `.diver` file and adjacent `.manifest` with the input content hash, settings, node paths, and texture statistics. It always recooks when invoked. The built-in asset target depends on the station glTF, its geometry buffer, the station texture PNGs, and the cooker. The manifest's content hash includes the external buffers and images. CMake stages the station archive in `assets/` beside the executable, so the application can locate it from any working directory.

## Milestone 4: Build materials and a high-detail texture pipeline

**Purpose:** Replace vertex color as the main surface appearance with authored, sampled materials while controlling memory and bandwidth.

**Initial material model:** Metallic-roughness PBR, matching the common glTF material convention. Start with base color, normal, metallic-roughness, occlusion, and emissive inputs as needed. Keep a simple unlit or vertex-color option for debug and special content.

**Texture requirements:**

1. Add image loading and GPU image allocation with explicit format and color-space metadata.
2. Separate color textures (sRGB) from data textures such as normals and roughness (linear).
3. Add mipmaps and choose filters and sampler settings deliberately. Mipmaps reduce aliasing and texture bandwidth at distance.
4. Decide whether mipmaps are generated offline or on the GPU. Offline generation provides repeatable content; GPU generation can help runtime-created images but depends on format/device capabilities.
5. Compress textures into GPU-supported block-compressed formats during cooking. Select formats based on platform support and quality needs; provide a fallback where required.
6. Preserve sufficient source detail, but set per-platform maximum dimensions and texture memory budgets.
7. Add texture import settings for normal maps, alpha behavior, mip generation, compression quality, and maximum resolution.
8. Pack compatible scalar material channels where appropriate, following the chosen asset convention.
9. Add sampler reuse and descriptor/resource binding management rather than creating redundant sampler objects.
10. Track texture dimensions, mip count, GPU format, and estimated resident memory in diagnostics.
11. Validate UV presence and texture compatibility during asset cooking.
12. Consider streaming higher-resolution mip levels only when the target game's scale and memory demands justify that complexity.

**GPU memory estimate:** For an uncompressed 2D texture with a full mip chain, memory is approximately 4/3 of the top-level image size. Block compression can reduce this substantially, with quality and format trade-offs. Keep estimates format-specific in the engine rather than relying on a single rough multiplier.

**Completion criteria:**

- Imported models render with correct base color, normal, and metallic-roughness textures.
- Mipmapped textures remain stable in motion and at distance.
- Color and data textures use correct color spaces.
- The asset build reports texture memory and rejects content exceeding configured limits.

### Texture and material workflow

The cooker uses the vendored stb_image and stb_dxt headers (MIT or public domain, revision `28d546d5eb77d4585506a20480f4de2e706dff4c`). The offline mip filter averages sRGB textures in linear light and renormalizes normal-map vectors. Opaque color and scalar maps use high-quality BC1 with an RGBA8 fallback. Normal maps use linear RGBA8 to preserve vector detail. The metallic-roughness map uses green for roughness and blue for metallic. Occlusion uses red and can share the same image as metallic-roughness. Emissive and base-color textures use sRGB. The cooker respects glTF filters and wrap modes, supports `--no-mips` and `--no-compression`, and rejects textures over `--max-dimension` or an aggregate `--budget-mib` that includes the RGBA8 fallback. The default limits are 4096 pixels per dimension and 512 MiB per archive. Vulkan checks BC support and actual resident allocation sizes, with the same 512 MiB limit across the renderer.

The default station uses the same pump assembly in both pump positions. `assets/source/pump_station.gltf` contains the assembly and material swatches for the procedural station meshes. The station shares six sets of 1024 × 1024 base-color and normal maps with 512 × 512 packed occlusion, roughness, and metallic maps. The status, work, and warning lights share a 512 × 512 diffuser texture with per-instance light colors. Launch `Diver` for the playable station or `Diver --material-test` for the pump and six labeled surface swatches.

## Milestone 5: Scale scene submission and GPU resource binding

**Purpose:** Grow beyond a few draw calls without sacrificing clarity or correctness.

**Work:**

1. Replace per-object-only push constants with per-frame scene buffers for camera and lighting data, and per-object data stored in an appropriate GPU-visible buffer.
2. Define a material binding model and descriptor allocation strategy. Keep the first implementation portable and straightforward.
3. Group or sort draws by pipeline, material, and mesh to reduce redundant state changes.
4. Add view-frustum culling using mesh or model bounds.
5. Add instancing for repeated geometry when a representative scene benefits.
6. Profile CPU submission, descriptor updates, and GPU work separately.
7. Based on measured limits and device requirements, consider indirect drawing, GPU-driven culling, bindless descriptors, or descriptor indexing.
8. Add level of detail for meshes when content scale requires it. Ensure import/cooking can generate or consume LODs.
9. Revisit upload paths for large assets. Stage data efficiently and avoid unnecessary device-wide waits.
10. Establish resource destruction and deferred GPU release rules so assets can be unloaded safely while frames are in flight.

**Completion criteria:**

- A benchmark scene with many distinct and repeated objects meets the target CPU/GPU frame budgets.
- Culling and batching are measurable and correct.
- Resource creation and destruction do not stall or invalidate in-flight work unexpectedly.

### Submission and benchmark progress

Each fenced frame slot owns its scene UBO and a growable object SSBO. The forward pass uses one descriptor set per material, allocated in pools of 32, and reuses samplers with identical settings. The renderer tests mesh bounds against all six Vulkan clip planes, sorts surviving parts by material and mesh, and emits instanced draws for shared pairs. Each model upload batches its new mesh and texture transfers into one graphics submission. The upload fence protects its staging allocations and the renderer rolls back an unsuccessful transfer batch.

Unloading a model preserves meshes, textures, and material descriptors shared by other uploaded models. Unshared GPU resources and their descriptor slots are reclaimed when the latest referencing graphics frame fence is ready. The station keeps its compact level resident during play. Streaming, mesh LODs, and GPU-driven drawing remain candidates for larger content.

The fixed 90-second station benchmark moves through the original pump room and passes close to both pumps. The benchmark adds repeated wall fixtures to exercise culling, instancing, and material changes. See Milestone 8 for the command and recorded acceptance thresholds. Minimum-spec GPU and CPU acceptance is still pending.

### Recorded verification

The current station asset cooked to identical archives in Ninja and Visual Studio 2022 Debug and Release. All four builds ran the cube reference from outside the asset directory and reported two draws, three visible parts, and 32 triangles. The p95 queued-present intervals were 4.301–4.339 ms at 240 Hz. Cooker checks covered mirrored hierarchy transforms, generated normals, missing textures and UVs, unsupported extensions, malformed input, dimension and memory limits, and repeatability. Comparing the exported positions and winding with the previous procedural geometry verified all 2,188 triangles per pump assembly. Vulkan frame captures verified the station overview and the textured machinery at close range.

The 1080p Release station route on the RTX 5060 Laptop GPU with driver 621.01 and a 240 Hz display recorded 19,199 intervals. The p95 values were 8.292 ms queued-present interval, 0.091 ms CPU, and 0.371 ms GPU. Peaks were 12 visible objects, 27 parts, 11 materials, 18 draws, and 6,473,216 texture allocation bytes. A Debug route with synchronization validation and a separate 258-object smoke test reported no validation warnings or errors. The smoke test rendered 264 visible parts in 44 draws, crossed a material descriptor pool boundary, uploaded the RGBA8 texture variant, and survived two resizes. The interactive station smoke check used SDL events to verify overview/deck switching, console power, the flashlight, and the F1 overlay through rendered frames. A minimize/restore check recreated the swapchain and exited cleanly.

## Milestone 6: Upgrade lighting and image quality

**Purpose:** Build visual features on the stable material pipeline.

**Recommended sequence:**

1. Add a consistent linear-light rendering and output color-space path.
2. Implement metallic-roughness shading and a tone-mapping/output transform.
3. Support multiple lights with a defined limit and a clear CPU/GPU data layout.
4. Add shadow mapping for the light types needed by the first game.
5. Add image-based lighting if the target art direction benefits from it.
6. Evaluate ambient occlusion, anti-aliasing, and post-processing against the performance budget.
7. Add transparency deliberately, including sorting or another selected strategy.
8. Keep debug views for normals, roughness, depth, overdraw, and material assignments.

Do not attempt to add every modern rendering technique at once. Each pass adds resource transitions, memory, shader variants, and debugging work.

**Completion criteria:** Materials and lighting are visually coherent across test assets, output is stable at the target resolution, and each added pass has a measured cost.

### Lighting progress

Textured metallic-roughness materials use a GGX specular term with the existing directional and local lights. The forward fragment shader applies a highlight shoulder before fog and SDR output. The station flashlight is a shadow-casting spotlight offset from the viewer so nearby equipment visibly occludes its beam. The renderer uses the first active shadow-enabled spotlight with an outer cone narrower than 180 degrees. Each fenced frame slot owns a 1024 × 1024 sampleable depth image. The depth pass culls against the light frustum, batches by mesh, and applies raster depth bias. The forward pass filters four depth samples and applies the result to that spotlight.

Use **F1 → Lighting → Render view** to inspect normals, roughness, camera depth, or shadow visibility. Use **F** to compare the flashlight on and off. `Diver --station-benchmark` reports shadow-pass GPU p95 and peak shadow draw count alongside the forward draw count and frame timings. The shadow targets occupy 8 MiB of texel storage in total with D32 depth. Image-based lighting, transparency, and other image-quality experiments remain subject to the needs of the target scene.

### Recorded verification

The 90-second 1920 × 1080 Release benchmark with shadows enabled recorded 19,198 intervals on the RTX 5060 Laptop GPU with driver 621.01 and a 240 Hz display. The p95 values were 4.492 ms queued-present interval, 0.115 ms CPU, 0.425 ms total GPU, and 0.023 ms shadow pass GPU. Peaks were 12 visible objects, 33 parts, 12 materials, 22 forward draws, 22 shadow draws, and 39,013,888 texture allocation bytes. Acceptance on the minimum-spec hardware with the target-scale scene remains open.

Ninja and Visual Studio 2022 Debug and Release built identical cooked station archives. All four ran the 360-interval reference from outside the checkout and reported two draws, three visible parts, and 32 triangles. A synchronization-validated Debug run rendered 258 visible objects and 264 parts in 44 draws, exercised RGBA8 texture upload and descriptor pool growth, and survived two resizes. The cooker and resource checks passed for deterministic output, dimensions and budgets, malformed inputs, stable handles, and transforms.

Desktop captures verified all four inspection views. The shadow visibility view showed equipment occlusion with the flashlight on and cleared when it switched off.

## Milestone 7: Complete the minimum game runtime

**Purpose:** Support an actual playable prototype rather than a renderer-only sample.

Add systems in response to the chosen game:

- Input actions and bindings rather than hard-coded controls.
- Scene loading, entity lifetime, and transform hierarchy.
- Camera controller and gameplay update separation.
- Collision and physics, starting with the smallest required solution.
- Audio playback and basic asset lifecycle.
- Configuration, save data, and logging.
- Animation only if required by the first game's content.
- UI and debug overlay only as needed to operate and inspect the game.

Avoid implementing a general scripting language, editor, or plugin framework before a concrete workflow requires it.

**Completion criteria:** A small game loop can load a scene, accept player input, update gameplay, render, and shut down cleanly.

### Station demo controls

Launch `Diver` to start in the original station overview. **V** switches to the deck, **E** toggles power near the deck console, and **F** toggles the flashlight. Move with **WASD** or the arrow keys and click the scene to look around. Tap **Space** to jump on the deck or during Pump Pulse. **Tab** switches between the demo and Pump Pulse and preserves your position in each.

Press **C** or choose **Play room cinematic** in the **F1** menu for a 23-second tour. Press **Esc** or **C** to skip. Playback returns you to your previous view.

On Windows, the demo reads an optional `controls.cfg` from `%APPDATA%\Diver\Pump Station\`. Set `DIVER_STATION_DATA` to use a separate directory. Use one action and SDL key name per line, such as `interact Q`. Available actions are `forward`, `back`, `left`, `right`, `rise`, `descend`, `interact`, `flashlight`, `view`, `minigame`, `restart`, `start`, `jump`, and `cinematic`. A configured key replaces that action's default keys.

### Pump Pulse minigame

Press **Tab** in the station demo to enter Pump Pulse. Select Easy, Standard, or Hard in the menu, or use **1**, **2**, or **3**. Standard is selected by default. Click **Start calibration** or press **Space** to capture the mouse and begin. Use **WASD** or the arrow keys to walk around the room. Follow the HUD and the highlighted floor ring to the active pump zone. Travel between pumps is untimed. Press **E** inside the ring to start a pulse.

Clear rounds 1–3 at the right pedestal and rounds 4–6 at the left. Press **E** to begin at each pedestal. The next round at the same pedestal starts automatically after a short countdown. Each round randomly chooses **left click** or **right click**. The HUD reveals the button when the pulse starts, and the pedestal changes from green to blue for left click or amber for right click. The click quota rises by one each round. Easy requires 5–10 clicks in 3 seconds with a 1.25-second countdown. Standard requires 6–11 clicks in 2.5 seconds with a 0.95-second countdown. Hard requires 8–13 clicks in 2 seconds with a 0.65-second countdown. Clicking during rest or a countdown, or using the wrong button during a pulse, immediately restarts calibration from round one. A missed quota or a step outside the ring lets you retry that round. Press **R** to restart at the selected difficulty. Tab returns to the demo while keeping your position and progress. The timer pauses in F1 settings or when the mouse is released.

## Milestone 8: Make content iteration and performance routine

**Purpose:** Keep content quality and performance from regressing as features grow.

**Work:**

1. Maintain a representative benchmark scene and a visually focused material test scene.
2. Record CPU frame time, GPU frame time, draw count, visible count, upload bandwidth, and texture memory.
3. Add asset validation to the normal content build.
4. Create repeatable Debug and Release build instructions.
5. Add a debug overlay or log report for device, frame timing, draw counts, and resource usage.
6. Track startup and scene-load time.
7. Set regression thresholds for the target hardware and representative assets.
8. Reassess budgets when the target game or minimum hardware changes.

**Completion criteria:** A change in rendering quality, content size, or performance is visible in repeatable measurements.

### Content and performance checks

Build using the Debug and Release presets in Milestone 1. The normal build runs the asset cooker when the source model, textures, or cooker changes. It enforces a 4096-pixel dimension limit and a 512 MiB fallback texture budget. The cooked archive and its manifest are staged beside the executable in `assets/`.

- Run `Diver --reference` for the primitive smoke test. It checks culling, batching, object counts, and frame cadence.
- Run `Diver --material-test` to inspect the imported pump and six surface swatches under fixed lighting. **F1 → Lighting → Render view** exposes normals, roughness, depth, and shadow visibility.
- Run `Diver --station-benchmark --check-budgets` in Release, keeping the drawable visible at 1920 × 1080. The benchmark skips the first 10 seconds of a fixed 90-second FIFO route. It returns a nonzero exit code if the drawable changes, the run is interrupted, or the measured budgets fail. Run on the Milestone 0 hardware with a 60 Hz display for acceptance.
- The budget check requires p95 interval, CPU work, and GPU work at or below 16.92, 6, and 12 ms respectively. It also requires 120–250 peak visible objects, 20–32 peak visible materials, at most 96 forward draws, at most 512 MiB of resident textures, and a measured shadow pass.
- **F1 → Performance** shows live device, drawable, timings, draw and visibility counts, texture residency, scene-load time, and first-present time. Startup logs also report upload bytes, transfer submissions, effective staging throughput, and material binding time.

### Verification through Milestone 8

| Milestones | Verified locally |
| --- | --- |
| 0–2 | Built Ninja and Visual Studio 2022 in Debug and Release. The synchronization-validated 1080p reference rendered 3 visible parts and 32 triangles in 2 draws. The latest Debug reference reported a 4.321 ms p95 present interval at 240 Hz. Stable resource handles and transform checks passed. |
| 3–4 | All four builds produced identical station archives and manifests. The cooker checks covered deterministic output, malformed input, transformed geometry, missing attributes, and texture limits. All 2,188 pump triangles retained their positions and winding, and all 22 texture sources resolved at their intended sizes. |
| 5–6 | Synchronization validation passed for batching, failed-upload rollback, shared resource ownership, deferred release, and re-upload. The expanded station benchmark exercised instancing, culling, and the flashlight shadow pass. |
| 7–8 | Pump Pulse cleared all six quotas in a timed input check. Desktop captures verified a jump on the deck and in Pump Pulse in the restored room. The material scene and performance panel rendered, and resize, minimize, restore, and shutdown passed under validation. |

The restored room passed the 1920 × 1080 Release budget check on the Core Ultra 9 275HX and RTX 5060 Laptop GPU at 240 Hz. The p95 present interval was 8.014 ms, CPU work was 0.161 ms, GPU work was 0.869 ms, and shadow GPU work was 0.035 ms. Peaks were 147 visible objects, 23 materials, 38 forward draws, and 41,292,288 resident texture bytes.

Minimum-spec acceptance on the GTX 1660 and Ryzen 5 3600 remains open. The repository also has no explicit license declaration for the station source model and textures.

## Suggested first vertical slice

Build one small environment containing:

- One imported static model with multiple material slots.
- Several high-detail textures at different resolutions.
- A normal map and metallic-roughness map.
- A camera that can move through the scene.
- One directional light and one shadowed light if feasible.
- A few repeated props to exercise instancing or batching.
- A benchmark report for frame time, visible objects, draw count, and texture memory.

This slice exercises the important pipeline end to end: source asset, import/cooking, GPU upload, material binding, scene submission, rasterization, and profiling.

## Risks and mitigations

| Risk | Mitigation |
| --- | --- |
| Vulkan implementation details leak into gameplay code | Keep public scene/resource APIs backend-independent and test them through samples. |
| Import format dictates the engine's internal model forever | Convert imported content into an engine-owned cooked representation. |
| Texture quality consumes too much memory | Set per-platform limits, use mipmaps and compression, and report residency. |
| Advanced rendering features arrive before a useful game exists | Require a target scene, measurable benefit, and budget for each feature. |
| Renderer complexity grows faster than debugging ability | Add validation, labels, debug visualizations, and representative scenes continuously. |
| Handles outlive the resources they refer to | Define ownership, unload behavior, and stale-handle detection early. |
| Feature work is difficult to evaluate | Keep a small playable vertical slice and benchmark scenes current. |

## Recommended implementation sequence

1. Define the target game, minimum hardware, and budgets.
2. Stabilize the Vulkan baseline and establish a reference scene.
3. Create resource and scene abstractions; move demo content out of `main.cpp`.
4. Import and cook static glTF assets.
5. Implement material descriptors and the first PBR texture path.
6. Add mipmaps, compression, memory accounting, and asset validation.
7. Add culling and batching, then optimize against benchmark results.
8. Expand lighting and shadows based on the first game's visual needs.
9. Add runtime systems required for a playable prototype.
10. Iterate on tooling and performance as real content exposes needs.

## First concrete tasks

1. Write down the target scene and minimum supported GPU.
2. Add a static glTF model to `assets/source/` with a clear license.
3. Choose and integrate an importer behind a small adapter.
4. Design the engine-owned mesh and material resource descriptions.
5. Load the model and render it with vertex colors or a flat material before introducing textures.
6. Add texture sampling and one base-color texture.
7. Add mip generation and normal/metallic-roughness maps.
8. Record GPU memory and frame-time measurements.
9. Add compression and validation to the asset cooker.
10. Decide the next optimization from the benchmark, not speculation.

