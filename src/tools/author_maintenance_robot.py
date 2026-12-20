"""Export the articulated maintenance robot from Blender in background mode.

blender -b -t 4 --python src/tools/author_maintenance_robot.py -- assets/source/maintenance_robot.glb
"""

import math
from pathlib import Path
import sys

import bpy
from mathutils import Vector


def xyz(p):
    """Convert Diver's coordinates to Blender's coordinates."""
    return Vector((p[0], -p[2], p[1]))


def finish(obj, material, bevel=0, smooth=False):
    obj.data.materials.append(material)
    if smooth:
        for polygon in obj.data.polygons:
            polygon.use_smooth = len(polygon.vertices) == 4
    if bevel > 0:
        edges = obj.modifiers.new("Machined edge radii", "BEVEL")
        edges.width = bevel
        edges.segments = 2
        edges.harden_normals = True
        normals = obj.modifiers.new("Face normals", "WEIGHTED_NORMAL")
        normals.keep_sharp = True
        for modifier in (edges, normals):
            bpy.context.view_layer.objects.active = obj
            bpy.ops.object.modifier_apply(modifier=modifier.name)
    parts.append(obj)
    return obj


def pbr(name, color, metallic, roughness, emission=None):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.diffuse_color = (*color, 1)
    mat.use_backface_culling = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if emission:
        bsdf.inputs["Emission Color"].default_value = (*emission, 1)
        bsdf.inputs["Emission Strength"].default_value = 1.0
    return mat


def box(p, dimensions, material, bevel=0.008):
    bpy.ops.mesh.primitive_cube_add(size=1, location=xyz(p))
    obj = bpy.context.object
    obj.dimensions = dimensions[0], dimensions[2], dimensions[1]
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    return finish(obj, material, bevel)


def rod(a, b, radius, material, sides=20, bevel=0.0025):
    start, end = xyz(a), xyz(b)
    axis = end - start
    bpy.ops.mesh.primitive_cylinder_add(vertices=sides, radius=radius,
                                        depth=axis.length, location=(start + end) / 2)
    obj = bpy.context.object
    obj.rotation_euler = axis.to_track_quat("Z", "Y").to_euler()
    return finish(obj, material, bevel, smooth=sides > 8)


def tube(points, radius, material):
    data = bpy.data.curves.new("Formed flexible conduit", "CURVE")
    data.dimensions = "3D"
    data.bevel_depth = radius
    data.bevel_resolution = 2
    data.resolution_u = 7
    spline = data.splines.new("BEZIER")
    spline.bezier_points.add(len(points) - 1)
    for knot, p in zip(spline.bezier_points, points):
        knot.co = xyz(p)
        knot.handle_left_type = knot.handle_right_type = "AUTO"
    obj = bpy.data.objects.new("Conduit", data)
    bpy.context.collection.objects.link(obj)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.convert(target="MESH")
    finish(bpy.context.object, material, smooth=True)


def shell(sections, material, bevel=0.008):
    # Each section defines height, half width, front, back and corner chamfer.
    verts = []
    for y, x, front, back, c in sections:
        verts.extend(xyz((u, y, v)) for u, v in (
            (-x + c, front), (-x, front + c), (-x, back - c), (-x + c, back),
            (x - c, back), (x, back - c), (x, front + c), (x - c, front)))
    last = len(verts) - 8
    faces = [tuple(reversed(range(8))), tuple(range(last, last + 8))]
    for row in range(0, last, 8):
        for i in range(8):
            a, b = row + i, row + (i + 1) % 8
            faces.append((a, b, b + 8, a + 8))
    mesh = bpy.data.meshes.new("Cast housing")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new("Housing", mesh)
    bpy.context.collection.objects.link(obj)
    finish(obj, material, bevel)


def bolt(p, axis=(0, 0, 1), size=0.009):
    def end(depth):
        return tuple(c + v * depth for c, v in zip(p, axis))
    rod(p, end(size * 0.18), size * 1.15, dark, 12, 0.0007)
    rod(end(size * 0.15), end(size * 0.65), size * 0.81, steel, 6, 0.0008)


def bearing(p, half_width, radius):
    x, y, z = p
    rod((x - half_width, y, z), (x + half_width, y, z), radius, dark)
    for s in (-1, 1):
        rod((x + s * (half_width - 0.009), y, z),
            (x + s * (half_width + 0.005), y, z), radius * 0.83, steel)
        rod((x + s * (half_width + 0.004), y, z),
            (x + s * (half_width + 0.008), y, z), radius * 0.43, black, 12)


def text(value, p, size, material, front=False):
    bpy.ops.object.text_add(location=xyz(p), rotation=(math.pi / 2, 0, math.pi if front else 0))
    obj = bpy.context.object
    obj.data.body = value
    obj.data.align_x = "CENTER"
    obj.data.size = size
    obj.data.resolution_u = 3
    bpy.ops.object.convert(target="MESH")
    finish(bpy.context.object, material)


def joint(name, rest):
    # Join by pivot so the exporter creates one mesh node with material primitives.
    bpy.ops.object.select_all(action="DESELECT")
    for obj in parts:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    bpy.ops.object.join()
    obj = bpy.context.object
    obj.name = name
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    obj.location = xyz(rest)
    parts.clear()


bpy.ops.wm.read_factory_settings(use_empty=True)
parts = []
paint = pbr("Porcelain powder coat", (0.67, 0.61, 0.46), 0.18, 0.47)
orange = pbr("Safety amber enamel", (0.68, 0.225, 0.049), 0.28, 0.4)
steel = pbr("Brushed stainless hardware", (0.38, 0.43, 0.46), 0.82, 0.32)
dark = pbr("Anodized structural alloy", (0.085, 0.111, 0.117), 0.68, 0.37)
black = pbr("Graphite rubber and composite", (0.027, 0.035, 0.037), 0.12, 0.64)
glass = pbr("Smoked optical glass", (0.017, 0.08, 0.107), 0.55, 0.16)
cyan = pbr("Cyan status LED", (0.11, 0.68, 0.72), 0.18, 0.27, (0.1, 0.71, 0.83))

hip_y, waist_y, head_y = 0.989, 1.118, 1.646
shell([(-0.112, 0.163, -0.089, 0.085, 0.030), (-0.052, 0.215, -0.116, 0.112, 0.047),
       (0.085, 0.175, -0.105, 0.110, 0.038), (0.12, 0.104, -0.088, 0.083, 0.027)], dark)
box((0, 0.016, -0.118), (0.196, 0.106, 0.044), paint, 0.019)
box((0, 0.01, 0.12), (0.207, 0.086, 0.042), dark, 0.01)
for y in (0.09, 0.115, 0.14):
    rod((0, y - 0.012, 0), (0, y + 0.008, 0), 0.108, black)
for s in (-1, 1):
    bearing((s * 0.145, -0.007, 0), 0.067, 0.075)
    bolt((s * 0.064, 0.037, -0.14), (0, 0, -1))
joint("Pelvis", (0, hip_y, 0))

shell([(0.012, 0.105, -0.086, 0.105, 0.024), (0.129, 0.184, -0.149, 0.153, 0.038),
       (0.328, 0.248, -0.192, 0.149, 0.054), (0.453, 0.198, -0.122, 0.116, 0.052),
       (0.478, 0.123, -0.092, 0.091, 0.026)], dark, 0.013)
shell([(0.174, 0.128, -0.174, -0.098, 0.018), (0.291, 0.209, -0.209, -0.092, 0.032),
       (0.395, 0.185, -0.164, -0.086, 0.036), (0.431, 0.129, -0.137, -0.077, 0.024)], paint)
box((0, 0.266, -0.205), (0.139, 0.036, 0.026), black, 0.009)
box((0, 0.267, -0.219), (0.103, 0.009, 0.006), cyan, 0.002)
for i in range(4):
    box((0, 0.107 + 0.019 * i, -0.144 - 0.004 * i), (0.172, 0.009, 0.032), black, 0.003)
shell([(0.073, 0.133, 0.091, 0.214, 0.022), (0.163, 0.186, 0.094, 0.243, 0.031),
       (0.364, 0.184, 0.094, 0.231, 0.035), (0.424, 0.127, 0.078, 0.185, 0.035)], steel)
box((0, 0.265, 0.231), (0.273, 0.227, 0.075), orange, 0.024)
box((0, 0.297, 0.271), (0.207, 0.084, 0.011), dark, 0.007)
text("M–07", (0, 0.279, 0.278), 0.052, paint)
for y in (0.184, 0.207, 0.230):
    box((0, y, 0.271), (0.124, 0.009, 0.012), black, 0.004)
for s in (-1, 1):
    bolt((s * 0.152, 0.327, -0.191), (0, 0, -1))
    bolt((s * 0.107, 0.174, 0.265))
    bolt((s * 0.106, 0.349, 0.265))
    tube([(s * 0.103, 0.052, 0.084), (s * 0.196, 0.106, 0.108),
          (s * 0.219, 0.23, 0.135), (s * 0.174, 0.317, 0.172)], 0.015, black)
    box((s * 0.148, 0.259, 0.269), (0.018, 0.041, 0.015), cyan, 0.004)
rod((0, 0.453, 0), (0, 0.521, 0), 0.067, steel)
joint("Chest", (0, waist_y, 0))

shell([(-0.012, 0.076, -0.078, 0.068, 0.026), (0.047, 0.134, -0.125, 0.099, 0.036),
       (0.175, 0.151, -0.123, 0.106, 0.036), (0.234, 0.122, -0.083, 0.078, 0.033),
       (0.251, 0.090, -0.064, 0.061, 0.026)], paint)
box((0, 0.121, -0.112), (0.266, 0.102, 0.066), dark, 0.022)
box((0, 0.126, -0.146), (0.223, 0.071, 0.027), glass, 0.015)
for s in (-1, 1):
    x = s * 0.058
    rod((x, 0.13, -0.153), (x, 0.13, -0.166), 0.033, dark)
    rod((x, 0.13, -0.164), (x, 0.13, -0.176), 0.025, cyan)
    rod((x, 0.13, -0.175), (x, 0.13, -0.181), 0.014, glass)
    bolt((s * 0.107, 0.053, -0.115), (0, 0, -1), 0.007)
    rod((s * 0.133, 0.123, 0.011), (s * 0.170, 0.123, 0.011), 0.053, orange)
    rod((s * 0.166, 0.123, 0.011), (s * 0.179, 0.123, 0.011), 0.034, dark)
box((0, 0.094, 0.106), (0.114, 0.049, 0.022), dark, 0.008)
box((0, 0.098, 0.118), (0.071, 0.007, 0.007), cyan, 0.002)
rod((0.089, 0.216, 0.064), (0.104, 0.277, 0.079), 0.017, dark)
rod((0.104, 0.271, 0.077), (0.123, 0.340, 0.103), 0.0055, steel, 10, 0.001)
joint("Head", (0, head_y, 0))

for s, side in ((-1, "Left"), (1, "Right")):
    bearing((0, 0, 0), 0.075, 0.076)
    shell([(-0.418, 0.059, -0.059, 0.054, 0.019), (-0.335, 0.093, -0.102, 0.066, 0.033),
           (-0.105, 0.105, -0.107, 0.055, 0.025), (-0.058, 0.079, -0.069, 0.056, 0.022)], paint)
    rod((s * 0.053, -0.078, 0.062), (s * 0.053, -0.304, 0.062), 0.023, dark)
    rod((s * 0.053, -0.299, 0.062), (s * 0.043, -0.448, 0.025), 0.012, steel)
    box((s * 0.083, -0.189, 0.031), (0.055, 0.101, 0.068), orange, 0.013)
    for y in (-0.122, -0.335):
        bolt((0, y, -0.102), (0, 0, -1))
    joint(side + "Thigh", (s * 0.146, hip_y, 0))

    bearing((0, 0, 0), 0.089, 0.069)
    box((0, -0.049, -0.065), (0.139, 0.138, 0.082), orange, 0.021)
    rod((0, -0.077, 0.031), (0, -0.419, 0.022), 0.052, dark)
    shell([(-0.364, 0.051, -0.048, 0.034, 0.019), (-0.29, 0.077, -0.084, 0.037, 0.019),
           (-0.151, 0.088, -0.091, 0.043, 0.023), (-0.115, 0.069, -0.076, 0.038, 0.020)], paint)
    for x in (-0.037, 0.037):
        rod((x, -0.066, 0.043), (x, -0.282, 0.066), 0.018, steel)
        rod((x, -0.281, 0.067), (x, -0.425, 0.026), 0.012, dark)
    bolt((0, -0.063, -0.105), (0, 0, -1))
    joint(side + "Shin", (s * 0.146, hip_y - 0.459, 0))

    bearing((0, 0, 0), 0.066, 0.046)
    shell([(-0.087, 0.083, -0.215, 0.114, 0.038), (-0.059, 0.091, -0.219, 0.114, 0.034),
           (0.007, 0.075, -0.146, 0.085, 0.026)], dark)
    shell([(-0.053, 0.082, -0.214, -0.104, 0.022), (-0.024, 0.08, -0.195, -0.101, 0.021),
           (0.008, 0.060, -0.139, -0.094, 0.015)], paint, 0.004)
    for z in (-0.176, -0.124, -0.066, -0.008, 0.053, 0.095):
        box((0, -0.088, z), (0.155 if z < 0.08 else 0.126, 0.016, 0.023), black, 0.004)
    box((0, -0.035, 0.113), (0.084, 0.021, 0.011), orange, 0.003)
    joint(side + "Foot", (s * 0.146, 0.096, 0))

    bearing((0, 0, 0), 0.094, 0.086)
    shell([(-0.235, 0.058, -0.059, 0.049, 0.018), (-0.168, 0.076, -0.076, 0.058, 0.019),
           (-0.057, 0.092, -0.087, 0.068, 0.021), (0.037, 0.073, -0.065, 0.056, 0.024)], orange)
    box((s * 0.081, -0.122, 0), (0.028, 0.071, 0.088), paint, 0.011)
    rod((0, -0.178, 0.023), (0, -0.293, 0.015), 0.036, dark)
    bolt((s * 0.085, -0.101, 0.02), (s, 0, 0), 0.008)
    joint(side + "UpperArm", (s * 0.269, waist_y + 0.381, 0))

    bearing((0, 0, 0), 0.065, 0.057)
    shell([(-0.217, 0.052, -0.053, 0.048, 0.015), (-0.151, 0.071, -0.068, 0.061, 0.020),
           (-0.056, 0.076, -0.077, 0.071, 0.022), (-0.028, 0.055, -0.052, 0.050, 0.012)], paint)
    box((s * 0.062, -0.112, 0.015), (0.04, 0.102, 0.084), dark, 0.012)
    box((s * 0.084, -0.112, 0.015), (0.009, 0.028, 0.034), cyan, 0.003)
    rod((0, -0.2, 0), (0, -0.265, 0), 0.041, steel)
    joint(side + "Forearm", (s * 0.269, waist_y + 0.381 - 0.292, 0))

    box((0, -0.047, 0.0), (0.10, 0.094, 0.067), dark, 0.012)
    box((s * 0.036, -0.049, 0.004), (0.039, 0.069, 0.058), paint, 0.011)
    for z in (-0.025, 0.0, 0.025):
        box((-s * 0.003, -0.099, z), (0.037, 0.048, 0.019), steel, 0.006)
        box((-s * 0.018, -0.123, z), (0.031, 0.026, 0.017), black, 0.005)
    box((-s * 0.051, -0.064, -0.027), (0.030, 0.044, 0.025), steel, 0.007)
    joint(side + "Hand", (s * 0.269, waist_y + 0.381 - 0.292 - 0.253, 0))

output = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
bpy.ops.export_scene.gltf(filepath=str(output), export_format="GLB", export_animations=False,
                          export_yup=True, export_materials="EXPORT")
