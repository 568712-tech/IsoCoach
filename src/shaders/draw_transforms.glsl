struct DrawTransform {
    mat4 model;
    vec4 normalAndColor[3];
    uint lightMask;
};

layout(std430, set = 0, binding = 1) readonly buffer DrawTransforms {
    DrawTransform objects[];
};
