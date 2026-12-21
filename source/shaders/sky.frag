#version 330
uniform vec2 resolution;
uniform mat3 basis;
uniform float tanHalfFov;
in vec2 uv;
layout(location=0) out vec4 frag;
layout(location=1) out float sceneDepth;
#include "sky_common.glsl"

void main(){
    vec2 q = uv * 2. - 1.;
    q.x *= resolution.x / resolution.y;
    vec3 rd = normalize(basis * vec3(q * tanHalfFov, 1.));
    frag = vec4(fullSkyColor(rd), 1.);
    sceneDepth = 10000.;
}
