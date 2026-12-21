#version 330
uniform mat4 viewProj;
uniform vec3 camera;
uniform sampler2D landscape, snow, footprints;
uniform vec2 footprintCenter;
uniform float footprintDecay;
#include "biome_terrain.glsl"

in vec2 in_local;
in float in_cell;
in vec2 in_stitch;

out vec3 vWorldPos;
out float vDepth;
out float vMark;
out float vMacroH;

float sampleMark(vec2 p){
    vec2 q = (p - footprintCenter) / 32. + .5;
    if(any(lessThan(q, vec2(.01))) || any(greaterThan(q, vec2(.99)))) return 0.;
    return textureLod(footprints, q, 0.).r * footprintDecay;
}

float vertexHeight(vec2 p, out float m, out float macro){
    macro = biomeMacroHeight(p, biomeId);
    float micro = textureLod(snow, p / 32., 0.).r * .28;
    float dist = length(p - camera.xz);
    float microFade = 1. - smoothstep(140., 420., dist);
    m = dist < 28. ? sampleMark(p) : 0.;
    // Keep Frozen Lake bed strictly beneath LAKE_LEVEL so the ice sheet renders cleanly on top
    float iceMask = biomeId == 1 ? smoothstep(lakeLevel() - .15, lakeLevel() + .55, macro) : 1.;
    return macro + micro * microFade * iceMask - m * .115 * iceMask;
}

void main(){
    float snap = in_cell * 2.0;
    vec2 origin = floor(camera.xz / snap) * snap;
    vec2 xz = origin + in_local;
    float m, macro;
    float y = vertexHeight(xz, m, macro);
    // Subtle downward collar on overlapped outer-ring vertices eliminates seams & Z-fighting
    if(in_stitch.x < -0.0001) y += in_stitch.x;
    vec3 wp = vec3(xz.x, y, xz.y);
    vWorldPos = wp;
    vDepth = length(wp - camera);
    vMark = m;
    vMacroH = macro;
    gl_Position = viewProj * vec4(wp, 1.0);
}
