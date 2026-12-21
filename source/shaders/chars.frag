#version 330
uniform sampler2D charTex, landscape;
uniform float camGroundY;
#include "biome_terrain.glsl"
#include "sky_common.glsl"

in vec3 vWorldPos;
in vec3 vNormal;
in vec2 vUV;
in float vDepth;

layout(location=0) out vec4 frag;
layout(location=1) out float sceneDepth;

void main(){
    vec3 p = vWorldPos;
    vec3 n = normalize(vNormal);
    vec3 rd = normalize(p - camera);
    float dist = vDepth;

    // Authentic crisp PSX character texture color
    vec3 albedo = texture(charTex, vUV).rgb;
    albedo = pow(max(albedo, vec3(0.0)), vec3(2.05));

    vec3 keyDir = daylight > .1 ? sun : moonDir;
    float shadow = sampleShadow(p, n, keyDir) * cloudShadowFactor(p.xz);
    float ndlSun = max(dot(n, sun), 0.0);
    float ndlMoon = max(dot(n, moonDir), 0.0);

    vec3 amb = ambientSkyColor() * 1.15;
    vec3 sunLit = sunlightColor() * ndlSun * shadow;
    vec3 moonLit = moonlightColor() * ndlMoon * shadow;

    // Cold rain gently darkens soaked clothing fabric & gives subtle wet sheen
    float dryInterior = (biomeId == 3 && abs(p.x) < 4.85 && p.z > -4.15 && p.z < 5.65) ? 1.0 : 0.0;
    float exposedRain = rain * (1.0 - dryInterior);
    albedo *= 1.0 - exposedRain * 0.24;

    vec3 col = albedo * (amb + sunLit + moonLit);
    // Warm Timber Outpost lantern + player pale light-green aura during Red Tree darkness!
    col += albedo * (lanternContribution(p, n) + playerGreenAura(p, n));

    // Unified aerial haze & pitch-black Red Tree fog
    vec3 haze = computeHaze(rd);
    float fog = fogDensity(dist, camera.y - camGroundY, max(0.0, p.y - walkableHeight(p.xz, biomeId)));
    col = mix(col, haze, fog);

    frag = vec4(col, 1.0);
    sceneDepth = dist;
}
