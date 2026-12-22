#version 330
uniform sampler2D landscape, snow;
uniform float camGroundY;
#include "biome_terrain.glsl"
#include "sky_common.glsl"

in vec3 vWorldPos;
in float vDepth;

layout(location=0) out vec4 frag;
layout(location=1) out float sceneDepth;

// Crisp glacial fracture crack network via ridged value noise
float crackPattern(vec2 p){
    float a = abs(valueNoise(p * 0.34) - 0.5) * 2.0;
    float b = abs(valueNoise(p * 0.78 + vec2(11.3, -7.1)) - 0.5) * 2.0;
    float c1 = 1. - smoothstep(0.0, 0.032, a);
    float c2 = 1. - smoothstep(0.0, 0.026, b);
    return max(c1, c2 * 0.62);
}

void main(){
    vec3 p = vWorldPos;
    vec3 rd = normalize(p - camera);
    float dist = vDepth;
    float detail = 1. - smoothstep(18., 130., dist);

    // Subtle micro-rippled frozen ice normal
    vec2 iceSlope = (vec2(n2(p.xz * 24.), n2(p.xz * 24. + 83.)) - 0.5) * 0.038 * detail;
    vec3 n = normalize(vec3(-iceSlope.x, 1.0, -iceSlope.y));

    // Parallax internal depth layers (refracted inside solid glacial black ice, IOR ~1.31)
    vec3 refr = refract(rd, n, 1.0 / 1.31);
    vec2 step1 = p.xz + refr.xz * (0.20 / max(abs(refr.y), 0.25));
    vec2 step2 = p.xz + refr.xz * (0.62 / max(abs(refr.y), 0.25));

    float crackTop = crackPattern(p.xz);
    float crackDeep = crackPattern(step1 + vec2(3.7, 1.9));
    float crackDeeper = crackPattern(step2 * 0.72 + vec2(-9.2, 5.4));

    // Frozen methane/air-bubble pockets suspended beneath the polished black-ice surface
    float bubbles1 = smoothstep(0.75, 0.90, valueNoise(step1 * 4.8)) * smoothstep(0.42, 0.74, n2(p.xz * 18.));
    float bubbles2 = smoothstep(0.78, 0.92, valueNoise(step2 * 3.5 + 14.1));

    // Shoreline shallow milky ice transition
    float bedH = biomeMacroHeight(p.xz, 1);
    float waterDepth = max(0.0, lakeLevel() - bedH);
    float shoreFrost = 1. - smoothstep(0.05, 0.95, waterDepth);

    // Graceful wind-streaked anisotropic snow ribbons across wide expanses of clear black ice!
    vec2 windUV = vec2(p.x * 0.014 + p.z * 0.006, p.z * 0.052 - p.x * 0.018);
    float ribbon = valueNoise(windUV) * 0.65 + valueNoise(windUV * 2.4 + vec2(4.1, -2.7)) * 0.35;
    float fineDrift = n2(vec2(p.x * 3.5, p.z * 11.0));
    float driftPatch = smoothstep(0.68, 0.85, ribbon * 0.78 + fineDrift * 0.30);
    driftPatch = clamp(driftPatch * (1. - rain * 0.72) + shoreFrost * 0.70, 0.0, 1.0);

    vec3 keyDir = daylight > .1 ? sun : moonDir;
    float shadow = sampleShadow(p, n, keyDir) * cloudShadowFactor(p.xz);
    vec3 amb = ambientSkyColor();
    vec3 keyCol = sunlightColor() * max(dot(n, sun), 0.) * shadow + moonlightColor() * max(dot(n, moonDir), 0.) * shadow;

    // Deep glacial teal-black body + luminous white internal fracture planes & bubbles
    vec3 deepIce = mix(vec3(0.022, 0.058, 0.095), vec3(0.075, 0.175, 0.245), clamp(shoreFrost * 0.75 + 0.16, 0., 1.));
    vec3 crackCol = vec3(0.72, 0.86, 0.98) * (crackTop * 0.85 + crackDeep * 0.55 + crackDeeper * 0.32);
    vec3 bubbleCol = vec3(0.68, 0.82, 0.96) * (bubbles1 * 0.42 + bubbles2 * 0.25);
    vec3 iceBody = (deepIce + crackCol * 0.62 + bubbleCol * 0.38) * (amb * 1.45 + keyCol * 0.85);

    // Crisp mirror-black Fresnel reflection of sky, stars, Belt of Venus & Polar Night aurora!
    vec3 reflDir = reflect(rd, n);
    vec3 skyRefl = fullSkyColorRefl(reflDir);
    float aurMirror = 1.0 + 0.36 * auroraStrength * (1. - overcast * 0.88) * (1. - daylight);
    float fres = 0.06 + 0.94 * pow(1. - max(dot(n, -rd), 0.), 3.8);
    float gloss = 1. - driftPatch * 0.86;
    vec3 col = mix(iceBody, skyRefl * aurMirror * (0.80 + 0.24 * shadow), clamp(fres * gloss * 0.92, 0.06, 0.90));

    // Specular ice gleam from Sun / Moon
    vec3 halfV = normalize(keyDir - rd);
    col += (sunlightColor() * 0.45 + moonlightColor() * 0.95) * pow(max(dot(n, halfV), 0.), 140.) * gloss * shadow;

    // Blend snowdrift patches resting on top of the ice
    vec3 snowCol = vec3(0.84, 0.91, 0.98) * (amb + keyCol);
    col = mix(col, snowCol, driftPatch * 0.90);
    // Player pale-green vision aura illuminating the black ice & frost around your feet in Red Tree darkness!
    col += mix(vec3(0.32, 0.44, 0.50), vec3(0.86, 0.92, 0.96), driftPatch) * playerGreenAura(p, n);

    // Rain splash ripples on exposed ice
    if(rain > 0.01 && dist < 45.){
        vec2 cell = floor(p.xz * 3.5);
        vec2 jit = vec2(h21(cell + 1.7), h21(cell + 8.3)) - .5;
        // Ring radius stays under the nearest cell edge (.5 - jitter) so it never clips into square seams.
        vec2 off = fract(p.xz * 3.5) - .5 - jit * .36;
        float tick = fract(time * 2.1 + h21(cell));
        float drI = (length(off) - tick * .30) / (.03 + tick * .02);
        float ring = exp(-drI * drI);
        float splash = ring * (1. - tick) * (1. - tick) * step(.42, h21(cell + 13.));
        col += vec3(.20, .27, .34) * splash * rain * (1. - driftPatch) * detail;
    }

    // Unified aerial haze + ice fog
    vec3 haze = computeHaze(rd);
    float fog = fogDensity(dist, camera.y - camGroundY, 0.0);
    col = mix(col, haze, fog);

    frag = vec4(col, 1.);
    sceneDepth = dist;
}
