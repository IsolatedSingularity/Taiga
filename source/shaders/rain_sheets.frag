#version 330
uniform sampler2D depthMap, rainSheet, landscape;
uniform sampler3D cloudVolume;
uniform vec2 resolution, wind, windTravel;
uniform vec3 camera, outpostCenter, lanternPos;
uniform float time, rain, gust, daylight, lanternIntensity, redTreeDark;
#include "biome_terrain.glsl"

in vec3 vWorldPos;
in vec2 vUV;
in float vLayer;
in float vEyeDist;

out vec4 frag;

float outpostCovered(vec3 p){
    if(biomeId != 3) return 0.;
    vec3 q = p - outpostCenter;
    return (abs(q.x) < 5.35 && q.z > -4.65 && q.z < 6.25 && q.y < 5.15) ? 1. : 0.;
}

void main(){
    if(rain < 0.005) discard;
    float sceneD = texture(depthMap, gl_FragCoord.xy / resolution).r;
    // Soft depth occlusion against trees, rocks, cabin walls, and terrain!
    float depthVis = smoothstep(vEyeDist - 0.6, vEyeDist + 0.45, sceneD + 0.15);
    if(depthVis < 0.005) discard;

    // Cut cleanly at the ground surface & keep the Timber Outpost roof interior completely dry!
    float gH = walkableHeight(vWorldPos.xz, biomeId);
    float groundVis = smoothstep(-0.08, 0.45, vWorldPos.y - gH);
    float dryMask = 1.0 - outpostCovered(vWorldPos);
    if(groundVis * dryMask < 0.005) discard;

    // ---- Sweeping World-Space High- vs Low-Concentration Rain Squall Pockets ----
    // Moves physically across the landscape with windTravel so heavy downpour waves roll through lighter gaps!
    vec2 adv = vWorldPos.xz - windTravel * 1.45;
    float squallMacro = texture(cloudVolume, vec3(adv * 0.015, time * 0.022)).r;
    float squallDetail = texture(cloudVolume, vec3((vWorldPos.xz - windTravel * 2.05) * 0.042, 0.35 + time * 0.038)).g;
    // Strong contrast between dense concentrated rain bursts (1.45x) and light misty lulls (0.14x)!
    float concentration = mix(0.14, 1.48, smoothstep(0.24, 0.78, squallMacro * 0.68 + squallDetail * 0.32 + gust * 0.12));

    // Per-shell tiling & vertical scroll speeds matched to physical parallax depth (inner fast/sharp, outer vast/misty)
    float l = vLayer; // 0 (3.2m), 1 (7.5m), 2 (15m), 3 (28m)
    float uTile = (l < 0.5) ? 6.0 : ((l < 1.5) ? 11.0 : ((l < 2.5) ? 18.0 : 28.0));
    float vTile = (l < 0.5) ? 3.8 : ((l < 1.5) ? 5.2 : ((l < 2.5) ? 6.8 : 8.5));
    float scrollSpd = (l < 0.5) ? 2.45 : ((l < 1.5) ? 1.95 : ((l < 2.5) ? 1.50 : 1.15));

    // Dual counter-offset samples eliminate any visible UV tiling repetition!
    vec2 uvA = vec2(vUV.x * uTile + l * 0.37, vUV.y * vTile + time * scrollSpd + l * 0.19);
    vec2 uvB = vec2(vUV.x * uTile * 1.31 - l * 0.53 + 0.17, vUV.y * vTile * 0.86 + time * scrollSpd * 0.82);

    vec4 sA = texture(rainSheet, uvA);
    vec4 sB = texture(rainSheet, uvB);

    float streaks;
    float mistSheet;
    float layerWeight;
    if(l < 0.5){
        // Innermost close shell: crisp sparser clumped drops (subtle, never blocks vision!)
        streaks = sA.b * 0.72 + sB.g * 0.34;
        mistSheet = 0.0;
        layerWeight = 0.26;
    } else if(l < 1.5){
        // Near-mid shell: rich clumped rainfall bursts
        streaks = sA.g * 0.62 + sB.r * 0.45;
        mistSheet = sA.a * 0.032;
        layerWeight = 0.30;
    } else if(l < 2.5){
        // Mid-far shell: sweeping concentrated storm curtains
        streaks = sA.r * 0.58 + sB.g * 0.36;
        mistSheet = sA.a * sB.a * 0.085;
        layerWeight = 0.28;
    } else {
        // Outer storm sheet: soft atmospheric rain wall surging with squall pockets!
        streaks = sA.r * 0.35 + sB.r * 0.28;
        mistSheet = sA.a * sB.a * 0.16;
        layerWeight = 0.24;
    }

    // Smooth vertical fade near top/bottom cylinder rims so looking straight up/down has ZERO seam!
    float capFade = smoothstep(0.0, 0.12, vUV.y) * smoothstep(1.0, 0.82, vUV.y);
    float density = (streaks * concentration + mistSheet * (0.45 + 0.85 * concentration)) * layerWeight * capFade;

    // Realistic translucent overcast sky refraction + warm Outpost lantern volumetric backlight!
    vec3 baseCol = mix(vec3(0.28, 0.34, 0.42), vec3(0.64, 0.70, 0.77), daylight) * (1.0 - redTreeDark * 0.94);
    float lGlint = 0.0;
    if(lanternIntensity > 0.05){
        float ld = length(vWorldPos - lanternPos);
        lGlint = lanternIntensity * (1.0 - redTreeDark * 0.88) / (1.0 + 0.085 * ld * ld);
    }
    float auraVis = redTreeDark * smoothstep(22.0, 2.5, vEyeDist);
    vec3 col = baseCol + vec3(1.35, 0.78, 0.30) * lGlint * (0.45 + streaks * 0.95) + vec3(0.32, 0.95, 0.48) * auraVis * (0.35 + streaks * 0.75);

    float alpha = clamp(density * rain * depthVis * groundVis * dryMask * (1.0 + lGlint * 0.65), 0.0, 0.52);
    alpha *= (1.0 - redTreeDark * (1.0 - auraVis) * 0.88);
    if(alpha < 0.003) discard;
    frag = vec4(col, alpha);
}
