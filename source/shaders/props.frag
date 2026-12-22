#version 330
uniform sampler2D landscape;
uniform float camGroundY;
#include "biome_terrain.glsl"
#include "sky_common.glsl"

in vec3 vWorldPos;
in vec3 vNormal;
in float vSnow;
in float vMat;
in vec3 vColor;
in float vDepth;
in float vTint;

layout(location=0) out vec4 frag;
layout(location=1) out float sceneDepth;

void main(){
    vec3 p = vWorldPos;
    vec3 n = normalize(vNormal);
    vec3 rd = normalize(p - camera);
    float dist = vDepth;

    // Emissive warm lantern glass, glowing hearth embers, and vintage brass radio dial (mat == 4)
    if(vMat > 3.5 && vMat < 4.5){
        float flicker = 0.90 + 0.10 * sin(time * 7.3 + sin(time * 13.7 + p.x * 5.0));
        vec3 glow = vColor * 4.8 * flicker * max(0.38, lanternIntensity) * (1.0 - redTreeDark * 0.90);
        vec3 haze = computeHaze(rd);
        float fog = fogDensity(dist, camera.y - camGroundY, max(0., p.y - walkableHeight(p.xz, biomeId)));
        frag = vec4(mix(glow, haze, fog * 0.65), 1.);
        sceneDepth = dist;
        return;
    }

    // Subtle procedural micro-texture per material (bark/wood grain, rock speckles, pine needle noise)
    float tex = n2(p.xz * 26. + p.y * 19.);
    float fine = n2(p.xz * 95. - p.y * 42.);
    vec3 baseCol = vColor * (0.86 + 0.28 * vTint);

    if(vMat < 0.5){
        // Boreal spruce/pine foliage with natural hue variation
        baseCol *= mix(vec3(0.82, 0.94, 0.88), vec3(1.12, 1.05, 0.92), vTint) * (0.78 + 0.44 * tex);
    } else if(vMat < 1.5){
        // Bark / weathered timber planks with horizontal/vertical grain
        float grain = n2(vec2(p.x * 14. + p.z * 14., p.y * 42.));
        baseCol *= (0.72 + 0.48 * grain) * (0.85 + 0.30 * fine);
    } else if(vMat < 2.5){
        // Angular granite/basalt rock with speckled quartz/lichen tones
        baseCol *= (0.70 + 0.56 * tex) * (0.85 + 0.30 * fine);
    } else if(vMat < 3.5){
        // Pure thick snow blanket (Timber Outpost roof)
        baseCol = vec3(0.92, 0.95, 1.0);
    } else {
        // Multi-shade uncanny Red Tree needles: rich dark oxblood/wine shadows -> deep garnet -> arterial crimson tips!
        float clump = n2(p.xz * 7.5 + p.y * 5.2);
        float mottle = clamp(tex * 0.55 + fine * 0.25 + clump * 0.20, 0.0, 1.0);
        float underShade = smoothstep(-0.35, 0.55, n.y);
        // Hue shifts between bruised dark-burgundy shadows and richer blood-crimson highlights
        vec3 darkOx = vColor * vec3(0.40, 0.28, 0.46);
        vec3 vividCrim = vColor * vec3(1.22, 0.94, 0.88);
        baseCol = mix(darkOx, vividCrim, smoothstep(0.18, 0.86, mottle * 0.72 + underShade * 0.28));
    }

    // Snow accumulation clinging to upward-facing tree boughs, boulders (NEVER on the Red Tree mat >= 4.5!)
    float snowNoise = smoothstep(0.28, 0.74, vSnow * 0.88 + tex * 0.36);
    float snowAmt = (vMat > 4.5) ? 0.0 : clamp(snowNoise * (1. - rain * 0.62), 0., 1.);
    if(vMat > 2.5 && vMat < 3.5) snowAmt = 1.0;

    vec3 keyDir = daylight > .1 ? sun : moonDir;
    float shadow = sampleShadow(p, n, keyDir) * cloudShadowFactor(p.xz);

    float ndlSun = max(dot(n, sun), 0.);
    float ndlMoon = max(dot(n, moonDir), 0.);
    // Subtle vertical ambient occlusion near tree bases & under eaves
    float groundY = walkableHeight(p.xz, biomeId);
    float baseAO = clamp(0.58 + 0.42 * smoothstep(-0.2, 3.2, p.y - groundY), 0.52, 1.0);
    if(vMat > 0.5 && vMat < 1.5) baseAO = mix(baseAO, 0.85, 0.35);

    vec3 amb = ambientSkyColor() * baseAO;
    vec3 sunLit = sunlightColor() * ndlSun * shadow;
    vec3 moonLit = moonlightColor() * ndlMoon * shadow;

    // Keep the sheltered Timber Outpost cabin interior DRY during Cold Rain!
    float dryInterior = (biomeId == 3 && abs(p.x) < 4.85 && p.z > -4.15 && p.z < 5.65 && p.y < groundY + 3.45) ? 1.0 : 0.0;
    float exposedRain = rain * (1.0 - dryInterior);

    // Snow cap color with cool cyan-blue shadow SSS
    vec3 snowCol = mix(vec3(0.76, 0.87, 1.0), vec3(0.98, 0.96, 0.93), clamp(ndlSun * shadow + ndlMoon * shadow * 0.6, 0., 1.));
    vec3 albedo = mix(baseCol, snowCol, snowAmt);
    // Cold Rain richly darkens soaked bark, exterior cedar timber, and wet granite
    albedo *= 1. - exposedRain * (1. - snowAmt) * 0.38;

    vec3 col = albedo * (amb * 1.05 + sunLit + moonLit);

    // Translucent rim backlight through pine boughs & snow pillows looking toward sun
    if(vMat < 0.5 || snowAmt > 0.4){
        float rim = pow(max(dot(rd, sun), 0.), 6.) * (0.35 + 0.65 * shadow);
        vec3 rimCol = mix(vec3(0.18, 0.24, 0.10), vec3(0.26, 0.15, 0.07), snowAmt);
        col += rimCol * rim * daylight * (1. - overcast * 0.85);
    }

    // Realistic rain-soaked Fresnel sky sheen & damp specular ONLY on exposed exterior surfaces!
    if(exposedRain > 0.01){
        float wetMask = exposedRain * (1.0 - snowAmt * 0.65);
        float fres = pow(1.0 - max(dot(n, -rd), 0.0), 4.0);
        float upWet = smoothstep(-0.15, 0.65, n.y);
        col = mix(col, amb * 1.25 + vec3(0.05, 0.07, 0.09), wetMask * fres * (0.18 + 0.22 * upWet));
        vec3 halfV = normalize(keyDir - rd);
        float spec = pow(max(dot(n, halfV), 0.), 64.) * (0.15 + 0.85 * shadow) * upWet;
        col += (sunlightColor() * 0.12 + vec3(0.10, 0.14, 0.18)) * spec * wetMask;
    }

    // Dynamic warm amber lantern illumination + glowing campfire hearth bounce + player pale-green vision aura!
    col += albedo * (lanternContribution(p, n) + playerGreenAura(p, n));
    // Red Tree keeps deep dark-oxblood contrast in daylight/rain (never flat washed-out salmon!)
    // while looming with an eerie multi-tone blood-crimson presence in pitch darkness
    if(vMat > 4.5){
        float rtRim = pow(1.0 - max(dot(n, -rd), 0.0), 2.5);
        float rtVein = smoothstep(0.28, 0.82, tex * 0.6 + fine * 0.4);
        // Subtle natural saturation lift scaled by albedo so dark shadows STAY dark burgundy/oxblood!
        col += albedo * vec3(0.26, 0.015, 0.022) * (0.30 + 0.70 * rtVein) * (1.0 - redTreeDark * 0.5);
        // Ominous deep blood-crimson dark-mode loom (stronger on rim & outer tips, preserving inner shadow depth)
        col += (albedo * 0.85 + vec3(0.14, 0.008, 0.012) * rtRim) * vec3(1.35, 0.14, 0.18) * redTreeDark * (0.35 + 0.65 * rtVein);
    }
    if(biomeId == 3 && redTreeDark < 0.95){
        vec3 hearthPos = vec3(0.0, groundY + 0.52, 3.35);
        vec3 toH = hearthPos - p;
        float hd2 = dot(toH, toH) + 0.32;
        if(hd2 < 42.0){
            vec3 hdir = toH * inversesqrt(hd2);
            float hflk = 0.86 + 0.14 * sin(time * 9.3 + sin(time * 16.1 + p.x * 3.0));
            float hwrap = clamp(dot(n, hdir) * 0.65 + 0.35, 0.0, 1.0);
            col += albedo * vec3(1.0, 0.42, 0.10) * (1.85 * hflk * hwrap / (1.0 + hd2 * 0.55)) * (1.0 - redTreeDark * 0.90);
        }
    }

    // Unified aerial haze + local valley ice fog
    vec3 haze = computeHaze(rd);
    float fog = fogDensity(dist, camera.y - camGroundY, max(0., p.y - groundY));
    col = mix(col, haze, fog);

    frag = vec4(col, 1.);
    sceneDepth = dist;
}
