#version 330
uniform sampler2D landscape, snow, footprints;
uniform vec2 footprintCenter;
uniform float footprintDecay;
uniform float camGroundY;
#include "biome_terrain.glsl"
#include "sky_common.glsl"

in vec3 vWorldPos;
in float vDepth;
in float vMark;
in float vMacroH;

layout(location=0) out vec4 frag;
layout(location=1) out float sceneDepth;

float sampleMarkF(vec2 p){
    vec2 q = (p - footprintCenter) / 32. + .5;
    if(any(lessThan(q, vec2(.01))) || any(greaterThan(q, vec2(.99)))) return 0.;
    return textureLod(footprints, q, 0.).r * footprintDecay;
}

float heightOnly(vec2 p){
    return biomeMacroHeight(p, biomeId);
}

void main(){
    vec3 p = vWorldPos;
    vec3 rd = normalize(p - camera);
    float dist = vDepth;
    float detail = 1. - smoothstep(22., 115., dist);

    // Analytic finite-difference macro slope (step scales gently with distance for zero aliasing)
    float eps = clamp(dist * 0.0045, 0.25, 6.0);
    float hx1 = heightOnly(p.xz + vec2(eps, 0.));
    float hx0 = heightOnly(p.xz - vec2(eps, 0.));
    float hz1 = heightOnly(p.xz + vec2(0., eps));
    float hz0 = heightOnly(p.xz - vec2(0., eps));
    vec2 slope = vec2(hx1 - hx0, hz1 - hz0) / (2. * eps);

    // Snow sastrugi micro-normal & detail height
    vec4 m = textureLod(snow, p.xz / 32., clamp(log2(max(dist * .018, 1.)), 0., 4.));
    slope += m.gb * detail * .28;

    float footprint = dist < 34. ? sampleMarkF(p.xz) : 0.;
    vec2 imprintSlope = vec2(0.);
    if(dist < 34.){
        float fe = .045;
        imprintSlope = vec2(
            sampleMarkF(p.xz + vec2(fe, 0.)) - sampleMarkF(p.xz - vec2(fe, 0.)),
            sampleMarkF(p.xz + vec2(0., fe)) - sampleMarkF(p.xz - vec2(0., fe))
        ) / (2. * fe);
        slope -= imprintSlope * .13;
    }

    vec2 grainN = vec2(n2(p.xz * 1200.), n2(p.xz * 1200. + 137.)) - .5;
    vec3 n = normalize(vec3(-slope.x - grainN.x * .20 * detail, 1., -slope.y - grainN.y * .20 * detail));

    // Steep alpine cliffs & high mountain ridges expose dark slate/granite rock
    float steepness = 1. - n.y;
    float rockMask = smoothstep(0.24, 0.44, steepness + smoothstep(35., 180., p.y) * 0.14);
    float rockNoise = n2(p.xz * 18. + p.y * 0.4);
    vec3 rockAlbedo = mix(vec3(0.14, 0.16, 0.19), vec3(0.26, 0.27, 0.30), rockNoise);

    // Key directional light (Sun during day/twilight, Moon at night) + real shadow map + synced cloud shadows!
    vec3 keyDir = daylight > .1 ? sun : moonDir;
    float cShadow = cloudShadowFactor(p.xz);
    float shadow = sampleShadow(p, n, keyDir) * cShadow;

    float ndlSun = max(dot(n, sun), 0.);
    float ndlMoon = max(dot(n, moonDir), 0.);
    float ao = clamp(.92 + m.r * 1.45, .72, 1.);
    float horizonAO = clamp(1. - length(slope) * .28, .68, 1.);

    // Physically inspired snow shading: luminous high albedo + cool glacial cyan-blue SSS in shadows
    vec3 sunLit = sunlightColor() * ndlSun * shadow;
    vec3 moonLit = moonlightColor() * ndlMoon * shadow;
    vec3 amb = ambientSkyColor() * ao * horizonAO;
    // Subsurface scatter warms grazing snow lightly and tints deep snow shadows cool ice-blue
    vec3 snowAlbedo = mix(vec3(0.78, 0.88, 1.00), vec3(0.98, 0.96, 0.94), clamp(ndlSun * shadow + ndlMoon * shadow * 0.6, 0., 1.));
    vec3 surfAlbedo = mix(snowAlbedo, rockAlbedo, rockMask);

    vec3 col = surfAlbedo * (amb + sunLit + moonLit);
    // Warm forward subsurface scatter when looking toward low sun across snow crests
    float back = pow(max(dot(rd, sun), 0.), 9.) * (1. - rockMask);
    col += vec3(.22, .11, .045) * back * shadow * daylight * (1. - overcast * .85) * (.3 + ndlSun);

    // Warm dynamic lantern glow (Timber Outpost) + player pale-green vision aura during Red Tree darkness!
    col += surfAlbedo * (lanternContribution(p, n) + playerGreenAura(p, n));

    // Compressed footprints expose dense blue-shadowed snow & bright displaced rims
    float compression = smoothstep(.10, .80, footprint) * (1. - rockMask);
    float lip = clamp(length(imprintSlope) * .085, 0., .24) * (1. - compression) * (1. - rockMask);
    col *= 1. - compression * (.34 + rain * .16);
    col += amb * vec3(0.85, 0.94, 1.08) * lip * 1.65;

    // Cold rain / thaw: darkened soaked snow slush, reflective puddle sheen, & concentric splash rings
    if(rain > .005){
        float hollowWet = smoothstep(.46, .74, n2(p.xz * 4.5));
        float wet = rain * clamp(.28 + compression * .74 + hollowWet * .48, 0., 1.) * (1. - rockMask * .35);
        col *= 1. - wet * .32;
        vec3 reflTint = mix(vec3(.11, .15, .20), computeHaze(reflect(rd, n)), .52);
        float fres = .02 + .98 * pow(1. - max(dot(n, -rd), 0.), 4.5);
        col = mix(col, reflTint, wet * clamp(fres * .62, .03, .50));
        vec3 halfV = normalize(keyDir - rd);
        col += vec3(.22, .27, .32) * pow(max(dot(n, halfV), 0.), 110.) * wet * (0.35 + 0.65 * shadow);
        // Multi-ring raindrop splash ripples on wet puddles & tracks
        if(dist < 42.){
            vec2 cell = floor(p.xz * 3.4);
            vec2 jit = vec2(h21(cell + 3.1), h21(cell + 7.7)) - .5;
            vec2 off = fract(p.xz * 3.4) - .5 - jit * .52;
            float tick = fract(time * 2.15 + h21(cell));
            float r = length(off);
            float ring1 = exp(-pow((r - tick * .36) / .016, 2.));
            float ring2 = exp(-pow((r - max(0., tick - 0.16) * .30) / .015, 2.)) * step(0.16, tick) * 0.55;
            float splash = (ring1 + ring2) * (1. - tick) * step(.58, h21(cell + 11.));
            col += vec3(.14, .19, .24) * splash * wet * detail;
        }
    }

    // View-dependent dynamic micro-crystal snow sparkle (crisp sparse diamond glints, never noisy!)
    if(dist < 32. && rockMask < 0.5 && rain < 0.7){
        vec2 scell = floor(p.xz * 22.0);
        vec3 facet = normalize(vec3(h21(scell) - .5, 0.65 + h21(scell + 19.3) * 0.5, h21(scell + 41.7) - .5));
        vec3 halfSpark = normalize(keyDir - rd);
        float glint = pow(max(dot(facet, halfSpark), 0.), 96.0);
        float sparkleMask = step(0.84, h21(scell + 73.1));
        vec3 sparkCol = mix(vec3(.52, .70, 1.05), vec3(1.35, 1.12, .85), daylight);
        float glintStrength = (1. - overcast * .88) * (1. - rain) * (1. - redTreeDark) * shadow * detail * (1. - rockMask);
        col += sparkCol * glint * sparkleMask * glintStrength * (0.65 + 0.85 * daylight);
    }

    // Wind-polished icy crust sheen
    float crust = smoothstep(.48, .74, n2(p.xz * 7.)) * (1. - rockMask);
    float sheen = pow(max(dot(n, normalize(keyDir - rd)), 0.), 28.);
    col += mix(vec3(.045, .072, .12), vec3(.30, .24, .18), daylight) * sheen * crust * (1. - overcast * .75) * (1. - redTreeDark) * shadow;

    // Fine surface drifting granules
    float mobile = n2((p.xz - windTravel * .65) * 180.);
    col *= 1. + (mobile - .5) * .08 * (.20 + gust) * detail * (1. - crust * .65) * (1. - rockMask);

    // Unified aerial haze + local valley ice fog
    vec3 haze = computeHaze(rd);
    float fog = fogDensity(dist, camera.y - camGroundY, p.y - vMacroH);
    // Add gentle distance haze for distant mountain ridges (alpenglow in Blue Hour!)
    float peakGlow = smoothstep(55., 210., p.y) * exp(-pow((asin(clamp(sun.y,-1.,1.))*57.2958 + 3.2)/4.5, 2.)) * (1. - overcast);
    col += vec3(.22, .085, .075) * peakGlow * max(dot(n, normalize(vec3(sun.x, 0.18, sun.z))), 0.15);
    col = mix(col, haze, fog);

    frag = vec4(col, 1.);
    sceneDepth = dist;
}
