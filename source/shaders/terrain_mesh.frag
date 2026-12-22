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
        float rainWet = rain * (1. - rockMask * .35);
        float hollowWet = smoothstep(.42, .72, n2(p.xz * 3.2));
        // Rain on snow reads as saturated grey slush everywhere, wettest in tracks and hollows.
        float wet = rainWet * clamp(.58 + compression * .42 + hollowWet * .34, 0., 1.);
        // Standing meltwater collects in gentle low-slope patches.
        float pud = rainWet * smoothstep(.50, .70, n2(p.xz * .85 + 11.7)) * (1. - smoothstep(.08, .34, length(slope)));
        col *= 1. - wet * .30;
        col = mix(col, col * vec3(.80, .87, .96), wet * .55);

        // Raindrop impact ripples. Everything is kept in cell units and the radius stays below the
        // nearest cell edge (.5 - jitter), so rings never clip into visible square seams.
        vec2 tilt = vec2(0.);
        float ripGlint = 0.;
        float ripWeight = max(pud, wet * .45);
        if(dist < 38. && ripWeight > .02){
            for(int layer = 0; layer < 2; layer++){
                float S = layer == 0 ? 2.6 : 3.9;
                vec2 q = p.xz * S + (layer == 0 ? vec2(0.) : vec2(.37, .71));
                vec2 cell = floor(q);
                vec2 jit = vec2(h21(cell + 3.1 + float(layer) * 9.), h21(cell + 7.7 + float(layer) * 5.)) - .5;
                vec2 off = fract(q) - .5 - jit * .36;
                float period = .5 + h21(cell + 21.) * .45;
                float tick = fract(time / period + h21(cell));
                float r = length(off);
                float rad = tick * .30;
                float w = .030 + tick * .02;
                float ringA = exp(-pow((r - rad) / w, 2.));
                float ringB = exp(-pow((r - max(0., tick - .22) * .26) / (w * .9), 2.)) * step(.22, tick) * .55;
                float life = (1. - tick) * (1. - tick);
                float on = step(.34, h21(cell + 11.3));
                float rr = (ringA + ringB) * life * on;
                vec2 radial = off / max(r, 1e-3);
                tilt += radial * rr * .55;
                ripGlint += rr;
            }
        }
        vec3 nw = normalize(n + vec3(tilt.x, 0., tilt.y));
        vec3 reflTint = mix(vec3(.11, .15, .20), computeHaze(reflect(rd, nw)), .55);
        float ndv = max(dot(nw, -rd), 0.);
        float fres = .03 + .97 * pow(1. - ndv, 5.);
        col = mix(col, reflTint, wet * clamp(fres * .85, .03, .60));
        col = mix(col, reflTint * 1.08, pud * clamp(.32 + fres, 0., .88));
        vec3 halfV = normalize(keyDir - rd);
        col += vec3(.22, .27, .32) * pow(max(dot(nw, halfV), 0.), 110.) * max(wet * .8, pud) * (0.35 + 0.65 * shadow);
        col += vec3(.17, .22, .28) * ripGlint * ripWeight * detail;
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
