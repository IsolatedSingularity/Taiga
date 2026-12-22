#version 330
uniform vec3 camera;
uniform mat4 viewProj;
uniform vec2 resolution;
uniform float time, rain, daylight, redTreeDark;
uniform vec2 wind;
uniform sampler2D landscape;
uniform sampler3D cloudVolume;
uniform vec2 windTravel;
uniform vec3 outpostCenter;
uniform vec3 lanternPos;
uniform float lanternIntensity;
#include "biome_terrain.glsl"

// Instance layout (must match RAIN_NEAR_COUNT / RAIN_MID_COUNT / RAIN_EAVE_START in snow.py):
//   [0, NEAR)        dense close-range streaks (18 m box around the camera)
//   [NEAR, MID_END)  thin mid-range streaks (64 m box) that build depth and the sense of a rain field
//   [EAVE_START, ..) Timber Outpost eave drips
#define RAIN_NEAR 1700
#define RAIN_MID_END 3000
#define RAIN_EAVE_START 3000

in vec2 corner;
out vec2 dropUV;
out float opacity, eyeDistance, lanternGlint, halfWidthPx, segLenPx;

float rnd(float n){ return fract(sin(n * 127.13 + 19.7) * 43758.5453); }

float outpostCovered(vec3 p){
    if(biomeId != 3) return 0.;
    vec3 q = p - outpostCenter;
    return (abs(q.x) < 5.3 && q.z > -4.6 && q.z < 6.2 && q.y < 5.2) ? 1. : 0.;
}

void main(){
    int iid = gl_InstanceID;
    float id = float(iid);

    bool isEaveDrip = (biomeId == 3 && iid >= RAIN_EAVE_START);
    bool isMid = (iid >= RAIN_NEAR && iid < RAIN_MID_END);
    vec3 p;
    vec3 vel;
    float shutter;
    float baseAlpha;
    float corePx;

    if(isEaveDrip){
        // Slow glistening water droplets dripping off the Timber Outpost front eaves
        float eid = float(iid - RAIN_EAVE_START);
        float rx = (rnd(eid + 11.) - 0.5) * 10.6;
        float rz = 6.22 + (rnd(eid + 47.) - 0.5) * 0.20;
        float fall = 5.2 + rnd(eid + 83.) * 1.8;
        float eaveTop = outpostCenter.y + 3.22;
        float spanH = 3.55;
        float dropY = eaveTop - mod(time * fall + rnd(eid + 131.) * spanH, spanH);
        float sway = (eaveTop - dropY) * 0.025;
        p = vec3(outpostCenter.x + rx + wind.x * sway, dropY, outpostCenter.z + rz + wind.y * sway);
        vel = vec3(wind.x * 0.20, -fall, wind.y * 0.20);
        shutter = 0.013;
        corePx = 0.85;
        baseAlpha = 0.68;
    } else {
        float box = isMid ? 64.0 : 18.0;
        float halfBox = box * 0.5;
        vec2 drift = wind * 2.25;
        float fall = 13.2 + rnd(id + 31.) * 2.8;
        vec2 xz = vec2(rnd(id + 1.), rnd(id + 391.)) * box + drift * time;
        xz = camera.xz + mod(xz - camera.xz + halfBox, box) - halfBox;
        float ySpan = isMid ? 30.0 : 14.0;
        float y = camera.y - 3.0 + mod(rnd(id + 791.) * ySpan - time * fall - camera.y, ySpan);
        p = vec3(xz.x, y, xz.y);
        vel = vec3(drift.x, -fall, drift.y);
        // Natural ~1/60s streak smear sized cleanly for retro internal pixel grid!
        shutter = (isMid ? 0.020 : 0.018) + rnd(id + 17.) * 0.005;
        corePx = isMid ? 0.62 : 0.78;
        // Weight visibility by the same world-space squall concentration field the rain sheets use.
        float sq = textureLod(cloudVolume, vec3((p.xz - windTravel * 1.45) * 0.015, time * 0.022), 0.0).r;
        float conc = mix(0.22, 1.42, smoothstep(0.24, 0.76, sq));
        baseAlpha = (isMid ? 0.36 : 0.55) * conc;
    }

    // Exact 3D perspective head-to-tail projection
    vec3 pHead = p;
    vec3 pTail = p - vel * shutter;
    vec4 clipH = viewProj * vec4(pHead, 1.0);
    vec4 clipT = viewProj * vec4(pTail, 1.0);

    if(clipH.w < 0.85 || clipT.w < 0.85){
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        opacity = 0.0;
        eyeDistance = 999.0;
        dropUV = corner;
        lanternGlint = 0.0;
        halfWidthPx = 1.0;
        segLenPx = 1.0;
        return;
    }

    vec2 ndcH = clipH.xy / clipH.w;
    vec2 ndcT = clipT.xy / clipT.w;
    vec2 segPx = (ndcH - ndcT) * resolution * 0.5;
    float segLen = length(segPx);
    vec2 dirPx = segLen > 0.001 ? segPx / segLen : vec2(0.0, -1.0);
    vec2 perpPx = vec2(-dirPx.y, dirPx.x);

    // Clamp max retro-pixel streak length so near drops stay graceful & crisp
    float maxPx = isEaveDrip ? 13.0 : 44.0;
    vec4 useT = clipT;
    if(segLen > maxPx){
        useT = mix(clipH, clipT, maxPx / segLen);
        segLen = maxPx;
    } else if(segLen < 2.6){
        vec2 push = dirPx * (2.6 / resolution) * clipH.w;
        useT = clipH - vec4(push * 2.0, 0.0, 0.0);
        segLen = 2.6;
    }

    float quadHalfPx = max(1.15, corePx * 1.9);
    float tAlong = corner.y * 0.5 + 0.5;
    vec4 clipPos = mix(useT, clipH, tAlong);
    vec2 offNdc = perpPx * (corner.x * quadHalfPx * 2.0 / resolution);
    clipPos.xy += offNdc * clipPos.w;

    gl_Position = clipPos;
    dropUV = corner;
    halfWidthPx = quadHalfPx / max(corePx, 0.25);
    segLenPx = segLen;
    eyeDistance = length(p - camera);

    float nearFade = isEaveDrip ? smoothstep(0.65, 1.5, eyeDistance) : smoothstep(1.4, 3.6, eyeDistance);
    float farFade = 1.0 - smoothstep(isEaveDrip ? 14.0 : (isMid ? 38.0 : 17.0), isEaveDrip ? 24.0 : (isMid ? 62.0 : 36.0), eyeDistance);
    float groundMask = smoothstep(-0.02, 0.16, p.y - walkableHeight(p.xz, biomeId));
    float shelterMask = isEaveDrip ? 1.0 : (1.0 - outpostCovered(p));
    opacity = rain * baseAlpha * nearFade * farFade * groundMask * shelterMask;

    if(lanternIntensity > 0.05){
        float ld = length(p - lanternPos);
        lanternGlint = lanternIntensity * (1.0 - redTreeDark * 0.85) / (1.0 + 0.12 * ld * ld);
    } else {
        lanternGlint = 0.0;
    }
}
