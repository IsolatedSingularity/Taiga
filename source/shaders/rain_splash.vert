#version 330
// Slope-aligned, surface-aware ground impact splashes & puddle ripples (retro 2x2 Bayer-dithered pass).
// Each splash pair renders:
//   - Even instance: slope-hugging expanding concentric ripple ring (crisp on ice/puddles/wood/eaves, muted dimple on snow)
//   - Odd instance: delicate micro-spray droplets arcing up from impact (NO giant white candle flames!)
uniform vec3 camera;
uniform mat4 viewProj;
uniform float time, rain, lanternIntensity, redTreeDark;
uniform vec3 outpostCenter, lanternPos;
uniform sampler2D landscape;
uniform sampler3D cloudVolume;
uniform vec2 windTravel;
#include "biome_terrain.glsl"

#define SPLASH_NEAR 1000
#define SPLASH_EAVE_START 1860

in vec2 corner;
out vec2 vUV;
out float vAge, vKind, vAlpha, vEye, vSeed, vHardness, vLantern;

float rnd(float n){ return fract(sin(n * 127.13 + 19.7) * 43758.5453); }

float outpostCovered(vec3 p){
    if(biomeId != 3) return 0.;
    vec3 q = p - outpostCenter;
    return (abs(q.x) < 5.3 && q.z > -4.6 && q.z < 6.2 && q.y < 5.2) ? 1. : 0.;
}

void main(){
    int iid = gl_InstanceID;
    bool isCrown = (iid & 1) == 1;
    int sid = iid >> 1;
    float id = float(sid);
    bool isEaveSplash = (biomeId == 3 && sid >= SPLASH_EAVE_START);
    bool isNear = sid < SPLASH_NEAR;

    float period = isEaveSplash ? (0.36 + rnd(id + 5.) * 0.28) : (0.32 + rnd(id + 5.) * 0.34);
    float tt = time / period + rnd(id + 9.);
    float cyc = floor(tt);
    float age = fract(tt);

    vec2 xz;
    if(isEaveSplash){
        // Dedicated heavy splash line right where Timber Outpost front roof eaves drip onto the ground!
        float eid = float(sid - SPLASH_EAVE_START);
        float rx = (rnd(eid * 1.37 + cyc * 3.11 + 11.0) - 0.5) * 10.6;
        float rz = 6.22 + (rnd(eid * 2.13 + cyc * 5.71 + 47.0) - 0.5) * 0.28;
        xz = vec2(outpostCenter.x + rx, outpostCenter.z + rz);
    } else {
        float box = isNear ? 15.0 : 38.0;
        vec2 rp = vec2(rnd(id * 1.713 + cyc * 7.31 + 1.3), rnd(id * 0.917 - cyc * 3.17 + 8.9)) * box;
        xz = camera.xz + mod(rp - camera.xz + box * 0.5, box) - box * 0.5;
    }

    float gy = walkableHeight(xz, biomeId);
    // Exact terrain normal via central finite difference so ripples hug slopes seamlessly!
    float eps = 0.22;
    float gx = walkableHeight(xz + vec2(eps, 0.0), biomeId) - walkableHeight(xz - vec2(eps, 0.0), biomeId);
    float gz = walkableHeight(xz + vec2(0.0, eps), biomeId) - walkableHeight(xz - vec2(0.0, eps), biomeId);
    vec3 surfN = normalize(vec3(-gx, 2.0 * eps, -gz));
    float slopeFlat = smoothstep(0.76, 0.97, surfN.y);

    // Surface hardness / water pooling mask: crispest on Frozen Lake ice, wooden dock, eave drip line & flat snow melt-puddles!
    bool onIce = (biomeId == 1 && gy <= -2.14);
    bool onDock = (biomeId == 1 && abs(xz.x - 11.0) < 2.2 && abs(xz.y + 210.7) < 5.0);
    float puddleNoise = textureLod(cloudVolume, vec3(xz * 0.055, 0.21), 0.0).r;
    float puddle = smoothstep(0.46, 0.72, puddleNoise) * slopeFlat;
    float hardness = (onIce || onDock || isEaveSplash) ? 1.0 : clamp(puddle * 0.85, 0.14, 0.85);

    vec3 c = vec3(xz.x, gy + 0.016, xz.y);
    vec3 toCam = camera - c;
    float eye = length(toCam);

    float sq = textureLod(cloudVolume, vec3((xz - windTravel * 1.45) * 0.015, time * 0.022), 0.0).r;
    float conc = isEaveSplash ? 1.15 : mix(0.28, 1.32, smoothstep(0.24, 0.76, sq));
    float fade = smoothstep(0.75, 2.0, eye) * (1.0 - smoothstep(isNear ? 10.5 : 20.0, isNear ? 15.0 : 35.0, eye));
    float covered = isEaveSplash ? 0.0 : outpostCovered(c);
    float alpha = rain * conc * fade * (1.0 - covered);
    // Keep impacts organic & varied — denser on puddles/ice/eaves, sparser on steep dry drifts
    float keepProb = mix(0.46, 0.18, hardness);
    alpha *= step(keepProb, rnd(id * 3.7 + cyc * 1.9));

    vec3 world;
    if(isCrown){
        vec3 flatDir = normalize(vec3(toCam.x, 0.0, toCam.z) + vec3(1e-4, 0.0, 0.0));
        vec3 right = vec3(flatDir.z, 0.0, -flatDir.x);
        // Delicate realistic micro-spray height (5.5-9.5 cm, never giant white flames!)
        float halfW = mix(0.042, 0.068, hardness);
        float h = mix(0.055, 0.098, hardness);
        world = c + right * corner.x * halfW + surfN * ((corner.y * 0.5 + 0.5) * h);
    } else {
        // Slope-aligned tangent frame for natural 7.5-12 cm expanding ripple rings!
        vec3 tang = normalize(cross(surfN, vec3(0.0, 0.0, 1.0)));
        vec3 bitang = cross(tang, surfN);
        float halfS = mix(0.075, 0.125, hardness);
        world = c + (tang * corner.x + bitang * corner.y) * halfS;
    }

    float lGlint = 0.0;
    if(lanternIntensity > 0.05){
        float ld = length(c - lanternPos);
        lGlint = lanternIntensity * (1.0 - redTreeDark * 0.85) / (1.0 + 0.10 * ld * ld);
    }

    vUV = corner;
    vAge = age;
    vKind = isCrown ? 1.0 : 0.0;
    vAlpha = alpha;
    vEye = length(world - camera);
    vSeed = rnd(id + cyc * 13.7);
    vHardness = hardness;
    vLantern = lGlint;
    gl_Position = viewProj * vec4(world, 1.0);
    if(alpha < 0.004) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
}
