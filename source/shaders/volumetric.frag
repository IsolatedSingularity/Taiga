#version 330
uniform sampler2D sceneColor, depthMap, landscape;
uniform vec2 resolution;
uniform mat3 basis;
uniform float tanHalfFov;
uniform float breath, breathPhase, snowTempCold, exposure, groundDriftAmt, shelterMask;
uniform vec2 wind;
uniform vec3 outpostCenter;
#include "biome_terrain.glsl"
#include "sky_common.glsl"

in vec2 uv;
out vec4 frag;

bool insideOutpost(vec3 p){
    if(biomeId != 3) return false;
    vec3 q = p - outpostCenter;
    return abs(q.x) < 5.2 && q.z > -4.6 && q.z < 6.0 && q.y < 5.0;
}

void main(){
    vec3 col = texture(sceneColor, uv).rgb;
    float depth = texture(depthMap, uv).r;
    vec2 q = uv * 2. - 1.;
    q.x *= resolution.x / resolution.y;
    vec3 rd = normalize(basis * vec3(q * tanHalfFov, 1.));

    // Lightweight screen-space volumetric low ground drift + suspended Whiteout blizzard curtains (6 slices)
    float farLimit = min(depth, 72.);
    float transport = groundDriftAmt * (.28 + .72 * smoothstep(.08, .72, gust));
    if((transport > 0.01 || whiteout > 0.01) && rain < .95){
        for(int i = 5; i >= 0; i--){
            float f = (float(i) + .5) / 6.;
            float t = farLimit * (.22 + .78 * f);
            vec3 p = camera + rd * t;
            if(insideOutpost(p)) continue;
            float h = p.y - walkableHeight(p.xz, biomeId);
            if(transport > 0.01 && h > .02 && h < 3.4){
                vec2 adv = p.xz - windTravel;
                vec2 swirl = vec2(sin(adv.y * .27 + time * .19), cos(adv.x * .23 - time * .17));
                vec3 pq = vec3((adv + swirl * 2.) * .10, h * .22 - time * .015);
                float cloud = texture(cloudVolume, pq).r;
                float grit = texture(cloudVolume, pq * 3.3 + vec3(0., 0., time * .07)).g;
                float density = smoothstep(.42, .70, cloud) * (.35 + grit) * exp(-h / (.20 + gust * .65));
                density *= (1. - rain) * transport * (.18 + farLimit * .007) * smoothstep(.5, 2.2, t);
                vec3 powder = ambientSkyColor() * 1.45 + sunlightColor() * .16 * pow(max(dot(rd, sun), 0.), 4.) + moonlightColor() * .35;
                col = mix(col, powder, clamp(density, 0., .38));
            }
            if(whiteout > 0.01){
                vec3 vp = vec3((p.xz - windTravel * 1.15) * .026, p.y * .034 + time * .010);
                float veil = texture(cloudVolume, vp).r;
                float filament = texture(cloudVolume, vp * 2.7 + vec3(0., time * .014, 0.)).g;
                float ext = whiteout * (.003 + .024 * gust * gust) * smoothstep(.34, .70, veil) * (.55 + filament);
                float opacity = 1. - exp(-ext * farLimit / 6.);
                // Bright milky daytime whiteout snow veil (never dark muddy smoke!)
                vec3 suspended = vec3(.68, .73, .79) * (0.85 + 0.15 * daylight) + sunlightColor() * .06;
                col = mix(col, suspended, opacity);
            }
        }
    }

    // Sweeping distant rain-mist squalls + low ground-impact rain splash spray during Cold Rain (4 slices!)
    if(rain > 0.04){
        float rainFar = min(depth, 110.0);
        for(int i = 3; i >= 0; i--){
            float f = (float(i) + 0.5) / 4.0;
            float t = rainFar * (0.14 + 0.86 * f);
            vec3 p = camera + rd * t;
            if(insideOutpost(p)) continue;
            float hGround = p.y - walkableHeight(p.xz, biomeId);
            // World-space high- vs low-concentration squall pockets synced to the 3D rain cylinders!
            vec2 adv = p.xz - windTravel * 1.45;
            float squall = smoothstep(0.24, 0.78, texture(cloudVolume, vec3(adv * 0.015, time * 0.022)).r + gust * 0.14);
            // Oblique wind-sheared rain curtains + low surface impact mist spray (0..0.85m above wet ground!)
            vec2 shearXZ = p.xz - windTravel * 1.15 - vec2(wind.x, wind.y) * (p.y * 0.16);
            float sheet = texture(cloudVolume, vec3(shearXZ * 0.024, p.y * 0.016 + time * 0.18)).r;
            float spray = exp(-max(0.0, hGround) / 0.55) * smoothstep(-0.05, 0.06, hGround) * (0.55 + 0.85 * squall) * smoothstep(2.0, 12.0, t) * 0.14;
            float rdens = (smoothstep(0.34, 0.76, sheet) * (0.03 + 0.075 * squall) * smoothstep(5.0, 24.0, t) + spray) * rain;
            vec3 rainMistCol = mix(vec3(0.11, 0.14, 0.18), vec3(0.30, 0.35, 0.42), daylight) * (1.0 - redTreeDark * 0.94);
            col = mix(col, rainMistCol, clamp(rdens, 0.0, 0.28));
        }
    }

    // Soft atmospheric halo around Timber Outpost warm lantern in winter air/fog/snow
    if(lanternIntensity > 0.05){
        vec3 toL = lanternPos - camera;
        float proj = dot(toL, rd);
        if(proj > 0.2 && proj < depth + 0.4){
            vec3 closest = camera + rd * proj;
            float d = length(closest - lanternPos);
            float halo = exp(-d * 1.15) * 0.22 + exp(-d * 4.5) * 0.45;
            float airBoost = 0.65 + 0.75 * max(iceFog, max(snowfall, rain));
            col += vec3(1.4, 0.65, 0.20) * halo * airBoost * lanternIntensity * smoothstep(70., 5., proj);
        }
    }

    // Natural slender cold breath vapor curling upward & downwind on every real exhale (compact, realistic width!)
    if(breath > 0.015 && snowTempCold > 0.18){
        float coldMask = smoothstep(0.18, 0.78, snowTempCold) * (1.0 - rain * 0.65);
        vec3 wCam = transpose(basis) * vec3(wind.x, 0.0, wind.y);
        float driftX = clamp(wCam.x * 0.028, -0.18, 0.18);

        float vaporSum = 0.0;
        // 3 tight staggered curls rising from mouth level below bottom-center (never fills the whole screen width!)
        for(int k = 0; k < 3; k++){
            float fk = float(k);
            float ph = clamp(breathPhase * 1.16 - fk * 0.13, 0.0, 1.0);
            float puffLife = sin(ph * PI) * (1.0 - ph * 0.32);
            if(puffLife < 0.01) continue;

            float lat = (fk - 1.0) * (0.014 + ph * 0.022) + driftX * ph * (0.95 + fk * 0.16);
            float riseY = -0.02 + ph * (0.36 + fk * 0.045);
            vec2 center = vec2(0.50 + lat, riseY);

            // Narrower horizontal profile (2.15x squeeze on X) -> authentic slender human breath wisp
            vec2 dv = (uv - center) * vec2(2.15, 1.05);
            float curl = sin(uv.y * 13.0 - time * 2.9 + fk * 2.1) * 0.018 * ph;
            dv.x -= curl + driftX * max(0.0, uv.y - riseY) * 0.65;
            float rad = 0.068 + ph * (0.115 + fk * 0.018);
            float lobe = exp(-dot(dv, dv) / (rad * rad));

            vec3 bq = vec3(
                uv.x * (5.2 + fk * 0.8) - driftX * time * 0.9 + fk * 0.31,
                uv.y * (3.6 + fk * 0.5) - time * 0.68,
                time * 0.28 + fk * 0.19
            );
            float nA = texture(cloudVolume, bq).r;
            float nB = texture(cloudVolume, bq * 2.25 + vec3(0.0, -time * 0.18, 0.3)).g;
            float wisp = smoothstep(0.32, 0.76, nA * 0.62 + nB * 0.48);
            vaporSum += lobe * wisp * puffLife * (0.44 - fk * 0.06);
        }
        float bottomSoft = smoothstep(0.0, 0.07, uv.y) * smoothstep(0.64, 0.20, uv.y);
        float vapor = clamp(vaporSum * bottomSoft * breath * coldMask * 0.56, 0.0, 0.32);
        // Backlit mist picks up sky, warm sun, moon, Outpost lantern, OR player's eerie green aura in Red Tree darkness!
        float sunBack = pow(max(dot(rd, sun), 0.0), 3.0) * daylight * (1.0 - overcast * 0.85);
        vec3 vaporCol = ambientSkyColor() * 1.95
                      + sunlightColor() * (0.24 + sunBack * 0.45)
                      + moonlightColor() * 0.62
                      + lanternContribution(camera + basis * vec3(0.0, -0.08, 0.9), vec3(0.0, 1.0, 0.0)) * 0.65
                      + vec3(0.28, 0.82, 0.44) * redTreeDark * 0.45;
        col = mix(col, vaporCol, vapor);
    }

    // Subtle cold breath frost edge + gentle vignette (deepens around edges during Red Tree darkness!)
    float edge = pow(abs(uv.x - .5) * 2., 5.) * pow(1. - uv.y, 3.);
    col = mix(col, ambientSkyColor() * 1.4, edge * breath * .045 * (1.0 - redTreeDark));
    float vig = 0.07 + redTreeDark * 0.48;
    col *= 1. - vig * pow(length((uv - .5) * 1.25), 2.);

    // Exposure + filmic Reinhard-ACES blend + sRGB gamma
    col *= exposure;
    col = (col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14);
    col = pow(max(col, vec3(0.)), vec3(1. / 2.2));
    frag = vec4(col, 1.);
}
