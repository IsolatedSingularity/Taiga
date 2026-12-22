#version 330
uniform vec3 camera;
uniform mat3 basis;
uniform vec2 resolution;
uniform float tanHalfFov;
uniform float time;
uniform vec3 sun;
uniform float daylight;
uniform float crystalAir;
uniform float rain;
uniform float snowfall;
uniform float groundDriftAmt;
uniform float flakeScale;
uniform int biomeId;
uniform vec3 outpostCenter;
uniform vec3 lanternPos;
uniform float lanternIntensity;

in vec2 corner;
in vec3 position, velocity;
in vec3 shape;
in vec3 character;
out vec2 texcoord;
out float alpha, warmth, distanceToEye, glimmer, lanternGlow;

float outpostCovered(vec3 p){
    if(biomeId != 3) return 0.;
    vec3 q = p - outpostCenter;
    return (abs(q.x) < 5.3 && q.z > -4.6 && q.z < 6.2 && q.y < 5.2) ? 1. : 0.;
}

void main(){
    vec3 delta = position - camera;
    vec3 v = transpose(basis) * delta;
    distanceToEye = length(delta);
    bool isSalt = character.x < .42;
    bool isFresh = character.x > .64;
    float fineCrystal = float(!isSalt && !isFresh);

    // Weather-accurate visibility per snow species:
    // Clear Low Sun (snowfall==0): NO giant falling dendrites; luminous suspended diamond-dust glints & gust spindrift!
    float speciesVis = 0.;
    if(isSalt){
        speciesVis = groundDriftAmt * .85 + snowfall * .35;
    } else if(isFresh){
        speciesVis = snowfall;
    } else {
        speciesVis = max(snowfall * .95, crystalAir * .78);
    }
    speciesVis = clamp(speciesVis, 0., 1.) * (1. - rain * .99);

    float radius = shape.x * .82 * (isFresh ? flakeScale : 1.) * (1. - crystalAir * fineCrystal * .35 * (1. - snowfall));
    float pixel = max(.001, v.z * (2.0 * tanHalfFov) / resolution.y);
    float drawRadius = max(radius, pixel * .72);
    float coverage = min(1., radius / max(pixel * .16, .0001));
    float rotation = shape.z + time * (.40 + character.y * 1.7);
    vec2 across = vec2(cos(rotation), sin(rotation));
    vec2 along = vec2(-across.y, across.x);
    float tumble = .45 + .55 * abs(sin(time * (.8 + character.y) + shape.z));
    vec3 motion = transpose(basis) * velocity;
    float motionLength = length(motion.xy);
    vec2 dir = motionLength > .001 ? motion.xy / motionLength : vec2(0., -1.);
    vec2 perp = vec2(-dir.y, dir.x);
    float stretch = min(drawRadius * 4.2, motionLength * .013);
    float fast = smoothstep(1.2, 5.5, motionLength);
    vec2 baseOffset = (across * corner.x * tumble + along * corner.y) * drawRadius;
    vec2 streakOffset = dir * corner.y * (drawRadius + stretch) + perp * corner.x * max(drawRadius * .55, pixel * .55);
    v.xy += mix(baseOffset, streakOffset, fast * .75);

    gl_Position = vec4(v.x / (tanHalfFov * resolution.x / resolution.y), v.y / tanHalfFov, v.z - .02, v.z);
    float tile = shape.y;
    texcoord = (vec2(mod(tile, 4.), floor(tile / 4.)) + (corner * .5 + .5) * .92 + .04) / 4.;
    float limit = isSalt ? 24. : (isFresh ? 14.5 : 18.5);
    alpha = smoothstep(.42, 1.0, v.z) * (1. - smoothstep(limit * .68, limit, distanceToEye)) * coverage * character.z * speciesVis;
    alpha *= isSalt ? .80 : 1.0;
    alpha *= 1. - outpostCovered(position) * (isSalt ? .82 : 1.0);

    warmth = pow(max(dot(normalize(delta + vec3(1e-5)), sun), 0.), 6.) * daylight;
    glimmer = crystalAir * fineCrystal * pow(max(sin(time * (1.1 + character.y * .7) + shape.z * 2.1), 0.), 16.) * (.45 + warmth * .85);
    float ld = length(position - lanternPos);
    lanternGlow = lanternIntensity * exp(-ld * .24);
}
