#version 330
uniform sampler2D depthMap;
uniform vec2 resolution;
uniform float daylight, redTreeDark;
in vec2 vUV;
in float vAge, vKind, vAlpha, vEye, vSeed, vHardness, vLantern;
out vec4 frag;

float rnd(float n){ return fract(sin(n * 127.13 + 19.7) * 43758.5453); }

void main(){
    float sceneD = texture(depthMap, gl_FragCoord.xy / resolution).r;
    if(vEye > sceneD + 0.16 + 0.010 * vEye) discard;

    float a = 0.0;
    if(vKind < 0.5){
        // Expanding water ripple: crisp fine concentric crests on ice/puddles/wood, subtle soft impact speck on slushy snow
        float r = length(vUV);
        float rad = 0.12 + vAge * 0.84;
        float w = mix(0.095, 0.068, vHardness) + 0.032 * vAge;
        float life = (1.0 - vAge) * (1.0 - vAge);
        float dr1 = (r - rad) / w;
        float ring = exp(-dr1 * dr1) * life;
        // Second trailing wave crest appears cleanly on pooled water / glacial ice / dock
        float rad2 = max(0.0, vAge - 0.22) * 0.60;
        float dr2 = (r - rad2) / (w * 0.85);
        ring += 0.45 * vHardness * exp(-dr2 * dr2) * step(0.22, vAge) * life;
        a = ring * smoothstep(1.0, 0.76, r) * mix(0.30, 0.68, vHardness);
    } else {
        // Micro-spray crown: delicate tiny droplets arcing cleanly up & out (NO chalky candle-flame blob!)
        vec2 q = vec2(vUV.x, vUV.y * 0.5 + 0.5);
        for(int i = 0; i < 4; i++){
            float fi = float(i) + vSeed * 31.0;
            float vx = (rnd(fi + 2.1) - 0.5) * 1.65;
            float vy = 0.72 + rnd(fi + 5.3) * 0.65;
            vec2 pos = vec2(vx * vAge * 0.82, vy * 2.8 * vAge * (1.0 - vAge) * 0.62);
            vec2 d = (q - pos) * vec2(1.0, 0.75);
            a += smoothstep(0.14, 0.0, length(d)) * (1.0 - vAge * 0.65);
        }
        // Subtle tiny impact bead only at exact touchdown (no tall bright core)
        float bead = exp(-dot(q * vec2(3.6, 5.2), q * vec2(3.6, 5.2)) * 4.0) * (1.0 - smoothstep(0.0, 0.16, vAge));
        a = (a * 0.42 + bead * 0.32) * mix(0.36, 0.72, vHardness);
    }

    float auraVis = redTreeDark * smoothstep(18.0, 2.2, vEye);
    a = clamp(a * vAlpha * (1.0 + vLantern * 0.75) * (1.0 - redTreeDark * (1.0 - auraVis) * 0.90), 0.0, 0.66);
    if(a < 0.005) discard;

    // Translucent icy silver-slate specular sheen (matches wet snow/ice reflection, catches lantern & Dark Mode green aura!)
    vec3 col = mix(vec3(0.38, 0.46, 0.56), vec3(0.72, 0.79, 0.87), daylight) * (1.0 - redTreeDark * 0.94);
    col += vec3(1.20, 0.72, 0.28) * vLantern * 0.90 + vec3(0.30, 0.90, 0.46) * auraVis * 0.62;
    frag = vec4(col, a);
}
