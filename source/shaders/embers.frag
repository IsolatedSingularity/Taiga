#version 330
uniform sampler2D depthMap;
uniform vec2 resolution;
uniform float emberFade;
in vec2 eUV;
in float life, eyeDistance;
out vec4 frag;

void main(){
    if(emberFade < 0.01) discard;
    if(eyeDistance > texture(depthMap, gl_FragCoord.xy / resolution).r + 0.05) discard;
    float r2 = dot(eUV, eUV);
    if(r2 > 1.0) discard;
    float core = exp(-r2 * 4.5);
    float fade = smoothstep(0.0, 0.12, life) * (1.0 - smoothstep(0.55, 1.0, life));
    vec3 col = mix(vec3(1.8, 0.95, 0.28), vec3(1.1, 0.22, 0.04), life);
    frag = vec4(col, core * fade * 0.92 * emberFade);
}
