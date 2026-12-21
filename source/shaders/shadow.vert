#version 330
uniform mat4 lightVP;
uniform float time, gust;
uniform vec2 wind;

in vec3 in_pos;
in float in_sway;
in vec4 instA;
in vec4 instB;

void main(){
    float s = instA.w;
    float ry = instB.x;
    float c = cos(ry), sn = sin(ry);
    mat3 rotY = mat3(c, 0., -sn,  0., 1., 0.,  sn, 0., c);
    vec3 lp = rotY * (in_pos * s);
    lp.x += instB.y * lp.y;
    lp.z += instB.z * lp.y;
    if(in_sway > 0.001){
        float phase = time * (1.5 + gust * 2.2) + instA.x * 0.27 + instA.z * 0.19;
        float bend = (0.04 + gust * gust * 0.42) * in_sway * s;
        float wlen = max(length(wind), 0.1);
        vec2 wdir = wind / wlen;
        vec2 swayOff = wdir * (0.55 + 0.45 * sin(phase)) + vec2(-wdir.y, wdir.x) * sin(phase * 0.73 + 1.4) * 0.28;
        lp.xz += swayOff * bend;
    }
    vec3 wp = instA.xyz + lp;
    gl_Position = lightVP * vec4(wp, 1.0);
}
