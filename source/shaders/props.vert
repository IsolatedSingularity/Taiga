#version 330
uniform mat4 viewProj;
uniform vec3 camera;
uniform float time, gust;
uniform vec2 wind;

// Per-vertex attributes
in vec3 in_pos;
in vec3 in_norm;
in float in_snow;
in float in_sway;
in float in_mat;
in vec3 in_col;

// Per-instance attributes: instA=(x,y,z,scale), instB=(rot_y,tilt_x,tilt_z,tint)
in vec4 instA;
in vec4 instB;

out vec3 vWorldPos;
out vec3 vNormal;
out float vSnow;
out float vMat;
out vec3 vColor;
out float vDepth;
out float vTint;

void main(){
    float s = instA.w;
    float ry = instB.x;
    float c = cos(ry), sn = sin(ry);
    mat3 rotY = mat3(c, 0., -sn,  0., 1., 0.,  sn, 0., c);

    // Subtle organic tilt per tree/boulder
    vec3 lp = rotY * (in_pos * s);
    lp.x += instB.y * lp.y;
    lp.z += instB.z * lp.y;

    // Gentle wind sway on pine & spruce crowns aligned with live wind direction
    if(in_sway > 0.001){
        float phase = time * (1.5 + gust * 2.2) + instA.x * 0.27 + instA.z * 0.19;
        float bend = (0.04 + gust * gust * 0.42) * in_sway * s;
        float wlen = max(length(wind), 0.1);
        vec2 wdir = wind / wlen;
        vec2 swayOff = wdir * (0.55 + 0.45 * sin(phase)) + vec2(-wdir.y, wdir.x) * sin(phase * 0.73 + 1.4) * 0.28;
        lp.xz += swayOff * bend;
    }

    vec3 wp = instA.xyz + lp;
    vec3 rn = rotY * in_norm;
    // Account for per-instance rock/crag shear tilt in normal lighting
    vec3 wn = normalize(rn - vec3(instB.y, 0., instB.z) * rn.y);

    vWorldPos = wp;
    vNormal = wn;
    vSnow = in_snow;
    vMat = in_mat;
    vColor = in_col;
    vDepth = length(wp - camera);
    vTint = instB.w;
    gl_Position = viewProj * vec4(wp, 1.0);
}
