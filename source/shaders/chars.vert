#version 330
uniform mat4 viewProj;
uniform mat4 boneMats[16];
uniform vec3 camera;
uniform vec3 charPos;
uniform float charYaw, charScale;

in vec3 in_pos;
in vec3 in_norm;
in vec2 in_uv;
in vec4 in_bones;
in vec4 in_weights;

out vec3 vWorldPos;
out vec3 vNormal;
out vec2 vUV;
out float vDepth;

void main(){
    ivec4 bi = clamp(ivec4(in_bones + 0.5), ivec4(0), ivec4(15));
    vec4 bw = in_weights;
    float wsum = bw.x + bw.y + bw.z + bw.w;
    if(wsum > 1e-5){
        bw /= wsum;
    } else {
        bw = vec4(1.0, 0.0, 0.0, 0.0);
    }

    mat4 skin = boneMats[bi.x] * bw.x
              + boneMats[bi.y] * bw.y
              + boneMats[bi.z] * bw.z
              + boneMats[bi.w] * bw.w;

    vec3 lp = (skin * vec4(in_pos, 1.0)).xyz * charScale;
    vec3 ln = normalize(mat3(skin) * in_norm);

    // Rotate local +Z forward to world heading charYaw (matching camera_basis yaw convention!)
    float c = cos(charYaw), s = sin(charYaw);
    vec3 rp = vec3(lp.x * c + lp.z * s, lp.y, -lp.x * s + lp.z * c);
    vec3 rn = normalize(vec3(ln.x * c + ln.z * s, ln.y, -ln.x * s + ln.z * c));

    vec3 wp = charPos + rp;
    vWorldPos = wp;
    vNormal = rn;
    vUV = in_uv;
    vDepth = length(wp - camera);
    gl_Position = viewProj * vec4(wp, 1.0);
}
