#version 330
uniform mat4 viewProj;
uniform vec3 camera;

in vec3 in_pos;

out vec3 vWorldPos;
out float vDepth;

void main(){
    vWorldPos = in_pos;
    vDepth = length(in_pos - camera);
    gl_Position = viewProj * vec4(in_pos, 1.0);
}
