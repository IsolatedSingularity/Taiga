#version 330
// AAA Concentric 3D Wind-Sheared Rain-Sheet Cylinders (inspired by NVIDIA Tariq / Lagarde rain sheets).
// Vertices form 4 nested open cylinders around the camera, tilted in true 3D along the live wind velocity vector
// so rain slants physically from every viewing angle and converges overhead toward the zenith vanishing point!
uniform vec3 camera;
uniform mat4 viewProj;
uniform vec2 wind;

// in_pos = (cos_a * radius, y_local, sin_a * radius), in_uv = (u_around, v_vert), in_layer = 0..3
in vec3 in_pos;
in vec2 in_uv;
in float in_layer;

out vec3 vWorldPos;
out vec2 vUV;
out float vLayer;
out float vEyeDist;

void main(){
    // Physical 3D wind shear: upper rain comes from upwind, falling obliquely downward in true 3D world space!
    // Tilt ratio = horizontal wind speed / terminal fall speed (~14 m/s)
    vec2 shear = -wind * 0.165 * in_pos.y;
    vec3 wp = vec3(camera.x + in_pos.x + shear.x, camera.y + in_pos.y, camera.z + in_pos.z + shear.y);
    vWorldPos = wp;
    vUV = in_uv;
    vLayer = in_layer;
    vEyeDist = length(wp - camera);
    gl_Position = viewProj * vec4(wp, 1.0);
}
