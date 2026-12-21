#version 330
uniform vec3 camera;
uniform mat4 viewProj;
uniform vec2 resolution;
uniform float time;
uniform vec2 wind;
uniform vec3 hearthPos;

in vec2 corner;
out vec2 eUV;
out float life, eyeDistance;

float rnd(float n){ return fract(sin(n * 127.13 + 31.7) * 43758.5453); }

void main(){
    float id = float(gl_InstanceID);
    float period = 2.4 + rnd(id + 3.) * 2.2;
    life = fract(time / period + rnd(id + 17.));
    float ang = rnd(id + 41.) * 6.28318;
    float r0 = rnd(id + 73.) * 0.32;
    // Spiral softly upward from hearth ember bed, catching the breeze as embers clear the eaves
    float rise = life * (2.6 + rnd(id + 97.) * 1.9);
    float swirl = life * 4.2 + ang;
    float drift = life * life * 0.45;
    vec3 p = hearthPos + vec3(
        cos(swirl) * (r0 + life * 0.34) + wind.x * drift,
        rise,
        sin(swirl) * (r0 + life * 0.34) + wind.y * drift
    );
    vec4 clip = viewProj * vec4(p, 1.0);
    if(clip.w < 0.25){
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        eyeDistance = 999.0;
        eUV = corner;
        return;
    }
    float szPx = mix(3.2, 1.4, life) * (0.75 + 0.5 * rnd(id + 131.));
    clip.xy += (corner * szPx * 2.0 / resolution) * clip.w;
    gl_Position = clip;
    eUV = corner;
    eyeDistance = length(p - camera);
}
