#version 330
uniform vec3 camera;uniform mat3 basis;uniform vec2 resolution;uniform float time,rain;
#include "terrain.glsl"
#include "landmarks.glsl"
in vec2 corner;out vec2 dropUV;out float opacity,eyeDistance;
float rnd(float n){return fract(sin(n*127.13+19.7)*43758.5453);}
void main(){
    float id=float(gl_InstanceID);
    vec2 xz=vec2(rnd(id+1.),rnd(id+391.))*64.+vec2(-.8,1.2)*time;
    xz=camera.xz+mod(xz-camera.xz+32.,64.)-32.;
    float y=camera.y-2.+mod(rnd(id+791.)*28.-time*(14.+rnd(id+31.)*7.)-camera.y,28.);
    vec3 p=vec3(xz.x,y,xz.y);vec3 v=transpose(basis)*(p-camera);
    eyeDistance=length(p-camera);vec3 motion=transpose(basis)*vec3(-.8,-18.,1.2);
    vec2 along=normalize(motion.xy+vec2(.0001));vec2 across=vec2(-along.y,along.x);
    float pixel=max(.002,v.z*1.26/resolution.y);
    v.xy+=along*corner.y*(.16+rnd(id+17.)*.19)+across*corner.x*max(.002,pixel*.38);
    gl_Position=vec4(v.x/(.63*resolution.x/resolution.y),v.y/.63,v.z-.02,v.z);
    dropUV=corner;
    opacity=rain*smoothstep(.3,2.,v.z)*(1.-smoothstep(21.,31.,eyeDistance));
    opacity*=smoothstep(.0,.12,p.y-duneHeight(p.xz))*(1.-coveredOverhead(p-landmarkOrigin));
}
