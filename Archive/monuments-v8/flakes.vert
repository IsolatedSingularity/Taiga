#version 330
uniform vec3 camera;
uniform mat3 basis;
uniform vec2 resolution;
uniform float time;
uniform vec3 sun;
uniform float daylight;
uniform float crystalAir;
uniform float rain;
#include "landmarks.glsl"
in vec2 corner;
in vec3 position, velocity;
in vec3 shape;
in vec3 character;
out vec2 texcoord;
out float alpha, warmth, distanceToEye, glimmer;
void main(){
    vec3 delta=position-camera;
    vec3 v=transpose(basis)*delta;
    distanceToEye=length(delta);
    float fineCrystal=float(character.x>.42 && character.x<.64);
    float radius=shape.x*.80*(1.-crystalAir*fineCrystal*.20);
    float pixel=v.z*1.26/resolution.y;
    float drawRadius=max(radius,pixel*.72);
    float coverage=min(1.,radius/max(pixel*.15,.0001));
    float rotation=shape.z+time*(.40+character.y*1.7);
    vec2 across=vec2(cos(rotation),sin(rotation));
    vec2 along=vec2(-across.y,across.x);
    float tumble=.45+.55*abs(sin(time*(.8+character.y)+shape.z));
    vec3 motion=transpose(basis)*velocity;
    float motionLength=length(motion.xy);
    vec2 streak=motion.xy/(motionLength+.0001)*min(drawRadius*2.,motionLength*.002);
    vec2 offset=(across*corner.x*tumble+along*corner.y)*drawRadius+streak*corner.x;
    v.xy+=offset;
    gl_Position=vec4(v.x/(.63*resolution.x/resolution.y),v.y/.63,v.z-.02,v.z);
    float tile=shape.y;
    texcoord=(vec2(mod(tile,4.),floor(tile/4.))+(corner*.5+.5)*.92+.04)/4.;
    float limit=character.x<.42?23.5:(character.x>.64?10.7:17.5);
    alpha=smoothstep(.45,1.0,v.z)*(1.-smoothstep(limit*.70,limit,distanceToEye))*coverage*character.z;
    alpha*=character.x<.42?.80:1.0;
    alpha*=1.-rain*.98;
    // Falling crystals are excluded from covered volumes. Near-ground grains
    // can still blow through open doors; this is visibility filtering, not a fluid solve.
    float covered=coveredOverhead(position-landmarkOrigin);
    alpha*=1.-covered*landmarkVisibility*(character.x<.42?.55:1.);
    warmth=pow(max(dot(normalize(delta),sun),0.),8.)*daylight;
    glimmer=crystalAir*fineCrystal*pow(max(sin(time*(.7+character.y*.4)+shape.z),0.),24.)*(.25+warmth*.75);
}

