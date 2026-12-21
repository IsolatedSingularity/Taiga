#version 330
uniform sampler2D snow;
uniform vec3 camera;
uniform vec2 wind;
uniform float time,gust,dt,storm;
#include "terrain.glsl"
#include "biome_terrain.glsl"
in vec3 position,velocity,shape,character;
in float contacts;
in vec4 variation;
out vec3 next_position,next_velocity,next_shape,next_character;
out float next_contacts;
float ground(vec2 p){
    if(biomeId<0)return duneHeight(p)+textureLod(snow,p/32.,0.).r*.28;
    return walkableHeight(p,biomeId)+textureLod(snow,p/32.,0.).r*.22;
}
vec3 curl(vec3 p){
    vec3 result=vec3(0.);
    for(int i=0;i<3;i++){
        float scale=i==0?11.:(i==1?3.7:1.15);
        float amp=i==0?1.25:(i==1?.63:.25);
        float offset=i==0?0.:(i==1?5.7:13.1);
        vec3 q=p/scale+offset;
        float tick=time*(.24/sqrt(scale));
        float x=q.x,y=q.y,z=q.z;
        result.x+=amp*(-sin(x-.27*tick)*sin(y+.19*tick)-cos(z+.31*tick)*cos(x+.23*tick));
        result.y+=amp*(-sin(y+.4*tick)*sin(z-.3*tick)-cos(x-.27*tick)*cos(y+.19*tick));
        result.z+=amp*(-sin(z+.31*tick)*sin(x+.23*tick)-cos(y+.4*tick)*cos(z-.3*tick));
    }
    return result;
}
void main(){
    bool salt=character.x<.42;
    bool fresh=character.x>.64;
    vec3 p=position,v=velocity;
    float floorHeight=ground(p.xz);
    float h=max(.01,p.y-floorHeight);
    vec3 target=curl(p-vec3(time*.37,0.,time*.09))*(.18+gust*1.35);
    float shear=clamp(log(1.+h*8.)/2.8,.12,1.25);
    target.xz+=wind*shear;
    vec2 gradient=textureLod(landscape,p.xz/512.,0.).gb;
    target.y=target.y*smoothstep(.02,.8,h)+dot(gradient,wind)*exp(-h*.65)*.7;
    target.y-=fresh?.42+variation.x*.45:.14+variation.x*.30;
    float drag=salt?6.:(fresh?1.5:3.6);
    v+=(target-v)*(1.-exp(-dt*drag));
    if(salt)v.y-=7.5*dt;
    v.x+=sin(time*(1.4+variation.x*2.)+variation.z*19.)*.06*dt;
    p+=v*dt;
    floorHeight=ground(p.xz);
    bool contact=p.y<floorHeight+.018;
    if(contact){
        if(salt){p.y=floorHeight+.02;v.y=.23+gust*(.5+variation.y*1.35);}
        else{p.y=floorHeight+(fresh?10.+variation.y*3.:.3+variation.y*5.);v.y=-.2;}
    }
    float span=salt?48.:(fresh?22.:36.);
    p.xz=camera.xz+mod(p.xz-camera.xz+span*.5,span)-span*.5;
    if(p.y>floorHeight+15.)p.y=floorHeight+.1;
    next_position=p;next_velocity=v;next_shape=shape;
    next_character=character;
    next_character.z=salt?.2+.8*smoothstep(.08,.55,gust):.85+.15*storm;
    next_contacts=contacts+(contact?1.:0.);
    gl_Position=vec4(0.);
}
