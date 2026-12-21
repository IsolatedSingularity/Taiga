#version 330
uniform vec3 camera;
uniform mat3 basis;
uniform vec2 resolution;
uniform float time;
uniform float windTravel;
uniform float gust;
in vec2 corner;
in vec4 seed;
out vec2 local;
out float alpha;
out float warmth;
void main(){
    bool powder=seed.w<.58;
    float span=powder?40.:30.;
    vec3 p=seed.xyz;
    p.x+=windTravel*(powder?2.7:1.15)*(.8+.4*fract(seed.z*.37));
    p.z+=windTravel*.32+sin(time*.42+seed.x)*.6;
    p.xz=mod(p.xz-camera.xz+span*.5,span)-span*.5+camera.xz;
    float turbulence=sin(time*1.3+seed.z*2.)*.18+sin(time*.79+seed.x)*.16;
    p.y=powder ? .16+mod(seed.y+time*.06,1.25)+abs(turbulence)*gust
               : mod(seed.y-time*(.42+seed.w*.26),10.);
    p.x+=turbulence*(.3+gust);
    vec3 delta=p-camera;
    vec3 v=transpose(basis)*delta;
    float dist=length(delta);
    float radius=powder ? .012+seed.w*.032 : .015+seed.w*.025;
    float radiusPixels=max(radius,v.z*1.26/resolution.y*.75);
    vec3 windView=transpose(basis)*vec3(1.,.08,.12);
    vec2 along=normalize(windView.xy+vec2(.001));
    vec2 across=vec2(-along.y,along.x);
    float stretch=powder?1.4+gust*3.8:1.+gust*.9;
    v.xy+=(along*corner.x*stretch+across*corner.y)*radiusPixels;
    gl_Position=vec4(v.x/(.63*resolution.x/resolution.y),v.y/.63,v.z-.02,v.z);
    local=corner;
    alpha=(powder?.48:.78)*smoothstep(.25,1.3,v.z)*(1.-smoothstep(span*.25,span*.49,dist));
    alpha*=powder ? .30+gust*.90 : .72+gust*.20;
    alpha*=smoothstep(.08,.32,p.y);
    if(!powder)alpha*=1.-smoothstep(8.6,10.,p.y);
    warmth=pow(max(dot(normalize(delta),vec3(-.273,.105,.9563)),0.),10.);
}
