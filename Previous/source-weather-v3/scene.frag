#version 330
uniform vec2 resolution;
uniform vec3 camera;
uniform mat3 basis;
uniform float time, gust, breath;
uniform vec2 windTravel;
uniform vec3 sun;
uniform float daylight, starlight;
uniform sampler2D snow, noiseTex, clouds, footprints;
uniform sampler3D cloudVolume, atmosphere;
uniform vec2 footprintCenter;
in vec2 uv;
layout(location=0) out vec4 frag;
layout(location=1) out float sceneDepth;
const vec3 moon=vec3(.512,.423,.748);
const float PI=3.14159265;
#include "terrain.glsl"

float noise(vec2 p){return texture(noiseTex,p/512.).r;}
float hash(vec2 p){return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5453);}
float terrain(vec2 p){return duneHeight(p)+textureLod(snow,p/32.,0.).r;}
float mark(vec2 p){
    vec2 q=(p-footprintCenter)/32.+.5;
    if(any(lessThan(q,vec2(.01)))||any(greaterThan(q,vec2(.99))))return 0.;
    return texture(footprints,q).r;
}
vec3 sunlight(){
    float warmth=1.-smoothstep(.0,.11,sun.y);
    return mix(vec3(4.8,3.2,1.9),vec3(3.8,1.22,.40),warmth)*smoothstep(-.014,.025,sun.y);
}
vec3 ambientLight(){return mix(vec3(.017,.028,.058),vec3(.13,.22,.39),daylight);}
float cloudDensity(vec3 p){
    float h=(length(p+vec3(0.,30000.,0.))-31400.)/800.;
    float profile=smoothstep(0.,.17,h)*(1.-smoothstep(.57,1.,h));
    vec2 advection=windTravel*.55+vec2(time*1.15,time*.42);
    vec3 q=vec3(p.x-advection.x,p.y,p.z-advection.y)*.00019+vec3(0.,time*.000007,0.);
    float coverage=textureLod(clouds,(p.xz-advection)*.000026+vec2(0.,.137),0.).r;
    vec2 n=textureLod(cloudVolume,q,0.).rg;
    float erosion=textureLod(cloudVolume,q*5.7+vec3(time*.000007,0.,0.),0.).g;
    float small=textureLod(cloudVolume,q*15.3,0.).r;
    return max(0.,(n.r-(.49-coverage*.08)-erosion*.40-small*.09))*profile*12.;
}
float shellDistance(vec3 rd,float radius){
    float b=30000.*rd.y;
    return -b+sqrt(b*b+radius*radius-30000.*30000.);
}
vec3 starfield(vec3 rd){
    float angle=time*.00012;
    vec3 axis=normalize(vec3(.0,.64,.77));
    rd=rd*cos(angle)+cross(axis,rd)*sin(angle)+axis*dot(axis,rd)*(1.-cos(angle));
    vec2 sph=vec2(atan(rd.x,rd.z),asin(clamp(rd.y,-1.,1.)));
    vec2 grid=sph*185.;
    vec2 cell=floor(grid);
    float pixel=max(length(fwidth(grid)),.35);
    vec3 stars=vec3(0.);
    for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){
        vec2 id=cell+vec2(x,y);
        float r=hash(id);
        if(r>.989){
            vec2 offset=vec2(hash(id+19.),hash(id-37.));
            float d=length(grid-id-offset);
            float width=max(.12,pixel*.42);
            float magnitude=pow((r-.989)/.011,3.);
            float spot=exp(-d*d/(width*width))*min(1.,.33/(width*width));
            float twinkle=.88+.12*sin(time*(1.5+r)+r*753.);
            stars+=mix(vec3(.58,.74,1.),vec3(1.,.76,.48),hash(id+71.))*spot*(.24+magnitude*1.4)*twinkle;
        }
    }
    float band=exp(-pow(dot(rd,normalize(vec3(.40,.55,-.73)))/.14,2.));
    float dust=texture(cloudVolume,rd*1.6).r;
    stars+=vec3(.007,.009,.017)*band*smoothstep(.35,.72,dust);
    return stars*smoothstep(.01,.20,rd.y);
}
vec3 skyBase(vec3 rd,bool disks){
    float h=max(rd.y,0.);
    float az=dot(normalize(rd.xz+vec2(.00001)),normalize(sun.xz));
    float elevation=asin(sun.y)*180./PI;
    vec3 coord=vec3(sqrt(h),az*.5+.5,clamp((elevation+18.)/24.,0.,1.));
    coord=coord*vec3(95./96.,47./48.,39./40.)+vec3(.5/96.,.5/48.,.5/40.);
    vec3 col=texture(atmosphere,coord).rgb*.68;
    float twilight=exp(-pow((elevation+4.)/5.,2.));
    col+=vec3(.012,.023,.055)*daylight+vec3(.024,.019,.048)*twilight;
    col+=vec3(.0018,.0037,.010)*(1.-daylight)*(1.+1.4*exp(-h*8.));
    float arch=exp(-pow((h-(.08+max(-sun.y,0.)*.8))/.065,2.));
    col+=vec3(.052,.013,.027)*arch*twilight*pow(max(-az,0.),2.);
    col+=starfield(rd)*starlight;
    if(disks){
        float d=length(rd-sun);
        float visible=smoothstep(-.01,.0,sun.y);
        col+=vec3(7.,3.4,1.2)*(1.-smoothstep(.0046,.0063,d))*visible;
        col+=vec3(.21,.095,.035)*exp(-d*35.)*visible;
        float angular=acos(clamp(dot(rd,sun),-1.,1.));
        float iceWeather=(.45+.55*sin(time*.008+.4))*(1.-gust*.65);
        float ring=exp(-pow((angular-.384)/.013,2.));
        col+=vec3(.035,.024,.016)*ring*iceWeather*visible;
        float horizontal=acos(clamp(dot(normalize(rd.xz),normalize(sun.xz)),-1.,1.));
        float pillar=exp(-pow(horizontal/.013,2.))*exp(-abs(rd.y-sun.y)*18.);
        col+=vec3(.055,.019,.006)*pillar*iceWeather*visible;
        float md=length(rd-moon);
        float moonDisk=1.-smoothstep(.0068,.0078,md);
        vec3 tangent=normalize(cross(vec3(0,1,0),moon));
        vec3 bitangent=cross(moon,tangent);
        vec2 mq=vec2(dot(rd-moon,tangent),dot(rd-moon,bitangent))/.0074;
        float surface=sqrt(max(0.,1.-dot(mq,mq)));
        float phase=max(0.,dot(vec3(mq,surface),normalize(vec3(-.58,.12,.80))));
        float maria=.7+.3*texture(cloudVolume,vec3(mq*.32,.21)).r;
        col+=vec3(.65,.74,.91)*moonDisk*(.06+phase)*maria*(.1+.9*starlight);
        col+=vec3(.005,.008,.015)*exp(-md*13.)*(1.-daylight);
    }
    return col;
}
vec3 sky(vec3 rd){
    vec3 col=skyBase(rd,true);
    if(rd.y<-.025)return col;
    float begin=shellDistance(rd,31400.);
    float end=shellDistance(rd,32200.);
    float stepLength=(end-begin)/16.;
    float trans=1.;
    vec3 sum=vec3(0.);
    float phase=.45+1.6*pow(max(dot(rd,sun),0.),12.);
    vec3 solar=mix(vec3(.63,.76,1.),vec3(2.0,.66,.26),1.-smoothstep(-.02,.35,sun.y));
    solar*=smoothstep(-.16,.025,sun.y);
    vec3 moonLight=vec3(.035,.052,.089)*(1.-daylight);
    for(int i=0;i<16;i++){
        vec3 p=rd*(begin+(float(i)+.5)*stepLength)+vec3(camera.x,0.,camera.z);
        float d=cloudDensity(p);
        if(d>.001){
            float occlusion=cloudDensity(p+sun*180.)*.65+cloudDensity(p+sun*430.)*.9;
            float lit=exp(-occlusion*3.1);
            float powder=1.-exp(-d*4.);
            vec3 light=ambientLight()*(.23+.35*powder)+solar*(.065+lit*phase)*(.65+.35*powder)+moonLight;
            float a=1.-exp(-d*stepLength*.004);
            sum+=trans*light*a;trans*=1.-a;
        }
        if(trans<.025)break;
    }
    col=col*trans+sum;
    vec3 cp=rd*shellDistance(rd,34500.);
    vec2 cq=cp.xz*.000047+vec2(-time*.00014,.21+time*.000045);
    float curl=texture(clouds,cq*.7).r;
    float cirrus=texture(noiseTex,cq*vec2(2.8,7.)+curl*.2).b;
    float veil=smoothstep(.57,.73,cirrus)*.20*smoothstep(.02,.18,rd.y);
    col=mix(col,ambientLight()*.8+solar*.28,veil);
    return col;
}
float intersectTerrain(vec3 ro,vec3 rd){
    if(rd.y>.55)return -1.;
    float t=.12,previous=t;
    if(ro.y>1.9 && rd.y<0.)t=max(t,(ro.y-1.9)/-rd.y);
    for(int i=0;i<92;i++){
        vec3 p=ro+rd*t;
        float h=p.y-terrain(p.xz);
        if(h<max(.008,t*.00035)){
            float lo=previous,hi=t;
            for(int j=0;j<5;j++){
                float mid=(lo+hi)*.5;
                vec3 mp=ro+rd*mid;
                if(mp.y>terrain(mp.xz))lo=mid;else hi=mid;
            }
            return (lo+hi)*.5;
        }
        previous=t;
        t+=max(.025,h*.75/(abs(rd.y)+.65));
        if(t>420. || p.y>2.1 && rd.y>0.)break;
    }
    // The unresolved horizon merges with aerial haze instead of exposing sky holes.
    return rd.y<0.?min(t,420.):-1.;
}
void main(){
    vec2 q=uv*2.-1.;q.x*=resolution.x/resolution.y;
    vec3 rd=normalize(basis*vec3(q*.63,1.));
    float distance=intersectTerrain(camera,rd);
    sceneDepth=distance>0.?distance:10000.;
    vec3 haze=skyBase(normalize(vec3(rd.x,.025,rd.z)),false);
    vec3 col;
    if(distance<0.)col=sky(rd);
    else{
        vec3 p=camera+rd*distance;
        float e=.045;
        vec4 m=textureLod(snow,p.xz/32.,clamp(log2(max(distance*.018,1.)),0.,4.));
        float detail=1.-smoothstep(18.,95.,distance);
        vec2 slope=vec2(duneHeight(p.xz+vec2(e,0))-duneHeight(p.xz-vec2(e,0)),duneHeight(p.xz+vec2(0,e))-duneHeight(p.xz-vec2(0,e)))/(2.*e);
        slope+=m.gb*detail;
        float footprint=mark(p.xz);
        vec2 imprintSlope=vec2(mark(p.xz+vec2(e,0))-mark(p.xz-vec2(e,0)),mark(p.xz+vec2(0,e))-mark(p.xz-vec2(0,e)))/(2.*e);
        slope-=imprintSlope*.045;
        vec2 grainNormal=vec2(noise(p.xz*1400.),noise(p.xz*1400.+137.))-.5;
        vec3 n=normalize(vec3(-slope.x-grainNormal.x*.23*detail,1.,-slope.y-grainNormal.y*.23*detail));
        float shade=1.;
        for(int i=0;i<7;i++){
            float d=.17*pow(1.92,float(i));
            float blocker=terrain(p.xz+sun.xz*d);
            shade=min(shade,smoothstep(-.018,.045,p.y+sun.y*d-blocker));
        }
        float ndl=max(dot(n,sun),0.);
        float moonlit=max(dot(n,moon),0.);
        float ao=clamp(.94+m.r*1.5,.74,1.);
        col=ambientLight()*ao+sunlight()*ndl*shade;
        col+=vec3(.045,.063,.105)*moonlit*(1.-daylight);
        float back=pow(max(dot(rd,sun),0.),12.);
        col+=vec3(.16,.075,.025)*back*shade*daylight*(.25+ndl);
        col*=1.-footprint*.24;
        col*=.94+.06*clamp(m.a,-1.,1.);
        float grain=noise(p.xz*8500.);
        float spec=pow(max(dot(n,normalize(sun-rd)),0.),65.);
        col+=vec3(.8,.64,.43)*smoothstep(.78,.89,grain)*(.08+spec)*1.5*detail*daylight*shade;
        float fog=1.-exp(-distance*(.003+gust*gust*.012));
        col=mix(col,haze,fog);
    }
    float farLimit=min(sceneDepth,80.);
    float transport=smoothstep(.14,.75,gust);
    if(transport>0.){
        for(int i=7;i>=0;i--){
            float f=(float(i)+.5)/8.;
            float t=farLimit*(.30+.70*f);
            vec3 p=camera+rd*t;
            float h=p.y-duneHeight(p.xz);
            if(h>.02 && h<3.5){
                vec2 adv=p.xz-windTravel;
                vec2 swirl=vec2(sin(adv.y*.27+time*.19),cos(adv.x*.23-time*.17));
                vec3 pq=vec3((adv+swirl*2.)*.10,h*.22-time*.015);
                float cloud=texture(cloudVolume,pq).r;
                float grit=texture(cloudVolume,pq*3.3+vec3(0.,0.,time*.07)).g;
                float density=smoothstep(.43,.69,cloud)*(.35+grit)*exp(-h/(.18+gust*.65));
                density*=transport*(.18+farLimit*.008)*smoothstep(.5,2.,t);
                vec3 powder=ambientLight()*1.5+sunlight()*.16*pow(max(dot(rd,sun),0.),4.);
                powder+=vec3(.03,.045,.075)*(1.-daylight);
                col=mix(col,powder,clamp(density,0.,.35));
            }
        }
    }
    float edge=pow(abs(uv.x-.5)*2.,5.)*pow(1.-uv.y,3.);
    col=mix(col,ambientLight()*1.5,edge*breath*.065);
    col*=1.-.07*pow(length((uv-.5)*1.25),2.);
    col=col/(col+.55);
    col=pow(max(col,vec3(0.)),vec3(1./2.2));
    frag=vec4(col,1.);
}
