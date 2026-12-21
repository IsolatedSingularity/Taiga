#version 330
uniform vec2 resolution;
uniform vec3 camera;
uniform mat3 basis;
uniform float time, gust, breath, storm, rain, interaction;
uniform sampler2D concreteAlbedo, concreteNormal, concreteRoughness;
uniform vec3 winterAir; // crystal air, ice fog, ground drift
uniform vec2 windTravel;
uniform vec3 sun;
uniform float daylight, starlight;
uniform sampler2D snow, noiseTex, skyPhoto, starMap, footprints;
uniform sampler3D cloudVolume, atmosphere;
uniform vec2 footprintCenter;
uniform float footprintDecay;
in vec2 uv;
layout(location=0) out vec4 frag;
layout(location=1) out float sceneDepth;
const vec3 moon=vec3(.512,.423,.748);
const float PI=3.14159265;
#include "terrain.glsl"
#include "landmarks.glsl"
uniform float exposure;

float noise(vec2 p){return texture(noiseTex,p/512.).r;}
float hash(vec2 p){return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5453);}
float duneFast(vec2 p){return textureLod(landscape,p/512.,0.).r;}
float mark(vec2 p){
    vec2 q=(p-footprintCenter)/32.+.5;
    if(any(lessThan(q,vec2(.01)))||any(greaterThan(q,vec2(.99))))return 0.;
    return textureLod(footprints,q,0.).r*footprintDecay;
}
float terrain(vec2 p){return duneFast(p)+textureLod(snow,p/32.,0.).r*.28-mark(p)*.115;}
float terrainFar(vec2 p){return duneFast(p)+textureLod(snow,p/32.,0.).r*.28;}
float lowFog(float rayLength,float endY,float camGround,float endGround){
    // Integrate an exponential 3 m near-ground layer relative to local terrain elevation.
    float h0=max(0.,camera.y-camGround),h1=max(0.,endY-endGround);
    float delta=h1-h0;
    return abs(delta)<.01?rayLength*exp(-h0/3.):rayLength*3.*(exp(-h0/3.)-exp(-h1/3.))/delta;
}
vec3 sunlight(){
    float warmth=1.-smoothstep(.0,.11,sun.y);
    return mix(vec3(3.1,2.2,1.5),vec3(2.9,1.45,.72),warmth)*smoothstep(-.014,.025,sun.y);
}
vec3 ambientLight(){return mix(vec3(.017,.028,.058),vec3(.085,.135,.205),daylight);}
vec2 panorama(vec3 rd){return vec2(atan(rd.x,rd.z)/(2.*PI)+.5,.5-asin(clamp(rd.y,-1.,1.))/PI);}
vec3 starfield(vec3 rd){
    float angle=time*.0000727;
    vec3 axis=normalize(vec3(0.,.64,.77));
    rd=rd*cos(angle)+cross(axis,rd)*sin(angle)+axis*dot(axis,rd)*(1.-cos(angle));
    rd=mat3(.866,0.,.5, 0.,1.,0., -.5,0.,.866)*rd;
    vec3 stars=texture(starMap,panorama(rd)).rgb;
    return pow(stars,vec3(1.35))*.65*smoothstep(.01,.20,rd.y);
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
    if(starlight>.001)col+=starfield(rd)*starlight;
    if(disks){
        float d=length(rd-sun);
        float visible=smoothstep(-.01,.0,sun.y);
        if(visible>.001){
            col+=vec3(7.,3.4,1.2)*(1.-smoothstep(.0046,.0063,d))*visible;
            col+=vec3(.21,.095,.035)*exp(-d*35.)*visible;
            float angular=acos(clamp(dot(rd,sun),-1.,1.));
            float iceWeather=(.45+.55*sin(time*.008+.4))*(1.-gust*.65);
            float ring=exp(-pow((angular-.384)/.013,2.));
            col+=vec3(.035,.024,.016)*ring*iceWeather*visible;
            float horizontal=acos(clamp(dot(normalize(rd.xz+vec2(.00001)),normalize(sun.xz+vec2(.00001))),-1.,1.));
            float pillar=exp(-pow(horizontal/.013,2.))*exp(-abs(rd.y-sun.y)*18.);
            col+=vec3(.055,.019,.006)*pillar*iceWeather*visible;
        }
        float md=length(rd-moon);
        float moonDisk=1.-smoothstep(.0068,.0078,md);
        if(moonDisk>.001){
            vec3 tangent=normalize(cross(vec3(0,1,0),moon));
            vec3 bitangent=cross(moon,tangent);
            vec2 mq=vec2(dot(rd-moon,tangent),dot(rd-moon,bitangent))/.0074;
            float surface=sqrt(max(0.,1.-dot(mq,mq)));
            float phase=max(0.,dot(vec3(mq,surface),normalize(vec3(-.58,.12,.80))));
            float maria=.7+.3*texture(cloudVolume,vec3(mq*.32,.21)).r;
            col+=vec3(.65,.74,.91)*moonDisk*(.06+phase)*maria*(.1+.9*starlight);
        }
        col+=vec3(.005,.008,.015)*exp(-md*13.)*(1.-daylight);
    }
    return col;
}
vec3 sky(vec3 rd){
    vec3 col=skyBase(rd,true);
    if(rd.y<-.025)return col;
    // One photographed cloud field. No disconnected cirrus and cumulus sheets.
    vec2 q=panorama(rd);
    q.x+=.20-time*.000018-windTravel.x*.000004;
    q+=vec2(sin(q.y*17.+time*.003),sin(q.x*19.-time*.002))*.0012;
    vec4 photo=texture(skyPhoto,q);
    float structure=clamp(log2(1.+dot(photo.rgb,vec3(.3,.5,.2))*3.)*.55,.08,1.2);
    float toward=pow(max(dot(rd,sun),0.),3.);
    float sunset=smoothstep(-.17,.04,sun.y);
    vec3 light=mix(vec3(.008,.014,.027),vec3(.018,.028,.047),structure)*(1.-daylight);
    light+=mix(vec3(.20,.28,.40),vec3(.82,.41,.23),.20+.60*toward)*sunset*(.24+.76*structure);
    float cover=photo.a*smoothstep(-.01,.035,rd.y);
    col=mix(col,light,cover*.97);
    float overcast=max(storm,rain*.94)*(.70+.28*photo.a);
    col=mix(col,mix(vec3(.015,.024,.040),vec3(.075,.10,.13),rain)*(.65+.55*structure),overcast);
    return col;
}
float intersectTerrain(vec3 ro,vec3 rd,float maxDist){
    if(rd.y>.55)return -1.;
    float limit=min(420.,maxDist);
    float t=.12,previous=t;
    if(ro.y>9.0 && rd.y<0.)t=max(t,(ro.y-9.0)/-rd.y);
    if(t>limit)return -1.;
    for(int i=0;i<96;i++){
        vec3 p=ro+rd*t;
        float h=p.y-(t<36.?terrain(p.xz):terrainFar(p.xz));
        if(h<max(.008,t*.00045)){
            float lo=previous,hi=t;
            for(int j=0;j<5;j++){
                float mid=(lo+hi)*.5;
                vec3 mp=ro+rd*mid;
                float mh=mid<36.?terrain(mp.xz):terrainFar(mp.xz);
                if(mp.y>mh)lo=mid;else hi=mid;
            }
            return (lo+hi)*.5;
        }
        previous=t;
        t+=max(.025,h*.78/(abs(rd.y)+.65));
        if(t>limit || (p.y>9.2 && rd.y>0.))break;
    }
    // The unresolved horizon merges with aerial haze instead of exposing sky holes.
    return (rd.y<0. && maxDist>=420.)?min(t,420.):-1.;
}
void main(){
    vec2 q=uv*2.-1.;q.x*=resolution.x/resolution.y;
    vec3 rd=normalize(basis*vec3(q*.63,1.));
    // Trace the opaque monument first so terrain rays stop early and occluded terrain shading is skipped.
    float building=landmarkVisibility>.001?traceLandmark(camera,rd,2800.):-1.;
    float terrainLimit=(building>0. && landmarkVisibility>.999)?building:2800.;
    float distance=intersectTerrain(camera,rd,terrainLimit);
    bool hitBuilding=building>0. && (distance<0. || building<distance);
    bool opaqueBuilding=hitBuilding && landmarkVisibility>.999;
    sceneDepth=hitBuilding?building:(distance>0.?distance:10000.);
    float camGround=duneFast(camera.xz);
    // Use directionally muted aerial haze so forward Mie glare does not wash out shadowed facades.
    vec3 rawHaze=skyBase(normalize(vec3(rd.x,.045,rd.z)),false);
    vec3 haze=mix(rawHaze,vec3(dot(rawHaze,vec3(.299,.587,.114)))*vec3(.88,.94,1.06),.42*daylight);
    haze=min(haze,vec3(.62,.58,.54)*daylight+vec3(.12,.16,.24)*(1.-daylight));
    haze=mix(haze,vec3(.015,.024,.040)*.9,storm);
    haze=mix(haze,vec3(.055,.075,.098),rain*.95);
    vec3 col=vec3(0.);
    if(!opaqueBuilding){
        if(distance<0.)col=sky(rd);
        else{
            vec3 p=camera+rd*distance;
            float e=.045;
            vec4 m=textureLod(snow,p.xz/32.,clamp(log2(max(distance*.018,1.)),0.,4.));
            float detail=1.-smoothstep(18.,95.,distance);
            vec2 slope=textureLod(landscape,p.xz/512.,0.).gb;
            slope+=m.gb*detail*.28;
            float footprint=distance<36.?mark(p.xz):0.;
            vec2 imprintSlope=vec2(0.);
            if(distance<36.){
                imprintSlope=vec2(mark(p.xz+vec2(e,0))-mark(p.xz-vec2(e,0)),mark(p.xz+vec2(0,e))-mark(p.xz-vec2(0,e)))/(2.*e);
                slope-=imprintSlope*.115;
            }
            vec2 grainNormal=vec2(noise(p.xz*1400.),noise(p.xz*1400.+137.))-.5;
            vec3 n=normalize(vec3(-slope.x-grainNormal.x*.23*detail,1.,-slope.y-grainNormal.y*.23*detail));
            vec3 keyDir=daylight>.1?sun:moon;
            float shade=1.;
            for(int i=0;i<8;i++){
                float d=.25*pow(2.05,float(i));
                float blocker=terrainFar(p.xz+keyDir.xz*d);
                shade=min(shade,smoothstep(-.018,.045,p.y+keyDir.y*d-blocker));
                if(shade<.01)break;
            }
            float ndl=max(dot(n,sun),0.);
            float moonlit=max(dot(n,moon),0.);
            float ao=clamp(.94+m.r*1.5,.74,1.);
            float landShadow=1.;
            if(landmarkVisibility>.05 && length(p.xz-landmarkOrigin.xz)<950.){
                float ray=1.;
                for(int j=0;j<10;j++){
                    float d=landmarkSDF(p+keyDir*ray+vec3(0.,.08,0.));
                    landShadow=min(landShadow,clamp(8.*d/ray,0.,1.));
                    if(landShadow<.01)break;
                    ray+=clamp(d,1.,95.);
                }
            }
            shade*=mix(1.,landShadow,landmarkVisibility);
            // Retain the direction of the sun in broad, cool hollows.
            float horizon=clamp(1.-length(slope)*.38,.72,1.);
            col=ambientLight()*ao*horizon+sunlight()*ndl*shade;
            col+=vec3(.045,.063,.105)*moonlit*(1.-daylight)*shade;
            float back=pow(max(dot(rd,sun),0.),12.);
            col+=vec3(.16,.075,.025)*back*shade*daylight*(.25+ndl);
            // A compressed footprint breaks the bright powder layer and exposes dense snow.
            float compression=smoothstep(.12,.82,footprint);
            float lip=clamp(length(imprintSlope)*.075,0.,.22)*(1.-compression);
            col*=1.-compression*(.30+rain*.16);col+=ambientLight()*lip*1.8;
            if(rain>.002){
                float exposed=1.-coveredOverhead(p-landmarkOrigin);
                float wet=rain*clamp(.22+compression*.68+smoothstep(.58,.75,noise(p.xz*4.))*.35,0.,1.)*exposed;
                col*=1.-wet*.26;
                if(wet>.002){
                    // Soft overcast sky tint rather than sharp unblurred clouds/sun mirror on snow.
                    vec3 reflected=mix(vec3(.06,.085,.115),skyBase(normalize(vec3(rd.x,.25,rd.z)),false),.22);
                    float fresnel=.02+.98*pow(1.-max(dot(n,-rd),0.),5.);
                    col=mix(col,reflected,wet*clamp(fresnel*.55,.02,.42));
                    vec3 wetKey=normalize(mix(moon,sun,daylight)-rd);
                    col+=mix(vec3(.035,.06,.10),vec3(.32,.26,.19),daylight)*pow(max(dot(n,wetKey),0.),96.)*wet;
                    // Jittered splash rings on wet exposed surfaces.
                    vec2 cell=floor(p.xz*3.);
                    vec2 jitter=vec2(hash(cell+3.1),hash(cell+7.7))-.5;
                    vec2 offset=fract(p.xz*3.)-.5-jitter*.55;
                    float tick=fract(time*1.7+hash(cell));float ring=exp(-pow((length(offset)-tick*.36)/.018,2.));
                    float splash=ring*(1.-tick)*step(.70,hash(cell+11.));
                    col+=vec3(.07,.10,.13)*splash*wet*exposed*detail;
                }
            }
            col*=.94+.06*clamp(m.a,-1.,1.);
            float grain=noise(p.xz*8500.);
            float spec=pow(max(dot(n,normalize(sun-rd)),0.),65.);
            col+=vec3(.8,.64,.43)*smoothstep(.78,.89,grain)*(.08+spec)*1.5*detail*daylight*shade;
            // A discontinuous wind-polished crust between powder deposits.
            float crust=smoothstep(.48,.72,noise(p.xz*7.));
            vec3 key=mix(moon,sun,daylight);
            float sheen=pow(max(dot(n,normalize(key-rd)),0.),32.);
            col+=mix(vec3(.028,.044,.074),vec3(.32,.23,.15),daylight)*sheen*crust;
            // Moving granules in the upper millimetres, not a sliding whole terrain.
            float mobile=noise((p.xz-windTravel*.65)*180.);
            col*=1.+(mobile-.5)*.10*(.25+gust)*detail*(1.-crust*.7);
            float fog=1.-exp(-(distance*(.003+gust*gust*.010+storm*.018)+lowFog(distance,p.y,camGround,duneFast(p.xz))*(winterAir.y*.018+winterAir.z*.025)));
            col=mix(col,haze,fog);
        }
    }
    vec3 background=col;
    if(hitBuilding){
        vec3 p=camera+rd*building;vec3 local=p-landmarkOrigin;
        vec3 n=landmarkNormal(p);
        float occlusion=clamp(landmarkSDF(p+n*.8)/.8,.18,1.);
        // World-space 4 m photographic material, with separate normal and roughness maps.
        vec3 weights=pow(abs(n),vec3(8.));weights/=max(dot(weights,vec3(1.)),.001);
        vec2 ux=local.zy/4.,uy=local.xz/4.,uz=local.xy/4.;
        vec3 albedo=texture(concreteAlbedo,ux).rgb*weights.x+texture(concreteAlbedo,uy).rgb*weights.y+texture(concreteAlbedo,uz).rgb*weights.z;
        float rough=texture(concreteRoughness,ux).r*weights.x+texture(concreteRoughness,uy).r*weights.y+texture(concreteRoughness,uz).r*weights.z;
        vec3 tx=texture(concreteNormal,ux).xyz*2.-1.,ty=texture(concreteNormal,uy).xyz*2.-1.,tz=texture(concreteNormal,uz).xyz*2.-1.;
        vec3 perturb=vec3(0.,tx.y,tx.x)*weights.x+vec3(ty.x,0.,ty.y)*weights.y+vec3(tz.x,tz.y,0.)*weights.z;
        float reliefFade=1.-smoothstep(80.,450.,building);
        n=normalize(n+perturb*.48*reliefFade);
        float broad=noise(local.xz*2.9+local.y*.045);
        vec2 facade=abs(n.x)>abs(n.z)?local.zy:local.xy;
        float pour=1.-smoothstep(.015,.065,abs(mod(local.y+6.,12.)-6.));
        float seam=1.-smoothstep(.025,.085,abs(mod(facade.x+4.,8.)-4.));
        float runoff=smoothstep(.46,.78,noise(vec2(facade.x*14.,local.y*.35)));
        vec3 concrete=pow(albedo,vec3(2.2))*.72*(.72+.28*broad);
        concrete*=1.-pour*.26-seam*.22;concrete*=1.-runoff*.18;
        float frost=smoothstep(.3,.88,n.y)*(1.-rain*.82);
        concrete=mix(concrete,vec3(.44,.53,.62),frost);
        concrete*=1.-rain*.35;rough=mix(rough,.22,rain*.8);
        vec3 keyDir=daylight>.1?sun:moon;
        float lit=max(dot(n,sun),0.);float shade=1.,stepLength=.18;
        for(int j=0;j<8;j++){
            float d=landmarkSDF(p+n*.06+keyDir*stepLength);
            shade=min(shade,clamp(9.*d/stepLength,0.,1.));
            if(shade<.01)break;
            stepLength+=clamp(d,.3,45.);
        }
        vec3 light=ambientLight()*1.7*occlusion+sunlight()*lit*shade*(1.-rain*.83);
        light+=vec3(.045,.065,.10)*max(dot(n,moon),0.)*(1.-daylight)*shade;
        col=concrete*light;
        if(rain>.002){
            vec3 reflected=mix(vec3(.055,.075,.098),skyBase(reflect(rd,n),false),.15);
            float fresnel=.025+.975*pow(1.-max(dot(n,-rd),0.),5.);
            col+=reflected*rain*fresnel*(1.-rough)*.75;
        }
        // Recessed joints and low utility apertures provide repeated human-scale cues.
        float slit=exp(-abs(mod(local.y+8.,16.)-8.)*5.);
        float led=step(.84,hash(floor(vec2(facade.x/3.,(local.y+8.)/16.))));
        float insideDoor=smoothstep(6.,2.,abs(local.z)-300.);
        float groundGuide=exp(-abs(abs(local.x)-4.55)*2.4)*exp(-abs(local.y-3.5)*2.4)*insideDoor;
        float crossGuide=exp(-abs(abs(local.z-35.)-5.05)*2.4)*exp(-abs(local.y-3.5)*2.4);
        vec3 lamp=mix(vec3(.82,.23,.055),vec3(.08,.37,.49),rain);
        float lampFade=1.-smoothstep(40.,260.,building);
        col+=lamp*(slit*led*.08*lampFade+groundGuide*.45+crossGuide*.45)*(1.+interaction*.65);
        float fog=1.-exp(-(building*(.00024+gust*gust*.00038+storm*.00035+rain*.00065)+lowFog(building,p.y,camGround,duneFast(p.xz))*(winterAir.y*.018+winterAir.z*.025)));
        col=opaqueBuilding?mix(col,haze,fog):mix(background,mix(col,haze,fog),landmarkVisibility);
    }
    float farLimit=min(sceneDepth,80.);
    float transport=.24+.76*smoothstep(.08,.72,gust);
    if(transport>0. && rain<.98){
        for(int i=7;i>=0;i--){
            float f=(float(i)+.5)/8.;
            float t=farLimit*(.30+.70*f);
            vec3 p=camera+rd*t;
            float h=p.y-duneFast(p.xz);
            if(h>.02 && h<3.5){
                vec2 adv=p.xz-windTravel;
                vec2 swirl=vec2(sin(adv.y*.27+time*.19),cos(adv.x*.23-time*.17));
                vec3 pq=vec3((adv+swirl*2.)*.10,h*.22-time*.015);
                float cloud=texture(cloudVolume,pq).r;
                float grit=texture(cloudVolume,pq*3.3+vec3(0.,0.,time*.07)).g;
                float density=smoothstep(.43,.69,cloud)*(.35+grit)*exp(-h/(.18+gust*.65));
                density*=(1.-rain)*transport*(.18+farLimit*.008)*smoothstep(.5,2.,t)*(1.+winterAir.z*1.8);
                vec3 powder=ambientLight()*1.9+sunlight()*.16*pow(max(dot(rd,sun),0.),4.);
                powder+=vec3(.03,.045,.075)*(1.-daylight);
                col=mix(col,powder,clamp(density,0.,.35));
            }
            // Suspended, wind-advected curtains are separate from the low ground sheet.
            // Extinction varies in space; the huge silhouette disappears in gusts and returns.
            if(storm>.001 && coveredOverhead(p-landmarkOrigin)<.5){
                vec3 volumePoint=vec3((p.xz-windTravel*1.1)*.025,p.y*.035+time*.008);
                float veil=texture(cloudVolume,volumePoint).r;
                float filament=texture(cloudVolume,volumePoint*2.8+vec3(0.,time*.012,0.)).g;
                float extinction=storm*(.0015+.021*gust*gust)*smoothstep(.36,.70,veil)*(.5+filament);
                float opacity=1.-exp(-extinction*farLimit/8.);
                vec3 suspended=ambientLight()*2.2+sunlight()*.075+vec3(.020,.029,.040)*(1.-daylight);
                col=mix(col,suspended,opacity);
            }
        }
    }
    float edge=pow(abs(uv.x-.5)*2.,5.)*pow(1.-uv.y,3.);
    col=mix(col,ambientLight()*1.5,edge*breath*.065);
    col*=1.-.07*pow(length((uv-.5)*1.25),2.);
    col*=exposure;
    col=col/(col+.72);
    col=pow(max(col,vec3(0.)),vec3(1./2.2));
    frag=vec4(col,1.);
}

