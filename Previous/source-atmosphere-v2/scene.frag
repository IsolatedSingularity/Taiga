#version 330
uniform vec2 resolution;
uniform vec3 camera;
uniform mat3 basis;
uniform float time;
uniform float gust;
uniform float breath;
uniform sampler2D snow;
uniform sampler2D noiseTex;
uniform sampler2D clouds;
uniform float windTravel;
in vec2 uv;
out vec4 frag;
const vec3 sun = vec3(-.273, .105, .9563);
float noise(vec2 p){return texture(noiseTex,p/512.).r;}
float fbm(vec2 p){return noise(p)*.55+noise(p*2.03+19.)*.28+noise(p*4.07+43.)*.17;}
vec4 material(vec2 p){return texture(snow,p/32.);}
vec3 sky(vec3 rd, bool disk){
    float h=max(rd.y,0.);
    float facing=pow(max(dot(rd,sun),0.),8.);
    vec3 horizon=mix(vec3(.47,.58,.76),vec3(1.45,.69,.32),facing*.82);
    vec3 zenith=vec3(.035,.14,.32);
    vec3 col=mix(horizon,zenith,1.-exp(-h*4.6));
    float d=length(rd-sun);
    col+=vec3(1.0,.58,.24)*.18*exp(-d*5.);
    // Broad cloud masses on a curved sky projection, without directional stretching.
    vec2 cq=rd.xz/(max(rd.y,0.)+.32)*.20+vec2(time*.00065,.183);
    float density=texture(clouds,cq).r;
    float cover=smoothstep(.43,.60,density)*smoothstep(.015,.12,h);
    float litDensity=texture(clouds,cq+sun.xz*.013).r;
    float rim=clamp((density-litDensity)*8.,0.,1.);
    float thick=smoothstep(.49,.72,density);
    vec3 cloudShade=mix(vec3(.34,.40,.54),vec3(.57,.43,.44),facing*.60);
    vec3 cloudLight=mix(vec3(.91,.91,.89),vec3(1.38,.86,.49),facing);
    vec3 cloudCol=mix(cloudLight,cloudShade,thick*.73);
    cloudCol+=vec3(.35,.21,.10)*rim*(.3+facing);
    col=mix(col,cloudCol,cover*.88);
    float veil=exp(-pow((h-.055)/.026,2.))*.09;
    col=mix(col,vec3(.89,.69,.56),veil);
    if(disk){
        col+=vec3(1.0,.60,.26)*1.3*exp(-d*58.);
        col+=vec3(8.,5.8,3.2)*(1.-smoothstep(.0050,.0063,d))*(1.-cover*.75);
    }
    return col;
}
void main(){
    vec2 q=uv*2.-1.; q.x*=resolution.x/resolution.y;
    vec3 rd=normalize(basis*vec3(q*.63,1.));
    vec3 col=sky(rd,true);
    if(rd.y < -.0003){
        float t=-camera.y/rd.y;
        // The walkable surface is level; these offsets are centimetre-scale relief.
        for(int i=0;i<3;i++){
            vec2 xz=camera.xz+rd.xz*t;
            float height=material(xz).r;
            t=(height-camera.y)/rd.y;
        }
        vec3 p=camera+rd*t;
        vec4 m=material(p.xz);
        float detail=1.-smoothstep(12.,85.,t);
        vec2 fineUV=p.xz*10.;
        vec2 micro=vec2(noise(fineUV*120.),noise(fineUV*120.+137.))-.5;
        vec3 n=normalize(vec3(-m.g-micro.x*.20*detail,1.,-m.b-micro.y*.20*detail));
        float ndl=max(dot(n,sun),0.);
        float shade=1.;
        for(int i=1;i<=3;i++){
            float dist=float(i)*.23;
            float blocker=material(p.xz+sun.xz*dist).r;
            shade=min(shade,smoothstep(-.015,.022,p.y+sun.y*dist-blocker));
        }
        shade=mix(1.,shade,detail);
        float ao=clamp(.90+m.r*2.5,.72,1.);
        vec3 ambient=vec3(.19,.30,.49)*ao;
        vec3 direct=vec3(4.9,3.15,1.65)*ndl*shade;
        col=ambient+direct;
        // Soft forward scattering through rounded wind lips.
        float back=pow(max(dot(rd,sun),0.),12.);
        col+=vec3(.27,.19,.11)*back*(.25+ndl)*shade;
        col*=.96+.04*clamp(m.a,-1.,1.);
        // Sparse crystalline glints, attenuated before they alias at distance.
        vec3 halfVector=normalize(sun-rd);
        float spec=pow(max(dot(n,halfVector),0.),55.);
        float grain=noise(p.xz*9000.);
        col+=vec3(1.0,.83,.60)*smoothstep(.74,.85,grain)*(.12+spec)*2.0*detail;
        // Low powder sheets move coherently across the surface with the wind.
        vec2 windUV=(p.xz-vec2(windTravel*2.7,windTravel*.32))*vec2(4.,22.);
        float drift=smoothstep(.51,.69,fbm(windUV));
        float sweep=pow(noise(p.xz*3.-vec2(time*6.,time*.4)),2.);
        float blowing=drift*sweep*(.2+gust)*.95*smoothstep(1.,7.,t)*(1.-smoothstep(55.,180.,t));
        col=mix(col,vec3(.86,.86,.84)+vec3(.25,.13,.03)*back,blowing);
        float fog=1.-exp(-t*(.003+gust*.003));
        vec3 haze=sky(normalize(vec3(rd.x,.012,rd.z)),false);
        col=mix(col,haze,fog);
        // Three thin world-space layers give ground powder parallax and depth.
        for(int layer=0;layer<3;layer++){
            float layerHeight=.22+float(layer)*.39;
            float lt=(layerHeight-camera.y)/rd.y;
            if(lt>0. && lt<t){
                vec2 lp=camera.xz+rd.xz*lt;
                vec2 advected=lp-vec2(windTravel*2.7,windTravel*.32);
                float plume=texture(noiseTex,(advected*vec2(9.,38.)+float(layer)*83.)/512.).g;
                float patch=noise(advected*3.+float(layer)*43.);
                float density=smoothstep(.51,.70,plume)*smoothstep(.40,.65,patch);
                density*=(.12+gust*.62)*(1.-smoothstep(45.,140.,lt));
                col=mix(col,haze+vec3(.18,.14,.08),density);
            }
        }
    }
    // Gentle peripheral breath mist. The centre remains optically clear.
    float edge=pow(abs(uv.x-.5)*2.,5.)*pow(1.-uv.y,3.);
    col=mix(col,vec3(.72,.78,.85),edge*breath*.065);
    col*=1.-.08*pow(length((uv-.5)*1.25),2.);
    // Tone mapping precedes ordered palette dithering in the presentation pass.
    col=col/(col+.55);
    col=pow(col,vec3(1./2.2));
    frag=vec4(col,1.);
}
