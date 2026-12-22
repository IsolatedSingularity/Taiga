// Shared terrain elevation for all four winter biomes (matches source/biomes.py).
// Requires `landscape` sampler2D (512 m repeating base heightfield) and `biomeId` uniform.
uniform int biomeId;

float hash21(vec2 p){
    p=fract(p*vec2(123.34,456.21));
    p+=dot(p,p+45.32);
    return fract(p.x*p.y);
}

float valueNoise(vec2 p){
    vec2 i=floor(p),f=fract(p);
    f=f*f*(3.-2.*f);
    float a=hash21(i),b=hash21(i+vec2(1.,0.)),c=hash21(i+vec2(0.,1.)),d=hash21(i+vec2(1.,1.));
    return mix(mix(a,b,f.x),mix(c,d,f.x),f.y);
}

float mountainRing(vec2 p,float innerR,float outerR,float peakH){
    float r=length(p);
    float mask=smoothstep(innerR,outerR,r);
    if(mask<=.0001)return 0.;
    float a=atan(p.y,p.x);
    float ridge1=abs(sin(a*3.+.4)+.55*cos(a*7.-1.1)+.35*sin(a*13.+2.2));
    float ridge2=valueNoise(p*.0032)+.5*valueNoise(p*.0075+17.3)+.25*valueNoise(p*.016-9.1);
    float peaks=pow(clamp(ridge1*.32+ridge2*.48,0.,1.6),1.45);
    return mask*peakH*peaks;
}

float biomeMacroHeight(vec2 p,int b){
    float base=textureLod(landscape,p/512.,0.).r;
    float r=length(p);
    if(b==0){
        // Boreal Taiga: gentle rolling forest hills + soft valley clearing near spawn + alpine backdrop.
        float rolling=base*.82+sin(p.x*.0085)*cos(p.y*.0075)*4.2+sin((p.x+p.y)*.0042)*5.5;
        float clearFlat=1.-.65*exp(-dot(p,p)/(95.*95.));
        return rolling*clearFlat+mountainRing(p,460.,1650.,195.);
    }
    if(b==1){
        // Frozen Lake: flat glacial basin below LAKE_LEVEL (-1.6 m) with snowy shoreline & encircling peaks.
        float angle=atan(p.y,p.x);
        float shoreR=215.+26.*sin(angle*2.+.5)+18.*cos(angle*3.-.9)+12.*sin(angle*5.+1.7);
        float shoreT=smoothstep(shoreR-28.,shoreR+62.,r);
        float lakeBed=-4.2+.6*base;
        float bank=base*.95+3.8+smoothstep(shoreR+25.,shoreR+220.,r)*14.;
        return mix(lakeBed,bank,shoreT)+mountainRing(p,340.,1350.,275.);
    }
    if(b==2){
        // Alpine Ridge: high sweeping wind-carved pass, dramatic side slopes and towering peaks.
        float sp=(p.x-sin(p.y*.0055)*65.)/135.;
        float spine=exp(-sp*sp);
        float passY=18.*spine+sin(p.y*.0045)*14.+cos(p.x*.0062)*11.;
        float crag=abs(valueNoise(p*.011+4.2)-.5)*2.;
        float valley=mix(-24.,0.,spine);
        return passY+valley+base*1.15+crag*12.*(1.-.55*spine)+mountainRing(p,380.,1550.,340.);
    }
    // Timber Outpost (b==3): sheltered snowy forest clearing with level pad around (0,0) for cabin.
    float pad=1.-exp(-dot(p,p)/(32.*32.));
    float glade=base*.72+sin(p.x*.007-1.1)*cos(p.y*.008+.4)*6.5;
    float bowl=smoothstep(65.,360.,r)*16.;
    return glade*pad+bowl+mountainRing(p,420.,1500.,220.);
}

float lakeLevel(){return -1.6;}

float walkableHeight(vec2 p,int b){
    float h=biomeMacroHeight(p,b);
    if(b==1)return max(h,lakeLevel());
    return h;
}
