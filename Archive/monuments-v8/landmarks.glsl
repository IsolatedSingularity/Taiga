uniform int landmarkState;
uniform vec3 landmarkOrigin;
uniform float landmarkVisibility;
uniform vec4 structureA, structureB;
float sdBox(vec3 p,vec3 b){vec3 q=abs(p)-b;return length(max(q,0.))+min(max(q.x,max(q.y,q.z)),0.);}
float landmarkLocal(vec3 p){
    float w=structureA.x,d=structureA.y,h=structureA.z,a=structureA.w;
    float r=structureB.x,ry=structureB.y,wh=structureB.z,dr=structureB.w;
    float core=sdBox(p-vec3(0.,(h-80.)*.5,0.),vec3(w,(h+80.)*.5,d));
    float hollow=sdBox(p-vec3(0.,(h-142.)*.5,0.),vec3(w-26.,(h+58.)*.5,d-28.));
    core=max(core,-hollow);
    float arch=(length(vec2(p.x/a,(p.y-h*.54)/(h*.29)))-1.)*min(a,h*.29);
    core=max(core,-arch);
    float vent=sdBox(vec3(abs(p.x)-(w-56.),p.y-h*.55,p.z),vec3(5.,h*.34,d+4.));
    core=max(core,-vent);
    float wx=abs(p.x)-(w+88.);
    vec3 wp=vec3(wx,p.y-(wh-80.)*.5,p.z-35.);
    float wing=sdBox(wp,vec3(88.,(wh+80.)*.5,d*.84));
    float inner=sdBox(wp-vec3(0.,-20.,0.),vec3(69.,(wh+80.)*.5-8.,d*.84-23.));
    wing=max(wing,-inner);
    float ribs=sdBox(vec3(abs(p.x)-(w+4.),p.y-(h-80.)*.5,mod(p.z+42.,84.)-42.),vec3(18.,(h+80.)*.5,5.));
    ribs=max(ribs,abs(p.z)-(d+7.));
    float radial=length(vec2(wx,abs(p.z)-d*.64));
    float th=h*(.72+.22*wh/540.);
    float drums=max(abs(radial-dr)-11.,abs(p.y-(th-80.)*.5)-(th+80.)*.5);
    float ring=max(abs(length(p.xz)-r)-31.,abs(p.y-ry)-18.);
    float beam=sdBox(p-vec3(0.,ry,0.),vec3(w+88.,14.,11.));
    float piers=sdBox(vec3(abs(p.x)-142.,p.y-(h-80.)*.5,mod(p.z+42.,84.)-42.),vec3(9.,(h+80.)*.5,9.));
    piers=max(piers,abs(p.z)-(d-45.));
    float galleries=sdBox(vec3(abs(p.x)-(w-55.),mod(p.y+42.,84.)-42.,p.z),vec3(35.,5.,d-28.));
    galleries=max(max(galleries,55.-p.y),p.y-(h-50.));
    float bridge=sdBox(p-vec3(0.,wh*.56,35.),vec3(w+88.,8.,15.));
    float result=min(min(min(core,wing),min(ribs,drums)),min(ring,beam));
    result=min(result,min(min(piers,galleries),bridge));
    float passage=sdBox(p-vec3(0.,-35.,0.),vec3(4.5,55.,760.));
    float crossway=sdBox(p-vec3(0.,-35.,35.),vec3(620.,55.,5.));
    return max(result,-min(passage,crossway));
}
float landmarkSDF(vec3 p){return landmarkLocal(p-landmarkOrigin);}
float traceLandmark(vec3 ro,vec3 rd,float limit){
    vec3 p=ro-landmarkOrigin-vec3(0.,360.,0.);vec3 extent=vec3(570.,500.,540.);
    float t=.045,end=limit;
    for(int axis=0;axis<3;axis++){
        if(abs(rd[axis])<1e-8){if(abs(p[axis])>extent[axis])return -1.;}
        else{float a=(-extent[axis]-p[axis])/rd[axis],b=(extent[axis]-p[axis])/rd[axis];t=max(t,min(a,b));end=min(end,max(a,b));}
        if(t>end)return -1.;
    }
    for(int i=0;i<160;i++){
        float d=landmarkSDF(ro+rd*t);
        if(d<max(.006,t*.00006))return t;
        t+=max(.004,d*.62);if(t>end)break;
    }return -1.;
}
vec3 landmarkNormal(vec3 p){
    const float e=.018;
    const vec2 k=vec2(1.,-1.);
    return normalize(k.xyy*landmarkSDF(p+k.xyy*e)+k.yyx*landmarkSDF(p+k.yyx*e)+k.yxy*landmarkSDF(p+k.yxy*e)+k.xxx*landmarkSDF(p+k.xxx*e));
}
float coveredOverhead(vec3 p){
    float w=structureA.x,d=structureA.y,h=structureA.z;
    float r=structureB.x,ry=structureB.y,wh=structureB.z,dr=structureB.w;
    bool core=abs(p.x)<w && abs(p.z)<d && p.y<h;
    bool wing=abs(abs(p.x)-(w+88.))<88. && abs(p.z-35.)<d*.84 && p.y<wh;
    bool drum=abs(length(vec2(abs(p.x)-(w+88.),abs(p.z)-d*.64))-dr)<11. && p.y<h*(.72+.22*wh/540.);
    bool ring=abs(length(p.xz)-r)<31. && p.y<ry+18.;
    bool beam=abs(p.x)<w+88. && abs(p.z)<11. && p.y<ry+14.;
    return core||wing||drum||ring||beam?1.:0.;
}
