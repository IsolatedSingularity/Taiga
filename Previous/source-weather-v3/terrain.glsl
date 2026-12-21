float duneHeight(vec2 p){
    float u=.94*p.x+.342*p.y;
    float v=-.342*p.x+.94*p.y;
    float broad=.42*sin(.041*u+.35*sin(.025*v))+.23*sin(.067*v+.022*u);
    float phase=.27*u+1.3*sin(.10*v)+.48*sin(.043*v+.017*u);
    float dune=(.48+.23*sin(.047*v+1.))*(sin(phase)+.27*sin(2.*phase+.8));
    float ridge=pow(.5+.5*sin(3.65*v+.90*sin(.33*u)),4.);
    return broad+dune+.045*ridge*(.20+.80*pow(sin(.13*u+.31*v+2.),2.));
}
