uniform sampler2D landscape;
float duneHeight(vec2 p){
    // Explicit interpolation avoids implementation-dependent texture filter precision.
    vec2 q=p*2.-.5;
    ivec2 base=ivec2(floor(q));vec2 f=fract(q);
    float a=texelFetch(landscape,base & ivec2(1023),0).r;
    float b=texelFetch(landscape,(base+ivec2(1,0)) & ivec2(1023),0).r;
    float c=texelFetch(landscape,(base+ivec2(0,1)) & ivec2(1023),0).r;
    float d=texelFetch(landscape,(base+ivec2(1,1)) & ivec2(1023),0).r;
    return mix(mix(a,b,f.x),mix(c,d,f.x),f.y);
}
