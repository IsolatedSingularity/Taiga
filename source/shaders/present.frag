#version 330
uniform sampler2D frame;
uniform vec2 internalSize;
uniform float colorSteps;
in vec2 uv;
out vec4 frag;
const int bayer[16]=int[16](0,8,2,10,12,4,14,6,3,11,1,9,15,7,13,5);
void main(){
    vec2 pixel=floor(uv*internalSize);
    vec3 col=texture(frame,(pixel+.5)/internalSize).rgb;
    float steps=max(8.0,min(colorSteps,32.0));
    ivec2 cell=ivec2(pixel)&3;
    float threshold=(float(bayer[cell.y*4+cell.x])+.5)/16.-.5;
    col=clamp(floor(col*steps+.5+threshold)/steps,0.,1.);
    frag=vec4(col,1.);
}
