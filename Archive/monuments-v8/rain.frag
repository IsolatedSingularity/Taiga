#version 330
uniform sampler2D depthMap;uniform vec2 resolution;
in vec2 dropUV;in float opacity,eyeDistance;out vec4 frag;
void main(){
    if(eyeDistance>texture(depthMap,gl_FragCoord.xy/resolution).r+.06)discard;
    float shape=exp(-dropUV.x*dropUV.x*3.)*(1.-dropUV.y*dropUV.y);
    frag=vec4(.50,.65,.77,shape*opacity*.34);
}
