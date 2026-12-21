#version 330
uniform sampler2D crystals, depthMap;
uniform vec2 resolution;
uniform float daylight;
in float alpha, warmth, distanceToEye;
in vec2 texcoord;
out vec4 frag;
void main(){
    float depth=texture(depthMap,gl_FragCoord.xy/resolution).r;
    if(distanceToEye>depth+.035)discard;
    float shape=texture(crystals,texcoord).a;
    if(shape*alpha<.012)discard;
    vec3 ice=mix(vec3(.25,.34,.48),vec3(.82,.88,.95),daylight);
    ice=mix(ice,vec3(1.,.80,.52),warmth*.6);
    frag=vec4(ice,shape*alpha);
}
