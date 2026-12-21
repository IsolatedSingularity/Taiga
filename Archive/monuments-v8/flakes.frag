#version 330
uniform sampler2D crystals, depthMap, sceneColor;
uniform vec2 resolution;
uniform float daylight;
in float alpha, warmth, distanceToEye, glimmer;
in vec2 texcoord;
out vec4 frag;
void main(){
    float depth=texture(depthMap,gl_FragCoord.xy/resolution).r;
    if(distanceToEye>depth+.035)discard;
    float shape=smoothstep(.10,.70,textureLod(crystals,texcoord,0.).a);
    if(shape*alpha<.012)discard;
    vec3 ice=mix(vec3(.57,.67,.82),vec3(.82,.88,.95),daylight);
    vec3 behind=texture(sceneColor,gl_FragCoord.xy/resolution).rgb;
    float luminance=dot(behind,vec3(.2126,.7152,.0722));
    // A shaded ice face against sunlit snow; no black outlining or giant sprites.
    float shaded=smoothstep(.49,.74,luminance)*daylight;
    ice=mix(ice,vec3(.40,.48,.57),shaded*.86);
    ice=mix(ice,vec3(.94,.83,.67),warmth*.28*(1.-shaded));
    ice=mix(ice,vec3(.93,.95,1.),glimmer*.5);
    frag=vec4(ice,min(.95,shape*alpha*(1.3+glimmer*.3)));
}
