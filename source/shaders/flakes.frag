#version 330
uniform sampler2D crystals, depthMap, sceneColor;
uniform vec2 resolution;
uniform float daylight, whiteout, redTreeDark;
in float alpha, warmth, distanceToEye, glimmer, lanternGlow;
in vec2 texcoord;
out vec4 frag;
void main(){
    if(alpha < .012) discard;
    float depth = texture(depthMap, gl_FragCoord.xy / resolution).r;
    if(distanceToEye > depth + .04) discard;
    float shape = smoothstep(.10, .70, textureLod(crystals, texcoord, 0.).a);
    if(shape * alpha < .012) discard;
    vec3 ice = mix(vec3(.60, .72, .88), vec3(.88, .92, .97), max(daylight, whiteout * .85));
    vec3 behind = texture(sceneColor, gl_FragCoord.xy / resolution).rgb;
    float luminance = dot(behind, vec3(.2126, .7152, .0722));
    float shaded = smoothstep(.62, .90, luminance) * max(daylight, whiteout * .6);
    ice = mix(ice, vec3(.72, .78, .86), shaded * .36);
    ice = mix(ice, vec3(1.0, .88, .70), warmth * .44 * (1. - shaded * .5));
    // Shimmering sub-zero diamond-dust ice-crystal flash in low sunlight!
    ice += mix(vec3(.65, .86, 1.05), vec3(1.25, 1.06, .78), warmth) * glimmer * .85;
    // Catch warm amber Timber Outpost lantern light on nearby falling flakes!
    ice += vec3(1.15, .58, .18) * lanternGlow * .95 * (1.0 - redTreeDark * 0.90);
    // Red Tree abyss: flakes go dark except ghostly pale-green crystals illuminated right inside your aura!
    float auraFlake = redTreeDark * smoothstep(22.0, 2.0, distanceToEye);
    ice = mix(ice, vec3(0.01, 0.02, 0.015), redTreeDark * 0.96) + vec3(0.42, 1.18, 0.58) * auraFlake * 0.85;
    float aOut = min(.95, shape * alpha * (1.3 + glimmer * .35)) * (1.0 - redTreeDark * (1.0 - auraFlake) * 0.92);
    if(aOut < .008) discard;
    frag = vec4(ice, aOut);
}
