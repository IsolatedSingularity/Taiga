#version 330
uniform sampler2D depthMap;
uniform vec2 resolution;
uniform float daylight, redTreeDark;
in vec2 dropUV;
in float opacity, eyeDistance, lanternGlint, halfWidthPx, segLenPx;
out vec4 frag;

void main(){
    if(opacity < 0.003) discard;
    if(eyeDistance > texture(depthMap, gl_FragCoord.xy / resolution).r + 0.08) discard;

    // Exact sub-pixel antialiased needle profile: razor-smooth diagonal line with ZERO jagged dashing!
    float pxFromCenter = abs(dropUV.x) * halfWidthPx;
    float crossAA = exp(-pxFromCenter * pxFromCenter * 1.65) * smoothstep(halfWidthPx, halfWidthPx * 0.45, pxFromCenter);

    float tAlong = dropUV.y * 0.5 + 0.5; // 0 = upper tail, 1 = lower droplet head
    float fadeTail = smoothstep(0.0, 0.72, tAlong);
    float fadeTip = 1.0 - smoothstep(0.84, 1.0, tAlong);
    float bead = 0.65 + 0.50 * exp(-pow((tAlong - 0.84) / 0.14, 2.0));
    float shape = crossAA * fadeTail * fadeTip * bead;

    // Subtle translucent cool silver-slate glass sheen (crisp over both grey clouds and dark pines!)
    vec3 skyCol = mix(vec3(0.40, 0.48, 0.58), vec3(0.76, 0.82, 0.89), daylight) * (1.0 - redTreeDark * 0.94);
    // Faint eerie green rain shimmer right inside the player's aura during Red Tree darkness
    float auraVis = redTreeDark * smoothstep(20.0, 2.5, eyeDistance);
    vec3 col = skyCol + vec3(1.45, 0.86, 0.34) * lanternGlint * 1.15 + vec3(0.28, 0.82, 0.42) * auraVis * 0.55;
    float alpha = clamp(shape * opacity * (1.0 + lanternGlint * 0.95) * (1.0 - redTreeDark * (1.0 - auraVis) * 0.90), 0.0, 0.76);
    if(alpha < 0.003) discard;
    frag = vec4(col, alpha);
}
