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
    float bU = (tAlong - 0.84) / 0.14;
    float bead = 0.65 + 0.50 * exp(-bU * bU);
    float shape = crossAA * fadeTail * fadeTip * bead;

    // Crisp translucent cold winter silver-slate (reads cleanly against dark pines AND grey sky without chalky white wash!)
    vec3 skyCol = mix(vec3(0.34, 0.43, 0.54), vec3(0.70, 0.77, 0.85), daylight) * (1.0 - redTreeDark * 0.94);
    // Eerie pale-green rain shimmer right inside the player's aura during Red Tree darkness
    float auraVis = redTreeDark * smoothstep(20.0, 2.5, eyeDistance);
    vec3 col = skyCol + vec3(1.25, 0.76, 0.30) * lanternGlint * 1.05 + vec3(0.28, 0.86, 0.44) * auraVis * 0.65;
    float alpha = clamp(shape * opacity * (1.0 + lanternGlint * 0.80) * (1.0 - redTreeDark * (1.0 - auraVis) * 0.90), 0.0, 0.72);
    if(alpha < 0.004) discard;
    frag = vec4(col, alpha);
}
