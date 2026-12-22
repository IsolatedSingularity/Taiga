// Shared atmospheric optics, moving wind-driven clouds, drifting cloud shadows,
// vertical 3D volumetric aurora curtains, lighting, shadows, and lantern glow.
uniform vec3 camera;
uniform vec3 sun;
uniform vec3 moonDir;
uniform float daylight, starlight, time, gust;
uniform float overcast, snowfall, rain, iceFog, haloStrength, auroraStrength, whiteout;
uniform vec2 windTravel;
uniform vec3 lanternPos;
uniform float lanternIntensity;
uniform float redTreeDark;
uniform sampler2D noiseTex, skyPhoto, starMap;
uniform sampler3D cloudVolume, atmosphere;
uniform sampler2D shadowMap;
uniform mat4 lightVP;

const float PI = 3.14159265;

float n2(vec2 p){ return texture(noiseTex, p / 512.).r; }
float h21(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }

vec3 sunlightColor(){
    float warmth = 1. - smoothstep(0.0, 0.14, sun.y);
    vec3 direct = mix(vec3(3.15, 2.55, 2.05), vec3(3.05, 1.65, 0.85), warmth);
    float vis = smoothstep(-0.018, 0.032, sun.y);
    return direct * vis * (1. - overcast * 0.84) * (1. - rain * 0.45) * pow(max(1.0 - redTreeDark, 0.0), 2.4);
}

vec3 moonlightColor(){
    float nightVis = (1. - daylight) * (1. - overcast * 0.85);
    return vec3(0.24, 0.34, 0.54) * nightVis * pow(max(1.0 - redTreeDark, 0.0), 2.4);
}

vec3 ambientSkyColor(){
    float twiArg = (asin(clamp(sun.y,-1.,1.))*57.2958 + 3.5) / 4.2;
    float twi = exp(-twiArg * twiArg);
    vec3 clearDay = vec3(0.14, 0.22, 0.36);
    vec3 twilightCol = vec3(0.062, 0.108, 0.235);
    vec3 clearNight = vec3(0.022, 0.038, 0.075);
    vec3 base = mix(clearNight, clearDay, daylight) + twilightCol * twi * 0.72;
    // Authentic emerald-violet sky bounce onto snow & mirror-black ice during Polar Night aurora
    float aurVis = auroraStrength * (1. - overcast * 0.90) * (1. - daylight);
    base += vec3(0.012, 0.044, 0.032) * aurVis;
    vec3 brightOvercast = vec3(0.36, 0.41, 0.47) * (0.28 + 0.72 * daylight);
    vec3 rainOvercast = vec3(0.14, 0.18, 0.22) * (0.35 + 0.65 * daylight);
    vec3 whiteoutAmb = vec3(0.54, 0.59, 0.65);
    vec3 ov = mix(brightOvercast, rainOvercast, rain);
    base = mix(base, ov, overcast);
    base = mix(base, whiteoutAmb, whiteout * 0.85);
    return mix(base, vec3(0.0018, 0.0032, 0.0024), redTreeDark);
}

vec2 panoUV(vec3 rd){
    return vec2(atan(rd.x, rd.z) / (2. * PI) + .5, .5 - asin(clamp(rd.y, -1., 1.)) / PI);
}

vec3 starfieldColor(vec3 rd){
    float angle = time * .0000727;
    vec3 axis = normalize(vec3(0., .64, .77));
    rd = rd * cos(angle) + cross(axis, rd) * sin(angle) + axis * dot(axis, rd) * (1. - cos(angle));
    rd = mat3(.866, 0., .5,  0., 1., 0.,  -.5, 0., .866) * rd;
    vec3 stars = textureLod(starMap, panoUV(rd), 0.).rgb;
    // star-map.png is gamma-2.2 encoded RGB8: 2.2 * 1.32 = 2.904 matches exact linear star contrast with zero extra ALU!
    return pow(max(stars, vec3(0.0)), vec3(2.904)) * .75 * smoothstep(.01, .22, rd.y);
}

// ---- Photorealistic Zero-Line Continuous Analytical 3D Aurora Borealis ----
// Analytically integrates thin folded geomagnetic curtains across continuous spherical-Earth
// altitude intervals (100 km -> 268 km) using exact Gaussian-segment erf quadrature and
// continuous ray-sheet crossing interpolation (uCross, footCross).
// Zero per-pixel random jitter -> zero diagonal cross-hatching and zero horizontal slice lines!

float _erfApprox(float x){
    float x2 = x * x;
    return tanh(1.12837917 * x * (1.0 + 0.08943 * x2));
}

// Exact analytical segment average of exp(-(d/w)^2) as signed distance varies linearly d0 -> d1.
float _segGauss(float d0, float d1, float w){
    float dd = d1 - d0;
    if(abs(dd) < 0.0025){
        float q = 0.5 * (d0 + d1) / w;
        return exp(-q * q);
    }
    float e0 = _erfApprox(d0 / w);
    float e1 = _erfApprox(d1 / w);
    return clamp((0.8862269 * w) * (e1 - e0) / dd, 0.0, 1.0);
}

// Signed perpendicular distance from footprint point to a broad, softly folding geomagnetic silk veil.
// Returns vec2(signedDist, spanTaper).
vec2 _ribbonSigned(vec2 foot, float zCenter, float seed, float t){
    float x = foot.x;
    float d0 = t * 0.036;
    float a1 = x * 0.36 + seed + d0;
    float a2 = x * 0.82 - d0 * 1.25 + seed * 2.13;
    float a3 = x * 1.65 + t * 0.14 + seed * 3.71;

    float curveZ = zCenter
        + sin(a1) * 0.92
        + sin(a2) * 0.42
        + sin(a3) * 0.16;

    float slope = 0.36 * 0.92 * cos(a1)
                + 0.82 * 0.42 * cos(a2)
                + 1.65 * 0.16 * cos(a3);
    float sdist = (foot.y - curveZ) * inversesqrt(1.0 + slope * slope * 0.55);
    float span = smoothstep(11.5, 2.2, abs(x));
    return vec2(sdist, span);
}

// Evaluates one continuous velvety silk aurora curtain segment (ZERO comb/barcode lines!).
vec3 _evalRibbonSeg(
    vec2 foot0, vec2 foot1, float u0, float u1, float du, float sMid,
    vec2 sd0, vec2 sd1, float width, float weight, float t
){
    float span = max(sd0.y, sd1.y);
    if(span < 0.005) return vec3(0.0);
    float farLim = width * 4.8;
    if((sd0.x > farLim && sd1.x > farLim) || (sd0.x < -farLim && sd1.x < -farLim)) return vec3(0.0);

    // Wide velvety gaseous veil + lush atmospheric diffusion halo (smooth continuous light, never thin striped bars!)
    float coreRaw = _segGauss(sd0.x, sd1.x, width) * span;
    float glowRaw = _segGauss(sd0.x, sd1.x, width * 2.65) * span * 0.34;
    if(coreRaw + glowRaw < 0.003) return vec3(0.0);

    // Exact continuous crossing fraction inside segment -> zero horizontal slice bands
    float dd = sd1.x - sd0.x;
    float frac = abs(dd) > 0.0005 ? clamp(-sd0.x / dd, 0.0, 1.0) : 0.5;
    float blend = smoothstep(0.0, width * 1.4, abs(dd));
    float u = mix(0.5 * (u0 + u1), mix(u0, u1, frac), blend);
    vec2 foot = mix(0.5 * (foot0 + foot1), mix(foot0, foot1, frac), blend);

    // Broad, dreamy, slowly billowing luminous silk folds (ONLY low-frequency 2D gaseous clouds — ZERO high-freq vertical lines!)
    float arc = foot.x * 0.62 + foot.y * 0.28;
    float driftA = sin(arc * 0.72 - t * 0.42 + u * 0.9) * 0.5 + 0.5;
    float driftB = sin(arc * 1.45 + t * 0.28 - u * 1.3 + foot.y * 0.5) * 0.5 + 0.5;
    // Ultra-smooth 3D cloudVolume sample varies smoothly along BOTH horizontal arc AND vertical altitude u!
    vec3 cloudQ = vec3(foot * 0.065 + vec2(-t * 0.012, t * 0.006), u * 0.42 - t * 0.025);
    float wispA = textureLod(cloudVolume, cloudQ, 0.0).r;
    float wispB = textureLod(cloudVolume, cloudQ * 1.75 + vec3(0.27, -0.19, t * 0.018), 0.0).g;

    // Gentle continuous billowing luminance (never drops to dark vertical gaps -> zero picket-fence lines!)
    float veilMod = mix(0.58, 1.32, smoothstep(0.18, 0.86, wispA * 0.58 + wispB * 0.26 + driftA * 0.16));
    float softWave = 0.76 + 0.24 * (driftA * 0.6 + driftB * 0.4);

    float coreD = coreRaw * veilMod * softWave;
    float density = coreD + glowRaw * (0.72 + 0.28 * veilMod);

    // Smooth continuous vertical profile: luminous velvety lower arc feathering softly up into the night sky
    float lowerEdge = smoothstep(0.0, 0.085, u);
    float brightArc = exp(-u * 3.85) * 1.85;
    float upperVeil = exp(-u * 1.28) * 0.62;
    float vProfile = lowerEdge * (brightArc + upperVeil);

    // Authentic atomic oxygen (557.7nm emerald-green / 630nm crimson-rose) + nitrogen (pink lower fringe)
    vec3 colEmerald = vec3(0.15, 1.02, 0.48);
    vec3 colTeal    = vec3(0.06, 0.78, 0.72);
    vec3 colCrimson = vec3(0.84, 0.16, 0.36);
    vec3 colViolet  = vec3(0.36, 0.14, 0.64);

    vec3 spec = mix(colEmerald, colTeal, smoothstep(0.18, 0.44, u));
    spec = mix(spec, colCrimson, smoothstep(0.42, 0.72, u));
    spec = mix(spec, colViolet, smoothstep(0.70, 0.98, u));

    float pfU = (u - 0.055) / 0.042;
    float pinkFringe = exp(-pfU * pfU) * smoothstep(0.28, 0.92, coreD);
    spec += vec3(1.05, 0.18, 0.46) * pinkFringe * 0.85;

    // Red Tree Stare Anomaly: shifts Aurora Borealis into an unmistakably RED yet richly
    // gradient-y blood-aurora (ember-scarlet lower rim -> vivid blood crimson -> wine-magenta ->
    // bruised plum -> obsidian-violet night sky) instead of one flat solid red!
    if(redTreeDark > 0.005){
        float foldHue = smoothstep(0.18, 0.82, wispA * 0.62 + driftB * 0.38);
        vec3 bloodRim     = mix(vec3(1.24, 0.24, 0.13), vec3(1.20, 0.38, 0.16), smoothstep(0.32, 0.90, coreD));
        vec3 bloodScarlet = mix(vec3(1.08, 0.055, 0.10), vec3(0.92, 0.065, 0.22), foldHue * 0.55);
        vec3 bloodWine    = mix(vec3(0.64, 0.035, 0.24), vec3(0.46, 0.045, 0.34), foldHue);
        vec3 bloodPlum    = vec3(0.22, 0.022, 0.24);
        vec3 bloodVoid    = vec3(0.055, 0.010, 0.10);

        vec3 bloodSpec = mix(bloodRim, bloodScarlet, smoothstep(0.04, 0.22, u));
        bloodSpec = mix(bloodSpec, bloodWine, smoothstep(0.22, 0.54, u));
        bloodSpec = mix(bloodSpec, bloodPlum, smoothstep(0.54, 0.80, u));
        bloodSpec = mix(bloodSpec, bloodVoid, smoothstep(0.80, 0.99, u));

        // Subtle glowing amber-crimson shimmer along the energetic lower ribbon fold
        float emberEdge = exp(-pfU * pfU) * smoothstep(0.24, 0.88, coreD);
        bloodSpec += vec3(0.85, 0.22, 0.12) * emberEdge * 0.45;

        spec = mix(spec, bloodSpec * 0.96, smoothstep(0.0, 0.85, redTreeDark));
    }

    float distFade = exp(-sMid * 0.068);
    return spec * density * vProfile * du * distFade * weight * 1.85;
}

vec3 auroraBorealisEx(vec3 rd, int steps){
    if(auroraStrength < 0.01 || rd.y < 0.008) return vec3(0.0);
    const float R_E = 63.71;   // Earth radius in 100-km units
    const float H0 = 1.00;     // Lower auroral floor (~100 km)
    const float H1 = 2.75;     // Upper auroral feathering (~275 km)
    const vec2 MAG_TILT = vec2(0.04, 0.20); // ~78 deg geomagnetic dip -> overhead corona

    float horizonFade = smoothstep(0.008, 0.105, rd.y) * exp(-0.10 / max(rd.y, 0.03));
    if(horizonFade < 0.002) return vec3(0.0);

    float b = R_E * rd.y;
    float b2 = b * b;
    float t = time * 0.48;
    float invSteps = 1.0 / float(steps);

    // Evaluate ALL 4 smooth ribbons continuously with ZERO binary isNorth branch -> ZERO 360-deg sky discontinuity!
    float u0 = 0.0;
    float s0 = -b + sqrt(b2 + 2.0 * R_E * H0 + H0 * H0);
    vec2 foot0 = (rd * s0).xz;
    vec2 r1_0 = _ribbonSigned(foot0, 2.25, 0.40, t);
    vec2 r2_0 = _ribbonSigned(foot0 * vec2(0.88, 1.0) + vec2(0.45, 0.0), 0.78, 2.35, t * 1.08);
    vec2 r3_0 = _ribbonSigned(foot0 * vec2(0.72, 1.0) + vec2(-0.6, 0.0), 4.10, 4.60, t * 0.76);
    vec2 r4_0 = _ribbonSigned(foot0 * vec2(0.84, 1.0) + vec2(0.25, 0.0), -2.20, 5.75, t * 0.88);

    vec3 acc = vec3(0.0);
    for(int i = 1; i <= steps; i++){
        float fi = float(i) * invSteps;
        float u1 = pow(fi, 1.28);
        float du = u1 - u0;
        float h1 = mix(H0, H1, u1);
        float s1 = -b + sqrt(b2 + 2.0 * R_E * h1 + h1 * h1);
        vec2 foot1 = (rd * s1).xz - (h1 - H0) * MAG_TILT;
        float sMid = 0.5 * (s0 + s1);

        vec2 r1_1 = _ribbonSigned(foot1, 2.25, 0.40, t);
        vec2 r2_1 = _ribbonSigned(foot1 * vec2(0.88, 1.0) + vec2(0.45, 0.0), 0.78, 2.35, t * 1.08);
        vec2 r3_1 = _ribbonSigned(foot1 * vec2(0.72, 1.0) + vec2(-0.6, 0.0), 4.10, 4.60, t * 0.76);
        vec2 r4_1 = _ribbonSigned(foot1 * vec2(0.84, 1.0) + vec2(0.25, 0.0), -2.20, 5.75, t * 0.88);

        acc += _evalRibbonSeg(foot0, foot1, u0, u1, du, sMid, r1_0, r1_1, 0.168, 1.25, t);
        acc += _evalRibbonSeg(foot0, foot1, u0, u1, du, sMid, r2_0, r2_1, 0.155, 0.92, t);
        acc += _evalRibbonSeg(foot0, foot1, u0, u1, du, sMid, r3_0, r3_1, 0.195, 0.68, t);
        acc += _evalRibbonSeg(foot0, foot1, u0, u1, du, sMid, r4_0, r4_1, 0.165, 1.08, t);

        u0 = u1;
        s0 = s1;
        foot0 = foot1;
        r1_0 = r1_1;
        r2_0 = r2_1;
        r3_0 = r3_1;
        r4_0 = r4_1;
    }

    acc = acc / (1.0 + acc * 0.34);
    return acc * horizonFade * auroraStrength * (1.0 - overcast * 0.94);
}

vec3 auroraBorealis(vec3 rd){
    return auroraBorealisEx(rd, 14);
}

// ---- Synced Moving Clouds & Soft Drifting Cloud Shadows ----
// Evaluates curved sky-dome drifting cloud layer at normalized 2D sky coordinates.
float driftCloudField(vec2 domePos){
    vec2 adv1 = domePos - windTravel * 0.0018 - vec2(time * 0.0075, time * 0.0032);
    vec2 adv2 = domePos * 1.85 - windTravel * 0.0030 - vec2(time * 0.013, -time * 0.004);
    float c1 = textureLod(cloudVolume, vec3(adv1 * 0.24, time * 0.0035), 0.).r;
    float c2 = textureLod(cloudVolume, vec3(adv2 * 0.28, 0.35 + time * 0.0055), 0.).g;
    return smoothstep(0.42, 0.74, c1 * 0.68 + c2 * 0.38);
}

// Soft sunlit cloud shadows drifting across snowfield & mountains in sync with moving clouds!
float cloudShadowFactor(vec2 worldXZ){
    if(daylight < 0.08 || overcast > 0.85) return 1.0;
    // Project point up along sun ray to ~1.2 km cloud deck altitude
    vec2 proj = worldXZ + sun.xz * (1100.0 / max(sun.y, 0.14));
    float cov = driftCloudField(proj * 0.0012);
    float strength = (1.0 - overcast * 0.85) * daylight * smoothstep(0.0, 0.06, sun.y);
    return 1.0 - cov * 0.42 * strength;
}

vec3 skyBaseColorEx(vec3 rd, bool disks, int auroraSteps){
    float h = max(rd.y, 0.);
    vec2 rdXZ = normalize(rd.xz + vec2(.00001));
    vec2 sunXZ = normalize(sun.xz + vec2(.00001));
    float az = dot(rdXZ, sunXZ);
    float elevation = asin(clamp(sun.y, -1., 1.)) * 180. / PI;
    vec3 coord = vec3(sqrt(h), az * .5 + .5, clamp((elevation + 18.) / 24., 0., 1.));
    coord = coord * vec3(95./96., 47./48., 39./40.) + vec3(.5/96., .5/48., .5/40.);
    vec3 col = texture(atmosphere, coord).rgb * .68;
    float twiU = (elevation + 3.8) / 4.8;
    float twilight = exp(-twiU * twiU);
    col += vec3(.014, .028, .068) * daylight + vec3(.026, .036, .092) * twilight;
    col += vec3(.0025, .0055, .015) * (1. - daylight) * (1. + 1.5 * exp(-h * 7.));
    // Authentic Blue Hour optics: deep indigo Earth's Shadow hugging opposite horizon beneath a rose-pink Belt of Venus!
    float antiSun = pow(max(-az, 0.), 1.35);
    float shadowTop = 0.050 + max(-sun.y, 0.) * 0.58;
    float earthShadow = (1. - smoothstep(shadowTop * 0.65, shadowTop * 1.45, h)) * twilight * (0.28 + 0.72 * antiSun);
    col = mix(col, col * vec3(0.46, 0.56, 0.86) + vec3(0.008, 0.016, 0.044), clamp(earthShadow * 0.82, 0., 0.82));
    float beltCenter = shadowTop + 0.056;
    float beltU = (h - beltCenter) / 0.058;
    float belt = exp(-beltU * beltU);
    col += vec3(.28, .092, .148) * belt * twilight * (0.30 + 0.70 * antiSun);
    float azPos = max(az, 0.);
    float sunsetGlow = exp(-h * 8.5) * azPos * azPos * twilight;
    col += vec3(.32, .118, .064) * sunsetGlow;
    if(disks){
        if(starlight > .001) col += starfieldColor(rd) * starlight;
        if(auroraStrength > .01) col += auroraBorealisEx(rd, auroraSteps);
        float clearSky = 1. - overcast * 0.92;
        float d = length(rd - sun);
        float visible = smoothstep(-.012, .005, sun.y) * clearSky;
        if(visible > .001){
            col += vec3(7.5, 3.8, 1.5) * (1. - smoothstep(.0046, .0065, d)) * visible;
            col += vec3(.24, .11, .042) * exp(-d * 32.) * visible;
            float angular = acos(clamp(dot(rd, sun), -1., 1.));
            float iceOpt = haloStrength * (.65 + .35 * sin(time * .008 + .4)) * (1. - gust * .55);
            float ringU = (angular - .384) / .014;
            float ring = exp(-ringU * ringU);
            col += vec3(.065, .048, .034) * ring * iceOpt * visible;
            float horizAng = acos(clamp(dot(rdXZ, sunXZ), -1., 1.));
            float phU = (horizAng - .384) / .022;
            float phV = (rd.y - sun.y) / .026;
            float parhelia = exp(-phU * phU) * exp(-phV * phV);
            vec3 dogTint = mix(vec3(.24, .12, .05), vec3(.14, .17, .24), smoothstep(.37, .405, horizAng));
            col += dogTint * parhelia * iceOpt * visible * 1.3;
            float pilU = horizAng / .014;
            float pillar = exp(-pilU * pilU) * exp(-abs(rd.y - sun.y) * 14.);
            col += vec3(.085, .034, .012) * pillar * iceOpt * visible;
        }
        float md = length(rd - moonDir);
        float moonVis = (1. - overcast * 0.90);
        float moonDisk = 1. - smoothstep(.0072, .0084, md);
        if(moonDisk > .001 && moonVis > .01){
            vec3 tangent = normalize(cross(vec3(0., 1., 0.), moonDir));
            vec3 bitangent = cross(moonDir, tangent);
            vec2 mq = vec2(dot(rd - moonDir, tangent), dot(rd - moonDir, bitangent)) / .0078;
            float surface = sqrt(max(0., 1. - dot(mq, mq)));
            float phase = max(0., dot(vec3(mq, surface), normalize(vec3(-.48, .12, .86))));
            float maria = .72 + .28 * texture(cloudVolume, vec3(mq * .32, .21)).r;
            col += vec3(.85, .92, 1.05) * moonDisk * (.12 + phase * 1.15) * maria * (.12 + .88 * (1. - daylight)) * moonVis;
        }
        col += vec3(.012, .018, .034) * exp(-md * 11.) * (1. - daylight) * moonVis;
        if(haloStrength > .05 && daylight < .5){
            float mAng = acos(clamp(dot(rd, moonDir), -1., 1.));
            float mRingU = (mAng - .384) / .016;
            float mRing = exp(-mRingU * mRingU);
            col += vec3(.018, .026, .042) * mRing * haloStrength * (1. - daylight) * moonVis;
        }
    }
    return col;
}

vec3 skyBaseColor(vec3 rd, bool disks){
    return skyBaseColorEx(rd, disks, 14);
}

vec3 fullSkyColorEx(vec3 rd, int auroraSteps){
    vec3 col = skyBaseColorEx(rd, true, auroraSteps);
    if(rd.y < -.04) return col;
    // Exact 2*PI-periodic moving photographic clouds (ZERO vertical skybox seam at rd.x=0, rd.z<0!)
    vec2 q = panoUV(rd);
    q.x = fract(q.x + .20 - time * .0020 - windTravel.x * .00042);
    float ang2 = q.x * (2.0 * PI);
    q.y += sin(ang2 * 2.0 + time * .04) * .0035;
    q.x = fract(q.x + sin(q.y * 17. + time * .06) * .0022);
    q.y += cos(ang2 * 3.0 - time * .05) * .0022;
    vec4 photo = textureLod(skyPhoto, q, 0.5);

    // Curved sky-dome drifting cloud wisps moving along the true 3D wind vector
    vec2 domePos = (rd.xz / (max(rd.y, 0.0) + 0.16)) * 1.25;
    float driftWisps = driftCloudField(domePos) * smoothstep(0.0, 0.14, rd.y);
    float structure = clamp(log2(1. + dot(photo.rgb, vec3(.3, .5, .2)) * 3.) * .55, .08, 1.2);
    structure = mix(structure, 0.35 + 0.65 * driftWisps, 0.35);

    float toward = pow(max(dot(rd, sun), 0.), 3.);
    float sunset = smoothstep(-.16, .05, sun.y);
    vec3 cloudLight = mix(vec3(.012, .020, .038), vec3(.026, .040, .066), structure) * (1. - daylight);
    cloudLight += vec3(.004, .016, .011) * auroraStrength * (1. - daylight) * (1. - overcast * 0.85) * (0.45 + 0.55 * structure);
    cloudLight += mix(vec3(.24, .32, .44), vec3(.88, .48, .28), .18 + .58 * toward) * sunset * (.26 + .74 * structure);

    float cover = clamp(photo.a * 0.88 + driftWisps * (0.34 + overcast * 0.25), 0., 1.) * smoothstep(-.01, .04, rd.y) * (1. - overcast * 0.45);
    col = mix(col, cloudLight, cover * .93);

    // Smooth overcast & blinding daytime whiteout decks (also drifting!)
    vec3 snowSky = vec3(.44, .49, .56) * (.25 + .75 * daylight) * (.78 + .32 * structure);
    vec3 rainSky = vec3(.14, .18, .22) * (.35 + .65 * daylight) * (.72 + .36 * structure);
    vec3 whiteoutSky = vec3(.70, .74, .79) * (.86 + .18 * structure);
    vec3 ovCol = mix(snowSky, rainSky, rain);
    ovCol = mix(ovCol, whiteoutSky, whiteout);
    float ovBlend = overcast * (.76 + .24 * max(photo.a, driftWisps));
    col = mix(col, ovCol, ovBlend);
    // Red Tree Stare Anomaly:
    //   - During true Night when the auroras are out (Polar Night): sky shifts into a bruised
    //     obsidian-violet dome with rich multi-tone crimson/ember/wine/plum gradient aurora ribbons!
    //   - Otherwise (daytime / overcast / rain / whiteout): plunges cleanly into pure pitch darkness
    //     with NO red sky and NO forced aurora!
    if(redTreeDark > 0.005){
        float elev = clamp(rd.y, 0.0, 1.0);
        float auroraVis = smoothstep(0.20, 0.55, auroraStrength) * (1.0 - overcast * 0.88) * (1.0 - smoothstep(0.05, 0.35, daylight));
        vec3 pitchDark   = vec3(0.0012, 0.0018, 0.0016);
        vec3 horizonTint = vec3(0.055, 0.009, 0.022);
        vec3 midTint     = vec3(0.018, 0.006, 0.028);
        vec3 zenithTint  = vec3(0.003, 0.002, 0.009);
        vec3 darkRedDome = mix(horizonTint, midTint, smoothstep(0.0, 0.24, elev));
        darkRedDome = mix(darkRedDome, zenithTint, smoothstep(0.24, 0.72, elev));
        // Subtle blood-tinted stars peeking through between auroral ribbons
        darkRedDome += starfieldColor(rd) * vec3(1.05, 0.62, 0.84) * 0.42 * (1.0 - cover * 0.75);
        vec3 bloodAur = auroraBorealisEx(rd, auroraSteps) * (1.0 - cover * 0.42);
        vec3 targetSky = mix(pitchDark, darkRedDome + bloodAur * 0.92, auroraVis);
        return mix(col, targetSky, redTreeDark);
    }
    return col;
}

vec3 fullSkyColor(vec3 rd){
    return fullSkyColorEx(rd, 14);
}

vec3 fullSkyColorRefl(vec3 rd){
    return fullSkyColorEx(rd, 6);
}

vec3 computeHaze(vec3 rd){
    vec3 raw = skyBaseColor(normalize(vec3(rd.x, .048, rd.z)), false);
    float luma = dot(raw, vec3(.299, .587, .114));
    vec3 clearHaze = mix(raw, vec3(luma) * vec3(.86, .95, 1.08), .44 * daylight);
    clearHaze = min(clearHaze, vec3(.58, .58, .62) * daylight + vec3(.14, .19, .30) * (1. - daylight));
    vec3 snowHaze = vec3(.40, .45, .52) * (.25 + .75 * daylight);
    vec3 rainHaze = vec3(.13, .165, .205) * (.35 + .65 * daylight);
    vec3 whiteoutHaze = vec3(.66, .71, .76);
    vec3 h = mix(clearHaze, mix(snowHaze, rainHaze, rain), overcast);
    h = mix(h, whiteoutHaze, whiteout * .95);
    return mix(h, vec3(0.0012, 0.0024, 0.0018), redTreeDark);
}

float fogDensity(float dist, float camH, float endH){
    float h0 = max(0., camH), h1 = max(0., endH);
    float dH = h1 - h0;
    float lowLayer = abs(dH) < .01 ? dist * exp(-h0 / 4.2) : dist * 4.2 * (exp(-h0 / 4.2) - exp(-h1 / 4.2)) / dH;
    float baseRate = .00048 + overcast * .0014 + rain * .0022 + whiteout * (.009 + gust * gust * .014) + redTreeDark * 0.062;
    float valleyRate = iceFog * .0085 + whiteout * .009;
    return 1. - exp(-(dist * baseRate + lowLayer * valleyRate));
}

float sampleShadow(vec3 worldPos, vec3 n, vec3 keyDir){
    float ndl = dot(n, keyDir);
    if(ndl <= 0.001) return mix(0.0, 1.0, overcast * 0.72);
    vec4 sc = lightVP * vec4(worldPos + n * 0.11 + keyDir * 0.06, 1.0);
    vec3 proj = sc.xyz / sc.w * 0.5 + 0.5;
    if(any(lessThan(proj.xy, vec2(0.01))) || any(greaterThan(proj.xy, vec2(0.99))) || proj.z > 0.999) return 1.0;
    float bias = max(0.0009, 0.0032 * (1.0 - ndl));
    float texel = 1.0 / 1536.0;
    float sum = 0.0;
    const vec2 offs[9] = vec2[9](
        vec2(0.,0.), vec2(1.,0.), vec2(-1.,0.), vec2(0.,1.), vec2(0.,-1.),
        vec2(0.75,0.75), vec2(-0.75,0.75), vec2(0.75,-0.75), vec2(-0.75,-0.75)
    );
    for(int i = 0; i < 9; i++){
        float d = texture(shadowMap, proj.xy + offs[i] * texel * 1.45).r;
        sum += (proj.z - bias <= d) ? 1.0 : 0.0;
    }
    float edge = smoothstep(0.0, 0.14, min(min(proj.x, 1. - proj.x), min(proj.y, 1. - proj.y)));
    float raw = mix(1.0, sum / 9.0, edge);
    return mix(raw, 1.0, overcast * 0.74);
}

vec3 lanternContribution(vec3 worldPos, vec3 n){
    if(lanternIntensity < 0.01) return vec3(0.);
    vec3 toL = lanternPos - worldPos;
    float d2 = dot(toL, toL);
    if(d2 > 520.0) return vec3(0.);
    float aboveRoof = smoothstep(0.45, 0.95, worldPos.y - lanternPos.y) * step(0.15, n.y);
    float d = sqrt(d2);
    vec3 L = toL / max(d, 0.001);
    float ndl = max(dot(n, L), 0.12);
    float flicker = 0.94 + 0.06 * sin(time * 7.3 + sin(time * 13.7));
    float atten = 1.0 / (1.0 + 0.13 * d + 0.052 * d2);
    atten *= smoothstep(23.0, 6.0, d) * (1.0 - aboveRoof);
    return vec3(2.95, 1.46, 0.50) * ndl * atten * lanternIntensity * flicker * (1.0 - redTreeDark * 0.90);
}

// Ghostly pale light-green aura emanating from the player — your ONLY vision during Red Tree darkness!
vec3 playerGreenAura(vec3 worldPos, vec3 n){
    if(redTreeDark < 0.005) return vec3(0.0);
    vec3 toCam = camera - worldPos;
    float d2 = dot(toCam, toCam);
    if(d2 > 720.0) return vec3(0.0);
    float d = sqrt(d2);
    vec3 L = toCam / max(d, 0.001);
    float ndl = clamp(dot(n, L) * 0.65 + 0.35, 0.14, 1.0);
    float pulse = 0.92 + 0.08 * sin(time * 2.9 + sin(time * 5.3));
    float atten = (1.0 / (1.0 + 0.10 * d + 0.032 * d2)) * smoothstep(25.0, 2.2, d);
    return vec3(0.42, 1.42, 0.66) * ndl * atten * redTreeDark * pulse * 2.35;
}
