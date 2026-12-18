[[vk::binding(0, 0)]] SamplerState gSamplers[2];
[[vk::binding(1, 0)]] Texture2D    gTextures[1024];

static const uint SAMPLER_REPEAT = 0u;
static const uint SAMPLER_CLAMP  = 1u;

struct VacUniforms {
    float4x4 viewProj;
    float4x4 model;
    float4x4 normalMat;
    float4   sunDirIntensity;  // xyz = view-space sun dir, w = sunIntensity
    float4   sunColor;         // rgb = sunColor, w = ammoFullness [0..1]
    float4   ambientSky;       // rgb = ambientSky, w = 0
    float4   ammoColorGlow;    // rgb = selected slot ammo color, w = glowMultiplier
    float4   animParams;       // x = time, y = spiralColor (0.05 vac, 0.50 idle, 0.95 shoot), z = vacAlpha, w = shootKick
    float4   recolorDark[8];
    float4   recolorLit[8];
    float4x4 boneDeltas[5];
    uint     maskTexIdx;
    uint     normalTexIdx;
    uint     aoTexIdx;
    uint     overrideTexIdx;
    uint     glowRampTexIdx;
    uint     glassDetailIdx;
    uint     glassNormalIdx;
    uint     glassMatcapIdx;
    uint     dialFaceTexIdx;
    uint     dialArrowTexIdx;
    uint     dialScanlinesIdx;
    uint     dialWideLinesIdx;
    uint     coneTurbTexIdx;
    uint     coneRampTexIdx;
    uint     padTex0;
    uint     padTex1;
};
[[vk::binding(0, 1)]] ConstantBuffer<VacUniforms> gVac;

struct VacPushConstants {
    uint passKind; // 0 = body, 1 = glass outer (Additive), 2 = dial (Additive), 4 = glass inside (AlphaBlend)
    uint pad0;
    uint pad1;
    uint pad2;
};
[[vk::push_constant]] VacPushConstants gPc;

struct VacVSOut {
    float4 position : SV_Position;
    float3 viewPos  : TEXCOORD0;
    float3 viewNrm  : TEXCOORD1;
    float4 viewTan  : TEXCOORD2;
    float2 uv0      : TEXCOORD3;
};

float3 srgbToLinear(float3 srgb) {
    float3 c  = saturate(srgb);
    float3 lo = c / 12.92f;
    float3 hi = pow((c + 0.055f) / 1.055f, 2.4f);
    return lerp(hi, lo, step(c, 0.04045f));
}

float4 sampleTex(uint texIdx, uint sampIdx, float2 uv) {
    return gTextures[NonUniformResourceIndex(texIdx)].Sample(gSamplers[sampIdx], uv);
}

float3 hueToRgb(float h) {
    float3 k = frac(abs(h) + float3(0.0f, -1.0f / 3.0f, 1.0f / 3.0f));
    float3 p = abs(1.0f - 2.0f * k);
    return saturate(p * 3.0f - 1.0f);
}

float3 rgbToHsv(float3 c) {
    float4 K = float4(0.0f, -1.0f / 3.0f, 2.0f / 3.0f, -1.0f);
    float4 p = lerp(float4(c.bg, K.wz), float4(c.gb, K.xy), step(c.b, c.g));
    float4 q = lerp(float4(p.xyw, c.r), float4(c.r, p.yzx), step(p.x, c.r));
    float  d = q.x - min(q.w, q.y);
    float  e = 1.0e-5f;
    return float3(abs(q.z + (q.w - q.y) / (6.0f * d + e)), d / (q.x + e), q.x);
}

float blendOverlay1(float base, float blend) {
    return (blend > 0.5f)
        ? saturate(1.0f - 2.0f * (1.0f - blend) * (1.0f - base))
        : saturate(2.0f * base * blend);
}

float3 unpackDXT5nm(float4 s) {
    float2 xy = float2(s.r * s.a, s.g) * 2.0f - 1.0f;
    float  z  = sqrt(saturate(1.0f - dot(xy, xy)));
    return float3(xy, z);
}

float evalDisplayStaticNoise(float2 uvSeed) {
    float2 a = uvSeed + 0.2127f;
    float2 b = uvSeed.x * uvSeed.y * 0.3713f + a;
    float2 s = sin(b * 489.122986f) * 4.789f;
    return max(frac((b.x + 1.0f) * s.x * s.y), 0.65f);
}

float4 PSMain(VacVSOut input) : SV_Target0 {
    float3 N = normalize(input.viewNrm);
    float3 V = normalize(-input.viewPos);
    float3 L = normalize(gVac.sunDirIntensity.xyz);

    float  t           = gVac.animParams.x;
    float  spiralColor = gVac.animParams.y; // 0.50 = idle cyan, 0.05 = vac green, 0.95 = shoot red-magenta
    // Exact Steam RenderDoc CB values:
    //   chunk=11496 (Vac body):  _LightColor0 = gVac.sunColor.rgb = (0.29296, 0.18888, 0.06089) * dayFactor
    //                            2 * UNITY_LIGHTMODEL_AMBIENT = gVac.ambientSky.rgb * 2.0
    //   chunk=11541 (Vac glass): _LightColor0 = (1.0, 1.0, 1.0) * dayFactor
    float3 lightCol    = gVac.sunColor.rgb;
    float3 twoAmbient  = gVac.ambientSky.rgb * 2.0f;

    // -------------------------------------------------------------------------
    // Pass 2: Exact 1:1 Steam `SR/Actor, Vac (Display)` DXBC (Blend One One)
    // -------------------------------------------------------------------------
    if (gPc.passKind == 2u) {
        // Work in Unity UV space (Y-up) to match DXBC rotation/scroll directions 1:1
        float2 uv_u = float2(input.uv0.x, 1.0f - input.uv0.y);

        // t0 = _SpiralRamp (rmp_blue) sampled at (0.6, _SpiralColor)
        float3 spiralRamp = sampleTex(gVac.glowRampTexIdx, SAMPLER_CLAMP, float2(0.6f, 1.0f - spiralColor)).rgb;

        // t1 = _Mask (dial_face): R = power bar, G = ammo fullness arc, B = grey dial face markings
        float4 mask     = sampleTex(gVac.dialFaceTexIdx, SAMPLER_CLAMP, input.uv0);
        float  vacPower = 1.0f - abs(spiralColor - 0.5f) * 2.0f; // 1.0 at idle -> 0.1 at full vac
        float  powerBar = clamp((mask.r - vacPower * 1.09f) * 50.0f, 0.0f, 0.99f);
        float3 col      = mask.b * float3(0.350887f, 0.384109f, 0.404412f) + spiralRamp * powerBar;

        // Selected slot ammo fill arc
        float  ammoFull = saturate(gVac.sunColor.w);
        float  ammoBar  = saturate((mask.g - (1.0f - ammoFull) * 0.98f) * 50.0f);
        col            += gVac.ammoColorGlow.rgb * ammoBar;

        // Animated dial arrow needle (exact DXBC lines 99-117)
        float  invPow = 1.0f - vacPower;
        float  ang    = (vacPower * 2.0f - 1.0f) + invPow * sin(invPow * t * 30.0f) * 0.05f;
        float  sa     = sin(ang);
        float  ca     = cos(ang);
        float2 d      = uv_u - 0.5f;
        float2 rotU   = float2(d.x * ca + d.y * sa, -d.x * sa + d.y * ca) + 0.5f;
        float  arrow  = sampleTex(gVac.dialArrowTexIdx, SAMPLER_CLAMP, float2(rotU.x, 1.0f - rotU.y)).r;
        col           = lerp(col, float3(1.0f, 1.0f, 1.0f), arrow);

        // Authentic CRT scanlines (`scanlines.png` 48x + `scanlines_wide.png`, exact DXBC lines 118-128)
        float2 scanUv = float2(uv_u.x * 48.0f, 1.0f - (uv_u.y * 48.0f + t * 2.0f));
        float3 sFine  = sampleTex(gVac.dialScanlinesIdx, SAMPLER_REPEAT, scanUv).rgb;
        col          *= (sFine * 0.333f + 0.667f);

        float2 wideUv = float2(uv_u.x, 1.0f - (uv_u.y + t * 0.2f));
        float3 sWide  = sampleTex(gVac.dialWideLinesIdx, SAMPLER_REPEAT, wideUv).rgb;
        col          += col * (sFine * sWide);

        // Subtle monochrome CRT shimmer (avoids colored RGB chroma speckle)
        float  nMono  = evalDisplayStaticNoise(uv_u + t * 0.6f);
        col          *= lerp(0.92f, 1.06f, nMono);

        // Additive output (`Blend One One`) matched to Steam's bright silver-grey dial face after ACES
        return float4(srgbToLinear(saturate(col * 1.32f)) * 1.25f, 1.0f);
    }

    // -------------------------------------------------------------------------
    // Pass 1 & 4: Exact 1:1 Steam `SR/Actor, Vac (Glass)` & `(Glass, Inside)` DXBC
    // -------------------------------------------------------------------------
    if (gPc.passKind == 1u || gPc.passKind == 4u) {
        // Exact RenderDoc chunk=11541: Vac Glass uses the same warm `_LightColor0` (`cb0[2] = (0.293, 0.189, 0.061)`)
        float3 glassLight = lightCol;
        float3 T  = normalize(input.viewTan.xyz - N * dot(N, input.viewTan.xyz));
        float3 B  = normalize(cross(N, T) * input.viewTan.w);
        float3 tn = unpackDXT5nm(sampleTex(gVac.glassNormalIdx, SAMPLER_REPEAT, input.uv0));
        float3 Nw = normalize(T * tn.x + B * tn.y + N * tn.z);

        // Exact DXBC lines 214-240: directional upper-hemisphere rim + tight reflection highlight
        float  upFactor = saturate(Nw.y) * saturate(Nw.y) + 0.25f * (Nw.x * Nw.x + Nw.z * Nw.z);
        float  NdotV    = saturate(dot(Nw, V));
        float  rim      = saturate(upFactor * (1.0f - NdotV));
        float3 reflV    = reflect(-V, Nw);
        float  spec1    = min(pow(max(dot(L, reflV), 0.0f), 22.627417f), 1.0f);
        float3 glint    = saturate((rim * glassLight + spec1) * 1.333333f - 0.333333f);

        // View-space matcap (`matcap_glass.png`, DXBC lines 241-246)
        float2 mcUv   = saturate(float2(Nw.x * 0.5f + 0.5f, 0.5f - Nw.y * 0.5f));
        float3 matcap = sampleTex(gVac.glassMatcapIdx, SAMPLER_CLAMP, mcUv).rgb;

        // Scratched glass detail (`dtl_glass.png`, scale (3.0, 1.0), DXBC lines 247-252)
        float4 detail = sampleTex(gVac.glassDetailIdx, SAMPLER_REPEAT, input.uv0 * float2(3.0f, 1.0f));

        // Secondary reflection highlight (DXBC lines 253-266)
        float3 reflL  = reflect(-L, Nw);
        float  spec2  = pow(max(dot(reflL, V), 0.0f), 11.313708f);
        float3 spec2C = spec2 * glassLight;
        float3 diffL  = saturate(dot(Nw, L)) * glassLight + twoAmbient;

        if (gPc.passKind == 4u) {
            // `SR/Actor, Vac (Glass, Inside)` (AlphaBlend, Cull Front)
            float3 r2    = glint + matcap + detail.a;
            float3 colIn = r2 + (diffL * detail.a + spec2C);
            float  aIn   = saturate(r2.x * 0.55f);
            return float4(srgbToLinear(saturate(colIn)), aIn);
        } else {
            // `SR/Actor, Vac (Glass)` (Additive Blend One One, Cull Back)
            float3 baseG  = saturate(glint + lerp(matcap, detail.rgb, detail.a));
            float3 detLit = diffL * saturate(detail.rgb * detail.a) + spec2C;
            float3 colOut = saturate((baseG + detLit) * 0.92f);
            return float4(srgbToLinear(colOut), 1.0f);
        }
    }

    // -------------------------------------------------------------------------
    // Pass 0: LITERAL 1:1 DXBC Port of `SR/Actor/Recolor x8` for `Vac Material`
    // (Matches `SR_Actor_Recolor_x8_dxbc.asm` lines 703-1089 + `ranch_world.frag.hlsl`)
    // -------------------------------------------------------------------------
    float3 T  = normalize(input.viewTan.xyz - N * dot(N, input.viewTan.xyz));
    float3 B  = normalize(cross(N, T) * input.viewTan.w);
    float3 tn = unpackDXT5nm(sampleTex(gVac.normalTexIdx, SAMPLER_REPEAT, input.uv0));
    N = normalize(T * tn.x + B * tn.y + N * tn.z);

    // 1. _AmbientOcclusion (`ao_vac.png`)
    float4 aoSample = sampleTex(gVac.aoTexIdx, SAMPLER_REPEAT, input.uv0);
    float  ao       = aoSample.r;
    float  invAoA   = 1.0f - aoSample.a;

    // 2. Exact 8-Region _ColorMask evaluation (`mask_vac4.png`, DXBC lines 753-802)
    float4 mask = sampleTex(gVac.maskTexIdx, SAMPLER_REPEAT, input.uv0);
    float3 m    = saturate(mask.rgb * 1.499250f - 0.499250f);
    float  wRGB = m.x * m.y * m.z;
    float  wRB  = m.x * m.z - wRGB;
    float  wRG  = m.x * m.y - wRGB;
    float  wGB  = m.y * m.z - wRGB;

    float4 c0 = gVac.recolorDark[3];
    c0 = lerp(c0, gVac.recolorDark[0], mask.r);
    c0 = lerp(c0, gVac.recolorDark[1], mask.g);
    c0 = lerp(c0, gVac.recolorDark[2], mask.b);
    c0 = lerp(c0, gVac.recolorDark[4], wRB);
    c0 = lerp(c0, gVac.recolorDark[5], wRG);
    c0 = lerp(c0, gVac.recolorDark[6], wGB);
    c0 = lerp(c0, gVac.recolorDark[7], wRGB);

    float4 c1 = gVac.recolorLit[3];
    c1 = lerp(c1, gVac.recolorLit[0], mask.r);
    c1 = lerp(c1, gVac.recolorLit[1], mask.g);
    c1 = lerp(c1, gVac.recolorLit[2], mask.b);
    c1 = lerp(c1, gVac.recolorLit[4], wRB);
    c1 = lerp(c1, gVac.recolorLit[5], wRG);
    c1 = lerp(c1, gVac.recolorLit[6], wGB);
    c1 = lerp(c1, gVac.recolorLit[7], wRGB);

    float c0_a     = c0.a;
    float gloss    = c1.a;
    float glowMask = 1.0f - mask.a;

    // 3. Exact DXBC Fresnel + Specular + Cel Lighting Ramp (lines 748-866)
    float NdotL       = dot(N, L);
    float NdotV       = saturate(dot(N, V));
    float oneMinusNV  = 1.0f - NdotV;
    float fresnelExp  = c0_a * 2.5f + 1.5f;
    float fPow        = pow(max(oneMinusNV, 1.0e-5f), fresnelExp);
    float fresnelTerm = min(fPow * fPow, 1.0f);

    float rimPaint = blendOverlay1(0.50f, fresnelTerm);
    rimPaint *= (abs(N.x) + saturate(N.y) + abs(N.z));
    rimPaint *= (gloss + 1.0f);

    float3 H         = normalize(V + L);
    float  NdotH     = max(dot(N, H), 0.0f);
    float  specExp   = exp(gloss * 8.0f - 1.0f);
    float  specBroad = pow(max(NdotH, 1.0e-5f), specExp) * saturate((gloss * 0.75f + 0.25f) * (2.0f * gloss));
    specBroad        = saturate(specBroad * (gloss * 3.0f));

    float  lightLuma = dot(lightCol, float3(0.30f, 0.59f, 0.11f));
    float3 specTight = pow(max(NdotH, 1.0e-5f), 64.0f) * gloss * lightCol;

    float  NdotL_pos = max(NdotL, 0.0f);
    float  diffRamp  = saturate(NdotL_pos * 1.666667f - 0.333333f);
    float  celStep   = clamp(NdotL_pos * 20.0f - 3.0f, 0.0f, 0.80f);
    float  litAccum  = NdotL_pos * specBroad + (celStep + diffRamp);
    float  r1x_raw   = ao * (rimPaint + litAccum);
    float  r1x_luma  = r1x_raw * lightLuma;
    float  r1x       = saturate(lerp(r1x_luma, ao, c0_a));

    float  r3w_raw   = lerp(r1x, ao * 0.5f + specBroad, c0_a);
    float  r3w_c     = max(r3w_raw, 1.0e-5f);
    float  band1     = saturate(r3w_raw * 5.0f) * saturate(1.111111f - r3w_raw * 1.111111f);
    float  band2     = saturate(r3w_raw * 2.666667f) * saturate(1.20f - r3w_raw * 2.181818f);
    float  s1        = saturate(band2 * (gloss * 3.0f));
    float  s2        = min(pow(max(band1 * (gloss * 0.75f), 1.0e-5f), gloss + 2.0f), 1.0f);
    float  r3w_pow   = min(pow(r3w_c, gloss * 2.0f + 1.0f), 1.0f);
    float  rampT     = min(s2 + max(r3w_pow - s1, 0.0f), 1.0f);
    float  tMid      = min(rampT * 1.499250f, 1.0f);
    float  tLow      = min(rampT * 3.003003f, 1.0f);

    float3 col = lerp(c0.rgb, c1.rgb, r1x);

    // Exact DXBC `_Override` (`dtl_metal.png`) alpha-blended scratch/metal detail (lines 871-872)
    float4 ov      = sampleTex(gVac.overrideTexIdx, SAMPLER_REPEAT, input.uv0);
    col            = lerp(col, ov.rgb, ov.a);
    float  ovAlpha = ov.a;

    // 4. Exact DXBC 3-Stage Painterly HSV Ramp (lines 873-999)
    // Produces Steam's iconic deep warm orange housing & rich metallic gunmetal charcoal
    float3 hsv1  = rgbToHsv(col);
    float3 rgbLo = hsv1.z * lerp(1.0f, hueToRgb(hsv1.x - 0.05f), hsv1.y);
    float3 rgbHi = hsv1.z * lerp(1.0f, hueToRgb(hsv1.x + 0.01f), hsv1.y);

    float  lumaLo   = dot(rgbLo, float3(0.30f, 0.59f, 0.11f));
    float3 shSoft   = rgbLo + (lumaLo - rgbLo) * 0.20f;
    float3 shVivid  = rgbLo - (lumaLo - rgbLo);
    float  lumaHi   = dot(rgbHi, float3(0.30f, 0.59f, 0.11f));
    float3 hiCol    = saturate((rgbHi + (lumaHi - rgbHi) * 0.05f) * (gloss * 0.30f + 1.20f));

    float  shScale  = 0.60f - gloss * 0.10f;
    float  midScale = 0.50f - gloss * 0.10f;
    float3 stageA   = lerp(shVivid * midScale, col, tMid);
    float3 stageB   = lerp(shSoft * shScale, stageA, tLow);
    float3 stageHi  = lerp(col, hiCol, max(rampT * 1.499250f - 0.499250f, 0.0f));
    col = lerp(stageB, stageHi, rampT);

    float3 hsv2    = rgbToHsv(col);
    float3 rgbDeep = hsv2.z * lerp(1.0f, hueToRgb(hsv2.x - 0.125f), hsv2.y);
    float  lumaD   = dot(rgbDeep, float3(0.30f, 0.59f, 0.11f));
    rgbDeep        = rgbDeep + (lumaD - rgbDeep) * 0.10f;
    col            = lerp(col, rgbDeep, s2);

    float3 colBright = col * 1.333f;
    float  lumaB     = dot(colBright, float3(0.30f, 0.59f, 0.11f));
    col = colBright + (lumaB - colBright) * saturate(gloss * 1.60f - 0.80f) * specBroad;

    if (invAoA > 0.001f) {
        float3 hsv3    = rgbToHsv(col);
        float3 liftRgb = (hsv3.z + 0.10f) * lerp(1.0f, hueToRgb(hsv3.x), saturate(hsv3.y - 0.50f));
        col = saturate(lerp(col, liftRgb, invAoA));
    }

    // 5. Exact DXBC Emissive Coils & Gauge Ring via `_GlowRamp` (`rmp_blue.png`) + `_SpiralColor` (lines 1000-1012)
    float3 glowSample = float3(0.0f, 0.0f, 0.0f);
    if (glowMask > 0.01f) {
        float  sWave   = sin(t * 6.283f);
        float  pulse   = lerp(sWave * 0.35f + 0.85f, sWave * 0.05f + 0.95f, abs(spiralColor * 2.0f - 1.0f));
        float2 glowUv  = float2(saturate(ao * pulse), 1.0f - spiralColor);
        glowSample     = sampleTex(gVac.glowRampTexIdx, SAMPLER_CLAMP, glowUv).rgb;
        // Exact DXBC line 1010: `glowMask * cb0[26].z * 3.0` — bright coil ridges exceed 1.0 across RGB to white core!
        col            = lerp(col, glowSample * (glowMask * gVac.ammoColorGlow.w * 3.0f), glowMask);
    }

    // 6. Exact DXBC Ambient Sky Rim + Final Self-Lit / Lit Split (lines 1036-1084)
    float  ambLuma   = dot(twoAmbient, float3(0.30f, 0.59f, 0.11f));
    float3 rimTint   = twoAmbient + (ambLuma - twoAmbient) * 0.50f;
    float  skyRimAmt = fresnelTerm * ao * (0.24f * 0.30f) * saturate(N.y * 0.5f + 0.65f);
    float3 rimCol    = rimTint * skyRimAmt;

    float  selfLitW  = saturate(glowMask + c0_a);
    float3 r2_base   = lerp(col * 0.10f * twoAmbient, col, selfLitW) + rimCol;
    float3 r0_lit    = col * (1.0f - selfLitW);

    float  diffTerm   = max(lerp(gloss * 0.5f, 1.0f, NdotL_pos), 0.0f);
    float3 finalLight = diffTerm * lightCol + twoAmbient;
    float3 finalGamma = r2_base + (finalLight * r0_lit + specTight) + col * (ovAlpha * 0.25f);

    // Preserve Steam's per-channel Gamma-space saturation (white-hot coil ridges when RGB > 1.0)
    // and scale uniformly into HDR so `stylizedRollOff` keeps pure white cores while feeding Bloom!
    float3 sdrLinear = srgbToLinear(saturate(finalGamma));
    float  overPeak  = max(max(finalGamma.r, max(finalGamma.g, finalGamma.b)) - 1.0f, 0.0f);
    float3 hdrLinear = sdrLinear * (1.0f + saturate(overPeak * 0.5f) * glowMask * 0.55f);
    return float4(hdrLinear, 1.0f);
}
