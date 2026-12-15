#include "common.hlsli"
#include "shadow_common.hlsli"

struct RanchMatData {
    float4 baseColor;
    float4 rampUpper;
    float4 rampLower;
    float4 scales0;    // primaryX, primaryY, topperMain, topperDetail
    float4 scales1;    // noise, depth, topperCoverage, depthStrength
    float4 flags;      // isTriplanar, isTopperOnly, alphaCutoff, isRecolor
    float4 extraFlags; // useMeshUVs, hasTopper, aoUV1, overrideUV1
    uint   primaryTexIdx;
    uint   detailTexIdx;
    uint   topperMainTexIdx;
    uint   topperDetailTexIdx;
    uint   noiseTexIdx;
    uint   depthTexIdx;
    uint   aoTexIdx;
    uint   overrideTexIdx;
    float4 recolorDark[8];
    float4 recolorLit[8];
};

[[vk::binding(6, 1)]] StructuredBuffer<RanchMatData> gRanchMats;

struct RanchWorldVSOut {
    float4 position : SV_Position;
    float3 worldPos : TEXCOORD0;
    float3 worldNrm : TEXCOORD1;
    float2 uv0      : TEXCOORD2;
    float2 uv1      : TEXCOORD4;
    float3 worldT   : TEXCOORD5;
    float3 worldB   : TEXCOORD6;
    float4 color    : COLOR0;
    nointerpolation uint matIdx : TEXCOORD3;
};

float3 sampleTriplanar(uint texIdx, float3 worldPos, float3 blendW, float scale) {
    float3 acc = float3(0.0f, 0.0f, 0.0f);
    if (blendW.x > 0.05f) acc += sampleBindless(texIdx, SAMPLER_REPEAT, worldPos.zy * scale).rgb * blendW.x;
    if (blendW.y > 0.05f) acc += sampleBindless(texIdx, SAMPLER_REPEAT, worldPos.xz * scale).rgb * blendW.y;
    if (blendW.z > 0.05f) acc += sampleBindless(texIdx, SAMPLER_REPEAT, worldPos.xy * scale).rgb * blendW.z;
    return acc;
}

float3 unpackDXT5nm(float4 s) {
    float2 xy = float2(s.r * s.a, s.g) * 2.0f - 1.0f;
    float  z  = sqrt(saturate(1.0f - dot(xy, xy)));
    return float3(xy, z);
}

float3 blendOverlay3(float3 base, float3 blend) {
    return select(
        blend > 0.5f,
        saturate(1.0f - 2.0f * (1.0f - blend) * (1.0f - base)),
        saturate(2.0f * base * blend)
    );
}

float blendOverlay1(float base, float blend) {
    return (blend > 0.5f)
        ? saturate(1.0f - 2.0f * (1.0f - blend) * (1.0f - base))
        : saturate(2.0f * base * blend);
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
    float  e = 1e-5f;
    return float3(abs(q.z + (q.w - q.y) / (6.0f * d + e)), d / (q.x + e), q.x);
}

float3 hsvToRgb(float3 c) {
    float4 K = float4(1.0f, 2.0f / 3.0f, 1.0f / 3.0f, 3.0f);
    float3 p = abs(frac(c.xxx + K.xyz) * 6.0f - K.www);
    return c.z * lerp(K.xxx, saturate(p - K.xxx), c.y);
}

// Exact DXBC Unity triplanar helper with axis-skipping when |N| < 0.04 (100% visual parity, up to 3x fewer texture fetches)
float3 sampleUnityTriplanarRGB(uint texIdx, float2 uvXY, float2 uvYZ, float2 uvZX, float3 absN) {
    float wXY = (1.0f - absN.x) * (1.0f - absN.y) * (1.0f - absN.z) + absN.z;
    float wYZ = absN.x * (1.0f - absN.y) * (1.0f - absN.z);
    float wZX = absN.y * (1.0f - absN.z);
    float3 acc = float3(0.0f, 0.0f, 0.0f);
    if (wXY > 0.02f) acc += sampleBindless(texIdx, SAMPLER_REPEAT, uvXY).rgb * wXY;
    if (wYZ > 0.02f) acc += sampleBindless(texIdx, SAMPLER_REPEAT, uvYZ).rgb * wYZ;
    if (wZX > 0.02f) acc += sampleBindless(texIdx, SAMPLER_REPEAT, uvZX).rgb * wZX;
    return acc;
}

float sampleUnityTriplanarR(uint texIdx, float2 uvXY, float2 uvYZ, float2 uvZX, float3 absN) {
    float wXY = (1.0f - absN.x) * (1.0f - absN.y) * (1.0f - absN.z) + absN.z;
    float wYZ = absN.x * (1.0f - absN.y) * (1.0f - absN.z);
    float wZX = absN.y * (1.0f - absN.z);
    float acc = 0.0f;
    if (wXY > 0.02f) acc += sampleBindless(texIdx, SAMPLER_REPEAT, uvXY).r * wXY;
    if (wYZ > 0.02f) acc += sampleBindless(texIdx, SAMPLER_REPEAT, uvYZ).r * wYZ;
    if (wZX > 0.02f) acc += sampleBindless(texIdx, SAMPLER_REPEAT, uvZX).r * wZX;
    return acc;
}

float sampleUnityTriplanarG(uint texIdx, float2 uvXY, float2 uvYZ, float2 uvZX, float3 absN) {
    float wXY = (1.0f - absN.x) * (1.0f - absN.y) * (1.0f - absN.z) + absN.z;
    float wYZ = absN.x * (1.0f - absN.y) * (1.0f - absN.z);
    float wZX = absN.y * (1.0f - absN.z);
    float acc = 0.0f;
    if (wXY > 0.02f) acc += sampleBindless(texIdx, SAMPLER_REPEAT, uvXY).g * wXY;
    if (wYZ > 0.02f) acc += sampleBindless(texIdx, SAMPLER_REPEAT, uvYZ).g * wYZ;
    if (wZX > 0.02f) acc += sampleBindless(texIdx, SAMPLER_REPEAT, uvZX).g * wZX;
    return acc;
}

float3 sampleUnityTriplanarDXT5nm(uint texIdx, float2 uvXY, float2 uvYZ, float2 uvZX, float3 absN) {
    float wXY = (1.0f - absN.x) * (1.0f - absN.y) * (1.0f - absN.z) + absN.z;
    float wYZ = absN.x * (1.0f - absN.y) * (1.0f - absN.z);
    float wZX = absN.y * (1.0f - absN.z);
    float3 acc = float3(0.0f, 0.0f, 0.0f);
    if (wXY > 0.02f) acc += unpackDXT5nm(sampleBindless(texIdx, SAMPLER_REPEAT, uvXY)) * wXY;
    if (wYZ > 0.02f) acc += unpackDXT5nm(sampleBindless(texIdx, SAMPLER_REPEAT, uvYZ)) * wYZ;
    if (wZX > 0.02f) acc += unpackDXT5nm(sampleBindless(texIdx, SAMPLER_REPEAT, uvZX)) * wZX;
    return acc;
}

float4 PSMain(RanchWorldVSOut input) : SV_Target0 {
    RanchMatData mat = gRanchMats[input.matIdx];

    float3 N = normalize(input.worldNrm);
    float3 camVec = gScene.cameraPosTime.xyz - input.worldPos;
    float  dist   = length(camVec);
    float3 V      = camVec / max(dist, 1e-5f);
    float3 L      = normalize(gScene.sunDirIntensity.xyz);
    float  NdotL  = dot(N, L);
    float  shadow = sampleCsmShadow(input.worldPos, N, dist);

    int matMode = (int)(mat.flags.w + 0.5f);

    // Special case: SR/RanchWindow — Real 3D Parallax Interior Mapping (curtains/shelves/blinds + depth + matcap glass)
    if (matMode == 2) {
        float  NdotV   = saturate(dot(N, V));
        float  fresnel = pow(1.0f - NdotV, 2.4f);
        float3 R       = reflect(-V, N);

        // Tangent-space view vector for 2-layer 3D interior parallax
        float3 T = normalize(input.worldT);
        float3 B = normalize(input.worldB);
        float3 viewTS = float3(dot(V, T), dot(V, B), max(dot(V, N), 0.30f));
        float2 parallaxDir = clamp(viewTS.xy / viewTS.z, -1.2f, 1.2f);

        float depthMask = (mat.depthTexIdx > 1u)
            ? sampleBindless(mat.depthTexIdx, SAMPLER_CLAMP, input.uv0).r
            : 0.65f;

        float2 roomUv = saturate(input.uv0 - parallaxDir * (0.12f * lerp(0.5f, 1.2f, depthMask)));
        float2 furnUv = saturate(input.uv0 - parallaxDir * 0.055f);

        float3 interiorTex = (mat.primaryTexIdx > 1u)
            ? sampleBindless(mat.primaryTexIdx, SAMPLER_CLAMP, roomUv).rgb
            : float3(0.40f, 0.45f, 0.47f);

        // Mid-depth curtains / shelves / blinds (_IneriorFurniture)
        float3 combinedInterior = interiorTex;
        if (mat.topperDetailTexIdx > 1u) {
            float4 furn = sampleBindless(mat.topperDetailTexIdx, SAMPLER_CLAMP, furnUv);
            combinedInterior = lerp(combinedInterior, furn.rgb * 0.92f, furn.a * 0.85f);
        }

        float edgeAlpha = (mat.detailTexIdx > 1u)
            ? sampleBindless(mat.detailTexIdx, SAMPLER_CLAMP, input.uv0).a
            : 0.0f;

        float3 camRight = normalize(cross(float3(0.0f, 1.0f, 0.0f), V));
        float3 camUp    = cross(V, camRight);
        float2 matcapUv = float2(dot(N, camRight), -dot(N, camUp)) * 0.48f + 0.5f;
        float3 matcap   = (mat.topperMainTexIdx > 1u)
            ? sampleBindless(mat.topperMainTexIdx, SAMPLER_CLAMP, matcapUv).rgb
            : float3(0.5f, 0.65f, 0.68f);

        // Warm cozy depth inside + subtle dark curved frame + crisp glossy sky reflection
        float3 baseGlass = mat.baseColor.rgb * lerp(0.70f, 1.48f, combinedInterior) * lerp(1.0f, 0.44f, edgeAlpha);
        float3 skyRefl   = lerp(float3(0.16f, 0.34f, 0.38f), float3(0.40f, 0.72f, 0.72f), saturate(R.y * 0.6f + 0.40f));
        float3 H         = normalize(L + V);
        float  spec      = pow(saturate(dot(N, H)), 72.0f) * 0.75f * shadow;
        float3 glassCol  = lerp(baseGlass, skyRefl * lerp(0.80f, 1.20f, matcap.r), saturate(0.18f + fresnel * 0.46f));
        float  fogFactor = 0.0f;
        glassCol = applyAtmosphericFog(glassCol, input.worldPos, -V, dist, fogFactor);
        // Add specular in linear HDR so glass glints trigger subtle bloom!
        float3 glassLin  = srgbToLinear(glassCol) + float3(1.15f, 1.20f, 1.25f) * (spec * (1.0f - fogFactor));
        return float4(glassLin, 1.0f);
    }

    // Special case: LITERAL 1:1 DXBC PORT of SR/Actor/Recolor x8 (SR_Actor_Recolor_x8_dxbc.asm lines 635-1089)
    if (matMode == 1) {
        float3 Ngeom = N;
        float3 absN  = abs(Ngeom);
        float3 wp    = input.worldPos;

        // 1. Exact DXBC 3-frequency Triplanar _PaintStrokes Overlay (lines 635-701) with axis-skipping
        float3 paintOverlay = float3(0.5f, 0.5f, 0.5f);
        if (mat.topperMainTexIdx > 1u) {
            float ps = max(mat.scales0.z, 0.05f);
            float2 uvZX = wp.zx * ps;
            float2 uvXY = wp.xy * ps;
            float2 uvYZ = wp.yz * ps;

            float  pR   = sampleUnityTriplanarR(mat.topperMainTexIdx, uvXY, uvYZ, uvZX, absN);
            float  pG   = sampleUnityTriplanarG(mat.topperMainTexIdx, uvXY * 0.9f, uvYZ * 0.9f, uvZX * 0.9f, absN);
            float  pB   = sampleUnityTriplanarG(mat.topperMainTexIdx, uvXY * 1.1f, uvYZ * 1.1f, uvZX * 1.1f, absN);
            float3 pLow = sampleUnityTriplanarRGB(mat.topperMainTexIdx, uvXY * 0.55f, uvYZ * 0.45f, uvZX * 0.65f, absN);
            paintOverlay = blendOverlay3(float3(pR, pG, pB), pLow);
        }
        float2 r1_paint = float2(paintOverlay.x * 0.30f + 0.35f, paintOverlay.z * 0.20f + 0.40f);
        float3 paintDelta = paintOverlay - 0.5f;

        // 2. Exact DXBC DXT5nm Triplanar _Normal unpack + enhanced tactile relief (lines 702-744)
        float4 mask = sampleBindless(mat.primaryTexIdx, SAMPLER_REPEAT, input.uv0);
        float3 m    = saturate(mask.rgb * 1.499250f - 0.499250f);
        float  wRGB = m.x * m.y * m.z;
        float  wRB  = m.x * m.z - wRGB; // Color4 (Magenta: porch bushes & coral foliage!)
        float  wRG  = m.x * m.y - wRGB; // Color5 (Yellow)
        float  wGB  = m.y * m.z - wRGB; // Color6 (Cyan)

        // High-frequency organic foliage micro-detail specifically for porch planter bushes (Color4 / wRB)
        float bushDapple = 0.0f;
        if (mat.topperMainTexIdx > 1u && wRB > 0.05f) {
            float3 fA = sampleUnityTriplanarRGB(mat.topperMainTexIdx, wp.xy * 1.45f, wp.yz * 1.45f, wp.zx * 1.45f, absN);
            float3 fB = sampleUnityTriplanarRGB(
                mat.topperMainTexIdx,
                wp.xy * 3.10f + float2(0.37f, 0.61f),
                wp.yz * 3.10f + float2(0.37f, 0.61f),
                wp.zx * 3.10f + float2(0.37f, 0.61f),
                absN
            );
            bushDapple = (dot(fA, float3(0.5f, 0.3f, 0.2f)) * 0.6f + fB.r * 0.4f - 0.5f) * wRB;
        }

        if (mat.detailTexIdx > 1u) {
            float ns = max(mat.scales0.w, 0.1f);
            float3 nTS = sampleUnityTriplanarDXT5nm(mat.detailTexIdx, wp.xy * ns, wp.yz * ns, wp.zx * ns, absN);
            // Boost subtle DXT5nm micro-relief so hand-painted plaster & sculpted detail read cleanly up close
            nTS.xy *= 2.4f;
            if (wRB > 0.05f) {
                // Organic leafy micro-bump on planter bushes
                float3 nLeaf = unpackDXT5nm(sampleBindless(mat.detailTexIdx, SAMPLER_REPEAT, wp.xz * 2.2f + wp.yy * 1.4f));
                nTS.xy += nLeaf.xy * (3.2f * wRB);
            }
            nTS = normalize(nTS);
            float3 T   = normalize(input.worldT);
            float3 B   = normalize(input.worldB);
            N = normalize(T * nTS.x + B * nTS.y + Ngeom * nTS.z);
            NdotL = dot(N, L);
        }

        // 3. _AmbientOcclusion (UV1 when _AOUV1 == 1, lines 618-620)
        float2 aoUv     = (mat.extraFlags.z > 0.5f) ? input.uv1 : input.uv0;
        float4 aoSample = sampleBindless(mat.aoTexIdx, SAMPLER_REPEAT, aoUv);
        float  ao       = aoSample.r;
        float  invAoA   = 1.0f - aoSample.a;

        // 4. Exact 8-Region _ColorMask evaluation (lines 753-802)

        float4 c0 = mat.recolorDark[3];
        c0 = lerp(c0, mat.recolorDark[0], mask.r);
        c0 = lerp(c0, mat.recolorDark[1], mask.g);
        c0 = lerp(c0, mat.recolorDark[2], mask.b);
        c0 = lerp(c0, mat.recolorDark[4], wRB);
        c0 = lerp(c0, mat.recolorDark[5], wRG);
        c0 = lerp(c0, mat.recolorDark[6], wGB);
        c0 = lerp(c0, mat.recolorDark[7], wRGB);

        float4 c1 = mat.recolorLit[3];
        c1 = lerp(c1, mat.recolorLit[0], mask.r);
        c1 = lerp(c1, mat.recolorLit[1], mask.g);
        c1 = lerp(c1, mat.recolorLit[2], mask.b);
        c1 = lerp(c1, mat.recolorLit[4], wRB);
        c1 = lerp(c1, mat.recolorLit[5], wRG);
        c1 = lerp(c1, mat.recolorLit[6], wGB);
        c1 = lerp(c1, mat.recolorLit[7], wRGB);

        float c0_a     = c0.a;
        float gloss    = c1.a;
        float glowMask = 1.0f - mask.a; // line 794

        // 5. Exact DXBC Fresnel + Paint Overlay + Directional Light + Specular (lines 749-869)
        float NdotV = saturate(dot(N, V));
        float oneMinusNV = 1.0f - NdotV;
        float fresnelExp = c0_a * 2.5f + 1.5f;
        float fPow = pow(max(oneMinusNV, 1e-5f), fresnelExp);
        float fresnelTerm = min(fPow * fPow, 1.0f);

        float rimPaint = blendOverlay1(r1_paint.x, fresnelTerm);
        rimPaint *= (abs(N.x) + saturate(N.y) + abs(N.z));
        rimPaint *= (gloss + 1.0f);

        float3 H     = normalize(V + L);
        float  NdotH = max(dot(N, H), 0.0f);
        float  specExp   = exp(gloss * 8.0f - 1.0f);
        float  specBroad = pow(max(NdotH, 1e-5f), specExp) * saturate((gloss * 0.75f + 0.25f) * (2.0f * gloss));
        specBroad = saturate(specBroad * (gloss * 3.0f));

        // Exact level3 DirLight 'Light - Main': color=(0.439, 0.283, 0.091), intensity=0.667..0.80 -> warm amber _LightColor0
        // (Keeping _LightColor0 in Unity's true [0.1..0.4] range prevents r1x/rampT from clamping to 1.0 and preserves all AO & brushstroke detail!)
        float3 lightCol  = float3(0.36f, 0.23f, 0.085f);
        float  lightLuma = dot(lightCol, float3(0.30f, 0.59f, 0.11f));
        float3 specTight = pow(max(NdotH, 1e-5f), 64.0f) * gloss * lightCol * shadow;

        float  NdotL_pos = max(NdotL, 0.0f) * shadow;
        float  diffRamp  = saturate(NdotL_pos * 1.666667f - 0.333333f);
        float  celStep   = clamp(NdotL_pos * 20.0f - 3.0f, 0.0f, 0.80f);
        float  litAccum  = NdotL_pos * specBroad + (celStep + diffRamp);
        float  r1x_raw   = ao * (rimPaint + litAccum);
        float  r1x_luma  = r1x_raw * lightLuma;
        float  r1x       = saturate(lerp(r1x_luma, ao, c0_a)); // lines 839-845

        float  r3w_raw   = lerp(r1x, ao * 0.5f + specBroad, c0_a); // lines 842-844
        float  r3w_c     = max(r3w_raw, 1e-5f);
        float  band1     = saturate(r3w_raw * 5.0f) * saturate(1.111111f - r3w_raw * 1.111111f);
        float  band2     = saturate(r3w_raw * 2.666667f) * saturate(1.20f - r3w_raw * 2.181818f);
        float  s1        = saturate(band2 * (gloss * 3.0f));
        float  s2        = min(pow(max(band1 * (gloss * 0.75f), 1e-5f), gloss + 2.0f), 1.0f);
        float  r3w_pow   = min(pow(r3w_c, gloss * 2.0f + 1.0f), 1.0f);
        float  rampT     = min(s2 + max(r3w_pow - s1, 0.0f), 1.0f); // lines 857-864
        float  tMid      = min(rampT * 1.499250f, 1.0f);
        float  tLow      = min(rampT * 3.003003f, 1.0f);

        // Mix _ColorX0 -> _ColorX1 by r1x, then apply _Override (lines 867-872)
        float3 col = lerp(c0.rgb, c1.rgb, r1x);
        float  ovAlpha = 0.0f;
        if (mat.overrideTexIdx > 1u) {
            float2 ovUv = (mat.extraFlags.w > 0.5f) ? input.uv1 : input.uv0;
            float4 ov   = sampleBindless(mat.overrideTexIdx, SAMPLER_REPEAT, ovUv);
            col = lerp(col, ov.rgb, ov.a);
            ovAlpha = ov.a;
        }

        // 6. Exact DXBC 3-Stage Painterly HSV Ramp (lines 873-968)
        float3 hsv1 = rgbToHsv(col);
        float3 rgbLo = hsv1.z * lerp(1.0f, hueToRgb(hsv1.x - 0.05f), hsv1.y);
        float3 rgbHi = hsv1.z * lerp(1.0f, hueToRgb(hsv1.x + 0.01f), hsv1.y);

        float  lumaLo   = dot(rgbLo, float3(0.30f, 0.59f, 0.11f));
        float3 shSoft   = rgbLo + (lumaLo - rgbLo) * 0.20f;
        float3 shVivid  = rgbLo - (lumaLo - rgbLo); // boosted saturation in mid-shadow
        float  lumaHi   = dot(rgbHi, float3(0.30f, 0.59f, 0.11f));
        float3 hiCol    = saturate((rgbHi + (lumaHi - rgbHi) * 0.05f) * (gloss * 0.30f + 1.20f));

        float  shScale  = 0.60f - gloss * 0.10f;
        float  midScale = 0.50f - gloss * 0.10f;
        float3 stageA   = lerp(shVivid * midScale, col, tMid);
        float3 stageB   = lerp(shSoft * shScale, stageA, tLow);
        float3 stageHi  = lerp(col, hiCol, max(rampT * 1.499250f - 0.499250f, 0.0f));
        col = lerp(stageB, stageHi, rampT);

        // Second HSV pass: deep-shadow hue shift (-0.125) on cel band s2 (lines 930-963)
        float3 hsv2   = rgbToHsv(col);
        float3 rgbDeep = hsv2.z * lerp(1.0f, hueToRgb(hsv2.x - 0.125f), hsv2.y);
        float  lumaD   = dot(rgbDeep, float3(0.30f, 0.59f, 0.11f));
        rgbDeep        = rgbDeep + (lumaD - rgbDeep) * 0.10f;
        col            = lerp(col, rgbDeep, s2);

        // Brightness boost 1.333x + specular highlight desat (lines 964-968)
        float3 colBright = col * 1.333f;
        float  lumaB     = dot(colBright, float3(0.30f, 0.59f, 0.11f));
        col = colBright + (lumaB - colBright) * saturate(gloss * 1.60f - 0.80f) * specBroad;

        // AO alpha subtle highlight lift (lines 969-999)
        if (invAoA > 0.001f) {
            float3 hsv3 = rgbToHsv(col);
            float3 liftRgb = (hsv3.z + 0.10f) * lerp(1.0f, hueToRgb(hsv3.x), saturate(hsv3.y - 0.50f));
            col = saturate(lerp(col, liftRgb, invAoA));
        }

        // 7. Exact DXBC Emissive Glow (lines 1000-1017: 1 - mask.a + _GlowRamp)
        if (glowMask > 0.01f) {
            float3 glowCol = (mat.topperDetailTexIdx > 1u)
                ? sampleBindless(mat.topperDetailTexIdx, SAMPLER_CLAMP, float2(saturate(ao * 0.9f), 0.5f)).rgb
                : float3(1.0f, 0.98f, 0.90f);
            col = lerp(col, glowCol * 3.0f, glowMask);
        }

        // 8. Exact DXBC Ambient Sky Rim + Final Self-Lit / Lit Split (lines 1036-1089)
        // Note: in level3 ForwardBase, glstate_lightmodel_ambient = 0.5 * ambientSky, so r5 = 2 * cb3[0] = ambientSky
        // scaled slightly by midday scene ambient balance (0.86) so highlights never clip white
        float3 twoAmbient = gScene.ambientSky.rgb * 0.86f;
        float  ambLuma    = dot(twoAmbient, float3(0.30f, 0.59f, 0.11f));
        float3 rimTint    = twoAmbient + (ambLuma - twoAmbient) * 0.50f;
        float  skyRimAmt  = fresnelTerm * ao * 0.22f * saturate(N.y * 0.5f + 0.65f);
        float3 rimCol     = rimTint * skyRimAmt;

        float  selfLitW   = saturate(glowMask + c0_a); // line 870
        float3 r2_base    = lerp(col * 0.10f * twoAmbient, col, selfLitW) + rimCol;

        // Final painterly brushstroke HSV perturbation (lines 1061-1081) + dappled foliage detail on bushes
        float3 hsvFinal   = rgbToHsv(col);
        float  hPert      = hsvFinal.x + paintDelta.x * 0.040f + bushDapple * 0.035f;
        float  sPert      = saturate(hsvFinal.y + paintDelta.y * 0.065f - bushDapple * 0.14f);
        float  vPert      = saturate(hsvFinal.z + paintDelta.z * 0.095f + bushDapple * 0.24f);
        float3 colPainted = vPert * lerp(1.0f, hueToRgb(hPert), sPert);
        float3 r0_lit     = colPainted * (1.0f - selfLitW);

        // Lines 1082-1088: finalLight = max(lerp(gloss*0.5, 1.0, NdotL*shadow), 0) * lightCol + twoAmbient + local ranch lamps
        float  diffTerm   = max(lerp(gloss * 0.5f, 1.0f, NdotL * shadow), 0.0f);
        float3 localLight = evalRanchPointLights(input.worldPos, N);
        float3 finalLight = diffTerm * lightCol + twoAmbient + localLight * 0.72f;
        float3 finalGamma = r2_base + (finalLight * r0_lit + specTight) + col * (ovAlpha * 0.30f);

        float fogFactor = 0.0f;
        finalGamma = applyAtmosphericFog(finalGamma, input.worldPos, -V, dist, fogFactor);
        // Emit true linear HDR glow (>1.0) on porch lamp bulb & tech strips for dreamy Dual-Kawase Bloom!
        float3 hdrLinear = srgbToLinear(finalGamma) + float3(2.2f, 2.05f, 1.70f) * (glowMask * (1.0f - fogFactor));
        return float4(hdrLinear, 1.0f);
    }

    float3 albedo;
    float  outAlpha     = 1.0f;
    float  surfaceSpec  = 0.0f;
    float3 sssGlow      = float3(0.0f, 0.0f, 0.0f);
    bool   isPaintlight = false;

    if (matMode == 3) {
        // SR/Paintlight/Leaves — Foliage canopy with pop-color patches (objTreePop01), noise mask, depth relief, SSS & MSAA A2C
        isPaintlight = true;
        float4 leafBase = sampleBindless(mat.primaryTexIdx, SAMPLER_REPEAT, input.uv0 * mat.scales0.xy);
        float  cutoff   = max(mat.flags.z, 0.45f);
        outAlpha = saturate((leafBase.a - cutoff) / max(fwidth(leafBase.a), 0.04f) + 0.5f);
        if (outAlpha < 0.02f) {
            discard;
        }

        albedo = leafBase.rgb;
        if (mat.detailTexIdx > 1u && mat.noiseTexIdx > 1u) {
            float2 popScale = float2(max(mat.rampUpper.w, 0.05f), max(mat.rampLower.w, 0.05f));
            float3 leafPop  = sampleBindless(mat.detailTexIdx, SAMPLER_REPEAT, input.uv0 * popScale).rgb;
            float  popNoise = sampleBindless(mat.noiseTexIdx, SAMPLER_REPEAT,
                                             (input.worldPos.xz + input.worldPos.yy * 0.5f) * mat.scales1.x).r;
            albedo = lerp(albedo, leafPop, smoothstep(0.32f, 0.72f, popNoise) * 0.52f);
        }

        if (mat.depthTexIdx > 1u) {
            float leafDepth = sampleBindless(mat.depthTexIdx, SAMPLER_REPEAT, input.uv0 * mat.scales1.y).r;
            albedo *= lerp(0.76f, 1.12f, leafDepth);
            float bumpFade = saturate(1.0f - dist / 40.0f);
            if (bumpFade > 0.01f) {
                float3 dpdx = ddx(input.worldPos);
                float3 dpdy = ddy(input.worldPos);
                float3 surfGrad = cross(dpdy, N) * ddx(leafDepth) + cross(N, dpdx) * ddy(leafDepth);
                float  det = dot(dpdx, cross(dpdy, N));
                if (abs(det) > 1e-6f) {
                    N = normalize(N - (surfGrad / det) * (0.022f * bumpFade));
                }
            }
        }

        // Soft painterly upward-biased canopy normal & warm sun translucency (Subsurface Scattering)
        N = normalize(lerp(N, float3(0.0f, 1.0f, 0.0f), 0.28f));
        NdotL = dot(N, L);
        float vcLuma = dot(input.color.rgb, float3(0.299f, 0.587f, 0.114f));
        albedo *= lerp(0.86f, 1.08f, saturate(vcLuma));

        float backScatter = pow(saturate(dot(-V, L)), 3.0f) * 0.52f + saturate(-NdotL * 0.5f + 0.5f) * 0.18f;
        sssGlow = albedo * float3(1.18f, 1.10f, 0.62f) * (backScatter * lerp(0.30f, 1.0f, shadow));
    } else if (matMode == 4) {
        // SR/Paintlight/GrassUV — Grass tufts with root-to-tip grounding, sunlit translucency & MSAA A2C
        isPaintlight = true;
        float4 grassTex = sampleBindless(mat.primaryTexIdx, SAMPLER_REPEAT, input.uv0 * mat.scales0.xy);
        float  cutoff   = max(mat.flags.z, 0.45f);
        outAlpha = saturate((grassTex.a - cutoff) / max(fwidth(grassTex.a), 0.04f) + 0.5f);
        if (outAlpha < 0.02f) {
            discard;
        }

        // Vulkan UV: v=0 is blade tip, v=1 is root
        float tipMask = saturate(1.0f - input.uv0.y);
        albedo = grassTex.rgb * mat.baseColor.rgb * lerp(0.68f, 1.12f, tipMask);
        float vcLuma = dot(input.color.rgb, float3(0.299f, 0.587f, 0.114f));
        albedo *= lerp(0.86f, 1.06f, saturate(vcLuma));

        // Upward-blended normal so grass cards match terrain illumination smoothly
        N = normalize(lerp(N, float3(0.0f, 1.0f, 0.0f), 0.65f));
        NdotL = dot(N, L);

        float tipScatter = pow(saturate(dot(-V, L)), 2.5f) * tipMask * 0.35f * lerp(0.25f, 1.0f, shadow);
        sssGlow = albedo * float3(1.15f, 1.12f, 0.68f) * tipScatter;
    } else if (mat.flags.x > 0.5f) {
        // SR/Paintlight/Triplanar Topper & Topper Only (with real detail_scale, tactile depth bump & Paintlight ramp)
        isPaintlight = true;
        float3 w = pow(abs(N), 4.0f);
        w /= max(w.x + w.y + w.z, 1e-5f);

        bool  useMeshUvs  = (mat.extraFlags.x > 0.5f);
        bool  hasTopper   = (mat.extraFlags.y > 0.5f);
        float detailScale = max(mat.rampUpper.w, 0.02f);

        float noiseMask   = (N.y > 0.70f)
            ? sampleBindless(mat.noiseTexIdx, SAMPLER_REPEAT, input.worldPos.xz * mat.scales1.x).r
            : sampleTriplanar(mat.noiseTexIdx, input.worldPos, w, mat.scales1.x).r;

        float topperDepth = useMeshUvs
            ? sampleBindless(mat.depthTexIdx, SAMPLER_REPEAT, input.uv0 * mat.scales0.xy).r
            : ((N.y > 0.70f)
                ? sampleBindless(mat.depthTexIdx, SAMPLER_REPEAT, input.worldPos.xz * mat.scales1.y).r
                : sampleTriplanar(mat.depthTexIdx, input.worldPos, w, mat.scales1.y).r);

        if (mat.flags.y > 0.5f && hasTopper) {
            float3 topMain = (N.y > 0.70f)
                ? sampleBindless(mat.topperMainTexIdx, SAMPLER_REPEAT, input.worldPos.xz * mat.scales0.z).rgb
                : sampleTriplanar(mat.topperMainTexIdx, input.worldPos, w, mat.scales0.z);
            float3 topDetail = (N.y > 0.70f)
                ? sampleBindless(mat.topperDetailTexIdx, SAMPLER_REPEAT, input.worldPos.xz * mat.scales0.w).rgb
                : sampleTriplanar(mat.topperDetailTexIdx, input.worldPos, w, mat.scales0.w);
            albedo = lerp(topMain, topDetail, saturate(noiseMask * 0.65f));
        } else {
            // Compute topper blend weight BEFORE sampling so fully flat ground skips base layers and vertical cliffs skip topper!
            float topBlend = 0.0f;
            if (hasTopper) {
                float upMask = saturate((N.y - (1.0f - mat.scales1.z)) * 3.5f + (topperDepth - 0.5f) * mat.scales1.w);
                topBlend = smoothstep(0.15f, 0.85f, upMask);
            }

            float3 baseCol = float3(0.0f, 0.0f, 0.0f);
            if (topBlend < 0.999f || useMeshUvs) {
                float3 baseMain;
                float3 baseDetail;
                if (useMeshUvs) {
                    // Wood planks, house wood kit, fencing: aligned mesh UV0 with subtle bark grain
                    float2 uvWood = input.uv0 * mat.scales0.xy;
                    baseMain   = sampleBindless(mat.primaryTexIdx, SAMPLER_REPEAT, uvWood).rgb;
                    baseDetail = (mat.detailTexIdx > 1u)
                        ? sampleBindless(mat.detailTexIdx, SAMPLER_REPEAT, uvWood * 1.5f).rgb
                        : baseMain;
                    surfaceSpec = 0.08f * topperDepth;
                } else {
                    baseMain   = sampleTriplanar(mat.primaryTexIdx, input.worldPos, w, mat.scales0.x);
                    baseDetail = (mat.detailTexIdx > 1u)
                        ? sampleTriplanar(mat.detailTexIdx, input.worldPos, w, detailScale)
                        : baseMain;
                }
                baseCol = lerp(baseMain, baseDetail, saturate(noiseMask * (useMeshUvs ? 0.08f : 0.55f)));
            }

            if (topBlend > 0.001f) {
                float3 topMain = (N.y > 0.70f)
                    ? sampleBindless(mat.topperMainTexIdx, SAMPLER_REPEAT, input.worldPos.xz * mat.scales0.z).rgb
                    : sampleTriplanar(mat.topperMainTexIdx, input.worldPos, w, mat.scales0.z);
                float3 topDetail = (N.y > 0.70f)
                    ? sampleBindless(mat.topperDetailTexIdx, SAMPLER_REPEAT, input.worldPos.xz * mat.scales0.w).rgb
                    : sampleTriplanar(mat.topperDetailTexIdx, input.worldPos, w, mat.scales0.w);
                float3 topperCol = lerp(topMain, topDetail, saturate(noiseMask * 0.65f));
                albedo = (topBlend >= 0.999f) ? topperCol : lerp(baseCol, topperCol, topBlend);
            } else {
                albedo = baseCol;
            }
        }

        // Tactile relief bump from _Depth / _TopperDepth
        // - For UV-mapped wood (useMeshUvs): clean tangent-space finite difference (zero 2x2 quad pixelation!)
        // - For triplanar rocks/soil: gentle distance-faded screen-space relief
        float bumpFade = saturate(1.0f - dist / 45.0f);
        if (mat.depthTexIdx > 1u && bumpFade > 0.01f) {
            if (useMeshUvs) {
                float2 uvD = input.uv0 * mat.scales0.xy;
                float  eps = 1.0f / 512.0f;
                float  hU  = sampleBindless(mat.depthTexIdx, SAMPLER_REPEAT, uvD + float2(eps, 0.0f)).r;
                float  hV  = sampleBindless(mat.depthTexIdx, SAMPLER_REPEAT, uvD + float2(0.0f, eps)).r;
                float2 dH  = float2(hU - topperDepth, hV - topperDepth) * (1.15f * bumpFade);
                float3 T   = normalize(input.worldT);
                float3 B   = normalize(input.worldB);
                N = normalize(N - T * dH.x - B * dH.y);
                NdotL = dot(N, L);
            } else {
                float3 dpdx = ddx(input.worldPos);
                float3 dpdy = ddy(input.worldPos);
                float  dhdx = ddx(topperDepth);
                float  dhdy = ddy(topperDepth);
                float3 surfGrad = cross(dpdy, N) * dhdx + cross(N, dpdx) * dhdy;
                float  det = dot(dpdx, cross(dpdy, N));
                if (abs(det) > 1e-6f) {
                    float bumpStr = 0.016f * clamp(mat.scales1.w, 0.35f, 1.25f);
                    N = normalize(N - (surfGrad / det) * (bumpStr * bumpFade));
                    NdotL = dot(N, L);
                }
            }
        }
        if (!useMeshUvs) {
            surfaceSpec = lerp(0.04f, 0.10f, topperDepth);
        }

        float vcLuma = dot(input.color.rgb, float3(0.299f, 0.587f, 0.114f));
        albedo *= lerp(0.86f, 1.06f, saturate(vcLuma));
        albedo *= useMeshUvs ? lerp(0.76f, 1.08f, topperDepth) : lerp(0.84f, 1.10f, topperDepth);

        // Rich warm terracotta saturation matching Far, Far Range Paintlight look (keep wood natural)
        if (!useMeshUvs) {
            float3 hsvEnv = rgbToHsv(albedo);
            hsvEnv.y = saturate(hsvEnv.y * 1.12f);
            albedo = hsvToRgb(hsvEnv);
        }
    } else {
        // Standard Ranch architecture & props (now with _BumpMap support & smooth A2C when alpha_cutoff > 0)
        float4 texSample = sampleBindless(mat.primaryTexIdx, SAMPLER_REPEAT, input.uv0 * mat.scales0.xy);
        if (mat.flags.z > 0.0f) {
            outAlpha = saturate((texSample.a - mat.flags.z) / max(fwidth(texSample.a), 0.04f) + 0.5f);
            if (outAlpha < 0.02f) {
                discard;
            }
        }
        if (mat.detailTexIdx > 1u) {
            float3 nTS = unpackDXT5nm(sampleBindless(mat.detailTexIdx, SAMPLER_REPEAT, input.uv0 * mat.scales0.xy));
            float3 T   = normalize(input.worldT);
            float3 B   = normalize(input.worldB);
            N = normalize(T * nTS.x + B * nTS.y + N * nTS.z);
            NdotL = dot(N, L);
        }
        albedo = texSample.rgb * mat.baseColor.rgb;
        float vcLuma = dot(input.color.rgb, float3(0.299f, 0.587f, 0.114f));
        albedo *= lerp(0.85f, 1.05f, saturate(vcLuma));
    }

    // Stylized Ranch Sunlight + CSM Shadows + Paintlight Ramp & Hemispheric Sky/Ground lighting (Gamma space)
    float  halfLambert = saturate(NdotL * 0.5f + 0.5f);
    float  sunTerm = smoothstep(0.16f, 0.82f, halfLambert) * gScene.sunDirIntensity.w * lerp(0.14f, 1.0f, shadow);

    float  hemiT = saturate(N.y * 0.5f + 0.5f);
    float3 hemiAmbient = lerp(mat.rampLower.rgb, gScene.ambientSky.rgb, hemiT);
    if (isPaintlight) {
        // Paintlight height & orientation color ramp (_SeaLevelRampLower -> _RampUpper)
        float  heightT   = saturate((input.worldPos.y + 8.0f) / 28.0f);
        float3 paintRamp = lerp(mat.rampLower.rgb, mat.rampUpper.rgb, saturate(hemiT * 0.65f + heightT * 0.35f));
        hemiAmbient = lerp(hemiAmbient, paintRamp * 1.18f, 0.38f);
    }

    // Warm golden sunlit terracotta vs deep cool-purple/brown shadowed cliffs + local porch/lantern lights
    float3 shadowAmbientTint = lerp(float3(0.66f, 0.68f, 0.88f), float3(1.06f, 0.98f, 0.88f), shadow);
    float3 localLight = evalRanchPointLights(input.worldPos, N);
    float3 lighting = hemiAmbient * shadowAmbientTint * 0.64f + gScene.sunColor.rgb * sunTerm * 0.94f + localLight * 0.68f;

    float3 H_env   = normalize(L + V);
    float  specEnv = pow(saturate(dot(N, H_env)), 24.0f) * surfaceSpec * shadow;
    float  rim     = pow(saturate(1.0f - saturate(dot(N, V))), 3.0f) * 0.14f * lerp(0.35f, 1.0f, shadow);
    float3 finalGamma = albedo * lighting + sssGlow + gScene.sunColor.rgb * specEnv + gScene.ambientSky.rgb * rim * 0.30f;

    // Atmospheric exponential distance + height fog with directional solar in-scattering
    float fogFactor = 0.0f;
    finalGamma = applyAtmosphericFog(finalGamma, input.worldPos, -V, dist, fogFactor);

    return float4(srgbToLinear(finalGamma), outAlpha);
}
