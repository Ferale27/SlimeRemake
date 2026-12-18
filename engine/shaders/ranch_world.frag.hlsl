#include "common.hlsli"
#include "shadow_common.hlsli"

struct RanchMatData {
    float4 baseColor;
    float4 rampUpper;    // .w = detailScale.x
    float4 rampLower;    // .w = detailScale.y
    float4 scales0;      // primaryX, primaryY, topperMain (or paintScale), topperDetail (or nrmScale)
    float4 scales1;      // noise, depth, topperCoverage (or rimStrength), depthStrength
    float4 flags;        // isTriplanar, isTopperOnly, alphaCutoff, matMode
    float4 extraFlags;   // PL: useMeshUVs, hasTopper, topOrBottom, gloss
                         // Recolor: nrmTriplanar, nrmUV1, aoUV1, overrideUV1
                         // Window: furnSpread, nrmScale, 0, 0
                         // Glass/Special: subtype, 0, 0, 0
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

// Unified triplanar helpers (DXBC Paintlight abs(N)^2 with 2D scale, and DXBC Recolor nested-lerp weights)
float3 paintlightTriplanarWeights(float3 absN) {
    float3 w = absN * absN;
    return w / max(w.x + w.y + w.z, 1e-5f);
}

float3 samplePaintlightTriplanar2D(uint texIdx, float3 wp, float3 w, float2 scale) {
    float3 acc = float3(0.0f, 0.0f, 0.0f);
    if (w.x > 0.02f) acc += sampleBindless(texIdx, SAMPLER_REPEAT, float2(wp.z, wp.y) * scale).rgb * w.x;
    if (w.y > 0.02f) acc += sampleBindless(texIdx, SAMPLER_REPEAT, wp.xz * scale).rgb * w.y;
    if (w.z > 0.02f) acc += sampleBindless(texIdx, SAMPLER_REPEAT, float2(wp.x, wp.y) * scale).rgb * w.z;
    return acc;
}

float3 unityTriplanarWeights(float3 absN) {
    float wXY = (1.0f - absN.x) * (1.0f - absN.y) * (1.0f - absN.z) + absN.z;
    float wYZ = absN.x * (1.0f - absN.y) * (1.0f - absN.z);
    float wZX = absN.y * (1.0f - absN.z);
    return float3(wXY, wYZ, wZX);
}

float3 sampleUnityTriplanarRGB(uint texIdx, float2 uvXY, float2 uvYZ, float2 uvZX, float3 w) {
    float3 acc = float3(0.0f, 0.0f, 0.0f);
    if (w.x > 0.02f) acc += sampleBindless(texIdx, SAMPLER_REPEAT, uvXY).rgb * w.x;
    if (w.y > 0.02f) acc += sampleBindless(texIdx, SAMPLER_REPEAT, uvYZ).rgb * w.y;
    if (w.z > 0.02f) acc += sampleBindless(texIdx, SAMPLER_REPEAT, uvZX).rgb * w.z;
    return acc;
}

float3 unpackDXT5nm(float4 s) {
    float2 xy = float2(s.r * s.a, s.g) * 2.0f - 1.0f;
    float  z  = sqrt(saturate(1.0f - dot(xy, xy)));
    return float3(xy, z);
}

float3 sampleUnityTriplanarDXT5nm(uint texIdx, float2 uvXY, float2 uvYZ, float2 uvZX, float3 w) {
    float3 acc = float3(0.0f, 0.0f, 0.0f);
    if (w.x > 0.02f) acc += unpackDXT5nm(sampleBindless(texIdx, SAMPLER_REPEAT, uvXY)) * w.x;
    if (w.y > 0.02f) acc += unpackDXT5nm(sampleBindless(texIdx, SAMPLER_REPEAT, uvYZ)) * w.y;
    if (w.z > 0.02f) acc += unpackDXT5nm(sampleBindless(texIdx, SAMPLER_REPEAT, uvZX)) * w.z;
    return acc;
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

float2 toVkUv(float2 uvUnity) {
    return float2(uvUnity.x, 1.0f - uvUnity.y);
}

float2 evalMatcapUv(float3 N, float3 V) {
    float3 camRight = normalize(cross(float3(0.0f, 1.0f, 0.0f), V));
    float3 camUp    = cross(V, camRight);
    return float2(dot(N, camRight), -dot(N, camUp)) * 0.48f + 0.5f;
}

float4 PSMain(RanchWorldVSOut input) : SV_Target0 {
    RanchMatData mat = gRanchMats[input.matIdx];

    float3 N      = normalize(input.worldNrm);
    float3 camVec = gScene.cameraPosTime.xyz - input.worldPos;
    float  dist   = length(camVec);
    float3 V      = camVec / max(dist, 1e-5f);
    float3 L      = normalize(gScene.sunDirIntensity.xyz);
    int    matMode = (int)(mat.flags.w + 0.5f);

#ifdef RANCH_CUTOUT
    // Cutout pass (GrassUV / AlphaTest): execute clip() BEFORE sampleCsmShadow() to save shadow PCF work!
    float4 cutTex = sampleBindless(mat.primaryTexIdx, SAMPLER_REPEAT, input.uv0 * mat.scales0.xy);
    float  cutoff = max(mat.flags.z, 0.45f);
    float  cutAlpha = saturate((cutTex.a - cutoff) / max(fwidth(cutTex.a), 0.04f) + 0.5f);
    clip(cutAlpha - 0.02f);

    float shadow = sampleCsmShadow(input.worldPos, N, dist);

    float3 albedo;
    float3 sssGlow = float3(0.0f, 0.0f, 0.0f);
    if (matMode == 4) {
        // SR/Paintlight/GrassUV — root-to-tip grounding, upward-blended normal & warm tip translucency
        float tipMask = saturate(1.0f - input.uv0.y);
        albedo = cutTex.rgb * mat.baseColor.rgb * lerp(0.68f, 1.12f, tipMask);
        float vcLuma = dot(input.color.rgb, float3(0.299f, 0.587f, 0.114f));
        albedo *= lerp(0.86f, 1.06f, saturate(vcLuma));

        N = normalize(lerp(N, float3(0.0f, 1.0f, 0.0f), 0.65f));
        float NdotL = dot(N, L);
        float tipScatter = pow(saturate(dot(-V, L)), 2.5f) * tipMask * 0.35f * lerp(0.25f, 1.0f, shadow);
        sssGlow = albedo * float3(1.15f, 1.12f, 0.68f) * tipScatter;

        float  halfLambert = saturate(NdotL * 0.5f + 0.5f);
        float  sunTerm = smoothstep(0.16f, 0.82f, halfLambert) * gScene.sunDirIntensity.w * lerp(0.30f, 1.0f, shadow);
        float  hemiT = saturate(N.y * 0.5f + 0.5f);
        float3 hemiAmbient = lerp(mat.rampLower.rgb, gScene.ambientSky.rgb, hemiT);
        float  heightT = saturate((input.worldPos.y + 8.0f) / 28.0f);
        float3 paintRamp = lerp(mat.rampLower.rgb, mat.rampUpper.rgb, saturate(hemiT * 0.65f + heightT * 0.35f));
        hemiAmbient = lerp(hemiAmbient, paintRamp * 1.18f, 0.38f);

        float3 shadowAmbientTint = lerp(float3(0.90f, 0.82f, 0.82f), float3(1.06f, 0.99f, 0.90f), shadow);
        float3 localLight = evalRanchPointLights(input.worldPos, N);
        float3 lighting = hemiAmbient * shadowAmbientTint * 0.74f + gScene.sunColor.rgb * sunTerm * 0.90f + localLight * 0.68f;
        float3 finalGamma = albedo * lighting + sssGlow;

        float fogFactor = 0.0f;
        finalGamma = applyAtmosphericFog(finalGamma, input.worldPos, -V, dist, fogFactor);
        return float4(srgbToLinear(finalGamma), cutAlpha);
    } else {
        float NdotL = dot(N, L);
        albedo = cutTex.rgb * mat.baseColor.rgb;
        float halfLambert = saturate(NdotL * 0.5f + 0.5f);
        float sunTerm = smoothstep(0.16f, 0.82f, halfLambert) * gScene.sunDirIntensity.w * lerp(0.30f, 1.0f, shadow);
        float3 hemiAmbient = lerp(mat.rampLower.rgb, gScene.ambientSky.rgb, saturate(N.y * 0.5f + 0.5f));
        float3 shadowAmbientTint = lerp(float3(0.90f, 0.82f, 0.82f), float3(1.06f, 0.99f, 0.90f), shadow);
        float3 lighting = hemiAmbient * shadowAmbientTint * 0.74f + gScene.sunColor.rgb * sunTerm * 0.90f + evalRanchPointLights(input.worldPos, N) * 0.68f;
        float3 finalGamma = albedo * lighting;
        float fogFactor = 0.0f;
        finalGamma = applyAtmosphericFog(finalGamma, input.worldPos, -V, dist, fogFactor);
        return float4(srgbToLinear(finalGamma), cutAlpha);
    }
#else
    // Opaque & Glass pass: ZERO clip()/discard -> enables full hardware Early-Z / Hi-Z on all opaque draws!
    float NdotL  = dot(N, L);
    float shadow = sampleCsmShadow(input.worldPos, N, dist);

    // -------------------------------------------------------------------------
    // matMode == 5: Translucent Ranch Glass (glassScreens, Vac Glass, Lab_Fab_Glass)
    // -------------------------------------------------------------------------
    if (matMode == 5) {
        bool   isVacGlass = (mat.extraFlags.x > 0.5f);
        float3 T = normalize(input.worldT);
        float3 B = normalize(input.worldB);

        if (isVacGlass) {
            if (mat.detailTexIdx > 1u) {
                float3 nTS = unpackDXT5nm(sampleBindless(mat.detailTexIdx, SAMPLER_REPEAT, input.uv0 * mat.scales0.xy));
                N = normalize(T * nTS.x + B * nTS.y + N * nTS.z);
            }
            float  NdotV   = saturate(dot(N, V));
            float  fresnel = pow(1.0f - NdotV, 2.2f);
            float2 mcUv    = evalMatcapUv(N, V);
            float3 matcap  = (mat.topperMainTexIdx > 1u)
                ? sampleBindless(mat.topperMainTexIdx, SAMPLER_CLAMP, mcUv).rgb
                : float3(0.55f, 0.78f, 0.85f);
            float3 detail  = (mat.primaryTexIdx > 1u)
                ? sampleBindless(mat.primaryTexIdx, SAMPLER_REPEAT, input.uv0 * mat.scales0.xy).rgb
                : float3(1.0f, 1.0f, 1.0f);
            float3 H       = normalize(L + V);
            float  spec    = pow(saturate(dot(N, H)), 64.0f) * 0.85f * shadow;
            float3 col     = lerp(matcap * detail, float3(0.75f, 0.94f, 0.98f), fresnel * 0.55f);
            float  fogF    = 0.0f;
            col = applyAtmosphericFog(col, input.worldPos, -V, dist, fogF);
            float3 hdr = srgbToLinear(col) + gScene.sunColor.rgb * (spec * (1.0f - fogF));
            float  alpha = saturate(0.22f + fresnel * 0.55f);
            return float4(hdr, alpha);
        } else {
            // Standard _ALPHABLEND_ON glassScreens (Upgrade terminal / RanchMarket / Exchange screens)
            float4 gTex   = sampleBindless(mat.primaryTexIdx, SAMPLER_REPEAT, input.uv0 * mat.scales0.xy);
            float3 gEmis  = (mat.detailTexIdx > 1u)
                ? sampleBindless(mat.detailTexIdx, SAMPLER_REPEAT, input.uv0 * mat.scales0.xy).rgb
                : float3(0.28f, 0.78f, 0.88f);
            float  NdotV   = saturate(dot(N, V));
            float  fresnel = pow(1.0f - NdotV, 2.2f);
            float  scan    = 0.88f + 0.12f * sin(input.uv0.y * 90.0f - gScene.cameraPosTime.w * 3.0f);
            float3 holoCol = float3(0.24f, 0.86f, 0.76f) * scan;
            float3 col     = lerp(gEmis * 0.85f, gTex.rgb * mat.baseColor.rgb, 0.30f) + holoCol * 0.42f + float3(0.32f, 0.68f, 0.76f) * fresnel;
            float  fogF    = 0.0f;
            col = applyAtmosphericFog(col, input.worldPos, -V, dist, fogF);
            float  alpha = saturate(gTex.a * mat.baseColor.a * 0.62f + fresnel * 0.28f);
            return float4(srgbToLinear(col) + float3(0.18f, 0.65f, 0.58f) * (scan * (1.0f - fogF)), alpha);
        }
    }

    // -------------------------------------------------------------------------
    // matMode == 2: SR/RanchWindow — Exact DXBC 3-layer Furniture Parallax + _ST + Glass Normal
    // -------------------------------------------------------------------------
    if (matMode == 2) {
        float3 T = normalize(input.worldT);
        float3 B = normalize(input.worldB);

        // Work in Unity Y-up UV space so _ST offsets AND tangent-space B (+v_unity) match DXBC 1:1
        float2 uv_u      = float2(input.uv0.x, 1.0f - input.uv0.y);
        float2 intScale  = mat.recolorDark[0].xy;
        float2 intOff    = mat.recolorDark[0].zw;
        float2 furnScale = mat.recolorDark[1].xy;
        float2 furnOff   = mat.recolorDark[1].zw;
        float  spread    = max(mat.extraFlags.x, 0.05f);
        float  nrmScale  = max(mat.extraFlags.y, 0.1f);

        float2 viewTB = float2(dot(T, V), dot(B, V));

        float2 depthUv_u = uv_u * intScale + intOff;
        float  depthMask = (mat.depthTexIdx > 1u)
            ? sampleBindless(mat.depthTexIdx, SAMPLER_CLAMP, toVkUv(depthUv_u)).r
            : 0.65f;

        // Back wall interior with depth-driven tangent parallax (DXBC lines 54-58)
        float2 roomUv_u = (uv_u - depthMask * viewTB) * intScale + intOff;
        float3 combinedInterior = (mat.primaryTexIdx > 1u)
            ? sampleBindless(mat.primaryTexIdx, SAMPLER_CLAMP, toVkUv(roomUv_u)).rgb
            : float3(0.40f, 0.45f, 0.47f);

        // Exact DXBC 3-layer back-to-front furniture parallax (-0.375, -0.25, -0.125 * _FurnitureSpread)
        if (mat.topperDetailTexIdx > 1u) {
            float2 uvF0 = (uv_u - (0.375f * spread) * viewTB) * furnScale + furnOff;
            float2 uvF1 = (uv_u - (0.250f * spread) * viewTB) * furnScale + furnOff;
            float2 uvF2 = (uv_u - (0.125f * spread) * viewTB) * furnScale + furnOff;

            float4 f0 = sampleBindless(mat.topperDetailTexIdx, SAMPLER_CLAMP, toVkUv(uvF0));
            float4 f1 = sampleBindless(mat.topperDetailTexIdx, SAMPLER_CLAMP, toVkUv(uvF1));
            float4 f2 = sampleBindless(mat.topperDetailTexIdx, SAMPLER_CLAMP, toVkUv(uvF2));

            combinedInterior = lerp(combinedInterior, f0.rgb * 0.50f, f0.a);
            combinedInterior = lerp(combinedInterior, f1.rgb * 0.75f, f1.a);
            combinedInterior = lerp(combinedInterior, f2.rgb,         f2.a);
        }

        // Curved interior edge shadow (_InteriorShadow, DXBC lines 73-76)
        if (mat.detailTexIdx > 1u) {
            float4 edges = sampleBindless(mat.detailTexIdx, SAMPLER_CLAMP, toVkUv(depthUv_u));
            combinedInterior = lerp(combinedInterior, edges.rgb * 1.5f, edges.a);
        }

        // Subtle glass micro-normal (_Normal = nrm_bits, DXBC lines 80-93)
        if (mat.aoTexIdx > 1u) {
            float3 nTS = unpackDXT5nm(sampleBindless(mat.aoTexIdx, SAMPLER_REPEAT, input.uv0 * nrmScale));
            N = normalize(T * nTS.x + B * nTS.y + N * nTS.z);
        }

        float  NdotV   = saturate(dot(N, V));
        float  fresnel = pow(1.0f - NdotV, 2.2f);
        float3 R       = reflect(-V, N);
        float2 mcUv    = evalMatcapUv(N, V);
        float3 matcap  = (mat.topperMainTexIdx > 1u)
            ? sampleBindless(mat.topperMainTexIdx, SAMPLER_CLAMP, mcUv).rgb
            : float3(0.08f, 0.12f, 0.14f);

        // Steam RanchWindow: deep dark interior tinted glass + crisp bright sky-horizon reflection band + matcap sheen
        float3 baseGlass   = mat.baseColor.rgb * lerp(0.45f, 1.35f, combinedInterior);
        float3 horizonDark = float3(0.04f, 0.10f, 0.13f);
        float3 skyBand     = lerp(float3(0.28f, 0.64f, 0.62f), float3(0.92f, 0.96f, 0.80f), smoothstep(-0.05f, 0.42f, R.y));
        float3 skyRefl     = lerp(horizonDark, skyBand, smoothstep(-0.18f, 0.25f, R.y));
        float  reflWeight  = saturate(0.28f + fresnel * 0.56f + matcap.r * 1.35f);
        float3 H           = normalize(L + V);
        float  spec        = pow(saturate(dot(N, H)), 64.0f) * 1.15f * shadow;
        float3 glassCol    = lerp(baseGlass, skyRefl + matcap * 1.45f, reflWeight);
        float  fogFactor   = 0.0f;
        glassCol = applyAtmosphericFog(glassCol, input.worldPos, -V, dist, fogFactor);
        float3 glassLin    = srgbToLinear(glassCol) + gScene.sunColor.rgb * (1.35f * spec * (1.0f - fogFactor));
        return float4(glassLin, 1.0f);
    }

    // -------------------------------------------------------------------------
    // matMode == 1: LITERAL 1:1 DXBC PORT of SR/Actor/Recolor x8
    // -------------------------------------------------------------------------
    if (matMode == 1) {
        float3 Ngeom = N;
        float3 absN  = abs(Ngeom);
        float3 wTri  = unityTriplanarWeights(absN);
        float3 wp    = input.worldPos;

        // 1. Exact DXBC 3-frequency Triplanar _PaintStrokes Overlay (lines 635-701)
        float3 paintOverlay = float3(0.5f, 0.5f, 0.5f);
        if (mat.topperMainTexIdx > 1u) {
            float  ps   = max(mat.scales0.z, 0.05f);
            float2 uvZX = wp.zx * ps;
            float2 uvXY = wp.xy * ps;
            float2 uvYZ = wp.yz * ps;

            float  pR   = sampleUnityTriplanarRGB(mat.topperMainTexIdx, uvXY, uvYZ, uvZX, wTri).r;
            float  pG   = sampleUnityTriplanarRGB(mat.topperMainTexIdx, uvXY * 0.9f, uvYZ * 0.9f, uvZX * 0.9f, wTri).g;
            float  pB   = sampleUnityTriplanarRGB(mat.topperMainTexIdx, uvXY * 1.1f, uvYZ * 1.1f, uvZX * 1.1f, wTri).g;
            float3 pLow = sampleUnityTriplanarRGB(mat.topperMainTexIdx, uvXY * 0.55f, uvYZ * 0.45f, uvZX * 0.65f, wTri);
            paintOverlay = blendOverlay3(float3(pR, pG, pB), pLow);
        }
        float2 r1_paint   = float2(paintOverlay.x * 0.30f + 0.35f, paintOverlay.z * 0.20f + 0.40f);
        float3 paintDelta = paintOverlay - 0.5f;

        // 2. Exact DXBC DXT5nm _Normal: respects _NRMTriplanar (0 = UV0/UV1 at 1.0x; 1 = Triplanar)
        if (mat.detailTexIdx > 1u) {
            bool   nrmTriplanar = (mat.extraFlags.x > 0.5f);
            float  ns           = max(mat.scales0.w, 0.1f);
            float3 nTS;
            if (nrmTriplanar) {
                nTS = sampleUnityTriplanarDXT5nm(mat.detailTexIdx, wp.xy * ns, wp.yz * ns, wp.zx * ns, wTri);
                nTS.xy *= 1.35f;
                nTS = normalize(nTS);
            } else {
                float2 nrmUv = (mat.extraFlags.y > 0.5f) ? input.uv1 : input.uv0;
                nTS = unpackDXT5nm(sampleBindless(mat.detailTexIdx, SAMPLER_REPEAT, nrmUv * ns));
            }
            float3 T = normalize(input.worldT);
            float3 B = normalize(input.worldB);
            N = normalize(T * nTS.x + B * nTS.y + Ngeom * nTS.z);
            NdotL = dot(N, L);
        }

        // 3. _AmbientOcclusion (UV1 when _AOUV1 == 1, lines 618-620)
        float2 aoUv     = (mat.extraFlags.z > 0.5f) ? input.uv1 : input.uv0;
        float4 aoSample = sampleBindless(mat.aoTexIdx, SAMPLER_REPEAT, aoUv);
        float  ao       = aoSample.r;
        float  invAoA   = 1.0f - aoSample.a;

        // 4. Exact 8-Region _ColorMask evaluation (lines 753-802)
        float4 mask = sampleBindless(mat.primaryTexIdx, SAMPLER_REPEAT, input.uv0);
        float3 m    = saturate(mask.rgb * 1.499250f - 0.499250f);
        float  wRGB = m.x * m.y * m.z;
        float  wRB  = m.x * m.z - wRGB;
        float  wRG  = m.x * m.y - wRGB;
        float  wGB  = m.y * m.z - wRGB;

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
        float glowMask = 1.0f - mask.a;

        // 5. Exact DXBC Fresnel + Paint Overlay + Dynamic Day/Night Directional Light + Specular
        float NdotV       = saturate(dot(N, V));
        float oneMinusNV  = 1.0f - NdotV;
        float fresnelExp  = c0_a * 2.5f + 1.5f;
        float fPow        = pow(max(oneMinusNV, 1e-5f), fresnelExp);
        float fresnelTerm = min(fPow * fPow, 1.0f);

        float rimPaint = blendOverlay1(r1_paint.x, fresnelTerm);
        rimPaint *= (abs(N.x) + saturate(N.y) + abs(N.z));
        rimPaint *= (gloss + 1.0f);

        float3 H         = normalize(V + L);
        float  NdotH     = max(dot(N, H), 0.0f);
        float  specExp   = exp(gloss * 8.0f - 1.0f);
        float  specBroad = pow(max(NdotH, 1e-5f), specExp) * saturate((gloss * 0.75f + 0.25f) * (2.0f * gloss));
        specBroad        = saturate(specBroad * (gloss * 3.0f));

        // Dynamic day/night _LightColor0 scaled into Unity's true [0.1..0.4] range (midday ~= (0.35, 0.29, 0.20))
        float3 lightCol  = gScene.sunColor.rgb * (gScene.sunDirIntensity.w * 0.36f);
        float  lightLuma = dot(lightCol, float3(0.30f, 0.59f, 0.11f));
        float3 specTight = pow(max(NdotH, 1e-5f), 64.0f) * gloss * lightCol * shadow;

        float  NdotL_pos = max(NdotL, 0.0f) * shadow;
        float  diffRamp  = saturate(NdotL_pos * 1.666667f - 0.333333f);
        float  celStep   = clamp(NdotL_pos * 20.0f - 3.0f, 0.0f, 0.80f);
        float  litAccum  = NdotL_pos * specBroad + (celStep + diffRamp);
        float  r1x_raw   = ao * (rimPaint + litAccum);
        float  r1x_luma  = r1x_raw * lightLuma;
        float  r1x       = saturate(lerp(r1x_luma, ao, c0_a));

        float  r3w_raw   = lerp(r1x, ao * 0.5f + specBroad, c0_a);
        float  r3w_c     = max(r3w_raw, 1e-5f);
        float  band1     = saturate(r3w_raw * 5.0f) * saturate(1.111111f - r3w_raw * 1.111111f);
        float  band2     = saturate(r3w_raw * 2.666667f) * saturate(1.20f - r3w_raw * 2.181818f);
        float  s1        = saturate(band2 * (gloss * 3.0f));
        float  s2        = min(pow(max(band1 * (gloss * 0.75f), 1e-5f), gloss + 2.0f), 1.0f);
        float  r3w_pow   = min(pow(r3w_c, gloss * 2.0f + 1.0f), 1.0f);
        float  rampT     = min(s2 + max(r3w_pow - s1, 0.0f), 1.0f);
        float  tMid      = min(rampT * 1.499250f, 1.0f);
        float  tLow      = min(rampT * 3.003003f, 1.0f);

        float3 col = lerp(c0.rgb, c1.rgb, r1x);
        float  ovAlpha = 0.0f;
        if (mat.overrideTexIdx > 1u) {
            float2 ovUv = (mat.extraFlags.w > 0.5f) ? input.uv1 : input.uv0;
            float4 ov   = sampleBindless(mat.overrideTexIdx, SAMPLER_REPEAT, ovUv);
            col = lerp(col, ov.rgb, ov.a);
            ovAlpha = ov.a;
        }

        // 6. Exact DXBC 3-Stage Painterly HSV Ramp (lines 873-968)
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

        // 7. Exact DXBC Emissive Glow (1 - mask.a + _GlowRamp)
        if (glowMask > 0.01f) {
            float3 glowCol = (mat.topperDetailTexIdx > 1u)
                ? sampleBindless(mat.topperDetailTexIdx, SAMPLER_CLAMP, float2(saturate(ao * 0.9f), 0.5f)).rgb
                : float3(1.0f, 0.98f, 0.90f);
            col = lerp(col, glowCol * 3.0f, glowMask);
        }

        // 8. Exact DXBC Ambient Sky Rim + Final Self-Lit / Lit Split
        float3 twoAmbient = gScene.ambientSky.rgb * 0.86f;
        float  ambLuma    = dot(twoAmbient, float3(0.30f, 0.59f, 0.11f));
        float3 rimTint    = twoAmbient + (ambLuma - twoAmbient) * 0.50f;
        float  rimStr     = clamp(mat.scales1.z, 0.25f, 1.0f);
        float  skyRimAmt  = fresnelTerm * ao * (0.24f * rimStr) * saturate(N.y * 0.5f + 0.65f);
        float3 rimCol     = rimTint * skyRimAmt;

        float  selfLitW   = saturate(glowMask + c0_a);
        float3 r2_base    = lerp(col * 0.10f * twoAmbient, col, selfLitW) + rimCol;

        float3 hsvFinal   = rgbToHsv(col);
        float  hPert      = hsvFinal.x + paintDelta.x * 0.040f;
        float  sPert      = saturate(hsvFinal.y + paintDelta.y * 0.065f);
        float  vPert      = saturate(hsvFinal.z + paintDelta.z * 0.095f);
        float3 colPainted = vPert * lerp(1.0f, hueToRgb(hPert), sPert);
        float3 r0_lit     = colPainted * (1.0f - selfLitW);

        float  diffTerm   = max(lerp(gloss * 0.5f, 1.0f, lerp(0.32f, 1.0f, shadow) * max(NdotL, 0.0f)), 0.0f);
        float3 localLight = evalRanchPointLights(input.worldPos, N);
        float3 finalLight = diffTerm * lightCol + twoAmbient * lerp(0.90f, 1.06f, shadow) + localLight * 0.72f;
        float3 finalGamma = r2_base + (finalLight * r0_lit + specTight) + col * (ovAlpha * 0.30f);

        float fogFactor = 0.0f;
        finalGamma = applyAtmosphericFog(finalGamma, input.worldPos, -V, dist, fogFactor);
        float3 hdrLinear = srgbToLinear(finalGamma) + float3(3.4f, 3.1f, 2.4f) * (glowMask * (1.0f - fogFactor));
        return float4(hdrLinear, 1.0f);
    }

    // -------------------------------------------------------------------------
    // matMode == 6: Special Props (slimeLuckyCatAttach gold coin/matcap & slimeShimmer)
    // -------------------------------------------------------------------------
    if (matMode == 6) {
        bool hasMatcap = (mat.extraFlags.x > 0.5f);
        float3 col;
        if (hasMatcap) {
            float  stripe = sampleBindless(mat.primaryTexIdx, SAMPLER_REPEAT, input.uv0).r;
            float3 mc     = sampleBindless(mat.topperMainTexIdx, SAMPLER_CLAMP, evalMatcapUv(N, V)).rgb;
            col = mc * lerp(mat.baseColor.rgb * 0.65f, mat.baseColor.rgb * 1.25f, stripe);
        } else {
            float  n  = sampleBindless(mat.primaryTexIdx, SAMPLER_REPEAT, input.uv0 + gScene.cameraPosTime.w * 0.03f).r;
            float  sp = sampleBindless(mat.detailTexIdx, SAMPLER_REPEAT, input.uv0 * 2.0f).r;
            float  fres = pow(1.0f - saturate(dot(N, V)), 2.0f);
            col = mat.baseColor.rgb * lerp(0.75f, 1.20f, n) + float3(0.45f, 0.60f, 0.75f) * (fres + sp * 0.35f);
        }
        float fogF = 0.0f;
        col = applyAtmosphericFog(col, input.worldPos, -V, dist, fogF);
        return float4(srgbToLinear(col), 1.0f);
    }

    float3 albedo;
    float  surfaceSpec  = 0.0f;
    float3 sssGlow      = float3(0.0f, 0.0f, 0.0f);
    bool   isPaintlight = false;

    // -------------------------------------------------------------------------
    // matMode == 3: SR/Paintlight/Leaves — Exact DXBC Opaque World-Space Triplanar + _CoreTex Fresnel
    // -------------------------------------------------------------------------
    if (matMode == 3) {
        isPaintlight = true;
        float3 w = paintlightTriplanarWeights(abs(N));

        float3 leafBase = samplePaintlightTriplanar2D(mat.primaryTexIdx, input.worldPos, w, mat.scales0.xy);
        float3 outerCol = leafBase;
        if (mat.detailTexIdx > 1u && mat.noiseTexIdx > 1u) {
            float2 popScale = float2(max(mat.rampUpper.w, 0.05f), max(mat.rampLower.w, 0.05f));
            float3 leafPop  = samplePaintlightTriplanar2D(mat.detailTexIdx, input.worldPos, w, popScale);
            float  popNoise = samplePaintlightTriplanar2D(mat.noiseTexIdx, input.worldPos, w, float2(mat.scales1.x, mat.scales1.x)).r;
            // Exact DXBC line 148: saturate(noise * 3.0 - 1.5)
            outerCol = lerp(leafBase, leafPop, saturate(popNoise * 3.0f - 1.5f));
        }

        float leafDepth = (mat.depthTexIdx > 1u)
            ? samplePaintlightTriplanar2D(mat.depthTexIdx, input.worldPos, w, float2(mat.scales1.y, mat.scales1.y)).r
            : 0.5f;

        // Exact DXBC Fresnel inner-core (_CoreTex) vs outer-canopy blend (lines 151-176)
        float3 coreCol = (mat.topperMainTexIdx > 1u)
            ? samplePaintlightTriplanar2D(mat.topperMainTexIdx, input.worldPos, w, mat.scales0.xy)
            : (leafBase * 0.68f);
        float  fres      = 1.0f - saturate(dot(N, V));
        float  invFresSq = 1.0f - fres * fres;
        float  outerMask = saturate(blendOverlay1(leafDepth, invFresSq) * 2.0f - 1.0f);
        albedo = lerp(coreCol, outerCol, outerMask);
        albedo *= lerp(0.84f, 1.10f, leafDepth);

        N = normalize(lerp(N, float3(0.0f, 1.0f, 0.0f), 0.25f));
        NdotL = dot(N, L);
        float vcLuma = dot(input.color.rgb, float3(0.299f, 0.587f, 0.114f));
        albedo *= lerp(0.88f, 1.06f, saturate(vcLuma));

        float backScatter = pow(saturate(dot(-V, L)), 3.0f) * 0.48f + saturate(-NdotL * 0.5f + 0.5f) * 0.16f;
        sssGlow = albedo * float3(1.18f, 1.10f, 0.62f) * (backScatter * lerp(0.30f, 1.0f, shadow));
    } else if (mat.flags.x > 0.5f) {
        // ---------------------------------------------------------------------
        // SR/Paintlight/Triplanar Topper & Topper Only & Triplanar
        // ---------------------------------------------------------------------
        isPaintlight = true;
        float3 w = paintlightTriplanarWeights(abs(N));

        bool   useMeshUvs   = (mat.extraFlags.x > 0.5f);
        bool   hasTopper    = (mat.extraFlags.y > 0.5f);
        float  topOrBottom  = mat.extraFlags.z;
        float  matGloss     = mat.extraFlags.w;
        float2 detailScale  = float2(max(mat.rampUpper.w, 0.02f), max(mat.rampLower.w, 0.02f));
        float2 noiseScale   = float2(mat.scales1.x, mat.scales1.x);
        float2 baseDepScale = float2(mat.scales1.y, mat.scales1.y);
        float2 topDepScale  = max(mat.recolorDark[0].xy, float2(0.02f, 0.02f));

        float noiseMask = (N.y > 0.85f)
            ? sampleBindless(mat.noiseTexIdx, SAMPLER_REPEAT, input.worldPos.xz * noiseScale).r
            : samplePaintlightTriplanar2D(mat.noiseTexIdx, input.worldPos, w, noiseScale).r;

        // Separate _Depth (base cliffs/rocks/wood) and _TopperDepth (upward topper)
        float baseDepth = useMeshUvs
            ? sampleBindless(mat.depthTexIdx, SAMPLER_REPEAT, input.uv0 * mat.scales0.xy).r
            : samplePaintlightTriplanar2D(mat.depthTexIdx, input.worldPos, w, baseDepScale).r;

        float topperDepth = (mat.aoTexIdx == mat.depthTexIdx && !useMeshUvs)
            ? baseDepth
            : ((N.y > 0.85f)
                ? sampleBindless(mat.aoTexIdx, SAMPLER_REPEAT, input.worldPos.xz * topDepScale).r
                : samplePaintlightTriplanar2D(mat.aoTexIdx, input.worldPos, w, topDepScale).r);

        float activeDepth = baseDepth;

        if (mat.flags.y > 0.5f && hasTopper) {
            // Topper Only (e.g. dunes, leaf piles, grass mounds)
            float2 topMainS = float2(mat.scales0.z, mat.scales0.z);
            float2 topDetS  = float2(mat.scales0.w, mat.scales0.w);
            float3 topMain = (N.y > 0.85f)
                ? sampleBindless(mat.topperMainTexIdx, SAMPLER_REPEAT, input.worldPos.xz * topMainS).rgb
                : samplePaintlightTriplanar2D(mat.topperMainTexIdx, input.worldPos, w, topMainS);
            float3 topDetail = (N.y > 0.85f)
                ? sampleBindless(mat.topperDetailTexIdx, SAMPLER_REPEAT, input.worldPos.xz * topDetS).rgb
                : samplePaintlightTriplanar2D(mat.topperDetailTexIdx, input.worldPos, w, topDetS);
            albedo      = lerp(topMain, topDetail, saturate(noiseMask * 0.65f));
            activeDepth = topperDepth;
        } else {
            // Exact DXBC topper coverage: saturate(N.y)^2 * cov * 1.25 (strictly 0 on vertical walls even when cov=2.0!)
            float topBlend = 0.0f;
            if (hasTopper) {
                float upAxis = lerp(saturate(N.y), abs(N.y), saturate(topOrBottom * 2.0f));
                float cov    = upAxis * upAxis * mat.scales1.z * 1.25f;
                if (cov > 1e-4f) {
                    float tdAdj = (topperDepth - 0.5f) * mat.scales1.w + 0.5f;
                    float m1    = 1.0f - saturate(1.0f - (1.0f - tdAdj) / cov);
                    float denom = max(cov + 0.667f * (1.0f - saturate(baseDepth)), 1e-4f);
                    topBlend    = saturate((1.0f - m1 / denom) * 8.0f);
                }
            }

            float3 baseCol = float3(0.0f, 0.0f, 0.0f);
            if (topBlend < 0.999f) {
                // DXBC: _UseMeshUVs applies to _PrimaryTex & _Depth ONLY; _DetailTex remains triplanar with real detail_scale
                float3 baseMain = useMeshUvs
                    ? sampleBindless(mat.primaryTexIdx, SAMPLER_REPEAT, input.uv0 * mat.scales0.xy).rgb
                    : samplePaintlightTriplanar2D(mat.primaryTexIdx, input.worldPos, w, mat.scales0.xy);
                float3 baseDetail = (mat.detailTexIdx > 1u)
                    ? samplePaintlightTriplanar2D(mat.detailTexIdx, input.worldPos, w, detailScale)
                    : baseMain;
                baseCol = lerp(baseMain, baseDetail, saturate(noiseMask * (useMeshUvs ? 0.14f : 0.55f)));
            }

            if (topBlend > 0.001f) {
                float2 topMainS = float2(mat.scales0.z, mat.scales0.z);
                float2 topDetS  = float2(mat.scales0.w, mat.scales0.w);
                float3 topMain = (N.y > 0.85f)
                    ? sampleBindless(mat.topperMainTexIdx, SAMPLER_REPEAT, input.worldPos.xz * topMainS).rgb
                    : samplePaintlightTriplanar2D(mat.topperMainTexIdx, input.worldPos, w, topMainS);
                float3 topDetail = (N.y > 0.85f)
                    ? sampleBindless(mat.topperDetailTexIdx, SAMPLER_REPEAT, input.worldPos.xz * topDetS).rgb
                    : samplePaintlightTriplanar2D(mat.topperDetailTexIdx, input.worldPos, w, topDetS);
                float3 topperCol = lerp(topMain, topDetail, saturate(noiseMask * 0.65f));
                albedo      = (topBlend >= 0.999f) ? topperCol : lerp(baseCol, topperCol, topBlend);
                activeDepth = lerp(baseDepth, topperDepth, topBlend);
            } else {
                albedo = baseCol;
            }
        }

        // Tactile relief bump from active depth map (fixed Y tangent-space sign on mesh-UV wood/rocks!)
        float bumpFade = saturate(1.0f - dist / 45.0f);
        if (mat.depthTexIdx > 1u && bumpFade > 0.01f) {
            if (useMeshUvs) {
                float2 uvD = input.uv0 * mat.scales0.xy;
                float  eps = 1.0f / 512.0f;
                float  hU  = sampleBindless(mat.depthTexIdx, SAMPLER_REPEAT, uvD + float2(eps, 0.0f)).r;
                float  hV  = sampleBindless(mat.depthTexIdx, SAMPLER_REPEAT, uvD + float2(0.0f, eps)).r;
                float2 dH  = float2(hU - baseDepth, hV - baseDepth) * (1.15f * bumpFade);
                float3 T   = normalize(input.worldT);
                float3 B   = normalize(input.worldB);
                // hV steps +v_vk (-v_unity) while B points +v_unity -> +B * dH.y
                N = normalize(N - T * dH.x + B * dH.y);
                NdotL = dot(N, L);
            } else {
                float3 dpdx = ddx(input.worldPos);
                float3 dpdy = ddy(input.worldPos);
                float  dhdx = ddx(activeDepth);
                float  dhdy = ddy(activeDepth);
                float3 surfGrad = cross(dpdy, N) * dhdx + cross(N, dpdx) * dhdy;
                float  det = dot(dpdx, cross(dpdy, N));
                if (abs(det) > 1e-6f) {
                    float bumpStr = 0.016f * clamp(mat.scales1.w, 0.35f, 1.25f);
                    N = normalize(N - (surfGrad / det) * (bumpStr * bumpFade));
                    NdotL = dot(N, L);
                }
            }
        }

        surfaceSpec = lerp(0.02f, 0.11f, saturate(matGloss)) * lerp(0.6f, 1.0f, activeDepth);

        float vcLuma = dot(input.color.rgb, float3(0.299f, 0.587f, 0.114f));
        albedo *= lerp(0.86f, 1.06f, saturate(vcLuma));
        albedo *= useMeshUvs ? lerp(0.78f, 1.08f, activeDepth) : lerp(0.84f, 1.10f, activeDepth);

        if (!useMeshUvs) {
            float3 hsvEnv = rgbToHsv(albedo);
            hsvEnv.y = saturate(hsvEnv.y * 1.10f);
            albedo = hsvToRgb(hsvEnv);
        }
    } else {
        // Standard opaque architecture & props (with _BumpMap support)
        float4 texSample = sampleBindless(mat.primaryTexIdx, SAMPLER_REPEAT, input.uv0 * mat.scales0.xy);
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
    float  sunTerm = smoothstep(0.16f, 0.82f, halfLambert) * gScene.sunDirIntensity.w * lerp(0.30f, 1.0f, shadow);

    float  hemiT = saturate(N.y * 0.5f + 0.5f);
    float3 hemiAmbient = lerp(mat.rampLower.rgb, gScene.ambientSky.rgb, hemiT);
    if (isPaintlight) {
        float  heightT   = saturate((input.worldPos.y + 8.0f) / 28.0f);
        float3 paintRamp = lerp(mat.rampLower.rgb, mat.rampUpper.rgb, saturate(hemiT * 0.65f + heightT * 0.35f));
        hemiAmbient = lerp(hemiAmbient, paintRamp * 1.18f, 0.38f);
    }

    float3 shadowAmbientTint = lerp(float3(0.90f, 0.82f, 0.82f), float3(1.06f, 0.99f, 0.90f), shadow);
    float3 localLight = evalRanchPointLights(input.worldPos, N);
    float3 lighting = hemiAmbient * shadowAmbientTint * 0.74f + gScene.sunColor.rgb * sunTerm * 0.90f + localLight * 0.68f;

    float3 H_env   = normalize(L + V);
    float  specEnv = pow(saturate(dot(N, H_env)), 24.0f) * surfaceSpec * shadow;
    float  rim     = pow(saturate(1.0f - saturate(dot(N, V))), 3.0f) * 0.14f * lerp(0.35f, 1.0f, shadow);
    float3 finalGamma = albedo * lighting + sssGlow + gScene.sunColor.rgb * specEnv + gScene.ambientSky.rgb * rim * 0.30f;

    float fogFactor = 0.0f;
    finalGamma = applyAtmosphericFog(finalGamma, input.worldPos, -V, dist, fogFactor);

    return float4(srgbToLinear(finalGamma), 1.0f);
#endif
}
