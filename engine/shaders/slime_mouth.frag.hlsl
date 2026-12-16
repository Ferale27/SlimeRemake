#include "common.hlsli"

struct SlimeFaceVSOut {
    float4 position : SV_Position;
    float3 worldPos : TEXCOORD0;
    float3 worldT   : TEXCOORD1;
    float3 worldB   : TEXCOORD2;
    float3 worldN   : TEXCOORD3;
    float2 uv0      : TEXCOORD4;
    float4 color    : COLOR0;
};

// Exact 1:1 port of SR/AMP/Slime/Face/Mouth Default
// verified against DXBC ps_4_0 disassembly & RenderDoc chunks 3301/3314.
float4 PSMain(SlimeFaceVSOut input) : SV_Target0 {
    SlimeFaceMat mat = gSlimeFaceMats[gPush.matIdx];

    float2 uv_u = float2(input.uv0.x, 1.0f - input.uv0.y);
    if (uv_u.x < -0.02f || uv_u.x > 1.02f || uv_u.y < -0.02f || uv_u.y > 1.02f) {
        discard;
    }

    float time = gScene.cameraPosTime.w;

    // 1. Subtle organic wobble from _Drips (DXBC lines 437-453)
    float2 dripUV = uv_u + time * float2(0.09f, 0.31f);
    float2 dripVk = float2(dripUV.x, 1.0f - dripUV.y);
    float dC = sampleBindless(mat.dripsTexIdx, SAMPLER_REPEAT, dripVk).g;
    float dX = sampleBindless(mat.dripsTexIdx, SAMPLER_REPEAT, dripVk + float2(0.10f, 0.0f)).g;
    float dY = sampleBindless(mat.dripsTexIdx, SAMPLER_REPEAT, dripVk + float2(0.0f, -0.10f)).g;
    float3 dripN = normalize(float3((dC - dX) * 0.5f, (dC - dY) * 0.5f, 1.0f));
    float2 baseUV = uv_u + (dripN.xy * 2.0f - 1.0f) * 0.01f;

    // 2. Animated scale & wiggle (lines 454-464)
    float  scaleAmp = mat.animParams0.x;
    float2 scaleSin = sin(float2(mat.animParams0.y, mat.animParams0.z) * time);
    float2 scaledUV = baseUV * (1.0f + scaleAmp * scaleSin) - 0.5f * scaleAmp * scaleSin;

    float2 wiggleSin = sin(float2(mat.animParams1.x, mat.animParams1.y) * time);
    float2 wiggledUV = baseUV + wiggleSin * mat.animParams0.w;

    float2 mouthUV_u = (wiggledUV + scaledUV) * 0.5f;

    // 3. Tangent-space view vector for 3D mouth cavity parallax (lines 465-483)
    float3 T        = normalize(input.worldT);
    float3 B        = normalize(input.worldB);
    float3 N        = normalize(input.worldN);
    float3 camVec   = gScene.cameraPosTime.xyz - input.worldPos;
    float  viewDist = length(camVec);
    float3 Vw       = camVec / max(viewDist, 1e-5f);

    float2 viewTB = float2(dot(T, Vw), dot(B, Vw));
    float2 uvRim_u   = saturate(mouthUV_u + viewTB *  0.0225f + float2(0.0f, 0.005f));
    float2 uvInner_u = saturate(mouthUV_u + viewTB * -0.0375f);
    float2 uvMid_u   = saturate(mouthUV_u);

    // 4. Mouth alpha mask from inverted Alpha channel (1 - atlas.a) (lines 484-501)
    float rimInvA   = 1.0f - sampleBindless(mat.faceAtlasTexIdx, SAMPLER_CLAMP, float2(uvRim_u.x,   1.0f - uvRim_u.y)).a;
    float innerInvA = 1.0f - sampleBindless(mat.faceAtlasTexIdx, SAMPLER_CLAMP, float2(uvInner_u.x, 1.0f - uvInner_u.y)).a;
    float midInvA   = 1.0f - sampleBindless(mat.faceAtlasTexIdx, SAMPLER_CLAMP, float2(uvMid_u.x,   1.0f - uvMid_u.y)).a;

    float base = mat.animParams1.z; // _MouthSmoothStepBase (0.6 Pink, 0.5 Tabby)
    float rimMask = smoothstep(base + 0.09f, base + 0.11f, rimInvA);

    float alpha = rimMask * input.color.g;
    if (alpha - mat.animParams1.w < 0.0f) {
        discard;
    }

    // 5. Interior depth, view-fresnel shading, and procedural tongue curve (lines 502-577)
    float innerMask = smoothstep(base - 0.01f, base + 0.01f, innerInvA);
    float midMask   = smoothstep(base - 0.01f, base + 0.01f, midInvA);

    float NdotV = saturate(dot(N, Vw));
    float rimFade = 1.0f - smoothstep(0.48f, 0.52f, pow(max(1.0f - NdotV, 1e-5f), 2.2f));
    float cavity  = innerMask * rimFade;

    float3 Vt = normalize(float3(dot(Vw, T), dot(Vw, B), dot(Vw, N)));
    float2 parXY = Vt.xy / (Vt.z + 0.42f);

    float yBand = smoothstep(0.20f, 0.50f, uv_u.y);
    float2 tongueCoord = float2(uv_u.x - 0.5f, uv_u.y * 1.8f - 0.7f) + parXY * (-0.335f * yBand);
    float  tDist = length(tongueCoord);
    float  tMask = (1.0f - smoothstep(0.10f, 0.12f, tDist)) * (1.0f - smoothstep(0.15f, 0.25f, tDist));
    float  tTop  = 1.0f - smoothstep(0.75f, 2.25f, tongueCoord.y);
    float  tongue = cavity * tMask * tTop;

    float nvSmooth = NdotV * NdotV * (3.0f - 2.0f * NdotV);
    float yShift = uv_u.y - parXY.y * 0.5f;
    float gradLow = saturate(1.0f - yShift * 4.0f) * nvSmooth;
    float gradMid = saturate(1.0f - (yShift - 0.25f) * 1.333333f) * nvSmooth;

    float depthTerm = gradLow + tongue;
    float lipTerm   = depthTerm * 0.25f + 0.75f;
    float blendT    = saturate(lerp(lipTerm, depthTerm, cavity));

    // 3-stop mouth gradient (_MouthTop -> _MouthMid -> _MouthBot)
    float3 upper = lerp(mat.color1.rgb, mat.color2.rgb, blendT);
    float3 lower = lerp(mat.color0.rgb, mat.color1.rgb, gradMid);
    float3 mouthGamma = lerp(lower, upper, blendT);

    // Subtle interior rim darkening for crisp mouth definition + atmospheric fog
    mouthGamma *= lerp(0.82f, 1.0f, midMask);
    float fogFactor = 0.0f;
    mouthGamma = applyAtmosphericFog(mouthGamma, input.worldPos, -Vw, viewDist, fogFactor);

    float3 outLinear = srgbToLinear(mouthGamma) * alpha;
    return float4(outLinear, alpha);
}
