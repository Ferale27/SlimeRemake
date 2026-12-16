#include "slime_body_common.hlsli"
#include "shadow_common.hlsli"

struct SlimeBodyVSOut {
    float4 position : SV_Position;
    float3 worldPos : TEXCOORD0;
    float3 worldNrm : TEXCOORD1;
    float2 uv0      : TEXCOORD2;
    float2 uv1      : TEXCOORD3;
};

// Exact 1:1 port of SR/AMP/Slime/Body/Default & Stripe + soft CSM shadow & base contact AO.
float4 PSMain(SlimeBodyVSOut input) : SV_Target0 {
    SlimeBodyMat mat = gSlimeBodyMats[gPush.matIdx];

    float2 uv_u     = float2(input.uv0.x, 1.0f - input.uv0.y);
    float2 uv1_u    = float2(input.uv1.x, 1.0f - input.uv1.y);
    float3 N        = normalize(input.worldNrm);
    float3 camVec   = gScene.cameraPosTime.xyz - input.worldPos;
    float  viewDist = length(camVec);
    float3 V        = camVec / max(viewDist, 1e-5f);

    float  gloss     = 0.0f;
    float3 rampColor = evalSlimeBodyRamp(mat, N, V, uv_u, uv1_u, gloss);

    // Gentle CSM shadow modulation (keeps luminous jelly feel even in shade) + base contact AO
    float  shadow        = sampleCsmShadowFast(input.worldPos, N, viewDist);
    float  litFactor     = lerp(0.76f, 1.0f, shadow);
    float  baseContactAo = lerp(0.84f, 1.0f, smoothstep(0.0f, 0.22f, uv_u.y));

    float3 brightTerm = rampColor * litFactor + gloss * (0.625f * lerp(0.45f, 1.0f, shadow));
    float3 litTerm    = rampColor * gScene.ambientSky.rgb * litFactor;
    float3 localLight = evalRanchPointLights(input.worldPos, N);
    float3 finalGamma = lerp(litTerm, brightTerm, 0.80f) * baseContactAo + rampColor * localLight * 0.32f;

    float fogFactor = 0.0f;
    finalGamma = applyAtmosphericFog(finalGamma, input.worldPos, -V, viewDist, fogFactor);

    return float4(srgbToLinear(finalGamma), 1.0f);
}
