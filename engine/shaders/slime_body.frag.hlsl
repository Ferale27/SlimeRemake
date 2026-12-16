#include "slime_body_common.hlsli"

struct SlimeBodyVSOut {
    float4 position : SV_Position;
    float3 worldPos : TEXCOORD0;
    float3 worldNrm : TEXCOORD1;
    float2 uv0      : TEXCOORD2;
    float2 uv1      : TEXCOORD3;
};

// Exact 1:1 port of SR/AMP/Slime/Body/Default & SR/AMP/Slime/Body/Stripe (Phase 2 showcase viewer).
float4 PSMain(SlimeBodyVSOut input) : SV_Target0 {
    SlimeBodyMat mat = gSlimeBodyMats[gPush.matIdx];

    float2 uv_u  = float2(input.uv0.x, 1.0f - input.uv0.y);
    float2 uv1_u = float2(input.uv1.x, 1.0f - input.uv1.y);
    float3 N     = normalize(input.worldNrm);
    float3 V     = normalize(gScene.cameraPosTime.xyz - input.worldPos);

    float  gloss     = 0.0f;
    float3 rampColor = evalSlimeBodyRamp(mat, N, V, uv_u, uv1_u, gloss);

    float3 brightTerm = rampColor + gloss * 0.625f;
    float3 litTerm    = rampColor * gScene.ambientSky.rgb;
    float3 finalGamma = lerp(litTerm, brightTerm, 0.80f);

    return float4(srgbToLinear(finalGamma), 1.0f);
}
