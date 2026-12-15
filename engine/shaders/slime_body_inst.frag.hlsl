#include "common.hlsli"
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

    float2 uv_u  = float2(input.uv0.x, 1.0f - input.uv0.y);
    float2 uv1_u = float2(input.uv1.x, 1.0f - input.uv1.y);

    float3 N = normalize(input.worldNrm);
    float3 camVec = gScene.cameraPosTime.xyz - input.worldPos;
    float  viewDist = length(camVec);
    float3 V = camVec / max(viewDist, 1e-5f);

    // 1. UV vertical/radial gradient
    float radDist = length(uv_u - float2(0.5f, 0.0f));
    float radGrad = smoothstep(0.25f, 1.0f, radDist);
    float uvGrad  = lerp(uv_u.y, radGrad, mat.glossParams.z);

    // 2. Photoshop Overlay blend between scaled UV gradient and world Normal.y
    float uvDelta  = (uvGrad - 0.5f) * mat.glossParams.w;
    float uvScaled = uvDelta + 0.5f;
    float nrmY     = saturate((N.y + 1.0f) * 0.75f - 0.5f);

    float baseOverlay = (uvScaled > 0.5f)
        ? saturate(1.0f - (1.0f - 2.0f * uvDelta) * (1.0f - nrmY))
        : saturate((2.0f * uvScaled) * nrmY);

    float shade = baseOverlay * 0.85f;

    // 3. Fresnel rim term
    float NdotV      = dot(N, V);
    float oneMinusNV = 1.0f - NdotV;
    float fresnel    = oneMinusNV * oneMinusNV;
    shade += fresnel;

    // 4. Top-down jelly specular highlight
    float3 H       = normalize(V + float3(0.0f, 1.0f, 0.0f));
    float  nh      = saturate((dot(N, H) + 1.0f) * 0.5f);
    float  specExp = exp2(mat.glossParams.y * 16.0f - 1.0f);
    float  s       = pow(max(nh, 1e-5f), specExp);
    float  gloss   = (s * s * s) * mat.glossParams.x;

    // 5. Stripe mask (Tabby)
    if (mat.useStripes != 0u) {
        float2 stUV_u = lerp(uv_u, uv1_u, mat.bodyParams.z);
        stUV_u.y += mat.bodyParams.y * gScene.cameraPosTime.w;
        float2 stUV_vk = float2(stUV_u.x, 1.0f - stUV_u.y);
        float rawStripe = sampleBindless(mat.stripeTexIdx, SAMPLER_REPEAT, stUV_vk).r;
        float denom = max(mat.stripeRemap1.y - mat.stripeRemap1.x, 1e-5f);
        float stripeMask = saturate(
            (rawStripe - mat.stripeRemap1.x) * (mat.stripeRemap1.w - mat.stripeRemap1.z) / denom + mat.stripeRemap1.z
        );
        shade = saturate(stripeMask * (shade + 0.15f) + gloss * 0.625f);
    } else {
        shade = saturate(shade + gloss * 0.625f + 0.15f);
    }

    shade = lerp(oneMinusNV, shade, mat.bodyParams.x);

    // 6. Quadratic 3-color ramp
    float3 twoLight = gScene.ambientSky.rgb;
    float3 cTop = lerp(twoLight, mat.topColor.rgb,    mat.topColor.a);
    float3 cMid = lerp(twoLight, mat.middleColor.rgb, mat.middleColor.a);
    float3 cBot = lerp(twoLight, mat.bottomColor.rgb, mat.bottomColor.a);

    float  upperWeight = saturate(shade * 2.0f - 1.0f);
    float3 lowerMix    = lerp(cBot, cMid, shade);
    float3 upperMix    = lerp(cMid, cTop, shade);
    float3 rampColor   = lerp(lowerMix, upperMix, upperWeight);

    // 7. Gentle CSM shadow modulation (keeps luminous jelly feel even in shade) + base contact AO
    float shadow = sampleCsmShadowFast(input.worldPos, N, viewDist);
    float litFactor = lerp(0.76f, 1.0f, shadow);
    float baseContactAo = lerp(0.84f, 1.0f, smoothstep(0.0f, 0.22f, uv_u.y));

    float3 brightTerm = rampColor * litFactor + gloss * (0.625f * lerp(0.45f, 1.0f, shadow));
    float3 litTerm    = rampColor * twoLight * litFactor;
    float3 localLight = evalRanchPointLights(input.worldPos, N);
    float3 finalGamma = lerp(litTerm, brightTerm, 0.80f) * baseContactAo + rampColor * localLight * 0.32f;

    float fogFactor = 0.0f;
    finalGamma = applyAtmosphericFog(finalGamma, input.worldPos, -V, viewDist, fogFactor);

    return float4(srgbToLinear(finalGamma), 1.0f);
}
