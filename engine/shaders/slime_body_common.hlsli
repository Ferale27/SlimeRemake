#ifndef SLIME_BODY_COMMON_HLSLI
#define SLIME_BODY_COMMON_HLSLI

#include "common.hlsli"

// Shared 1:1 DXBC port of SR/AMP/Slime/Body/Default & SR/AMP/Slime/Body/Stripe
// used by both RanchScene (slime_body_inst.frag.hlsl) and Phase 2 viewer (slime_body.frag.hlsl).
float3 evalSlimeBodyRamp(
    SlimeBodyMat mat,
    float3       N,
    float3       V,
    float2       uv_u,
    float2       uv1_u,
    out float    outGloss
) {
    // 1. UV vertical/radial gradient (DXBC Body_Default lines 37-45)
    float radDist = length(uv_u - float2(0.5f, 0.0f));
    float radGrad = smoothstep(0.25f, 1.0f, radDist);
    float uvGrad  = lerp(uv_u.y, radGrad, mat.glossParams.z); // _LightingUVHorizontalAdjust

    // 2. Photoshop Overlay blend between scaled UV gradient and world Normal.y (lines 46-64)
    float uvDelta  = (uvGrad - 0.5f) * mat.glossParams.w; // _LightingUVContribution
    float uvScaled = uvDelta + 0.5f;
    float nrmY     = saturate((N.y + 1.0f) * 0.75f - 0.5f);

    float baseOverlay = (uvScaled > 0.5f)
        ? saturate(1.0f - (1.0f - 2.0f * uvDelta) * (1.0f - nrmY))
        : saturate((2.0f * uvScaled) * nrmY);

    float shade = baseOverlay * 0.85f;

    // 3. Fresnel rim term (1 - NdotV)^2 (lines 74-77)
    float NdotV      = dot(N, V);
    float oneMinusNV = 1.0f - NdotV;
    float fresnel    = oneMinusNV * oneMinusNV;
    shade += fresnel;

    // 4. Top-down jelly specular highlight (H = normalize(V + +Y)) (lines 73, 78-91)
    float3 H       = normalize(V + float3(0.0f, 1.0f, 0.0f));
    float  nh      = saturate((dot(N, H) + 1.0f) * 0.5f);
    float  specExp = exp2(mat.glossParams.y * 16.0f - 1.0f); // _GlossPower
    float  s       = pow(max(nh, 1e-5f), specExp);
    float  gloss   = (s * s * s) * mat.glossParams.x;         // _Gloss
    outGloss       = gloss;

    // 5. Stripe mask (Tabby Slime: SR/AMP/Slime/Body/Stripe lines 159-177, 234-235)
    if (mat.useStripes != 0u) {
        float2 stUV_u  = lerp(uv_u, uv1_u, mat.bodyParams.z);
        stUV_u.y      += mat.bodyParams.y * gScene.cameraPosTime.w;
        float2 stUV_vk = float2(stUV_u.x, 1.0f - stUV_u.y);
        float rawStripe = sampleBindless(mat.stripeTexIdx, SAMPLER_REPEAT, stUV_vk).r;
        float denom     = max(mat.stripeRemap1.y - mat.stripeRemap1.x, 1e-5f);
        float stripeMask = saturate(
            (rawStripe - mat.stripeRemap1.x) * (mat.stripeRemap1.w - mat.stripeRemap1.z) / denom + mat.stripeRemap1.z
        );
        // Keep dark tabby stripes clearly legible instead of washing them out with double gloss
        shade = saturate(lerp(0.18f, 1.0f, stripeMask) * (shade * 0.85f + 0.10f) + gloss * 0.25f);
    } else {
        shade = saturate(shade + gloss * 0.50f + 0.15f);
    }

    // Blend with _BodyLightingContribution (lines 94-95)
    shade = lerp(oneMinusNV, shade, mat.bodyParams.x);

    // 6. Quadratic 3-color ramp (_BottomColor -> _MiddleColor -> _TopColor) (lines 96-109)
    float3 twoLight = gScene.ambientSky.rgb;
    float3 cTop = lerp(twoLight, mat.topColor.rgb,    mat.topColor.a);
    float3 cMid = lerp(twoLight, mat.middleColor.rgb, mat.middleColor.a);
    float3 cBot = lerp(twoLight, mat.bottomColor.rgb, mat.bottomColor.a);

    float  upperWeight = saturate(shade * 2.0f - 1.0f);
    float3 lowerMix    = lerp(cBot, cMid, shade);
    float3 upperMix    = lerp(cMid, cTop, shade);
    return lerp(lowerMix, upperMix, upperWeight);
}

#endif // SLIME_BODY_COMMON_HLSLI
