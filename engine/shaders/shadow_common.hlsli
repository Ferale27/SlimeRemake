#ifndef SLIME_SHADOW_COMMON_HLSLI
#define SLIME_SHADOW_COMMON_HLSLI

struct ShadowUniforms {
    float4x4 lightViewProj[3];
    float4   cascadeSplits; // x = split0 (18m), y = split1 (55m), z = split2 (150m), w = shadowMapSize (2048)
    float4   shadowParams;  // x = strength (0..1), y = normalBias, z = depthBias, w = fadeStart
};

[[vk::binding(8, 1)]] ConstantBuffer<ShadowUniforms> gShadow;
[[vk::binding(9, 1)]] Texture2DArray<float>          gShadowMap;
[[vk::binding(10, 1)]] SamplerComparisonState        gShadowSampler;

// Samples 3-cascade CSM with hardware 3x3 PCF + normal-offset bias + smooth far fade.
// Returns 1.0 when fully lit, 0.0 when fully in shadow.
float sampleCsmShadow(float3 worldPos, float3 worldNrm, float viewDist) {
    if (gShadow.shadowParams.x <= 0.001f || viewDist >= gShadow.cascadeSplits.z) {
        return 1.0f;
    }

    uint cascade = 2u;
    if (viewDist < gShadow.cascadeSplits.x) {
        cascade = 0u;
    } else if (viewDist < gShadow.cascadeSplits.y) {
        cascade = 1u;
    }

    // Scale normal offset gently with cascade footprint so distant cascades stay acne-free
    float cascadeBiasScale = (cascade == 0u) ? 1.0f : ((cascade == 1u) ? 2.2f : 4.5f);
    float3 biasedPos = worldPos + worldNrm * (gShadow.shadowParams.y * cascadeBiasScale);

    float4 lightClip = mul(gShadow.lightViewProj[cascade], float4(biasedPos, 1.0f));
    float3 proj      = lightClip.xyz / max(lightClip.w, 1e-5f);
    float2 uv        = proj.xy * 0.5f + 0.5f;
    float  depth     = proj.z - gShadow.shadowParams.z * cascadeBiasScale;

    if (uv.x < 0.0f || uv.x > 1.0f || uv.y < 0.0f || uv.y > 1.0f || depth <= 0.0f || depth >= 1.0f) {
        return 1.0f;
    }

    float texel = 1.0f / max(gShadow.cascadeSplits.w, 1.0f);
    float sum = 0.0f;
    [unroll]
    for (int y = -1; y <= 1; ++y) {
        [unroll]
        for (int x = -1; x <= 1; ++x) {
            float2 offset = float2(float(x), float(y)) * texel;
            sum += gShadowMap.SampleCmpLevelZero(gShadowSampler, float3(uv + offset, float(cascade)), depth);
        }
    }
    float shadow = sum * (1.0f / 9.0f);

    // Smooth fade to lit near the far edge of cascade 2
    float fadeStart = gShadow.shadowParams.w;
    float fadeT     = saturate((viewDist - fadeStart) / max(gShadow.cascadeSplits.z - fadeStart, 1.0f));
    return lerp(shadow, 1.0f, fadeT);
}

#endif // SLIME_SHADOW_COMMON_HLSLI
