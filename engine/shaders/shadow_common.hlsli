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

static const float2 VOGEL_8[8] = {
    float2( 0.2500f,  0.0000f),
    float2(-0.3193f,  0.2923f),
    float2( 0.0491f, -0.5569f),
    float2( 0.4535f,  0.4810f),
    float2(-0.7453f, -0.0846f),
    float2( 0.5629f, -0.6087f),
    float2(-0.0725f,  0.8965f),
    float2(-0.5786f, -0.7745f),
};

float sampleCascadeVogel8(uint cascade, float3 worldPos, float3 worldNrm, float cosA, float sinA) {
    float cascadeBiasScale = (cascade == 0u) ? 1.0f : ((cascade == 1u) ? 2.2f : 4.5f);
    float3 biasedPos = worldPos + worldNrm * (gShadow.shadowParams.y * cascadeBiasScale);

    float4 lightClip = mul(gShadow.lightViewProj[cascade], float4(biasedPos, 1.0f));
    float3 proj      = lightClip.xyz / max(lightClip.w, 1e-5f);
    float2 uv        = proj.xy * 0.5f + 0.5f;
    float  depth     = proj.z - gShadow.shadowParams.z * cascadeBiasScale;

    if (uv.x < 0.0f || uv.x > 1.0f || uv.y < 0.0f || uv.y > 1.0f || depth <= 0.0f || depth >= 1.0f) {
        return 1.0f;
    }

    float radius = ((cascade == 0u) ? 1.55f : ((cascade == 1u) ? 1.25f : 1.05f)) / max(gShadow.cascadeSplits.w, 1.0f);
    float sum = 0.0f;
    [unroll]
    for (uint i = 0u; i < 8u; ++i) {
        float2 p = VOGEL_8[i];
        float2 o = float2(p.x * cosA - p.y * sinA, p.x * sinA + p.y * cosA) * radius;
        sum += gShadowMap.SampleCmpLevelZero(gShadowSampler, float3(uv + o, float(cascade)), depth);
    }
    return sum * 0.125f;
}

// Samples 3-cascade CSM with rotated 8-tap Vogel Disk PCF + smooth cascade blending + far fade.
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

    // World-stable per-fragment rotation angle to break up any PCF grid pattern smoothly
    float hashVal = frac(sin(dot(worldPos.xz * 7.13f + worldPos.y * 3.71f, float2(12.9898f, 78.233f))) * 43758.5453f);
    float angle   = hashVal * 6.2831853f;
    float sinA, cosA;
    sincos(angle, sinA, cosA);

    float shadow = sampleCascadeVogel8(cascade, worldPos, worldNrm, cosA, sinA);

    // Smooth cascade blending across the last 15% of cascades 0 and 1
    if (cascade == 0u) {
        float blendStart = gShadow.cascadeSplits.x * 0.85f;
        if (viewDist > blendStart) {
            float t = saturate((viewDist - blendStart) / max(gShadow.cascadeSplits.x - blendStart, 0.01f));
            float nextS = sampleCascadeVogel8(1u, worldPos, worldNrm, cosA, sinA);
            shadow = lerp(shadow, nextS, t);
        }
    } else if (cascade == 1u) {
        float blendStart = gShadow.cascadeSplits.y * 0.85f;
        if (viewDist > blendStart) {
            float t = saturate((viewDist - blendStart) / max(gShadow.cascadeSplits.y - blendStart, 0.01f));
            float nextS = sampleCascadeVogel8(2u, worldPos, worldNrm, cosA, sinA);
            shadow = lerp(shadow, nextS, t);
        }
    }

    // Smooth fade to lit near the far edge of cascade 2
    float fadeStart = gShadow.shadowParams.w;
    float fadeT     = saturate((viewDist - fadeStart) / max(gShadow.cascadeSplits.z - fadeStart, 1.0f));
    return lerp(shadow, 1.0f, fadeT);
}

// Fast CSM path for small/distant actors (e.g., 5,000 slimes): 4-tap PCF in Cascade 0, 1-tap hardware 2x2 PCF in Cascades 1-2.
float sampleCsmShadowFast(float3 worldPos, float3 worldNrm, float viewDist) {
    if (gShadow.shadowParams.x <= 0.001f || viewDist >= gShadow.cascadeSplits.z) {
        return 1.0f;
    }

    uint cascade = 2u;
    if (viewDist < gShadow.cascadeSplits.x) {
        cascade = 0u;
    } else if (viewDist < gShadow.cascadeSplits.y) {
        cascade = 1u;
    }

    float cascadeBiasScale = (cascade == 0u) ? 1.0f : ((cascade == 1u) ? 2.2f : 4.5f);
    float3 biasedPos = worldPos + worldNrm * (gShadow.shadowParams.y * cascadeBiasScale);

    float4 lightClip = mul(gShadow.lightViewProj[cascade], float4(biasedPos, 1.0f));
    float3 proj      = lightClip.xyz / max(lightClip.w, 1e-5f);
    float2 uv        = proj.xy * 0.5f + 0.5f;
    float  depth     = proj.z - gShadow.shadowParams.z * cascadeBiasScale;

    if (uv.x < 0.0f || uv.x > 1.0f || uv.y < 0.0f || uv.y > 1.0f || depth <= 0.0f || depth >= 1.0f) {
        return 1.0f;
    }

    float shadow;
    if (cascade == 0u) {
        float texel = 0.75f / max(gShadow.cascadeSplits.w, 1.0f);
        shadow = 0.25f * (
            gShadowMap.SampleCmpLevelZero(gShadowSampler, float3(uv + float2(-texel, -texel), 0.0f), depth) +
            gShadowMap.SampleCmpLevelZero(gShadowSampler, float3(uv + float2( texel, -texel), 0.0f), depth) +
            gShadowMap.SampleCmpLevelZero(gShadowSampler, float3(uv + float2(-texel,  texel), 0.0f), depth) +
            gShadowMap.SampleCmpLevelZero(gShadowSampler, float3(uv + float2( texel,  texel), 0.0f), depth)
        );
    } else {
        shadow = gShadowMap.SampleCmpLevelZero(gShadowSampler, float3(uv, float(cascade)), depth);
    }

    float fadeStart = gShadow.shadowParams.w;
    float fadeT     = saturate((viewDist - fadeStart) / max(gShadow.cascadeSplits.z - fadeStart, 1.0f));
    return lerp(shadow, 1.0f, fadeT);
}

#endif // SLIME_SHADOW_COMMON_HLSLI
