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

static const float2 VOGEL_4[4] = {
    float2( 0.3536f,  0.0000f),
    float2(-0.4515f,  0.4137f),
    float2( 0.0692f, -0.7875f),
    float2( 0.5690f,  0.7425f),
};

float hashWorld3(float3 p) {
    p = frac(p * 0.1031f);
    p += dot(p, p.yzx + 33.33f);
    return frac((p.x + p.y) * p.z);
}

float sampleCascadeTiered(uint cascade, float3 worldPos, float3 worldNrm, float cosA, float sinA) {
    float cascadeBiasScale = (cascade == 0u) ? 1.0f : ((cascade == 1u) ? 2.2f : 4.5f);
    float3 biasedPos = worldPos + worldNrm * (gShadow.shadowParams.y * cascadeBiasScale);

    float4 lightClip = mul(gShadow.lightViewProj[cascade], float4(biasedPos, 1.0f));
    float3 proj      = lightClip.xyz / max(lightClip.w, 1e-5f);
    float2 uv        = proj.xy * 0.5f + 0.5f;
    float  depth     = proj.z - gShadow.shadowParams.z * cascadeBiasScale;

    if (uv.x < 0.0f || uv.x > 1.0f || uv.y < 0.0f || uv.y > 1.0f || depth <= 0.0f || depth >= 1.0f) {
        return 1.0f;
    }

    // Cascade 2 (55..150m): 1-tap hardware 2x2 PCF is plenty smooth at distant texel scale
    if (cascade >= 2u) {
        return gShadowMap.SampleCmpLevelZero(gShadowSampler, float3(uv, float(cascade)), depth);
    }

    // Cascades 0-1: rotated 4-tap Vogel disk with hardware 2x2 PCF (16 effective depth texels)
    float radius = ((cascade == 0u) ? 1.50f : 1.20f) / max(gShadow.cascadeSplits.w, 1.0f);
    float sum = 0.0f;
    [unroll]
    for (uint i = 0u; i < 4u; ++i) {
        float2 p = VOGEL_4[i];
        float2 o = float2(p.x * cosA - p.y * sinA, p.x * sinA + p.y * cosA) * radius;
        sum += gShadowMap.SampleCmpLevelZero(gShadowSampler, float3(uv + o, float(cascade)), depth);
    }
    return sum * 0.25f;
}

// Samples 3-cascade CSM with distance-tiered PCF (rotated 4-tap Vogel in C0/C1, 1-tap HW 2x2 in C2) + smooth cascade blending + far fade.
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

    float sinA = 0.0f, cosA = 1.0f;
    if (cascade < 2u) {
        // World-stable cheap frac hash (zero sin() in hash!) to break up PCF grid smoothly
        float angle = hashWorld3(worldPos * 7.13f) * 6.2831853f;
        sincos(angle, sinA, cosA);
    }

    float shadow = sampleCascadeTiered(cascade, worldPos, worldNrm, cosA, sinA);

    // Smooth cascade blending across the last 15% of cascades 0 and 1
    if (cascade == 0u) {
        float blendStart = gShadow.cascadeSplits.x * 0.85f;
        if (viewDist > blendStart) {
            float t = saturate((viewDist - blendStart) / max(gShadow.cascadeSplits.x - blendStart, 0.01f));
            float nextS = sampleCascadeTiered(1u, worldPos, worldNrm, cosA, sinA);
            shadow = lerp(shadow, nextS, t);
        }
    } else if (cascade == 1u) {
        float blendStart = gShadow.cascadeSplits.y * 0.85f;
        if (viewDist > blendStart) {
            float t = saturate((viewDist - blendStart) / max(gShadow.cascadeSplits.y - blendStart, 0.01f));
            float nextS = sampleCascadeTiered(2u, worldPos, worldNrm, cosA, sinA);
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
