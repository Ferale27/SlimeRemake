#include "common.hlsli"

struct RanchMatData {
    float4 baseColor;
    float4 rampUpper;
    float4 rampLower;
    float4 scales0; // primaryX, primaryY, topperMain, topperDetail
    float4 scales1; // noise, depth, topperCoverage, depthStrength
    float4 flags;   // isTriplanar, isTopperOnly, alphaCutoff, 0
    uint   primaryTexIdx;
    uint   detailTexIdx;
    uint   topperMainTexIdx;
    uint   topperDetailTexIdx;
    uint   noiseTexIdx;
    uint   depthTexIdx;
    uint   pad0;
    uint   pad1;
};

[[vk::binding(6, 1)]] StructuredBuffer<RanchMatData> gRanchMats;

struct RanchWorldVSOut {
    float4 position : SV_Position;
    float3 worldPos : TEXCOORD0;
    float3 worldNrm : TEXCOORD1;
    float2 uv0      : TEXCOORD2;
    float4 color    : COLOR0;
    nointerpolation uint matIdx : TEXCOORD3;
};

float3 sampleTriplanar(uint texIdx, float3 worldPos, float3 blendW, float scale) {
    float3 cx = sampleBindless(texIdx, SAMPLER_REPEAT, worldPos.zy * scale).rgb;
    float3 cy = sampleBindless(texIdx, SAMPLER_REPEAT, worldPos.xz * scale).rgb;
    float3 cz = sampleBindless(texIdx, SAMPLER_REPEAT, worldPos.xy * scale).rgb;
    return cx * blendW.x + cy * blendW.y + cz * blendW.z;
}

float4 PSMain(RanchWorldVSOut input) : SV_Target0 {
    RanchMatData mat = gRanchMats[input.matIdx];

    float3 N = normalize(input.worldNrm);
    float3 V = normalize(gScene.cameraPosTime.xyz - input.worldPos);

    float3 albedo;
    if (mat.flags.x > 0.5f) {
        // SR/Paintlight/Triplanar Topper & Topper Only
        float3 w = pow(abs(N), 4.0f);
        w /= max(w.x + w.y + w.z, 1e-5f);

        float noiseMask   = sampleTriplanar(mat.noiseTexIdx, input.worldPos, w, mat.scales1.x).r;
        float topperDepth = sampleTriplanar(mat.depthTexIdx, input.worldPos, w, mat.scales1.y).r;

        float3 topMain   = sampleTriplanar(mat.topperMainTexIdx,   input.worldPos, w, mat.scales0.z);
        float3 topDetail = sampleTriplanar(mat.topperDetailTexIdx, input.worldPos, w, mat.scales0.w);
        float3 topperCol = lerp(topMain, topDetail, saturate(noiseMask * 0.65f));

        if (mat.flags.y > 0.5f) {
            albedo = topperCol;
        } else {
            float3 baseMain   = sampleTriplanar(mat.primaryTexIdx, input.worldPos, w, mat.scales0.x);
            float3 baseDetail = sampleTriplanar(mat.detailTexIdx,  input.worldPos, w, mat.scales0.x * 0.9f);
            float3 baseCol    = lerp(baseMain, baseDetail, saturate(noiseMask * 0.55f));
            float  upMask     = saturate((N.y - (1.0f - mat.scales1.z)) * 3.5f + (topperDepth - 0.5f) * mat.scales1.w);
            albedo = lerp(baseCol, topperCol, smoothstep(0.15f, 0.85f, upMask));
        }

        float vcLuma = dot(input.color.rgb, float3(0.299f, 0.587f, 0.114f));
        albedo *= lerp(0.84f, 1.06f, saturate(vcLuma));
        albedo *= lerp(0.88f, 1.08f, topperDepth);
    } else {
        // Standard Ranch architecture, Corral, House, Trees, Props
        float4 texSample = sampleBindless(mat.primaryTexIdx, SAMPLER_REPEAT, input.uv0 * mat.scales0.xy);
        if (mat.flags.z > 0.0f && texSample.a < mat.flags.z) {
            discard;
        }
        albedo = texSample.rgb * mat.baseColor.rgb;
        float vcLuma = dot(input.color.rgb, float3(0.299f, 0.587f, 0.114f));
        albedo *= lerp(0.85f, 1.05f, saturate(vcLuma));
    }

    // Stylized Ranch Sunlight + Hemispheric Sky/Ground lighting (Gamma space)
    float3 L = normalize(gScene.sunDirIntensity.xyz);
    float  NdotL = dot(N, L);
    float  halfLambert = saturate(NdotL * 0.5f + 0.5f);
    float  sunTerm = smoothstep(0.20f, 0.85f, halfLambert) * gScene.sunDirIntensity.w;

    float  hemiT = saturate(N.y * 0.5f + 0.5f);
    float3 hemiAmbient = lerp(mat.rampLower.rgb, gScene.ambientSky.rgb, hemiT);
    float3 lighting = hemiAmbient * 0.78f + gScene.sunColor.rgb * sunTerm * 0.62f;

    float rim = pow(saturate(1.0f - saturate(dot(N, V))), 3.0f) * 0.12f;
    float3 finalGamma = albedo * lighting + gScene.ambientSky.rgb * rim * 0.30f;

    // Soft atmospheric distance fog matching level3 RenderSettings
    float dist = length(gScene.cameraPosTime.xyz - input.worldPos);
    float fogFactor = saturate((dist - 55.0f) / 140.0f) * 0.55f;
    finalGamma = lerp(finalGamma, gScene.fogColor.rgb, fogFactor);

    return float4(srgbToLinear(finalGamma), 1.0f);
}
