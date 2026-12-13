#include "common.hlsli"

struct EnvVSOut {
    float4 position : SV_Position;
    float3 worldPos : TEXCOORD0;
    float3 worldNrm : TEXCOORD1;
    float2 uv0      : TEXCOORD2;
    float4 color    : COLOR0;
};

float3 sampleTriplanar(uint texIdx, float3 worldPos, float3 blendWeights, float scale) {
    float3 cx = sampleBindless(texIdx, SAMPLER_REPEAT, worldPos.zy * scale).rgb;
    float3 cy = sampleBindless(texIdx, SAMPLER_REPEAT, worldPos.xz * scale).rgb;
    float3 cz = sampleBindless(texIdx, SAMPLER_REPEAT, worldPos.xy * scale).rgb;
    return cx * blendWeights.x + cy * blendWeights.y + cz * blendWeights.z;
}

// Ranch environment shader implementing SR/Paintlight/Triplanar Topper & Topper Only:
// World-space triplanar projection + upward-facing grass/sand topper + noise detail +
// Vertex Colors RGBA + hemispheric & sun lighting (in Gamma space -> sRGBToLinear).
float4 PSMain(EnvVSOut input) : SV_Target0 {
    EnvMat mat = gEnvMats[gPush.matIdx];

    float3 N = normalize(input.worldNrm);
    float3 V = normalize(gScene.cameraPosTime.xyz - input.worldPos);

    // Sharp triplanar axis weights
    float3 w = pow(abs(N), 4.0f);
    w /= max(w.x + w.y + w.z, 1e-5f);

    float noiseMask = sampleTriplanar(mat.noiseMaskTexIdx, input.worldPos, w, mat.texScales1.x).r;
    float topperDepth = sampleTriplanar(mat.topperDepthTexIdx, input.worldPos, w, mat.texScales1.y).r;

    // Topper (grass/sand on upward-facing surfaces)
    float3 topMain   = sampleTriplanar(mat.topperMainTexIdx,   input.worldPos, w, mat.texScales0.z);
    float3 topDetail = sampleTriplanar(mat.topperDetailTexIdx, input.worldPos, w, mat.texScales0.w);
    float3 topperCol = lerp(topMain, topDetail, saturate(noiseMask * 0.65f));

    float3 albedo;
    if (mat.flags.x > 0.5f) {
        // SR/Paintlight/Triplanar Topper Only (e.g., objGrassReef01)
        albedo = topperCol;
    } else {
        // SR/Paintlight/Triplanar Topper (e.g., envReefRocky01)
        float3 baseMain   = sampleTriplanar(mat.primaryTexIdx, input.worldPos, w, mat.texScales0.x);
        float3 baseDetail = sampleTriplanar(mat.detailTexIdx,  input.worldPos, w, mat.texScales0.y);
        float3 baseCol    = lerp(baseMain, baseDetail, saturate(noiseMask * 0.55f));

        float upMask = saturate((N.y - (1.0f - mat.texScales1.z)) * 3.5f + (topperDepth - 0.5f) * mat.texScales1.w);
        albedo = lerp(baseCol, topperCol, smoothstep(0.15f, 0.85f, upMask));
    }

    // In Slime Rancher's Triplanar Topper shaders, Vertex Color RGB encodes painter/blend
    // tint & AO rather than raw red-channel albedo multiplication; use subtle AO/tint lift.
    float vcLuma = dot(input.color.rgb, float3(0.299f, 0.587f, 0.114f));
    albedo *= lerp(0.82f, 1.06f, saturate(vcLuma));

    // Subtle painterly depth variation from topperDepth
    albedo *= lerp(0.88f, 1.08f, topperDepth);

    // Stylized Ranch Sun + Hemispheric Sky/Ground lighting (Gamma space)
    float3 L = normalize(gScene.sunDirIntensity.xyz);
    float  NdotL = dot(N, L);
    float  halfLambert = saturate(NdotL * 0.5f + 0.5f);
    float  sunTerm = smoothstep(0.20f, 0.85f, halfLambert) * gScene.sunDirIntensity.w;

    float  hemiT = saturate(N.y * 0.5f + 0.5f);
    float3 hemiAmbient = lerp(mat.rampLower.rgb, gScene.ambientSky.rgb, hemiT);

    float3 lighting = hemiAmbient * 0.78f + gScene.sunColor.rgb * sunTerm * 0.62f;

    // Soft painterly rim light on terrain/rocks
    float rim = pow(saturate(1.0f - dot(N, V)), 3.0f) * 0.14f;
    float3 finalGamma = albedo * lighting + gScene.ambientSky.rgb * rim * 0.35f;

    // Soft grounded contact AO shadow directly under the Pink & Tabby slimes
    float dPink  = length(input.worldPos.xz - float2(-0.66f, -0.04f));
    float dTabby = length(input.worldPos.xz - float2( 0.64f, -0.04f));
    float shadowPink  = lerp(0.52f, 1.0f, smoothstep(0.18f, 0.68f, dPink));
    float shadowTabby = lerp(0.52f, 1.0f, smoothstep(0.18f, 0.68f, dTabby));
    finalGamma *= min(shadowPink, shadowTabby);

    return float4(srgbToLinear(finalGamma), 1.0f);
}
