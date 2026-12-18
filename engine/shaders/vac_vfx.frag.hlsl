[[vk::binding(0, 0)]] SamplerState gSamplers[2];
[[vk::binding(1, 0)]] Texture2D    gTextures[1024];

static const uint SAMPLER_REPEAT = 0u;
static const uint SAMPLER_CLAMP  = 1u;

struct VacUniforms {
    float4x4 viewProj;
    float4x4 model;
    float4x4 normalMat;
    float4   sunDirIntensity;
    float4   sunColor;
    float4   ambientSky;
    float4   ammoColorGlow;
    float4   animParams;       // x = time, y = spiralColor, z = vacAlpha [0..1], w = shootKick
    float4   recolorDark[8];
    float4   recolorLit[8];
    float4x4 boneDeltas[5];
    uint     maskTexIdx;
    uint     normalTexIdx;
    uint     aoTexIdx;
    uint     overrideTexIdx;
    uint     glowRampTexIdx;
    uint     glassDetailIdx;
    uint     glassNormalIdx;
    uint     glassMatcapIdx;
    uint     dialFaceTexIdx;
    uint     dialArrowTexIdx;
    uint     dialScanlinesIdx;
    uint     dialWideLinesIdx;
    uint     coneTurbTexIdx;
    uint     coneRampTexIdx;
    uint     padTex0;
    uint     padTex1;
};
[[vk::binding(0, 1)]] ConstantBuffer<VacUniforms> gVac;

struct VacVfxVSOut {
    float4 position : SV_Position;
    float2 uv0_u    : TEXCOORD0;
    float2 uv1_u    : TEXCOORD1;
    float3 worldNrm : TEXCOORD2;
};

float3 srgbToLinear(float3 srgb) {
    float3 c  = saturate(srgb);
    float3 lo = c / 12.92f;
    float3 hi = pow((c + 0.055f) / 1.055f, 2.4f);
    return lerp(hi, lo, step(c, 0.04045f));
}

float4 PSMain(VacVfxVSOut input) : SV_Target0 {
    float t        = gVac.animParams.x;
    float alphaCtl = saturate(gVac.animParams.z);

    // Exact Steam `SR/FX/Vac Cone` DXBC pixel shader (lines 105-130)
    float denom   = 1.0f - alphaCtl;
    float envFade = (denom <= 1.0e-5f)
        ? 1.0f
        : saturate(((input.uv0_u.y - alphaCtl) * -6.0f) / denom + 1.0f);

    float2 uvA_u = input.uv0_u + float2( t * 1.0f, t * 0.50f);
    float2 uvB_u = (input.uv1_u + float2(-t * 1.0f, t * 0.25f)) * float2(0.75f, 1.50f);

    float  tA    = gTextures[NonUniformResourceIndex(gVac.coneTurbTexIdx)]
                       .Sample(gSamplers[SAMPLER_REPEAT], float2(uvA_u.x, 1.0f - uvA_u.y)).r;
    float  tB    = gTextures[NonUniformResourceIndex(gVac.coneTurbTexIdx)]
                       .Sample(gSamplers[SAMPLER_REPEAT], float2(uvB_u.x, 1.0f - uvB_u.y)).r;

    float  invY  = 1.0f - input.uv0_u.y;
    float  wRaw  = envFade * (2.0f * invY) * (tA + tB);
    float  tipF  = saturate(input.uv0_u.y * 15.0f);
    float  alpha = saturate((tipF * 0.75f + 0.25f) * wRaw);
    if (alpha < 0.5f) discard;

    float  colT  = invY * alpha + (0.5f - tipF * 0.5f);
    float3 srgb  = float3(0.507353f, 0.775761f, 1.0f) + colT * float3(0.492647f, 0.224239f, 0.0f);
    return float4(srgbToLinear(saturate(srgb)), alpha * alphaCtl);
}
