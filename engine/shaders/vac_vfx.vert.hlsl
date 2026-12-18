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

struct VacVfxVSIn {
    [[vk::location(0)]] float3 pos    : POSITION;
    [[vk::location(1)]] float3 normal : NORMAL;
    [[vk::location(3)]] float2 uv0    : TEXCOORD0;
    [[vk::location(4)]] float2 uv1    : TEXCOORD1;
};

struct VacVfxVSOut {
    float4 position : SV_Position;
    float2 uv0_u    : TEXCOORD0;
    float2 uv1_u    : TEXCOORD1;
    float3 worldNrm : TEXCOORD2;
};

VacVfxVSOut VSMain(VacVfxVSIn input) {
    VacVfxVSOut o;
    float  t     = gVac.animParams.x;
    float2 uv0_u = float2(input.uv0.x, 1.0f - input.uv0.y);
    float2 uv1_u = float2(input.uv1.x, 1.0f - input.uv1.y);

    // Exact Steam `SR/FX/Vac Cone` DXBC vertex wave displacement (`vac_rampwave.png`, lines 44-54)
    // Material: _WaveSpeed = 0.667, _WaveStrength = -0.5, _WaveRamp_ST = (1, 3, 0, 0)
    float2 rampUv_u = (uv0_u + float2(0.0f, t * 0.5f)) * 0.667f * float2(1.0f, 3.0f);
    float  waveS    = gTextures[NonUniformResourceIndex(gVac.coneRampTexIdx)]
                          .SampleLevel(gSamplers[SAMPLER_REPEAT], float2(rampUv_u.x, 1.0f - rampUv_u.y), 0.0f).r;
    float3 disp     = input.normal * (waveS * -0.5f * uv0_u.y + (uv0_u.y * 0.20f - 0.10f));
    float3 p        = input.pos + disp;

    float4 wp   = mul(gVac.model, float4(p, 1.0f));
    o.position  = mul(gVac.viewProj, wp);
    o.uv0_u     = uv0_u;
    o.uv1_u     = uv1_u;
    o.worldNrm  = normalize(mul((float3x3)gVac.normalMat, input.normal));
    return o;
}
