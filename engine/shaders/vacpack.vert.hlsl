// Bindless Descriptor Set (set = 0)
[[vk::binding(0, 0)]] SamplerState gSamplers[2];
[[vk::binding(1, 0)]] Texture2D    gTextures[1024];

static const uint SAMPLER_REPEAT = 0u;
static const uint SAMPLER_CLAMP  = 1u;

struct VacUniforms {
    float4x4 viewProj;
    float4x4 model;
    float4x4 normalMat;
    float4   sunDirIntensity;  // xyz = view-space sun dir, w = sunIntensity
    float4   sunColor;         // rgb = sunColor, w = ammoFullness [0..1]
    float4   ambientSky;       // rgb = ambientSky, w = 0
    float4   ammoColorGlow;    // rgb = selected slot ammo color, w = glowMultiplier
    float4   animParams;       // x = time, y = spiralColor (0.05 vac, 0.50 idle, 0.95 shoot), z = vacAlpha, w = shootKick
    float4   recolorDark[8];
    float4   recolorLit[8];
    float4x4 boneDeltas[5];    // Exact 5-bone GPU skinning deltas in Vulkan .smesh space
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

struct VacPushConstants {
    uint passKind; // 0 = body, 1 = glass outer, 2 = dial, 3 = world vac cone, 4 = glass inside
    uint pad0;
    uint pad1;
    uint pad2;
};
[[vk::push_constant]] VacPushConstants gPc;

struct VacVSIn {
    [[vk::location(0)]] float3 pos     : POSITION;
    [[vk::location(1)]] float3 normal  : NORMAL;
    [[vk::location(2)]] float4 tangent : TANGENT;
    [[vk::location(3)]] float2 uv0     : TEXCOORD0;
    [[vk::location(5)]] float4 color   : COLOR0;
};

struct VacVSOut {
    float4 position : SV_Position;
    float3 viewPos  : TEXCOORD0;
    float3 viewNrm  : TEXCOORD1;
    float4 viewTan  : TEXCOORD2;
    float2 uv0      : TEXCOORD3;
};

VacVSOut VSMain(VacVSIn input) {
    VacVSOut o;
    float3 localPos = input.pos;
    float3 localNrm = input.normal;
    float3 localTan = input.tangent.xyz;

    // Exact 5-bone GPU skinning for `vac_body.smesh` (bone_barrel, bone_handle, bone_spiral, bone_trigger, bone_vac)
    if (gPc.passKind == 0u) {
        uint boneIdx = min((uint)(input.color.r + 0.5f), 4u);
        float4x4 bMat = gVac.boneDeltas[boneIdx];
        localPos = mul(bMat, float4(localPos, 1.0f)).xyz;
        float3x3 m3 = (float3x3)bMat;
        // Exact cofactor matrix handles non-uniform barrel squash-and-stretch normals cleanly
        float3x3 nrmMat = float3x3(
            cross(m3[1], m3[2]),
            cross(m3[2], m3[0]),
            cross(m3[0], m3[1])
        );
        localNrm = normalize(mul(nrmMat, localNrm));
        localTan = normalize(mul(m3, localTan));
    }

    // Exact Steam `SR/Actor, Vac (Glass, Inside)` DXBC (line 238 & 250):
    // shrink inner glass shell by -0.0005 along normal and flip normal inward
    if (gPc.passKind == 4u) {
        localPos += input.normal * -0.0005f;
        localNrm  = -input.normal;
    }

    float4 vp   = mul(gVac.model, float4(localPos, 1.0f));
    o.position  = mul(gVac.viewProj, vp);
    o.viewPos   = vp.xyz;
    o.viewNrm   = normalize(mul((float3x3)gVac.normalMat, localNrm));
    o.viewTan   = float4(normalize(mul((float3x3)gVac.model, localTan)), input.tangent.w);
    o.uv0       = input.uv0;
    return o;
}
