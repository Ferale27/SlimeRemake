#include "common.hlsli"

struct RanchInstanceData {
    float4x4 model;
    float4x4 normalMat;
    uint     matIdx;
    uint     pad0;
    uint     pad1;
    uint     pad2;
};

struct RanchMatHeader {
    float4 baseColor;
    float4 rampUpper;
    float4 rampLower;
    float4 scales0;
    float4 scales1;
    float4 flags;      // isTriplanar, isTopperOnly, alphaCutoff, matMode
    float4 extraFlags;
    uint   texIdx[8];
    float4 recolorDark[8];
    float4 recolorLit[8];
};

[[vk::binding(5, 1)]] StructuredBuffer<RanchInstanceData> gRanchInstances;
[[vk::binding(6, 1)]] StructuredBuffer<RanchMatHeader>    gRanchMatsVS;

struct RanchWorldVSOut {
    float4 position : SV_Position;
    float3 worldPos : TEXCOORD0;
    float3 worldNrm : TEXCOORD1;
    float2 uv0      : TEXCOORD2;
    float2 uv1      : TEXCOORD4;
    float3 worldT   : TEXCOORD5;
    float3 worldB   : TEXCOORD6;
    float4 color    : COLOR0;
    nointerpolation uint matIdx : TEXCOORD3;
};

struct RanchVSInput {
    [[vk::location(0)]] float3 pos     : POSITION;
    [[vk::location(1)]] float3 normal  : NORMAL;
    [[vk::location(2)]] float4 tangent : TANGENT;
    [[vk::location(3)]] float2 uv0     : TEXCOORD0;
    [[vk::location(4)]] float2 uv1     : TEXCOORD1;
    [[vk::location(5)]] float4 color   : COLOR0;
};

RanchWorldVSOut VSMain(RanchVSInput v, uint instanceId : SV_InstanceID) {
    RanchInstanceData inst = gRanchInstances[instanceId];

    float4 wp = mul(inst.model, float4(v.pos, 1.0f));

    // Gentle breeze animation:
    // - Cutout grass tufts (flags.z > 0.05): taller blade sway from root to tip
    // - Tree leaf canopies (matMode == 3): very subtle whole-canopy rustle
    float4 mFlags = gRanchMatsVS[inst.matIdx].flags;
    if (mFlags.z > 0.05f) {
        float t      = gScene.cameraPosTime.w;
        float height = saturate(max(v.pos.y, 0.0f) * 1.15f);
        float phase  = wp.x * 0.65f + wp.z * 0.55f + t * 2.15f;
        float gust   = sin(phase) + 0.35f * sin(phase * 2.3f + 1.1f);
        wp.x += gust * 0.055f * height;
        wp.z += cos(phase * 0.85f) * 0.040f * height;
    } else if (abs(mFlags.w - 3.0f) < 0.25f) {
        float t     = gScene.cameraPosTime.w;
        float phase = wp.x * 0.45f + wp.z * 0.40f + wp.y * 0.30f + t * 1.65f;
        wp.x += sin(phase) * 0.022f;
        wp.z += cos(phase * 0.85f) * 0.018f;
    }

    float3 wn = normalize(mul((float3x3)inst.normalMat, v.normal));
    float3 wt = mul((float3x3)inst.model, v.tangent.xyz);
    float  wtLen = length(wt);
    wt = (wtLen > 1e-5f) ? (wt / wtLen) : normalize(abs(wn.y) < 0.99f ? cross(float3(0,1,0), wn) : cross(float3(1,0,0), wn));
    wt = normalize(wt - wn * dot(wn, wt));
    float3 wb = cross(wn, wt) * (v.tangent.w < 0.0f ? -1.0f : 1.0f);

    RanchWorldVSOut o;
    o.position = mul(gScene.viewProj, wp);
    o.worldPos = wp.xyz;
    o.worldNrm = wn;
    o.uv0      = v.uv0;
    o.uv1      = v.uv1;
    o.worldT   = wt;
    o.worldB   = wb;
    o.color    = v.color;
    o.matIdx   = inst.matIdx;
    return o;
}
