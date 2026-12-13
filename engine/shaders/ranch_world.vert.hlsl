#include "common.hlsli"

struct RanchInstanceData {
    float4x4 model;
    float4x4 normalMat;
    uint     matIdx;
    uint     pad0;
    uint     pad1;
    uint     pad2;
};

[[vk::binding(5, 1)]] StructuredBuffer<RanchInstanceData> gRanchInstances;

struct RanchWorldVSOut {
    float4 position : SV_Position;
    float3 worldPos : TEXCOORD0;
    float3 worldNrm : TEXCOORD1;
    float2 uv0      : TEXCOORD2;
    float4 color    : COLOR0;
    nointerpolation uint matIdx : TEXCOORD3;
};

struct RanchVSInput {
    [[vk::location(0)]] float3 pos    : POSITION;
    [[vk::location(1)]] float3 normal : NORMAL;
    [[vk::location(3)]] float2 uv0    : TEXCOORD0;
    [[vk::location(5)]] float4 color  : COLOR0;
};

RanchWorldVSOut VSMain(RanchVSInput v, uint instanceId : SV_InstanceID) {
    RanchInstanceData inst = gRanchInstances[instanceId];

    float4 wp = mul(inst.model, float4(v.pos, 1.0f));
    float3 wn = normalize(mul((float3x3)inst.normalMat, v.normal));

    RanchWorldVSOut o;
    o.position = mul(gScene.viewProj, wp);
    o.worldPos = wp.xyz;
    o.worldNrm = wn;
    o.uv0      = v.uv0;
    o.color    = v.color;
    o.matIdx   = inst.matIdx;
    return o;
}
