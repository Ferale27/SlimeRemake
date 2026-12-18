struct HudQuad {
    float4 rectPx; // x, y, w, h in pixels (top-left origin)
    float4 uvRect; // u0, v0, u1, v1
    float4 color;  // sRGB tint + alpha
    uint   texIdx;
    uint   flags;
    uint   pad0;
    uint   pad1;
};

[[vk::binding(0, 1)]] StructuredBuffer<HudQuad> gQuads;

struct HudPush {
    float invScreenW;
    float invScreenH;
    float pad0;
    float pad1;
};
[[vk::push_constant]] HudPush gPc;

struct HudVSOut {
    float4 position : SV_Position;
    float2 uv       : TEXCOORD0;
    float4 color    : COLOR0;
    nointerpolation uint texIdx : TEXCOORD1;
    nointerpolation uint flags  : TEXCOORD2;
};

HudVSOut VSMain(uint vid : SV_VertexID) {
    uint quadIdx   = vid / 6u;
    uint cornerIdx = vid % 6u;

    static const float2 CORNERS[6] = {
        float2(0.0f, 0.0f),
        float2(1.0f, 0.0f),
        float2(1.0f, 1.0f),
        float2(0.0f, 0.0f),
        float2(1.0f, 1.0f),
        float2(0.0f, 1.0f),
    };

    HudQuad q  = gQuads[quadIdx];
    float2  c  = CORNERS[cornerIdx];
    float2  px = q.rectPx.xy + c * q.rectPx.zw;
    float2  ndc;
    ndc.x = px.x * gPc.invScreenW * 2.0f - 1.0f;
    ndc.y = px.y * gPc.invScreenH * 2.0f - 1.0f;

    HudVSOut o;
    o.position = float4(ndc, 0.0f, 1.0f);
    o.uv       = lerp(q.uvRect.xy, q.uvRect.zw, c);
    o.color    = q.color;
    o.texIdx   = q.texIdx;
    o.flags    = q.flags;
    return o;
}
