[[vk::binding(0, 0)]] Texture2D<float4> gSrc;
[[vk::binding(1, 0)]] SamplerState      gLinearClamp;

struct PostPush {
    float4 p0; // x=invDstW, y=invDstH, z=radius
    float4 p1;
};
[[vk::push_constant]] PostPush gPc;

struct FSIn {
    float4 position : SV_Position;
    float2 uv       : TEXCOORD0;
};

// Dual-Kawase 8-tap tent upsample (blended additively onto next finer bloom mip)
float4 PSMain(FSIn input) : SV_Target0 {
    float2 d = gPc.p0.xy * gPc.p0.z;
    float3 sum = float3(0.0f, 0.0f, 0.0f);
    sum += gSrc.SampleLevel(gLinearClamp, input.uv + float2(-d.x * 2.0f, 0.0f), 0.0f).rgb;
    sum += gSrc.SampleLevel(gLinearClamp, input.uv + float2( d.x * 2.0f, 0.0f), 0.0f).rgb;
    sum += gSrc.SampleLevel(gLinearClamp, input.uv + float2(0.0f, -d.y * 2.0f), 0.0f).rgb;
    sum += gSrc.SampleLevel(gLinearClamp, input.uv + float2(0.0f,  d.y * 2.0f), 0.0f).rgb;

    sum += gSrc.SampleLevel(gLinearClamp, input.uv + float2(-d.x, -d.y), 0.0f).rgb * 2.0f;
    sum += gSrc.SampleLevel(gLinearClamp, input.uv + float2( d.x, -d.y), 0.0f).rgb * 2.0f;
    sum += gSrc.SampleLevel(gLinearClamp, input.uv + float2(-d.x,  d.y), 0.0f).rgb * 2.0f;
    sum += gSrc.SampleLevel(gLinearClamp, input.uv + float2( d.x,  d.y), 0.0f).rgb * 2.0f;
    return float4(sum * (1.0f / 12.0f), 1.0f);
}
