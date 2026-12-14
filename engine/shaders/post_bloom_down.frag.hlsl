[[vk::binding(0, 0)]] Texture2D<float4> gSrc;
[[vk::binding(1, 0)]] SamplerState      gLinearClamp;

struct PostPush {
    float4 p0; // x=invSrcW, y=invSrcH
    float4 p1;
};
[[vk::push_constant]] PostPush gPc;

struct FSIn {
    float4 position : SV_Position;
    float2 uv       : TEXCOORD0;
};

// Dual-Kawase 5-tap downsample (clean, wide, zero aliasing)
float4 PSMain(FSIn input) : SV_Target0 {
    float2 hp = gPc.p0.xy;
    float3 sum = gSrc.SampleLevel(gLinearClamp, input.uv, 0.0f).rgb * 4.0f;
    sum += gSrc.SampleLevel(gLinearClamp, input.uv - hp, 0.0f).rgb;
    sum += gSrc.SampleLevel(gLinearClamp, input.uv + hp, 0.0f).rgb;
    sum += gSrc.SampleLevel(gLinearClamp, input.uv + float2( hp.x, -hp.y), 0.0f).rgb;
    sum += gSrc.SampleLevel(gLinearClamp, input.uv + float2(-hp.x,  hp.y), 0.0f).rgb;
    return float4(sum * (1.0f / 8.0f), 1.0f);
}
