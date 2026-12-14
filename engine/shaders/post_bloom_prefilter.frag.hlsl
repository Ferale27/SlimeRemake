[[vk::binding(0, 0)]] Texture2D<float4> gHdrColor;
[[vk::binding(1, 0)]] SamplerState      gLinearClamp;

struct PostPush {
    float4 p0; // x=invW, y=invH, z=threshold, w=knee
    float4 p1;
};
[[vk::push_constant]] PostPush gPc;

struct FSIn {
    float4 position : SV_Position;
    float2 uv       : TEXCOORD0;
};

float3 softThreshold(float3 c, float threshold, float knee) {
    float br = max(c.r, max(c.g, c.b));
    float rq = clamp(br - threshold + knee, 0.0f, 2.0f * knee);
    rq = (rq * rq) / max(4.0f * knee, 1e-5f);
    float contrib = max(rq, br - threshold) / max(br, 1e-5f);
    return c * max(contrib, 0.0f);
}

float4 PSMain(FSIn input) : SV_Target0 {
    // Karis-weighted 4-tap box prefilter suppresses single-pixel specular fireflies
    float2 d = gPc.p0.xy;
    float3 c0 = gHdrColor.SampleLevel(gLinearClamp, input.uv + float2(-d.x, -d.y), 0.0f).rgb;
    float3 c1 = gHdrColor.SampleLevel(gLinearClamp, input.uv + float2( d.x, -d.y), 0.0f).rgb;
    float3 c2 = gHdrColor.SampleLevel(gLinearClamp, input.uv + float2(-d.x,  d.y), 0.0f).rgb;
    float3 c3 = gHdrColor.SampleLevel(gLinearClamp, input.uv + float2( d.x,  d.y), 0.0f).rgb;

    float w0 = 1.0f / (1.0f + max(c0.r, max(c0.g, c0.b)));
    float w1 = 1.0f / (1.0f + max(c1.r, max(c1.g, c1.b)));
    float w2 = 1.0f / (1.0f + max(c2.r, max(c2.g, c2.b)));
    float w3 = 1.0f / (1.0f + max(c3.r, max(c3.g, c3.b)));

    float3 avg = (c0 * w0 + c1 * w1 + c2 * w2 + c3 * w3) / max(w0 + w1 + w2 + w3, 1e-5f);
    float3 bright = softThreshold(avg, gPc.p0.z, gPc.p0.w);
    return float4(min(bright, float3(8.0f, 8.0f, 8.0f)), 1.0f);
}
