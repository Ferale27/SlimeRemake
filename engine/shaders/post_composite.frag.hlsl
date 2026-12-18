[[vk::binding(0, 0)]] Texture2D<float4> gHdrColor;
[[vk::binding(1, 0)]] Texture2D<float>  gAoBlur;
[[vk::binding(2, 0)]] Texture2D<float4> gBloom;
[[vk::binding(3, 0)]] SamplerState      gLinearClamp;

struct PostPush {
    float4 p0; // x=bloomStrength, y=aoStrength, z=exposure
    float4 p1;
};
[[vk::push_constant]] PostPush gPc;

struct FSIn {
    float4 position : SV_Position;
    float2 uv       : TEXCOORD0;
};

// Stylized soft-shoulder roll-off: preserves exact Slime Rancher SDR colors below 0.85
// while smoothly compressing bright HDR highlights (>1.0) without harsh clipping or hue desaturation!
float3 stylizedRollOff(float3 x) {
    float peak = max(x.r, max(x.g, x.b));
    if (peak <= 0.85f) {
        return x;
    }
    float over      = peak - 0.85f;
    float newPeak   = 0.85f + 0.15f * (over / (over + 0.35f));
    return x * (newPeak / peak);
}

float4 PSMain(FSIn input) : SV_Target0 {
    float3 hdr   = gHdrColor.SampleLevel(gLinearClamp, input.uv, 0.0f).rgb;
    float  ao    = gAoBlur.SampleLevel(gLinearClamp, input.uv, 0.0f).r;
    float3 bloom = gBloom.SampleLevel(gLinearClamp, input.uv, 0.0f).rgb;

    // Soft colored ambient occlusion (warmer shadows rather than flat black)
    float  aoFactor = lerp(1.0f, ao, gPc.p0.y);
    float3 aoTint   = lerp(float3(0.92f, 0.85f, 0.86f), float3(1.0f, 1.0f, 1.0f), aoFactor);
    float3 col      = hdr * aoFactor * aoTint + bloom * gPc.p0.x;

    col *= gPc.p0.z;
    col = stylizedRollOff(max(col, float3(0.0f, 0.0f, 0.0f)));

    // Subtle Slime Rancher stylized color grading: gentle warm-highlight / cool-shadow split + vibrance
    float luma = dot(col, float3(0.2126f, 0.7152f, 0.0722f));
    float3 gradeTint = lerp(float3(0.97f, 0.96f, 1.03f), float3(1.03f, 1.00f, 0.96f), smoothstep(0.08f, 0.75f, luma));
    col *= gradeTint;
    col = lerp(float3(luma, luma, luma), col, 1.06f);

    // Very subtle framing vignette (~5.5% at corners)
    float2 vPos = input.uv * 2.0f - 1.0f;
    float  vig  = 1.0f - dot(vPos, vPos) * 0.032f;
    col = max(col * vig, float3(0.0f, 0.0f, 0.0f));

    return float4(col, 1.0f);
}
