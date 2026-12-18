[[vk::binding(0, 0)]] SamplerState gSamplers[2];
[[vk::binding(1, 0)]] Texture2D    gTextures[1024];

static const uint SAMPLER_CLAMP = 1u;

struct HudVSOut {
    float4 position : SV_Position;
    float2 uv       : TEXCOORD0;
    float4 color    : COLOR0;
    nointerpolation uint texIdx : TEXCOORD1;
    nointerpolation uint flags  : TEXCOORD2;
};

float3 srgbToLinear(float3 srgb) {
    float3 c  = saturate(srgb);
    float3 lo = c / 12.92f;
    float3 hi = pow((c + 0.055f) / 1.055f, 2.4f);
    return lerp(hi, lo, step(c, 0.04045f));
}

float4 PSMain(HudVSOut input) : SV_Target0 {
    float4 tex = gTextures[NonUniformResourceIndex(input.texIdx)].Sample(gSamplers[SAMPLER_CLAMP], input.uv);
    float4 outSrgb;
    if ((input.flags & 1u) != 0u) {
        // Font atlas glyph: crisp alpha mask tinted by vertex color
        outSrgb = float4(input.color.rgb, tex.a * input.color.a);
    } else {
        outSrgb = tex * input.color;
    }
    if (outSrgb.a <= 0.004f) discard;
    return float4(srgbToLinear(outSrgb.rgb), outSrgb.a);
}
