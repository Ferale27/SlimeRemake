struct ParticleVSOut {
    float4 position : SV_Position;
    float2 quadUv   : TEXCOORD0;
    float4 color    : COLOR0;
};

float4 PSMain(ParticleVSOut input) : SV_Target0 {
    float r2   = dot(input.quadUv, input.quadUv);
    if (r2 > 1.0f) {
        discard;
    }
    float glow = exp(-r2 * 4.2f) * (1.0f - r2);
    float3 rgb = input.color.rgb * (glow * input.color.a);
    return float4(rgb, 1.0f);
}
