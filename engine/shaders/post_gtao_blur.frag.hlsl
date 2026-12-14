[[vk::binding(0, 0)]] Texture2D<float> gAoRaw;
[[vk::binding(1, 0)]] Texture2D<float> gDepth;
[[vk::binding(2, 0)]] SamplerState     gLinearClamp;

struct PostPush {
    float4 p0; // x=invW, y=invH, z=zNear, w=zFar
    float4 p1;
};
[[vk::push_constant]] PostPush gPc;

struct FSIn {
    float4 position : SV_Position;
    float2 uv       : TEXCOORD0;
};

float linearizeDepth(float d) {
    return (gPc.p0.z * gPc.p0.w) / max(gPc.p0.w - d * (gPc.p0.w - gPc.p0.z), 1e-5f);
}

float PSMain(FSIn input) : SV_Target0 {
    float dC = gDepth.SampleLevel(gLinearClamp, input.uv, 0.0f).r;
    if (dC >= 0.9998f) return 1.0f;

    float  zC  = linearizeDepth(dC);
    float2 tx  = gPc.p0.xy;
    float  sum = 0.0f;
    float  wSum = 0.0f;

    // 5x5 depth-aware cross-bilateral filter eliminates IGN grain while preserving crisp edges
    [unroll]
    for (int y = -2; y <= 2; ++y) {
        [unroll]
        for (int x = -2; x <= 2; ++x) {
            float2 suv = input.uv + float2(float(x), float(y)) * tx;
            float  ao  = gAoRaw.SampleLevel(gLinearClamp, suv, 0.0f).r;
            float  zS  = linearizeDepth(gDepth.SampleLevel(gLinearClamp, suv, 0.0f).r);

            float spatialW = exp(-float(x * x + y * y) * 0.22f);
            float depthW   = exp(-abs(zS - zC) * (3.5f / max(zC * 0.15f, 0.25f)));
            float w        = spatialW * depthW;
            sum  += ao * w;
            wSum += w;
        }
    }

    return sum / max(wSum, 1e-5f);
}
