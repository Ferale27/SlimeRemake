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

    float  zC     = linearizeDepth(dC);
    float2 tx     = gPc.p0.xy;
    float  depthK = 3.5f / max(zC * 0.15f, 0.25f);
    float  sum    = 0.0f;
    float  wSum   = 0.0f;

    // Fast 3x3 depth-aware cross-bilateral filter (center tap reuses zC, rational depth falloff, zero exp()!)
    static const float kSpatial[3] = {1.0f, 0.72f, 0.52f};
    [unroll]
    for (int y = -1; y <= 1; ++y) {
        [unroll]
        for (int x = -1; x <= 1; ++x) {
            float2 suv = input.uv + float2(float(x), float(y)) * tx;
            float  ao  = gAoRaw.SampleLevel(gLinearClamp, suv, 0.0f).r;
            if (x == 0 && y == 0) {
                sum  += ao;
                wSum += 1.0f;
                continue;
            }
            float zS       = linearizeDepth(gDepth.SampleLevel(gLinearClamp, suv, 0.0f).r);
            float spatialW = kSpatial[abs(x) + abs(y)];
            float dz       = abs(zS - zC) * depthK;
            float depthW   = rcp(1.0f + dz * dz);
            float w        = spatialW * depthW;
            sum  += ao * w;
            wSum += w;
        }
    }

    return sum / max(wSum, 1e-5f);
}
