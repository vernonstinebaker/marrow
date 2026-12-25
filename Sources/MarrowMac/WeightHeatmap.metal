#include <metal_stdlib>
using namespace metal;

struct HeatmapUniforms {
    uint width;
    uint height;
    uint colormap;        // 0 = copper/cobalt bipolar, 1 = inferno magnitude, 2 = viridis, 3 = outlier spotlight
    uint isDark;          // 1 = dark anodized graphite, 0 = light archival paper
    float maxAbs;
    float outlierSigma;   // threshold in absolute value
    float zoom;
    float pad;
    float2 pan;           // normalized UV offset
    float2 hoverUV;       // -1 when inactive
    float2 viewSize;
};

struct VertexOut {
    float4 position [[position]];
    float2 uv;
};

vertex VertexOut marrow_quad_vertex(uint vid [[vertex_id]]) {
    constexpr float2 pos[4] = {
        float2(-1.0, -1.0),
        float2( 1.0, -1.0),
        float2(-1.0,  1.0),
        float2( 1.0,  1.0)
    };
    constexpr float2 uvs[4] = {
        float2(0.0, 1.0),
        float2(1.0, 1.0),
        float2(0.0, 0.0),
        float2(1.0, 0.0)
    };
    VertexOut out;
    out.position = float4(pos[vid], 0.0, 1.0);
    out.uv = uvs[vid];
    return out;
}

inline float3 rampInferno(float t) {
    t = clamp(t, 0.0f, 1.0f);
    float3 c0 = float3(0.04, 0.04, 0.08);
    float3 c1 = float3(0.35, 0.10, 0.25);
    float3 c2 = float3(0.76, 0.28, 0.16);
    float3 c3 = float3(0.96, 0.63, 0.16);
    float3 c4 = float3(0.99, 0.94, 0.62);
    if (t < 0.25) return mix(c0, c1, t * 4.0);
    if (t < 0.50) return mix(c1, c2, (t - 0.25) * 4.0);
    if (t < 0.75) return mix(c2, c3, (t - 0.50) * 4.0);
    return mix(c3, c4, (t - 0.75) * 4.0);
}

inline float3 rampViridis(float t) {
    t = clamp(t, 0.0f, 1.0f);
    float3 c0 = float3(0.10, 0.09, 0.24);
    float3 c1 = float3(0.16, 0.34, 0.50);
    float3 c2 = float3(0.13, 0.56, 0.53);
    float3 c3 = float3(0.45, 0.76, 0.32);
    float3 c4 = float3(0.97, 0.89, 0.22);
    if (t < 0.25) return mix(c0, c1, t * 4.0);
    if (t < 0.50) return mix(c1, c2, (t - 0.25) * 4.0);
    if (t < 0.75) return mix(c2, c3, (t - 0.50) * 4.0);
    return mix(c3, c4, (t - 0.75) * 4.0);
}

inline float3 mapColor(float w, constant HeatmapUniforms& u) {
    float denom = max(u.maxAbs, 1e-6f);
    float norm = clamp(w / denom, -1.0f, 1.0f);
    float mag = abs(norm);

    if (u.colormap == 1) {
        return rampInferno(pow(mag, 0.62f));
    } else if (u.colormap == 2) {
        return rampViridis(pow(mag, 0.65f));
    } else if (u.colormap == 3) {
        // Outlier spotlight: quiet neutral slate/paper for normal weights, amber > 0.6*thresh, vermilion >= thresh
        float3 base = u.isDark == 1 ? float3(0.11, 0.12, 0.145) : float3(0.91, 0.90, 0.87);
        float3 mild = u.isDark == 1 ? float3(0.24, 0.27, 0.34) : float3(0.75, 0.74, 0.70);
        float aw = abs(w);
        float ratio = aw / max(u.outlierSigma, 1e-5f);
        float3 col = mix(base, mild, clamp(ratio * 0.9f, 0.0f, 1.0f));
        if (ratio > 0.60f) {
            col = mix(col, float3(0.92, 0.58, 0.20), clamp((ratio - 0.60f) * 2.4f, 0.0f, 1.0f));
        }
        if (ratio >= 0.95f) {
            col = mix(col, float3(0.96, 0.26, 0.18), clamp((ratio - 0.95f) * 4.0f + 0.55f, 0.0f, 1.0f));
        }
        return col;
    }

    // Default 0: Precision Metrology Copper / Graphite-or-Paper / Cobalt bipolar diverging map
    float3 mid = u.isDark == 1 ? float3(0.105, 0.110, 0.128) : float3(0.945, 0.936, 0.912);
    float3 pos = u.isDark == 1 ? float3(0.92, 0.55, 0.22) : float3(0.76, 0.31, 0.05);
    float3 neg = u.isDark == 1 ? float3(0.26, 0.58, 0.94) : float3(0.10, 0.34, 0.68);
    float curve = u.isDark == 1 ? pow(mag, 0.66f) : pow(mag, 0.52f);
    float3 rgb = norm >= 0.0 ? mix(mid, pos, curve) : mix(mid, neg, curve);

    // Subtle vermilion tip for extreme spikes (> 78% of matrix peak)
    if (abs(w) > max(u.outlierSigma * 1.05f, u.maxAbs * 0.82f)) {
        rgb = mix(rgb, u.isDark == 1 ? float3(0.96, 0.27, 0.19) : float3(0.80, 0.16, 0.11), 0.78f);
    }
    return rgb;
}

fragment float4 marrow_quad_fragment(
    VertexOut in [[stage_in]],
    device const float* weights [[buffer(0)]],
    constant HeatmapUniforms& u [[buffer(1)]])
{
    float2 centered = (in.uv - 0.5f) / max(u.zoom, 0.25f) + 0.5f + u.pan;
    float3 bg = u.isDark == 1 ? float3(0.068, 0.072, 0.084) : float3(0.955, 0.946, 0.922);

    if (centered.x < 0.0f || centered.x >= 1.0f || centered.y < 0.0f || centered.y >= 1.0f) {
        return float4(bg, 1.0f);
    }

    float fx = centered.x * float(u.width);
    float fy = centered.y * float(u.height);
    uint cx = min(u.width - 1, uint(max(0.0f, fx)));
    uint cy = min(u.height - 1, uint(max(0.0f, fy)));
    float w = weights[cy * u.width + cx];

    float3 rgb = mapColor(w, u);

    // Subtle cell gridlines when zoomed in tightly enough that cells are >= 9px wide
    float pxPerCellX = (u.viewSize.x * u.zoom) / float(max(1u, u.width));
    float pxPerCellY = (u.viewSize.y * u.zoom) / float(max(1u, u.height));
    float cellMin = min(pxPerCellX, pxPerCellY);
    if (cellMin >= 9.0f) {
        float2 frac = fract(float2(fx, fy));
        float edge = min(min(frac.x, 1.0f - frac.x) * pxPerCellX, min(frac.y, 1.0f - frac.y) * pxPerCellY);
        if (edge < 0.9f) {
            float3 gridColor = u.isDark == 1 ? float3(0.04, 0.045, 0.055) : float3(0.84, 0.82, 0.78);
            rgb = mix(rgb, gridColor, smoothstep(0.9f, 0.0f, edge) * 0.45f);
        }
    }

    // Crisp hairline crosshair when hovering
    if (u.hoverUV.x >= 0.0f && u.hoverUV.y >= 0.0f) {
        float2 hCentered = (u.hoverUV - 0.5f) / max(u.zoom, 0.25f) + 0.5f + u.pan;
        float dx = abs(in.uv.x - u.hoverUV.x) * u.viewSize.x;
        float dy = abs(in.uv.y - u.hoverUV.y) * u.viewSize.y;
        float distLine = min(dx, dy);
        if (distLine < 0.75f) {
            float3 hair = u.isDark == 1 ? float3(1.0, 1.0, 1.0) : float3(0.08, 0.08, 0.08);
            rgb = mix(rgb, hair, 0.45f);
        }
        // Highlight hovered cell border
        uint hx = min(u.width - 1, uint(clamp(hCentered.x * float(u.width), 0.0f, float(u.width - 1))));
        uint hy = min(u.height - 1, uint(clamp(hCentered.y * float(u.height), 0.0f, float(u.height - 1))));
        if (cx == hx && cy == hy && cellMin >= 4.0f) {
            float2 frac = fract(float2(fx, fy));
            if (frac.x < 0.08f || frac.x > 0.92f || frac.y < 0.08f || frac.y > 0.92f) {
                rgb = float3(1.0, 1.0, 1.0);
            }
        }
    }

    // Optical reticle brackets at the corners of the matrix viewport
    float2 px = in.uv * u.viewSize;
    float pad = 12.0f;
    float arm = 14.0f;
    float thick = 1.25f;
    bool inCorner =
        ((abs(px.x - pad) < thick && px.y >= pad && px.y <= pad + arm) || (abs(px.y - pad) < thick && px.x >= pad && px.x <= pad + arm)) ||
        ((abs(px.x - (u.viewSize.x - pad)) < thick && px.y >= pad && px.y <= pad + arm) || (abs(px.y - pad) < thick && px.x >= u.viewSize.x - pad - arm && px.x <= u.viewSize.x - pad)) ||
        ((abs(px.x - pad) < thick && px.y >= u.viewSize.y - pad - arm && px.y <= u.viewSize.y - pad) || (abs(px.y - (u.viewSize.y - pad)) < thick && px.x >= pad && px.x <= pad + arm)) ||
        ((abs(px.x - (u.viewSize.x - pad)) < thick && px.y >= u.viewSize.y - pad - arm && px.y <= u.viewSize.y - pad) || (abs(px.y - (u.viewSize.y - pad)) < thick && px.x >= u.viewSize.x - pad - arm && px.x <= u.viewSize.x - pad));
    if (inCorner) {
        float3 ret = u.isDark == 1 ? float3(0.95, 0.94, 0.90) : float3(0.12, 0.12, 0.14);
        rgb = mix(rgb, ret, 0.55f);
    }

    return float4(rgb, 1.0f);
}
