#include <metal_stdlib>
using namespace metal;

/// Matches `Uniforms`, `Dot` and `Line` in PreviewScene.swift.
struct View { float4 right, down, ahead; float2 focal, center, size; float width; };
struct Dot { float4 position, color; };
struct Line { float4 from, to, color; };

constant float nearest = 0.02f;

static float3 seen(constant View& v, float4 p) { return float3(dot(v.right, p), dot(v.down, p), dot(v.ahead, p)); }
static float2 pixel(constant View& v, float3 p) { return v.focal * p.xy / p.z + v.center; }
static float2 clip(constant View& v, float2 pixel) { return (pixel / v.size * 2 - 1) * float2(1, -1); }

struct DotOut { float4 position [[position]]; float4 color; float size [[point_size]]; };

vertex DotOut dotVertex(constant View& v [[buffer(0)]], device const Dot* dots [[buffer(1)]], uint id [[vertex_id]]) {
    float3 p = seen(v, dots[id].position);
    if (p.z < nearest) return { float4(2, 2, 0, 1), 0, 1 };
    return { float4(clip(v, pixel(v, p)), nearest / p.z, 1), dots[id].color, v.width * 1.6f };
}

fragment float4 dotFragment(DotOut in [[stage_in]]) { return in.color; }

struct LineOut { float4 position [[position]]; float4 color; };

vertex LineOut lineVertex(constant View& v [[buffer(0)]], device const Line* lines [[buffer(1)]], uint corner [[vertex_id]], uint id [[instance_id]]) {
    float3 a = seen(v, lines[id].from), b = seen(v, lines[id].to);
    if (a.z < nearest && b.z < nearest) return { float4(2, 2, 0, 1), 0 };
    if (a.z < nearest) a = mix(a, b, (nearest - a.z) / (b.z - a.z));
    if (b.z < nearest) b = mix(b, a, (nearest - b.z) / (a.z - b.z));
    float2 from = pixel(v, a), to = pixel(v, b), along = to - from;
    along = length(along) > 1e-3f ? normalize(along) : float2(1, 0);
    float2 at = (corner & 1 ? to : from) + float2(-along.y, along.x) * (corner & 2 ? 0.5f : -0.5f) * v.width;
    return { float4(clip(v, at), 0.5f, 1), lines[id].color };
}

fragment float4 lineFragment(LineOut in [[stage_in]]) { return in.color; }
