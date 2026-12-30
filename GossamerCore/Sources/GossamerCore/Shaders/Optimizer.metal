// Turns the per-view sums of the backward pass into parameter gradients and applies one Adam step in place.

// The compiler leaves out what a kind of step doesn't need.
constant bool kMoving [[function_constant(0)]];
constant bool kCollectsStatistics [[function_constant(1)]]; // Only of the views that show colors, which come first
constant uint kDegree [[function_constant(2)]];

struct StepUniforms {
    float beta1, beta2, epsilon;
    float correction1, correction2; // 1 / (1 - beta1^step) and 1 / sqrt(1 - beta2^step)
    float positionRate, scaleRate, rotationRate, opacityRate, dcRate, restRate;
    float velocityRate, timeRate, durationRate;
    float shortestLogDuration, longestLogDuration;
    float scalePenalty, entropyPenalty;
    float fade, longestLogScale;
    uint views;
};

/// First moments follow the layout of the parameters. Second moments share one value per color.
struct Moment { packed_float3 position, logScale; packed_float4 rotation; float opacity; packed_float3 dc; };
struct Square { packed_float3 position, logScale; packed_float4 rotation; float opacity, dc; };
struct RestSquare { float c[kRestCoefficients]; };

struct DensityStatistics {
    float gradientSum, absoluteGradientSum; // Of the 2D mean, in units of half the image size
    uint views, everVisible;
    int momentStart;                        // Step at which the splat's moments started from zero
};

template <typename T>
static T change(constant StepUniforms& s, T g, thread T& m, thread T& v, T square) {
    m = s.beta1 * m + (1 - s.beta1) * g;
    v = s.beta2 * v + (1 - s.beta2) * square;
    return m * s.correction1 / (sqrt(v) * s.correction2 + s.epsilon);
}

/// Penalties skip the first moment, and are bounded because a rarely seen splat has tiny second moments.
template <typename T>
static T penalty(constant StepUniforms& s, T g, T v) {
    return clamp(g / (sqrt(v) * s.correction2 + s.epsilon), -10.0f, 10.0f);
}

kernel void adamStep(constant StepUniforms& s [[buffer(0)]], constant Uniforms* views [[buffer(1)]],
                     device Splat* splats [[buffer(2)]], device Rest* rest [[buffer(3)]],
                     device Moment* moments [[buffer(4)]], device Square* squares [[buffer(5)]],
                     device Rest* restMoments [[buffer(6)]], device RestSquare* restSquares [[buffer(7)]],
                     device DensityStatistics* statistics [[buffer(8)]], device const Projected* projected [[buffer(9)]],
                     device const Sums* sums [[buffer(10)]], device const uint* visibleCounts [[buffer(11)]],
                     device Motion* motion [[buffer(12), function_constant(kMoving)]],
                     device Motion* motionMoments [[buffer(13), function_constant(kMoving)]],
                     device Motion* motionSquares [[buffer(14), function_constant(kMoving)]],
                     uint i [[thread_position_in_grid]]) {
    const uint n = views[0].splatCount, coefficients = restCount(kDegree);
    Splat splat = splats[i];
    Motion path = { packed_float3(0), 0, 2 * kStill };
    if (kMoving) path = motion[i];
    SplatGradient total = {};
    MotionGradient totalMotion = {};
    float3 restGradient[kRestCoefficients];
    for (uint c = 0; c < coefficients; ++c) restGradient[c] = 0;
    float share = 0; // Sum over the views that see this splat of 1 / (splats seen)
    bool hasGradient = false;
    uint seen = 0;
    for (uint k = 0; k < s.views; ++k) {
        Projected flat = projected[k * n + i];
        if (flat.opacity == 0) continue;
        const bool isColor = views[k].nearness == 0;
        if (isColor) {
            share += 1.0f / visibleCounts[k];
            ++seen;
        }
        Sums sum = sums[k * n + i];
        if (kCollectsStatistics && isColor) {
            float2 half_ = float2(views[k].size) / 2;
            statistics[i].gradientSum += length(conicMatrix(flat) * float2(sum.ed) * half_);
            statistics[i].absoluteGradientSum += length(float2(sum.absolute) * half_);
            statistics[i].views += 1;
        }
        statistics[i].everVisible = 1;
        if (sum.e == 0 && all(float2(sum.ed) == 0) && all(float3(sum.edd) == 0) && all(float3(sum.color) == 0)) continue;
        hasGradient = true;
        Moved moved = moveSplat(views[k], splat, path);
        SplatGradient g = splatGradient(views[k], moved.splat, rest[i], flat, sum);
        if (kMoving) {
            MotionGradient d = motionGradient(g, splat, path, moved);
            totalMotion.velocity += d.velocity;
            totalMotion.time += d.time;
            totalMotion.logDuration += d.logDuration;
        }
        total.position += g.position;
        total.logScale += g.logScale;
        total.rotation += g.rotation;
        total.opacityLogit += g.opacityLogit;
        total.color += g.color;
        float basis[kRestCoefficients];
        shBasis(g.direction, basis);
        for (uint c = 0; c < coefficients; ++c) restGradient[c] += basis[c] * g.color;
    }
    if (share == 0 && !hasGradient) return;

    if (hasGradient || s.entropyPenalty > 0) {
        float m = moments[i].opacity, v = squares[i].opacity;
        float next = change(s, total.opacityLogit, m, v, total.opacityLogit * total.opacityLogit);
        float p = 1 / (1 + exp(-splat.opacityLogit));
        if (s.entropyPenalty > 0 && p > 1e-6f && p < 1 - 1e-6f)
            next += penalty(s, s.entropyPenalty * share * p * (1 - p) * -splat.opacityLogit, v);
        splats[i].opacityLogit = splat.opacityLogit - s.opacityRate * next;
        moments[i].opacity = m;
        squares[i].opacity = v;
    }
    if (s.fade < 1) { // Also where splats in front hide this one, so only splats that the photos keep asking for stay
        float p = pow(s.fade, float(seen)) / (1 + exp(-splats[i].opacityLogit));
        splats[i].opacityLogit = log(max(p, 1e-6f) / (1 - p));
    }
    if (!hasGradient) return;

    if (kMoving && path.logDuration <= kStill) {
        Motion m = motionMoments[i], v = motionSquares[i];
        float3 m3 = m.velocity, v3 = v.velocity, g = totalMotion.velocity;
        motion[i].velocity = float3(path.velocity) - s.velocityRate * change(s, g, m3, v3, g * g);
        motion[i].time = path.time - s.timeRate * change(s, totalMotion.time, m.time, v.time, totalMotion.time * totalMotion.time);
        float d = totalMotion.logDuration;
        motion[i].logDuration = clamp(path.logDuration - s.durationRate * change(s, d, m.logDuration, v.logDuration, d * d),
                                      s.shortestLogDuration, s.longestLogDuration);
        m.velocity = m3;
        v.velocity = v3;
        motionMoments[i] = m;
        motionSquares[i] = v;
    }
    {
        float3 m = moments[i].position, v = squares[i].position, g = total.position;
        splats[i].position = float3(splat.position) - s.positionRate * change(s, g, m, v, g * g);
        moments[i].position = m;
        squares[i].position = v;
    }
    {
        float3 m = moments[i].logScale, v = squares[i].logScale, g = total.logScale;
        float3 next = change(s, g, m, v, g * g);
        if (s.scalePenalty > 0) next += penalty(s, s.scalePenalty * exp(float3(splat.logScale)), v);
        splats[i].logScale = min(float3(splat.logScale) - s.scaleRate * next, s.longestLogScale);
        moments[i].logScale = m;
        squares[i].logScale = v;
    }
    {
        float4 m = moments[i].rotation, v = squares[i].rotation, g = total.rotation;
        splats[i].rotation = float4(splat.rotation) - s.rotationRate * change(s, g, m, v, g * g);
        moments[i].rotation = m;
        squares[i].rotation = v;
    }
    {
        float3 g = kSH0 * total.color, m = moments[i].dc, v = squares[i].dc;
        splats[i].dc = float3(splat.dc) - s.dcRate * change(s, g, m, v, float3(dot(g, g) / 3));
        moments[i].dc = m;
        squares[i].dc = v.x;
    }
    for (uint c = 0; c < coefficients; ++c) {
        float3 g = restGradient[c], m = restMoments[i].c[c], v = restSquares[i].c[c];
        rest[i].c[c] = float3(rest[i].c[c]) - s.restRate * change(s, g, m, v, float3(dot(g, g) / 3));
        restMoments[i].c[c] = m;
        restSquares[i].c[c] = v.x;
    }
}

/// Moving average of log scales (xyz) and opacity logits (w), which replaces them at the end of training.
kernel void updateAverages(device const Splat* splats [[buffer(0)]], device float4* averages [[buffer(1)]],
                           constant float& decay [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    averages[i] = mix(float4(float3(splats[i].logScale), splats[i].opacityLogit), averages[i], decay);
}
