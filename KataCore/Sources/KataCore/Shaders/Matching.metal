// Finds each feature's most similar feature in another photo, from a table of all similarities.

struct Match {
    uint index;
    float best;   // Cosine of the angle between descriptors
    float second; // and that of the runner-up
};

/// Reads one row or one column of the table: `count` values, `step` apart, starting at id * `stride`.
kernel void bestMatches(device const half*similarities [[buffer(0)]],
                        constant uint &count [[buffer(1)]],
                        constant uint &step [[buffer(2)]],
                        constant uint &stride [[buffer(3)]],
                        device Match *matches [[buffer(4)]],
                        uint id [[thread_position_in_grid]]) {
    Match match = {0, -1, -1};
    for (uint j = 0; j < count; j++) {
        float similarity = similarities[id * stride + j * step];
        if (similarity > match.best) {
            match.second = match.best;
            match.best = similarity;
            match.index = j;
        } else if (similarity > match.second) {
            match.second = similarity;
        }
    }
    matches[id] = match;
}
