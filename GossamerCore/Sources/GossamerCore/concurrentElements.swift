/// As `concurrentMap`, for many small elements: threads take them in long stretches.
func concurrentElements<T: Sendable>(_ count: Int, _ body: @Sendable (Int) throws -> T) throws -> [T]
{
    let chunks = min(64, count)
    return try concurrentMap(chunks) { chunk in
        try (count * chunk / chunks..<count * (chunk + 1) / chunks).map(body)
    }.flatMap { $0 }
}
