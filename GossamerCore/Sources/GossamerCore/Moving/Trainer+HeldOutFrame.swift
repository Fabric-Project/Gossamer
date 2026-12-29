#if os(macOS) // Moving splats are only made on Macs.
    import Foundation

    extension Trainer
    {
        /// How close the splat comes to frames that were kept out of training, in dB (PSNR), as the mean over at most `limit` of them. Nil without any.
        /// `check` may throw to stop.
        public func photoMatch(_ held: [HeldOutFrame], limit: Int = 40, check: () throws -> Void = {}) throws -> Double?
        {
            guard !held.isEmpty else
            {
                return nil
            }
            let count = min(limit, held.count)
            return try (0..<count).reduce(0) { sum, i in
                try check()
                let frame = held[i * held.count / count]
                return try sum + autoreleasepool { try psnr(frame.image.pixels, frame.camera) }
            } / Double(count)
        }
    }
#endif
