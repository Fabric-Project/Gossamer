#if os(macOS)
    import Foundation
    import Testing
    import simd

    @testable import GossamerCore

    @Suite struct HeldOutMovieTests
    {
        private static let files = ["a", "b", "c", "d"].map { URL(fileURLWithPath: "/movies/\($0).mov") }
        private static let positions: [SIMD3<Float>] = [[-3, 0, 0], [0.2, 0, 0], [3, 0, 0], [0, 0, 4]]

        /// A view between others is what a splat is for, and all lenses of a phone see nearly the same.
        @Test func keepsOutAllLensesOfTheCameraInTheMiddle()
        {
            let movies = [Self.files[0], Self.files[1], Self.files[1], Self.files[2], Self.files[3]]
            let placed = zip(Self.files, Self.positions).map { (movie: $0, position: $1) }
            #expect(MovieJob.heldOut(placed, of: movies) == [1, 2])
        }

        @Test func keepsOutNoneIfTooFewWouldBeLeft()
        {
            let placed = zip(Self.files, Self.positions).prefix(3).map { (movie: $0, position: $1) }
            #expect(MovieJob.heldOut(placed, of: Self.files).isEmpty)
        }
    }
#endif
