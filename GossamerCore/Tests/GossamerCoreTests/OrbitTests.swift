import Foundation
import Metal
import Testing
import simd

@testable import GossamerCore

@Suite struct OrbitTests
{
    /// Cameras on a circle that all look at one point.
    private var circle: Reconstruction
    {
        let middle = SIMD3<Float>(1, 0.5, -2)
        return Reconstruction(
            shots: (0..<12).map { i in
                let angle = Float(i) * .pi / 6
                let position = middle + SIMD3(4 * sin(angle), -1, 4 * cos(angle))
                let ahead = simd_normalize(middle - position)
                let right = simd_normalize(simd_cross([0, 1, 0], ahead))
                let down = simd_cross(ahead, right)
                return .init(
                    photo: i,
                    camera: Camera(
                        rotation: (right, down, ahead),
                        translation: -SIMD3(simd_dot(right, position), simd_dot(down, position), simd_dot(ahead, position)),
                        focal: [800, 800], center: [500, 400], width: 1000, height: 800), distortion: Distortion())
            }, points: [], leftOut: [], medianError: 0)
    }

    @Test func startsAtAPhotoAndTurnsAroundTheSubject()
    {
        var orbit = Orbit(circle)
        let photo = circle.shots[6].camera
        let start = orbit.camera(width: 1000, height: 800)
        #expect(
            simd_distance(start.position, photo.position) < 1e-3 && simd_distance(start.rotation.0, photo.rotation.0) < 1e-3
                && simd_distance(start.focal, photo.focal) < 1e-2)
        #expect(simd_distance(orbit.target, [1, 0.5, -2]) < 0.05)
        orbit.turn(by: [0.4, -0.2])
        let turned = orbit.camera(width: 600, height: 400)
        #expect(abs(simd_distance(turned.position, orbit.target) - orbit.distance) < 1e-3)
        #expect(simd_distance(turned.project(orbit.target)!, [300, 200]) < 0.1, "the target stays in the middle")
        #expect(turned.rotation.1.y > 0, "up stays up")
        orbit.turn(by: [0, 50])
        #expect(orbit.camera(width: 10, height: 10).position.x.isFinite)
    }

    /// What faces the viewer must move the way it is dragged.
    @Test func turningFollowsThePointer()
    {
        for drag in [SIMD2<Float>(0.05, 0), [-0.05, 0], [0, 0.05], [0, -0.05]]
        {
            var orbit = Orbit(circle)
            let front = orbit.target + 0.3 * (orbit.camera(width: 800, height: 800).position - orbit.target)
            let before = orbit.camera(width: 800, height: 800).project(front)!
            orbit.turn(by: drag)
            #expect(simd_dot(orbit.camera(width: 800, height: 800).project(front)! - before, drag) > 0.5)
        }
    }

    @Test func panningFollowsThePointer()
    {
        var orbit = Orbit(circle)
        let old = orbit.target
        orbit.pan(by: [0.25, -0.1], aspect: 1)
        #expect(simd_distance(orbit.camera(width: 800, height: 800).project(old)!, [600, 320]) < 0.5)
        var wide = Orbit(circle)
        wide.pan(by: [0.25, -0.1], aspect: 3)
        #expect(simd_distance(wide.camera(width: 2400, height: 800).project(old)!, [1400, 320]) < 0.5)
        let before = orbit.distance
        orbit.approach(by: 2)
        #expect(abs(orbit.distance - before / 2) < 1e-5)
    }
}
