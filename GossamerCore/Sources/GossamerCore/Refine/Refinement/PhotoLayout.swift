import simd

/// Which photos share a lens or were taken as one, and how those are turned from each other. None of it changes while cameras are solved for.
struct PhotoLayout: Sendable
{
    let shots: [CameraRefiner.Shot]
    /// Photos that are placed together, one per group for most
    let members: [[Int]]
    let groupOf: [Int]
    let lensOf: [Int]
    let lensCount: Int
    /// Per lens, whether its focal length is known exactly
    let isExact: [Bool]
    /// Per lens. Fisheye lenses, unlike the flat pictures cut from their photos, are solved for.
    let isFisheye: [Bool]

    init(_ shots: [CameraRefiner.Shot])
    {
        self.shots = shots
        lensOf = shots.map(\.lens)
        let lensCount = shots.map(\.lens).max()! + 1
        self.lensCount = lensCount
        isExact = (0..<lensCount).map { lens in shots.contains { $0.lens == lens && $0.rig != nil } }
        isFisheye = (0..<lensCount).map { lens in shots.contains { $0.lens == lens && $0.fisheye != nil } }
        (members, groupOf) = Self.groups(shots)
    }

    private static func groups(_ shots: [CameraRefiner.Shot]) -> (members: [[Int]], groupOf: [Int])
    {
        var groupOfRig: [Int: Int] = [:]
        var members: [[Int]] = []
        var groupOf: [Int] = []
        for (photo, shot) in shots.enumerated()
        {
            if let rig = shot.rig, let known = groupOfRig[rig]
            {
                members[known].append(photo)
                groupOf.append(known)
                continue
            }
            if let rig = shot.rig
            {
                groupOfRig[rig] = members.count
            }
            groupOf.append(members.count)
            members.append([photo])
        }
        return (members, groupOf)
    }

    /// Photos with this lens
    func photos(ofLens lens: Int) -> [Int]
    {
        shots.indices.filter { lensOf[$0] == lens }
    }

    /// The camera of `photo` if `camera` is that of `other`, in the same group.
    func camera(of photo: Int, from other: Int, _ camera: Camera) -> Camera
    {
        guard photo != other else
        {
            return camera
        }
        return turned(camera, by: shots[photo].turn * shots[other].turn.transpose, like: shots[photo].guess) // Of a rig, the guess is exact
    }

    /// The camera of the whole fisheye photo that `photo` is part of, but for its lens.
    func wholeCamera(of photo: Int, _ camera: Camera) -> Camera
    {
        turned(camera, by: shots[photo].turn.transpose, like: camera)
    }

    /// The camera of `photo`, which is part of a fisheye photo with camera `whole`.
    func partCamera(of photo: Int, _ whole: Camera) -> Camera
    {
        turned(whole, by: shots[photo].turn, like: shots[photo].guess)
    }

    private func turned(_ camera: Camera, by turn: simd_float3x3, like template: Camera) -> Camera
    {
        let rows = (turn * simd_float3x3(rows: [camera.rotation.0, camera.rotation.1, camera.rotation.2])).transpose
        var result = template
        result.rotation = (rows[0], rows[1], rows[2])
        result.translation = turn * camera.translation
        return result
    }

    /// Where the flat picture `photo` shows what its fisheye photo shows at `position`.
    func flatPosition(_ position: SIMD2<Float>, _ photo: Int, _ lens: Fisheye) -> SIMD2<Float>
    {
        let direction = shots[photo].turn * lens.ray(position)
        let camera = shots[photo].guess
        return SIMD2(direction.x, direction.y) / max(direction.z, 1e-3) * camera.focal + camera.center
    }

    /// Where details of a part of a fisheye photo are in the whole photo, without those at its edge, which are not real.
    func wholePhotoFeatures(_ features: Features, _ photo: Int) -> Features
    {
        guard let lens = shots[photo].fisheye else
        {
            return features
        }
        let camera = shots[photo].guess
        let back = shots[photo].turn.transpose
        let rays = features.positions.map { back * SIMD3(($0 - camera.center) / camera.focal, 1) }
        let real = features.positions.indices.filter { lens.sees(rays[$0], margin: 2 + 3 * features.scales[$0]) }
        let size = Features.descriptorSize
        return Features(
            positions: real.map { lens.project(rays[$0]) }, scales: real.map { features.scales[$0] },
            colors: real.map { features.colors[$0] },
            descriptors: real.flatMap { features.descriptors[$0 * size..<($0 + 1) * size] })
    }
}
