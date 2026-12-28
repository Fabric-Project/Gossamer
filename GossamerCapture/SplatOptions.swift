import Foundation
import GossamerCore
import Observation
import UIKit
import os

/// What a splat is made with: the same settings as in Gossamer on a Mac, as far as a phone has the memory and the time.
struct SplatOptions: Equatable
{
    var frames = 80, longestSide = 960, retries = 1, degree = 3
    var matches = MatchCount.fast
    var stepsPerPhoto = TrainingOptions.usualStepsPerPhoto, density = 0.5
    var usesLidar = true, holdsOut = false

    static let allFrames = [40, 80, 120], allSides = [640, 960, 1280]

    /// The preset that the settings it is about are those of, or nil if none
    var preset: Preset?
    {
        get { Preset.allCases.first { Self.values($0) == (longestSide, matches, retries, stepsPerPhoto) } }
        set
        {
            if let newValue
            {
                (longestSide, matches, retries, stepsPerPhoto) = Self.values(newValue)
            }
        }
    }

    private static func values(_ preset: Preset) -> (Int, MatchCount, Int, Double)
    {
        switch preset
        {
        case .fast: (640, .fast, 0, TrainingOptions.usualStepsPerPhoto)
        case .balanced: (960, .fast, 1, TrainingOptions.usualStepsPerPhoto)
        case .full: (1280, .high, 2, 3 * TrainingOptions.usualStepsPerPhoto)
        }
    }

    func steps(photos: Int) -> Int
    {
        TrainingOptions.steps(photos: photos, perPhoto: stepsPerPhoto)
    }

    func settings(photos: Int) -> SplatSettings
    {
        var settings = SplatSettings.phone
        settings.longestSide = longestSide
        settings.matches = matches
        settings.retries = retries
        settings.usesLidar = usesLidar
        settings.holdsOut = holdsOut
        settings.training.density = density
        settings.training.degree = degree
        settings.training.steps = steps(photos: photos)
        return settings
    }
}
