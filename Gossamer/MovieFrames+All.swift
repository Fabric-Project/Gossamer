import GossamerCore

extension MovieFrames
{
    /// Those of each movie, followed by those of its LiDAR, if it has that
    static func all(of movies: MovieSet) -> [MovieFrames]
    {
        movies.movies.indices.flatMap { movie in
            // LiDAR looks where the first lens does.
            let file = movies.tracks[movie] == nil ? CaptureFile.known(movies.movies[movie]) : nil
            let depth = file?.depth == nil ? nil : file
            return [MovieFrames(movies, movie)] + (depth.map { [MovieFrames(movies, movie, depth: $0)] } ?? [])
        }
    }
}
