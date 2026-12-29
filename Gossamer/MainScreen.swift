import GossamerCore
import SwiftUI
import simd

/// What the splat is made from on the left, the scene above its photos, and how it is made on the right.
struct MainScreen: View
{
    let session: Session
    @State private var skimmer = Skimmer()

    var body: some View
    {
        NavigationSplitView {
            ProjectSidebar(session: session).navigationSplitViewColumnWidth(min: 200, ideal: 230, max: 320)
        } detail: {
            HStack(spacing: 0) {
                VSplitView {
                    SceneArea(session: session)
                        .overlay(alignment: .bottomLeading) {
                            GeometryReader { area in
                                Loupe(skimmer: skimmer, frames: session.movieFrames, width: area.size.width).frame(
                                    maxHeight: .infinity, alignment: .bottomLeading)
                            }
                        }
                        .frame(maxWidth: .infinity, minHeight: 200, idealHeight: 560, maxHeight: .infinity)
                    Group {
                        if let movies = session.movies
                        {
                            MovieTimeline(session: session, movies: movies, skimmer: skimmer, frames: session.movieFrames).id(movies.movies)
                        }
                        else
                        {
                            PhotoArea(session: session)
                        }
                    }
                    .frame(maxWidth: .infinity, minHeight: 150, idealHeight: 330, maxHeight: .infinity)
                }
                Divider()
                Sidebar(session: session).frame(width: 270)
            }
        }
    }
}
