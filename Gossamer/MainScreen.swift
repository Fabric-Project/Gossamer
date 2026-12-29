import GossamerCore
import SwiftUI
import simd

/// What the splat is made from on the left, the scene above its photos, and how it is made on the right.
struct MainScreen: View
{
    let session: Session
    @State private var skimmer = Skimmer()
    /// Of the column in the middle
    @State private var width = 0.0

    var body: some View
    {
        NavigationSplitView {
            ProjectSidebar(session: session).navigationSplitViewColumnWidth(min: 200, ideal: 230, max: 320)
        } detail: {
            VStack(spacing: 0) {
                PathBar(session: session)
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
            }
            .onGeometryChange(for: Double.self) { $0.size.width } action: { width = $0 }
            .toolbar { StatusToolbar(session: session, room: width) }
        }
        // Out here it reaches up into the toolbar, which keeps the status centered above the scene.
        .inspector(isPresented: .constant(true)) {
            // Without this, its texts ask for a height as if they had next to no width, and push the rest out of the window.
            GeometryReader { area in
                Sidebar(session: session).frame(width: area.size.width, height: area.size.height)
            }
            .inspectorColumnWidth(min: 260, ideal: 270, max: 360)
            .toolbar { RunToolbar(session: session) }
        }
    }
}
