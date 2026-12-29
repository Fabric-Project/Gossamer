/// What the display in the toolbar says
struct SessionStatus
{
    var title: String
    var detail = ""
    /// Share of the current step that is done
    var fraction: Double?
    /// Whether something is going on, even if there is no telling how far it is
    var isBusy = false
}
