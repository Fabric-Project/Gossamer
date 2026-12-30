extension TrainingState
{
    /// What becomes of all that training remembers about the splats that stay
    enum History
    {
        case kept
        /// Everything starts from zero.
        case restarted
    }
}
