#[derive(Default)]
pub struct InputState {
    pub forward: bool,
    pub backward: bool,
    pub left: bool,
    pub right: bool,
    pub jump_held: bool,
    pub jump: bool,
    pub sprint: bool,
    pub sneak: bool,
    pub left_mouse: bool,
    pub right_mouse: bool,
}

#[derive(Default)]
pub struct DiggingState {
    pub target: Option<(i32, i32, i32)>,
    pub progress: f32,
    pub break_time: f32,
    /// Testing aid: blocks break on the first frame they are hit.
    pub instant_break: bool,
    /// Seconds until the next instant break while the button is held.
    pub instant_cooldown: f32,
}

impl DiggingState {
    /// Pause between instant breaks while the button stays held.
    pub const INSTANT_BREAK_INTERVAL: f32 = 0.15;
}
