//! Touch controls (`mobile` feature).
//!
//! In the world: the left thumb drives a stick that appears where it lands,
//! and every other finger looks around by dragging. A quick tap places a
//! block, holding still mines the targeted one. Buttons jump, sneak, open the
//! inventory and pause; hotbar slots are tapped directly. Menus and the
//! inventory treat a finger like a mouse.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use minerust::Vertex;
use winit::event::{Touch, TouchPhase};

use super::state::State;
use crate::ui::menu::{GameState, MenuScreen};

/// A finger that stays put this long starts mining (in the inventory: picks
/// up half a stack).
const HOLD_TIME: Duration = Duration::from_millis(300);
/// Movement (fraction of the screen height) that turns a tap into a drag.
const TAP_SLOP: f32 = 0.025;
/// Camera turn, in radians, for a drag over the whole screen height.
const LOOK_SPEED: f32 = 2.8;
/// Stick deflection (fraction of its radius) that starts moving …
const STICK_DEAD_ZONE: f32 = 0.30;
/// … and, pushed forward past the rim, sprinting.
const STICK_SPRINT: f32 = 1.15;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Button {
    Jump,
    Sneak,
    Inventory,
    Pause,
}

const BUTTONS: [Button; 4] = [
    Button::Jump,
    Button::Sneak,
    Button::Inventory,
    Button::Pause,
];

/// What a finger does until it is lifted, decided where it lands.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Role {
    /// Moves; the stick is centred where the finger landed.
    Stick,
    /// Turns the camera, places or mines.
    Look {
        dragged: bool,
        mining: bool,
    },
    Button(Button),
    /// Menu or inventory.
    Pointer,
    /// Already handled (e.g. a hotbar slot).
    Done,
}

#[derive(Clone, Copy, Debug)]
struct Finger {
    role: Role,
    start: (f32, f32),
    position: (f32, f32),
    since: Instant,
}

/// State of all fingers, and the GPU copy of the on-screen controls.
#[derive(Default)]
pub struct TouchControls {
    fingers: HashMap<u64, Finger>,
    sneaking: bool,
    /// A tap waiting to place a block in the next update.
    place: bool,
    /// Whether the on-screen keyboard is up.
    keyboard: bool,
    vertex_buffer: Option<wgpu::Buffer>,
    index_buffer: Option<wgpu::Buffer>,
    index_count: u32,
}

/// Screen positions of the controls, in pixels.
#[derive(Clone, Copy)]
struct Layout {
    width: f32,
    height: f32,
}

impl Layout {
    fn stick_radius(&self) -> f32 {
        self.height * 0.15
    }

    /// Where the stick is drawn while nobody uses it.
    fn stick_home(&self) -> (f32, f32) {
        let margin = self.stick_radius() * 1.6;
        (margin + self.height * 0.04, self.height - margin)
    }

    /// (x, y, size) of a button's square.
    fn button(&self, button: Button) -> (f32, f32, f32) {
        let h = self.height;
        let (large, small) = (h * 0.17, h * 0.11);
        let right = self.width - h * 0.08;
        match button {
            Button::Jump => (right - large, h * 0.70, large),
            Button::Sneak => (right - large * 0.85, h * 0.48, large * 0.7),
            Button::Inventory => (right - small, h * 0.24, small),
            Button::Pause => (right - small, h * 0.09, small),
        }
    }

    fn button_at(&self, (x, y): (f32, f32)) -> Option<Button> {
        // A little larger than drawn: thumbs are not precise.
        let slack = self.height * 0.015;
        BUTTONS.into_iter().find(|button| {
            let (bx, by, size) = self.button(*button);
            x >= bx - slack && x < bx + size + slack && y >= by - slack && y < by + size + slack
        })
    }

    /// Hotbar slot at a position (see `build_hotbar` in ui.rs).
    fn hotbar_slot(&self, (x, y): (f32, f32)) -> Option<u8> {
        let slot = self.width * 0.04;
        let pitch = self.width * 0.042;
        let left = self.width * 0.5 - (pitch * 9.0 - self.width * 0.002) * 0.5;
        let bottom = self.height * 0.975;
        let column = (x - left) / pitch;
        (y > bottom - slot * 1.1 && (0.0..9.0).contains(&column)).then_some(column as u8)
    }

    fn is_stick_area(&self, (x, y): (f32, f32)) -> bool {
        x < self.width * 0.40 && y > self.height * 0.35
    }
}

/// Stick deflection in units of its radius (x right, y down).
fn deflection(finger: &Finger, radius: f32) -> (f32, f32) {
    (
        (finger.position.0 - finger.start.0) / radius,
        (finger.position.1 - finger.start.1) / radius,
    )
}

impl State {
    fn touch_layout(&self) -> Layout {
        Layout {
            width: self.config.width as f32,
            height: self.config.height as f32,
        }
    }

    /// Handles one touch event.
    pub fn handle_touch(&mut self, touch: Touch) {
        self.last_input_time = Instant::now();
        let position = (touch.location.x as f32, touch.location.y as f32);
        match touch.phase {
            TouchPhase::Started => self.finger_down(touch.id, position),
            TouchPhase::Moved => self.finger_moved(touch.id, position),
            TouchPhase::Ended => self.finger_up(touch.id, position, false),
            TouchPhase::Cancelled => self.finger_up(touch.id, position, true),
        }
    }

    fn finger_down(&mut self, id: u64, position: (f32, f32)) {
        let layout = self.touch_layout();
        let role = if self.game_state != GameState::Playing {
            self.cursor_position = Some(position);
            self.handle_menu_click(position.0, position.1);
            if self.menu_state.is_editing() {
                // Typing replaces the text: deleting it key by key is a chore
                // on an on-screen keyboard.
                self.menu_state.select_all_current_field();
            }
            Role::Pointer
        } else if self.inventory_open {
            self.cursor_position = Some(position);
            Role::Pointer
        } else if let Some(button) = layout.button_at(position) {
            match button {
                Button::Jump => {
                    self.input.jump = true;
                    self.input.jump_held = true;
                }
                Button::Sneak => self.touch.sneaking = !self.touch.sneaking,
                Button::Inventory | Button::Pause => {}
            }
            Role::Button(button)
        } else if let Some(slot) = layout.hotbar_slot(position) {
            self.inventory.select_hotbar(slot);
            self.hotbar_dirty = true;
            Role::Done
        } else if layout.is_stick_area(position)
            && !self.touch.fingers.values().any(|f| f.role == Role::Stick)
        {
            Role::Stick
        } else {
            Role::Look {
                dragged: false,
                mining: false,
            }
        };
        self.touch.fingers.insert(
            id,
            Finger {
                role,
                start: position,
                position,
                since: Instant::now(),
            },
        );
    }

    fn finger_moved(&mut self, id: u64, position: (f32, f32)) {
        let height = self.config.height.max(1) as f32;
        let Some(finger) = self.touch.fingers.get_mut(&id) else {
            return;
        };
        let last = std::mem::replace(&mut finger.position, position);
        match &mut finger.role {
            Role::Look { dragged, .. } => {
                let travel = (position.0 - finger.start.0).hypot(position.1 - finger.start.1);
                *dragged |= travel > height * TAP_SLOP;
                if *dragged {
                    let speed = LOOK_SPEED * self.game_options.mouse_sensitivity / height;
                    let limit = std::f32::consts::FRAC_PI_2 - 0.1;
                    self.camera.yaw += (position.0 - last.0) * speed;
                    self.camera.pitch =
                        (self.camera.pitch - (position.1 - last.1) * speed).clamp(-limit, limit);
                }
            }
            Role::Pointer => {
                self.cursor_position = Some(position);
                if self.menu_state.dragging_slider {
                    self.drag_menu_slider(position.0);
                }
            }
            _ => {}
        }
    }

    fn finger_up(&mut self, id: u64, position: (f32, f32), cancelled: bool) {
        let Some(finger) = self.touch.fingers.remove(&id) else {
            return;
        };
        match finger.role {
            Role::Look {
                dragged: false,
                mining: false,
            } if !cancelled => self.touch.place = true,
            Role::Button(Button::Jump) => self.input.jump_held = false,
            Role::Button(button @ (Button::Inventory | Button::Pause)) => {
                let released_on = self.touch_layout().button_at(position);
                if !cancelled
                    && self.game_state == GameState::Playing
                    && released_on == Some(button)
                {
                    if button == Button::Pause {
                        self.open_pause_menu();
                    } else {
                        self.toggle_inventory();
                    }
                }
            }
            Role::Pointer if self.game_state == GameState::Playing => {
                if self.inventory_open && !cancelled {
                    let panel = crate::ui::inventory::InventoryLayout::new(
                        self.config.width,
                        self.config.height,
                    );
                    let inside = position.0 >= panel.x
                        && position.0 < panel.x + panel.w
                        && position.1 >= panel.y
                        && position.1 < panel.y + panel.h;
                    if inside {
                        // The held stack stays drawn where the finger was.
                        self.cursor_position = Some(position);
                        let hold = finger.since.elapsed() >= HOLD_TIME;
                        self.handle_inventory_click(position.0, position.1, hold);
                    } else {
                        self.toggle_inventory();
                    }
                }
            }
            Role::Pointer => {
                self.release_menu_slider();
                // No finger, no hover highlight.
                self.cursor_position = None;
            }
            _ => {}
        }
    }

    /// Android's back button: closes whatever is open, or pauses.
    pub fn handle_back_button(&mut self) {
        use crate::ui::menu::MenuAction;
        self.last_input_time = Instant::now();
        match self.game_state {
            GameState::Playing if self.inventory_open => self.toggle_inventory(),
            GameState::Playing => self.open_pause_menu(),
            GameState::Menu => match self.menu_state.screen {
                MenuScreen::Main => self.menu_state.quit_requested = true,
                MenuScreen::Pause => self.activate_menu_action(MenuAction::Resume),
                _ => self.activate_menu_action(MenuAction::Back),
            },
            GameState::Connecting => {}
        }
    }

    /// Turns the fingers' positions into game input. Called before every
    /// `update`.
    pub fn update_touch(&mut self) {
        // The on-screen keyboard follows the focused text field.
        let editing = self.game_state == GameState::Menu && self.menu_state.is_editing();
        if editing != self.touch.keyboard {
            self.touch.keyboard = editing;
            #[cfg(target_os = "android")]
            super::lifecycle::show_keyboard(editing);
            #[cfg(not(target_os = "android"))]
            self.window.set_ime_allowed(editing);
        }

        let active = self.game_state == GameState::Playing && !self.inventory_open;
        if self.game_state == GameState::Playing {
            // There is no cursor to capture: the crosshair always aims.
            self.mouse_captured = active;
        }
        if !active {
            self.touch.fingers.retain(|_, f| f.role == Role::Pointer);
            self.touch.place = false;
            return;
        }

        let radius = self.touch_layout().stick_radius();
        let stick = self
            .touch
            .fingers
            .values()
            .find(|f| f.role == Role::Stick)
            .map(|f| deflection(f, radius))
            .unwrap_or_default();
        // Eight directions: an axis counts once it holds a fair share of the
        // deflection, so a slightly tilted push still walks straight.
        let length = stick.0.hypot(stick.1);
        let axis = |v: f32| length > STICK_DEAD_ZONE && v > length * 0.38;
        self.input.right = axis(stick.0);
        self.input.left = axis(-stick.0);
        self.input.backward = axis(stick.1);
        self.input.forward = axis(-stick.1);
        self.input.sprint = self.input.forward && length > STICK_SPRINT;
        self.input.sneak = self.touch.sneaking && !self.input.sprint;

        let mut mining = false;
        for finger in self.touch.fingers.values_mut() {
            if let Role::Look {
                dragged,
                mining: held,
            } = &mut finger.role
            {
                *held |= !*dragged && finger.since.elapsed() >= HOLD_TIME;
                mining |= *held;
            }
        }
        self.input.left_mouse = mining;
        // A tap is a click that lasts one update.
        self.input.right_mouse = std::mem::take(&mut self.touch.place);
        if self.input.right_mouse {
            self.placement.reset();
        }
    }

    /// Rebuilds the on-screen controls for this frame. `None` when there is
    /// nothing to draw (menus, inventory, HUD hidden).
    pub(super) fn prepare_touch_controls(&mut self) {
        self.touch.index_count = 0;
        if self.game_state != GameState::Playing || self.inventory_open || !self.show_crosshair {
            return;
        }
        let (vertices, indices) = self.touch.geometry(self.touch_layout());
        self.touch.index_count = indices.len() as u32;
        for (buffer, usage, bytes) in [
            (
                &mut self.touch.vertex_buffer,
                wgpu::BufferUsages::VERTEX,
                bytemuck::cast_slice::<Vertex, u8>(&vertices),
            ),
            (
                &mut self.touch.index_buffer,
                wgpu::BufferUsages::INDEX,
                bytemuck::cast_slice::<u32, u8>(&indices),
            ),
        ] {
            let size = bytes.len() as u64;
            let buffer = match buffer {
                Some(buffer) if buffer.size() >= size => buffer,
                _ => buffer.insert(self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("Touch Controls"),
                    size: size.next_power_of_two(),
                    usage: usage | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })),
            };
            self.queue.write_buffer(buffer, 0, bytes);
        }
    }
}

impl TouchControls {
    /// Draws the controls prepared for this frame with the UI pipeline.
    pub(super) fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        if self.index_count > 0
            && let (Some(vertices), Some(indices)) = (&self.vertex_buffer, &self.index_buffer)
        {
            pass.set_vertex_buffer(0, vertices.slice(..));
            pass.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..self.index_count, 0, 0..1);
        }
    }

    fn geometry(&self, layout: Layout) -> (Vec<Vertex>, Vec<u32>) {
        let mut shapes = Shapes {
            layout,
            vertices: Vec::new(),
            indices: Vec::new(),
        };
        const PLATE: [f32; 4] = [0.05, 0.06, 0.08, 0.38];
        const ACTIVE: [f32; 4] = [0.44, 0.70, 0.82, 0.55];
        const MARK: [f32; 4] = [1.0, 1.0, 1.0, 0.80];

        // ── Stick ─────────────────────────────────────────────────────────── //
        let radius = layout.stick_radius();
        let finger = self.fingers.values().find(|f| f.role == Role::Stick);
        let center = finger.map_or(layout.stick_home(), |f| f.start);
        let (dx, dy) = finger.map_or((0.0, 0.0), |f| deflection(f, radius));
        let reach = dx.hypot(dy).max(1.0);
        shapes.square(center, radius, PLATE);
        shapes.square(
            (
                center.0 + dx / reach * radius,
                center.1 + dy / reach * radius,
            ),
            radius * 0.42,
            if finger.is_some() {
                ACTIVE
            } else {
                [1.0, 1.0, 1.0, 0.35]
            },
        );

        // ── Buttons ───────────────────────────────────────────────────────── //
        for button in BUTTONS {
            let (x, y, size) = layout.button(button);
            let pressed = self
                .fingers
                .values()
                .any(|f| f.role == Role::Button(button))
                || (button == Button::Sneak && self.sneaking);
            let center = (x + size * 0.5, y + size * 0.5);
            shapes.square(center, size * 0.5, if pressed { ACTIVE } else { PLATE });
            let s = size * 0.5;
            match button {
                Button::Jump => shapes.chevron(center, s, -1.0, MARK),
                Button::Sneak => shapes.chevron(center, s, 1.0, MARK),
                Button::Inventory => {
                    for (ox, oy) in [(-0.27, -0.27), (0.27, -0.27), (-0.27, 0.27), (0.27, 0.27)] {
                        shapes.square((center.0 + ox * s, center.1 + oy * s), s * 0.18, MARK);
                    }
                }
                Button::Pause => {
                    for ox in [-0.24, 0.24] {
                        shapes.rect(
                            center.0 + (ox - 0.12) * s,
                            center.1 - 0.45 * s,
                            0.24 * s,
                            0.9 * s,
                            MARK,
                        );
                    }
                }
            }
        }
        (shapes.vertices, shapes.indices)
    }
}

/// Collects flat shapes given in pixels.
struct Shapes {
    layout: Layout,
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
}

impl Shapes {
    fn quad(&mut self, corners: [(f32, f32); 4], color: [f32; 4]) {
        let base = self.vertices.len() as u32;
        let normal = Vertex::pack_normal([0.0, 0.0, 1.0]);
        for (i, (x, y)) in corners.into_iter().enumerate() {
            self.vertices.push(Vertex {
                position: [
                    x / self.layout.width * 2.0 - 1.0,
                    1.0 - y / self.layout.height * 2.0,
                    0.0,
                ],
                packed: Vertex::pack_ui(normal, color, 0, i as u8),
            });
        }
        self.indices
            .extend([0, 1, 2, 0, 2, 3].map(|index| base + index));
    }

    /// Counter-clockwise on screen, like all UI geometry.
    fn rect(&mut self, x: f32, y: f32, w: f32, h: f32, color: [f32; 4]) {
        self.quad([(x, y + h), (x + w, y + h), (x + w, y), (x, y)], color);
    }

    fn square(&mut self, (x, y): (f32, f32), half: f32, color: [f32; 4]) {
        self.rect(x - half, y - half, half * 2.0, half * 2.0, color);
    }

    /// An arrow head pointing up (`direction` -1) or down (1).
    fn chevron(&mut self, (x, y): (f32, f32), s: f32, direction: f32, color: [f32; 4]) {
        let (tip, side, thick) = (0.30 * s * direction, 0.45 * s, 0.24 * s);
        for sx in [-1.0, 1.0] {
            let mut corners = [
                (x, y + tip - thick * 0.5),
                (x + sx * side, y - tip - thick * 0.5),
                (x + sx * side, y - tip + thick * 0.5),
                (x, y + tip + thick * 0.5),
            ];
            if sx > 0.0 {
                corners.reverse();
            }
            self.quad(corners, color);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SCREENS: [Layout; 3] = [
        Layout {
            width: 2400.0,
            height: 1080.0,
        },
        Layout {
            width: 1280.0,
            height: 720.0,
        },
        Layout {
            width: 1600.0,
            height: 1200.0,
        },
    ];

    #[test]
    fn buttons_are_on_screen_and_do_not_overlap() {
        for layout in SCREENS {
            for (i, a) in BUTTONS.into_iter().enumerate() {
                let (x, y, size) = layout.button(a);
                assert!(x >= 0.0 && y >= 0.0);
                assert!(x + size <= layout.width && y + size <= layout.height);
                assert_eq!(layout.button_at((x + size * 0.5, y + size * 0.5)), Some(a));
                for b in &BUTTONS[i + 1..] {
                    let (bx, by, other) = layout.button(*b);
                    assert!(
                        x + size <= bx || bx + other <= x || y + size <= by || by + other <= y,
                        "{a:?} overlaps {b:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn hotbar_taps_hit_the_drawn_slots() {
        for layout in SCREENS {
            for slot in 0..9u8 {
                // Same numbers as `build_hotbar`, in normalized coordinates.
                let left = -(9.0 * 0.08 + 8.0 * 0.004) * 0.5 + f32::from(slot) * 0.084;
                let x = (left + 0.04 + 1.0) * 0.5 * layout.width;
                let y = layout.height * 0.975 - layout.width * 0.02;
                assert_eq!(layout.hotbar_slot((x, y)), Some(slot));
            }
            assert_eq!(
                layout.hotbar_slot((layout.width * 0.5, layout.height * 0.5)),
                None
            );
        }
    }
}
