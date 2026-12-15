//! In-game key bindings, stored as `keybinds.toml` next to `settings.toml`.
//!
//! Each line binds an action to one key or a list of keys, using winit's
//! `KeyCode` names (`"KeyW"`, `"Space"`, `"ShiftLeft"`, `"F5"`, `"Digit1"`;
//! full list: <https://docs.rs/winit/latest/winit/keyboard/enum.KeyCode.html>).
//! Actions missing from the file keep their default keys. Menu navigation
//! and text input are not rebindable.

use std::collections::{BTreeMap, HashMap};
use std::fs;

use serde::{Deserialize, Serialize};
use winit::keyboard::KeyCode;

use crate::logger::{LogLevel, log};

/// Something the player can do with a key while playing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Action {
    Forward,
    Backward,
    Left,
    Right,
    Jump,
    Sprint,
    Sneak,
    Inventory,
    Pause,
    DropItem,
    Hotbar1,
    Hotbar2,
    Hotbar3,
    Hotbar4,
    Hotbar5,
    Hotbar6,
    Hotbar7,
    Hotbar8,
    Hotbar9,
    SaveWorld,
    LoadWorld,
    ToggleHud,
    DebugOverlay,
    ToggleShadows,
    ToggleOcclusionCulling,
    /// Testing aid: break blocks instantly.
    ToggleInstantBreak,
    SunBackward,
    SunForward,
    Fullscreen,
}

impl Action {
    /// Hotbar slot (0-based) selected by this action.
    pub fn hotbar_slot(self) -> Option<u8> {
        use Action::*;
        [Hotbar1, Hotbar2, Hotbar3, Hotbar4, Hotbar5, Hotbar6, Hotbar7, Hotbar8, Hotbar9]
            .iter()
            .position(|&a| a == self)
            .map(|slot| slot as u8)
    }
}

const DEFAULT_BINDINGS: &[(Action, KeyCode)] = &[
    (Action::Forward, KeyCode::KeyW),
    (Action::Backward, KeyCode::KeyS),
    (Action::Left, KeyCode::KeyA),
    (Action::Right, KeyCode::KeyD),
    (Action::Jump, KeyCode::Space),
    (Action::Sprint, KeyCode::ShiftLeft),
    (Action::Sneak, KeyCode::ControlLeft),
    (Action::Inventory, KeyCode::KeyE),
    (Action::Pause, KeyCode::Escape),
    (Action::DropItem, KeyCode::KeyQ),
    (Action::Hotbar1, KeyCode::Digit1),
    (Action::Hotbar2, KeyCode::Digit2),
    (Action::Hotbar3, KeyCode::Digit3),
    (Action::Hotbar4, KeyCode::Digit4),
    (Action::Hotbar5, KeyCode::Digit5),
    (Action::Hotbar6, KeyCode::Digit6),
    (Action::Hotbar7, KeyCode::Digit7),
    (Action::Hotbar8, KeyCode::Digit8),
    (Action::Hotbar9, KeyCode::Digit9),
    (Action::SaveWorld, KeyCode::F5),
    (Action::LoadWorld, KeyCode::F9),
    (Action::ToggleHud, KeyCode::F1),
    (Action::DebugOverlay, KeyCode::KeyC),
    (Action::ToggleShadows, KeyCode::F7),
    (Action::ToggleOcclusionCulling, KeyCode::F4),
    (Action::ToggleInstantBreak, KeyCode::F8),
    (Action::SunBackward, KeyCode::BracketLeft),
    (Action::SunForward, KeyCode::BracketRight),
    (Action::Fullscreen, KeyCode::F11),
];

/// One key or several.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
enum Keys {
    One(KeyCode),
    Many(Vec<KeyCode>),
}

impl Keys {
    fn into_vec(self) -> Vec<KeyCode> {
        match self {
            Keys::One(key) => vec![key],
            Keys::Many(keys) => keys,
        }
    }
}

/// Key → action lookup used by the event loop.
#[derive(Clone, Debug)]
pub struct Keybinds {
    by_key: HashMap<KeyCode, Action>,
}

impl Default for Keybinds {
    fn default() -> Self {
        Self::from_bindings(Self::default_map())
    }
}

impl Keybinds {
    fn default_map() -> BTreeMap<Action, Keys> {
        DEFAULT_BINDINGS.iter().map(|&(action, key)| (action, Keys::One(key))).collect()
    }

    fn from_bindings(bindings: BTreeMap<Action, Keys>) -> Self {
        let mut by_key = HashMap::new();
        for (action, keys) in bindings {
            for key in keys.into_vec() {
                if let Some(previous) = by_key.insert(key, action) {
                    log(
                        LogLevel::Warning,
                        &format!("Key {key:?} is bound to both {previous:?} and {action:?}; using {action:?}"),
                    );
                }
            }
        }
        Self { by_key }
    }

    /// Defaults overridden by the actions `text` binds.
    fn parse(text: &str) -> Result<Self, toml::de::Error> {
        let overrides: BTreeMap<Action, Keys> = toml::from_str(text)?;
        let mut bindings = Self::default_map();
        bindings.extend(overrides);
        Ok(Self::from_bindings(bindings))
    }

    /// The action bound to `key`, if any.
    pub fn action(&self, key: KeyCode) -> Option<Action> {
        self.by_key.get(&key).copied()
    }

    /// Loads `keybinds.toml`, writing the default file when it is missing.
    pub fn load() -> Self {
        let Some(path) = super::settings::config_dir().map(|dir| dir.join("keybinds.toml")) else {
            return Self::default();
        };
        match fs::read_to_string(&path) {
            Ok(text) => Self::parse(&text).unwrap_or_else(|error| {
                log(
                    LogLevel::Error,
                    &format!("{} is invalid, using default keys: {error}", path.display()),
                );
                Self::default()
            }),
            Err(_) => {
                let text = format!(
                    "# Minerust key bindings. Values are winit KeyCode names, or a list of them:\n\
                     # https://docs.rs/winit/latest/winit/keyboard/enum.KeyCode.html\n\
                     # Example: jump = [\"Space\", \"KeyJ\"]. Removed lines use the default key.\n\n{}",
                    toml::to_string(&Self::default_map()).unwrap_or_default()
                );
                let _ = path.parent().map_or(Ok(()), fs::create_dir_all).and_then(|_| fs::write(&path, text));
                Self::default()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_cover_every_action_once() {
        let keys = Keybinds::default();
        assert_eq!(keys.action(KeyCode::KeyW), Some(Action::Forward));
        assert_eq!(keys.action(KeyCode::Digit9), Some(Action::Hotbar9));
        assert_eq!(Action::Hotbar9.hotbar_slot(), Some(8));
        assert_eq!(Action::Jump.hotbar_slot(), None);
        assert_eq!(keys.by_key.len(), DEFAULT_BINDINGS.len());
    }

    #[test]
    fn file_overrides_only_listed_actions() {
        let keys = Keybinds::parse("forward = \"ArrowUp\"\njump = [\"Space\", \"KeyJ\"]\n").unwrap();
        assert_eq!(keys.action(KeyCode::ArrowUp), Some(Action::Forward));
        assert_eq!(keys.action(KeyCode::KeyW), None);
        assert_eq!(keys.action(KeyCode::KeyJ), Some(Action::Jump));
        assert_eq!(keys.action(KeyCode::Space), Some(Action::Jump));
        assert_eq!(keys.action(KeyCode::KeyS), Some(Action::Backward));
        assert!(Keybinds::parse("fly = \"KeyF\"").is_err());
        assert!(Keybinds::parse("forward = \"NotAKey\"").is_err());
    }

    #[test]
    fn default_file_parses_back_to_defaults() {
        let text = toml::to_string(&Keybinds::default_map()).unwrap();
        let keys = Keybinds::parse(&text).unwrap();
        assert_eq!(keys.by_key, Keybinds::default().by_key);
    }
}
