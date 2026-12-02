//! Data-driven game content: the base `assets/` pack and mods in `mods/`.
//!
//! A *content pack* is a folder that may contain `blocks.json` and
//! `items.json`. The base game is the pack `minerust` rooted at `assets/`;
//! every folder `mods/<id>/` with a `mod.json` manifest is another pack.
//! Registries read the same file from every pack in load order, so a later
//! pack can add new entries or override existing ones by key.
//!
//! Load order: the base pack first, then enabled mods sorted by
//! `priority` (lower first, default 0) and then by id.
//!
//! See `docs/modding.md` for the file formats.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use serde::Deserialize;

use crate::logger::{LogLevel, log};

/// Namespace of the base game's content keys (`minerust:stone`).
pub const BASE_NAMESPACE: &str = "minerust";

/// One source of content, in load order.
#[derive(Debug, Clone)]
pub struct ContentPack {
    /// Namespace of the pack: `minerust` for the base game, the mod id
    /// otherwise. Keys without a namespace in this pack get it prepended.
    pub id: String,
    pub name: String,
    pub version: String,
    pub description: String,
    /// Folder holding the pack's JSON files.
    pub root: PathBuf,
    pub priority: i32,
}

impl ContentPack {
    pub fn is_base(&self) -> bool {
        self.id == BASE_NAMESPACE
    }

    /// `key` with this pack's namespace prepended when it has none.
    pub fn qualify(&self, key: &str) -> String {
        if key.contains(':') {
            key.to_string()
        } else {
            format!("{}:{key}", self.id)
        }
    }
}

/// `mods/<id>/mod.json`.
#[derive(Deserialize)]
struct ModManifest {
    id: String,
    #[serde(default)]
    name: Option<String>,
    #[serde(default = "default_version")]
    version: String,
    #[serde(default)]
    description: String,
    #[serde(default = "default_true")]
    enabled: bool,
    #[serde(default)]
    priority: i32,
}

fn default_version() -> String {
    "0.0.0".to_string()
}

fn default_true() -> bool {
    true
}

/// Folder of the base game's data files. `MINERUST_ASSETS_DIR` overrides
/// it (tests, packaged layouts); the default is `assets/` in the working
/// directory, where the textures are loaded from too.
pub fn assets_dir() -> PathBuf {
    std::env::var_os("MINERUST_ASSETS_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("assets"))
}

/// Folder scanned for mods. `MINERUST_MODS_DIR` overrides the default
/// `mods/` in the working directory.
pub fn mods_dir() -> PathBuf {
    std::env::var_os("MINERUST_MODS_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("mods"))
}

/// `true` for ids that are safe as key namespaces: `[a-z0-9_]`, not empty,
/// and not the base namespace.
pub fn is_valid_mod_id(id: &str) -> bool {
    !id.is_empty()
        && id != BASE_NAMESPACE
        && id
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
}

/// Every pack in load order: the base pack, then the enabled mods.
pub fn packs() -> &'static [ContentPack] {
    static PACKS: OnceLock<Vec<ContentPack>> = OnceLock::new();
    PACKS.get_or_init(|| discover_packs(&assets_dir(), &mods_dir()))
}

fn discover_packs(assets: &Path, mods: &Path) -> Vec<ContentPack> {
    let mut packs = vec![ContentPack {
        id: BASE_NAMESPACE.to_string(),
        name: "Minerust".to_string(),
        version: env!("CARGO_PKG_VERSION").to_string(),
        description: String::new(),
        root: assets.to_path_buf(),
        priority: i32::MIN,
    }];
    let mut mod_packs = Vec::new();
    if let Ok(entries) = fs::read_dir(mods) {
        for entry in entries.flatten() {
            let root = entry.path();
            let manifest_path = root.join("mod.json");
            if !manifest_path.is_file() {
                continue;
            }
            let manifest = match fs::read_to_string(&manifest_path)
                .map_err(|e| e.to_string())
                .and_then(|text| serde_json::from_str::<ModManifest>(&text).map_err(|e| e.to_string()))
            {
                Ok(manifest) => manifest,
                Err(error) => {
                    log(
                        LogLevel::Error,
                        &format!("Skipping mod {}: invalid mod.json: {error}", root.display()),
                    );
                    continue;
                }
            };
            if !manifest.enabled {
                log(LogLevel::Info, &format!("Mod `{}` is disabled", manifest.id));
                continue;
            }
            if !is_valid_mod_id(&manifest.id) {
                log(
                    LogLevel::Error,
                    &format!(
                        "Skipping mod {}: id `{}` must be lowercase letters, digits or `_` and not `{BASE_NAMESPACE}`",
                        root.display(),
                        manifest.id
                    ),
                );
                continue;
            }
            if mod_packs.iter().any(|p: &ContentPack| p.id == manifest.id) {
                log(
                    LogLevel::Error,
                    &format!("Skipping mod {}: id `{}` is already used", root.display(), manifest.id),
                );
                continue;
            }
            mod_packs.push(ContentPack {
                name: manifest.name.unwrap_or_else(|| manifest.id.clone()),
                id: manifest.id,
                version: manifest.version,
                description: manifest.description,
                root,
                priority: manifest.priority,
            });
        }
    }
    mod_packs.sort_by(|a, b| a.priority.cmp(&b.priority).then_with(|| a.id.cmp(&b.id)));
    for pack in &mod_packs {
        log(
            LogLevel::Info,
            &format!("Loaded mod `{}` {} ({})", pack.id, pack.version, pack.root.display()),
        );
    }
    packs.extend(mod_packs);
    packs
}

/// Text of `file_name` from every pack that has it, in load order. The
/// base pack falls back to `embedded` when its file is missing, so the game
/// and tests still work without an `assets/` folder next to them.
pub fn read_layers(file_name: &str, embedded: &'static str) -> Vec<(&'static ContentPack, String)> {
    read_layers_from(packs(), file_name, embedded)
}

fn read_layers_from<'a>(
    packs: &'a [ContentPack],
    file_name: &str,
    embedded: &'static str,
) -> Vec<(&'a ContentPack, String)> {
    let mut layers = Vec::new();
    for pack in packs {
        let path = pack.root.join(file_name);
        match fs::read_to_string(&path) {
            Ok(text) => layers.push((pack, text)),
            Err(_) if pack.is_base() => layers.push((pack, embedded.to_string())),
            Err(_) => {}
        }
    }
    layers
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mod_ids_are_restricted_to_safe_namespaces() {
        assert!(is_valid_mod_id("better_ores2"));
        assert!(!is_valid_mod_id(""));
        assert!(!is_valid_mod_id("minerust"));
        assert!(!is_valid_mod_id("Bad-Id"));
        assert!(!is_valid_mod_id("a:b"));
    }

    #[test]
    fn mods_are_discovered_sorted_and_namespaced() {
        let dir = std::env::temp_dir().join(format!("minerust-content-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mods = dir.join("mods");
        for (folder, manifest) in [
            ("b", r#"{"id": "beta"}"#),
            ("a", r#"{"id": "alpha", "priority": 5}"#),
            ("off", r#"{"id": "off", "enabled": false}"#),
            ("bad", r#"{"id": "Bad Id"}"#),
            ("dup", r#"{"id": "beta"}"#),
        ] {
            fs::create_dir_all(mods.join(folder)).unwrap();
            fs::write(mods.join(folder).join("mod.json"), manifest).unwrap();
        }
        fs::create_dir_all(mods.join("no_manifest")).unwrap();
        // Directory order is unspecified, so either `b` or `dup` becomes
        // `beta`; give both the same file.
        fs::write(mods.join("b").join("items.json"), "{}").unwrap();
        fs::write(mods.join("dup").join("items.json"), "{}").unwrap();

        let packs = discover_packs(&dir.join("missing_assets"), &mods);
        let ids: Vec<_> = packs.iter().map(|p| p.id.as_str()).collect();
        assert_eq!(ids[0], BASE_NAMESPACE);
        assert_eq!(&ids[1..], ["beta", "alpha"]);
        assert_eq!(packs[1].qualify("ruby"), "beta:ruby");
        assert_eq!(packs[1].qualify("minerust:stone"), "minerust:stone");

        let layers = read_layers_from(&packs, "items.json", "BASE");
        let sources: Vec<_> = layers.iter().map(|(p, t)| (p.id.as_str(), t.as_str())).collect();
        assert_eq!(sources, [("minerust", "BASE"), ("beta", "{}")]);
        let _ = fs::remove_dir_all(&dir);
    }
}
