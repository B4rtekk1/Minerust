//! Minecraft resource-pack block models.
//!
//! A block in `blocks.json` can name a pack model with `"pack_model"`
//! (`"oak_leaves"`, `"tall_grass[half=lower]"`). The blockstate file of that
//! name is read from the first Java resource pack that has it (see
//! [`crate::core::resource_packs`]), falling back to the small set of
//! vanilla files embedded below, and every variant's
//! model is *baked*: parents resolved, texture references followed, element
//! and variant rotations applied, so each face becomes one [`BakedQuad`]
//! with four corners and UVs in cell units.
//!
//! Supported: blockstate `variants` (weighted lists, `x`/`y` rotation) and
//! simple `multipart` (parts without `when`), model `parent` chains,
//! `textures` with `#references`, `elements` with per-face `uv`, `rotation`,
//! `texture`, `cullface` and `tintindex`, element rotations in both the
//! classic `{axis, angle, rescale}` form and the free `{x, y, z}` Euler form
//! of newer Blockbench exports. Unknown fields are ignored, and a missing or
//! malformed file only logs a warning: the block then keeps its
//! `blocks.json` look.

use std::collections::HashMap;
use std::path::PathBuf;

use serde_json::Value;

use crate::logger::{LogLevel, log};

/// One baked model face in cell units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BakedQuad {
    /// Corners in the engine's quad order (bottom-left, bottom-right,
    /// top-right, top-left as seen from the front), cell-local, may reach
    /// outside `0..1`.
    pub corners: [[f32; 3]; 4],
    /// Texture coordinates of the corners, `0..1` over one texture.
    pub uvs: [[f32; 2]; 4],
    /// Axis-aligned normal nearest the face's real normal (`0..6`, mesher
    /// face order), used for lighting and the G-buffer.
    pub normal_index: u8,
    /// Texture-array layer.
    pub material: u8,
    /// The face takes the climate tint (`tintindex` set).
    pub tint: bool,
    /// Face direction (`0..6`) whose neighbour hides this face, if any.
    pub cullface: Option<u8>,
}

/// A baked blockstate variant.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BakedModel {
    pub quads: Vec<BakedQuad>,
    /// The model has a plain full-cube element (vanilla cube or the base of
    /// a "3D leaves" model). Such elements are left out of `quads` when the
    /// caller draws the cube itself.
    pub has_full_cube: bool,
    /// Relative chance of this variant (`weight`, default 1).
    pub weight: u32,
}

/// Vanilla files used when the pack does not provide them (the pack holds
/// only what it changes).
fn embedded(path: &str) -> Option<&'static str> {
    Some(match path {
        "models/block/block" => r#"{}"#,
        "models/block/cube" => {
            r##"{"parent":"block/block","elements":[{"from":[0,0,0],"to":[16,16,16],"faces":{
            "down":{"texture":"#down","cullface":"down"},"up":{"texture":"#up","cullface":"up"},
            "north":{"texture":"#north","cullface":"north"},"south":{"texture":"#south","cullface":"south"},
            "west":{"texture":"#west","cullface":"west"},"east":{"texture":"#east","cullface":"east"}}}]}"##
        }
        "models/block/cube_all" => {
            r##"{"parent":"block/cube","textures":{"particle":"#all","down":"#all","up":"#all",
            "north":"#all","east":"#all","south":"#all","west":"#all"}}"##
        }
        "models/block/leaves" => {
            r##"{"parent":"block/block","elements":[{"from":[0,0,0],"to":[16,16,16],"faces":{
            "down":{"texture":"#all","cullface":"down","tintindex":0},"up":{"texture":"#all","cullface":"up","tintindex":0},
            "north":{"texture":"#all","cullface":"north","tintindex":0},"south":{"texture":"#all","cullface":"south","tintindex":0},
            "west":{"texture":"#all","cullface":"west","tintindex":0},"east":{"texture":"#all","cullface":"east","tintindex":0}}}]}"##
        }
        "models/block/cross" | "models/block/tinted_cross" => {
            if path.ends_with("tinted_cross") {
                r##"{"parent":"block/block","ambientocclusion":false,"elements":[
                {"from":[0.8,0,8],"to":[15.2,16,8],"rotation":{"origin":[8,8,8],"axis":"y","angle":45,"rescale":true},"shade":false,
                 "faces":{"north":{"uv":[0,0,16,16],"texture":"#cross","tintindex":0},"south":{"uv":[0,0,16,16],"texture":"#cross","tintindex":0}}},
                {"from":[8,0,0.8],"to":[8,16,15.2],"rotation":{"origin":[8,8,8],"axis":"y","angle":45,"rescale":true},"shade":false,
                 "faces":{"west":{"uv":[0,0,16,16],"texture":"#cross","tintindex":0},"east":{"uv":[0,0,16,16],"texture":"#cross","tintindex":0}}}]}"##
            } else {
                r##"{"parent":"block/block","ambientocclusion":false,"elements":[
                {"from":[0.8,0,8],"to":[15.2,16,8],"rotation":{"origin":[8,8,8],"axis":"y","angle":45,"rescale":true},"shade":false,
                 "faces":{"north":{"uv":[0,0,16,16],"texture":"#cross"},"south":{"uv":[0,0,16,16],"texture":"#cross"}}},
                {"from":[8,0,0.8],"to":[8,16,15.2],"rotation":{"origin":[8,8,8],"axis":"y","angle":45,"rescale":true},"shade":false,
                 "faces":{"west":{"uv":[0,0,16,16],"texture":"#cross"},"east":{"uv":[0,0,16,16],"texture":"#cross"}}}]}"##
            }
        }
        "models/block/short_grass" => {
            r#"{"parent":"block/tinted_cross","textures":{"cross":"block/short_grass"}}"#
        }
        "models/block/fern" => r#"{"parent":"block/tinted_cross","textures":{"cross":"block/fern"}}"#,
        "models/block/tall_grass_bottom" => {
            r#"{"parent":"block/tinted_cross","textures":{"cross":"block/tall_grass_bottom"}}"#
        }
        "models/block/tall_grass_top" => {
            r#"{"parent":"block/tinted_cross","textures":{"cross":"block/tall_grass_top"}}"#
        }
        "blockstates/short_grass" => r#"{"variants":{"":{"model":"block/short_grass"}}}"#,
        "blockstates/fern" => r#"{"variants":{"":{"model":"block/fern"}}}"#,
        "blockstates/tall_grass" => {
            r#"{"variants":{"half=lower":{"model":"block/tall_grass_bottom"},"half=upper":{"model":"block/tall_grass_top"}}}"#
        }
        _ => return None,
    })
}

/// Reads `assets/minecraft/<path>.json` from the first pack that has it,
/// else the embedded vanilla copy.
fn read_json(packs: &[PathBuf], path: &str) -> Option<Value> {
    for pack in packs {
        let file: PathBuf = pack.join("assets/minecraft").join(format!("{path}.json"));
        if let Ok(text) = std::fs::read_to_string(&file) {
            match serde_json::from_str(&text) {
                Ok(value) => return Some(value),
                Err(error) => log(
                    LogLevel::Warning,
                    &format!("Resource pack: {} is not valid JSON ({error})", file.display()),
                ),
            }
        }
    }
    embedded(path).and_then(|text| serde_json::from_str(text).ok())
}

/// `minecraft:block/oak_leaves` → `block/oak_leaves`.
fn strip_namespace(name: &str) -> &str {
    name.split_once(':').map_or(name, |(_, rest)| rest)
}

/// A model with its parent chain merged: textures (child wins) and the
/// nearest `elements`.
struct ResolvedModel {
    textures: HashMap<String, String>,
    elements: Vec<Value>,
}

fn resolve_model(pack: &[PathBuf], name: &str) -> Option<ResolvedModel> {
    let mut textures: HashMap<String, String> = HashMap::new();
    let mut elements: Option<Vec<Value>> = None;
    let mut current = strip_namespace(name).to_string();
    for _ in 0..16 {
        let Some(json) = read_json(pack, &format!("models/{current}")) else {
            if current == name {
                log(LogLevel::Warning, &format!("Resource pack: model `{name}` not found"));
                return None;
            }
            log(LogLevel::Warning, &format!("Resource pack: parent model `{current}` not found"));
            break;
        };
        if let Some(map) = json.get("textures").and_then(Value::as_object) {
            for (key, value) in map {
                if let Some(value) = value.as_str() {
                    textures.entry(key.clone()).or_insert_with(|| value.to_string());
                }
            }
        }
        if elements.is_none() {
            elements = json.get("elements").and_then(Value::as_array).cloned();
        }
        match json.get("parent").and_then(Value::as_str) {
            Some(parent) => current = strip_namespace(parent).to_string(),
            None => break,
        }
    }
    Some(ResolvedModel {
        textures,
        elements: elements.unwrap_or_default(),
    })
}

/// Follows `#name` references to a texture path; returns the texture's file
/// name (`block/oak_leaves1` → `oak_leaves1`).
fn resolve_texture(textures: &HashMap<String, String>, reference: &str) -> Option<String> {
    let mut current = reference.to_string();
    for _ in 0..16 {
        match current.strip_prefix('#') {
            Some(key) => current = textures.get(key)?.clone(),
            None => {
                let path = strip_namespace(&current);
                let file = path.rsplit('/').next().unwrap_or(path);
                return Some(file.to_string());
            }
        }
    }
    None
}

fn number(value: Option<&Value>) -> Option<f32> {
    value.and_then(Value::as_f64).map(|v| v as f32)
}

fn vec3(value: Option<&Value>) -> Option<[f32; 3]> {
    let array = value?.as_array()?;
    if array.len() != 3 {
        return None;
    }
    Some([
        number(array.first())?,
        number(array.get(1))?,
        number(array.get(2))?,
    ])
}

const FACE_NAMES: [&str; 6] = ["west", "east", "down", "up", "north", "south"];

fn face_index(name: &str) -> Option<usize> {
    match name {
        "bottom" => Some(2),
        "top" => Some(3),
        _ => FACE_NAMES.iter().position(|n| *n == name),
    }
}

/// Rotates `p` about `origin` by `angle` degrees around `axis` (0 = X).
fn rotate_axis(p: [f32; 3], origin: [f32; 3], axis: usize, angle: f32) -> [f32; 3] {
    let (s, c) = angle.to_radians().sin_cos();
    let d = [p[0] - origin[0], p[1] - origin[1], p[2] - origin[2]];
    let r = match axis {
        0 => [d[0], d[1] * c - d[2] * s, d[1] * s + d[2] * c],
        1 => [d[0] * c + d[2] * s, d[1], -d[0] * s + d[2] * c],
        _ => [d[0] * c - d[1] * s, d[0] * s + d[1] * c, d[2]],
    };
    [r[0] + origin[0], r[1] + origin[1], r[2] + origin[2]]
}

/// Element rotation as a function of a point (pixels).
struct ElementRotation {
    origin: [f32; 3],
    /// (axis, degrees) applied in order.
    steps: Vec<(usize, f32)>,
    /// Per-axis scale about the origin applied before rotating (`rescale`).
    scale: [f32; 3],
}

impl ElementRotation {
    fn parse(value: Option<&Value>) -> Option<Self> {
        let value = value?;
        let origin = vec3(value.get("origin")).unwrap_or([8.0; 3]);
        let mut scale = [1.0; 3];
        let mut steps = Vec::new();
        if let Some(axis) = value.get("axis").and_then(Value::as_str) {
            let axis = match axis {
                "x" => 0,
                "y" => 1,
                "z" => 2,
                _ => return None,
            };
            let angle = number(value.get("angle")).unwrap_or(0.0);
            if value.get("rescale").and_then(Value::as_bool) == Some(true) {
                let factor = 1.0 / angle.to_radians().cos().abs().max(1e-3);
                for (other, s) in scale.iter_mut().enumerate() {
                    if other != axis {
                        *s = factor;
                    }
                }
            }
            steps.push((axis, angle));
        } else {
            // Free rotation (newer Blockbench / game versions): X, then Y,
            // then Z.
            for (axis, key) in ["x", "y", "z"].iter().enumerate() {
                if let Some(angle) = number(value.get(*key)) {
                    if angle != 0.0 {
                        steps.push((axis, angle));
                    }
                }
            }
        }
        if steps.is_empty() {
            return None;
        }
        Some(Self { origin, steps, scale })
    }

    fn apply(&self, p: [f32; 3]) -> [f32; 3] {
        let mut q = [0.0; 3];
        for axis in 0..3 {
            q[axis] = self.origin[axis] + (p[axis] - self.origin[axis]) * self.scale[axis];
        }
        for &(axis, angle) in &self.steps {
            q = rotate_axis(q, self.origin, axis, angle);
        }
        q
    }
}

/// Corners `[BL, BR, TR, TL]` of a face of the box `from..to` (pixels), and
/// the face's default UV rectangle `[u1, v1, u2, v2]`.
fn face_geometry(face: usize, f: [f32; 3], t: [f32; 3]) -> ([[f32; 3]; 4], [f32; 4]) {
    let (x1, y1, z1) = (f[0], f[1], f[2]);
    let (x2, y2, z2) = (t[0], t[1], t[2]);
    match face {
        // west: u along +z
        0 => (
            [[x1, y1, z1], [x1, y1, z2], [x1, y2, z2], [x1, y2, z1]],
            [z1, 16.0 - y2, z2, 16.0 - y1],
        ),
        // east: u along -z
        1 => (
            [[x2, y1, z2], [x2, y1, z1], [x2, y2, z1], [x2, y2, z2]],
            [16.0 - z2, 16.0 - y2, 16.0 - z1, 16.0 - y1],
        ),
        // down: u along +x, v along -z
        2 => (
            [[x1, y1, z1], [x2, y1, z1], [x2, y1, z2], [x1, y1, z2]],
            [x1, 16.0 - z2, x2, 16.0 - z1],
        ),
        // up: u along +x, v along +z
        3 => (
            [[x1, y2, z2], [x2, y2, z2], [x2, y2, z1], [x1, y2, z1]],
            [x1, z1, x2, z2],
        ),
        // north: u along -x
        4 => (
            [[x2, y1, z1], [x1, y1, z1], [x1, y2, z1], [x2, y2, z1]],
            [16.0 - x2, 16.0 - y2, 16.0 - x1, 16.0 - y1],
        ),
        // south: u along +x
        _ => (
            [[x1, y1, z2], [x2, y1, z2], [x2, y2, z2], [x1, y2, z2]],
            [x1, 16.0 - y2, x2, 16.0 - y1],
        ),
    }
}

/// Face direction after the blockstate's x then y rotation (90° steps).
fn rotate_face(face: usize, x_steps: u32, y_steps: u32) -> usize {
    const NORMALS: [[i32; 3]; 6] =
        [[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1]];
    let mut n = NORMALS[face];
    // Same turns as the corners (−90° about X, then about Y).
    for _ in 0..x_steps {
        n = [n[0], n[2], -n[1]];
    }
    for _ in 0..y_steps {
        n = [-n[2], n[1], n[0]];
    }
    NORMALS.iter().position(|m| *m == n).unwrap_or(face)
}

fn nearest_axis(n: [f32; 3]) -> u8 {
    let a = [n[0].abs(), n[1].abs(), n[2].abs()];
    let axis = if a[0] >= a[1] && a[0] >= a[2] {
        0
    } else if a[1] >= a[2] {
        1
    } else {
        2
    };
    (axis * 2 + usize::from(n[axis] > 0.0)) as u8
}

/// Bakes one model with a blockstate rotation. `layer_of` maps a texture
/// file name to a texture-array layer; `skip_cube` leaves plain full-cube
/// elements out (the block draws its cube itself).
fn bake_model(
    model: &ResolvedModel,
    x_rot: f32,
    y_rot: f32,
    tint_textures: bool,
    skip_cube: bool,
    layer_of: &mut dyn FnMut(&str) -> u8,
) -> BakedModel {
    let mut baked = BakedModel {
        weight: 1,
        ..Default::default()
    };
    let x_steps = ((x_rot / 90.0).round() as i32).rem_euclid(4) as u32;
    let y_steps = ((y_rot / 90.0).round() as i32).rem_euclid(4) as u32;
    let centre = [8.0; 3];
    for element in &model.elements {
        let (Some(from), Some(to)) = (vec3(element.get("from")), vec3(element.get("to"))) else {
            continue;
        };
        let rotation = ElementRotation::parse(element.get("rotation"));
        let full_cube = rotation.is_none() && from == [0.0; 3] && to == [16.0; 3];
        if full_cube {
            baked.has_full_cube = true;
            if skip_cube {
                continue;
            }
        }
        let Some(faces) = element.get("faces").and_then(Value::as_object) else {
            continue;
        };
        for (name, face_json) in faces {
            let Some(face) = face_index(name) else {
                continue;
            };
            let Some(texture) = face_json
                .get("texture")
                .and_then(Value::as_str)
                .and_then(|r| resolve_texture(&model.textures, r))
            else {
                continue;
            };
            let (mut corners, default_uv) = face_geometry(face, from, to);
            let uv = face_json
                .get("uv")
                .and_then(Value::as_array)
                .filter(|a| a.len() == 4)
                .and_then(|a| {
                    Some([number(a.first())?, number(a.get(1))?, number(a.get(2))?, number(a.get(3))?])
                })
                .unwrap_or(default_uv);
            let [u1, v1, u2, v2] = uv.map(|v| v / 16.0);
            let mut uvs = [[u1, v2], [u2, v2], [u2, v1], [u1, v1]];
            let face_turns = ((number(face_json.get("rotation")).unwrap_or(0.0) / 90.0).round() as i32)
                .rem_euclid(4) as usize;
            uvs.rotate_left(face_turns);

            for corner in &mut corners {
                if let Some(rotation) = &rotation {
                    *corner = rotation.apply(*corner);
                }
                for _ in 0..x_steps {
                    *corner = rotate_axis(*corner, centre, 0, -90.0);
                }
                for _ in 0..y_steps {
                    *corner = rotate_axis(*corner, centre, 1, -90.0);
                }
                *corner = corner.map(|v| v / 16.0);
            }
            let e1 = [
                corners[1][0] - corners[0][0],
                corners[1][1] - corners[0][1],
                corners[1][2] - corners[0][2],
            ];
            let e2 = [
                corners[3][0] - corners[0][0],
                corners[3][1] - corners[0][1],
                corners[3][2] - corners[0][2],
            ];
            let normal = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            if normal.iter().all(|v| v.abs() < 1e-8) {
                continue;
            }
            let cullface = face_json
                .get("cullface")
                .and_then(Value::as_str)
                .and_then(face_index)
                .map(|f| rotate_face(f, x_steps, y_steps) as u8);
            baked.quads.push(BakedQuad {
                corners,
                uvs,
                normal_index: nearest_axis(normal),
                material: layer_of(&texture),
                tint: tint_textures && face_json.get("tintindex").is_some(),
                cullface,
            });
        }
    }
    baked
}

/// Splits `tall_grass[half=lower]` into the blockstate name and properties.
fn parse_spec(spec: &str) -> (&str, Vec<(&str, &str)>) {
    let (name, props) = match spec.split_once('[') {
        Some((name, rest)) => (name, rest.trim_end_matches(']')),
        None => (spec, ""),
    };
    let props = props
        .split(',')
        .filter_map(|pair| pair.split_once('='))
        .map(|(k, v)| (k.trim(), v.trim()))
        .collect();
    (strip_namespace(name.trim()), props)
}

/// Whether a blockstate variant key (`half=lower,waterlogged=false`) matches
/// the wanted properties.
fn variant_matches(key: &str, wanted: &[(&str, &str)]) -> bool {
    let have: Vec<(&str, &str)> = key
        .split(',')
        .filter_map(|pair| pair.split_once('='))
        .collect();
    wanted
        .iter()
        .all(|(k, v)| have.iter().any(|(hk, hv)| hk == k && hv == v))
}

/// Bakes every variant of the blockstate `spec` from the pack at `pack`.
/// Returns `None` (after a warning) when nothing usable is found.
pub fn bake_block(
    pack: &[PathBuf],
    spec: &str,
    tint_textures: bool,
    skip_cube: bool,
    layer_of: &mut dyn FnMut(&str) -> u8,
) -> Option<Vec<BakedModel>> {
    let (name, wanted) = parse_spec(spec);
    let Some(state) = read_json(pack, &format!("blockstates/{name}")) else {
        log(LogLevel::Warning, &format!("Resource pack: blockstate `{name}` not found"));
        return None;
    };
    let mut entries: Vec<Value> = Vec::new();
    if let Some(variants) = state.get("variants").and_then(Value::as_object) {
        let chosen = variants
            .iter()
            .find(|(key, _)| !wanted.is_empty() && variant_matches(key, &wanted))
            .or_else(|| variants.iter().find(|(key, _)| key.is_empty()))
            .or_else(|| variants.iter().next());
        if let Some((_, value)) = chosen {
            match value {
                Value::Array(list) => entries.extend(list.iter().cloned()),
                other => entries.push(other.clone()),
            }
        }
    } else if let Some(parts) = state.get("multipart").and_then(Value::as_array) {
        // Parts that always apply; with none, the first part.
        let always: Vec<&Value> = parts.iter().filter(|p| p.get("when").is_none()).collect();
        let chosen = if always.is_empty() {
            parts.iter().take(1).collect()
        } else {
            always
        };
        // Multipart parts are combined into a single model.
        let mut combined = BakedModel {
            weight: 1,
            ..Default::default()
        };
        for part in chosen {
            let apply = part.get("apply");
            let entry = match apply {
                Some(Value::Array(list)) => list.first().cloned(),
                Some(other) => Some(other.clone()),
                None => None,
            };
            if let Some(model) = entry.and_then(|e| bake_entry(pack, &e, tint_textures, skip_cube, layer_of)) {
                combined.has_full_cube |= model.has_full_cube;
                combined.quads.extend(model.quads);
            }
        }
        return (!combined.quads.is_empty() || combined.has_full_cube).then_some(vec![combined]);
    }
    let models: Vec<BakedModel> = entries
        .iter()
        .filter_map(|entry| bake_entry(pack, entry, tint_textures, skip_cube, layer_of))
        .collect();
    if models.is_empty() {
        log(LogLevel::Warning, &format!("Resource pack: blockstate `{name}` has no usable model"));
        return None;
    }
    Some(models)
}

fn bake_entry(
    pack: &[PathBuf],
    entry: &Value,
    tint_textures: bool,
    skip_cube: bool,
    layer_of: &mut dyn FnMut(&str) -> u8,
) -> Option<BakedModel> {
    let model_name = entry.get("model").and_then(Value::as_str)?;
    let model = resolve_model(pack, model_name)?;
    let x = number(entry.get("x")).unwrap_or(0.0);
    let y = number(entry.get("y")).unwrap_or(0.0);
    let mut baked = bake_model(&model, x, y, tint_textures, skip_cube, layer_of);
    baked.weight = entry
        .get("weight")
        .and_then(Value::as_u64)
        .map_or(1, |w| w.clamp(1, 1000) as u32);
    Some(baked)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layers() -> impl FnMut(&str) -> u8 {
        let mut names: Vec<String> = Vec::new();
        move |name: &str| {
            if let Some(i) = names.iter().position(|n| n == name) {
                return i as u8;
            }
            names.push(name.to_string());
            (names.len() - 1) as u8
        }
    }

    #[test]
    fn embedded_cross_bakes_two_double_sided_diagonal_planes() {
        let mut layer_of = layers();
        let models = bake_block(&[PathBuf::from("/nonexistent")], "short_grass", true, false, &mut layer_of)
            .expect("embedded short grass");
        assert_eq!(models.len(), 1);
        let quads = &models[0].quads;
        assert_eq!(quads.len(), 4);
        assert!(quads.iter().all(|q| q.tint && q.cullface.is_none()));
        // Rescaled 45° planes reach from x = 0.8 to 15.2 pixels on both axes.
        for q in quads {
            for c in &q.corners {
                for v in c {
                    assert!(*v > -0.01 && *v < 1.01, "{c:?}");
                }
            }
            let dx = (q.corners[1][0] - q.corners[0][0]).abs();
            let dz = (q.corners[1][2] - q.corners[0][2]).abs();
            assert!((dx - 0.9).abs() < 0.02 && (dz - 0.9).abs() < 0.02, "{dx} {dz}");
        }
    }

    #[test]
    fn variant_properties_select_the_matching_model() {
        let mut layer_of = layers();
        let lower = bake_block(&[PathBuf::from("/nonexistent")], "tall_grass[half=lower]", true, false, &mut layer_of).unwrap();
        let upper = bake_block(&[PathBuf::from("/nonexistent")], "tall_grass[half=upper]", true, false, &mut layer_of).unwrap();
        assert_ne!(lower[0].quads[0].material, upper[0].quads[0].material);
    }

    #[test]
    fn faces_wind_counter_clockwise_and_map_uvs_like_minecraft() {
        let model = ResolvedModel {
            textures: HashMap::from([("all".to_string(), "block/stone".to_string())]),
            elements: vec![serde_json::json!({"from":[0,0,0],"to":[16,16,16],"faces":{
                "north":{"texture":"#all","cullface":"north"},"up":{"texture":"#all"}}})],
        };
        let mut layer_of = layers();
        let baked = bake_model(&model, 0.0, 0.0, false, false, &mut layer_of);
        assert!(baked.has_full_cube);
        let north = baked.quads.iter().find(|q| q.normal_index == 4).expect("north face");
        assert_eq!(north.cullface, Some(4));
        // Bottom-left seen from the north is the +X corner, uv (0, 1).
        assert_eq!(north.corners[0], [1.0, 0.0, 0.0]);
        assert_eq!(north.uvs[0], [0.0, 1.0]);
        assert!(baked.quads.iter().any(|q| q.normal_index == 3));
        // Skipping the cube leaves nothing.
        let mut layer_of = layers();
        assert!(bake_model(&model, 0.0, 0.0, false, true, &mut layer_of).quads.is_empty());
    }

    #[test]
    fn blockstate_y_rotation_turns_cullfaces() {
        assert_eq!(rotate_face(4, 0, 1), 1); // north → east
        assert_eq!(rotate_face(1, 0, 1), 5); // east → south
        assert_eq!(rotate_face(3, 0, 1), 3);
    }

    #[test]
    fn free_euler_rotation_and_missing_files_are_handled() {
        let rotation = ElementRotation::parse(Some(&serde_json::json!({"x": 90.0, "origin": [8, 8, 8]}))).unwrap();
        let p = rotation.apply([8.0, 16.0, 8.0]);
        assert!((p[1] - 8.0).abs() < 1e-4 && (p[2] - 16.0).abs() < 1e-4, "{p:?}");
        let mut layer_of = layers();
        assert!(bake_block(&[PathBuf::from("/nonexistent")], "no_such_block", true, false, &mut layer_of).is_none());
    }
}
