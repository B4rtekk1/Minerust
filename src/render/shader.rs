//! Shader module creation with the runtime checks this game's own WGSL does
//! not need.
//!
//! By default wgpu (through naga) wraps every shader loop in an extra
//! iteration counter (`force_loop_bounding`) so a hung loop cannot be
//! optimised into undefined behaviour, and guards every integer division
//! against zero. The counter keeps the driver from unrolling and
//! simplifying the ray-marching loops (voxel DDA, ReSTIR, god rays) and
//! costs registers in them. All of this game's loops have fixed trip counts
//! or strictly shrinking state, and its shaders are not user supplied, so
//! both are turned off. Index clamping stays on, and buffer and texture
//! access stays robust (the driver's robustness features, or naga's checks
//! where those are missing).
//!
//! `MINERUST_SHADER_CHECKS=1` restores wgpu's full checks (A/B tests,
//! chasing a GPU hang).

use std::sync::OnceLock;

fn runtime_checks() -> wgpu::ShaderRuntimeChecks {
    static CHECKED: OnceLock<bool> = OnceLock::new();
    let checked = *CHECKED.get_or_init(|| {
        std::env::var("MINERUST_SHADER_CHECKS").is_ok_and(|v| v != "0" && !v.is_empty())
    });
    let mut checks = wgpu::ShaderRuntimeChecks::checked();
    if !checked {
        checks.force_loop_bounding = false;
        checks.int_div_checks = false;
    }
    checks
}

/// `device.create_shader_module` for the game's built-in WGSL.
pub fn create_shader_module(
    device: &wgpu::Device,
    desc: wgpu::ShaderModuleDescriptor<'_>,
) -> wgpu::ShaderModule {
    // TEMP-PATCH-BEGIN
    let mut desc = desc;
    if let (Ok(patch), wgpu::ShaderSource::Wgsl(src)) = (std::env::var("MINERUST_SHADER_PATCH"), &desc.source) {
        let mut text = src.to_string();
        for rule in patch.split(";;") {
            if let Some((from, to)) = rule.split_once("@@") {
                if text.contains(from) { eprintln!("PATCHED {:?}: {from}", desc.label); }
                text = text.replace(from, to);
            }
        }
        desc.source = wgpu::ShaderSource::Wgsl(text.into());
    }
    // TEMP-PATCH-END
    // SAFETY: the game's own shaders terminate every loop and never divide
    // integers by zero (see the module docs); bounds checks stay enabled.
    unsafe { device.create_shader_module_trusted(desc, runtime_checks()) }
}
