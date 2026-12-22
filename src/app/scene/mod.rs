//! Drawing the world: everything between culling and the composited image the
//! HUD is drawn on.
//!
//! Two interchangeable renderers provide the same `Scene` type and the same
//! `State` methods (`prepare_scene`, `encode_scene`, `resize_scene`).
//! `encode_scene` may leave its last pass, on the swap-chain image, open for
//! the HUD; the HUD's pipelines use `hud_depth_stencil` to fit into it:
//!
//! - [`desktop`]: the full renderer with traced shadows, GI, reflections,
//!   god rays, TAA, bloom and auto exposure;
//! - [`mobile`] (`mobile` feature, always on for Android): a single cheap
//!   forward pass with none of those.

#[cfg(not(feature = "mobile"))]
mod desktop;
#[cfg(feature = "mobile")]
mod mobile;

#[cfg(not(feature = "mobile"))]
pub use desktop::{Scene, hud_depth_stencil};
#[cfg(feature = "mobile")]
pub use mobile::{Scene, hud_depth_stencil};

use minerust::IndirectManager;

use super::graphics::GraphicsOptions;

/// What a renderer is built from.
pub struct SceneInit<'a> {
    pub adapter: &'a wgpu::Adapter,
    pub device: &'a wgpu::Device,
    pub queue: &'a wgpu::Queue,
    pub config: &'a wgpu::SurfaceConfiguration,
    pub graphics: GraphicsOptions,
    pub uniform_buffer: &'a wgpu::Buffer,
    /// Block texture array and its sampler.
    pub texture_view: &'a wgpu::TextureView,
    pub texture_sampler: &'a wgpu::Sampler,
    pub quad_bind_group_layout: &'a wgpu::BindGroupLayout,
    pub indirect_manager: &'a mut IndirectManager,
    pub water_indirect_manager: &'a IndirectManager,
}

/// A new renderer and the frame-wide bind group (uniforms, block textures)
/// it shares with the UI.
pub struct SceneSetup {
    pub scene: Scene,
    pub uniform_bind_group_layout: wgpu::BindGroupLayout,
    pub uniform_bind_group: wgpu::BindGroup,
}

/// Camera and menu state of the frame being drawn.
#[derive(Clone, Copy)]
#[cfg_attr(feature = "mobile", allow(dead_code))]
pub struct SceneFrame {
    /// Jittered for TAA (see `Scene::next_jitter`).
    pub view_proj: glam::Mat4,
    pub view_proj_unjittered: glam::Mat4,
    pub inv_view_proj: glam::Mat4,
    pub eye_pos: glam::Vec3,
    pub sun_dir: glam::Vec3,
    /// 1 with the camera in water, else 0.
    pub is_underwater: f32,
    pub frustum_planes: [[f32; 4]; 6],
    /// `false` behind a menu shown before any world exists.
    pub render_world_scene: bool,
    pub menu_visible: bool,
    pub menu_uses_world_background: bool,
    /// Indices of `State::outline_mesh` to draw (0: no targeted block).
    pub outline_index_count: u32,
}

/// The picture behind the main menu.
fn create_menu_background_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> (wgpu::Texture, wgpu::TextureView) {
    let image = image::load_from_memory(include_bytes!("../../../assets/menu.png"))
        .expect("Failed to decode assets/menu.png")
        .to_rgba8();
    let (width, height) = image.dimensions();

    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Menu Background Texture"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });

    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        image.as_raw(),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4 * width),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );

    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}
