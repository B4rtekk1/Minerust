use std::fs;
use std::path::Path;

use crate::logger::{LogLevel, log};
use minerust::texture::MATERIAL_LAYER_COUNT;
use minerust::{
    TEXTURE_LAYERS, TEXTURE_SIZE, generate_texture_atlas, load_texture_atlas_from_file,
};

/// Manages a file-based cache for the texture atlas binary data.
///
/// The cache stores raw RGBA texture atlas bytes on disk to avoid
/// regenerating or re-loading the atlas from source assets on every run.
struct TextureAtlasCache {
    /// Filesystem path to the cache file (e.g. `"assets/texture_atlas.cache"`).
    cache_path: String,
}

impl TextureAtlasCache {
    /// Creates a new [`TextureAtlasCache`] pointing at the given path.
    ///
    /// # Arguments
    ///
    /// * `cache_path` - Path to the cache file. The file does not need to exist yet.
    fn new(cache_path: &str) -> Self {
        Self {
            cache_path: cache_path.to_string(),
        }
    }

    /// Returns `true` if the cache file exists on disk.
    fn exists(&self) -> bool {
        Path::new(&self.cache_path).exists()
    }

    /// Attempts to read and return the raw bytes stored in the cache file.
    ///
    /// Returns `Some(bytes)` on success, or `None` if the file cannot be read.
    /// A cache written for a different layer count (an older atlas) is
    /// ignored.
    fn load(&self) -> Option<Vec<u8>> {
        let albedo = (TEXTURE_SIZE * TEXTURE_SIZE * 4 * TEXTURE_LAYERS) as usize;
        fs::read(&self.cache_path)
            .ok()
            .filter(|data| data.len() == albedo)
    }

    fn write(&self, data: &[u8]) {
        let albedo = (TEXTURE_SIZE * TEXTURE_SIZE * 4 * TEXTURE_LAYERS) as usize;
        if data.len() != albedo {
            return;
        }
        if let Err(error) = fs::write(&self.cache_path, data) {
            log(
                LogLevel::Warning,
                &format!("Failed to write texture atlas cache: {error}"),
            );
        }
    }
}

/// Generates a full mipmap chain from a 2D-array texture atlas.
///
/// Each mip level is half the size of the previous level in both dimensions
/// (clamped to a minimum of 1×1). Every input array layer is packed contiguously
/// in memory (RGBA8, 4 bytes per texel).
/// Downsampling uses a bilinear (Triangle) filter.
///
/// # Arguments
///
/// * `atlas_data`   - Raw RGBA8 pixel data for all array layers at mip level 0.
/// * `atlas_width`  - Width of a single layer in texels.
/// * `atlas_height` - Height of a single layer in texels.
///
/// # Returns
///
/// A `Vec` where index `i` holds the raw RGBA8 bytes for mip level `i`.
/// Level 0 is the original full-resolution data; subsequent levels are
/// progressively downsampled.
pub fn generate_texture_atlas_with_mipmaps(
    atlas_data: &[u8],
    atlas_width: u32,
    atlas_height: u32,
) -> Vec<Vec<u8>> {
    let mip_level_count = (atlas_width.max(atlas_height) as f32).log2().floor() as u32 + 1;
    let layers = atlas_data.len() / (atlas_width * atlas_height * 4) as usize;
    let mut mip_levels = Vec::with_capacity(mip_level_count as usize);

    // Level 0 is the unmodified source data.
    mip_levels.push(atlas_data.to_vec());

    let threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .min(8);
    for level in 1..mip_level_count {
        let src_level = level - 1;
        let src_width = (atlas_width >> src_level).max(1);
        let src_height = (atlas_height >> src_level).max(1);
        let dst_width = (atlas_width >> level).max(1);
        let dst_height = (atlas_height >> level).max(1);
        let src_layer = (src_width * src_height * 4) as usize;
        let dst_layer = (dst_width * dst_height * 4) as usize;

        let src_data = &mip_levels[src_level as usize];
        let mut level_data = vec![0u8; dst_layer * layers];
        // Downsample each array layer independently, layers in parallel.
        let per_thread = layers.div_ceil(threads);
        std::thread::scope(|scope| {
            for (chunk_index, chunk) in level_data.chunks_mut(per_thread * dst_layer).enumerate() {
                scope.spawn(move || {
                    for (i, out) in chunk.chunks_mut(dst_layer).enumerate() {
                        let layer = chunk_index * per_thread + i;
                        let pixels = &src_data[layer * src_layer..(layer + 1) * src_layer];
                        let img =
                            image::RgbaImage::from_raw(src_width, src_height, pixels.to_vec())
                                .expect("Failed to create image from mipmap level");
                        let resized = image::imageops::resize(
                            &img,
                            dst_width,
                            dst_height,
                            image::imageops::FilterType::Triangle,
                        );
                        out.copy_from_slice(&resized.into_raw());
                    }
                });
            }
        });
        mip_levels.push(level_data);
    }

    mip_levels
}

/// Uploads a texture atlas (with auto-generated mipmaps) to the GPU.
///
/// Creates a [`wgpu::Texture`] with format [`wgpu::TextureFormat::Rgba8UnormSrgb`],
/// [`MATERIAL_LAYER_COUNT`] array layers, and a full mipmap chain. All mip levels are written to the
/// GPU via [`wgpu::Queue::write_texture`].
///
/// # Arguments
///
/// * `device`       - The wgpu device used to allocate the texture.
/// * `queue`        - The wgpu queue used to upload pixel data.
/// * `atlas_data`   - Raw RGBA8 pixel data for all albedo/material layers at mip level 0.
/// * `atlas_width`  - Width of the atlas in texels.
/// * `atlas_height` - Height of the atlas in texels.
///
/// # Returns
///
/// A tuple of `(texture, view)` where `view` is a [`wgpu::TextureViewDimension::D2Array`]
/// view suitable for use in shaders as a `texture2d_array`.
pub fn create_texture_atlas_optimized(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    atlas_data: &[u8],
    atlas_width: u32,
    atlas_height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let mip_level_count = (atlas_width.max(atlas_height) as f32).log2().floor() as u32 + 1;
    let albedo_bytes = (atlas_width * atlas_height * 4 * TEXTURE_LAYERS) as usize;
    // The Minecraft PBR loader supplies albedo and material layers directly.
    // Plain PNG/cache/procedural inputs are augmented by the derived PBR fallback.
    let with_pbr;
    let atlas_data = if minerust::MOBILE {
        // The light renderer only reads the colours.
        &atlas_data[..albedo_bytes]
    } else if atlas_data.len() == albedo_bytes * 4 {
        atlas_data
    } else {
        with_pbr = minerust::texture::build_pbr_layers(atlas_data, atlas_width);
        with_pbr.as_slice()
    };
    let total_layers = if minerust::MOBILE { TEXTURE_LAYERS } else { MATERIAL_LAYER_COUNT };

    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Texture Atlas"),
        size: wgpu::Extent3d {
            width: atlas_width,
            height: atlas_height,
            depth_or_array_layers: total_layers,
        },
        mip_level_count,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });

    let mip_levels = generate_texture_atlas_with_mipmaps(atlas_data, atlas_width, atlas_height);

    // Upload each mip level with all albedo and material layers.
    for (level, level_data) in mip_levels.iter().enumerate() {
        let mip_width = (atlas_width >> level).max(1);
        let mip_height = (atlas_height >> level).max(1);

        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: level as u32,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            level_data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * mip_width),
                rows_per_image: Some(mip_height),
            },
            wgpu::Extent3d {
                width: mip_width,
                height: mip_height,
                depth_or_array_layers: total_layers,
            },
        );
    }

    let view = texture.create_view(&wgpu::TextureViewDescriptor {
        label: Some("Texture Atlas View"),
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    (texture, view)
}

/// Loads or generates the texture atlas, then uploads it to the GPU.
///
/// Resolution order for the atlas source data:
///
/// 1. **Albedo atlas** (`assets/textures.png`) combined with the Minecraft PBR
///    pack (`assets/textures-mc`) when present. `_n` normal maps and `_s`
///    specular maps are mapped onto the existing atlas layers.
/// 2. **Disk cache** (`assets/texture_atlas.cache`) — raw albedo bytes from a
///    previous run; material layers are rebuilt for the active resource pack.
/// 3. **PNG file** (`assets/textures.png`) — decoded on first run and used
///    directly; dimensions are read from the file.
/// 4. **Procedural generation** — fallback when neither asset is available;
///    produces a [`TEXTURE_SIZE`]×[`TEXTURE_SIZE`] atlas via [`generate_texture_atlas`].
///
/// After acquiring the raw pixel data the function calls
/// [`create_texture_atlas_optimized`] to build the GPU texture with mipmaps.
///
/// # Arguments
///
/// * `device` - The wgpu device used to allocate GPU resources.
/// * `queue`  - The wgpu queue used to upload pixel data.
///
/// # Returns
///
/// A tuple of `(texture, view, width, height)`:
/// - `texture` — the allocated GPU texture.
/// - `view`    — a `D2Array` texture view ready for binding in shaders.
/// - `width`   — atlas width in texels.
/// - `height`  — atlas height in texels.
pub fn load_or_generate_atlas(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> (wgpu::Texture, wgpu::TextureView, u32, u32) {
    let cache = TextureAtlasCache::new("assets/texture_atlas.cache");

    let have_packs = !minerust::core::resource_packs::resource_packs().is_empty();
    let (atlas_data, atlas_width, atlas_height) = if have_packs {
        let (albedo, width, height) = match load_texture_atlas_from_file("assets/textures.png") {
            Ok((data, width, height)) => (data, width, height),
            Err(error) => {
                log(
                    LogLevel::Warning,
                    &format!("Failed to load albedo atlas: {error}; trying cache"),
                );
                match cache.load() {
                    Some(data) => (data, TEXTURE_SIZE, TEXTURE_SIZE),
                    None => {
                        log(
                            LogLevel::Warning,
                            "No cached albedo atlas available; using procedural textures",
                        );
                        (generate_texture_atlas(), TEXTURE_SIZE, TEXTURE_SIZE)
                    }
                }
            }
        };
        cache.write(&albedo);
        let atlas_data = match minerust::texture::merge_resource_pack_maps(&albedo, width) {
            Ok(data) => {
                log(
                    LogLevel::Info,
                    &format!("Merged resource-pack textures and material maps ({width}x{height})"),
                );
                data
            }
            Err(error) => {
                log(
                    LogLevel::Warning,
                    &format!(
                        "Failed to load Minecraft PBR maps: {error}; deriving material maps from albedo"
                    ),
                );
                minerust::texture::build_pbr_layers(&albedo, width)
            }
        };
        (atlas_data, width, height)
    } else if cache.exists() {
        match cache.load() {
            Some(cached_data) => {
                log(
                    LogLevel::Info,
                    &format!(
                        "Loaded texture atlas from cache ({} bytes)",
                        cached_data.len()
                    ),
                );
                (cached_data, TEXTURE_SIZE, TEXTURE_SIZE)
            }
            None => {
                // Cache file exists but could not be read; fall back to generation.
                let data = generate_texture_atlas();
                (data, TEXTURE_SIZE, TEXTURE_SIZE)
            }
        }
    } else {
        match load_texture_atlas_from_file("assets/textures.png") {
            Ok((data, width, height)) => {
                log(
                    LogLevel::Info,
                    &format!(
                        "Loaded texture atlas from PNG ({} bytes, {}x{})",
                        data.len(),
                        width,
                        height
                    ),
                );
                (data, width, height)
            }
            Err(e) => {
                log(
                    LogLevel::Warning,
                    &format!(
                        "Failed to load texture atlas from PNG: {}; falling back to procedural generation",
                        e
                    ),
                );
                let data = generate_texture_atlas();
                (data, TEXTURE_SIZE, TEXTURE_SIZE)
            }
        }
    };

    if atlas_data.len() == (TEXTURE_SIZE * TEXTURE_SIZE * 4 * TEXTURE_LAYERS) as usize {
        cache.write(&atlas_data);
    }
    let (texture, view) =
        create_texture_atlas_optimized(device, queue, &atlas_data, atlas_width, atlas_height);

    (texture, view, atlas_width, atlas_height)
}
