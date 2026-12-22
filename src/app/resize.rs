use glyphon::Resolution;

use super::state::State;

impl State {
    /// Responds to a window resize event by rebuilding every GPU resource
    /// whose dimensions are tied to the surface size.
    ///
    /// wgpu does not automatically resize textures when the OS window changes
    /// size, so every resolution-dependent resource must be explicitly
    /// recreated here.  The method is a no-op when either dimension is zero
    /// (e.g., a minimized window) to avoid creating zero-sized textures, which
    /// are invalid on most backends.
    ///
    /// # Resources rebuilt on every resize
    ///
    /// | Resource | Reason |
    /// |---|---|
    /// | Surface configuration | Swap-chain must match the new pixel dimensions. |
    /// | Depth texture (MSAA) | Multisampled depth must match the color target size. |
    /// | MSAA color texture | Render target size changed. |
    /// | Opaque scene color texture + water bind group | Reflection targets must match the surface. |
    /// | `depth_resolve_bind_group` | References the new multisampled depth view. |
    /// | `glyphon` viewport | Text renderer needs the physical resolution for HiDPI. |
    /// | Scene color texture + view | MSAA resolve target for the composite pass. |
    /// | `composite_bind_group` | References the new scene color view. |
    /// | Hi-Z texture + mips + bind groups | When the half-resolution base dimensions change. |
    ///
    /// # Hi-Z conditional rebuild
    /// The Hi-Z base dimensions are `max(1, floor(surface / 2))` per axis.
    /// Because both the texture dimensions and the mip count depend on the
    /// surface size, the Hi-Z resources are rebuilt when their base dimensions
    /// differ from the previously stored `hiz_size`.
    /// Rebuilding also rewires the two `IndirectManager` bind groups so the
    /// GPU cull compute shader continues to read from the correct texture.
    ///
    /// # Parameters
    /// - `new_size` – Physical pixel dimensions reported by winit.
    pub fn resize(&mut self, new_size: winit::dpi::PhysicalSize<u32>) {
        if new_size.width == 0 || new_size.height == 0 {
            return;
        }

        self.config.width = new_size.width;
        self.config.height = new_size.height;
        if let Some(surface) = &self.surface {
            surface.configure(&self.device, &self.config);
        }
        self.viewport.update(
            &self.queue,
            Resolution {
                width: new_size.width,
                height: new_size.height,
            },
        );
        self.resize_scene();
    }
}
