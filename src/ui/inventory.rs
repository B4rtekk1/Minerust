use minerust::{Inventory, ItemStack, Vertex, block_for_item};

/// Large, readable slots for the full-screen inventory overlay.
const SLOT: f32 = 64.0;
const GAP: f32 = 8.0;
const WIDTH: f32 = SLOT * 9.0 + GAP * 10.0;
const HEIGHT: f32 = 440.0;

#[derive(Clone, Copy)]
pub struct InventoryLayout {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    /// Size relative to the desktop panel (1 there): phones have small,
    /// dense screens, so the panel fills them.
    pub scale: f32,
}

impl InventoryLayout {
    pub fn new(width: u32, height: u32) -> Self {
        let scale = if minerust::MOBILE {
            (width as f32 / WIDTH).min(height as f32 / HEIGHT) * 0.92
        } else {
            1.0
        };
        let (w, h) = (WIDTH * scale, HEIGHT * scale);
        Self { x: (width as f32 - w) * 0.5, y: (height as f32 - h) * 0.5, w, h, scale }
    }
    pub fn slot_rect(&self, slot: usize) -> (f32, f32, f32, f32) {
        let s = self.scale;
        let (row, column, top) = if slot < 27 { (slot / 9, slot % 9, self.y + 92.0 * s) }
        else { (0, slot - 27, self.y + 324.0 * s) };
        let x = self.x + (GAP + column as f32 * (SLOT + GAP)) * s;
        let y = top + row as f32 * (SLOT + GAP) * s;
        (x, y, SLOT * s, SLOT * s)
    }
    pub fn slot_at(&self, x: f32, y: f32) -> Option<usize> {
        (0..36).find(|&slot| { let (sx, sy, w, h) = self.slot_rect(slot); x >= sx && x < sx+w && y >= sy && y < sy+h })
    }
}

pub fn build_geometry(inventory: &Inventory, width: u32, height: u32) -> (Vec<Vertex>, Vec<u32>) {
    let layout = InventoryLayout::new(width, height);
    let s = layout.scale;
    let mut vertices = Vec::with_capacity(36 * 12 + 8);
    let mut indices = Vec::with_capacity(36 * 18 + 12);
    let add = |vertices: &mut Vec<Vertex>, indices: &mut Vec<u32>, x: f32, y: f32, w: f32, h: f32, color: [f32;3]| {
        let base = vertices.len() as u32;
        let normal = Vertex::pack_normal([0.0, 0.0, 1.0]);
        for (i, (px, py)) in [(x,y),(x+w,y),(x+w,y+h),(x,y+h)].into_iter().enumerate() {
            // Pixel coordinates converted to NDC; invert Y for screen origin.
            vertices.push(Vertex { position: [px / width as f32 * 2.0 - 1.0, 1.0 - py / height as f32 * 2.0, 0.0], packed: Vertex::pack_ui(normal, [color[0], color[1], color[2], 0.92], 0, i as u8) });
        }
        indices.extend_from_slice(&[base,base+1,base+2,base,base+2,base+3]);
    };
    add(&mut vertices, &mut indices, layout.x, layout.y, layout.w, layout.h, [0.06,0.07,0.09]);
    for slot in 0..36 {
        let (x,y,w,h) = layout.slot_rect(slot);
        let selected = slot == 27 + inventory.selected_hotbar as usize;
        add(&mut vertices, &mut indices, x, y, w, h, if selected {[0.95,0.78,0.24]} else {[0.36,0.40,0.46]});
        add(&mut vertices, &mut indices, x+3.0*s, y+3.0*s, w-6.0*s, h-6.0*s, [0.13,0.15,0.18]);
        if let Some(stack) = inventory.get_flat(slot) {
            let color = block_for_item(stack.item).map(|block| block.color()).unwrap_or([0.8,0.8,0.8]);
            add(&mut vertices, &mut indices, x+14.0*s, y+14.0*s, w-28.0*s, h-28.0*s, color);
        }
    }
    (vertices, indices)
}

/// Four dynamic vertices for the mouse-attached item. The renderer reuses one
/// GPU buffer and merely writes these bytes as the cursor moves.
pub fn cursor_geometry(stack: &ItemStack, x: f32, y: f32, width: u32, height: u32) -> [Vertex; 4] {
    let color = block_for_item(stack.item).map(|block| block.color()).unwrap_or([0.8, 0.8, 0.8]);
    let normal = Vertex::pack_normal([0.0, 0.0, 1.0]);
    let s = InventoryLayout::new(width, height).scale;
    let (near, far) = (10.0 * s, 48.0 * s);
    [(x + near, y + near), (x + far, y + near), (x + far, y + far), (x + near, y + far)].map(|(px, py)| Vertex {
        position: [px / width as f32 * 2.0 - 1.0, 1.0 - py / height as f32 * 2.0, 0.0],
        packed: Vertex::pack_ui(normal, [color[0], color[1], color[2], 0.92], 0, 0),
    })
}
