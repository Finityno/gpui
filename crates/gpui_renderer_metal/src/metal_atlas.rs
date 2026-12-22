use anyhow::{Context as _, Result, ensure};
use etagere::AtlasAllocator;
use gpui::{
    ATLAS_TILE_MAX_IDLE_FRAMES, AtlasBackend, AtlasInvalidationFlag, AtlasKey, AtlasState,
    AtlasTextureId, AtlasTextureKind, AtlasTextureList, AtlasTile, Bounds, DevicePixels,
    PlatformAtlas, Point, RenderMemoryGauge, RenderMemoryLedger, Scene, Size, TileId,
};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{
    MTLDevice, MTLOrigin, MTLPixelFormat, MTLRegion, MTLResource, MTLSize, MTLStorageMode,
    MTLTexture, MTLTextureDescriptor, MTLTextureUsage,
};
use parking_lot::Mutex;
use std::{borrow::Cow, cell::RefCell, ptr::NonNull, sync::Arc};

const DEFAULT_ATLAS_SIZE: Size<DevicePixels> = Size {
    width: DevicePixels(1024),
    height: DevicePixels(1024),
};

/// The largest 2D texture Metal supports on Macs and on Apple3 and later GPUs. Metal aborts
/// the process on a larger texture descriptor instead of failing.
pub(crate) const MAX_TEXTURE_SIZE: Size<DevicePixels> = Size {
    width: DevicePixels(16384),
    height: DevicePixels(16384),
};

const DEDICATED_TEXTURE_THRESHOLD: i32 = 512;
const MAX_PACKED_TILES_PER_TEXTURE: u32 = 16_384;

fn is_dedicated_size(size: Size<DevicePixels>) -> bool {
    size.width.0 > DEDICATED_TEXTURE_THRESHOLD || size.height.0 > DEDICATED_TEXTURE_THRESHOLD
}

#[must_use]
pub(crate) struct MetalAtlasFrameGuard {
    in_flight_frames: Arc<Mutex<Vec<u64>>>,
    frame: u64,
}

impl Drop for MetalAtlasFrameGuard {
    fn drop(&mut self) {
        self.in_flight_frames.lock().retain(|&id| id != self.frame);
    }
}

pub struct MetalAtlas {
    state: RefCell<AtlasState<MetalAtlasTextures>>,
    glyphs_invalidated: AtlasInvalidationFlag,
}

impl MetalAtlas {
    pub(crate) fn new(
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        supports_shared_storage: bool,
    ) -> Self {
        let state = AtlasState::new(MetalAtlasTextures {
            device,
            supports_shared_storage,
            monochrome_textures: AtlasTextureList::default(),
            polychrome_textures: AtlasTextureList::default(),
            next_texture_generation: 0,
            reuse_generation: 0,
            next_frame_id: 0,
            in_flight_frames: Arc::default(),
            oldest_at_last_reclaim: None,
            pending_deallocations: Vec::new(),
            render_memory: RenderMemoryLedger::default(),
        });
        let glyphs_invalidated = state.glyphs_invalidated_flag();
        MetalAtlas {
            state: RefCell::new(state),
            glyphs_invalidated,
        }
    }

    /// Changes when space a tile held becomes free for another one. While it
    /// stays the same, two scenes that name the same tile show the same
    /// pixels: a new tile went where none was before. After it changed,
    /// comparing instance records alone cannot detect new pixels.
    pub(crate) fn reuse_generation(&self) -> u64 {
        self.state.borrow().backend.reuse_generation
    }

    /// Metal drops the guard on completion or cancellation, possibly on another thread.
    /// Only the renderer thread accesses the atlas and recycles the frame's tiles.
    pub(crate) fn begin_frame(&self) -> MetalAtlasFrameGuard {
        let backend = &mut self.state.borrow_mut().backend;
        backend.next_frame_id = backend.next_frame_id.saturating_add(1);
        let frame = backend.next_frame_id;
        let oldest = {
            let mut frames = backend.in_flight_frames.lock();
            frames.push(frame);
            frames[0]
        };
        let guard = MetalAtlasFrameGuard {
            in_flight_frames: backend.in_flight_frames.clone(),
            frame,
        };
        backend.reclaim_tiles(Some(oldest));
        guard
    }

    /// Returns the GPU texture backing `id`, or `None` once every tile in it
    /// has been removed. A scene can still reference such a texture when a
    /// cached view replays a paint from before the image was dropped, so
    /// callers must skip those sprites rather than assume the texture exists.
    pub(crate) fn metal_texture(
        &self,
        id: AtlasTextureId,
    ) -> Option<Retained<ProtocolObject<dyn MTLTexture>>> {
        Some(self.state.borrow().backend.texture(id)?.metal_texture.clone())
    }

    /// The renderer's once-per-frame hook: marks every tile `scene` draws as used
    /// this frame, then lets one page's idle tiles go. Marking must
    /// come first so a tile drawn this very frame can never be the one retired.
    pub fn on_frame_drawn(&self, scene: &Scene) {
        let mut lock = self.state.borrow_mut();
        lock.note_frame_drawn(scene);
        lock.retire_unused(ATLAS_TILE_MAX_IDLE_FRAMES);
    }

    /// Device bytes the atlas's textures hold, as (monochrome, polychrome).
    /// Read by the renderer's GPU stats logging.
    pub(crate) fn allocated_bytes(&self) -> (u64, u64) {
        self.state.borrow().backend.allocated_bytes()
    }
}

struct PendingTileDeallocation {
    required_frame: u64,
    texture_id: AtlasTextureId,
    texture_generation: u64,
    tile_id: TileId,
}

struct MetalAtlasTextures {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    supports_shared_storage: bool,
    monochrome_textures: AtlasTextureList<MetalAtlasTexture>,
    polychrome_textures: AtlasTextureList<MetalAtlasTexture>,
    next_texture_generation: u64,
    reuse_generation: u64,
    next_frame_id: u64,
    in_flight_frames: Arc<Mutex<Vec<u64>>>,
    oldest_at_last_reclaim: Option<u64>,
    pending_deallocations: Vec<PendingTileDeallocation>,
    /// What this atlas has reported into the process-wide render memory
    /// gauges; refreshed whenever a page is created or freed.
    render_memory: RenderMemoryLedger,
}

impl PlatformAtlas for MetalAtlas {
    fn get_or_insert_svg_with(
        &self,
        key: gpui::RenderSvgParams,
        build: &mut dyn FnMut() -> Result<Option<gpui::SvgAlphaMask>>,
    ) -> Result<Option<gpui::AtlasEntry>> {
        self.state.borrow_mut().get_or_insert_svg_with(key, build)
    }

    fn max_texture_dimension(&self) -> DevicePixels {
        MAX_TEXTURE_SIZE.width
    }

    fn get_or_insert_with<'a>(
        &self,
        key: AtlasKey,
        build: &mut dyn FnMut() -> Result<Option<(Size<DevicePixels>, Cow<'a, [u8]>)>>,
    ) -> Result<Option<AtlasTile>> {
        self.state.borrow_mut().get_or_insert_with(key, build)
    }

    fn remove(&self, key: &AtlasKey) {
        self.state.borrow_mut().remove(key);
    }

    fn remove_where(&self, predicate: &mut dyn FnMut(&AtlasKey) -> bool) {
        self.state.borrow_mut().remove_where(predicate);
    }

    fn texture_bytes(&self, texture_id: AtlasTextureId) -> usize {
        self.state.borrow().texture_bytes(texture_id)
    }

    fn take_glyphs_invalidated(&self) -> bool {
        self.glyphs_invalidated.take()
    }

    fn glyph_generation(&self) -> Option<u64> {
        Some(self.glyphs_invalidated.generation())
    }

    fn note_frame_drawn(&self, scene: &Scene) {
        self.state.borrow_mut().note_frame_drawn(scene);
    }

    fn retire_unused(&self, max_idle_frames: u64) {
        self.state.borrow_mut().retire_unused(max_idle_frames);
    }

    fn frame_index(&self) -> u64 {
        self.state.borrow().frame_index()
    }

    #[cfg(any(test, feature = "test-support", feature = "bench-support"))]
    fn contains(&self, key: &AtlasKey) -> bool {
        self.state.borrow().contains(key)
    }
}

impl AtlasBackend for MetalAtlasTextures {
    fn insert(
        &mut self,
        kind: AtlasTextureKind,
        is_image: bool,
        size: Size<DevicePixels>,
        bytes: &[u8],
    ) -> Result<AtlasTile> {
        let upload = AtlasUpload::new(kind, size, bytes)?;
        if !self.pending_deallocations.is_empty() {
            let oldest = self.in_flight_frames.lock().first().copied();
            self.reclaim_tiles(oldest);
        }
        let tile = self.allocate(size, kind, is_image)?;
        let texture = self
            .texture(tile.texture_id)
            .context("looking up allocated atlas texture")?;
        texture.upload(tile.bounds.origin, &upload)?;
        Ok(tile)
    }

    fn remove(&mut self, tile: AtlasTile) {
        let id = tile.texture_id;
        let required_frame = self.in_flight_frames.lock().last().copied();

        let Some(textures) = self.textures_mut(id.kind) else {
            return;
        };

        let Some(texture_slot) = textures.textures.get_mut(id.index as usize) else {
            return;
        };

        let mut dropped_generation = None;
        let mut deferred_deallocation = None;
        let mut freed_space = false;

        if let Some(mut texture) = texture_slot.take() {
            if texture.id != id {
                *texture_slot = Some(texture);
                return;
            }
            texture.decrement_ref_count();
            if texture.is_unreferenced() {
                textures.free_list.push(id.index as usize);
                dropped_generation = Some(texture.generation);
                freed_space = true;
            } else {
                if let Some(required_frame) = required_frame {
                    deferred_deallocation = Some(PendingTileDeallocation {
                        required_frame,
                        texture_id: id,
                        texture_generation: texture.generation,
                        tile_id: tile.tile_id,
                    });
                } else {
                    texture.deallocate_tile(tile.tile_id);
                    freed_space = true;
                }
                *texture_slot = Some(texture);
            }
        }

        if freed_space {
            self.reuse_generation = self.reuse_generation.wrapping_add(1);
        }
        if let Some(generation) = dropped_generation {
            self.pending_deallocations
                .retain(|entry| entry.texture_id != id || entry.texture_generation != generation);
            self.publish_memory();
        } else if let Some(entry) = deferred_deallocation {
            self.pending_deallocations.push(entry);
        }
    }

    fn texture_bytes(&self, texture_id: AtlasTextureId) -> usize {
        self.texture(texture_id)
            .map_or(0, |texture| texture.byte_size)
    }
}

impl MetalAtlasTextures {
    fn textures(&self, kind: AtlasTextureKind) -> Option<&AtlasTextureList<MetalAtlasTexture>> {
        match kind {
            AtlasTextureKind::Monochrome => Some(&self.monochrome_textures),
            AtlasTextureKind::Polychrome => Some(&self.polychrome_textures),
            AtlasTextureKind::Subpixel => None,
        }
    }

    fn textures_mut(
        &mut self,
        kind: AtlasTextureKind,
    ) -> Option<&mut AtlasTextureList<MetalAtlasTexture>> {
        match kind {
            AtlasTextureKind::Monochrome => Some(&mut self.monochrome_textures),
            AtlasTextureKind::Polychrome => Some(&mut self.polychrome_textures),
            AtlasTextureKind::Subpixel => None,
        }
    }

    /// Device bytes the pages hold, as (monochrome, polychrome).
    fn allocated_bytes(&self) -> (u64, u64) {
        fn total(list: &AtlasTextureList<MetalAtlasTexture>) -> u64 {
            list.textures
                .iter()
                .flatten()
                .map(|texture| texture.metal_texture.allocatedSize() as u64)
                .sum()
        }
        (
            total(&self.monochrome_textures),
            total(&self.polychrome_textures),
        )
    }

    fn publish_memory(&mut self) {
        let (monochrome, polychrome) = self.allocated_bytes();
        self.render_memory
            .publish(RenderMemoryGauge::AtlasMonochrome, monochrome);
        self.render_memory
            .publish(RenderMemoryGauge::AtlasPolychrome, polychrome);
    }

    fn reclaim_tiles(&mut self, oldest: Option<u64>) {
        if self.oldest_at_last_reclaim == oldest {
            return;
        }
        self.oldest_at_last_reclaim = oldest;
        for entry in self.pending_deallocations.extract_if(.., |entry| {
            oldest.is_none_or(|frame| entry.required_frame < frame)
        }) {
            let textures = match entry.texture_id.kind {
                AtlasTextureKind::Monochrome => &mut self.monochrome_textures,
                AtlasTextureKind::Polychrome => &mut self.polychrome_textures,
                AtlasTextureKind::Subpixel => continue,
            };
            if let Some(texture) = textures
                .textures
                .get_mut(entry.texture_id.index as usize)
                .and_then(Option::as_mut)
                && texture.generation == entry.texture_generation
            {
                texture.deallocate_tile(entry.tile_id);
                self.reuse_generation = self.reuse_generation.wrapping_add(1);
            }
        }
    }

    fn allocate(
        &mut self,
        size: Size<DevicePixels>,
        texture_kind: AtlasTextureKind,
        is_image: bool,
    ) -> Result<AtlasTile> {
        // No page can hold it, and a page pushed for it would stay empty.
        if size.width.0 > MAX_TEXTURE_SIZE.width.0 || size.height.0 > MAX_TEXTURE_SIZE.height.0 {
            anyhow::bail!(
                "atlas tile {}x{} exceeds the {}x{} page limit",
                size.width.0,
                size.height.0,
                MAX_TEXTURE_SIZE.width.0,
                MAX_TEXTURE_SIZE.height.0
            );
        }
        ensure!(
            size.width.0 > 0
                && size.height.0 > 0
                && size.width <= MAX_TEXTURE_SIZE.width
                && size.height <= MAX_TEXTURE_SIZE.height,
            "atlas tile dimensions {size:?} exceed maximum texture size {MAX_TEXTURE_SIZE:?}"
        );
        let dedicated = is_dedicated_size(size);
        if !dedicated {
            let textures = self
                .textures_mut(texture_kind)
                .context("Metal does not render subpixel sprites")?;

            if let Some(tile) = textures
                .iter_mut()
                .rev()
                .filter(|texture| !texture.dedicated && texture.is_image == is_image)
                .find_map(|texture| texture.allocate(size))
            {
                return Ok(tile);
            }
        }

        let texture = self.push_texture(size, texture_kind, dedicated, is_image)?;
        texture.allocate(size).context("allocating atlas tile")
    }

    fn push_texture(
        &mut self,
        min_size: Size<DevicePixels>,
        kind: AtlasTextureKind,
        dedicated: bool,
        is_image: bool,
    ) -> Result<&mut MetalAtlasTexture> {
        let size = if dedicated {
            min_size.min(&MAX_TEXTURE_SIZE)
        } else {
            DEFAULT_ATLAS_SIZE
        };
        let texture_descriptor = MTLTextureDescriptor::new();
        // SAFETY: Both dimensions are clamped to the existing 1024..=16384 atlas size limits.
        unsafe {
            texture_descriptor.setWidth(size.width.0 as usize);
            texture_descriptor.setHeight(size.height.0 as usize);
        }
        let pixel_format;
        let usage;
        let bytes_per_pixel;
        match kind {
            AtlasTextureKind::Monochrome => {
                pixel_format = MTLPixelFormat::A8Unorm;
                usage = MTLTextureUsage::ShaderRead;
                bytes_per_pixel = 1usize;
            }
            AtlasTextureKind::Polychrome => {
                pixel_format = MTLPixelFormat::BGRA8Unorm;
                usage = MTLTextureUsage::ShaderRead;
                bytes_per_pixel = 4usize;
            }
            AtlasTextureKind::Subpixel => anyhow::bail!("Metal does not render subpixel sprites"),
        }
        let pixel_bytes = (size.width.0 as usize)
            .saturating_mul(size.height.0 as usize)
            .saturating_mul(bytes_per_pixel);
        texture_descriptor.setPixelFormat(pixel_format);
        texture_descriptor.setUsage(usage);
        // Shared memory mode can be used only on Apple GPU families
        // https://developer.apple.com/documentation/metal/mtlresourceoptions/storagemodeshared
        texture_descriptor.setStorageMode(if self.supports_shared_storage {
            MTLStorageMode::Shared
        } else {
            MTLStorageMode::Managed
        });
        let metal_texture = self
            .device
            .newTextureWithDescriptor(&texture_descriptor)
            .context("allocating atlas texture")?;
        let byte_size = metal_texture.allocatedSize().max(pixel_bytes);

        let generation = self.next_texture_generation;
        self.next_texture_generation = self.next_texture_generation.wrapping_add(1);

        let texture_list = self
            .textures_mut(kind)
            .context("Metal does not render subpixel sprites")?;

        let index = texture_list.free_list.pop().unwrap_or_else(|| {
            let index = texture_list.textures.len();
            texture_list.textures.push(None);
            index
        });

        let atlas_texture = MetalAtlasTexture {
            id: AtlasTextureId {
                index: index as u32,
                kind,
            },
            generation,
            dedicated,
            is_image,
            byte_size,
            allocator: AtlasAllocator::new(size_to_etagere(size)),
            metal_texture,
            live_atlas_keys: 0,
            allocated_tiles: 0,
        };

        texture_list.textures[index] = Some(atlas_texture);
        self.publish_memory();
        self.textures_mut(kind)
            .and_then(|list| list.textures.get_mut(index))
            .and_then(Option::as_mut)
            .context("looking up the atlas texture just created")
    }

    fn texture(&self, id: AtlasTextureId) -> Option<&MetalAtlasTexture> {
        self.textures(id.kind)?
            .textures
            .get(id.index as usize)?
            .as_ref()
    }
}

struct MetalAtlasTexture {
    id: AtlasTextureId,
    generation: u64,
    dedicated: bool,
    is_image: bool,
    byte_size: usize,
    allocator: AtlasAllocator,
    metal_texture: Retained<ProtocolObject<dyn MTLTexture>>,
    live_atlas_keys: u32,
    allocated_tiles: u32,
}

impl MetalAtlasTexture {
    fn allocate(&mut self, size: Size<DevicePixels>) -> Option<AtlasTile> {
        if !self.dedicated && self.allocated_tiles >= MAX_PACKED_TILES_PER_TEXTURE {
            return None;
        }
        let allocation = self.allocator.allocate(size_to_etagere(size))?;
        let tile = AtlasTile {
            texture_id: self.id,
            tile_id: allocation.id.into(),
            bounds: Bounds {
                origin: point_from_etagere(allocation.rectangle.min),
                size,
            },
            padding: 0,
        };
        self.live_atlas_keys += 1;
        self.allocated_tiles += 1;
        Some(tile)
    }

    fn deallocate_tile(&mut self, tile_id: TileId) {
        self.allocator.deallocate(tile_id.into());
        self.allocated_tiles -= 1;
    }

    fn upload(&self, origin: Point<DevicePixels>, upload: &AtlasUpload<'_>) -> Result<()> {
        ensure!(
            self.id.kind == upload.kind,
            "atlas upload kind does not match texture"
        );
        ensure!(
            origin.x.0 >= 0
                && origin.y.0 >= 0
                && (origin.x.0 as usize)
                    .checked_add(upload.size.width.0 as usize)
                    .is_some_and(|end| end <= self.metal_texture.width())
                && (origin.y.0 as usize)
                    .checked_add(upload.size.height.0 as usize)
                    .is_some_and(|end| end <= self.metal_texture.height()),
            "atlas upload is outside texture bounds"
        );
        let region = MTLRegion {
            origin: MTLOrigin {
                x: origin.x.0 as usize,
                y: origin.y.0 as usize,
                z: 0,
            },
            size: MTLSize {
                width: upload.size.width.0 as usize,
                height: upload.size.height.0 as usize,
                depth: 1,
            },
        };
        // SAFETY: Validated bytes cover every row of the checked region in this CPU-accessible texture.
        // The borrowed bytes remain live for the copy; GPU ordering is a separate caller requirement.
        unsafe {
            self.metal_texture
                .replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                    region,
                    0,
                    NonNull::from(upload.bytes).cast(),
                    upload.bytes_per_row,
                );
        }
        Ok(())
    }

    fn decrement_ref_count(&mut self) {
        self.live_atlas_keys = self.live_atlas_keys.saturating_sub(1);
    }

    fn is_unreferenced(&self) -> bool {
        self.live_atlas_keys == 0
    }
}

struct AtlasUpload<'a> {
    kind: AtlasTextureKind,
    size: Size<DevicePixels>,
    bytes: &'a [u8],
    bytes_per_row: usize,
}

impl<'a> AtlasUpload<'a> {
    fn new(kind: AtlasTextureKind, size: Size<DevicePixels>, bytes: &'a [u8]) -> Result<Self> {
        ensure!(
            size.width.0 > 0 && size.height.0 > 0,
            "atlas dimensions must be positive"
        );
        let bytes_per_pixel = match kind {
            AtlasTextureKind::Monochrome => 1,
            AtlasTextureKind::Polychrome => 4,
            AtlasTextureKind::Subpixel => anyhow::bail!("Metal does not render subpixel sprites"),
        };
        let bytes_per_row = (size.width.0 as usize)
            .checked_mul(bytes_per_pixel)
            .context("calculating atlas row byte count")?;
        let byte_count = bytes_per_row
            .checked_mul(size.height.0 as usize)
            .context("calculating atlas byte count")?;
        ensure!(
            bytes.len() >= byte_count,
            "atlas upload byte length is {}, expected at least {byte_count}",
            bytes.len()
        );
        Ok(Self {
            kind,
            size,
            bytes,
            bytes_per_row,
        })
    }
}

fn size_to_etagere(size: Size<DevicePixels>) -> etagere::Size {
    etagere::Size::new(size.width.into(), size.height.into())
}

fn point_from_etagere(value: etagere::Point) -> Point<DevicePixels> {
    Point {
        x: DevicePixels::from(value.x),
        y: DevicePixels::from(value.y),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{PlatformAtlas, point, size};
    use objc2_metal::{MTLCreateSystemDefaultDevice, MTLGPUFamily};
    use std::borrow::Cow;

    #[test]
    fn test_remove_clears_stale_keys_from_tiles_by_key() {
        let Some(atlas) = create_atlas() else { return };

        let small = Size {
            width: DevicePixels(64),
            height: DevicePixels(64),
        };

        let key_a = make_image_key(1, 0);
        let key_b = make_image_key(2, 0);
        let key_c = make_image_key(3, 0);

        let tile_a = insert_tile(&atlas, key_a.clone(), small);
        let tile_b = insert_tile(&atlas, key_b.clone(), small);
        let tile_c = insert_tile(&atlas, key_c.clone(), small);

        assert_eq!(tile_a.texture_id, tile_b.texture_id);
        assert_eq!(tile_b.texture_id, tile_c.texture_id);

        // Remove A: texture still has B and C, so it stays.
        // The key for A must be removed from tiles_by_key.
        atlas.remove(&key_a);

        // Remove B: texture still has C.
        atlas.remove(&key_b);

        // Remove C: texture becomes unreferenced and is deleted.
        atlas.remove(&key_c);

        // Re-inserting A must allocate a fresh tile on a new texture,
        // NOT return a stale tile referencing the deleted texture.
        let tile_a2 = insert_tile(&atlas, key_a, small);
        assert_eq!(tile_a2.texture_id, tile_a.texture_id);

        // The texture must actually exist — this would panic before the fix.
        assert!(atlas.metal_texture(tile_a2.texture_id).is_some());
    }

    /// The generation moves when a tile's space can hold another tile, which
    /// for one a frame still reads is when that frame is done.
    #[test]
    fn test_reuse_generation_follows_freed_space_only() {
        let Some(atlas) = create_atlas() else { return };
        let side = size(DevicePixels(64), DevicePixels(64));
        let start = atlas.reuse_generation();
        for id in 1..=4 {
            insert_tile(&atlas, make_image_key(id, 0), side);
        }
        assert_eq!(atlas.reuse_generation(), start, "a new tile goes where none was");

        atlas.remove(&make_image_key(1, 0));
        let removed = atlas.reuse_generation();
        assert_ne!(removed, start, "no frame reads the tile, so its space is free");

        let frame = atlas.begin_frame();
        atlas.remove(&make_image_key(2, 0));
        assert_eq!(atlas.reuse_generation(), removed, "the frame still reads the tile");
        drop(frame);
        drop(atlas.begin_frame());
        let reclaimed = atlas.reuse_generation();
        assert_ne!(reclaimed, removed, "its space is free once the frame is done");

        atlas.remove(&make_image_key(3, 0));
        let before_last = atlas.reuse_generation();
        atlas.remove(&make_image_key(4, 0));
        assert_ne!(atlas.reuse_generation(), before_last, "the texture went with its last tile");
    }

    #[test]
    fn test_metal_texture_is_none_after_last_tile_removed() {
        let Some(atlas) = create_atlas() else { return };

        let key = make_image_key(1, 0);
        let tile = insert_tile(
            &atlas,
            key.clone(),
            Size {
                width: DevicePixels(64),
                height: DevicePixels(64),
            },
        );
        assert!(atlas.metal_texture(tile.texture_id).is_some());

        // A scene built before the removal may still carry `tile`; looking its
        // texture up must report the gap instead of panicking.
        atlas.remove(&key);
        assert!(atlas.metal_texture(tile.texture_id).is_none());
    }

    #[test]
    fn test_invalid_upload_does_not_allocate() {
        let Some(atlas) = create_atlas() else { return };
        let mut state = atlas.state.borrow_mut();
        for (kind, short_bytes, short_error) in [
            (
                AtlasTextureKind::Monochrome,
                &[][..],
                "atlas upload byte length is 0, expected at least 1",
            ),
            (
                AtlasTextureKind::Polychrome,
                &[0][..],
                "atlas upload byte length is 1, expected at least 4",
            ),
        ] {
            for (width, height, bytes, expected_error) in [
                (1, 1, short_bytes, short_error),
                (0, 1, &[][..], "atlas dimensions must be positive"),
                (1, 0, &[][..], "atlas dimensions must be positive"),
                (i32::MIN, 1, &[][..], "atlas dimensions must be positive"),
                (1, i32::MIN, &[][..], "atlas dimensions must be positive"),
            ] {
                assert_eq!(
                    state
                        .backend
                        .insert(
                            kind,
                            true,
                            size(DevicePixels(width), DevicePixels(height)),
                            bytes,
                        )
                        .err()
                        .map(|error| error.to_string()),
                    Some(expected_error.to_owned())
                );
                for textures in [
                    &state.backend.monochrome_textures,
                    &state.backend.polychrome_textures,
                ] {
                    assert_eq!((textures.textures.len(), textures.free_list.len()), (0, 0));
                }
            }
        }
        assert_eq!(state.backend.allocated_bytes(), (0, 0));
    }

    #[test]
    fn test_texture_upload_preserves_pixel_layout() -> Result<()> {
        let Some(atlas) = create_atlas() else { return Ok(()) };
        let mut state = atlas.state.borrow_mut();
        for (kind, bytes_per_pixel) in [
            (AtlasTextureKind::Monochrome, 1),
            (AtlasTextureKind::Polychrome, 4),
        ] {
            let texture = state.backend.push_texture(
                size(DevicePixels(8), DevicePixels(8)),
                kind,
                false,
                true,
            )?;
            texture.upload(
                Point::default(),
                &AtlasUpload::new(
                    kind,
                    size(DevicePixels(8), DevicePixels(8)),
                    &vec![0; 8 * 8 * bytes_per_pixel],
                )?,
            )?;
            let pixels = (1..=3 * 2 * bytes_per_pixel)
                .map(|value| value as u8)
                .collect::<Vec<_>>();
            texture.upload(
                point(DevicePixels(2), DevicePixels(3)),
                &AtlasUpload::new(kind, size(DevicePixels(3), DevicePixels(2)), &pixels)?,
            )?;
            let mut actual = vec![0; 8 * 8 * bytes_per_pixel];
            unsafe {
                texture
                    .metal_texture
                    .getBytes_bytesPerRow_fromRegion_mipmapLevel(
                        NonNull::from(actual.as_mut_slice()).cast(),
                        8 * bytes_per_pixel,
                        MTLRegion {
                            origin: MTLOrigin { x: 0, y: 0, z: 0 },
                            size: MTLSize {
                                width: 8,
                                height: 8,
                                depth: 1,
                            },
                        },
                        0,
                    );
            }
            let mut expected = vec![0; actual.len()];
            for row in 0..2 {
                let start = ((row + 3) * 8 + 2) * bytes_per_pixel;
                let source = row * 3 * bytes_per_pixel;
                expected[start..start + 3 * bytes_per_pixel]
                    .copy_from_slice(&pixels[source..source + 3 * bytes_per_pixel]);
            }
            assert_eq!(actual, expected);
        }
        Ok(())
    }

    #[test]
    fn test_oversized_tiles_use_dedicated_exact_size_textures() {
        let Some(atlas) = create_atlas() else { return };

        let wide = size(DevicePixels(1400), DevicePixels(300));
        let small = size(DevicePixels(32), DevicePixels(32));

        let wide_key = make_image_key(1, 0);
        let small_key = make_image_key(2, 0);

        let wide_tile = insert_tile(&atlas, wide_key.clone(), wide);
        let small_tile = insert_tile(&atlas, small_key, small);

        assert_ne!(wide_tile.texture_id, small_tile.texture_id);
        let wide_texture = atlas
            .metal_texture(wide_tile.texture_id)
            .expect("wide texture should exist");
        assert_eq!(wide_texture.width(), 1400);
        assert_eq!(wide_texture.height(), 300);
        assert_eq!(
            atlas.texture_bytes(wide_tile.texture_id),
            wide_texture.allocatedSize().max(1400 * 300 * 4)
        );

        atlas.remove(&wide_key);
        assert!(atlas.metal_texture(wide_tile.texture_id).is_none());
        assert!(atlas.metal_texture(small_tile.texture_id).is_some());
    }

    #[test]
    fn test_in_flight_packed_tile_deallocation_waits_for_frame_completion() {
        let Some(atlas) = create_atlas() else { return };

        let small = size(DevicePixels(64), DevicePixels(64));
        let medium = size(DevicePixels(500), DevicePixels(500));

        let keeper_tile = insert_tile(&atlas, make_image_key(1, 0), small);
        let key_a = make_image_key(2, 0);
        let tile_a = insert_tile(&atlas, key_a.clone(), medium);
        let tile_b = insert_tile(&atlas, make_image_key(3, 0), medium);
        assert_eq!(keeper_tile.texture_id, tile_a.texture_id);
        assert_eq!(keeper_tile.texture_id, tile_b.texture_id);

        let frame_guard = atlas.begin_frame();
        atlas.remove(&key_a);

        let key_in_flight = make_image_key(4, 0);
        let tile_while_in_flight = insert_tile(&atlas, key_in_flight.clone(), medium);
        assert_ne!(tile_while_in_flight.texture_id, keeper_tile.texture_id);
        atlas.remove(&key_in_flight);

        drop(frame_guard);

        let tile_after_complete = insert_tile(&atlas, make_image_key(5, 0), medium);
        assert_eq!(tile_after_complete.texture_id, keeper_tile.texture_id);
    }

    #[test]
    fn test_cancelled_frame_does_not_retire_earlier_in_flight_frame() {
        let Some(atlas) = create_atlas() else { return };

        let small = size(DevicePixels(64), DevicePixels(64));
        let medium = size(DevicePixels(500), DevicePixels(500));

        let keeper_tile = insert_tile(&atlas, make_image_key(1, 0), small);
        let key_a = make_image_key(2, 0);
        let tile_a = insert_tile(&atlas, key_a.clone(), medium);
        let tile_b = insert_tile(&atlas, make_image_key(3, 0), medium);
        assert_eq!(keeper_tile.texture_id, tile_a.texture_id);
        assert_eq!(keeper_tile.texture_id, tile_b.texture_id);

        let frame_one = atlas.begin_frame();
        atlas.remove(&key_a);
        let frame_two = atlas.begin_frame();
        drop(frame_two);

        let key_while_frame_one_active = make_image_key(4, 0);
        let tile_while_active = insert_tile(&atlas, key_while_frame_one_active.clone(), medium);
        assert_ne!(tile_while_active.texture_id, keeper_tile.texture_id);
        atlas.remove(&key_while_frame_one_active);

        drop(frame_one);

        let tile_after_frame_one = insert_tile(&atlas, make_image_key(5, 0), medium);
        assert_eq!(tile_after_frame_one.texture_id, keeper_tile.texture_id);
    }

    #[test]
    fn test_transient_and_small_keeper_cycles_do_not_fragment_pages() {
        let Some(atlas) = create_atlas() else { return };

        for (base_id, transient_side) in [(0usize, 1000i32), (100usize, 500i32)] {
            let transient_size = size(DevicePixels(transient_side), DevicePixels(transient_side));
            let keeper_size = size(DevicePixels(8), DevicePixels(8));
            for step in 0..17 {
                let transient_key = make_image_key(base_id + step * 2, 0);
                let keeper_key = make_image_key(base_id + step * 2 + 1, 0);
                insert_tile(&atlas, transient_key.clone(), transient_size);
                insert_tile(&atlas, keeper_key, keeper_size);
                atlas.remove(&transient_key);
            }
        }

        let live_polychrome_textures = atlas
            .state
            .borrow()
            .backend
            .polychrome_textures
            .textures
            .iter()
            .filter(|slot| slot.is_some())
            .count();
        assert_eq!(live_polychrome_textures, 1);
    }

    #[test]
    fn test_oversized_tile_is_refused_without_a_page() {
        let Some(atlas) = create_atlas() else {
            return;
        };
        let mut state = atlas.state.borrow_mut();
        for (width, height) in [(16385, 1), (1, 16385)] {
            let bytes = vec![0u8; width * height];
            assert_eq!(
                state
                    .backend
                    .insert(
                        AtlasTextureKind::Monochrome,
                        false,
                        size(DevicePixels(width as i32), DevicePixels(height as i32)),
                        &bytes,
                    )
                    .err()
                    .map(|error| error.to_string()),
                Some(format!(
                    "atlas tile {width}x{height} exceeds the 16384x16384 page limit"
                ))
            );
            let textures = &state.backend.monochrome_textures;
            assert_eq!((textures.textures.len(), textures.free_list.len()), (0, 0));
        }
        assert_eq!(state.backend.allocated_bytes(), (0, 0));
    }

    impl MetalAtlas {
        fn published_bytes(&self) -> (u64, u64) {
            let lock = self.state.borrow();
            (
                lock.backend
                    .render_memory
                    .published(RenderMemoryGauge::AtlasMonochrome),
                lock.backend
                    .render_memory
                    .published(RenderMemoryGauge::AtlasPolychrome),
            )
        }

        fn contains_key(&self, key: &AtlasKey) -> bool {
            self.state.borrow().contains(key)
        }

        fn texture_is_live(&self, id: AtlasTextureId) -> bool {
            self.state.borrow().backend.texture(id).is_some()
        }
    }

    #[test]
    fn test_atlas_pages_are_reported_to_the_render_memory_gauges() {
        let Some(atlas) = create_atlas() else {
            return;
        };
        const MIB: u64 = 1024 * 1024;
        let key = make_image_key(1, 0);
        let small = Size {
            width: DevicePixels(64),
            height: DevicePixels(64),
        };
        insert_tile(&atlas, key.clone(), small);

        let (monochrome, polychrome) = atlas.allocated_bytes();
        assert_eq!(monochrome, 0);
        assert!(
            polychrome >= 4 * MIB,
            "a default 1024² BGRA8 page holds 4 MiB, got {polychrome}"
        );
        assert_eq!(atlas.published_bytes(), (0, polychrome));
        // The gauge sums every live atlas in the process, so it holds at
        // least this one's page whatever the other tests are doing.
        assert!(gpui::render_memory_gauges().atlas_polychrome_bytes >= polychrome);

        // Removing the only tile frees the page, and the report follows.
        atlas.remove(&key);
        assert_eq!(atlas.allocated_bytes(), (0, 0));
        assert_eq!(atlas.published_bytes(), (0, 0));
    }

    fn make_glyph_key(glyph_id: u32) -> AtlasKey {
        AtlasKey::Glyph(gpui::RenderGlyphParams {
            font_id: gpui::FontId(0),
            glyph_id: gpui::GlyphId(glyph_id),
            font_size: gpui::px(14.0),
            subpixel_variant: Default::default(),
            scale_factor: 2.0,
            is_emoji: false,
            subpixel_rendering: false,
            dilation: 0,
        })
    }

    fn scene_drawing(tiles: &[AtlasTile]) -> Scene {
        let mut scene = Scene::default();
        for tile in tiles {
            scene.monochrome_sprites.push(gpui::MonochromeSprite {
                rounded_clip: 0,
                clip_padding: 0,
                order: 0,
                pad: 0,
                bounds: Default::default(),
                content_mask: Default::default(),
                color: gpui::transparent_black(),
                effect: Default::default(),
                tile: *tile,
                transformation: gpui::TransformationMatrix::unit(),
            });
        }
        scene
    }

    /// Runs `frames` frames drawing `drawn`, retiring after each like the renderer.
    fn run_frames(atlas: &MetalAtlas, frames: u64, drawn: &[AtlasTile]) {
        let scene = scene_drawing(drawn);
        for _ in 0..frames {
            atlas.on_frame_drawn(&scene);
        }
    }

    const IDLE: u64 = ATLAS_TILE_MAX_IDLE_FRAMES;

    #[test]
    fn test_tile_drawn_this_frame_is_not_retired() {
        let Some(atlas) = create_atlas() else {
            return;
        };
        let small = Size {
            width: DevicePixels(16),
            height: DevicePixels(16),
        };
        let hot_key = make_glyph_key(1);
        let hot = insert_tile(&atlas, hot_key.clone(), small);

        // Well past the idle window, but the scene names the tile every frame.
        run_frames(&atlas, IDLE * 3, &[hot]);

        assert!(atlas.contains_key(&hot_key));
        assert!(atlas.texture_is_live(hot.texture_id));
        let mut rebuilt = false;
        let again = atlas
            .get_or_insert_with(hot_key, &mut || {
                rebuilt = true;
                Ok(None)
            })
            .expect("lookup succeeds");
        assert!(!rebuilt, "a hot tile must be served from the atlas");
        assert_eq!(again, Some(hot));
    }

    #[test]
    fn test_idle_glyph_tile_is_retired_and_empty_page_freed() {
        let Some(atlas) = create_atlas() else {
            return;
        };
        let small = Size {
            width: DevicePixels(16),
            height: DevicePixels(16),
        };
        let hot_key = make_glyph_key(1);
        let cold_key = make_glyph_key(2);
        let hot = insert_tile(&atlas, hot_key.clone(), small);
        let cold = insert_tile(&atlas, cold_key.clone(), small);
        assert_eq!(hot.texture_id, cold.texture_id);

        // One frame short of the window: the cold tile survives.
        run_frames(&atlas, IDLE - 1, &[hot]);
        assert!(atlas.contains_key(&cold_key));

        // The page holds a live tile, so it stays even once `cold` goes.
        run_frames(&atlas, 2, &[hot]);
        assert!(!atlas.contains_key(&cold_key));
        assert!(atlas.contains_key(&hot_key));
        assert!(atlas.texture_is_live(hot.texture_id));

        // Stop drawing the hot tile too: it retires and the page is released.
        run_frames(&atlas, IDLE + 1, &[]);
        assert!(!atlas.contains_key(&hot_key));
        assert!(!atlas.texture_is_live(hot.texture_id));

        // The next glyph gets a fresh page rather than a stale tile.
        let reinserted = insert_tile(&atlas, cold_key, small);
        assert!(atlas.texture_is_live(reinserted.texture_id));
        assert!(atlas.metal_texture(reinserted.texture_id).is_some());
    }

    #[test]
    fn test_idle_image_tiles_are_retired() {
        let Some(atlas) = create_atlas() else {
            return;
        };
        let small = Size {
            width: DevicePixels(16),
            height: DevicePixels(16),
        };
        let image_key = make_image_key(7, 0);
        let image = insert_tile(&atlas, image_key.clone(), small);
        let glyph_key = make_glyph_key(3);
        let glyph = insert_tile(&atlas, glyph_key.clone(), small);

        run_frames(&atlas, IDLE * 3, &[]);

        // Nothing draws either: both retire, images like glyphs.
        assert!(!atlas.contains_key(&image_key));
        assert!(!atlas.texture_is_live(image.texture_id));
        assert!(!atlas.contains_key(&glyph_key));
        assert!(!atlas.texture_is_live(glyph.texture_id));
    }

    fn create_atlas() -> Option<MetalAtlas> {
        let device = MTLCreateSystemDefaultDevice()?;
        let supports_shared_storage =
            cfg!(target_os = "ios") || device.supportsFamily(MTLGPUFamily::Apple1);
        Some(MetalAtlas::new(device, supports_shared_storage))
    }

    fn make_image_key(image_id: usize, frame_index: usize) -> AtlasKey {
        AtlasKey::Image(gpui::RenderImageParams {
            image_id: gpui::ImageId(image_id),
            frame_index,
        })
    }

    fn insert_tile(atlas: &MetalAtlas, key: AtlasKey, size: Size<DevicePixels>) -> AtlasTile {
        atlas
            .get_or_insert_with(key, &mut || {
                let byte_count = (size.width.0 as usize) * (size.height.0 as usize) * 4;
                Ok(Some((size, Cow::Owned(vec![0u8; byte_count]))))
            })
            .expect("inserting atlas tile")
            .expect("retrieving inserted atlas tile")
    }
}
