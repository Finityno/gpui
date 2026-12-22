use etagere::AtlasAllocator;
use std::cell::RefCell;
use windows::Win32::Graphics::{
    Direct3D11::{
        D3D11_BIND_SHADER_RESOURCE, D3D11_BOX, D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT,
        ID3D11Device, ID3D11DeviceContext, ID3D11ShaderResourceView, ID3D11Texture2D,
    },
    Dxgi::Common::{
        DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_SAMPLE_DESC,
    },
};

use gpui::{
    ATLAS_TILE_MAX_IDLE_FRAMES, AtlasBackend, AtlasInvalidationFlag, AtlasKey, AtlasState,
    AtlasTextureId, AtlasTextureKind, AtlasTextureList, AtlasTile, Bounds, DevicePixels,
    PlatformAtlas, Point, RenderMemoryGauge, RenderMemoryLedger, Scene, Size,
};

const DEFAULT_ATLAS_SIZE: Size<DevicePixels> = Size {
    width: DevicePixels(1024),
    height: DevicePixels(1024),
};

const MAX_ATLAS_SIZE: Size<DevicePixels> = Size {
    width: DevicePixels(16384),
    height: DevicePixels(16384),
};

const DEDICATED_TEXTURE_THRESHOLD: i32 = 512;
const MAX_PACKED_TILES_PER_TEXTURE: u32 = 16_384;

fn is_dedicated_size(size: Size<DevicePixels>) -> bool {
    size.width.0 > DEDICATED_TEXTURE_THRESHOLD || size.height.0 > DEDICATED_TEXTURE_THRESHOLD
}

pub struct DirectXAtlas {
    state: RefCell<AtlasState<DirectXAtlasTextures>>,
    glyphs_invalidated: AtlasInvalidationFlag,
}

struct DirectXAtlasTextures {
    device: ID3D11Device,
    device_context: ID3D11DeviceContext,
    monochrome_textures: AtlasTextureList<DirectXAtlasTexture>,
    polychrome_textures: AtlasTextureList<DirectXAtlasTexture>,
    subpixel_textures: AtlasTextureList<DirectXAtlasTexture>,
    /// What this atlas has reported into the process-wide render memory
    /// gauges; refreshed whenever a page is created or freed.
    render_memory: RenderMemoryLedger,
}

struct DirectXAtlasTexture {
    id: AtlasTextureId,
    dedicated: bool,
    is_image: bool,
    byte_size: usize,
    bytes_per_pixel: u32,
    allocator: AtlasAllocator,
    texture: ID3D11Texture2D,
    view: [Option<ID3D11ShaderResourceView>; 1],
    live_atlas_keys: u32,
}

impl DirectXAtlas {
    pub fn new(device: &ID3D11Device, device_context: &ID3D11DeviceContext) -> Self {
        let state = AtlasState::new(DirectXAtlasTextures {
            device: device.clone(),
            device_context: device_context.clone(),
            monochrome_textures: Default::default(),
            polychrome_textures: Default::default(),
            subpixel_textures: Default::default(),
            render_memory: RenderMemoryLedger::default(),
        });
        let glyphs_invalidated = state.glyphs_invalidated_flag();
        DirectXAtlas {
            state: RefCell::new(state),
            glyphs_invalidated,
        }
    }

    /// The renderer's once-per-frame hook, called once a frame's draws have
    /// been issued: marks every tile `scene` draws as used this frame, then
    /// lets one page's idle tiles go. Marking comes first so a
    /// tile drawn this very frame can never be the one retired.
    pub(crate) fn on_frame_drawn(&self, scene: &Scene) {
        let mut lock = self.state.borrow_mut();
        lock.note_frame_drawn(scene);
        lock.retire_unused(ATLAS_TILE_MAX_IDLE_FRAMES);
    }

    /// Returns the view backing `id`, or `None` once every tile in it has been
    /// removed. A scene can still reference such a texture when a cached view
    /// replays a paint from before the image was dropped, so callers must skip
    /// those sprites rather than assume the texture exists.
    pub(crate) fn get_texture_view(
        &self,
        id: AtlasTextureId,
    ) -> Option<[Option<ID3D11ShaderResourceView>; 1]> {
        let state = self.state.borrow();
        let texture = state.backend.texture(id)?;
        Some(texture.view.clone())
    }

    pub(crate) fn handle_device_lost(
        &self,
        device: &ID3D11Device,
        device_context: &ID3D11DeviceContext,
    ) {
        self.state.borrow_mut().clear(|textures| {
            textures.device = device.clone();
            textures.device_context = device_context.clone();
            textures.monochrome_textures = AtlasTextureList::default();
            textures.polychrome_textures = AtlasTextureList::default();
            textures.subpixel_textures = AtlasTextureList::default();
            textures.publish_memory();
        });
    }
}

impl PlatformAtlas for DirectXAtlas {
    fn get_or_insert_svg_with(
        &self,
        key: gpui::RenderSvgParams,
        build: &mut dyn FnMut() -> anyhow::Result<Option<gpui::SvgAlphaMask>>,
    ) -> anyhow::Result<Option<gpui::AtlasEntry>> {
        self.state.borrow_mut().get_or_insert_svg_with(key, build)
    }

    fn max_texture_dimension(&self) -> DevicePixels {
        MAX_ATLAS_SIZE.width
    }

    fn get_or_insert_with<'a>(
        &self,
        key: AtlasKey,
        build: &mut dyn FnMut() -> anyhow::Result<
            Option<(Size<DevicePixels>, std::borrow::Cow<'a, [u8]>)>,
        >,
    ) -> anyhow::Result<Option<AtlasTile>> {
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

    fn generation(&self) -> u64 {
        self.state.borrow().generation()
    }
}

impl AtlasBackend for DirectXAtlasTextures {
    fn insert(
        &mut self,
        kind: AtlasTextureKind,
        is_image: bool,
        size: Size<DevicePixels>,
        bytes: &[u8],
    ) -> anyhow::Result<AtlasTile> {
        // Creating a texture or uploading into one on a removed device
        // goes through the vendor driver, which is what the renderer is
        // parked to avoid (see `DirectXRenderer::quiesce_if_device_lost`).
        // Nothing is cached on this path, so the glyph is simply retried
        // once `handle_device_lost` has installed the new device.
        if self.device_is_lost() {
            anyhow::bail!("sprite atlas upload skipped: the DirectX device has been removed");
        }
        let tile = self
            .allocate(size, kind, is_image)
            .ok_or_else(|| anyhow::anyhow!("failed to allocate"))?;
        let texture = self
            .texture(tile.texture_id)
            .ok_or_else(|| anyhow::anyhow!("allocated tile refers to a missing texture"))?;
        let uploaded = texture.upload(&self.device_context, tile.bounds, bytes);
        if !uploaded {
            // The tile is on the GPU but blank. Caching it would make this glyph
            // invisible for the lifetime of the process while its advance stayed in the
            // layout — a character silently missing from the middle of a word. Give the
            // space back and report failure so the next frame retries instead.
            self.remove(tile);
            anyhow::bail!(
                "failed to upload a {}x{} tile to the sprite atlas",
                tile.bounds.size.width.0,
                tile.bounds.size.height.0,
            );
        }
        Ok(tile)
    }

    fn remove(&mut self, tile: AtlasTile) {
        let id = tile.texture_id;

        let textures = match id.kind {
            AtlasTextureKind::Monochrome => &mut self.monochrome_textures,
            AtlasTextureKind::Polychrome => &mut self.polychrome_textures,
            AtlasTextureKind::Subpixel => &mut self.subpixel_textures,
        };

        let Some(texture_slot) = textures.textures.get_mut(id.index as usize) else {
            return;
        };

        if let Some(mut texture) = texture_slot.take() {
            texture.allocator.deallocate(tile.tile_id.into());
            texture.decrement_ref_count();
            if texture.is_unreferenced() {
                textures.free_list.push(texture.id.index as usize);
                drop(texture);
                self.publish_memory();
            } else {
                *texture_slot = Some(texture);
            }
        }
    }

    fn texture_bytes(&self, texture_id: AtlasTextureId) -> usize {
        self.texture(texture_id)
            .map_or(0, |texture| texture.byte_size)
    }
}

impl DirectXAtlasTextures {
    /// Device bytes the pages hold, as (monochrome, polychrome and subpixel).
    fn allocated_bytes(&self) -> (u64, u64) {
        fn total(list: &AtlasTextureList<DirectXAtlasTexture>) -> u64 {
            list.textures
                .iter()
                .flatten()
                .map(|texture| texture.byte_size as u64)
                .sum()
        }
        (
            total(&self.monochrome_textures),
            total(&self.polychrome_textures) + total(&self.subpixel_textures),
        )
    }

    fn publish_memory(&mut self) {
        let (monochrome, polychrome) = self.allocated_bytes();
        self.render_memory
            .publish(RenderMemoryGauge::AtlasMonochrome, monochrome);
        self.render_memory
            .publish(RenderMemoryGauge::AtlasPolychrome, polychrome);
    }

    /// See `DirectXRenderer::device_is_lost`: a runtime-level query that is
    /// safe on a removed device, unlike the texture calls below it.
    fn device_is_lost(&self) -> bool {
        unsafe { self.device.GetDeviceRemovedReason() }.is_err()
    }

    fn allocate(
        &mut self,
        size: Size<DevicePixels>,
        texture_kind: AtlasTextureKind,
        is_image: bool,
    ) -> Option<AtlasTile> {
        if size.width.0 <= 0
            || size.height.0 <= 0
            || size.width > MAX_ATLAS_SIZE.width
            || size.height > MAX_ATLAS_SIZE.height
        {
            return None;
        }
        let dedicated = is_dedicated_size(size);
        if !dedicated {
            let textures = match texture_kind {
                AtlasTextureKind::Monochrome => &mut self.monochrome_textures,
                AtlasTextureKind::Polychrome => &mut self.polychrome_textures,
                AtlasTextureKind::Subpixel => &mut self.subpixel_textures,
            };

            if let Some(tile) = textures
                .iter_mut()
                .rev()
                .filter(|texture| !texture.dedicated && texture.is_image == is_image)
                .find_map(|texture| texture.allocate(size))
            {
                return Some(tile);
            }
        }

        let texture = self.push_texture(size, texture_kind, dedicated, is_image)?;
        texture.allocate(size)
    }

    fn push_texture(
        &mut self,
        min_size: Size<DevicePixels>,
        kind: AtlasTextureKind,
        dedicated: bool,
        is_image: bool,
    ) -> Option<&mut DirectXAtlasTexture> {
        let size = if dedicated {
            min_size.min(&MAX_ATLAS_SIZE)
        } else {
            DEFAULT_ATLAS_SIZE
        };
        let pixel_format;
        let bind_flag;
        let bytes_per_pixel;
        match kind {
            AtlasTextureKind::Monochrome => {
                pixel_format = DXGI_FORMAT_R8_UNORM;
                bind_flag = D3D11_BIND_SHADER_RESOURCE;
                bytes_per_pixel = 1;
            }
            AtlasTextureKind::Polychrome => {
                pixel_format = DXGI_FORMAT_B8G8R8A8_UNORM;
                bind_flag = D3D11_BIND_SHADER_RESOURCE;
                bytes_per_pixel = 4;
            }
            AtlasTextureKind::Subpixel => {
                pixel_format = DXGI_FORMAT_R8G8B8A8_UNORM;
                bind_flag = D3D11_BIND_SHADER_RESOURCE;
                bytes_per_pixel = 4;
            }
        }
        let texture_desc = D3D11_TEXTURE2D_DESC {
            Width: size.width.0 as u32,
            Height: size.height.0 as u32,
            MipLevels: 1,
            ArraySize: 1,
            Format: pixel_format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: bind_flag.0 as u32,
            CPUAccessFlags: 0,
            MiscFlags: 0,
        };
        let mut texture: Option<ID3D11Texture2D> = None;
        unsafe {
            // This only returns None if the device is lost, which we will recreate later.
            // So it's ok to return None here.
            self.device
                .CreateTexture2D(&texture_desc, None, Some(&mut texture))
                .ok()?;
        }
        let texture = texture.unwrap();

        let texture_list = match kind {
            AtlasTextureKind::Monochrome => &mut self.monochrome_textures,
            AtlasTextureKind::Polychrome => &mut self.polychrome_textures,
            AtlasTextureKind::Subpixel => &mut self.subpixel_textures,
        };
        let index = texture_list.free_list.pop();
        let view = unsafe {
            let mut view = None;
            self.device
                .CreateShaderResourceView(&texture, None, Some(&mut view))
                .ok()?;
            [view]
        };
        let byte_size = (size.width.0 as usize)
            .saturating_mul(size.height.0 as usize)
            .saturating_mul(bytes_per_pixel as usize);
        let atlas_texture = DirectXAtlasTexture {
            id: AtlasTextureId {
                index: index.unwrap_or(texture_list.textures.len()) as u32,
                kind,
            },
            dedicated,
            is_image,
            byte_size,
            bytes_per_pixel,
            allocator: AtlasAllocator::new(device_size_to_etagere(size)),
            texture,
            view,
            live_atlas_keys: 0,
        };
        let ix = match index {
            Some(ix) => {
                texture_list.textures[ix] = Some(atlas_texture);
                ix
            }
            None => {
                texture_list.textures.push(Some(atlas_texture));
                texture_list.textures.len() - 1
            }
        };
        self.publish_memory();
        let texture_list = match kind {
            AtlasTextureKind::Monochrome => &mut self.monochrome_textures,
            AtlasTextureKind::Polychrome => &mut self.polychrome_textures,
            AtlasTextureKind::Subpixel => &mut self.subpixel_textures,
        };
        texture_list.textures.get_mut(ix)?.as_mut()
    }

    fn texture(&self, id: AtlasTextureId) -> Option<&DirectXAtlasTexture> {
        let textures = match id.kind {
            AtlasTextureKind::Monochrome => &self.monochrome_textures,
            AtlasTextureKind::Polychrome => &self.polychrome_textures,
            AtlasTextureKind::Subpixel => &self.subpixel_textures,
        };
        textures.textures.get(id.index as usize)?.as_ref()
    }
}

impl DirectXAtlasTexture {
    fn allocate(&mut self, size: Size<DevicePixels>) -> Option<AtlasTile> {
        if !self.dedicated && self.live_atlas_keys >= MAX_PACKED_TILES_PER_TEXTURE {
            return None;
        }
        let allocation = self.allocator.allocate(device_size_to_etagere(size))?;
        let tile = AtlasTile {
            texture_id: self.id,
            tile_id: allocation.id.into(),
            bounds: Bounds {
                origin: etagere_point_to_device(allocation.rectangle.min),
                size,
            },
            padding: 0,
        };
        self.live_atlas_keys += 1;
        Some(tile)
    }

    /// Returns whether the tile was actually written. A `false` return means the tile is
    /// still blank on the GPU and must not be cached — see `AtlasBackend::insert`.
    #[must_use]
    fn upload(
        &self,
        device_context: &ID3D11DeviceContext,
        bounds: Bounds<DevicePixels>,
        bytes: &[u8],
    ) -> bool {
        // `UpdateSubresource` reads `row_pitch * height` bytes from `bytes` based on the
        // `D3D11_BOX` below. If the caller hands us a slice shorter than that, the driver would
        // over-read past the end of the source buffer (potentially by multiple megabytes), so bail
        // out instead. This is a first-insert path rather than a per-frame one, so the check is
        // effectively free.
        let row_bytes = bounds.size.width.to_bytes(self.bytes_per_pixel as u8) as usize;
        let expected = row_bytes * bounds.size.height.0.max(0) as usize;
        if bytes.len() < expected {
            log::error!(
                "DirectXAtlasTexture::upload: source slice is {} bytes but the {}x{} region \
                 requires {} bytes; skipping upload to avoid a driver over-read",
                bytes.len(),
                bounds.size.width.0,
                bounds.size.height.0,
                expected,
            );
            return false;
        }
        unsafe {
            device_context.UpdateSubresource(
                &self.texture,
                0,
                Some(&D3D11_BOX {
                    left: bounds.left().0 as u32,
                    top: bounds.top().0 as u32,
                    front: 0,
                    right: bounds.right().0 as u32,
                    bottom: bounds.bottom().0 as u32,
                    back: 1,
                }),
                bytes.as_ptr() as _,
                bounds.size.width.to_bytes(self.bytes_per_pixel as u8),
                0,
            );
        }
        true
    }

    fn decrement_ref_count(&mut self) {
        self.live_atlas_keys -= 1;
    }

    fn is_unreferenced(&mut self) -> bool {
        self.live_atlas_keys == 0
    }
}

/// A CPU-side copy of an atlas texture, rows tightly packed.
#[cfg(any(test, feature = "test-support"))]
pub struct TextureReadback {
    pub bytes: Vec<u8>,
    pub width: u32,
    pub bytes_per_pixel: u32,
}

#[cfg(any(test, feature = "test-support"))]
impl TextureReadback {
    /// The bytes actually resident on the GPU for `bounds`, tightly packed, so a test can
    /// compare them against what was handed to `upload`.
    pub fn region(&self, bounds: Bounds<DevicePixels>) -> Vec<u8> {
        let bytes_per_pixel = self.bytes_per_pixel as usize;
        let row_bytes = self.width as usize * bytes_per_pixel;
        let tile_row_bytes = bounds.size.width.0 as usize * bytes_per_pixel;
        let left = bounds.origin.x.0 as usize * bytes_per_pixel;
        (0..bounds.size.height.0 as usize)
            .flat_map(|row| {
                let start = (bounds.origin.y.0 as usize + row) * row_bytes + left;
                self.bytes[start..start + tile_row_bytes].iter().copied()
            })
            .collect()
    }
}

#[cfg(any(test, feature = "test-support"))]
impl DirectXAtlas {
    /// Whether a key currently resolves to a tile. `PlatformAtlas::contains` is gated behind
    /// gpui's `test-support` feature, which is not on for a plain `cargo test -p gpui_platform_windows`,
    /// so this is an inherent method instead.
    pub fn contains_key(&self, key: &AtlasKey) -> bool {
        self.state.borrow().contains(key)
    }

    /// Copies an atlas texture back to the CPU so tests can assert that what the GPU holds
    /// matches what was uploaded — the only way to catch a tile that was allocated and
    /// cached but never actually filled, or one that a later upload overwrote.
    pub fn read_back(&self, id: AtlasTextureId) -> Option<TextureReadback> {
        use windows::Win32::Graphics::Direct3D11::{
            D3D11_CPU_ACCESS_READ, D3D11_MAP_READ, D3D11_USAGE_STAGING,
        };

        let lock = self.state.borrow();
        let textures = &lock.backend;
        let texture = textures.texture(id)?;

        let mut desc = D3D11_TEXTURE2D_DESC::default();
        unsafe { texture.texture.GetDesc(&mut desc) };
        let staging_desc = D3D11_TEXTURE2D_DESC {
            Usage: D3D11_USAGE_STAGING,
            BindFlags: 0,
            CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
            MiscFlags: 0,
            ..desc
        };

        if textures.device_is_lost() {
            return None;
        }
        let mut staging: Option<ID3D11Texture2D> = None;
        unsafe {
            textures
                .device
                .CreateTexture2D(&staging_desc, None, Some(&mut staging))
        }
        .ok()?;
        let staging = staging?;

        let bytes_per_pixel = texture.bytes_per_pixel;
        let row_bytes = desc.Width as usize * bytes_per_pixel as usize;
        let mut bytes = vec![0u8; row_bytes * desc.Height as usize];
        unsafe {
            textures.device_context.CopyResource(&staging, &texture.texture);
            let mut mapped = std::mem::zeroed();
            textures
                .device_context
                .Map(&staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped))
                .ok()?;
            for row in 0..desc.Height as usize {
                std::ptr::copy_nonoverlapping(
                    (mapped.pData as *const u8).add(row * mapped.RowPitch as usize),
                    bytes.as_mut_ptr().add(row * row_bytes),
                    row_bytes,
                );
            }
            textures.device_context.Unmap(&staging, 0);
        }

        Some(TextureReadback {
            bytes,
            width: desc.Width,
            bytes_per_pixel,
        })
    }
}

fn device_size_to_etagere(size: Size<DevicePixels>) -> etagere::Size {
    etagere::Size::new(size.width.into(), size.height.into())
}

fn etagere_point_to_device(value: etagere::Point) -> Point<DevicePixels> {
    Point {
        x: DevicePixels::from(value.x),
        y: DevicePixels::from(value.y),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{ImageId, RenderImageParams};
    use std::borrow::Cow;
    use windows::Win32::{
        Foundation::HMODULE,
        Graphics::{
            Direct3D::D3D_DRIVER_TYPE_WARP,
            Direct3D11::{D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_SDK_VERSION, D3D11CreateDevice},
        },
    };

    fn create_atlas() -> DirectXAtlas {
        let mut device: Option<ID3D11Device> = None;
        let mut device_context: Option<ID3D11DeviceContext> = None;
        unsafe {
            D3D11CreateDevice(
                None,
                D3D_DRIVER_TYPE_WARP,
                HMODULE::default(),
                D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                None,
                D3D11_SDK_VERSION,
                Some(&mut device),
                None,
                Some(&mut device_context),
            )
        }
        .expect("failed to create a WARP Direct3D 11 device");
        DirectXAtlas::new(
            &device.expect("D3D11CreateDevice returned no device"),
            &device_context.expect("D3D11CreateDevice returned no device context"),
        )
    }

    fn make_image_key(image_id: usize) -> AtlasKey {
        AtlasKey::Image(RenderImageParams {
            image_id: ImageId(image_id),
            frame_index: 0,
        })
    }

    fn insert_tile(atlas: &DirectXAtlas, key: AtlasKey, size: Size<DevicePixels>) -> AtlasTile {
        atlas
            .get_or_insert_with(key, &mut || {
                let byte_count = (size.width.0 as usize) * (size.height.0 as usize) * 4;
                Ok(Some((size, Cow::Owned(vec![0u8; byte_count]))))
            })
            .expect("allocation should succeed")
            .expect("callback returns Some")
    }

    /// A tile whose upload was rejected must not be cached. Caching it would leave the glyph
    /// sampling a blank region of the atlas for the lifetime of the process — painting as a
    /// character silently missing from the middle of a word while its advance is preserved,
    /// which is the reported failure this guards against.
    #[test]
    fn test_rejected_upload_is_not_cached_and_frees_its_tile() {
        let atlas = create_atlas();

        let size = Size {
            width: DevicePixels(64),
            height: DevicePixels(64),
        };
        let key = make_image_key(1);
        // Polychrome tiles are 4 bytes per pixel; one byte short has to be refused rather
        // than letting `UpdateSubresource` over-read the source buffer.
        let short_byte_count = (size.width.0 as usize) * (size.height.0 as usize) * 4 - 1;
        let mut short_upload = || Ok(Some((size, Cow::Owned(vec![0u8; short_byte_count]))));

        let result = atlas.get_or_insert_with(key.clone(), &mut short_upload);
        assert!(
            result.is_err(),
            "an upload that was skipped must be reported as a failure, not silent success"
        );
        assert!(
            !atlas.contains_key(&key),
            "a tile that was never written must not be cached, or the glyph is blank forever"
        );

        // The very same key must still be insertable once the bytes are right.
        let tile = insert_tile(&atlas, key.clone(), size);
        assert_eq!(tile.bounds.size, size);
        assert!(atlas.contains_key(&key));

        // Repeated rejections must hand their space back rather than leaking it.
        for id in 0..200 {
            let leak_key = make_image_key(100 + id);
            assert!(atlas.get_or_insert_with(leak_key, &mut short_upload).is_err());
        }
        // As large as a tile gets before it has a texture of its own, and too large for what
        // 200 leaked tiles would leave free in the shared one.
        let big = Size {
            width: DevicePixels(DEDICATED_TEXTURE_THRESHOLD),
            height: DevicePixels(DEDICATED_TEXTURE_THRESHOLD),
        };
        let big_tile = insert_tile(&atlas, make_image_key(2), big);
        assert_eq!(
            big_tile.texture_id, tile.texture_id,
            "rejected uploads leaked atlas space, forcing a new texture"
        );
    }

    #[test]
    fn test_oversized_tiles_use_dedicated_exact_size_textures() {
        let atlas = create_atlas();

        let wide = Size {
            width: DevicePixels(1400),
            height: DevicePixels(300),
        };
        let small = Size {
            width: DevicePixels(32),
            height: DevicePixels(32),
        };

        let wide_key = make_image_key(1);
        let small_key = make_image_key(2);

        let wide_tile = insert_tile(&atlas, wide_key.clone(), wide);
        let small_tile = insert_tile(&atlas, small_key, small);

        assert_ne!(wide_tile.texture_id, small_tile.texture_id);
        atlas.remove(&wide_key);
        assert!(atlas.get_texture_view(wide_tile.texture_id).is_none());
        assert!(atlas.get_texture_view(small_tile.texture_id).is_some());
    }
}
