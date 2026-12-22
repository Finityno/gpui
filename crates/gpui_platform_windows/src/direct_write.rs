use std::{
    borrow::Cow,
    ffi::{c_uint, c_void},
    hash::{Hash, Hasher},
    mem::ManuallyDrop,
    ptr, slice,
    sync::{Arc, OnceLock},
};

use anyhow::{Context, Result};
use gpui_util::{ResultExt, collections::FxHashMap, defer, font_data_cache::FontDataCache};
use parking_lot::{RwLock, RwLockUpgradableReadGuard};
use smallvec::SmallVec;
use windows::{
    Win32::{
        Foundation::*,
        Globalization::GetUserDefaultLocaleName,
        Graphics::{DirectWrite::*, Gdi::LOGFONTW},
        System::SystemServices::LOCALE_NAME_MAX_LENGTH,
        UI::WindowsAndMessaging::*,
    },
    core::*,
};
use windows_numerics::Vector2;

use gpui::*;

pub(crate) struct FontRenderingParams {
    gamma_ratios: [f32; 4],
    grayscale_enhanced_contrast: f32,
    #[cfg(feature = "d3d11")]
    subpixel_enhanced_contrast: f32,
    #[cfg(feature = "d3d11")]
    is_bgr: bool,
}

#[cfg(feature = "d3d11")]
impl From<&FontRenderingParams> for gpui_renderer_d3d11::FontRenderingParams {
    fn from(params: &FontRenderingParams) -> Self {
        let FontRenderingParams {
            gamma_ratios,
            grayscale_enhanced_contrast,
            subpixel_enhanced_contrast,
            is_bgr,
        } = *params;
        Self {
            gamma_ratios,
            grayscale_enhanced_contrast,
            subpixel_enhanced_contrast,
            is_bgr,
        }
    }
}

/// Returns the process-wide snapshot of DirectWrite's default rendering parameters.
pub(crate) fn system_font_rendering_params() -> &'static FontRenderingParams {
    static PARAMS: OnceLock<FontRenderingParams> = OnceLock::new();
    PARAMS.get_or_init(|| unsafe {
        let factory: IDWriteFactory5 = DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED).unwrap();
        let params: IDWriteRenderingParams1 =
            factory.CreateRenderingParams().unwrap().cast().unwrap();
        FontRenderingParams {
            gamma_ratios: gpui::get_gamma_correction_ratios(params.GetGamma()),
            grayscale_enhanced_contrast: params.GetGrayscaleEnhancedContrast(),
            #[cfg(feature = "d3d11")]
            subpixel_enhanced_contrast: params.GetEnhancedContrast(),
            #[cfg(feature = "d3d11")]
            is_bgr: params.GetPixelGeometry() == DWRITE_PIXEL_GEOMETRY_BGR,
        }
    })
}

struct FontInfo {
    font_family_h: HSTRING,
    font_face: IDWriteFontFace3,
    face_info: FontFaceInfo,
    features: IDWriteTypography,
    fallbacks: Option<IDWriteFontFallback>,
    font_collection: IDWriteFontCollection1,
}

pub(crate) struct DirectWriteTextSystem {
    components: DirectWriteComponents,
    state: RwLock<DirectWriteState>,
}

struct DirectWriteComponents {
    locale: HSTRING,
    factory: IDWriteFactory5,
    in_memory_loader: IDWriteInMemoryFontFileLoader,
    builder: IDWriteFontSetBuilder1,
    text_renderer: TextRendererWrapper,
    system_ui_font_name: SharedString,
    system_subpixel_rendering: bool,
}

impl Drop for DirectWriteComponents {
    fn drop(&mut self) {
        unsafe {
            let _ = self
                .factory
                .UnregisterFontFileLoader(&self.in_memory_loader);
        }
    }
}

struct DirectWriteState {
    system_font_collection: IDWriteFontCollection1,
    custom_font_collection: IDWriteFontCollection1,
    fonts: Vec<FontInfo>,
    font_files: FontDataCache<FontFileKey>,
    font_to_font_id: FxHashMap<Font, FontId>,
    font_info_cache: FxHashMap<usize, FontId>,
    tab_intervals: FxHashMap<(FontId, Pixels), Pixels>,
    layout_line_scratch: Vec<u16>,
    glyph_utf16_starts_scratch: Vec<usize>,
    run_order_scratch: Vec<(f32, usize)>,
    index_converter: StringIndexConverter,
    missing_glyph_sink: Option<Arc<dyn MissingGlyphSink>>,
}

impl DirectWriteTextSystem {
    pub(crate) fn new() -> Result<Self> {
        let factory: IDWriteFactory5 = unsafe { DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED)? };
        // The `IDWriteInMemoryFontFileLoader` here is supported starting from
        // Windows 10 Creators Update, which consequently requires the entire
        // `DirectWriteTextSystem` to run on `win10 1703`+.
        let in_memory_loader = unsafe { factory.CreateInMemoryFontFileLoader()? };
        unsafe { factory.RegisterFontFileLoader(&in_memory_loader)? };
        let builder = unsafe { factory.CreateFontSetBuilder()? };
        let mut locale = [0u16; LOCALE_NAME_MAX_LENGTH as usize];
        unsafe { GetUserDefaultLocaleName(&mut locale) };
        let locale = HSTRING::from_wide(&locale);
        let text_renderer = TextRendererWrapper::new(locale.clone());

        let system_subpixel_rendering = get_system_subpixel_rendering();
        let system_ui_font_name = get_system_ui_font_name();
        let components = DirectWriteComponents {
            locale,
            factory,
            in_memory_loader,
            builder,
            text_renderer,
            system_ui_font_name,
            system_subpixel_rendering,
        };

        let system_font_collection = unsafe {
            let mut result = None;
            components
                .factory
                .GetSystemFontCollection(false, &mut result, false)?;
            result.context("Failed to get system font collection")?
        };
        let custom_font_set = unsafe { components.builder.CreateFontSet()? };
        let custom_font_collection = unsafe {
            components
                .factory
                .CreateFontCollectionFromFontSet(&custom_font_set)?
        };

        Ok(Self {
            components,
            state: RwLock::new(DirectWriteState {
                system_font_collection,
                custom_font_collection,
                fonts: Vec::new(),
                font_files: FontDataCache::default(),
                font_to_font_id: FxHashMap::default(),
                font_info_cache: FxHashMap::default(),
                tab_intervals: FxHashMap::default(),
                layout_line_scratch: Vec::new(),
                glyph_utf16_starts_scratch: Vec::new(),
                run_order_scratch: Vec::new(),
                index_converter: StringIndexConverter::default(),
                missing_glyph_sink: None,
            }),
        })
    }

    /// Whether DirectWrite recommends bi-level rendering for this configuration, asked exactly
    /// the way `DirectWriteState::rendering_mode` asks it. Used to check whether the ALIASED
    /// remap there guards a real case on this machine or is dead code.
    #[cfg(test)]
    pub(crate) fn recommends_aliased_rendering(
        &self,
        font_id: FontId,
        font_size: Pixels,
        scale_factor: f32,
    ) -> bool {
        let lock = self.state.read();
        let font = &lock.fonts[font_id.0];
        let mut rendering_mode = DWRITE_RENDERING_MODE1::default();
        let mut grid_fit_mode = DWRITE_GRID_FIT_MODE::default();
        let queried = unsafe {
            font.font_face.GetRecommendedRenderingMode(
                font_size.as_f32() * scale_factor,
                96.0,
                96.0,
                None,
                false,
                DWRITE_OUTLINE_THRESHOLD_ANTIALIASED,
                DWRITE_MEASURING_MODE_NATURAL,
                None,
                &mut rendering_mode,
                &mut grid_fit_mode,
            )
        };
        queried.is_ok() && rendering_mode == DWRITE_RENDERING_MODE1_ALIASED
    }
}

impl PlatformTextSystem for DirectWriteTextSystem {
    fn add_fonts(&self, fonts: Vec<Cow<'static, [u8]>>) -> Result<()> {
        self.state.write().add_fonts(&self.components, fonts)
    }

    fn all_font_names(&self) -> Vec<String> {
        self.state.read().all_font_names(&self.components)
    }

    fn generic_font_family(&self, family: GenericFontFamily) -> Option<SharedString> {
        Some(
            match family {
                GenericFontFamily::Serif => "Times New Roman",
                GenericFontFamily::SansSerif => "Arial",
                GenericFontFamily::Monospace => "Consolas",
                GenericFontFamily::Cursive => "Segoe Script",
                GenericFontFamily::Fantasy => "Impact",
            }
            .into(),
        )
    }

    fn font_id(&self, font: &Font) -> Result<FontId> {
        let lock = self.state.upgradable_read();
        if let Some(font_id) = lock.font_to_font_id.get(font) {
            Ok(*font_id)
        } else {
            RwLockUpgradableReadGuard::upgrade(lock)
                .select_and_cache_font(&self.components, font)
                .with_context(|| format!("Failed to select font: {:?}", font))
        }
    }

    fn font_data(&self, font_id: FontId) -> Option<FontData> {
        let face = self.state.read().fonts.get(font_id.0)?.font_face.clone();
        let key = FontFileKey::for_face(&face)?;
        // SAFETY: The face remains live throughout the call.
        let index = unsafe { face.GetIndex() };
        if let Some(data) = self.state.read().font_files.get(&key) {
            return Some(FontData { data, index });
        }
        let bytes = key.read()?;
        let data = self.state.write().font_files.insert(key, bytes);
        Some(FontData { data, index })
    }

    fn fallback_font(
        &self,
        font_id: FontId,
        character: char,
        excluded: &[FontId],
    ) -> Option<FontId> {
        self.state
            .write()
            .fallback_font(&self.components, font_id, character, excluded)
    }

    fn font_metrics(&self, font_id: FontId) -> FontMetrics {
        self.state.read().font_metrics(font_id)
    }

    fn typographic_bounds(&self, font_id: FontId, glyph_id: GlyphId) -> Result<Bounds<f32>> {
        self.state.read().get_typographic_bounds(font_id, glyph_id)
    }

    fn advance(&self, font_id: FontId, glyph_id: GlyphId) -> anyhow::Result<Size<f32>> {
        self.state.read().get_advance(font_id, glyph_id)
    }

    fn glyph_for_char(&self, font_id: FontId, ch: char) -> Option<GlyphId> {
        self.state.read().glyph_for_char(font_id, ch)
    }

    fn glyph_raster_bounds(
        &self,
        params: &RenderGlyphParams,
    ) -> anyhow::Result<Bounds<DevicePixels>> {
        self.state.read().raster_bounds(&self.components, params)
    }

    fn rasterize_glyph(
        &self,
        params: &RenderGlyphParams,
        raster_bounds: Bounds<DevicePixels>,
    ) -> anyhow::Result<(Size<DevicePixels>, Vec<u8>)> {
        self.state
            .read()
            .rasterize_glyph(&self.components, params, raster_bounds)
    }

    fn set_missing_glyph_sink(&self, sink: Option<Arc<dyn MissingGlyphSink>>) {
        self.state.write().missing_glyph_sink = sink;
    }

    fn layout_line(&self, text: &str, font_size: Pixels, runs: &[FontRun]) -> LineLayout {
        let mut state = self.state.write();
        let layout = state
            .layout_line(&self.components, text, font_size, runs)
            .log_err()
            .unwrap_or_else(|| glyphless_layout(text, font_size));
        state.report_missing_glyphs(text, runs, &layout);
        layout
    }

    fn recommended_rendering_mode(
        &self,
        _font_id: FontId,
        _font_size: Pixels,
    ) -> TextRenderingMode {
        if self.components.system_subpixel_rendering {
            TextRenderingMode::Subpixel
        } else {
            TextRenderingMode::Grayscale
        }
    }
}

impl DirectWriteState {
    /// Reports the graphemes of `layout` that fell back to the `.notdef` glyph, which DirectWrite
    /// shapes once no font in the fallback chain covers a character.
    fn report_missing_glyphs(&self, text: &str, font_runs: &[FontRun], layout: &LineLayout) {
        let Some(sink) = &self.missing_glyph_sink else {
            return;
        };
        let missing_text_indices = layout
            .runs
            .iter()
            .flat_map(|run| run.glyphs.iter())
            .filter(|glyph| glyph.id == GlyphId(0))
            .map(|glyph| glyph.index);
        let missing_glyphs =
            MissingGlyph::for_text_indices(text, font_runs, missing_text_indices, |font_id| {
                self.fallback_font_class(font_id)
            });
        if !missing_glyphs.is_empty() {
            sink.report(missing_glyphs);
        }
    }

    fn fallback_font_class(&self, font_id: FontId) -> FallbackFontClass {
        self.fonts[font_id.0].face_info.fallback_class()
    }

    fn fallback_font(
        &mut self,
        components: &DirectWriteComponents,
        font_id: FontId,
        character: char,
        excluded: &[FontId],
    ) -> Option<FontId> {
        let base = self.fonts.get(font_id.0)?;
        let mut text = [0; 2];
        let len = character.encode_utf16(&mut text).len() as u32;
        let source: IDWriteTextAnalysisSource = FallbackAnalysisSource {
            text,
            len,
            locale: components.locale.clone(),
        }
        .into();
        let map = |fallback: &IDWriteFontFallback| {
            let mut mapped_length = 0;
            let mut mapped_font = None;
            let mut scale = 1.0;
            // SAFETY: The source owns `len` UTF-16 units and the locale. All COM
            // inputs are live, and the out pointers are valid for the call.
            unsafe {
                fallback.MapCharacters(
                    &source,
                    0,
                    len,
                    &base.font_collection,
                    &base.font_family_h,
                    base.font_face.GetWeight(),
                    base.font_face.GetStyle(),
                    base.font_face.GetStretch(),
                    &mut mapped_length,
                    &mut mapped_font,
                    &mut scale,
                )
            }
            .log_err()?;
            if mapped_length != len {
                return None;
            }
            let font = mapped_font?;
            // SAFETY: `font` is a live mapped font and the face reference is
            // compared only with references obtained from live cached faces.
            unsafe {
                let face: IDWriteFontFace3 = font.CreateFontFace().log_err()?.cast().log_err()?;
                let reference = face.GetFontFaceReference().log_err()?;
                for id in std::iter::once(&font_id).chain(excluded) {
                    let Some(info) = self.fonts.get(id.0) else {
                        continue;
                    };
                    let excluded = info.font_face.GetFontFaceReference().log_err()?;
                    if reference.Equals(&excluded).as_bool() {
                        return None;
                    }
                }
                Some((font, face))
            }
        };
        let (font, font_face) = base.fallbacks.as_ref().and_then(map).or_else(|| {
            // SAFETY: The factory remains live while obtaining the system fallback.
            let fallback = unsafe { components.factory.GetSystemFontFallback() }.log_err()?;
            map(&fallback)
        })?;

        let key = font_face.cast::<IUnknown>().log_err()?.as_raw().addr();
        if let Some(&id) = self.font_info_cache.get(&key)
            && self.fonts[id.0].font_face == font_face
        {
            return Some(id);
        }
        // SAFETY: The mapped font's family and collection are live COM objects.
        let (names, font_collection) = unsafe {
            let family = font.GetFontFamily().log_err()?;
            let names = family.GetFamilyNames().log_err()?;
            let font_collection = family.GetFontCollection().log_err()?.cast().log_err()?;
            (names, font_collection)
        };
        let font_family_h = HSTRING::from(get_name(names, &components.locale).log_err()?);
        let features = Self::generate_font_features(&components.factory, &FontFeatures::default())
            .log_err()?;
        Some(self.cache_font_info(
            FontInfo {
                font_family_h,
                face_info: font_face_info(&font_face),
                font_face,
                features,
                fallbacks: None,
                font_collection,
            },
            key,
        ))
    }

    fn cache_font_info(&mut self, info: FontInfo, font_face_key: usize) -> FontId {
        let font_id = FontId(self.fonts.len());
        self.fonts.push(info);
        self.font_info_cache.insert(font_face_key, font_id);
        font_id
    }

    fn select_and_cache_font(
        &mut self,
        components: &DirectWriteComponents,
        font: &Font,
    ) -> Option<FontId> {
        let select_font = |this: &mut DirectWriteState, font: &Font| -> Option<FontId> {
            let info = [&this.custom_font_collection, &this.system_font_collection]
                .into_iter()
                .find_map(|font_collection| {
                    DirectWriteState::make_font_from_font_collection(
                        font,
                        font_collection,
                        &components.factory,
                        &this.system_font_collection,
                        &this.custom_font_collection,
                        &components.system_ui_font_name,
                    )
                })?;

            let font_face_key = info.font_face.cast::<IUnknown>().unwrap().as_raw().addr();
            Some(this.cache_font_info(info, font_face_key))
        };

        let mut font_id = select_font(self, font);
        if font_id.is_none() {
            // Reselect from the current system collection, which picks up fonts
            // installed since it was fetched. Don't force a check for updates
            // (`checkForUpdates`): that blocks the UI thread for milliseconds on
            // every missing font, while the font cache service reports
            // installations without it.
            let mut collection = None;
            // SAFETY: `collection` is a valid out pointer for the duration of the call.
            let font_collection_updated = unsafe {
                components
                    .factory
                    .GetSystemFontCollection(false, &mut collection, false)
            }
            .log_err()
            .is_some();
            if font_collection_updated && let Some(collection) = collection {
                self.system_font_collection = collection;
            }
            font_id = select_font(self, font);
        };
        let font_id = font_id?;
        self.font_to_font_id.insert(font.clone(), font_id);
        Some(font_id)
    }

    fn add_fonts(
        &mut self,
        components: &DirectWriteComponents,
        fonts: Vec<Cow<'static, [u8]>>,
    ) -> Result<()> {
        for font_data in fonts {
            match font_data {
                Cow::Borrowed(data) => unsafe {
                    let font_file = components
                        .in_memory_loader
                        .CreateInMemoryFontFileReference(
                            &components.factory,
                            data.as_ptr().cast(),
                            data.len() as _,
                            None,
                        )?;
                    components.builder.AddFontFile(&font_file)?;
                },
                Cow::Owned(data) => unsafe {
                    let font_file = components
                        .in_memory_loader
                        .CreateInMemoryFontFileReference(
                            &components.factory,
                            data.as_ptr().cast(),
                            data.len() as _,
                            None,
                        )?;
                    components.builder.AddFontFile(&font_file)?;
                },
            }
        }
        let set = unsafe { components.builder.CreateFontSet()? };
        let collection = unsafe { components.factory.CreateFontCollectionFromFontSet(&set)? };
        self.custom_font_collection = collection;

        Ok(())
    }

    /// Builds the fallback for a font's fallback families, each looked up
    /// among the fonts added with `add_fonts` first, then the system's.
    fn generate_font_fallbacks(
        fallbacks: &FontFallbacks,
        factory: &IDWriteFactory5,
        system_font_collection: &IDWriteFontCollection1,
        custom_font_collection: &IDWriteFontCollection1,
    ) -> Result<Option<IDWriteFontFallback>> {
        let fallback_list = fallbacks.fallback_list();
        if fallback_list.is_empty() {
            return Ok(None);
        }
        unsafe {
            let builder = factory.CreateFontFallbackBuilder()?;
            let font_sets = [
                (custom_font_collection, custom_font_collection.GetFontSet()?),
                (system_font_collection, system_font_collection.GetFontSet()?),
            ];
            let mut unicode_ranges = Vec::new();
            for family_name in fallback_list {
                let family_name = HSTRING::from(family_name);
                let Some((collection, fonts)) =
                    font_sets.iter().find_map(|(collection, font_set)| {
                        let fonts = font_set
                            .GetMatchingFonts(
                                &family_name,
                                DWRITE_FONT_WEIGHT_NORMAL,
                                DWRITE_FONT_STRETCH_NORMAL,
                                DWRITE_FONT_STYLE_NORMAL,
                            )
                            .log_err()?;
                        (fonts.GetFontCount() > 0).then_some((*collection, fonts))
                    })
                else {
                    continue;
                };
                // DirectWrite picks the face for a run's weight and style among
                // the family's fonts, so map every character any face covers.
                unicode_ranges.clear();
                for index in 0..fonts.GetFontCount() {
                    let Some(font) = fonts
                        .GetFontFaceReference(index)
                        .and_then(|font_face| font_face.CreateFontFace())
                        .log_err()
                    else {
                        continue;
                    };
                    let mut count = 0;
                    font.GetUnicodeRanges(None, &mut count).ok();
                    let start = unicode_ranges.len();
                    unicode_ranges.resize_with(start + count as usize, Default::default);
                    if font
                        .GetUnicodeRanges(Some(&mut unicode_ranges[start..]), &mut count)
                        .log_err()
                        .is_none()
                    {
                        unicode_ranges.truncate(start);
                    }
                }
                merge_unicode_ranges(&mut unicode_ranges);
                if unicode_ranges.is_empty() {
                    continue;
                }
                // Without a collection, DirectWrite looks the family up
                // among the system's fonts only.
                let collection: IDWriteFontCollection = collection.cast()?;
                builder.AddMapping(
                    &unicode_ranges,
                    &[family_name.as_ptr()],
                    &collection,
                    None,
                    None,
                    1.0,
                )?;
            }
            let system_fallbacks = factory.GetSystemFontFallback()?;
            builder.AddMappings(&system_fallbacks)?;
            Ok(Some(builder.CreateFontFallback()?))
        }
    }

    fn generate_font_features(
        factory: &IDWriteFactory5,
        font_features: &FontFeatures,
    ) -> Result<IDWriteTypography> {
        let direct_write_features = unsafe { factory.CreateTypography()? };
        apply_font_features(&direct_write_features, font_features)?;
        Ok(direct_write_features)
    }

    fn make_font_from_font_collection(
        &Font {
            ref family,
            ref features,
            ref fallbacks,
            weight,
            style,
        }: &Font,
        collection: &IDWriteFontCollection1,
        factory: &IDWriteFactory5,
        system_font_collection: &IDWriteFontCollection1,
        custom_font_collection: &IDWriteFontCollection1,
        system_ui_font_name: &SharedString,
    ) -> Option<FontInfo> {
        const SYSTEM_UI_FONT_NAME: &str = ".SystemUIFont";
        let family = if family == SYSTEM_UI_FONT_NAME {
            system_ui_font_name
        } else {
            gpui::font_name_with_fallbacks_shared(&family, &system_ui_font_name)
        };
        let mut font_family_h = HSTRING::from(family.as_str());
        let from_font_set = unsafe {
            Self::font_face_from_font_set(collection, &mut font_family_h, weight, style)
        };
        let font_face = match from_font_set {
            Ok(Some(font_face)) => font_face,
            // On some machines every font set lookup fails (E_NOTIMPL, Arial
            // included), and a font that cannot be opened at all panics in
            // `TextSystem::resolve_font` at startup; the family-name lookup
            // of the first DirectWrite interfaces still works there.
            found_none_or_failed => {
                if let Err(error) = found_none_or_failed {
                    log::warn!(
                        "font set lookup of font family {family:?} failed, \
                         looking it up by name: {error:#}"
                    );
                }
                let font_face = unsafe {
                    Self::font_face_from_family_name(collection, &font_family_h, weight, style)
                }
                .with_context(|| format!("family-name lookup of font family {family:?}"))
                .log_err()
                .flatten()?;
                log::warn!("font family {family:?} resolved through the family-name lookup");
                font_face
            }
        };
        // The font draws without features that do not apply (tabular
        // numerals and the like) rather than not at all.
        let direct_write_features = Self::generate_font_features(factory, features)
            .or_else(|error| {
                log::warn!("dropping the features of font family {family:?}: {error:#}");
                unsafe { factory.CreateTypography() }.context("CreateTypography")
            })
            .log_err()?;
        let fallbacks = fallbacks.as_ref().and_then(|fallbacks| {
            Self::generate_font_fallbacks(fallbacks, factory, system_font_collection, custom_font_collection)
                .log_err()
                .flatten()
        });
        Some(FontInfo {
            face_info: font_face_info(&font_face),
            font_family_h,
            font_face,
            features: direct_write_features,
            fallbacks,
            font_collection: collection.clone(),
        })
    }

    /// The first face of `family` the collection's font set can open: `None`
    /// when it has no such face, an error when it has some and none opened.
    unsafe fn font_face_from_font_set(
        collection: &IDWriteFontCollection1,
        family: &mut HSTRING,
        weight: FontWeight,
        style: FontStyle,
    ) -> Result<Option<IDWriteFontFace3>> {
        let font_set = unsafe { collection.GetFontSet() }.context("GetFontSet")?;
        let matching_fonts = |family: &HSTRING| unsafe {
            font_set.GetMatchingFonts(
                family,
                font_weight_to_dwrite(weight),
                DWRITE_FONT_STRETCH_NORMAL,
                font_style_to_dwrite(style),
            )
        }
        .context("GetMatchingFonts");
        let mut fonts = matching_fonts(family)?;
        if unsafe { fonts.GetFontCount() } == 0
            && let Some(wws_family) = wws_family_for_typographic_family(&font_set, family)
        {
            fonts = matching_fonts(&wws_family)?;
            *family = wws_family;
        }
        let mut last_error = None;
        for index in 0..unsafe { fonts.GetFontCount() } {
            let font_face = unsafe { fonts.GetFontFaceReference(index) }
                .context("GetFontFaceReference")
                .and_then(|reference| {
                    unsafe { reference.CreateFontFace() }
                        .context("IDWriteFontFaceReference::CreateFontFace")
                });
            match font_face {
                Ok(font_face) => return Ok(Some(font_face)),
                Err(error) => last_error = Some(error),
            }
        }
        last_error.map_or(Ok(None), Err)
    }

    /// The first face of `family` that opens, best match first, through the
    /// collection's font families rather than its font set: `None` when it
    /// has no such family, an error when it has one and no face opened.
    unsafe fn font_face_from_family_name(
        collection: &IDWriteFontCollection1,
        family: &HSTRING,
        weight: FontWeight,
        style: FontStyle,
    ) -> Result<Option<IDWriteFontFace3>> {
        let mut index = 0;
        let mut exists = BOOL(0);
        unsafe { collection.FindFamilyName(family, &mut index, &mut exists) }
            .context("FindFamilyName")?;
        if !exists.as_bool() {
            return Ok(None);
        }
        let fonts = unsafe {
            collection
                .GetFontFamily(index)
                .context("GetFontFamily")?
                .GetMatchingFonts(
                    font_weight_to_dwrite(weight),
                    DWRITE_FONT_STRETCH_NORMAL,
                    font_style_to_dwrite(style),
                )
                .context("GetMatchingFonts")?
        };
        let mut last_error = None;
        for index in 0..unsafe { fonts.GetFontCount() } {
            let font_face = unsafe { fonts.GetFont(index) }
                .context("IDWriteFontList::GetFont")
                .and_then(|font| {
                    unsafe { font.CreateFontFace() }.context("IDWriteFont::CreateFontFace")
                })
                .and_then(|font_face| {
                    font_face
                        .cast::<IDWriteFontFace3>()
                        .context("IDWriteFontFace3")
                });
            match font_face {
                Ok(font_face) => return Ok(Some(font_face)),
                Err(error) => last_error = Some(error),
            }
        }
        last_error.map_or(Ok(None), Err)
    }

    fn layout_line(
        &mut self,
        components: &DirectWriteComponents,
        text: &str,
        font_size: Pixels,
        font_runs: &[FontRun],
    ) -> Result<LineLayout> {
        let tab_interval = if let Some(first_run) = font_runs.first() {
            let key = (first_run.font_id, font_size);
            let interval = match self.tab_intervals.get(&key).copied() {
                Some(interval) => interval,
                None => {
                    let space = self
                        .glyph_for_char(first_run.font_id, ' ')
                        .context("failed to find the initial font's space glyph")?;
                    let advance = self.get_advance(first_run.font_id, space)?.width;
                    let units_per_em = self.font_metrics(first_run.font_id).units_per_em;
                    let interval = font_size * (4.0 * advance / units_per_em as f32);
                    self.tab_intervals.insert(key, interval);
                    interval
                }
            };
            Some(interval)
        } else {
            None
        };
        if !text.contains(is_line_separator) {
            return self.layout_line_without_separators(
                components,
                text,
                font_size,
                font_runs,
                tab_interval,
            );
        }

        // DirectWrite honors mandatory breaks even without wrapping. Keep each
        // separator at a segment's end so no subsequent text moves to a new baseline.
        let mut layout = glyphless_layout(text, font_size);
        let mut remaining_runs = font_runs;
        let mut run_offset = 0;
        let mut text_offset = 0;
        let mut segment_runs = SmallVec::<[FontRun; 4]>::new();
        for segment in text.split_inclusive(is_line_separator) {
            segment_runs.clear();
            let mut remaining_bytes = segment.len();
            while remaining_bytes > 0 {
                let Some(run) = remaining_runs.first() else {
                    break;
                };
                let len = remaining_bytes.min(run.len - run_offset);
                if len > 0 {
                    segment_runs.push(FontRun {
                        len,
                        font_id: run.font_id,
                    });
                }
                remaining_bytes -= len;
                run_offset += len;
                if run_offset == run.len {
                    remaining_runs = &remaining_runs[1..];
                    run_offset = 0;
                }
            }

            let segment_layout = self.layout_line_without_separators(
                components,
                segment,
                font_size,
                &segment_runs,
                tab_interval,
            )?;
            for mut run in segment_layout.runs {
                run.glyphs.translate(text_offset, layout.width);
                if let Some(last) = layout.runs.last_mut()
                    && last.font_id == run.font_id
                {
                    last.glyphs.append(&mut run.glyphs);
                } else {
                    layout.runs.push(run);
                }
            }
            layout.width += segment_layout.width;
            layout.ascent = layout.ascent.max(segment_layout.ascent);
            layout.descent = layout.descent.max(segment_layout.descent);
            text_offset += segment.len();
        }
        Ok(layout)
    }

    fn layout_line_without_separators(
        &mut self,
        components: &DirectWriteComponents,
        text: &str,
        font_size: Pixels,
        font_runs: &[FontRun],
        tab_interval: Option<Pixels>,
    ) -> Result<LineLayout> {
        if font_runs.is_empty() {
            return Ok(glyphless_layout(text, font_size));
        }
        // A paragraph's base direction is that of its first strong character (UAX #9, rules P2
        // and P3). Callers pass one paragraph at a time.
        let right_to_left = unicode_bidi::get_base_direction(text) == unicode_bidi::Direction::Rtl;
        unsafe {
            self.layout_line_scratch.clear();
            self.layout_line_scratch.extend(text.encode_utf16());
            let text_wide = &*self.layout_line_scratch;

            let mut utf8_offset = 0usize;
            let mut utf16_offset = 0u32;
            let text_layout = {
                let first_run = &font_runs[0];
                let font_info = &self.fonts[first_run.font_id.0];
                let collection = &font_info.font_collection;
                let format: IDWriteTextFormat1 = components
                    .factory
                    .CreateTextFormat(
                        &font_info.font_family_h,
                        collection,
                        font_info.font_face.GetWeight(),
                        font_info.font_face.GetStyle(),
                        DWRITE_FONT_STRETCH_NORMAL,
                        font_size.as_f32(),
                        &components.locale,
                    )?
                    .cast()?;
                if let Some(ref fallbacks) = font_info.fallbacks {
                    format.SetFontFallback(fallbacks)?;
                }
                if let Some(tab_interval) = tab_interval {
                    format.SetIncrementalTabStop(tab_interval.as_f32())?;
                }
                // DirectWrite lays every paragraph out left to right unless told otherwise.
                if right_to_left {
                    format.SetReadingDirection(DWRITE_READING_DIRECTION_RIGHT_TO_LEFT)?;
                    format.SetWordWrapping(DWRITE_WORD_WRAPPING_NO_WRAP)?;
                }

                // A right-to-left paragraph starts at the layout's right edge, so an infinite
                // width would put it at infinity. It doesn't wrap, so start with no width and set
                // the text's width once its fonts are set.
                let max_width = if right_to_left { 0.0 } else { f32::INFINITY };
                let layout = components.factory.CreateTextLayout(
                    text_wide,
                    &format,
                    max_width,
                    f32::INFINITY,
                )?;
                let current_text = &text[utf8_offset..(utf8_offset + first_run.len)];
                utf8_offset += first_run.len;
                let current_text_utf16_length = current_text.encode_utf16().count() as u32;
                let text_range = DWRITE_TEXT_RANGE {
                    startPosition: utf16_offset,
                    length: current_text_utf16_length,
                };
                layout.SetTypography(&font_info.features, text_range)?;
                utf16_offset += current_text_utf16_length;

                layout
            };

            // Take the line's ascent and descent from the requested fonts only. DirectWrite's line
            // metrics also cover fallback fonts, so typing a character drawn with a taller
            // fallback font would move the whole line's baseline. DirectWrite puts a font's line
            // gap above the baseline, so the ascent includes it here too.
            let (ascent, descent) =
                font_runs
                    .iter()
                    .fold((Pixels::ZERO, Pixels::ZERO), |(ascent, descent), run| {
                        let metrics = self.font_metrics(run.font_id);
                        let scale = font_size / metrics.units_per_em as f32;
                        (
                            ascent.max(scale * (metrics.ascent + metrics.line_gap)),
                            descent.max(scale * -metrics.descent),
                        )
                    });
            let mut break_ligatures = true;
            for run in &font_runs[1..] {
                if run.len == 0 {
                    continue;
                }
                let font_info = &self.fonts[run.font_id.0];
                let current_text = &text[utf8_offset..(utf8_offset + run.len)];
                utf8_offset += run.len;
                let current_text_utf16_length = current_text.encode_utf16().count() as u32;

                let collection = &font_info.font_collection;
                let text_range = DWRITE_TEXT_RANGE {
                    startPosition: utf16_offset,
                    length: current_text_utf16_length,
                };
                utf16_offset += current_text_utf16_length;
                text_layout.SetFontCollection(collection, text_range)?;
                text_layout.SetFontFamilyName(&font_info.font_family_h, text_range)?;
                let font_size = if break_ligatures {
                    font_size.as_f32().next_up()
                } else {
                    font_size.as_f32()
                };
                text_layout.SetFontSize(font_size, text_range)?;
                text_layout.SetFontStyle(font_info.font_face.GetStyle(), text_range)?;
                text_layout.SetFontWeight(font_info.font_face.GetWeight(), text_range)?;
                text_layout.SetTypography(&font_info.features, text_range)?;

                break_ligatures = !break_ligatures;
            }

            if right_to_left {
                let mut metrics = DWRITE_TEXT_METRICS::default();
                text_layout.GetMetrics(&mut metrics)?;
                text_layout.SetMaxWidth(metrics.widthIncludingTrailingWhitespace)?;
            }

            self.index_converter.reset(text);
            self.run_order_scratch.clear();
            let mut renderer_context = RendererContext {
                text_system: self,
                components,
                runs: Vec::new(),
                runs_in_visual_order: true,
                layout: &text_layout,
                width: 0.0,
            };
            text_layout.Draw(
                Some((&raw mut renderer_context).cast::<c_void>().cast_const()),
                &components.text_renderer.0,
                0.0,
                0.0,
            )?;
            let width = px(renderer_context.width);
            let runs = renderer_context.finish_runs();

            Ok(LineLayout {
                font_size,
                width,
                ascent,
                descent,
                runs,
                len: text.len(),
            })
        }
    }

    fn font_metrics(&self, font_id: FontId) -> FontMetrics {
        unsafe {
            let font_info = &self.fonts[font_id.0];
            let mut metrics = std::mem::zeroed();
            font_info.font_face.GetMetrics(&mut metrics);

            FontMetrics {
                units_per_em: metrics.Base.designUnitsPerEm as _,
                ascent: metrics.Base.ascent as _,
                descent: -(metrics.Base.descent as f32),
                line_gap: metrics.Base.lineGap as _,
                underline_position: metrics.Base.underlinePosition as _,
                underline_thickness: metrics.Base.underlineThickness as _,
                cap_height: metrics.Base.capHeight as _,
                x_height: metrics.Base.xHeight as _,
                bounding_box: Bounds {
                    origin: Point {
                        x: metrics.glyphBoxLeft as _,
                        y: metrics.glyphBoxBottom as _,
                    },
                    size: Size {
                        width: (metrics.glyphBoxRight - metrics.glyphBoxLeft) as _,
                        height: (metrics.glyphBoxTop - metrics.glyphBoxBottom) as _,
                    },
                },
            }
        }
    }

    fn with_glyph_run<R>(
        &self,
        params: &RenderGlyphParams,
        f: impl FnOnce(&DWRITE_GLYPH_RUN, Vector2) -> R,
    ) -> R {
        let font = &self.fonts[params.font_id.0];
        let glyph_id = [params.glyph_id.0 as u16];
        let advance = [0.0];
        let offset = [DWRITE_GLYPH_OFFSET::default()];
        let glyph_run = DWRITE_GLYPH_RUN {
            fontFace: ManuallyDrop::new(Some(unsafe { std::ptr::read(&***font.font_face) })),
            fontEmSize: params.font_size.as_f32() * params.scale_factor,
            glyphCount: 1,
            glyphIndices: glyph_id.as_ptr(),
            glyphAdvances: advance.as_ptr(),
            glyphOffsets: offset.as_ptr(),
            isSideways: BOOL(0),
            bidiLevel: 0,
        };
        let baseline_origin = Vector2::new(
            params.subpixel_variant.x as f32 / SUBPIXEL_VARIANTS_X as f32,
            params.subpixel_variant.y as f32 / gpui::SUBPIXEL_VARIANTS_Y as f32,
        );
        f(&glyph_run, baseline_origin)
    }

    fn rendering_mode(
        &self,
        params: &RenderGlyphParams,
    ) -> Result<(DWRITE_RENDERING_MODE1, DWRITE_GRID_FIT_MODE)> {
        let font = &self.fonts[params.font_id.0];
        let mut rendering_mode = DWRITE_RENDERING_MODE1::default();
        let mut grid_fit_mode = DWRITE_GRID_FIT_MODE::default();
        unsafe {
            font.font_face.GetRecommendedRenderingMode(
                params.font_size.as_f32() * params.scale_factor,
                96.0,
                96.0,
                None,
                false,
                DWRITE_OUTLINE_THRESHOLD_ANTIALIASED,
                DWRITE_MEASURING_MODE_NATURAL,
                None,
                &mut rendering_mode,
                &mut grid_fit_mode,
            )?;
        }
        // We rasterize into bitmaps, which outline rendering can't produce.
        let rendering_mode = match rendering_mode {
            DWRITE_RENDERING_MODE1_OUTLINE => DWRITE_RENDERING_MODE1_NATURAL_SYMMETRIC,
            // `GetAlphaTextureBounds`/`CreateAlphaTexture` report an EMPTY result when a
            // ClearType 3x1 texture is asked of an ALIASED analysis, and `raster_bounds` turns
            // that into zero bounds, which makes `Window::paint_glyph` skip the glyph without
            // a log while its advance stays in the layout. The two decisions can disagree
            // because `recommended_rendering_mode` (which sets `subpixel_rendering`) answers
            // per system ClearType setting, whereas this asks DirectWrite per font and size —
            // and a font's `gasp` table can say "no antialiasing at this ppem". Keep the mode
            // compatible with the texture the caller is about to request.
            DWRITE_RENDERING_MODE1_ALIASED if params.subpixel_rendering => {
                DWRITE_RENDERING_MODE1_NATURAL_SYMMETRIC
            }
            mode => mode,
        };
        // Grayscale is what a translucent (Mica) window gets. Windows' own
        // apps render it symmetric and without grid fitting; the recommended
        // mode snaps stems to the pixel grid at 100% scale, which reads
        // hard-edged beside them.
        let (rendering_mode, grid_fit_mode) = if params.subpixel_rendering {
            (rendering_mode, grid_fit_mode)
        } else {
            (
                DWRITE_RENDERING_MODE1_NATURAL_SYMMETRIC,
                DWRITE_GRID_FIT_MODE_DISABLED,
            )
        };
        Ok((rendering_mode, grid_fit_mode))
    }

    fn glyph_analysis(
        &self,
        components: &DirectWriteComponents,
        params: &RenderGlyphParams,
    ) -> Result<IDWriteGlyphRunAnalysis> {
        let (rendering_mode, grid_fit_mode) = self.rendering_mode(params)?;
        let antialias_mode = if params.subpixel_rendering {
            DWRITE_TEXT_ANTIALIAS_MODE_CLEARTYPE
        } else {
            DWRITE_TEXT_ANTIALIAS_MODE_GRAYSCALE
        };
        self.with_glyph_run(params, |glyph_run, origin| unsafe {
            Ok(components.factory.CreateGlyphRunAnalysis(
                glyph_run,
                None,
                rendering_mode,
                DWRITE_MEASURING_MODE_NATURAL,
                grid_fit_mode,
                antialias_mode,
                origin.X,
                origin.Y,
            )?)
        })
    }

    fn color_layers(
        &self,
        components: &DirectWriteComponents,
        params: &RenderGlyphParams,
    ) -> Result<Vec<ColorLayer>> {
        let (rendering_mode, grid_fit_mode) = self.rendering_mode(params)?;
        self.with_glyph_run(params, |glyph_run, origin| {
            // todo: support formats other than COLR
            let color_runs = match unsafe {
                components.factory.TranslateColorGlyphRun(
                    origin,
                    glyph_run,
                    None,
                    DWRITE_GLYPH_IMAGE_FORMATS_COLR,
                    DWRITE_MEASURING_MODE_NATURAL,
                    None,
                    0,
                )
            } {
                Ok(color_runs) => color_runs,
                Err(error) if error.code() == DWRITE_E_NOCOLOR => return Ok(Vec::new()),
                Err(error) => return Err(error.into()),
            };
            let mut layers = Vec::new();
            while unsafe { color_runs.MoveNext() }?.as_bool() {
                let color_run = unsafe { &*color_runs.GetCurrentRun()? };
                let image_format =
                    color_run.glyphImageFormat & !DWRITE_GLYPH_IMAGE_FORMATS_TRUETYPE;
                if image_format != DWRITE_GLYPH_IMAGE_FORMATS_COLR {
                    continue;
                }
                let analysis = unsafe {
                    components.factory.CreateGlyphRunAnalysis(
                        &color_run.Base.glyphRun,
                        None,
                        rendering_mode,
                        DWRITE_MEASURING_MODE_NATURAL,
                        grid_fit_mode,
                        DWRITE_TEXT_ANTIALIAS_MODE_GRAYSCALE,
                        color_run.Base.baselineOriginX,
                        color_run.Base.baselineOriginY,
                    )?
                };
                let color = color_run.Base.runColor;
                layers.push(ColorLayer {
                    color: Rgba {
                        r: color.r,
                        g: color.g,
                        b: color.b,
                        a: color.a,
                    },
                    analysis,
                });
            }
            Ok(layers)
        })
    }

    fn raster_bounds(
        &self,
        components: &DirectWriteComponents,
        params: &RenderGlyphParams,
    ) -> Result<Bounds<DevicePixels>> {
        let color_layers = if params.is_emoji {
            self.color_layers(components, params)
                .context("Failed to measure color glyph layers")
                .log_err()
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let analyses: SmallVec<[IDWriteGlyphRunAnalysis; 1]> = if color_layers.is_empty() {
            smallvec::smallvec![self.glyph_analysis(components, params)?]
        } else {
            color_layers
                .into_iter()
                .map(|layer| layer.analysis)
                .collect()
        };
        let texture_type = if params.subpixel_rendering {
            DWRITE_TEXTURE_CLEARTYPE_3x1
        } else {
            DWRITE_TEXTURE_ALIASED_1x1
        };

        let mut union: Option<Bounds<DevicePixels>> = None;
        for analysis in analyses {
            let rect = unsafe { analysis.GetAlphaTextureBounds(texture_type)? };
            let bounds = Bounds::from_corners(
                point(rect.left.into(), rect.top.into()),
                point(rect.right.into(), rect.bottom.into()),
            );
            if !bounds.is_empty() {
                union = Some(union.map_or(bounds, |union| union.union(&bounds)));
            }
        }
        Ok(union.unwrap_or_default())
    }

    fn glyph_for_char(&self, font_id: FontId, ch: char) -> Option<GlyphId> {
        let font_info = &self.fonts[font_id.0];
        let codepoints = ch as u32;
        let mut glyph_indices = 0u16;
        unsafe {
            font_info
                .font_face
                .GetGlyphIndices(&raw const codepoints, 1, &raw mut glyph_indices)
                .log_err()
        }
        .map(|_| GlyphId(glyph_indices as u32))
    }

    fn rasterize_glyph(
        &self,
        components: &DirectWriteComponents,
        params: &RenderGlyphParams,
        glyph_bounds: Bounds<DevicePixels>,
    ) -> Result<(Size<DevicePixels>, Vec<u8>)> {
        if glyph_bounds.size.width.0 == 0 || glyph_bounds.size.height.0 == 0 {
            anyhow::bail!("glyph bounds are empty");
        }

        let bitmap_data = if params.is_emoji {
            if let Ok(color) = self.rasterize_color(components, params, glyph_bounds) {
                color
            } else {
                let monochrome = self.rasterize_monochrome(components, params, glyph_bounds)?;
                monochrome
                    .into_iter()
                    .flat_map(|pixel| [0, 0, 0, pixel])
                    .collect::<Vec<_>>()
            }
        } else {
            self.rasterize_monochrome(components, params, glyph_bounds)?
        };

        Ok((glyph_bounds.size, bitmap_data))
    }

    fn rasterize_monochrome(
        &self,
        components: &DirectWriteComponents,
        params: &RenderGlyphParams,
        glyph_bounds: Bounds<DevicePixels>,
    ) -> Result<Vec<u8>> {
        let glyph_analysis = self.glyph_analysis(components, params)?;
        if !params.subpixel_rendering {
            let mut bitmap_data =
                vec![0u8; glyph_bounds.size.width.0 as usize * glyph_bounds.size.height.0 as usize];
            unsafe {
                glyph_analysis.CreateAlphaTexture(
                    DWRITE_TEXTURE_ALIASED_1x1,
                    &RECT {
                        left: glyph_bounds.origin.x.0,
                        top: glyph_bounds.origin.y.0,
                        right: glyph_bounds.size.width.0 + glyph_bounds.origin.x.0,
                        bottom: glyph_bounds.size.height.0 + glyph_bounds.origin.y.0,
                    },
                    &mut bitmap_data,
                )?;
            }

            return Ok(bitmap_data);
        }

        let width = glyph_bounds.size.width.0 as usize;
        let height = glyph_bounds.size.height.0 as usize;
        let pixel_count = width * height;

        let mut bitmap_data = vec![0u8; pixel_count * 4];

        unsafe {
            glyph_analysis.CreateAlphaTexture(
                DWRITE_TEXTURE_CLEARTYPE_3x1,
                &RECT {
                    left: glyph_bounds.origin.x.0,
                    top: glyph_bounds.origin.y.0,
                    right: glyph_bounds.size.width.0 + glyph_bounds.origin.x.0,
                    bottom: glyph_bounds.size.height.0 + glyph_bounds.origin.y.0,
                },
                &mut bitmap_data[..pixel_count * 3],
            )?;
        }

        // The output buffer expects RGBA data, so pad the alpha channel with zeros.
        for pixel_ix in (0..pixel_count).rev() {
            let src = pixel_ix * 3;
            let dst = pixel_ix * 4;
            (
                bitmap_data[dst],
                bitmap_data[dst + 1],
                bitmap_data[dst + 2],
                bitmap_data[dst + 3],
            ) = (
                bitmap_data[src],
                bitmap_data[src + 1],
                bitmap_data[src + 2],
                0,
            );
        }

        Ok(bitmap_data)
    }

    fn rasterize_color(
        &self,
        components: &DirectWriteComponents,
        params: &RenderGlyphParams,
        glyph_bounds: Bounds<DevicePixels>,
    ) -> Result<Vec<u8>> {
        let layers = self.color_layers(components, params)?;
        anyhow::ensure!(!layers.is_empty(), "the glyph has no color layers");
        let mut bitmap = ColorGlyphBitmap::new(glyph_bounds.size);
        let rendering_params = system_font_rendering_params();
        let mut coverage = Vec::new();
        for layer in layers {
            let layer_bounds = unsafe {
                layer
                    .analysis
                    .GetAlphaTextureBounds(DWRITE_TEXTURE_ALIASED_1x1)?
            };
            let layer_size = size(
                layer_bounds.right - layer_bounds.left,
                layer_bounds.bottom - layer_bounds.top,
            );
            if layer_size.width <= 0 || layer_size.height <= 0 {
                continue;
            }
            coverage.clear();
            coverage.resize((layer_size.width * layer_size.height) as usize, 0);
            unsafe {
                layer.analysis.CreateAlphaTexture(
                    DWRITE_TEXTURE_ALIASED_1x1,
                    &layer_bounds,
                    &mut coverage,
                )?
            };
            bitmap.composite(
                layer.color,
                bounds(
                    point(
                        layer_bounds.left - glyph_bounds.origin.x.0,
                        layer_bounds.top - glyph_bounds.origin.y.0,
                    ),
                    layer_size,
                ),
                &coverage,
                rendering_params,
            );
        }
        Ok(bitmap.into_straight_bgra())
    }

    fn get_typographic_bounds(&self, font_id: FontId, glyph_id: GlyphId) -> Result<Bounds<f32>> {
        unsafe {
            let font = &self.fonts[font_id.0].font_face;
            let glyph_indices = [glyph_id.0 as u16];
            let mut metrics = [DWRITE_GLYPH_METRICS::default()];
            font.GetDesignGlyphMetrics(glyph_indices.as_ptr(), 1, metrics.as_mut_ptr(), false)?;

            let metrics = &metrics[0];
            let advance_width = metrics.advanceWidth as i32;
            let advance_height = metrics.advanceHeight as i32;
            let left_side_bearing = metrics.leftSideBearing;
            let right_side_bearing = metrics.rightSideBearing;
            let top_side_bearing = metrics.topSideBearing;
            let bottom_side_bearing = metrics.bottomSideBearing;
            let vertical_origin_y = metrics.verticalOriginY;

            let y_offset = vertical_origin_y + bottom_side_bearing - advance_height;
            let width = advance_width - (left_side_bearing + right_side_bearing);
            let height = advance_height - (top_side_bearing + bottom_side_bearing);

            Ok(Bounds {
                origin: Point {
                    x: left_side_bearing as f32,
                    y: y_offset as f32,
                },
                size: Size {
                    width: width as f32,
                    height: height as f32,
                },
            })
        }
    }

    fn get_advance(&self, font_id: FontId, glyph_id: GlyphId) -> Result<Size<f32>> {
        unsafe {
            let font = &self.fonts[font_id.0].font_face;
            let glyph_indices = [glyph_id.0 as u16];
            let mut metrics = [DWRITE_GLYPH_METRICS::default()];
            font.GetDesignGlyphMetrics(glyph_indices.as_ptr(), 1, metrics.as_mut_ptr(), false)?;

            let metrics = &metrics[0];

            Ok(Size {
                width: metrics.advanceWidth as f32,
                height: 0.0,
            })
        }
    }

    fn all_font_names(&self, components: &DirectWriteComponents) -> Vec<String> {
        let mut result =
            get_font_names_from_collection(&self.system_font_collection, &components.locale);
        result.extend(get_font_names_from_collection(
            &self.custom_font_collection,
            &components.locale,
        ));
        // Fonts are found by their typographic family names too.
        for collection in [&self.system_font_collection, &self.custom_font_collection] {
            result.extend(get_typographic_names_from_collection(
                collection,
                &components.locale,
            ));
        }
        result.sort_unstable();
        result.dedup();
        result
    }
}

struct ColorLayer {
    color: Rgba,
    analysis: IDWriteGlyphRunAnalysis,
}

struct ColorGlyphBitmap {
    width: usize,
    height: usize,
    blue: Vec<f32>,
    green: Vec<f32>,
    red: Vec<f32>,
    alpha: Vec<f32>,
}

impl ColorGlyphBitmap {
    fn new(size: Size<DevicePixels>) -> Self {
        let width = size.width.0.max(0) as usize;
        let height = size.height.0.max(0) as usize;
        let len = width * height;
        Self {
            width,
            height,
            blue: vec![0.0; len],
            green: vec![0.0; len],
            red: vec![0.0; len],
            alpha: vec![0.0; len],
        }
    }

    fn composite(
        &mut self,
        color: Rgba,
        bounds: Bounds<i32>,
        coverage: &[u8],
        rendering_params: &FontRenderingParams,
    ) {
        let FontRenderingParams {
            gamma_ratios,
            grayscale_enhanced_contrast,
            ..
        } = *rendering_params;
        let Rgba {
            r: red,
            g: green,
            b: blue,
            a: color_alpha,
        } = color;
        let brightness = color_brightness([red, green, blue]);
        let contrast = light_on_dark_contrast(grayscale_enhanced_contrast, brightness);

        let width = self.width as i32;
        let height = self.height as i32;
        let left = bounds.origin.x.clamp(0, width);
        let right = (bounds.origin.x + bounds.size.width).clamp(left, width);
        let top = bounds.origin.y.clamp(0, height);
        let bottom = (bounds.origin.y + bounds.size.height).clamp(top, height);
        let len = (right - left) as usize;
        let skipped_columns = (left - bounds.origin.x) as usize;
        for y in top..bottom {
            let coverage_start =
                (y - bounds.origin.y) as usize * bounds.size.width as usize + skipped_columns;
            let pixel_start = y as usize * self.width + left as usize;
            let pixels = pixel_start..pixel_start + len;
            // Equal-length slices let the compiler drop the bounds checks in the loop below.
            let (
                Some(coverage_row),
                Some(blue_row),
                Some(green_row),
                Some(red_row),
                Some(alpha_row),
            ) = (
                coverage.get(coverage_start..coverage_start + len),
                self.blue.get_mut(pixels.clone()),
                self.green.get_mut(pixels.clone()),
                self.red.get_mut(pixels.clone()),
                self.alpha.get_mut(pixels),
            )
            else {
                log::error!("color glyph layer coverage is smaller than its bounds");
                return;
            };
            for index in 0..len {
                let corrected = apply_alpha_correction(
                    enhance_contrast(coverage_row[index] as f32 / 255.0, contrast),
                    brightness,
                    gamma_ratios,
                );
                let alpha = (corrected * color_alpha).clamp(0.0, 1.0);
                let remaining = 1.0 - alpha;
                blue_row[index] = blue * alpha + blue_row[index] * remaining;
                green_row[index] = green * alpha + green_row[index] * remaining;
                red_row[index] = red * alpha + red_row[index] * remaining;
                alpha_row[index] = alpha + alpha_row[index] * remaining;
            }
        }
    }

    fn into_straight_bgra(self) -> Vec<u8> {
        let len = self.alpha.len();
        let mut bytes = vec![0u8; len * 4];
        let (blue, green, red, alpha) = (
            &self.blue[..len],
            &self.green[..len],
            &self.red[..len],
            &self.alpha[..len],
        );
        for (index, pixel) in bytes.chunks_exact_mut(4).enumerate() {
            let pixel_alpha = alpha[index].clamp(0.0, 1.0);
            let unpremultiply = if pixel_alpha > 0.0 {
                1.0 / pixel_alpha
            } else {
                0.0
            };
            pixel[0] = to_unorm8(blue[index] * unpremultiply);
            pixel[1] = to_unorm8(green[index] * unpremultiply);
            pixel[2] = to_unorm8(red[index] * unpremultiply);
            pixel[3] = to_unorm8(pixel_alpha);
        }
        bytes
    }
}

fn to_unorm8(value: f32) -> u8 {
    // Not `round()`, since SSE2 has no rounding instruction.
    (value.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

// These mirror the functions of the same names in `gpui_renderer_d3d11`'s `shaders.hlsl`.

fn color_brightness([red, green, blue]: [f32; 3]) -> f32 {
    red * 0.30 + green * 0.59 + blue * 0.11
}

fn light_on_dark_contrast(enhanced_contrast: f32, brightness: f32) -> f32 {
    enhanced_contrast * (4.0 * (0.75 - brightness)).clamp(0.0, 1.0)
}

fn enhance_contrast(alpha: f32, contrast: f32) -> f32 {
    alpha * (contrast + 1.0) / (alpha * contrast + 1.0)
}

fn apply_alpha_correction(alpha: f32, brightness: f32, gamma_ratios: [f32; 4]) -> f32 {
    let brightness_adjustment = gamma_ratios[0] * brightness + gamma_ratios[1];
    let correction =
        brightness_adjustment * alpha + (gamma_ratios[2] * brightness + gamma_ratios[3]);
    alpha + alpha * (1.0 - alpha) * correction
}

struct TextRendererWrapper(IDWriteTextRenderer);

impl TextRendererWrapper {
    fn new(locale_str: HSTRING) -> Self {
        let inner = TextRenderer::new(locale_str);
        TextRendererWrapper(inner.into())
    }
}

#[implement(IDWriteTextRenderer)]
struct TextRenderer {
    locale: HSTRING,
}

impl TextRenderer {
    fn new(locale: HSTRING) -> Self {
        TextRenderer { locale }
    }
}

struct RendererContext<'t, 'a, 'b> {
    text_system: &'t mut DirectWriteState,
    components: &'a DirectWriteComponents,
    runs: Vec<ShapedRun>,
    runs_in_visual_order: bool,
    layout: &'b IDWriteTextLayout,
    width: f32,
}

impl RendererContext<'_, '_, '_> {
    fn push_run(&mut self, left: f32, run: ShapedRun) {
        let order = &mut self.text_system.run_order_scratch;
        if order
            .last()
            .is_some_and(|(previous_left, _)| previous_left.total_cmp(&left).is_gt())
        {
            self.runs_in_visual_order = false;
        }
        order.push((left, self.runs.len()));
        self.runs.push(run);
    }

    fn finish_runs(mut self) -> Vec<ShapedRun> {
        if self.runs_in_visual_order {
            return self.runs;
        }

        // A style boundary can split an RTL span into callbacks delivered rightmost first.
        let order = &mut self.text_system.run_order_scratch;
        order.sort_unstable_by(|(left_a, source_a), (left_b, source_b)| {
            left_a
                .total_cmp(left_b)
                .then_with(|| source_a.cmp(source_b))
        });
        // Each entry names the source for that destination. Follow each cycle in place,
        // marking destinations as fixed so later iterations skip them.
        for start in 0..order.len() {
            let mut destination = start;
            loop {
                let source = std::mem::replace(&mut order[destination].1, destination);
                if source == start {
                    break;
                }
                self.runs.swap(destination, source);
                destination = source;
            }
        }
        self.runs
    }
}

#[allow(non_snake_case)]
impl IDWritePixelSnapping_Impl for TextRenderer_Impl {
    fn IsPixelSnappingDisabled(
        &self,
        _clientdrawingcontext: *const ::core::ffi::c_void,
    ) -> windows::core::Result<BOOL> {
        Ok(BOOL(0))
    }

    fn GetCurrentTransform(
        &self,
        _clientdrawingcontext: *const ::core::ffi::c_void,
        transform: *mut DWRITE_MATRIX,
    ) -> windows::core::Result<()> {
        unsafe {
            *transform = DWRITE_MATRIX {
                m11: 1.0,
                m12: 0.0,
                m21: 0.0,
                m22: 1.0,
                dx: 0.0,
                dy: 0.0,
            };
        }
        Ok(())
    }

    fn GetPixelsPerDip(
        &self,
        _clientdrawingcontext: *const ::core::ffi::c_void,
    ) -> windows::core::Result<f32> {
        Ok(1.0)
    }
}

#[allow(non_snake_case)]
impl IDWriteTextRenderer_Impl for TextRenderer_Impl {
    fn DrawGlyphRun(
        &self,
        clientdrawingcontext: *const ::core::ffi::c_void,
        baselineoriginx: f32,
        _baselineoriginy: f32,
        _measuringmode: DWRITE_MEASURING_MODE,
        glyphrun: *const DWRITE_GLYPH_RUN,
        glyphrundescription: *const DWRITE_GLYPH_RUN_DESCRIPTION,
        _clientdrawingeffect: windows::core::Ref<windows::core::IUnknown>,
    ) -> windows::core::Result<()> {
        let glyphrun = unsafe { &*glyphrun };
        let glyph_count = glyphrun.glyphCount as usize;
        let desc = unsafe { &*glyphrundescription };
        let text = match glyph_count {
            0 => Some(unsafe {
                slice_from_nullable(
                    desc.string.as_ptr(),
                    desc.stringLength as usize,
                    "DirectWrite returned a null run string",
                )?
            }),
            _ => None,
        };
        let context = unsafe { &mut *(clientdrawingcontext.cast::<RendererContext>().cast_mut()) };
        let Some(font_face) = glyphrun.fontFace.as_ref() else {
            return Ok(());
        };
        // This `cast()` action here should never fail since we are running on Win10+, and
        // `IDWriteFontFace3` requires Win10
        let Ok(font_face) = &font_face.cast::<IDWriteFontFace3>() else {
            return Err(Error::new(
                DWRITE_E_UNSUPPORTEDOPERATION,
                "Failed to cast font face",
            ));
        };

        let font_face_key = font_face.cast::<IUnknown>().unwrap().as_raw().addr();
        let font_id = context
            .text_system
            .font_info_cache
            .get(&font_face_key)
            .copied()
            // in some circumstances, we might be getting served a FontFace that we did not create ourselves
            // so create a new font from it and cache it accordingly. The usual culprit here seems to be Segoe UI Symbol
            .map_or_else(
                || {
                    let font = font_face_to_font(font_face, &self.locale)
                        .ok_or_else(|| Error::new(DWRITE_E_NOFONT, "Failed to create font"))?;
                    let font_id = match context.text_system.font_to_font_id.get(&font) {
                        Some(&font_id) => font_id,
                        None => context
                            .text_system
                            .select_and_cache_font(context.components, &font)
                            .ok_or_else(|| Error::new(DWRITE_E_NOFONT, "Failed to create font"))?,
                    };
                    context
                        .text_system
                        .font_info_cache
                        .insert(font_face_key, font_id);
                    windows::core::Result::Ok(font_id)
                },
                Ok,
            )?;

        if let Some(text) = text {
            // Tabs have layout advances but no glyph advances. Keep invisible
            // glyphs so LineLayout can map their byte indices to caret positions.
            let mut glyphs = ShapedGlyphs::default();
            let mut run_left = f32::INFINITY;
            for (offset, &character) in text.iter().enumerate() {
                if character != u16::from(b'\t') {
                    continue;
                }
                let position = desc.textPosition + offset as u32;
                let mut x = 0.0;
                let mut y = 0.0;
                let mut metrics = DWRITE_HIT_TEST_METRICS::default();
                let mut space = 0;
                unsafe {
                    context.layout.HitTestTextPosition(
                        position,
                        false,
                        &mut x,
                        &mut y,
                        &mut metrics,
                    )?;
                    font_face.GetGlyphIndices(&u32::from(b' '), 1, &mut space)?;
                }
                glyphs.push(ShapedGlyph {
                    id: GlyphId(u32::from(space)),
                    position: point(px(metrics.left), px(0.0)),
                    index: context
                        .text_system
                        .index_converter
                        .utf8_ix_for_utf16_ix(position as usize),
                    is_emoji: false,
                });
                context.width = context.width.max(metrics.left + metrics.width);
                run_left = run_left.min(metrics.left);
            }
            if !glyphs.is_empty() {
                context.push_run(run_left, ShapedRun { font_id, glyphs });
            }
        } else {
            let face_info = &context.text_system.fonts[font_id.0].face_info;
            let glyph_ids = unsafe {
                slice_from_nullable(
                    glyphrun.glyphIndices,
                    glyph_count,
                    "DirectWrite returned a null glyph indices array",
                )?
            };
            let glyph_advances = unsafe {
                slice_from_nullable(
                    glyphrun.glyphAdvances,
                    glyph_count,
                    "DirectWrite returned a null glyph advances array",
                )?
            };
            let glyph_offsets = unsafe {
                slice_from_nullable(
                    glyphrun.glyphOffsets,
                    glyph_count,
                    "DirectWrite returned a null glyph offsets array",
                )?
            };
            let cluster_map = unsafe {
                slice_from_nullable(
                    desc.clusterMap,
                    desc.stringLength as usize,
                    "DirectWrite returned a null cluster map",
                )?
            };

            let glyph_utf16_starts = glyph_utf16_start_indices(
                cluster_map,
                glyph_count,
                &mut context.text_system.glyph_utf16_starts_scratch,
            );
            // At odd bidi levels the glyphs extend leftwards from the baseline origin.
            let is_rtl = glyphrun.bidiLevel % 2 == 1;
            let mut advance = 0.0;
            let glyphs = glyph_ids.iter().enumerate().map(|(glyph_idx, glyph_id)| {
                let id = GlyphId(*glyph_id as u32);
                let is_emoji = face_info.is_color_glyph(id);
                let glyph_advance = glyph_advances[glyph_idx];
                let offset = glyph_offsets[glyph_idx];
                let x = if is_rtl {
                    baselineoriginx - advance - glyph_advance - offset.advanceOffset
                } else {
                    baselineoriginx + advance + offset.advanceOffset
                };
                let utf16_idx = desc.textPosition as usize + glyph_utf16_starts[glyph_idx];
                advance += glyph_advance;
                ShapedGlyph {
                    id,
                    position: point(px(x), px(-offset.ascenderOffset)),
                    index: context
                        .text_system
                        .index_converter
                        .utf8_ix_for_utf16_ix(utf16_idx),
                    is_emoji,
                }
            });
            let glyphs = if is_rtl {
                let mut glyphs: Vec<_> = glyphs.collect();
                glyphs.sort_by(|a, b| {
                    a.position
                        .x
                        .partial_cmp(&b.position.x)
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                ShapedGlyphs::from_vec(glyphs)
            } else {
                glyphs.collect()
            };
            let (left, right) = if is_rtl {
                (baselineoriginx - advance, baselineoriginx)
            } else {
                (baselineoriginx, baselineoriginx + advance)
            };
            context.width = context.width.max(right);
            context.push_run(left, ShapedRun { font_id, glyphs });
        }
        Ok(())
    }

    fn DrawUnderline(
        &self,
        _clientdrawingcontext: *const ::core::ffi::c_void,
        _baselineoriginx: f32,
        _baselineoriginy: f32,
        _underline: *const DWRITE_UNDERLINE,
        _clientdrawingeffect: windows::core::Ref<windows::core::IUnknown>,
    ) -> windows::core::Result<()> {
        Err(windows::core::Error::new(
            E_NOTIMPL,
            "DrawUnderline unimplemented",
        ))
    }

    fn DrawStrikethrough(
        &self,
        _clientdrawingcontext: *const ::core::ffi::c_void,
        _baselineoriginx: f32,
        _baselineoriginy: f32,
        _strikethrough: *const DWRITE_STRIKETHROUGH,
        _clientdrawingeffect: windows::core::Ref<windows::core::IUnknown>,
    ) -> windows::core::Result<()> {
        Err(windows::core::Error::new(
            E_NOTIMPL,
            "DrawStrikethrough unimplemented",
        ))
    }

    fn DrawInlineObject(
        &self,
        _clientdrawingcontext: *const ::core::ffi::c_void,
        _originx: f32,
        _originy: f32,
        _inlineobject: windows::core::Ref<IDWriteInlineObject>,
        _issideways: BOOL,
        _isrighttoleft: BOOL,
        _clientdrawingeffect: windows::core::Ref<windows::core::IUnknown>,
    ) -> windows::core::Result<()> {
        Err(windows::core::Error::new(
            E_NOTIMPL,
            "DrawInlineObject unimplemented",
        ))
    }
}

/// Interprets an optional DirectWrite array pointer as a slice, treating a
/// null pointer with a zero length as an empty slice. A null pointer with a
/// nonzero length fails with `null_error_message`.
///
/// # Safety
///
/// When `ptr` is non-null, the caller must guarantee that it points to a valid
/// array of at least `len` elements that outlives the returned slice.
unsafe fn slice_from_nullable<'a, T>(
    ptr: *const T,
    len: usize,
    null_error_message: &str,
) -> windows::core::Result<&'a [T]> {
    if ptr.is_null() {
        if len != 0 {
            return Err(Error::new(E_INVALIDARG, null_error_message));
        }
        Ok(&[])
    } else {
        Ok(unsafe { std::slice::from_raw_parts(ptr, len) })
    }
}

/// Maps UTF-16 offsets to UTF-8 byte offsets in any order, since right-to-left
/// glyph runs visit their clusters in descending text order.
#[derive(Default)]
struct StringIndexConverter {
    /// Empty for ASCII text, where UTF-16 and UTF-8 offsets are equal.
    utf16_to_utf8: Vec<usize>,
    len: usize,
}

impl StringIndexConverter {
    fn reset(&mut self, text: &str) {
        self.len = text.len();
        self.utf16_to_utf8.clear();
        if text.is_ascii() {
            return;
        }
        self.utf16_to_utf8.push(0);
        for (utf8_ix, c) in text.char_indices() {
            self.utf16_to_utf8
                .extend(std::iter::repeat_n(utf8_ix + c.len_utf8(), c.len_utf16()));
        }
    }

    fn utf8_ix_for_utf16_ix(&self, utf16_ix: usize) -> usize {
        if self.utf16_to_utf8.is_empty() {
            return utf16_ix.min(self.len);
        }
        self.utf16_to_utf8
            .get(utf16_ix)
            .copied()
            .unwrap_or(self.len)
    }
}

/// Returns the UTF-16 offset, relative to the run, of the cluster each glyph
/// belongs to. Unlike walking the cluster map forwards, this also handles
/// right-to-left runs, where cluster glyph indices descend.
fn glyph_utf16_start_indices<'a>(
    cluster_map: &[u16],
    glyph_count: usize,
    glyph_utf16_starts: &'a mut Vec<usize>,
) -> &'a [usize] {
    glyph_utf16_starts.clear();
    glyph_utf16_starts.resize(glyph_count, usize::MAX);
    for (utf16_ix, &glyph_ix) in cluster_map.iter().enumerate() {
        if let Some(start) = glyph_utf16_starts.get_mut(glyph_ix as usize) {
            *start = (*start).min(utf16_ix);
        }
    }

    // Glyphs that don't start a cluster belong to the preceding glyph's cluster.
    let mut previous = 0;
    for start in glyph_utf16_starts.iter_mut() {
        if *start == usize::MAX {
            *start = previous;
        } else {
            previous = *start;
        }
    }
    glyph_utf16_starts
}

fn font_style_to_dwrite(style: FontStyle) -> DWRITE_FONT_STYLE {
    match style {
        FontStyle::Normal => DWRITE_FONT_STYLE_NORMAL,
        FontStyle::Italic => DWRITE_FONT_STYLE_ITALIC,
        FontStyle::Oblique => DWRITE_FONT_STYLE_OBLIQUE,
    }
}

fn font_style_from_dwrite(value: DWRITE_FONT_STYLE) -> FontStyle {
    match value {
        DWRITE_FONT_STYLE_NORMAL => FontStyle::Normal,
        DWRITE_FONT_STYLE_ITALIC => FontStyle::Italic,
        DWRITE_FONT_STYLE_OBLIQUE => FontStyle::Oblique,
        _ => unreachable!(),
    }
}

fn font_weight_to_dwrite(weight: FontWeight) -> DWRITE_FONT_WEIGHT {
    DWRITE_FONT_WEIGHT(weight.0 as i32)
}

fn font_weight_from_dwrite(value: DWRITE_FONT_WEIGHT) -> FontWeight {
    FontWeight(value.0 as f32)
}

fn get_font_names_from_collection(
    collection: &IDWriteFontCollection1,
    locale: &HSTRING,
) -> Vec<String> {
    unsafe {
        let mut result = Vec::new();
        let family_count = collection.GetFontFamilyCount();
        for index in 0..family_count {
            let Some(font_family) = collection.GetFontFamily(index).log_err() else {
                continue;
            };
            let Some(localized_family_name) = font_family.GetFamilyNames().log_err() else {
                continue;
            };
            let Some(family_name) = get_name(localized_family_name, locale).log_err() else {
                continue;
            };
            result.push(family_name);
        }

        result
    }
}

/// Sorts `ranges` and merges the ones that overlap or touch.
fn merge_unicode_ranges(ranges: &mut Vec<DWRITE_UNICODE_RANGE>) {
    ranges.sort_unstable_by_key(|range| range.first);
    let mut merged: Vec<DWRITE_UNICODE_RANGE> = Vec::with_capacity(ranges.len());
    for range in ranges.drain(..) {
        match merged.last_mut() {
            Some(last) if range.first <= last.last.saturating_add(1) => {
                last.last = last.last.max(range.last);
            }
            _ => merged.push(range),
        }
    }
    *ranges = merged;
}

/// Returns the weight-stretch-style family name of the fonts in `fontset` whose
/// typographic family name is `typographic_family`.
///
/// `IDWriteFontSet::GetMatchingFonts` and text formats only match the
/// weight-stretch-style family name. A font with axes other than weight,
/// stretch and style, such as a variable font with a `MONO` axis, puts those
/// axes' instance names in that name ("Google Sans Code Monospace"), so its
/// typographic family name ("Google Sans Code") alone matches nothing.
fn wws_family_for_typographic_family(
    fontset: &IDWriteFontSet,
    typographic_family: &HSTRING,
) -> Option<HSTRING> {
    let property = DWRITE_FONT_PROPERTY {
        propertyId: DWRITE_FONT_PROPERTY_ID_TYPOGRAPHIC_FAMILY_NAME,
        propertyValue: PCWSTR(typographic_family.as_ptr()),
        localeName: PCWSTR::null(),
    };
    // SAFETY: `property` borrows `typographic_family`, which outlives the call.
    let fonts = unsafe { fontset.GetMatchingFonts2(&[property]).log_err()? };
    // SAFETY: `fonts` is a valid font set returned by DirectWrite.
    let families = unsafe {
        fonts
            .GetPropertyValues(DWRITE_FONT_PROPERTY_ID_WEIGHT_STRETCH_STYLE_FAMILY_NAME)
            .log_err()?
    };
    // SAFETY: `families` is a valid string list, and `name` has room for the
    // string and its null terminator.
    unsafe {
        if families.GetCount() == 0 {
            return None;
        }
        let len = families.GetStringLength(0).log_err()?;
        let mut name = vec![0u16; len as usize + 1];
        families.GetString(0, &mut name).log_err()?;
        Some(HSTRING::from_wide(&name[..len as usize]))
    }
}

/// The typographic family names of a collection's fonts, in the locale's
/// language where a font has it.
fn get_typographic_names_from_collection(
    collection: &IDWriteFontCollection1,
    locale: &HSTRING,
) -> impl Iterator<Item = String> {
    // SAFETY: `collection` is a valid font collection, and `locale` outlives
    // the call.
    let names = unsafe {
        gpui_util::maybe!({
            collection
                .GetFontSet()
                .log_err()?
                .GetPropertyValues2(DWRITE_FONT_PROPERTY_ID_TYPOGRAPHIC_FAMILY_NAME, locale)
                .log_err()
        })
    };
    names.into_iter().flat_map(|names| {
        // SAFETY: `names` is a valid string list.
        let count = unsafe { names.GetCount() };
        (0..count).filter_map(move |index| {
            // SAFETY: `index` is below the list's count, and `name` has room
            // for the string and its null terminator.
            unsafe {
                let length = names.GetStringLength(index).log_err()? as usize;
                let mut name = vec![0u16; length + 1];
                names.GetString(index, &mut name).log_err()?;
                Some(String::from_utf16_lossy(&name[..length]))
            }
        })
    })
}

fn font_face_to_font(font_face: &IDWriteFontFace3, locale: &HSTRING) -> Option<Font> {
    let localized_family_name = unsafe { font_face.GetFamilyNames().log_err() }?;
    let family_name = get_name(localized_family_name, locale).log_err()?;
    let weight = unsafe { font_face.GetWeight() };
    let style = unsafe { font_face.GetStyle() };
    Some(Font {
        family: family_name.into(),
        features: FontFeatures::default(),
        weight: font_weight_from_dwrite(weight),
        style: font_style_from_dwrite(style),
        fallbacks: None,
    })
}

/// A DirectWrite file reference is unique only within its loader.
#[derive(PartialEq, Eq)]
struct FontFileKey {
    loader: IDWriteFontFileLoader,
    reference: Vec<u8>,
}

impl Hash for FontFileKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        // COM identity is checked by equality, not by interface pointer address.
        let Self {
            loader: _,
            reference,
        } = self;
        reference.hash(state);
    }
}

impl FontFileKey {
    fn for_face(face: &IDWriteFontFace3) -> Option<Self> {
        let mut count = 0;
        // SAFETY: The out pointers are writable and the reference key is
        // copied while the file that owns the returned bytes is still live.
        unsafe {
            face.GetFiles(&mut count, None).ok()?;
            if count != 1 {
                return None;
            }
            let mut file = None;
            face.GetFiles(&mut count, Some(&mut file)).ok()?;
            let file = file?;
            let mut key = ptr::null_mut();
            let mut size = 0;
            file.GetReferenceKey(&mut key, &mut size).ok()?;
            if key.is_null() || size as usize > isize::MAX as usize {
                return None;
            }
            Some(Self {
                loader: file.GetLoader().ok()?,
                reference: slice::from_raw_parts(key.cast::<u8>(), size as usize).to_vec(),
            })
        }
    }

    fn read(&self) -> Option<Vec<u8>> {
        // SAFETY: The key was copied from this loader's file with a u32 length.
        let stream = unsafe {
            self.loader
                .CreateStreamFromKey(self.reference.as_ptr().cast(), self.reference.len() as u32)
        }
        .ok()?;
        // SAFETY: `stream` is a live font file stream.
        let size = unsafe { stream.GetFileSize().ok()? };
        if size == 0 || size > isize::MAX as u64 {
            return None;
        }
        let mut data = ptr::null_mut();
        let mut context = ptr::null_mut();
        // SAFETY: The requested fragment is within the file size and both out
        // pointers are writable.
        unsafe { stream.ReadFileFragment(&mut data, 0, size, &mut context) }.ok()?;
        // SAFETY: This context belongs to a successful read on this stream.
        let _fragment = defer(|| unsafe { stream.ReleaseFileFragment(context) });
        if data.is_null() {
            return None;
        }
        // SAFETY: DirectWrite owns this `size`-byte fragment until `_fragment` is
        // dropped. Copy it so returned data does not borrow DirectWrite memory.
        Some(unsafe { slice::from_raw_parts(data.cast::<u8>(), size as usize) }.to_vec())
    }
}

#[implement(IDWriteTextAnalysisSource)]
struct FallbackAnalysisSource {
    text: [u16; 2],
    len: u32,
    locale: HSTRING,
}

#[allow(non_snake_case)]
impl IDWriteTextAnalysisSource_Impl for FallbackAnalysisSource_Impl {
    fn GetTextAtPosition(
        &self,
        position: u32,
        text: *mut *mut u16,
        length: *mut u32,
    ) -> windows::core::Result<()> {
        let len = self.len.saturating_sub(position);
        let start = if len == 0 {
            ptr::null_mut()
        } else {
            self.text[position as usize..].as_ptr().cast_mut()
        };
        write_analysis_text(text, length, start, len)
    }

    fn GetTextBeforePosition(
        &self,
        position: u32,
        text: *mut *mut u16,
        length: *mut u32,
    ) -> windows::core::Result<()> {
        let (start, len) = if position == 0 || position > self.len {
            (ptr::null_mut(), 0)
        } else {
            (self.text.as_ptr().cast_mut(), position)
        };
        write_analysis_text(text, length, start, len)
    }

    fn GetParagraphReadingDirection(&self) -> DWRITE_READING_DIRECTION {
        DWRITE_READING_DIRECTION_LEFT_TO_RIGHT
    }

    fn GetLocaleName(
        &self,
        position: u32,
        length: *mut u32,
        locale: *mut *mut u16,
    ) -> windows::core::Result<()> {
        write_analysis_text(
            locale,
            length,
            self.locale.as_ptr().cast_mut(),
            self.len.saturating_sub(position),
        )
    }

    fn GetNumberSubstitution(
        &self,
        position: u32,
        length: *mut u32,
        substitution: OutRef<IDWriteNumberSubstitution>,
    ) -> windows::core::Result<()> {
        if length.is_null() {
            return Err(Error::from_hresult(E_POINTER));
        }
        // SAFETY: DirectWrite supplies writable storage for this out parameter.
        unsafe { length.write(self.len.saturating_sub(position)) };
        substitution.write(None)
    }
}

fn write_analysis_text(
    text: *mut *mut u16,
    length: *mut u32,
    start: *mut u16,
    len: u32,
) -> windows::core::Result<()> {
    if text.is_null() || length.is_null() {
        return Err(Error::from_hresult(E_POINTER));
    }
    // SAFETY: DirectWrite supplies writable storage for these out parameters.
    unsafe {
        text.write(start);
        length.write(len);
    }
    Ok(())
}

/// Features that apply unless a font's features turn them off.
///
/// A layout given an `IDWriteTypography` applies only the features it lists, besides the ones
/// DirectWrite always applies, so these are listed explicitly. They match the features CoreText
/// and HarfBuzz apply to every script; DirectWrite applies `curs`, `abvm` and `blwm` only to some
/// scripts on its own.
const DEFAULT_FEATURES: [FontFeatureTag; 7] = [
    FontFeatureTag::expect_valid(*b"liga"),
    FontFeatureTag::expect_valid(*b"clig"),
    FontFeatureTag::CALT,
    FontFeatureTag::expect_valid(*b"kern"),
    FontFeatureTag::expect_valid(*b"curs"),
    FontFeatureTag::expect_valid(*b"abvm"),
    FontFeatureTag::expect_valid(*b"blwm"),
];

// https://learn.microsoft.com/en-us/windows/win32/api/dwrite/ne-dwrite-dwrite_font_feature_tag
fn apply_font_features(
    direct_write_features: &IDWriteTypography,
    features: &FontFeatures,
) -> Result<()> {
    let tag_values = features.tag_value_list();
    let defaults = DEFAULT_FEATURES
        .into_iter()
        .filter(|default| !tag_values.iter().any(|(tag, _)| tag == default))
        .map(|default| (default, 1));
    for (tag, value) in tag_values.iter().copied().chain(defaults) {
        let feature = DWRITE_FONT_FEATURE {
            nameTag: DWRITE_FONT_FEATURE_TAG(u32::from_le_bytes(tag.to_bytes())),
            parameter: value,
        };
        // SAFETY: `feature` is a plain value DirectWrite copies.
        unsafe { direct_write_features.AddFontFeature(feature)? };
    }
    Ok(())
}

#[inline]
fn get_name(string: IDWriteLocalizedStrings, locale: &HSTRING) -> Result<String> {
    let mut locale_name_index = 0u32;
    let mut exists = BOOL(0);
    unsafe { string.FindLocaleName(locale, &mut locale_name_index, &mut exists as _)? };
    if !exists.as_bool() {
        unsafe {
            string.FindLocaleName(
                DEFAULT_LOCALE_NAME,
                &mut locale_name_index as _,
                &mut exists as _,
            )?
        };
        if !exists.as_bool() {
            // Some fonts are named only in the language they were made for, such as a Chinese
            // font with just a Traditional Chinese name. Take the first name they have.
            // SAFETY: `string` is a valid `IDWriteLocalizedStrings` owned by this function.
            let count = unsafe { string.GetCount() };
            anyhow::ensure!(count > 0, "No localised string for {locale}");
            locale_name_index = 0;
        }
    }

    let name_length = unsafe { string.GetStringLength(locale_name_index) }? as usize;
    let mut name_vec = vec![0u16; name_length + 1];
    unsafe {
        string.GetString(locale_name_index, &mut name_vec)?;
    }

    Ok(String::from_utf16_lossy(&name_vec[..name_length]))
}

fn get_system_subpixel_rendering() -> bool {
    let mut value = c_uint::default();
    let result = unsafe {
        SystemParametersInfoW(
            SPI_GETFONTSMOOTHINGTYPE,
            0,
            Some((&mut value) as *mut c_uint as *mut c_void),
            SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS::default(),
        )
    };
    if result.log_err().is_some() {
        value == FE_FONTSMOOTHINGCLEARTYPE
    } else {
        true
    }
}

fn get_system_ui_font_name() -> SharedString {
    unsafe {
        let mut info: LOGFONTW = std::mem::zeroed();
        let font_family = if SystemParametersInfoW(
            SPI_GETICONTITLELOGFONT,
            std::mem::size_of::<LOGFONTW>() as u32,
            Some(&mut info as *mut _ as _),
            SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS(0),
        )
        .log_err()
        .is_none()
        {
            // https://learn.microsoft.com/en-us/windows/win32/uxguide/vis-fonts
            // Segoe UI is the Windows font intended for user interface text strings.
            "Segoe UI".into()
        } else {
            let font_name = String::from_utf16_lossy(&info.lfFaceName);
            font_name.trim_matches(char::from(0)).to_owned().into()
        };
        log::info!("Use {} as UI font.", font_family);
        font_family
    }
}

/// The glyphs DirectWrite draws in color: `color_layers` asks it only for `COLR` version 0
/// layers.
const COLOR_GLYPH_SUPPORT: ColorGlyphSupport = ColorGlyphSupport {
    colr: ColrSupport::Layers,
    bitmaps: ColorBitmapSupport::NotDrawn,
};

fn font_face_info(font_face: &IDWriteFontFace3) -> FontFaceInfo {
    FontFaceInfo::from_tables(|tag| font_table(font_face, tag), COLOR_GLYPH_SUPPORT)
}

/// A copy of the font table with the given tag, if the face has it.
fn font_table(font_face: &IDWriteFontFace3, tag: [u8; 4]) -> Option<Vec<u8>> {
    let mut data = std::ptr::null_mut();
    let mut size = 0;
    let mut table_context = std::ptr::null_mut();
    let mut exists = BOOL(0);
    // SAFETY: the out pointers are valid for the duration of the call.
    unsafe {
        font_face.TryGetFontTable(
            u32::from_le_bytes(tag),
            &mut data,
            &mut size,
            &mut table_context,
            &mut exists,
        )
    }
    .log_err()?;
    if !exists.as_bool() {
        return None;
    }
    let table = if data.is_null() {
        Vec::new()
    } else {
        // SAFETY: DirectWrite keeps the `size` bytes at `data` alive until the table context is
        // released below.
        unsafe { std::slice::from_raw_parts(data.cast::<u8>(), size as usize) }.to_vec()
    };
    // SAFETY: `table_context` came from the `TryGetFontTable` call above and is released once.
    unsafe { font_face.ReleaseFontTable(table_context) };
    Some(table)
}

const DEFAULT_LOCALE_NAME: PCWSTR = windows::core::w!("en-US");

fn glyphless_layout(text: &str, font_size: Pixels) -> LineLayout {
    LineLayout {
        font_size,
        len: text.len(),
        ..Default::default()
    }
}

fn is_line_separator(character: char) -> bool {
    matches!(
        character,
        '\r' | '\u{b}' | '\u{c}' | '\u{85}' | '\u{2028}' | '\u{2029}'
    )
}

#[cfg(test)]
mod tests {
    use super::{
        DirectWriteTextSystem, get_font_names_from_collection,
        get_typographic_names_from_collection,
    };
    use std::{borrow::Cow, sync::Arc};

    use crate::direct_write::{StringIndexConverter, glyph_utf16_start_indices};
    use anyhow::{Context, Result};
    use gpui::{
        Font, FontFallbacks, FontRun, FontWeight, GlyphId, PlatformTextSystem, RenderGlyphParams,
        px,
    };
    use windows::Win32::Graphics::DirectWrite::{
        DWRITE_FONT_STRETCH_NORMAL, DWRITE_TEXT_METRICS, DWRITE_UNICODE_RANGE,
    };

    #[test]
    fn unshaped_lines_preserve_cursor_boundaries() -> Result<()> {
        let system = Arc::new(DirectWriteTextSystem::new()?);
        let window = gpui::WindowTextSystem::new(Arc::new(gpui::TextSystem::new(system)));
        let text = "éabc";
        let runs = [gpui::TextRun {
            len: text.len(),
            font: gpui::font("Segoe UI"),
            ..Default::default()
        }];
        // A zero font size makes DirectWrite reject the text format.
        for (size, runs) in [(px(0.), &runs[..]), (px(14.), &[][..])] {
            let line = window.shape_line(text.into(), size, runs, None);
            assert!(line.runs.is_empty());
            let mut cursor = line.cursor();
            assert_eq!(cursor.take_until(2).text.as_ref(), "é");
            assert_eq!(cursor.take_until(text.len()).text.as_ref(), "abc");
            assert_eq!(line.x_for_index(2), px(0.));
            assert_eq!(line.closest_index_for_x(px(1.)), text.len());
        }
        Ok(())
    }

    #[test]
    fn italic_fallback_glyphs_belong_to_the_font_of_their_run() -> Result<()> {
        let system = DirectWriteTextSystem::new()?;
        system.add_fonts(vec![
            Cow::Borrowed(include_bytes!(
                "../../../assets/fonts/lilex/Lilex-Regular.ttf"
            )),
            Cow::Borrowed(include_bytes!(
                "../../../assets/fonts/lilex/Lilex-Italic.ttf"
            )),
        ])?;
        let font_id = system.font_id(&Font {
            family: "Consolas".into(),
            style: gpui::FontStyle::Italic,
            fallbacks: Some(FontFallbacks::from_fonts(vec!["Lilex".into()])),
            ..Default::default()
        })?;
        // Powerline symbols, which Consolas doesn't have. Lilex's regular and italic files have
        // them at different glyph ids.
        let text = "\u{e0b0}\u{e0b2}";
        let layout = system.layout_line(
            text,
            px(16.),
            &[FontRun {
                len: text.len(),
                font_id,
            }],
        );
        let mut compared = 0;
        for run in &layout.runs {
            assert_ne!(run.font_id, font_id);
            for glyph in &run.glyphs {
                let character = text[glyph.index..].chars().next().context("no character")?;
                assert_eq!(
                    system.glyph_for_char(run.font_id, character),
                    Some(glyph.id),
                    "the run's font has another glyph for {character:?}"
                );
                compared += 1;
            }
        }
        assert_eq!(compared, 2);
        Ok(())
    }

    #[test]
    fn font_data_owns_custom_font_stream_bytes() -> Result<()> {
        let system = DirectWriteTextSystem::new()?;
        let font = include_bytes!("../../../assets/fonts/lilex/Lilex-Regular.ttf");
        system.add_fonts(vec![Cow::Owned(font.to_vec())])?;
        let id = system.font_id(&gpui::font("Lilex"))?;
        let data = system.font_data(id).context("missing custom font data")?;
        let cached = system.font_data(id).context("missing cached font data")?;
        assert!(Arc::ptr_eq(&data.data, &cached.data));
        drop(system);

        assert_eq!(data.index, 0);
        assert!(data.data.as_ref().as_ref() == font);
        Ok(())
    }

    #[test]
    fn font_data_preserves_collection_face_index() -> Result<()> {
        let collection = test_font_collection([
            include_bytes!("../../gpui/test_fonts/GpuiTestFeatures.ttf"),
            include_bytes!("../../gpui/test_fonts/GpuiTestWithoutM.ttf"),
        ]);
        let system = DirectWriteTextSystem::new()?;
        system.add_fonts(vec![Cow::Owned(collection.clone())])?;
        let load = |family| {
            let id = system.font_id(&gpui::font(family))?;
            system
                .font_data(id)
                .with_context(|| format!("missing {family} data"))
        };
        let first = load("GpuiTestFeatures")?;
        let second = load("GpuiTestWithoutM")?;
        assert_eq!((first.index, second.index), (0, 1));
        assert!(first.data.as_ref().as_ref() == collection);
        assert!(Arc::ptr_eq(&first.data, &second.data));
        Ok(())
    }

    fn test_font_collection(fonts: [&[u8]; 2]) -> Vec<u8> {
        let mut collection = b"ttcf".to_vec();
        collection.extend_from_slice(&0x0001_0000u32.to_be_bytes());
        collection.extend_from_slice(&(fonts.len() as u32).to_be_bytes());
        let directory_start = collection.len();
        collection.resize(directory_start + 4 * fonts.len(), 0);
        for (index, font) in fonts.into_iter().enumerate() {
            collection.resize(collection.len().next_multiple_of(4), 0);
            let start = collection.len();
            let offset = u32::try_from(start).unwrap();
            let entry = directory_start + 4 * index;
            collection[entry..entry + 4].copy_from_slice(&offset.to_be_bytes());
            collection.extend_from_slice(font);
            // TTC table offsets are relative to the collection, not the face.
            let table_count = usize::from(u16::from_be_bytes(font[4..6].try_into().unwrap()));
            let tables = &mut collection[start + 12..start + 12 + table_count * 16];
            for record in tables.chunks_exact_mut(16) {
                let table_offset = u32::from_be_bytes(record[8..12].try_into().unwrap());
                record[8..12].copy_from_slice(&(offset + table_offset).to_be_bytes());
            }
        }
        collection
    }

    #[test]
    fn fallback_font_uses_configured_font_and_respects_exclusions() -> Result<()> {
        let system = DirectWriteTextSystem::new()?;
        let font = include_bytes!("../../../assets/fonts/lilex/Lilex-Regular.ttf");
        system.add_fonts(vec![Cow::Borrowed(font)])?;
        let base = system.font_id(&Font {
            family: "Consolas".into(),
            fallbacks: Some(FontFallbacks::from_fonts(vec!["Lilex".into()])),
            ..Default::default()
        })?;
        let character = '\u{e0b0}';
        assert_eq!(system.glyph_for_char(base, character), Some(GlyphId(0)));
        let fallback = system
            .fallback_font(base, character, &[])
            .context("missing configured fallback")?;
        let data = system
            .font_data(fallback)
            .context("missing fallback data")?;
        assert!(data.data.as_ref().as_ref() == font);
        assert_eq!(system.fallback_font(base, character, &[]), Some(fallback));
        assert_ne!(
            system.fallback_font(base, character, &[fallback]),
            Some(fallback)
        );
        Ok(())
    }

    #[test]
    fn fallback_font_maps_supplementary_character() -> Result<()> {
        let system = DirectWriteTextSystem::new()?;
        let base = system.font_id(&gpui::font("Consolas"))?;
        let character = '\u{1f600}';
        let fallback = system
            .fallback_font(base, character, &[])
            .context("missing system emoji fallback")?;
        assert_ne!(fallback, base);
        assert!(
            system
                .glyph_for_char(fallback, character)
                .is_some_and(|glyph| glyph != GlyphId(0))
        );
        assert_eq!(system.fallback_font(base, character, &[fallback]), None);
        Ok(())
    }

    #[test]
    fn tab_intervals_are_cached_by_font_and_size() -> Result<()> {
        let fonts = DirectWriteTextSystem::new()?;
        let mut entry_count = 0;
        for family in ["Consolas", "Segoe UI"] {
            let font_id = fonts.font_id(&Font {
                family: family.into(),
                ..Default::default()
            })?;
            for font_size in [px(12.0), px(24.0)] {
                fonts.layout_line("abc", font_size, &[FontRun { font_id, len: 3 }]);
                entry_count += 1;
                let interval = {
                    let state = fonts.state.read();
                    assert_eq!(state.tab_intervals.len(), entry_count);
                    state.tab_intervals.get(&(font_id, font_size)).copied()
                };
                assert!(interval.is_some());
                for text in ["def", "\t", "a\tb"] {
                    let layout = fonts.layout_line(
                        text,
                        font_size,
                        &[FontRun {
                            font_id,
                            len: text.len(),
                        }],
                    );
                    let state = fonts.state.read();
                    assert_eq!(state.tab_intervals.len(), entry_count);
                    assert_eq!(
                        state.tab_intervals.get(&(font_id, font_size)).copied(),
                        interval
                    );
                    if text == "\t" {
                        assert_eq!(Some(layout.width), interval);
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn test_merge_unicode_ranges() {
        let range = |first, last| DWRITE_UNICODE_RANGE { first, last };
        let mut ranges = vec![
            range(0x80, 0xff),
            range(0x20, 0x7e),
            range(0x7f, 0x7f),
            range(0x100, 0x120),
            range(0x200, 0x210),
            range(0x205, 0x208),
        ];
        super::merge_unicode_ranges(&mut ranges);
        let ranges: Vec<_> = ranges.iter().map(|r| (r.first, r.last)).collect();
        assert_eq!(ranges, [(0x20, 0x120), (0x200, 0x210)]);
    }

    #[test]
    fn families_are_found_by_typographic_name() -> Result<()> {
        let fonts = DirectWriteTextSystem::new()?;
        // Typographic names no weight-stretch-style family has, such as
        // Windows 11's Segoe UI Variable, whose optical size axis splits it
        // into "Segoe UI Variable Text" and others.
        let typographic_only: Vec<String> = {
            let state = fonts.state.read();
            let locale = &fonts.components.locale;
            let wws_names = get_font_names_from_collection(&state.system_font_collection, locale);
            get_typographic_names_from_collection(&state.system_font_collection, locale)
                .filter(|name| !wws_names.contains(name))
                .collect()
        };
        let all_font_names = fonts.all_font_names();
        for family in typographic_only {
            assert!(all_font_names.contains(&family), "{family} is not listed");
            for weight in [FontWeight::NORMAL, FontWeight::BOLD] {
                fonts.font_id(&Font {
                    family: family.clone().into(),
                    weight,
                    ..Default::default()
                })?;
            }
        }
        Ok(())
    }

    #[test]
    fn test_cluster_map() {
        let mut scratch = Vec::new();
        assert_eq!(glyph_utf16_start_indices(&[0], 1, &mut scratch), [0]);
        assert_eq!(
            glyph_utf16_start_indices(&[0, 1, 2], 3, &mut scratch),
            [0, 1, 2]
        );
        // 👨‍👩‍👧‍👦👩‍💻
        let cluster_map = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 4];
        assert_eq!(
            glyph_utf16_start_indices(&cluster_map, 5, &mut scratch),
            [0, 0, 0, 0, 11]
        );
        // 👩‍💻
        let allocation = scratch.as_ptr();
        assert_eq!(
            glyph_utf16_start_indices(&[0, 0, 0, 0, 0], 1, &mut scratch),
            [0]
        );
        assert_eq!(scratch.as_ptr(), allocation);
    }

    #[test]
    fn splitting_an_rtl_run_preserves_visual_order() -> Result<()> {
        let system = DirectWriteTextSystem::new()?;
        let font_id = system.font_id(&Font {
            family: "Segoe UI".into(),
            ..Default::default()
        })?;
        let text = "aאבb";
        for lengths in [&[text.len()][..], &["aא".len(), "בb".len()]] {
            let runs: Vec<_> = lengths
                .iter()
                .map(|&len| FontRun { len, font_id })
                .collect();
            let layout = system.layout_line(text, px(16.), &runs);
            let glyphs: Vec<_> = layout.runs.iter().flat_map(|run| &run.glyphs).collect();
            assert_eq!(
                glyphs.iter().map(|glyph| glyph.index).collect::<Vec<_>>(),
                [0, 3, 1, 5],
                "font run lengths: {lengths:?}"
            );
            let x = (glyphs[2].position.x + glyphs[3].position.x) * 0.5;
            assert_eq!(layout.index_for_x(x), Some(1));
        }
        Ok(())
    }

    #[test]
    fn current_arabic_combining_mark_offset() -> Result<()> {
        let system = DirectWriteTextSystem::new()?;
        let font_id = system.font_id(&Font {
            family: "Times New Roman".into(),
            ..Default::default()
        })?;
        let shape = |text: &str| {
            system.layout_line(
                text,
                px(16.),
                &[FontRun {
                    font_id,
                    len: text.len(),
                }],
            )
        };
        let base = shape("\u{0621}");
        let base_id = base
            .runs
            .iter()
            .flat_map(|run| &run.glyphs)
            .next()
            .ok_or_else(|| anyhow::anyhow!("missing hamza glyph"))?
            .id;
        let cluster = shape("\u{0621}\u{0654}");
        let mut glyphs = cluster.runs.iter().flat_map(|run| &run.glyphs);
        let (Some(first), Some(second), None) = (glyphs.next(), glyphs.next(), glyphs.next())
        else {
            anyhow::bail!("expected a base glyph and a combining mark");
        };
        let (base, mark) = if first.id == base_id {
            (first, second)
        } else {
            (second, first)
        };
        assert_eq!(base.id, base_id);
        assert_ne!(mark.id, base_id);
        let offset = mark.position.x - base.position.x;
        // This records the current, incorrect placement. Once fixed, expect
        // 1.0625 DIPs, the offset DirectWrite's ComputeGlyphOrigins reports.
        assert!(
            (offset - px(4.375)).abs() < px(0.1),
            "mark offset: {offset:?}"
        );
        Ok(())
    }

    #[test]
    fn rtl_runs_are_laid_out_in_visual_order() -> Result<()> {
        let platform_text_system = DirectWriteTextSystem::new()?;
        let font_id = platform_text_system.font_id(&Font {
            family: "Segoe UI".into(),
            ..Default::default()
        })?;
        let font_size = px(16.0);
        let tab_interval = platform_text_system
            .layout_line("    ", font_size, &[FontRun { font_id, len: 4 }])
            .width;
        // Each case lists the logical character positions in left-to-right visual
        // order. A line's base direction is that of its first strong character.
        for (text, visual_char_order) in [
            ("abc", vec![0, 1, 2]),
            ("שלום", vec![3, 2, 1, 0]),
            ("ab שלום cd", vec![0, 1, 2, 6, 5, 4, 3, 7, 8, 9]),
            ("سمك abc", vec![4, 5, 6, 3, 2, 1, 0]),
            ("aאבb", vec![0, 2, 1, 3]),
            ("a\tאב\tb", vec![0, 1, 3, 2, 4, 5]),
        ] {
            let layout = platform_text_system.layout_line(
                text,
                font_size,
                &[FontRun {
                    len: text.len(),
                    font_id,
                }],
            );
            let glyphs = layout.runs.iter().flat_map(|run| &run.glyphs);
            let positions = glyphs.clone().map(|glyph| glyph.position.x);
            assert!(
                positions.clone().is_sorted(),
                "{text:?}: glyph x positions are not ascending: {:?}",
                positions.collect::<Vec<_>>()
            );

            let char_starts = text.char_indices().map(|(ix, _)| ix).collect::<Vec<_>>();
            let mut visual_indices = glyphs
                .map(|glyph| char_starts.binary_search(&glyph.index).unwrap())
                .collect::<Vec<_>>();
            visual_indices.dedup();
            assert_eq!(visual_indices, visual_char_order, "{text:?}");

            let mut native_metrics = DWRITE_TEXT_METRICS::default();
            unsafe {
                let state = platform_text_system.state.read();
                let font = &state.fonts[font_id.0];
                let format = platform_text_system.components.factory.CreateTextFormat(
                    &font.font_family_h,
                    &font.font_collection,
                    font.font_face.GetWeight(),
                    font.font_face.GetStyle(),
                    DWRITE_FONT_STRETCH_NORMAL,
                    font_size.as_f32(),
                    &platform_text_system.components.locale,
                )?;
                format.SetIncrementalTabStop(tab_interval.as_f32())?;
                platform_text_system
                    .components
                    .factory
                    .CreateTextLayout(
                        &text.encode_utf16().collect::<Vec<_>>(),
                        &format,
                        f32::INFINITY,
                        f32::INFINITY,
                    )?
                    .GetMetrics(&mut native_metrics)?;
            }
            assert!(
                (layout.width - px(native_metrics.widthIncludingTrailingWhitespace)).abs()
                    < px(0.001),
                "{text:?}: width {:?} != native {}",
                layout.width,
                native_metrics.widthIncludingTrailingWhitespace
            );
        }
        Ok(())
    }

    #[test]
    fn test_cluster_map_handles_rtl_clusters() {
        let mut scratch = Vec::new();
        assert_eq!(
            glyph_utf16_start_indices(&[4, 3, 2, 1, 0], 5, &mut scratch),
            [4, 3, 2, 1, 0]
        );
        assert_eq!(
            glyph_utf16_start_indices(&[2, 2, 0], 3, &mut scratch),
            [2, 2, 0]
        );
    }

    #[test]
    fn test_string_index_converter_handles_descending_utf16_indices() {
        let text = "a😀ب";
        let mut converter = StringIndexConverter::default();
        converter.reset(text);
        assert_eq!(converter.utf8_ix_for_utf16_ix(4), text.len());
        assert_eq!(converter.utf8_ix_for_utf16_ix(3), "a😀".len());
        assert_eq!(converter.utf8_ix_for_utf16_ix(2), "a😀".len());
        assert_eq!(converter.utf8_ix_for_utf16_ix(1), "a".len());
        assert_eq!(converter.utf8_ix_for_utf16_ix(99), text.len());

        let capacity = converter.utf16_to_utf8.capacity();
        converter.reset("abc");
        assert_eq!(converter.utf8_ix_for_utf16_ix(2), 2);
        assert_eq!(converter.utf8_ix_for_utf16_ix(1), 1);
        assert_eq!(converter.utf8_ix_for_utf16_ix(99), 3);
        converter.reset("é");
        assert_eq!(converter.utf8_ix_for_utf16_ix(1), 2);
        assert_eq!(converter.utf16_to_utf8.capacity(), capacity);
    }

    #[test]
    fn a_font_missing_from_a_stale_collection_is_found_after_a_rebuild() -> Result<()> {
        let text_system = DirectWriteTextSystem::new()?;
        // Startup takes the collection without checking for updates, so it
        // may lack fonts installed since; an empty collection stands in for
        // that.
        let empty_collection = unsafe {
            let empty_font_set = text_system.components.builder.CreateFontSet()?;
            text_system
                .components
                .factory
                .CreateFontCollectionFromFontSet(&empty_font_set)?
        };
        text_system.state.write().system_font_collection = empty_collection;
        let has_segoe_ui = |text_system: &DirectWriteTextSystem| {
            text_system
                .all_font_names()
                .iter()
                .any(|name| name == "Segoe UI")
        };
        assert!(!has_segoe_ui(&text_system));

        text_system.font_id(&Font {
            family: "Segoe UI".into(),
            ..Default::default()
        })?;
        assert!(has_segoe_ui(&text_system));
        Ok(())
    }
}

/// Reproduction harness for individual glyphs vanishing mid-word while their advance is
/// preserved (fincode `docs/text-flicker-root-cause-and-plan.md`, root cause 7).
///
/// `Window::paint_glyph` skips a glyph entirely, with no log and no error, when
/// `glyph_raster_bounds` comes back empty — it is the only place in the pipeline where a
/// single glyph disappears on its own, and the result is cached for the process lifetime in
/// `TextSystem::raster_bounds` keyed partly on the subpixel variant. So an empty read here
/// is not a transient artifact: it removes that character at that fractional position for as
/// long as the app runs, which is why the same letter renders in one word and not the next.
///
/// These tests drive the real DirectWrite path on the running machine (its fonts, its
/// ClearType setting, its DPI), so they reproduce the defect where it actually happens
/// rather than against a mock.
#[cfg(test)]
mod glyph_pipeline_tests {
    // Deliberately not `use super::*`: that re-exports `gpui::test`, which shadows the
    // built-in `#[test]` attribute and blows the macro recursion limit.
    use crate::{DirectWriteTextSystem, DirectXAtlas, DirectXDevices};
    use gpui::{
        AtlasKey, AtlasTextureId, Bounds, DevicePixels, FontId, FontWeight, GlyphId, PlatformAtlas,
        PlatformTextSystem, Point, RenderGlyphParams, SUBPIXEL_VARIANTS_X, font, px,
    };
    use gpui_util::ResultExt as _;
    use std::borrow::Cow;

    /// Sizes fincode paints UI text at, including the fractional values rem scaling produces.
    const FONT_SIZES: &[f32] = &[
        10.0, 11.0, 12.0, 12.5, 13.0, 13.5, 14.0, 15.0, 16.0, 18.0, 20.0, 24.0, 32.0,
    ];

    /// Scale factors Windows reports for 100/125/150/175/200% displays.
    const SCALE_FACTORS: &[f32] = &[1.0, 1.25, 1.5, 1.75, 2.0];

    /// The string from the original report. The `g` in "Changes" and the `t` in "this" were
    /// observed missing while the same glyphs rendered correctly elsewhere in the same line.
    const REPORTED_TEXT: &str = "Changes in this project will appear here.";

    /// `theme::UI_FONT_FAMILY` and `theme::BERKELEY_MONO_VARIABLE_FONT_FAMILY` as fincode
    /// requests them, plus the concrete Windows UI face `.SystemUIFont` resolves to so the
    /// sweep still covers something real if a family is absent.
    const FAMILIES: &[&str] = &[".SystemUIFont", "Segoe UI", "Berkeley Mono Variable"];

    /// Below this device-pixel size a glyph legitimately rounds away to nothing, so the
    /// "typographic ink implies raster ink" invariant is only meaningful at or above it.
    /// Leading ratios to probe. fincode renders at 1.5 (theme.rs `line_height`), so that row
    /// is the one that says whether this defect could fire in the real app.
    const LINE_HEIGHT_SCALES: &[f32] = &[1.0, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2.0, 2.5, 3.0];

    const MIN_INK_DEVICE_PIXELS: f32 = 8.0;

    /// Failures are collected rather than asserted eagerly: the distribution across variants,
    /// sizes and fonts is what identifies the mechanism, and stopping at the first one hides it.
    const MAX_REPORTED_FAILURES: usize = 40;

    /// How many tiles the round-trip test pushes into the atlas. A 1024x1024 atlas texture
    /// holds roughly 1M px²; this many UI-sized glyphs overflows it, so the sweep exercises
    /// packing, a second atlas texture, and the batching split between them.
    const TILE_POPULATION: usize = 6000;

    /// Variable-font instance weights an app can ask for beyond the usual 400/700. fincode uses
    /// 250, 325, 350, 375 and 550 for UI and code text. A named instance is one thing to
    /// rasterize; an interpolated one at 375 is another, and only the latter is what ships.
    const WEIGHTS: &[f32] = &[250.0, 325.0, 375.0, 400.0, 550.0, 700.0];

    struct Sweep {
        devices: DirectXDevices,
        system: DirectWriteTextSystem,
        fonts: Vec<(String, FontId)>,
    }

    /// Registers every font file in `GPUI_SWEEP_FONT_DIR` and returns the family names they
    /// added.
    ///
    /// `FAMILIES` can only name faces installed system-wide. An app that ships its own fonts
    /// registers them from memory through `add_fonts`, which builds a DirectWrite *custom*
    /// font collection — a different lookup path from the system collection, holding faces that
    /// nearly all of the app's text is then drawn in. Sweeping only installed fonts therefore
    /// covers the faces the app does not use and misses the ones it does. fincode ships Inter
    /// Variable, Berkeley Mono Variable and Lilex this way, so pointing this at its
    /// `assets/fonts` covers what the app actually renders.
    fn register_extra_fonts(system: &DirectWriteTextSystem) -> Vec<String> {
        let Ok(directory) = std::env::var("GPUI_SWEEP_FONT_DIR") else {
            return Vec::new();
        };
        let Ok(entries) = std::fs::read_dir(&directory) else {
            eprintln!("GPUI_SWEEP_FONT_DIR={directory} could not be read");
            return Vec::new();
        };
        let before = system.all_font_names();
        let mut loaded = 0;
        for entry in entries.flatten() {
            let path = entry.path();
            // woff2 is a web wrapper DirectWrite will not take; only sniff real font files.
            if !matches!(
                path.extension().and_then(|e| e.to_str()),
                Some("ttf" | "otf" | "ttc")
            ) {
                continue;
            }
            let Ok(bytes) = std::fs::read(&path) else {
                continue;
            };
            if system.add_fonts(vec![Cow::Owned(bytes)]).log_err().is_some() {
                loaded += 1;
            }
        }
        let added: Vec<String> = system
            .all_font_names()
            .into_iter()
            .filter(|name| !before.contains(name))
            .collect();
        eprintln!("registered {loaded} font file(s) from {directory}, adding families: {added:?}");
        added
    }

    /// Returns `None` when no D3D11 adapter is available, so a headless machine skips the
    /// sweep instead of failing for a reason unrelated to glyph rendering.
    fn sweep() -> Option<Sweep> {
        let Some(devices) = DirectXDevices::new().log_err() else {
            eprintln!("SKIPPED: no D3D11 adapter available");
            return None;
        };
        let Some(system) = DirectWriteTextSystem::new().log_err() else {
            eprintln!("SKIPPED: could not create the DirectWrite text system");
            return None;
        };
        let mut families: Vec<String> = FAMILIES.iter().map(|f| (*f).to_owned()).collect();
        families.extend(register_extra_fonts(&system));

        let mut fonts: Vec<(String, FontId)> = Vec::new();
        for family in &families {
            for weight in WEIGHTS {
                let mut requested = font(family.as_str());
                requested.weight = FontWeight(*weight);
                let Some(font_id) = system.font_id(&requested).log_err() else {
                    continue;
                };
                // DirectWrite falls back rather than failing, so distinct family names -- and
                // weights a family has no instance for -- routinely resolve to the same face;
                // sweeping it twice only costs time.
                if fonts.iter().any(|(_, resolved)| *resolved == font_id) {
                    continue;
                }
                fonts.push((format!("{family}@{weight}"), font_id));
            }
        }
        if fonts.is_empty() {
            eprintln!("SKIPPED: none of {families:?} resolved to a font");
            return None;
        }
        eprintln!(
            "sweeping {} distinct font face(s): {:?}",
            fonts.len(),
            fonts.iter().map(|(family, _)| family.as_str()).collect::<Vec<_>>()
        );
        Some(Sweep {
            devices,
            system,
            fonts,
        })
    }

    fn glyph_params(
        font_id: FontId,
        glyph_id: GlyphId,
        font_size: f32,
        scale_factor: f32,
        subpixel_variant_x: u8,
        subpixel_rendering: bool,
    ) -> RenderGlyphParams {
        RenderGlyphParams {
            font_id,
            glyph_id,
            font_size: px(font_size),
            // SUBPIXEL_VARIANTS_Y is 1, so the vertical variant is always 0.
            subpixel_variant: Point {
                x: subpixel_variant_x,
                y: 0,
            },
            scale_factor,
            is_emoji: false,
            subpixel_rendering,
            dilation: 0,
        }
    }

    fn has_ink(bounds: Bounds<DevicePixels>) -> bool {
        bounds.size.width.0 > 0 && bounds.size.height.0 > 0
    }

    /// Every non-whitespace character the UI can paint, with the reported string first so a
    /// regression in exactly those glyphs is reported before the rest of ASCII.
    fn probe_chars() -> Vec<char> {
        let mut chars: Vec<char> = REPORTED_TEXT
            .chars()
            .chain((0x21u8..=0x7e).map(char::from))
            .filter(|ch| !ch.is_whitespace())
            .collect();
        let mut seen = Vec::new();
        chars.retain(|ch| {
            if seen.contains(ch) {
                false
            } else {
                seen.push(*ch);
                true
            }
        });
        chars
    }

    fn report(failures: &[String], what: &str) {
        assert!(
            failures.is_empty(),
            "{} glyph configuration(s) {what}.\n\
             Each entry is a character that is silently dropped by Window::paint_glyph and \
             cached as dropped for the process lifetime.\n{}{}",
            failures.len(),
            failures
                .iter()
                .take(MAX_REPORTED_FAILURES)
                .cloned()
                .collect::<Vec<_>>()
                .join("\n"),
            if failures.len() > MAX_REPORTED_FAILURES {
                format!(
                    "\n… and {} more",
                    failures.len() - MAX_REPORTED_FAILURES
                )
            } else {
                String::new()
            },
        );
    }

    /// The tight regression guard: the exact string that was reported, at the sizes and scale
    /// factors it was seen at. Fast enough to keep in the default test run.
    #[test]
    fn reported_regression_string_rasterizes_every_glyph() {
        let Some(Sweep { system, fonts, .. }) = sweep() else {
            return;
        };

        let mut failures = Vec::new();
        for (family, font_id) in &fonts {
            for ch in REPORTED_TEXT.chars().filter(|ch| !ch.is_whitespace()) {
                let Some(glyph_id) = system.glyph_for_char(*font_id, ch) else {
                    continue;
                };
                // Glyph 0 is .notdef: a face that lacks the character would otherwise
                // be probed on its fallback box and fail spuriously.
                if glyph_id.0 == 0 {
                    continue;
                }
                for &font_size in FONT_SIZES {
                    for &scale_factor in SCALE_FACTORS {
                        for subpixel_rendering in [true, false] {
                            for variant in 0..SUBPIXEL_VARIANTS_X {
                                let params = glyph_params(
                                    *font_id,
                                    glyph_id,
                                    font_size,
                                    scale_factor,
                                    variant,
                                    subpixel_rendering,
                                );
                                match system.glyph_raster_bounds(&params) {
                                    Ok(bounds) if has_ink(bounds) => {}
                                    Ok(_) => failures.push(format!(
                                        "  {ch:?} {family} {font_size}px @{scale_factor}x \
                                         variant {variant} subpixel={subpixel_rendering}: \
                                         empty raster bounds"
                                    )),
                                    Err(error) => failures.push(format!(
                                        "  {ch:?} {family} {font_size}px @{scale_factor}x \
                                         variant {variant} subpixel={subpixel_rendering}: \
                                         {error}"
                                    )),
                                }
                            }
                        }
                    }
                }
            }
        }

        report(&failures, "from the reported string produced no ink");
    }

    /// The diagnostic sweep. Checks two independent invariants across all of printable ASCII:
    ///
    /// 1. Ink must not depend on the subpixel variant. If a glyph rasterizes at one fractional
    ///    position it must rasterize at all four — this is the exact shape of the reported bug
    ///    (`t` present in "project", missing in "this") and needs no font-metric oracle.
    /// 2. A glyph whose design metrics carry ink must produce a non-empty raster. This catches
    ///    whole-(font, size) dropouts, which variant comparison alone cannot see because every
    ///    variant fails together.
    #[test]
    fn glyph_rasterization_never_silently_drops_ink() {
        let Some(Sweep { system, fonts, .. }) = sweep() else {
            return;
        };

        let chars = probe_chars();
        let mut variant_failures = Vec::new();
        let mut ink_failures = Vec::new();
        let mut checked = 0usize;
        let mut inked = 0usize;

        for (family, font_id) in &fonts {
            for ch in &chars {
                let Some(glyph_id) = system.glyph_for_char(*font_id, *ch) else {
                    continue;
                };
                // Glyph 0 is .notdef: a face that lacks the character would otherwise
                // be probed on its fallback box and fail spuriously.
                if glyph_id.0 == 0 {
                    continue;
                }
                // Design-unit ink box; zero for glyphs that legitimately paint nothing.
                let typographic_ink = system
                    .typographic_bounds(*font_id, glyph_id)
                    .map(|bounds| bounds.size.width > 0.0 && bounds.size.height > 0.0)
                    .unwrap_or(false);

                for &font_size in FONT_SIZES {
                    for &scale_factor in SCALE_FACTORS {
                        for subpixel_rendering in [true, false] {
                            let inked_variants: Vec<bool> = (0..SUBPIXEL_VARIANTS_X)
                                .map(|variant| {
                                    let params = glyph_params(
                                        *font_id,
                                        glyph_id,
                                        font_size,
                                        scale_factor,
                                        variant,
                                        subpixel_rendering,
                                    );
                                    system
                                        .glyph_raster_bounds(&params)
                                        .map(has_ink)
                                        .unwrap_or(false)
                                })
                                .collect();

                            checked += SUBPIXEL_VARIANTS_X as usize;
                            inked += inked_variants.iter().filter(|inked| **inked).count();

                            let context = format!(
                                "{ch:?} {family} {font_size}px @{scale_factor}x \
                                 subpixel={subpixel_rendering}"
                            );

                            if inked_variants.iter().any(|inked| *inked)
                                && !inked_variants.iter().all(|inked| *inked)
                            {
                                let missing: Vec<String> = inked_variants
                                    .iter()
                                    .enumerate()
                                    .filter(|(_, inked)| !**inked)
                                    .map(|(variant, _)| variant.to_string())
                                    .collect();
                                variant_failures.push(format!(
                                    "  {context}: ink at some variants but not {}",
                                    missing.join(", ")
                                ));
                            }

                            if typographic_ink
                                && font_size * scale_factor >= MIN_INK_DEVICE_PIXELS
                                && inked_variants.iter().all(|inked| !*inked)
                            {
                                ink_failures.push(format!(
                                    "  {context}: glyph has design ink but no variant rasterized"
                                ));
                            }
                        }
                    }
                }
            }
        }

        eprintln!(
            "sweep: {checked} glyph configurations checked, {inked} produced ink"
        );
        assert!(
            inked * 2 > checked,
            "only {inked}/{checked} configurations produced ink; the sweep is not exercising              real glyphs and its invariants would hold vacuously"
        );
        report(&variant_failures, "lost ink on some subpixel variants only");
        report(&ink_failures, "have design ink but rasterize to nothing");
    }

    /// `paint_line` pre-culls each glyph with a cheap box before rasterizing it, and the exact
    /// cull against the glyph's real quad happens later in `Scene::insert_primitive`. The cheap
    /// box therefore has to be a superset of the real one: if it is ever tighter, a glyph that
    /// would have been visible is discarded near a clip edge and the character goes missing
    /// from the middle of a word with its advance left behind.
    ///
    /// The box used to be the font's max bounding box anchored at `glyph_origin`, the pen
    /// position at the TOP of the line, while the glyph is painted down at the baseline. This
    /// reproduces that with real metrics: at generous line heights the ink sat below the box.
    #[test]
    fn line_pre_cull_box_contains_the_painted_glyph() {
        let Some(Sweep { system, fonts, .. }) = sweep() else {
            return;
        };
        let chars = probe_chars();
        let mut failures = Vec::new();
        let mut probed = 0usize;
        // How far the ink escapes the OLD box, per leading ratio. fincode renders at
        // `theme.line_height = 1.5`, so this is what says whether the defect could ever have
        // fired in the app rather than only in a synthetic case.
        // Which faces escape the CURRENT box, and by how much. Reported per (face, leading) so
        // a defect that only fires for one shipped font at one leading is visible rather than
        // buried in a flat failure list.
        let mut overflow_by_face: Vec<(String, f32, usize, f32)> = Vec::new();
        let mut old_box_overflow: Vec<(f32, usize, f32)> = LINE_HEIGHT_SCALES
            .iter()
            .map(|scale| (*scale, 0, 0.0))
            .collect();

        for (family, font_id) in &fonts {
            let metrics = system.font_metrics(*font_id);
            for &font_size in FONT_SIZES {
                let size = px(font_size);
                let ascent = metrics.ascent(size);
                let descent = metrics.descent(size);
                let font_box = metrics.bounding_box(size);

                for line_height_scale in LINE_HEIGHT_SCALES.iter().copied() {
                    let line_height = size * line_height_scale;
                    // Mirrors `paint_line`: the glyph is painted at the baseline, which sits
                    // `padding_top + ascent` below the pen position the cull box starts at.
                    let padding_top = (line_height - ascent - descent) / 2.;
                    let baseline_offset = padding_top + ascent;

                    // The conservative box `paint_line` now uses, relative to `glyph_origin`:
                    // the font's bounding box flipped onto the baseline (it is y-up in font
                    // space), unioned with the line row.
                    let ink_span_top =
                        baseline_offset - (font_box.origin.y + font_box.size.height);
                    let ink_span_bottom = baseline_offset - font_box.origin.y;
                    // Mirrors `paint_line`'s RASTER_SKIRT: the geometric box a font reports is
                    // not an upper bound on what it rasterizes.
                    let raster_skirt = px(2.0);
                    let cull_top = ink_span_top.min(px(0.)) - raster_skirt;
                    let cull_bottom = ink_span_bottom.max(line_height) + raster_skirt;

                    for ch in &chars {
                        let Some(glyph_id) = system.glyph_for_char(*font_id, *ch) else {
                            continue;
                        };
                        // Glyph 0 is .notdef: a face that lacks the character would otherwise
                        // be probed on its fallback box and fail spuriously.
                        if glyph_id.0 == 0 {
                            continue;
                        }
                        let params =
                            glyph_params(*font_id, glyph_id, font_size, 1.0, 0, true);
                        let Some(raster) = system.glyph_raster_bounds(&params).log_err() else {
                            continue;
                        };
                        if !has_ink(raster) {
                            continue;
                        }
                        probed += 1;

                        // Where the sprite actually lands, in the same space as the cull box.
                        let ink_top = baseline_offset + px(raster.origin.y.0 as f32);
                        let ink_bottom = ink_top + px(raster.size.height.0 as f32);

                        if ink_top < cull_top || ink_bottom > cull_bottom {
                            let escape = (cull_top - ink_top).max(ink_bottom - cull_bottom);
                            match overflow_by_face
                                .iter_mut()
                                .find(|(name, scale, ..)| name == family && *scale == line_height_scale)
                            {
                                Some(entry) => {
                                    entry.2 += 1;
                                    entry.3 = entry.3.max(escape.to_f64() as f32);
                                }
                                None => overflow_by_face.push((
                                    family.clone(),
                                    line_height_scale,
                                    1,
                                    escape.to_f64() as f32,
                                )),
                            }
                            failures.push(format!(
                                "  {ch:?} {family} {font_size}px line-height {line_height_scale}x: \
                                 ink spans {ink_top:?}..{ink_bottom:?} but the cull box is \
                                 {cull_top:?}..{cull_bottom:?}"
                            ));
                        }

                        // The box before the fix: the font's max box at the pen position.
                        let old_bottom = font_box.size.height;
                        if ink_bottom > old_bottom
                            && let Some(entry) = old_box_overflow
                                .iter_mut()
                                .find(|(scale, _, _)| *scale == line_height_scale)
                        {
                            entry.1 += 1;
                            entry.2 = entry.2.max((ink_bottom - old_bottom).to_f64() as f32);
                        }
                    }
                }
            }
        }

        overflow_by_face.sort_by(|a, b| b.3.total_cmp(&a.3));
        eprintln!("ink escaping the CURRENT pre-cull box, by (face, leading):");
        for (family, scale, count, worst) in &overflow_by_face {
            eprintln!("  {family} at {scale}x leading: {count} configs, worst {worst:.3}px");
        }

        eprintln!("how far ink escaped the OLD pre-cull box, by leading ratio:");
        for (scale, count, worst) in &old_box_overflow {
            eprintln!("  {scale}x leading: {count} glyph configs, worst overflow {worst:.2}px");
        }

        // Every raster call erroring would leave `failures` empty and pass
        // without ever checking the invariant.
        assert!(
            probed > 0,
            "no glyph could be rasterized, so the cull invariant was never checked"
        );
        report(
            &failures,
            "paint outside the pre-cull box, so they can be dropped while visible",
        );
    }

    /// Non-empty raster bounds do not mean the glyph actually rasterized.
    ///
    /// `rasterize_monochrome` allocates a PRE-ZEROED buffer and hands it to
    /// `CreateAlphaTexture`. If that call succeeds without writing anything, the result is an
    /// all-zero bitmap that looks exactly like a legitimate one. `Window::paint_glyph` only
    /// guards on the BOUNDS being non-empty, so a blank bitmap sails past it, gets a tile
    /// allocated, and is uploaded to the atlas -- where, because glyph tiles are never evicted,
    /// it stays for the life of the process.
    ///
    /// The symptom is a specific character invisible at a specific subpixel position while the
    /// same character renders fine elsewhere on the same line, since each instance's fractional
    /// x picks a different variant. Every other sweep in this file checks bounds, which cannot
    /// see this.
    #[test]
    fn rasterized_glyph_bytes_are_never_blank() {
        let Some(Sweep { system, fonts, .. }) = sweep() else {
            return;
        };

        let chars = probe_chars();
        let mut blank = Vec::new();
        let mut short = Vec::new();
        let mut checked = 0usize;

        for (family, font_id) in &fonts {
            for ch in &chars {
                let Some(glyph_id) = system.glyph_for_char(*font_id, *ch) else {
                    continue;
                };
                // Glyph 0 is .notdef: a face that lacks the character would otherwise
                // be probed on its fallback box and fail spuriously.
                if glyph_id.0 == 0 {
                    continue;
                }
                for &font_size in FONT_SIZES {
                    for &scale_factor in SCALE_FACTORS {
                        for subpixel_rendering in [true, false] {
                            for variant in 0..SUBPIXEL_VARIANTS_X {
                                let params = glyph_params(
                                    *font_id,
                                    glyph_id,
                                    font_size,
                                    scale_factor,
                                    variant,
                                    subpixel_rendering,
                                );
                                let Some(bounds) =
                                    system.glyph_raster_bounds(&params).log_err()
                                else {
                                    continue;
                                };
                                // An empty raster is the other sweep's business; here the
                                // question is only whether a NON-empty one carries ink.
                                if !has_ink(bounds) {
                                    continue;
                                }
                                let Some((size, bytes)) =
                                    system.rasterize_glyph(&params, bounds).log_err()
                                else {
                                    continue;
                                };
                                checked += 1;

                                let bytes_per_pixel = if subpixel_rendering { 4 } else { 1 };
                                let expected = size.width.0 as usize
                                    * size.height.0 as usize
                                    * bytes_per_pixel;
                                if bytes.len() < expected {
                                    short.push(format!(
                                        "  {ch:?} {family} {font_size}px scale {scale_factor}                                          variant {variant} subpixel={subpixel_rendering}:                                          {} bytes for a {}x{} tile needing {expected}",
                                        bytes.len(),
                                        size.width.0,
                                        size.height.0,
                                    ));
                                }
                                if bytes.iter().all(|byte| *byte == 0) {
                                    blank.push(format!(
                                        "  {ch:?} {family} {font_size}px scale {scale_factor}                                          variant {variant} subpixel={subpixel_rendering}:                                          {}x{} raster is entirely zero",
                                        size.width.0, size.height.0,
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }

        eprintln!("checked {checked} rasterized glyph bitmaps");
        assert!(
            checked > 1000,
            "only {checked} bitmaps rasterized; the sweep is not exercising real glyphs"
        );
        report(&short, "rasterized fewer bytes than their tile needs");
        report(&blank, "have non-empty bounds but rasterize to an all-zero bitmap");
    }

    /// Diagnostic: does DirectWrite ever recommend ALIASED on this machine?
    ///
    /// `create_glyph_run_analysis` remaps ALIASED to NATURAL_SYMMETRIC when the caller is about
    /// to request a ClearType 3x1 texture, because `GetAlphaTextureBounds` returns EMPTY for
    /// that combination and the glyph is then silently skipped. That remap is only worth
    /// carrying if ALIASED actually occurs. This reports what the platform returns rather than
    /// asserting, so it documents the answer without failing when the answer is "never".
    #[test]
    fn report_recommended_rendering_modes() {
        let Some(Sweep { system, fonts, .. }) = sweep() else {
            return;
        };
        let mut aliased = 0;
        let mut total = 0;
        for (family, font_id) in &fonts {
            for &font_size in FONT_SIZES {
                for &scale_factor in SCALE_FACTORS {
                    total += 1;
                    if system.recommends_aliased_rendering(*font_id, px(font_size), scale_factor) {
                        aliased += 1;
                        eprintln!("  ALIASED: {family} {font_size}px @{scale_factor}x");
                    }
                }
            }
        }
        eprintln!(
            "DirectWrite recommended ALIASED for {aliased}/{total} (font, size, scale)              combinations"
        );
    }

    /// The end-to-end check: rasterize a large population of glyphs, push them through a real
    /// `DirectXAtlas` on the GPU, then read every atlas texture back and assert each tile still
    /// holds exactly the bytes that were uploaded for it.
    ///
    /// This is the only test that can see the failure modes *downstream* of rasterization, all
    /// of which paint as a glyph missing with its advance intact: a tile allocated and cached
    /// but never uploaded (`DirectXAtlasTexture::upload` bails on a short slice and the tile
    /// stays in `tiles_by_key` regardless), a tile a later allocation overlapped and
    /// overwrote, or a row-pitch/origin mistake that lands the ink somewhere else.
    #[test]
    fn glyph_tiles_survive_the_round_trip_through_the_atlas() {
        let Some(Sweep {
            devices,
            system,
            fonts,
        }) = sweep()
        else {
            return;
        };
        let atlas = DirectXAtlas::new(&devices.device, &devices.device_context);
        let chars = probe_chars();

        struct Inserted {
            texture_id: AtlasTextureId,
            bounds: Bounds<DevicePixels>,
            expected: Vec<u8>,
            label: String,
        }
        let mut inserted: Vec<Inserted> = Vec::new();

        'population: for (family, font_id) in &fonts {
            for ch in &chars {
                let Some(glyph_id) = system.glyph_for_char(*font_id, *ch) else {
                    continue;
                };
                // Glyph 0 is .notdef: a face that lacks the character would otherwise
                // be probed on its fallback box and fail spuriously.
                if glyph_id.0 == 0 {
                    continue;
                }
                for &font_size in FONT_SIZES {
                    for &scale_factor in SCALE_FACTORS {
                        for subpixel_rendering in [true, false] {
                            for variant in 0..SUBPIXEL_VARIANTS_X {
                                let params = glyph_params(
                                    *font_id,
                                    glyph_id,
                                    font_size,
                                    scale_factor,
                                    variant,
                                    subpixel_rendering,
                                );
                                let Some(bounds) = system.glyph_raster_bounds(&params).log_err()
                                else {
                                    continue;
                                };
                                if !has_ink(bounds) {
                                    continue;
                                }
                                let Some((size, bytes)) =
                                    system.rasterize_glyph(&params, bounds).log_err()
                                else {
                                    continue;
                                };

                                let tile = atlas
                                    .get_or_insert_with(AtlasKey::Glyph(params), &mut || {
                                        Ok(Some((size, Cow::Owned(bytes.clone()))))
                                    })
                                    .expect("atlas allocation should succeed")
                                    .expect("an inked glyph should always produce a tile");

                                inserted.push(Inserted {
                                    texture_id: tile.texture_id,
                                    bounds: tile.bounds,
                                    expected: bytes,
                                    label: format!(
                                        "{ch:?} {family} {font_size}px @{scale_factor}x \
                                         variant {variant} subpixel={subpixel_rendering}"
                                    ),
                                });
                                if inserted.len() >= TILE_POPULATION {
                                    break 'population;
                                }
                            }
                        }
                    }
                }
            }
        }

        assert_eq!(
            inserted.len(),
            TILE_POPULATION,
            "the sweep ran out of glyph configurations before filling the atlas, so it did not \
             exercise packing or a second atlas texture"
        );
        // A tile whose uploaded bytes are entirely zero would compare equal to a blank GPU
        // region, so the comparison below would pass without proving anything.
        let vacuous = inserted
            .iter()
            .filter(|entry| entry.expected.iter().all(|byte| *byte == 0))
            .count();
        assert!(
            vacuous * 20 < inserted.len(),
            "{vacuous}/{} uploaded tiles were entirely zero bytes; the round trip would pass \
             even against a blank atlas",
            inserted.len()
        );

        // Read each atlas texture back once and compare every tile that lives in it. Reading
        // after ALL inserts is what makes overwrites visible: a tile can be correct when it is
        // written and clobbered by a later allocation.
        let mut readbacks: Vec<(AtlasTextureId, gpui_renderer_d3d11::TextureReadback)> =
            Vec::new();
        let mut blank = Vec::new();
        let mut corrupted = Vec::new();

        for entry in &inserted {
            if !readbacks.iter().any(|(id, _)| *id == entry.texture_id) {
                let readback = atlas
                    .read_back(entry.texture_id)
                    .expect("atlas texture should be readable");
                readbacks.push((entry.texture_id, readback));
            }
            let readback = &readbacks
                .iter()
                .find(|(id, _)| *id == entry.texture_id)
                .expect("just inserted")
                .1;

            let actual = readback.region(entry.bounds);
            if actual == entry.expected {
                continue;
            }
            if actual.iter().all(|byte| *byte == 0) {
                blank.push(format!("  {}: tile is blank on the GPU", entry.label));
            } else {
                let differing = actual
                    .iter()
                    .zip(&entry.expected)
                    .filter(|(a, b)| a != b)
                    .count();
                corrupted.push(format!(
                    "  {}: {differing}/{} bytes differ from what was uploaded",
                    entry.label,
                    entry.expected.len()
                ));
            }
        }

        eprintln!(
            "round trip: verified {} tiles across {} atlas texture(s)",
            inserted.len(),
            readbacks.len()
        );
        report(&blank, "were uploaded but read back empty");
        report(&corrupted, "read back different bytes than were uploaded");
    }
}
