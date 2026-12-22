use std::{
    fs::File,
    io::{ErrorKind, Write},
    os::fd::{AsRawFd, BorrowedFd, OwnedFd},
};

use calloop::{LoopHandle, PostAction};
use filedescriptor::Pipe;
use wayland_client::{Connection, protocol::wl_data_offer::WlDataOffer};
use wayland_protocols::wp::primary_selection::zv1::client::zwp_primary_selection_offer_v1::ZwpPrimarySelectionOfferV1;

use crate::linux::platform::{PIPE_READ_TIMEOUT, clipboard_image, read_fd_with_timeout};
use gpui::{ClipboardImagePreferences, ClipboardItem, Image, ImageFormat};

/// Text mime types that we'll offer to other programs.
pub(crate) const TEXT_MIME_TYPES: [&str; 3] =
    ["text/plain;charset=utf-8", "UTF8_STRING", "text/plain"];
pub(crate) const FILE_LIST_MIME_TYPE: &str = "text/uri-list";
pub(crate) const HTML_MIME_TYPES: [&str; 3] =
    ["text/html", "text/html;charset=utf-8", "text/html;charset=UTF-8"];

/// Text mime types that we'll accept from other programs.
pub(crate) const ALLOWED_TEXT_MIME_TYPES: [&str; 2] = ["text/plain;charset=utf-8", "UTF8_STRING"];

const MAX_IMAGE_READ_ATTEMPTS: usize = 9;

pub(crate) struct Clipboard {
    connection: Connection,
    loop_handle: LoopHandle<'static, ()>,
    self_mime: String,

    // Internal clipboard
    contents: Option<ClipboardItem>,
    primary_contents: Option<ClipboardItem>,

    // External clipboard
    cached_read: Option<ClipboardItem>,
    current_offer: Option<DataOffer<WlDataOffer>>,
    cached_primary_read: Option<ClipboardItem>,
    current_primary_offer: Option<DataOffer<ZwpPrimarySelectionOfferV1>>,
}

pub(crate) trait ReceiveData {
    fn receive_data(&self, mime_type: String, fd: BorrowedFd<'_>);
}

impl ReceiveData for WlDataOffer {
    fn receive_data(&self, mime_type: String, fd: BorrowedFd<'_>) {
        self.receive(mime_type, fd);
    }
}

impl ReceiveData for ZwpPrimarySelectionOfferV1 {
    fn receive_data(&self, mime_type: String, fd: BorrowedFd<'_>) {
        self.receive(mime_type, fd);
    }
}

#[derive(Clone, Debug)]
/// Wrapper for `WlDataOffer` and `ZwpPrimarySelectionOfferV1`, used to help track mime types.
pub(crate) struct DataOffer<T: ReceiveData> {
    pub(super) inner: T,
    mime_types: Vec<String>,
}

impl<T: ReceiveData> DataOffer<T> {
    pub(super) fn new(offer: T) -> Self {
        Self {
            inner: offer,
            mime_types: Vec::new(),
        }
    }

    pub(super) fn add_mime_type(&mut self, mime_type: String) {
        self.mime_types.push(mime_type)
    }

    fn has_mime_type(&self, mime_type: &str) -> bool {
        self.mime_types.iter().any(|t| t == mime_type)
    }

    fn read_bytes(&self, connection: &Connection, mime_type: &str) -> Option<Vec<u8>> {
        let pipe = Pipe::new().ok()?;
        self.inner.receive_data(mime_type.to_string(), unsafe {
            // SAFETY: The write end stays open through the receive request.
            BorrowedFd::borrow_raw(pipe.write.as_raw_fd())
        });
        let fd = pipe.read;
        drop(pipe.write);

        connection.flush().ok()?;

        match read_fd_with_timeout(fd, PIPE_READ_TIMEOUT) {
            Ok(bytes) => Some(bytes),
            Err(err) => {
                log::error!("error reading clipboard pipe: {err:?}");
                None
            }
        }
    }

    fn read_text(&self, connection: &Connection) -> Option<ClipboardItem> {
        let mime_type = self.mime_types.iter().find(|&mime_type| {
            ALLOWED_TEXT_MIME_TYPES
                .iter()
                .any(|&allowed| allowed == mime_type)
        })?;
        let bytes = self.read_bytes(connection, mime_type)?;
        let text_content = match String::from_utf8(bytes) {
            Ok(content) => content,
            Err(e) => {
                log::error!("Failed to convert clipboard content to UTF-8: {}", e);
                return None;
            }
        };

        // Normalize the text to unix line endings, otherwise
        // copying from eg: firefox inserts a lot of blank
        // lines, and that is super annoying.
        let result = text_content.replace("\r\n", "\n");
        Some(ClipboardItem::new_string(result))
    }

    fn read_html(&self, connection: &Connection) -> Option<String> {
        let mime_type = HTML_MIME_TYPES.iter().find(|mime_type| self.has_mime_type(mime_type))?;
        let bytes = self.read_bytes(connection, mime_type)?;
        if bytes.len() > gpui::MAX_CLIPBOARD_HTML_BYTES {
            log::warn!("Ignoring oversized HTML clipboard content");
            return None;
        }
        match String::from_utf8(bytes) {
            Ok(html) => Some(html),
            Err(error) => {
                log::warn!("Ignoring invalid UTF-8 HTML clipboard content: {error}");
                None
            }
        }
    }

    fn read_item(
        &self,
        connection: &Connection,
        preferences: &ClipboardImagePreferences,
    ) -> Option<ClipboardItem> {
        let item = self.read_text(connection).or_else(|| self.read_image(connection, preferences));
        match self.read_html(connection) {
            Some(html) => Some(item.unwrap_or_else(|| ClipboardItem::new_string(String::new())).with_html(html)),
            None => item,
        }
    }

    fn read_image(
        &self,
        connection: &Connection,
        preferences: &ClipboardImagePreferences,
    ) -> Option<ClipboardItem> {
        let mut candidates = self
            .mime_types
            .iter()
            .filter_map(|mime| Some((ImageFormat::from_mime_type(mime)?, mime)))
            .collect::<Vec<_>>();
        candidates.sort_by_key(|(format, _)| preferences.rank(format));
        candidates
            .into_iter()
            .take(MAX_IMAGE_READ_ATTEMPTS)
            .find_map(|(format, mime)| {
                let bytes = self
                    .read_bytes(connection, mime)
                    .filter(|bytes| !bytes.is_empty())?;
                Some(Image::from_bytes(format, bytes).into())
            })
    }
}

impl Clipboard {
    pub(super) fn new(connection: Connection, loop_handle: LoopHandle<'static, ()>) -> Self {
        Self {
            connection,
            loop_handle,
            self_mime: format!("pid/{}", std::process::id()),

            contents: None,
            primary_contents: None,

            cached_read: None,
            current_offer: None,
            cached_primary_read: None,
            current_primary_offer: None,
        }
    }

    pub(super) fn set(&mut self, item: ClipboardItem) {
        self.contents = Some(item);
    }

    pub(super) fn set_primary(&mut self, item: ClipboardItem) {
        self.primary_contents = Some(item);
    }

    pub(super) fn set_offer(&mut self, data_offer: Option<DataOffer<WlDataOffer>>) {
        self.cached_read = None;
        self.current_offer = data_offer;
    }

    pub(super) fn set_primary_offer(
        &mut self,
        data_offer: Option<DataOffer<ZwpPrimarySelectionOfferV1>>,
    ) {
        self.cached_primary_read = None;
        self.current_primary_offer = data_offer;
    }

    pub(super) fn self_mime(&self) -> String {
        self.self_mime.clone()
    }

    /// The mime types to offer for `item`: its image's, then text.
    pub(super) fn mime_types(item: &ClipboardItem) -> Vec<String> {
        let mut types = Vec::new();
        if let Some(image) = clipboard_image(item) {
            types.push(image.format.mime_type().to_string());
        }
        if item.text().is_some() {
            types.extend(TEXT_MIME_TYPES.map(str::to_owned));
        }
        types
    }

    pub(crate) fn send(&self, mime_type: String, fd: OwnedFd) {
        if let Some(bytes) = self.contents.as_ref().and_then(|contents| clipboard_payload(contents, &mime_type)) {
            self.send_bytes(fd, bytes);
        }
    }

    pub(crate) fn send_primary(&self, mime_type: String, fd: OwnedFd) {
        if let Some(bytes) = self.primary_contents.as_ref().and_then(|contents| clipboard_payload(contents, &mime_type)) {
            self.send_bytes(fd, bytes);
        }
    }

    pub(super) fn invalidate_reads(&mut self) {
        self.cached_read = None;
        self.cached_primary_read = None;
    }

    pub(super) fn read(
        &mut self,
        preferences: &ClipboardImagePreferences,
    ) -> Option<ClipboardItem> {
        let offer = self.current_offer.as_ref()?;
        if let Some(cached) = self.cached_read.clone() {
            return Some(cached);
        }

        if offer.has_mime_type(&self.self_mime) {
            return self.contents.clone();
        }

        let item = offer.read_item(&self.connection, preferences)?;

        self.cached_read = Some(item.clone());
        Some(item)
    }

    pub(super) fn read_primary(
        &mut self,
        preferences: &ClipboardImagePreferences,
    ) -> Option<ClipboardItem> {
        let offer = self.current_primary_offer.as_ref()?;
        if let Some(cached) = self.cached_primary_read.clone() {
            return Some(cached);
        }

        if offer.has_mime_type(&self.self_mime) {
            return self.primary_contents.clone();
        }

        let item = offer.read_item(&self.connection, preferences)?;

        self.cached_primary_read = Some(item.clone());
        Some(item)
    }

    pub(super) fn send_bytes(&self, fd: OwnedFd, bytes: Vec<u8>) {
        let mut written = 0;
        self.loop_handle
            .insert_source(
                calloop::generic::Generic::new(
                    File::from(fd),
                    calloop::Interest::WRITE,
                    calloop::Mode::Level,
                ),
                move |_, file, _| {
                    let file = unsafe { file.get_mut() };
                    loop {
                        match file.write(&bytes[written..]) {
                            Ok(n) if written + n == bytes.len() => {
                                written += n;
                                break Ok(PostAction::Remove);
                            }
                            Ok(n) => written += n,
                            Err(err) if err.kind() == ErrorKind::WouldBlock => {
                                break Ok(PostAction::Continue);
                            }
                            Err(_) => break Ok(PostAction::Remove),
                        }
                    }
                },
            )
            .unwrap();
    }
}

fn clipboard_payload(item: &ClipboardItem, mime_type: &str) -> Option<Vec<u8>> {
    if let Some(image) = clipboard_image(item)
        && image.format.mime_type() == mime_type
    {
        Some(image.bytes.clone())
    } else if HTML_MIME_TYPES.contains(&mime_type) {
        item.html().map(|html| html.as_bytes().to_vec())
    } else {
        item.text().map(String::into_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::net::UnixStream;

    #[test]
    fn html_clipboard_mime_requests_keep_plain_text_distinct() {
        let item = ClipboardItem::new_string("plain 東京".into()).with_html("<b>plain 東京</b>");
        for mime_type in HTML_MIME_TYPES {
            assert_eq!(clipboard_payload(&item, mime_type), Some("<b>plain 東京</b>".as_bytes().to_vec()));
        }
        for mime_type in TEXT_MIME_TYPES {
            assert_eq!(clipboard_payload(&item, mime_type), Some("plain 東京".as_bytes().to_vec()));
        }
        assert!(clipboard_payload(&ClipboardItem::new_string("plain".into()), "text/html").is_none());
    }

    #[test]
    fn an_image_is_offered_in_its_own_format_and_text_as_text() {
        let png = Image::from_bytes(ImageFormat::PNG, vec![1, 2, 3]);
        let image = ClipboardItem::new_image(&png);
        assert_eq!(Clipboard::mime_types(&image), [png.format.mime_type()]);
        let text = ClipboardItem::new_string("hello".into());
        assert_eq!(Clipboard::mime_types(&text), TEXT_MIME_TYPES);
    }

    #[test]
    fn empty_image_transfer_falls_back_to_next_offer() {
        struct Source;

        impl ReceiveData for Source {
            fn receive_data(&self, mime_type: String, fd: BorrowedFd<'_>) {
                if mime_type == "image/png" {
                    File::from(fd.try_clone_to_owned().unwrap())
                        .write_all(b"png")
                        .unwrap();
                }
            }
        }

        let (client, _server) = UnixStream::pair().unwrap();
        let connection = Connection::from_socket(client).unwrap();
        let mut offer = DataOffer::new(Source);
        offer.add_mime_type("image/png".into());
        offer.add_mime_type("image/jxl".into());
        let jxl = ImageFormat::from_mime_type("image/jxl").unwrap();
        let preferences = ClipboardImagePreferences::new(&[jxl]);
        assert_eq!(
            offer.read_image(&connection, &preferences),
            Some(Image::from_bytes(ImageFormat::PNG, b"png".to_vec()).into())
        );
    }
}
