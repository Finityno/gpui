//! Opt-in presentation diagnostics shared with the platform renderer.
//! A window's journal stays bounded even if a GPU completion arrives late.

use gpui_scheduler::Instant;
use parking_lot::Mutex;
use std::{collections::VecDeque, sync::Arc};

const LIMIT: usize = 2048;

/// A request and its subsequent renderer events share an id, including
/// asynchronous GPU completions. No input text or scene content is retained.
#[derive(Clone)]
pub struct PresentTrace {
    records: Arc<Mutex<VecDeque<String>>>,
    origin: Instant,
    id: u64,
    stream: bool,
    window: u64,
}

impl PresentTrace {
    pub(crate) fn new() -> Option<Self> {
        match std::env::var("GPUI_PRESENT_TRACE").as_deref() {
            Ok("1") => Some(Self::journal(false)),
            Ok("stderr") => Some(Self::journal(true)),
            _ => None,
        }
    }

    pub(crate) fn journal(stream: bool) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Self {
            records: Arc::default(),
            origin: Instant::now(),
            id: 0,
            stream,
            window: NEXT.fetch_add(1, Ordering::Relaxed),
        }
    }

    pub(crate) fn next(&mut self) -> Self {
        self.id = self.id.wrapping_add(1);
        self.clone()
    }

    /// Append an event to this window's in-memory trace.
    pub fn record(&self, event: std::fmt::Arguments<'_>) {
        let line = format!("window={} us={} request={} {event}", self.window, self.origin.elapsed().as_micros(), self.id);
        if self.stream {
            eprintln!("[gpui-present] {line}");
        }
        let mut records = self.records.lock();
        if records.len() >= LIMIT {
            records.pop_front();
        }
        records.push_back(line);
    }

    pub(crate) fn drain(&self) -> Vec<String> {
        self.records.lock().drain(..).collect()
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn present_trace_bounds_late_completions() {
        let mut trace = PresentTrace::journal(false);
        let first = trace.next();
        for _ in 0..LIMIT + 1 {
            trace.next().record(format_args!("frame"));
        }
        first.record(format_args!("completed"));
        let events = trace.drain();
        assert_eq!(events.len(), LIMIT);
        assert!(events.last().is_some_and(|line| line.ends_with("request=1 completed")));
        assert!(trace.drain().is_empty());
    }
}
