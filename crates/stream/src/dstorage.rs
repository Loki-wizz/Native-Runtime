//! DirectStorage's objects (factory, queue, file, requests, status), answered with overlapped
//! reads on worker threads. Not written yet: `DStorageGetFactory` is a named stop in `lib.rs`.
//! What is here already: the count of repeated requests that gate 3 reads.

use std::collections::HashSet;
use std::sync::Mutex;

static SEEN: Mutex<Option<HashSet<(u64, u64, u64)>>> = Mutex::new(None);
static REPEATS: host::Counter = host::Counter::new("stream: repeated requests (same file, offset, length)");
static REPEAT_BYTES: host::Counter = host::Counter::new("stream: bytes of repeated requests");
static REQUESTS: host::Counter = host::Counter::new("stream: requests");

/// Every request passes here once: (the file's identity, its offset, its source length).
/// Returns whether it was asked for before.
pub fn note_request(file: u64, offset: u64, len: u64) -> bool {
    REQUESTS.hit();
    let again = !SEEN.lock().unwrap().get_or_insert_with(HashSet::new).insert((file, offset, len));
    if again {
        REPEATS.hit();
        REPEAT_BYTES.add(len);
    }
    again
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_repeat_is_counted() {
        let before = super::REPEATS.get();
        assert!(!super::note_request(1, 0x1000, 77));
        assert!(!super::note_request(1, 0x1000, 78));
        assert!(super::note_request(1, 0x1000, 77));
        assert_eq!(super::REPEATS.get(), before + 1);
        assert!(host::counters().iter().any(|(n, c)| n.starts_with("stream: repeated requests") && *c >= 1));
    }
}
