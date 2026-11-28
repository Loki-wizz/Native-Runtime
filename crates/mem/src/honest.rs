//! Plan 17.1's card-memory row: "0 MB silently moved to PC memory". A heap's type does not
//! prove where the driver put it; a timed processor read does: card memory read over the bus
//! runs at about 12 to 25 MB/s (card probes), PC memory at gigabytes a second. At start and
//! each minute, 16 KiB of every processor-writable heap mem made (the write-only pool, the
//! placeholder area's pieces, the ring's blocks) is read and timed; a heap that reads faster
//! than `FAST` is counted with its MB, and the first few are logged.

const SAMPLE: usize = 16 << 10;
/// Reads faster than this are not card memory: the card's upload heaps read at 12-45 MB/s in
/// the card probes; cached PC memory at gigabytes a second. Write-combined PC memory (an upload
/// heap the driver left in PC memory) reads uncached too, so the line sits low; the first check
/// logs every heap's rate, so a run shows the real gap.
const FAST: f64 = 100.0;

static CHECKED: host::Counter = host::Counter::new("mem: card heaps checked by a timed read");
static NOT_ON_CARD: host::Counter = host::Counter::new("mem: card heaps that read like PC memory (not on the card)");

/// MB/s of a processor read of `len` bytes at `va`.
pub(crate) fn read_rate(va: usize, len: usize) -> f64 {
    // A copy (the library's own, optimised in any build), so the loop is not what is timed.
    // The destination is written first (its pages faulted in), and the best of three is kept.
    let mut out = vec![1u8; len];
    let mut s = f64::MAX;
    for _ in 0..3 {
        let t = std::time::Instant::now();
        unsafe { std::ptr::copy_nonoverlapping(va as *const u8, out.as_mut_ptr(), len) };
        s = s.min(t.elapsed().as_secs_f64());
        std::hint::black_box(&out);
    }
    len as f64 / (1 << 20) as f64 / s.max(1e-9)
}

/// Read every heap once; returns the MB of heaps that read like PC memory.
pub(crate) fn check() -> u64 {
    let mut heaps: Vec<(&str, usize, usize)> = crate::write_only_heaps()
        .iter()
        .map(|(va, h, _)| ("write-only pool", *va, unsafe { h.GetDesc() }.SizeInBytes as usize))
        .collect();
    heaps.extend(crate::resources::piece_ranges().into_iter().map(|(va, len)| ("placeholder piece", va, len)));
    heaps.extend(crate::ring::block_ranges().into_iter().map(|(va, len)| ("ring block", va, len)));
    let mut fast_mb = 0;
    let first = CHECKED.get() == 0;
    for (what, va, len) in heaps {
        CHECKED.hit();
        let rate = read_rate(va, SAMPLE.min(len));
        if first {
            host::log!("mem: honesty check: {what} of {} MiB at {va:#x} reads at {rate:.0} MB/s", len >> 20);
        }
        if rate > FAST {
            fast_mb += (len >> 20) as u64;
            if NOT_ON_CARD.hit() <= 8 {
                host::log!("mem: {what} of {} MiB at {va:#x} reads at {rate:.0} MB/s: PC memory, not the card", len >> 20);
            }
        }
    }
    fast_mb
}

#[cfg(test)]
mod tests {
    /// The check can fire: PC memory reads fast.
    #[test]
    fn pc_memory_reads_fast() {
    let _serial = crate::serial();
        let v = vec![1u64; super::SAMPLE / 8];
        let r = super::read_rate(v.as_ptr() as usize, super::SAMPLE);
        assert!(r > super::FAST, "{r} MB/s");
    }
}
