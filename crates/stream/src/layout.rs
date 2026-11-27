//! The console texture layout and its conversion to the PC's (row-major) layout.
//!
//! A level is cut into blocks of 2^n bytes laid out in row-major order; inside a block each
//! address bit (above the bytes of one element) is one bit of the element's x or y coordinate.
//! With no XOR terms an element's offset in its block is a column term plus a row term, so a
//! level converts with two small tables. Which bit is which, per swizzle mode and element size,
//! is the pattern: data in `sites_dir()\stream.swizzle.txt`, since the console's patterns are
//! not in a public document. Microsoft's documented 64 KiB standard swizzle for 32-bit elements
//! is the check that the engine reads a pattern as the documents mean it.

use std::collections::HashMap;
use std::sync::OnceLock;

/// The source of one address bit: bit k of the element's x or y.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bit {
    X(u8),
    Y(u8),
}

/// One swizzle pattern: elements of `bpe` bytes, `bits` the element-index bits of a block,
/// lowest first.
#[derive(Clone, Debug)]
pub struct Pattern {
    pub bpe: usize,
    /// Block width and height in elements.
    pub bw: usize,
    pub bh: usize,
    /// Offset in elements within the block of column x and of row y.
    xterm: Vec<u32>,
    yterm: Vec<u32>,
}

impl Pattern {
    /// None when the bits are not each x and y bit 0.. exactly once.
    pub fn new(bpe: usize, bits: &[Bit]) -> Option<Pattern> {
        let (mut nx, mut ny) = (0u8, 0u8);
        for b in bits {
            match b {
                Bit::X(_) => nx += 1,
                Bit::Y(_) => ny += 1,
            }
        }
        let has = |want: Bit| bits.iter().filter(|&&b| b == want).count() == 1;
        if bits.len() > 24 || !bpe.is_power_of_two() || !(0..nx).all(|k| has(Bit::X(k))) || !(0..ny).all(|k| has(Bit::Y(k))) {
            return None;
        }
        let (bw, bh) = (1usize << nx, 1usize << ny);
        let spread = |n: usize, axis: fn(u8) -> Bit| -> Vec<u32> {
            (0..n as u32)
                .map(|v| {
                    bits.iter()
                        .enumerate()
                        .filter(|(_, &b)| (0..32).any(|k| b == axis(k) && v >> k & 1 != 0))
                        .fold(0, |acc, (i, _)| acc | 1 << i)
                })
                .collect()
        };
        Some(Pattern { bpe, bw, bh, xterm: spread(bw, Bit::X), yterm: spread(bh, Bit::Y) })
    }

    pub fn block_bytes(&self) -> usize {
        self.bw * self.bh * self.bpe
    }

    /// Bytes of a level of w x h elements in this layout: whole blocks.
    pub fn level_bytes(&self, w: usize, h: usize) -> usize {
        w.div_ceil(self.bw) * h.div_ceil(self.bh) * self.block_bytes()
    }

    /// Byte offset of element (x, y) in a level `w` elements wide.
    #[inline]
    pub fn offset(&self, w: usize, x: usize, y: usize) -> usize {
        let block = (y / self.bh) * w.div_ceil(self.bw) + x / self.bw;
        block * self.block_bytes() + (self.xterm[x % self.bw] | self.yterm[y % self.bh]) as usize * self.bpe
    }
}

/// Levels at or above this many bytes are converted on several threads, a band of block rows
/// each.
const SPLIT_BYTES: usize = 4 << 20;

/// A level from console layout (`src`, `level_bytes` long) to row-major `dst` with `pitch`
/// bytes a row of elements.
pub fn detile(p: &Pattern, src: &[u8], w: usize, h: usize, dst: &mut [u8], pitch: usize) {
    convert(p, w, h, pitch, dst, |dst_row, x, off| dst_row[x * p.bpe..][..p.bpe].copy_from_slice(&src[off..off + p.bpe]));
}

/// A level from row-major `src` (`pitch` bytes a row) to console layout `dst`.
pub fn tile(p: &Pattern, src: &[u8], w: usize, h: usize, pitch: usize, dst: &mut [u8]) {
    assert!(dst.len() >= p.level_bytes(w, h) && src.len() >= (h - 1) * pitch + w * p.bpe);
    // Writes land all over the level, so this one runs on the calling thread.
    for y in 0..h {
        let row = &src[y * pitch..];
        for x in 0..w {
            let off = p.offset(w, x, y);
            dst[off..off + p.bpe].copy_from_slice(&row[x * p.bpe..][..p.bpe]);
        }
    }
}

/// Runs `put(row, x, source offset)` for every element, row band by row band; bands of block
/// rows go to separate threads when the level is large.
fn convert(p: &Pattern, w: usize, h: usize, pitch: usize, dst: &mut [u8], put: impl Fn(&mut [u8], usize, usize) + Sync) {
    assert!(w > 0 && h > 0 && pitch >= w * p.bpe && dst.len() >= (h - 1) * pitch + w * p.bpe);
    let band = p.bh * pitch;
    let rows_of = |first: usize, bytes: &mut [u8]| {
        for (r, row) in bytes.chunks_mut(pitch).enumerate() {
            let y = first + r;
            if y >= h {
                break;
            }
            for x in 0..w {
                put(row, x, p.offset(w, x, y));
            }
        }
    };
    let total = p.level_bytes(w, h);
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    if total < SPLIT_BYTES || threads == 1 {
        return rows_of(0, dst);
    }
    let bands_per = h.div_ceil(p.bh).div_ceil(threads);
    std::thread::scope(|s| {
        for (k, chunk) in dst.chunks_mut(band * bands_per).enumerate() {
            let rows_of = &rows_of;
            s.spawn(move || rows_of(k * bands_per * p.bh, chunk));
        }
    });
}

static PATTERNS: OnceLock<HashMap<(u32, usize), Pattern>> = OnceLock::new();

/// The console's pattern for a swizzle mode and element size, from the sites file:
/// one line per pattern, `<mode> <bytes per element> <bit> <bit> ...` with bits like `x0`,
/// `y3`, lowest first. None when the file has no such line.
pub fn console(mode: u32, bpe: usize) -> Option<&'static Pattern> {
    PATTERNS
        .get_or_init(|| {
            let path = host::paths::sites_dir().join("stream.swizzle.txt");
            let text = std::fs::read_to_string(&path).unwrap_or_default();
            let mut all = HashMap::new();
            for line in text.lines().filter(|l| !l.trim().is_empty() && !l.starts_with('#')) {
                match parse_line(line) {
                    Some((mode, p)) => {
                        all.insert((mode, p.bpe), p);
                    }
                    None => host::log!("stream: {}: line not read: {line}", path.display()),
                }
            }
            host::log!("stream: {} swizzle patterns from {}", all.len(), path.display());
            all
        })
        .get(&(mode, bpe))
}

fn parse_line(line: &str) -> Option<(u32, Pattern)> {
    let mut w = line.split_whitespace();
    let mode = w.next()?.parse().ok()?;
    let bpe = w.next()?.parse().ok()?;
    let bits: Option<Vec<Bit>> = w
        .map(|b| {
            let k = b.get(1..)?.parse().ok()?;
            match b.as_bytes()[0] {
                b'x' => Some(Bit::X(k)),
                b'y' => Some(Bit::Y(k)),
                _ => None,
            }
        })
        .collect();
    Some((mode, Pattern::new(bpe, &bits?)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use Bit::{X, Y};

    /// D3D12's documented 64 KiB standard swizzle for 32-bit elements (the D3D12_TEXTURE_LAYOUT
    /// page): byte offset = pdep(x * 4, 0b1010_1010_1000_1111) + pdep(y, 0b0101_0101_0111_0000).
    fn standard_32bpp() -> Pattern {
        Pattern::new(4, &[X(0), X(1), Y(0), Y(1), Y(2), X(2), Y(3), X(3), Y(4), X(4), Y(5), X(5), Y(6), X(6)]).unwrap()
    }

    fn pdep(v: u32, mut mask: u32) -> u32 {
        let (mut out, mut k) = (0, 0);
        while mask != 0 {
            let low = mask & mask.wrapping_neg();
            if v >> k & 1 != 0 {
                out |= low;
            }
            k += 1;
            mask &= mask - 1;
        }
        out
    }

    #[test]
    fn the_documented_pattern_reads_as_documented() {
        let p = standard_32bpp();
        assert_eq!((p.bw, p.bh, p.block_bytes()), (128, 128, 65536));
        for y in 0..128 {
            for x in 0..128 {
                assert_eq!(p.offset(128, x, y) as u32, pdep(x as u32 * 4, 0xaa8f) + pdep(y as u32, 0x5570), "({x}, {y})");
            }
        }
        // Blocks follow in row-major order.
        assert_eq!(p.offset(300, 128, 0), 65536);
        assert_eq!(p.offset(300, 0, 128), 3 * 65536);
        let line = "9 4 x0 x1 y0 y1 y2 x2 y3 x3 y4 x4 y5 x5 y6 x6";
        let (mode, q) = parse_line(line).unwrap();
        assert_eq!((mode, q.xterm.clone(), q.yterm.clone()), (9, p.xterm.clone(), p.yterm.clone()));
        assert!(parse_line("5 16 x0 x0 y0").is_none());
        assert!(parse_line("5 16 x1 y0").is_none());
    }

    /// Random levels of sizes that are and are not whole blocks round-trip through the console
    /// layout, with padded row pitches, for 4 KiB and 64 KiB patterns of 8- and 16-byte elements,
    /// and the large ones through the banded threads.
    #[test]
    fn levels_round_trip() {
        let patterns = [
            standard_32bpp(),
            Pattern::new(8, &[X(0), Y(0), X(1), Y(1), X(2), Y(2), X(3), Y(3), X(4)]).unwrap(),
            Pattern::new(16, &[X(0), Y(0), X(1), Y(1), X(2), Y(2), X(3), Y(3)]).unwrap(),
            Pattern::new(16, &[Y(0), X(0), Y(1), X(1), Y(2), X(2), Y(3), X(3), Y(4), X(4), Y(5), X(5)]).unwrap(),
        ];
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        for p in &patterns {
            for (w, h) in [(1, 1), (3, 5), (p.bw, p.bh), (p.bw + 1, 2 * p.bh - 1), (1000, 700), (1024, 1024)] {
                let pitch = (w * p.bpe).next_multiple_of(256);
                let linear: Vec<u8> = (0..pitch * h)
                    .map(|_| {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        seed as u8
                    })
                    .collect();
                let mut tiled = vec![0u8; p.level_bytes(w, h)];
                tile(p, &linear, w, h, pitch, &mut tiled);
                let mut back = vec![0u8; pitch * h];
                detile(p, &tiled, w, h, &mut back, pitch);
                for y in 0..h {
                    assert_eq!(back[y * pitch..][..w * p.bpe], linear[y * pitch..][..w * p.bpe], "{w}x{h}, bpe {}, row {y}", p.bpe);
                }
            }
        }
    }
}
