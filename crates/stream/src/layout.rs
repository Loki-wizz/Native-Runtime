//! The console texture layout and its conversion to the PC's (row-major) layout.
//!
//! The console's layouts are AMD's GFX10 (RDNA 2) swizzles as AMD's address library describes
//! them (addrlib, MIT licence, Copyright (c) 2007-2024 Advanced Micro Devices, Inc.; files
//! gfx10SwizzlePattern.h, gfx10addrlib.cpp, addrlib2.cpp, addrtypes.h). A level is cut into
//! blocks of 2^n bytes laid out in row-major order; inside a block each address bit (above the
//! bytes of one element) is one bit of the element's x or y coordinate. With no XOR terms an
//! element's offset in its block is a column term plus a row term, so a level converts with two
//! small tables. That the console's swizzle mode numbers are addrlib's AddrSwizzleMode (5 =
//! 4KB_S, 10 = 64KB_D) is inferred; the game's own textures match 4KB_S at every level.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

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
    convert(p, w, h, pitch, dst, |x, y| p.offset(w, x, y), |row, x, off| row[x * p.bpe..][..p.bpe].copy_from_slice(&src[off..off + p.bpe]));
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

/// Runs `put(row, x, at(x, y))` for every element, row band by row band; bands of block rows
/// go to separate threads when the level is large.
fn convert(p: &Pattern, w: usize, h: usize, pitch: usize, dst: &mut [u8], at: impl Fn(usize, usize) -> usize + Sync, put: impl Fn(&mut [u8], usize, usize) + Sync) {
    assert!(w > 0 && h > 0 && pitch >= w * p.bpe && dst.len() >= (h - 1) * pitch + w * p.bpe);
    let band = p.bh * pitch;
    let rows_of = |first: usize, bytes: &mut [u8]| {
        for (r, row) in bytes.chunks_mut(pitch).enumerate() {
            let y = first + r;
            if y >= h {
                break;
            }
            for x in 0..w {
                put(row, x, at(x, y));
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

/// addrlib's RB+ (GFX10.3) rows for the thin S and D swizzles of a 4 KiB block, from address
/// bit 0, per log2 bytes per element ("0" = a byte bit). A 256-byte block is the first eight
/// bits; a 64 KiB block adds `EXT_64K`. The D rows at 4 bytes differ on the first GFX10 parts
/// (RB+ for the console: inferred).
const S_4K: [&str; 5] = [
    "X0 X1 X2 X3 Y0 Y1 Y2 Y3 Y4 X4 Y5 X5",
    "0 X0 X1 X2 Y0 Y1 Y2 X3 Y3 X4 Y4 X5",
    "0 0 X0 X1 Y0 Y1 Y2 X2 Y3 X3 Y4 X4",
    "0 0 0 X0 Y0 Y1 X1 X2 Y2 X3 Y3 X4",
    "0 0 0 0 Y0 Y1 X0 X1 Y2 X2 Y3 X3",
];
const D_4K: [&str; 5] = [
    "X0 X1 X2 Y1 Y0 Y2 X3 Y3 Y4 X4 Y5 X5",
    "0 X0 X1 X2 Y0 Y1 Y2 X3 Y3 X4 Y4 X5",
    "0 0 X0 X1 Y0 Y1 X2 Y2 Y3 X3 Y4 X4",
    "0 0 0 X0 Y0 X1 X2 Y1 Y2 X3 Y3 X4",
    "0 0 0 0 X0 Y0 X1 Y1 Y2 X2 Y3 X3",
];
const EXT_64K: [&str; 5] = ["Y6 X6 Y7 X7", "Y5 X6 Y6 X7", "Y5 X5 Y6 X6", "Y4 X5 Y5 X6", "Y4 X4 Y5 X5"];

/// The block size (log2 bytes) and D-ness of an addrlib swizzle mode this engine reads: the
/// thin S and D modes without XOR. Linear, Z, R and the XOR (_X, _T) modes are not here.
fn mode_shape(mode: u32) -> Option<(usize, bool)> {
    Some(match mode {
        1 => (8, false),
        2 => (8, true),
        5 => (12, false),
        6 => (12, true),
        9 => (16, false),
        10 => (16, true),
        _ => return None,
    })
}

fn gfx10_bits(mode: u32, bpe: usize) -> Option<Vec<Bit>> {
    let (blog, d) = mode_shape(mode)?;
    let le = bpe.trailing_zeros() as usize;
    if !bpe.is_power_of_two() || le > 4 {
        return None;
    }
    let row = if d { D_4K[le] } else { S_4K[le] };
    let all: Vec<&str> = row.split(' ').chain(EXT_64K[le].split(' ')).collect();
    all[le..blog]
        .iter()
        .map(|b| {
            let k = b[1..].parse().ok()?;
            Some(if b.starts_with('X') { Bit::X(k) } else { Bit::Y(k) })
        })
        .collect()
}

static PATTERNS: OnceLock<Mutex<HashMap<(u32, usize), Option<&'static Pattern>>>> = OnceLock::new();

/// The console's pattern for a swizzle mode and element size; None for modes not read here.
pub fn console(mode: u32, bpe: usize) -> Option<&'static Pattern> {
    *PATTERNS.get_or_init(Default::default).lock().unwrap().entry((mode, bpe)).or_insert_with(|| {
        let p = Pattern::new(bpe, &gfx10_bits(mode, bpe)?)?;
        Some(&*Box::leak(Box::new(p)))
    })
}

/// One level's place in a slice of a console texture: its size in elements, the byte span of
/// its own bytes, and, for a level in the mip tail (the one block that holds the smallest
/// levels), its corner inside that block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Level {
    pub w: usize,
    pub h: usize,
    pub start: usize,
    pub len: usize,
    pub tail: Option<(usize, usize)>,
}

/// addrlib's GFX10 thin layout of a mip chain (ComputeSurfaceInfoMacroTiled): the tail block
/// first, then the other levels from the smallest to level 0. Sizes in elements. Returns the
/// levels and the chain's bytes (one slice of an array). None for a 256-byte mode with mips
/// (addrlib's micro-tiled chain, not read here).
pub fn chain(p: &Pattern, w: usize, h: usize, mips: u32) -> Option<(Vec<Level>, usize)> {
    let bs = p.block_bytes();
    let blog = bs.trailing_zeros();
    let size = |i: u32| (w.max(1).div_ceil(1 << i), h.max(1).div_ceil(1 << i));
    if mips <= 1 {
        let len = p.level_bytes(w, h);
        return Some((vec![Level { w, h, start: 0, len, tail: None }], len));
    }
    if blog < 12 {
        return None;
    }
    let (tw, th) = (p.bw / 2, p.bh);
    let max_tail = blog - 4;
    let standard = (0..mips).find(|&i| {
        let (mw, mh) = size(i);
        mw <= tw && mh <= th && mips - i <= max_tail
    });
    let mut off = if standard.is_some() { bs } else { 0 };
    let standard = standard.unwrap_or(mips);
    let mut levels = Vec::with_capacity(mips as usize);
    for i in (0..standard).rev() {
        let (mw, mh) = size(i);
        let len = p.level_bytes(mw, mh);
        levels.push(Level { w: mw, h: mh, start: off, len, tail: None });
        off += len;
    }
    levels.reverse();
    // A tail level's corner: its 256-byte-block coordinates from the bits of its offset in the
    // tail (x from the odd bits from 9 up, y from the even bits from 8 up).
    let le = p.bpe.trailing_zeros();
    let (b256w, b256h) = (1usize << ((9 - le) / 2), 1usize << ((8 - le) / 2));
    for i in standard..mips {
        let m = max_tail - 1 - (i - standard);
        let mo = if m > 6 { 16usize << m } else { (m as usize) << 8 };
        let (mx, my) = (0..6).fold((0, 0), |(x, y), k| (x | (mo >> (9 + 2 * k) & 1) << k, y | (mo >> (8 + 2 * k) & 1) << k));
        let (mw, mh) = size(i);
        levels.push(Level { w: mw, h: mh, start: 0, len: bs, tail: Some((mx * b256w, my * b256h)) });
    }
    Some((levels, off))
}

/// A level of a console texture from `src` (that level's own span, `Level::start..+len`) to
/// row-major `dst` with `pitch` bytes a row of elements.
pub fn detile_level(p: &Pattern, l: &Level, src: &[u8], dst: &mut [u8], pitch: usize) {
    assert!(src.len() >= l.len);
    match l.tail {
        None => detile(p, src, l.w, l.h, dst, pitch),
        Some((ox, oy)) => convert(p, l.w, l.h, pitch, dst, |x, y| p.offset(p.bw, ox + x, oy + y), |row, x, off| row[x * p.bpe..][..p.bpe].copy_from_slice(&src[off..off + p.bpe])),
    }
}

/// A level from row-major `src` (`pitch` bytes a row of elements) into its own span `dst` of
/// a console texture (`Level::start..+len`).
pub fn tile_level(p: &Pattern, l: &Level, src: &[u8], pitch: usize, dst: &mut [u8]) {
    assert!(dst.len() >= l.len && (l.h == 0 || src.len() >= (l.h - 1) * pitch + l.w * p.bpe));
    let (ox, oy, row_w) = match l.tail {
        None => (0, 0, l.w),
        Some((x, y)) => (x, y, p.bw),
    };
    for y in 0..l.h {
        let row = &src[y * pitch..];
        for x in 0..l.w {
            let off = p.offset(row_w, ox + x, oy + y);
            dst[off..off + p.bpe].copy_from_slice(&row[x * p.bpe..][..p.bpe]);
        }
    }
}

/// A 2D texture's console layout, read from its description.
pub struct Shape {
    pub pattern: &'static Pattern,
    pub levels: Vec<Level>,
    /// Bytes of one slice's chain; slices follow at this stride.
    pub slice: usize,
    pub mips: u32,
    pub arrays: u32,
    /// Elements are 4x4 blocks.
    pub bc: bool,
}

impl Shape {
    /// From the description's fields (`layout` = 0x100 | the swizzle mode); None for what this
    /// engine does not read: other dimensions, multisampling, formats without a size here,
    /// modes without a pattern here.
    pub fn of(dim: i32, width: u64, height: u32, arrays: u16, mips: u16, format: u32, layout: u32, samples: u32) -> Option<Shape> {
        if dim != 3 || samples > 1 || layout & !0xff != 0x100 {
            return None;
        }
        let (bpe, bc) = element(format)?;
        let (w, h) = (width as usize, height as usize);
        let mips = if mips == 0 { w.max(h).max(1).ilog2() + 1 } else { mips as u32 };
        let (ew, eh) = if bc { (w.div_ceil(4), h.div_ceil(4)) } else { (w, h) };
        let pattern = console(layout & 0xff, bpe)?;
        let (levels, slice) = chain(pattern, ew, eh, mips)?;
        Some(Shape { pattern, levels, slice, mips, arrays: arrays.max(1) as u32, bc })
    }

    /// The bytes of a row of level `i` in the console layout: addrlib's pitch (whole blocks
    /// outside the tail; in the tail, half a block wide, halving per level down to a 256-byte
    /// block's width).
    pub fn row_pitch(&self, i: u32) -> usize {
        let p = self.pattern;
        let first = self.levels.iter().position(|l| l.tail.is_some()).unwrap_or(self.levels.len());
        let el = match self.levels[i as usize].tail {
            None => self.levels[i as usize].w.next_multiple_of(p.bw),
            Some(_) => ((p.bw / 2) >> (i as usize - first)).max(1 << ((9 - p.bpe.trailing_zeros()) / 2)),
        };
        el * p.bpe
    }
}

/// Bytes per element of a DXGI format and whether its elements are 4x4 blocks; None for
/// formats this engine does not convert (96-bit, packed pairs, console-only).
pub fn element(format: u32) -> Option<(usize, bool)> {
    Some(match format {
        1..=4 => (16, false),
        9..=22 => (8, false),
        23..=47 | 67 | 87..=93 => (4, false),
        48..=59 | 85 | 86 | 115 => (2, false),
        60..=65 => (1, false),
        70..=72 | 79..=81 => (8, true),
        73..=78 | 82..=84 | 94..=99 => (16, true),
        _ => return None,
    })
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
        // addrlib's 64KB_S row for 4-byte elements is the documented pattern.
        let q = console(9, 4).unwrap();
        assert_eq!((&q.xterm, &q.yterm), (&p.xterm, &p.yterm));
        assert!(Pattern::new(16, &[X(0), X(0), Y(0)]).is_none());
        assert!(Pattern::new(16, &[X(1), Y(0)]).is_none());
        assert!(console(0, 4).is_none() && console(21, 4).is_none());
    }

    /// addrlib's own figures for a chain: a 256 x 256 BC1 texture (64 x 64 elements of 8 bytes)
    /// in 4KB_S, 9 levels: 32 x 16-element blocks, a 16 x 16 tail from level 2 (8 levels fit a
    /// 4 KiB tail), level 1 one block row after the tail, level 0 last; tail corners from the
    /// offsets 2048, 1536, 1280, 1024, 768, 512, 256 (16 << 7, then m << 8).
    #[test]
    fn a_chain_as_addrlib_lays_it_out() {
        let p = console(5, 8).unwrap();
        assert_eq!((p.bw, p.bh), (32, 16));
        let (ls, total) = chain(p, 64, 64, 9).unwrap();
        assert_eq!(total, 4096 + 8192 + 32768);
        assert_eq!(ls[0], Level { w: 64, h: 64, start: 4096 + 8192, len: 32768, tail: None });
        assert_eq!(ls[1], Level { w: 32, h: 32, start: 4096, len: 8192, tail: None });
        let corners: Vec<_> = ls[2..].iter().map(|l| l.tail.unwrap()).collect();
        assert_eq!(corners, [(16, 0), (8, 8), (0, 12), (0, 8), (8, 4), (8, 0), (0, 4)]);
        assert!(ls[2..].iter().all(|l| l.start == 0 && l.len == 4096));
        // One level: whole blocks, no tail. A 256-byte mode with mips is not read.
        assert_eq!(chain(p, 40, 20, 1).unwrap().1, 2 * 2 * 4096);
        assert!(chain(console(1, 8).unwrap(), 8, 8, 3).is_none());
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
