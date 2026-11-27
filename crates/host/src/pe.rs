//! The mapper: a PE32+ image placed in our own process the way Windows' loader places it.
//! Everything here is the PE format as Microsoft documents it; nothing is the game's.

use std::ffi::c_void;
use std::io::Read;
use std::path::Path;

pub(crate) const MEM_COMMIT: u32 = 0x1000;
pub(crate) const MEM_RESERVE: u32 = 0x2000;
pub(crate) const PAGE_READONLY: u32 = 0x02;
pub(crate) const PAGE_READWRITE: u32 = 0x04;
pub(crate) const PAGE_EXECUTE_READ: u32 = 0x20;
pub(crate) const PAGE_EXECUTE_READWRITE: u32 = 0x40;

#[repr(C)]
pub(crate) struct MemInfo {
    pub base: usize,
    pub alloc_base: usize,
    pub alloc_protect: u32,
    pub partition: u16,
    pub size: usize,
    pub state: u32,
    pub protect: u32,
    pub kind: u32,
}

#[link(name = "kernel32", kind = "raw-dylib")]
extern "system" {
    pub(crate) fn VirtualAlloc(addr: usize, size: usize, kind: u32, protect: u32) -> usize;
    pub(crate) fn VirtualProtect(addr: usize, size: usize, protect: u32, old: *mut u32) -> i32;
    pub(crate) fn VirtualQuery(addr: usize, info: *mut MemInfo, len: usize) -> usize;
    pub(crate) fn FlushInstructionCache(process: isize, addr: usize, size: usize) -> i32;
    pub(crate) fn GetCurrentProcess() -> isize;
    pub(crate) fn TerminateProcess(process: isize, code: u32) -> i32;
    pub(crate) fn LoadLibraryExW(name: *const u16, file: isize, flags: u32) -> usize;
    pub(crate) fn LoadLibraryExA(name: *const u8, file: isize, flags: u32) -> usize;
    pub(crate) fn GetProcAddress(module: usize, name: *const u8) -> usize;
    pub(crate) fn GetModuleHandleW(name: *const u16) -> usize;
    pub(crate) fn GetModuleHandleA(name: *const u8) -> usize;
    pub(crate) fn GetModuleFileNameW(module: usize, buf: *mut u16, len: u32) -> u32;
    pub(crate) fn GetModuleFileNameA(module: usize, buf: *mut u8, len: u32) -> u32;
    pub(crate) fn FreeLibrary(module: usize) -> i32;
    pub(crate) fn GetLastError() -> u32;
    pub(crate) fn SetLastError(code: u32);
    pub(crate) fn RtlAddFunctionTable(table: usize, count: u32, base: u64) -> u8;
    pub(crate) fn CreateThread(attr: usize, stack: usize, start: unsafe extern "system" fn(*mut c_void) -> u32, arg: *mut c_void, flags: u32, id: *mut u32) -> isize;
    pub(crate) fn WaitForSingleObject(h: isize, ms: u32) -> u32;
    pub(crate) fn GetExitCodeThread(h: isize, code: *mut u32) -> i32;
}

pub(crate) fn rd<T: Copy>(addr: usize) -> T {
    unsafe { (addr as *const T).read_unaligned() }
}
pub(crate) fn wr<T: Copy>(addr: usize, v: T) {
    unsafe { (addr as *mut T).write_unaligned(v) }
}

/// FNV-1a, 64 bits: names the bytes of a patch site and the TLS stand-in files.
pub(crate) fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
}

/// An image in memory, mapped by us.
pub(crate) struct Image {
    pub base: usize,
    pub size: usize,
    /// The base its file asks for; relocation is against this.
    pub preferred: usize,
    nt: usize,
}

impl Image {
    /// An image Windows loaded (ours), read in place.
    pub fn at(base: usize) -> Image {
        let nt = base + rd::<u32>(base + 0x3c) as usize;
        Image { base, size: rd::<u32>(nt + 24 + 56) as usize, preferred: base, nt }
    }
    fn opt(&self) -> usize {
        self.nt + 24
    }
    pub fn entry_rva(&self) -> u32 {
        rd(self.opt() + 16)
    }
    pub fn is_dll(&self) -> bool {
        rd::<u16>(self.nt + 4 + 18) & 0x2000 != 0
    }
    pub fn stack_reserve(&self) -> usize {
        rd::<u64>(self.opt() + 72) as usize
    }
    /// Data directory `i` as (rva, size); (0, 0) when absent.
    pub fn dir(&self, i: usize) -> (usize, usize) {
        if i >= rd::<u32>(self.opt() + 108) as usize {
            return (0, 0);
        }
        let p = self.opt() + 112 + 8 * i;
        (rd::<u32>(p) as usize, rd::<u32>(p + 4) as usize)
    }
    /// (rva, virtual size, characteristics) of each section.
    pub fn sections(&self) -> Vec<(usize, usize, u32)> {
        let n = rd::<u16>(self.nt + 6) as usize;
        let first = self.opt() + rd::<u16>(self.nt + 20) as usize;
        (0..n).map(|i| {
            let s = first + 40 * i;
            (rd::<u32>(s + 12) as usize, rd::<u32>(s + 8) as usize, rd::<u32>(s + 36))
        }).collect()
    }
    pub fn headers_size(&self) -> usize {
        rd::<u32>(self.opt() + 60) as usize
    }

    /// Apply base relocations if the image is not at the base its file asks for.
    pub fn relocate(&self) -> Result<usize, String> {
        let delta = self.base.wrapping_sub(self.preferred);
        if delta == 0 {
            return Ok(0);
        }
        let (rva, size) = self.dir(5);
        if rva == 0 {
            return Err("not at its preferred base and has no relocations".into());
        }
        let (mut p, end, mut n) = (self.base + rva, self.base + rva + size, 0);
        while p + 8 <= end {
            let (page, block) = (rd::<u32>(p) as usize, rd::<u32>(p + 4) as usize);
            if block < 8 {
                break;
            }
            for e in (p + 8..p + block).step_by(2) {
                let e: u16 = rd(e);
                let at = self.base + page + (e & 0xfff) as usize;
                match e >> 12 {
                    0 => {}
                    10 => wr(at, rd::<u64>(at).wrapping_add(delta as u64)),
                    3 => wr(at, rd::<u32>(at).wrapping_add(delta as u32)),
                    t => return Err(format!("relocation type {t} not handled")),
                }
                n += 1;
            }
            p += block;
        }
        wr(self.opt() + 24, self.base as u64);
        Ok(n)
    }

    /// Give each section the protection its characteristics ask for.
    pub fn protect(&self) -> Result<(), String> {
        let mut old = 0;
        unsafe { VirtualProtect(self.base, self.headers_size(), PAGE_READONLY, &mut old) };
        for (rva, vsize, ch) in self.sections() {
            let (x, w) = (ch & 0x2000_0000 != 0, ch & 0x8000_0000 != 0);
            let prot = match (x, w) {
                (true, true) => PAGE_EXECUTE_READWRITE,
                (true, false) => PAGE_EXECUTE_READ,
                (false, true) => PAGE_READWRITE,
                (false, false) => PAGE_READONLY,
            };
            if vsize > 0 && unsafe { VirtualProtect(self.base + rva, vsize, prot, &mut old) } == 0 {
                return Err(format!("protect section at +{rva:#x}: error {}", unsafe { GetLastError() }));
            }
        }
        unsafe { FlushInstructionCache(GetCurrentProcess(), self.base, self.size) };
        Ok(())
    }

    /// Hand the image's unwind table to Windows so exceptions and stack walks work in it.
    pub fn register_unwind(&self) -> Result<usize, String> {
        let (rva, size) = self.dir(3);
        let n = size / 12;
        if n > 0 && unsafe { RtlAddFunctionTable(self.base + rva, n as u32, self.base as u64) } == 0 {
            return Err("RtlAddFunctionTable refused".into());
        }
        Ok(n)
    }

    /// An export by name or by "#ordinal". Some(Err(text)) is a forwarder "DLL.Name".
    pub fn export(&self, name: &str) -> Option<Result<usize, String>> {
        let (rva, size) = self.dir(0);
        if rva == 0 {
            return None;
        }
        let d = self.base + rva;
        let (ord_base, nfunc, nnames) = (rd::<u32>(d + 16), rd::<u32>(d + 20) as usize, rd::<u32>(d + 24) as usize);
        let (funcs, names, ords) = (self.base + rd::<u32>(d + 28) as usize, self.base + rd::<u32>(d + 32) as usize, self.base + rd::<u32>(d + 36) as usize);
        let index = if let Some(o) = name.strip_prefix('#') {
            (o.parse::<u32>().ok()?.checked_sub(ord_base)?) as usize
        } else {
            let i = (0..nnames).find(|&i| cstr(self.base + rd::<u32>(names + 4 * i) as usize) == name.as_bytes())?;
            rd::<u16>(ords + 2 * i) as usize
        };
        if index >= nfunc {
            return None;
        }
        let f = rd::<u32>(funcs + 4 * index) as usize;
        if f == 0 {
            return None;
        }
        if f >= rva && f < rva + size {
            return Some(Err(String::from_utf8_lossy(cstr(self.base + f)).into_owned()));
        }
        Some(Ok(self.base + f))
    }

    /// Each import as (dll, name or "#ordinal", address of its IAT slot), in table order.
    pub fn imports(&self) -> Vec<(String, String, usize)> {
        let (rva, _) = self.dir(1);
        let mut out = Vec::new();
        if rva == 0 {
            return out;
        }
        let mut d = self.base + rva;
        loop {
            let (ilt, name, iat) = (rd::<u32>(d) as usize, rd::<u32>(d + 12) as usize, rd::<u32>(d + 16) as usize);
            if name == 0 {
                break;
            }
            let dll = String::from_utf8_lossy(cstr(self.base + name)).into_owned();
            let look = self.base + if ilt != 0 { ilt } else { iat };
            for i in 0.. {
                let t: u64 = rd(look + 8 * i);
                if t == 0 {
                    break;
                }
                let n = if t >> 63 != 0 {
                    format!("#{}", t & 0xffff)
                } else {
                    String::from_utf8_lossy(cstr(self.base + (t & 0x7fff_ffff) as usize + 2)).into_owned()
                };
                out.push((dll.clone(), n, self.base + iat + 8 * i));
            }
            d += 20;
        }
        out
    }

    /// The image's TLS directory: (template start, template end, zero fill, characteristics,
    /// address of its index word, callbacks), all as addresses in memory.
    pub fn tls(&self) -> Option<(usize, usize, u32, u32, usize, Vec<usize>)> {
        let (rva, _) = self.dir(9);
        if rva == 0 {
            return None;
        }
        let d = self.base + rva;
        let mut cbs = Vec::new();
        let list = rd::<u64>(d + 24) as usize;
        if list != 0 {
            for i in 0.. {
                let f: u64 = rd(list + 8 * i);
                if f == 0 {
                    break;
                }
                cbs.push(f as usize);
            }
        }
        Some((rd::<u64>(d) as usize, rd::<u64>(d + 8) as usize, rd(d + 32), rd(d + 36), rd::<u64>(d + 16) as usize, cbs))
    }
}

pub(crate) fn cstr(p: usize) -> &'static [u8] {
    unsafe { std::ffi::CStr::from_ptr(p as *const i8).to_bytes() }
}

/// Place a PE32+ file in memory: at its preferred base when that range is free (reserved
/// before anything else is read), anywhere otherwise. Sections are copied, nothing else is
/// done: relocation, binding and protection come after the patch sites are checked.
pub(crate) fn map_file(path: &Path) -> Result<Image, String> {
    let err = |e: std::io::Error| format!("{}: {e}", path.display());
    let mut head = vec![0u8; 4096];
    let got = std::fs::File::open(path).and_then(|mut f| f.read(&mut head)).map_err(err)?;
    let h = |o: usize, n: usize| head.get(o..o + n).ok_or_else(|| format!("{}: truncated headers", path.display()));
    let e = u32::from_le_bytes(h(0x3c, 4)?.try_into().unwrap()) as usize;
    if got < 64 || &head[..2] != b"MZ" || h(e, 4)? != b"PE\0\0" || h(e + 4, 2)? != [0x64, 0x86] || h(e + 24, 2)? != [0x0b, 0x02] {
        return Err(format!("{}: not an x64 PE32+ image", path.display()));
    }
    let preferred = u64::from_le_bytes(h(e + 48, 8)?.try_into().unwrap()) as usize;
    let size = u32::from_le_bytes(h(e + 80, 4)?.try_into().unwrap()) as usize;

    let mut base = unsafe { VirtualAlloc(preferred, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    if base == 0 {
        let mut mi: MemInfo = unsafe { std::mem::zeroed() };
        unsafe { VirtualQuery(preferred, &mut mi, std::mem::size_of::<MemInfo>()) };
        crate::log!("host: {}: preferred base {preferred:#x} taken (state {:#x}, allocation at {:#x}, size {:#x}); relocating",
            path.display(), mi.state, mi.alloc_base, mi.size);
        base = unsafe { VirtualAlloc(0, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        if base == 0 {
            return Err(format!("{}: cannot allocate {size:#x} bytes", path.display()));
        }
    }
    let data = std::fs::read(path).map_err(err)?;
    let img = Image { base, size, preferred, nt: base + e };
    let hs = u32::from_le_bytes(h(e + 84, 4)?.try_into().unwrap()) as usize;
    let copy = |dst: usize, src: usize, n: usize| -> Result<(), String> {
        let s = data.get(src..src + n).ok_or_else(|| format!("{}: section outside the file", path.display()))?;
        if dst + n > base + size {
            return Err(format!("{}: section outside the image", path.display()));
        }
        unsafe { std::ptr::copy_nonoverlapping(s.as_ptr(), dst as *mut u8, n) };
        Ok(())
    };
    copy(base, 0, hs.min(data.len()))?;
    let nsec = rd::<u16>(img.nt + 6) as usize;
    let first = img.opt() + rd::<u16>(img.nt + 20) as usize;
    for i in 0..nsec {
        let s = first + 40 * i;
        let (vsize, rva, raw, ptr) = (rd::<u32>(s + 8) as usize, rd::<u32>(s + 12) as usize, rd::<u32>(s + 16) as usize, rd::<u32>(s + 20) as usize);
        let n = if vsize == 0 { raw } else { raw.min(vsize) };
        if n > 0 {
            copy(base + rva, ptr, n)?;
        }
    }
    Ok(img)
}

/// A data-only DLL whose TLS directory carries `template`, so that Windows' own loader
/// gives every thread (those alive now and those made later) a block for a mapped image,
/// and keeps it right when other DLLs with TLS load later. Its index is the word at RVA
/// `TLS_INDEX_RVA` once loaded; the template sits at RVA 0x1100.
pub(crate) const TLS_INDEX_RVA: usize = 0x1028;
pub(crate) fn tls_dll(template: &[u8], zero_fill: u32, characteristics: u32) -> Vec<u8> {
    const IB: u64 = 0x1_8000_0000;
    let align = |n: usize, a: usize| (n + a - 1) / a * a;
    let tls_vsize = 0x100 + template.len();
    let tls_raw = align(tls_vsize, 0x200);
    let reloc_rva = 0x1000 + align(tls_vsize, 0x1000);
    let mut f = vec![0u8; 0x200 + tls_raw + 0x200];
    let put = |f: &mut Vec<u8>, at: usize, b: &[u8]| f[at..at + b.len()].copy_from_slice(b);
    put(&mut f, 0, b"MZ");
    put(&mut f, 0x3c, &0x40u32.to_le_bytes());
    put(&mut f, 0x40, b"PE\0\0");
    // File header: x64, two sections, optional header 0xF0, executable | large address | DLL.
    put(&mut f, 0x44, &0x8664u16.to_le_bytes());
    put(&mut f, 0x46, &2u16.to_le_bytes());
    put(&mut f, 0x54, &0xf0u16.to_le_bytes());
    put(&mut f, 0x56, &0x2022u16.to_le_bytes());
    let o = 0x58;
    put(&mut f, o, &0x20bu16.to_le_bytes());
    put(&mut f, o + 24, &IB.to_le_bytes());
    put(&mut f, o + 32, &0x1000u32.to_le_bytes());
    put(&mut f, o + 36, &0x200u32.to_le_bytes());
    put(&mut f, o + 40, &6u16.to_le_bytes());
    put(&mut f, o + 48, &6u16.to_le_bytes());
    put(&mut f, o + 56, &((reloc_rva + 0x1000) as u32).to_le_bytes());
    put(&mut f, o + 60, &0x200u32.to_le_bytes());
    put(&mut f, o + 68, &2u16.to_le_bytes());
    put(&mut f, o + 70, &0x0160u16.to_le_bytes()); // high-entropy VA, dynamic base, NX
    put(&mut f, o + 72, &0x10_0000u64.to_le_bytes());
    put(&mut f, o + 80, &0x1000u64.to_le_bytes());
    put(&mut f, o + 88, &0x10_0000u64.to_le_bytes());
    put(&mut f, o + 96, &0x1000u64.to_le_bytes());
    put(&mut f, o + 108, &16u32.to_le_bytes());
    put(&mut f, o + 112 + 8, &0x1040u32.to_le_bytes());
    put(&mut f, o + 112 + 8 + 4, &40u32.to_le_bytes());
    put(&mut f, o + 112 + 8 * 5, &(reloc_rva as u32).to_le_bytes());
    put(&mut f, o + 112 + 8 * 5 + 4, &16u32.to_le_bytes());
    put(&mut f, o + 112 + 8 * 9, &0x1000u32.to_le_bytes());
    put(&mut f, o + 112 + 8 * 9 + 4, &0x28u32.to_le_bytes());
    let s = o + 0xf0;
    for (i, (name, vsize, rva, raw, ptr, ch)) in [
        (*b".tls\0\0\0\0", tls_vsize, 0x1000, tls_raw, 0x200, 0xc000_0040u32),
        (*b".reloc\0\0", 16, reloc_rva, 0x200, 0x200 + tls_raw, 0x4200_0040),
    ].into_iter().enumerate() {
        let h = s + 40 * i;
        put(&mut f, h, &name);
        put(&mut f, h + 8, &(vsize as u32).to_le_bytes());
        put(&mut f, h + 12, &(rva as u32).to_le_bytes());
        put(&mut f, h + 16, &(raw as u32).to_le_bytes());
        put(&mut f, h + 20, &(ptr as u32).to_le_bytes());
        put(&mut f, h + 36, &ch.to_le_bytes());
    }
    // The TLS directory, its index word and the template.
    let t = 0x200;
    put(&mut f, t, &(IB + 0x1100).to_le_bytes());
    put(&mut f, t + 8, &(IB + 0x1100 + template.len() as u64).to_le_bytes());
    put(&mut f, t + 16, &(IB + TLS_INDEX_RVA as u64).to_le_bytes());
    put(&mut f, t + 32, &zero_fill.to_le_bytes());
    put(&mut f, t + 36, &characteristics.to_le_bytes());
    put(&mut f, t + 0x28, &u32::MAX.to_le_bytes()); // the loader writes the index here
    // Windows' loader gives TLS slots only to DLLs that import something (measured on this
    // PC: the same file without an import was mapped and its TLS ignored), so it imports one
    // harmless function: descriptor at 0x40, lookup and address tables at 0x80 and 0x90.
    put(&mut f, t + 0x40, &0x1080u32.to_le_bytes());
    put(&mut f, t + 0x4c, &0x10a0u32.to_le_bytes());
    put(&mut f, t + 0x50, &0x1090u32.to_le_bytes());
    put(&mut f, t + 0x80, &0x10b0u64.to_le_bytes());
    put(&mut f, t + 0x90, &0x10b0u64.to_le_bytes());
    put(&mut f, t + 0xa0, b"kernel32.dll ");
    put(&mut f, t + 0xb2, b"GetTickCount ");
    put(&mut f, t + 0x100, template);
    // One relocation block: the three addresses in the TLS directory.
    let r = 0x200 + tls_raw;
    put(&mut f, r, &0x1000u32.to_le_bytes());
    put(&mut f, r + 4, &16u32.to_le_bytes());
    for (i, off) in [0u16, 8, 16].into_iter().enumerate() {
        put(&mut f, r + 8 + 2 * i, &(0xa000 | off).to_le_bytes());
    }
    f
}
