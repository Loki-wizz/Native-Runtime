//! Lane A: the kit round-trip proof. For a shader we write (known source), the platform's own
//! compiler (KIT_DXC) makes the console container, the conversion engine (xlate) translates it,
//! the PC compiler compiles the same source, and both run on WARP (the software renderer) from
//! the same inputs; their outputs are compared. A folder of `.hlsl` in (KIT_ROUNDTRIP, default
//! the kit's work folder `lanea`; subfolders by stage), a table out (`results.tsv` there, and
//! printed): construct, agrees / within ulps / disagrees / translator refused. Nothing of the kit
//! or its output enters the tree. Run with `--ignored --nocapture`.
//!
//! Each source's first line is `// construct: <what it proves>`. The inputs are fixed by the
//! harness: every table descriptor is a raw buffer of 64 KiB (an SRV holds a pattern of floats
//! in [0, 1) and small integers, alternating dwords; a UAV starts zeroed), root constants are
//! 3, 5, 7, 11, ... A table holds one descriptor (more is reported as not in the harness yet).
//! Compute only so far; the other stages are named in the table as not in the harness yet.
//!
//! The two sides are bound by their own contracts: the PC program by its `[RootSignature]`
//! (taken from the PC compiler's container), the engine's program by xlate's (emit/mod.rs: the
//! console's user registers as root constants at b0 in the user-data space, a table's user
//! register the byte offset of its first descriptor in the view heap, 0x8000 (t + 1) for view
//! table t, its descriptors at heap slot 1024 (t + 1) + dword / 8), with the user registers the
//! kit compiler's listing names (`rootsig_layout`: each parameter's user register).

use std::ffi::c_void;
use std::path::{Path, PathBuf};
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D::{ID3DBlob, D3D_FEATURE_LEVEL_11_0};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;

const SIZE: usize = 1 << 16;
const SLOTS: u32 = 8192;
const ULPS: u32 = 4;

fn work() -> PathBuf {
    std::env::var("KIT_ROUNDTRIP").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from(r"C:\Claude\tools\gdkx\2026.10\work\lanea"))
}

/// KIT_DEVICE=card: the run is on the card, not WARP.
fn card() -> bool {
    std::env::var("KIT_DEVICE").as_deref() == Ok("card")
}

fn kit_dxc() -> PathBuf {
    std::env::var("KIT_DXC").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from(r"C:\Claude\tools\gdkx\2026.10\gxdk\Microsoft GDK\261000\GXDK\bin\Scarlett\dxc.exe"))
}

/// One parameter of the root signature as the kit compiler laid it out: its kind (table or
/// root constants), its user register, and for a table the resource it holds (UAV or SRV).
#[derive(Debug, Clone)]
struct Slot {
    table: bool,
    user: u32,
    regs: u32,
    uav: bool,
}

/// `name: value` in a listing block.
fn field(body: &str, name: &str) -> Option<String> {
    body.lines().find_map(|l| l.trim_start_matches([';', ' ']).strip_prefix(&format!("{name}:")).map(|v| v.trim().to_string()))
}

/// The root signature's parameters by slot, from the kit compiler's listing.
fn slots(lst: &str) -> Result<Vec<Slot>, String> {
    let block = |p: &str| p[..p.find('}').unwrap_or(p.len())].to_string();
    let used: Vec<(u32, String)> = lst.split("used_resource[").skip(1).map(block).map(|b| (field(&b, "orig_rootsig_slot_id").and_then(|v| v.parse().ok()).unwrap_or(u32::MAX), field(&b, "resource_type").unwrap_or_default())).collect();
    let mut out: Vec<(u32, Slot)> = vec![];
    for b in lst.split("rootsig_layout[").skip(1).map(block) {
        let ty = field(&b, "root_type").unwrap_or_default();
        let slot: u32 = field(&b, "orig_rootsig_slot_id").and_then(|v| v.parse().ok()).ok_or("a layout row without its slot")?;
        let user: u32 = field(&b, "allocated_offset").and_then(|v| v.parse().ok()).ok_or("a layout row without its user register")?;
        let regs: u32 = field(&b, "num_user_regs").and_then(|v| v.parse().ok()).unwrap_or(1);
        if field(&b, "table_offset_dwords").is_some_and(|v| v != "0") {
            return Err("a table of more than one descriptor (not in the harness yet)".into());
        }
        let s = match ty.as_str() {
            "DX12_DESCRIPTOR_TABLE_RANGE" => {
                let kinds: Vec<&String> = used.iter().filter(|u| u.0 == slot).map(|u| &u.1).collect();
                if kinds.len() > 1 {
                    return Err("a table of more than one descriptor (not in the harness yet)".into());
                }
                Slot { table: true, user, regs, uav: kinds.first().is_some_and(|k| k.contains("UAV")) }
            }
            "DX12_ROOT_CONSTANT" => Slot { table: false, user, regs, uav: false },
            t => return Err(format!("a root parameter of kind {t} (not in the harness yet)")),
        };
        if !out.iter().any(|(k, _)| *k == slot) {
            out.push((slot, s));
        }
    }
    out.sort_by_key(|x| x.0);
    Ok(out.into_iter().map(|x| x.1).collect())
}

/// The SRV pattern: float dwords in [0, 1) at even indices, small integers at odd ones.
fn pattern(n: usize) -> Vec<u8> {
    (0..SIZE / 4 as usize).flat_map(|k| if k % 2 == 0 { (((k as u32 * 7 + n as u32 * 13) % 97) as f32 / 97.0 + 0.003).to_bits() } else { 1 + (k as u32 * 37 + n as u32 * 11) % 61 }.to_le_bytes()).collect()
}

struct Warp {
    dev: ID3D12Device,
    queue: ID3D12CommandQueue,
    alloc: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    value: u64,
    views: ID3D12DescriptorHeap,
    samplers: ID3D12DescriptorHeap,
}

impl Warp {
    fn new() -> Warp {
        unsafe {
            let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            // KIT_DEVICE=card: the first hardware adapter (for the orchestrator, under its card
            // run: programs that need a wave width WARP lacks); else WARP.
            let a: IDXGIAdapter1 = if card() {
                (0..).map_while(|i| f.EnumAdapters1(i).ok()).find(|a| a.GetDesc1().is_ok_and(|d| d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0)).expect("no hardware adapter")
            } else {
                f.EnumWarpAdapter().unwrap()
            };
            // The debug layer names why a pipeline or a list is refused.
            let mut d: Option<ID3D12Debug> = None;
            if D3D12GetDebugInterface(&mut d).is_ok() {
                d.unwrap().EnableDebugLayer();
            }
            let mut dev: Option<ID3D12Device> = None;
            D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_11_0, &mut dev).unwrap();
            let dev = dev.unwrap();
            let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
            let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let heap = |ty, n| -> ID3D12DescriptorHeap { dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: ty, NumDescriptors: n, Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, NodeMask: 0 }).unwrap() };
            let views = heap(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, SLOTS);
            let samplers = heap(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, 16);
            Warp { dev, queue, alloc, list, fence, value: 0, views, samplers }
        }
    }

    /// A CPU-visible buffer holding `bytes`: (resource, its mapping).
    fn buffer(&self, bytes: &[u8], uav: bool) -> (ID3D12Resource, *mut u8) {
        unsafe {
            let hp = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_CUSTOM, CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, MemoryPoolPreference: D3D12_MEMORY_POOL_L0, ..Default::default() };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: bytes.len() as u64,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
                ..Default::default()
            };
            let mut r: Option<ID3D12Resource> = None;
            self.dev.CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r).unwrap();
            let r = r.unwrap();
            let mut p = std::ptr::null_mut();
            r.Map(0, None, Some(&mut p)).unwrap();
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), p as *mut u8, bytes.len());
            (r, p as *mut u8)
        }
    }

    fn step(&self) -> usize {
        unsafe { self.dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize }
    }

    /// A raw view of `r` at heap slot `s`.
    fn raw_view(&self, r: &ID3D12Resource, s: u32, uav: bool) {
        let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: unsafe { self.views.GetCPUDescriptorHandleForHeapStart() }.ptr + s as usize * self.step() };
        unsafe {
            if uav {
                let d = D3D12_UNORDERED_ACCESS_VIEW_DESC { Format: DXGI_FORMAT_R32_TYPELESS, ViewDimension: D3D12_UAV_DIMENSION_BUFFER, Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Buffer: D3D12_BUFFER_UAV { FirstElement: 0, NumElements: (SIZE / 4) as u32, StructureByteStride: 0, CounterOffsetInBytes: 0, Flags: D3D12_BUFFER_UAV_FLAG_RAW } } };
                self.dev.CreateUnorderedAccessView(r, None, Some(&d), at);
            } else {
                let d = D3D12_SHADER_RESOURCE_VIEW_DESC { Format: DXGI_FORMAT_R32_TYPELESS, ViewDimension: D3D12_SRV_DIMENSION_BUFFER, Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Buffer: D3D12_BUFFER_SRV { FirstElement: 0, NumElements: (SIZE / 4) as u32, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW } } };
                self.dev.CreateShaderResourceView(r, Some(&d), at);
            }
        }
    }

    fn gpu(&self, s: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        D3D12_GPU_DESCRIPTOR_HANDLE { ptr: unsafe { self.views.GetGPUDescriptorHandleForHeapStart() }.ptr + (s as usize * self.step()) as u64 }
    }

    fn wait(&mut self) -> Result<(), String> {
        unsafe {
            self.list.Close().map_err(|e| format!("list: {e}"))?;
            self.queue.ExecuteCommandLists(&[Some(self.list.cast().unwrap())]);
            self.value += 1;
            self.queue.Signal(&self.fence, self.value).unwrap();
            while self.fence.GetCompletedValue() < self.value {
                if self.dev.GetDeviceRemovedReason().is_err() {
                    return Err(format!("device removed: {:?}", self.dev.GetDeviceRemovedReason()));
                }
                std::thread::yield_now();
            }
            self.alloc.Reset().unwrap();
            self.list.Reset(&self.alloc, None).unwrap();
            Ok(())
        }
    }

    /// One dispatch of `pso` with `root`; `set` binds the root arguments. The UAV buffers'
    /// contents afterwards, by table order.
    fn run(&mut self, root: &ID3D12RootSignature, pso: &ID3D12PipelineState, slots: &[Slot], set: impl Fn(&Self, &[u32]), table_slot: impl Fn(usize) -> u32) -> Result<Vec<Vec<u8>>, String> {
        let mut keep = vec![];
        let mut uavs = vec![];
        let mut tables = vec![];
        for (t, s) in slots.iter().filter(|s| s.table).enumerate() {
            let bytes = if s.uav { vec![0u8; SIZE] } else { pattern(t) };
            let (r, p) = self.buffer(&bytes, s.uav);
            let at = table_slot(t);
            self.raw_view(&r, at, s.uav);
            if s.uav {
                uavs.push(p);
            }
            tables.push(at);
            keep.push(r);
        }
        unsafe {
            self.list.SetDescriptorHeaps(&[Some(self.views.clone()), Some(self.samplers.clone())]);
            self.list.SetComputeRootSignature(root);
            self.list.SetPipelineState(pso);
        }
        set(self, &tables);
        unsafe { self.list.Dispatch(1, 1, 1) };
        self.wait()?;
        let out = uavs.iter().map(|&p| unsafe { std::slice::from_raw_parts(p, SIZE) }.to_vec()).collect();
        drop(keep);
        Ok(out)
    }
}

/// The debug layer's errors since the last call.
fn messages(dev: &ID3D12Device) -> String {
    unsafe {
        let Ok(q) = dev.cast::<ID3D12InfoQueue>() else { return String::new() };
        let mut out = vec![];
        for i in 0..q.GetNumStoredMessages() {
            let mut n = 0;
            let _ = q.GetMessage(i, None, &mut n);
            let mut buf = vec![0u64; n.div_ceil(8)];
            let m = buf.as_mut_ptr() as *mut D3D12_MESSAGE;
            if q.GetMessage(i, Some(m), &mut n).is_ok() && (*m).Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0 {
                out.push(String::from_utf8_lossy(std::slice::from_raw_parts((*m).pDescription as *const u8, (*m).DescriptionByteLength.saturating_sub(1))).into_owned());
            }
        }
        q.ClearStoredMessages();
        out.join(" | ")
    }
}

fn root_from(dev: &ID3D12Device, blob: &[u8]) -> Result<ID3D12RootSignature, String> {
    unsafe { dev.CreateRootSignature(0, blob) }.map_err(|e| format!("root signature: {e}"))
}

fn pipeline(dev: &ID3D12Device, root: &ID3D12RootSignature, cs: &[u8]) -> Result<ID3D12PipelineState, String> {
    let pd = D3D12_COMPUTE_PIPELINE_STATE_DESC { pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())), CS: D3D12_SHADER_BYTECODE { pShaderBytecode: cs.as_ptr() as *const c_void, BytecodeLength: cs.len() }, ..Default::default() };
    let pso = unsafe { dev.CreateComputePipelineState(&pd) };
    drop(std::mem::ManuallyDrop::into_inner(pd.pRootSignature));
    pso.map_err(|e| format!("pipeline refused: {e} {}", messages(dev)))
}

/// The root constants' values: 3, 5, 7, 11, 13, ...
fn constants(n: u32) -> Vec<u32> {
    (2u32..).filter(|k| (2..*k).all(|d| k % d != 0)).skip(1).take(n as usize).collect()
}

/// The PC program on WARP, bound by its own root signature.
fn on_pc(w: &mut Warp, dxil: &[u8], slots: &[Slot]) -> Result<Vec<Vec<u8>>, String> {
    let root = root_from(&w.dev, dxil)?;
    let pso = pipeline(&w.dev, &root, dxil)?;
    w.run(&root, &pso, slots, |w, tables| {
        let mut t = 0;
        for (p, s) in slots.iter().enumerate() {
            unsafe {
                if s.table {
                    w.list.SetComputeRootDescriptorTable(p as u32, w.gpu(tables[t]));
                    t += 1;
                } else {
                    let c = constants(s.regs);
                    w.list.SetComputeRoot32BitConstants(p as u32, s.regs, c.as_ptr() as *const c_void, 0);
                }
            }
        }
    }, |t| 64 + t as u32)
}

/// The engine's program on WARP, bound by xlate's contract.
fn on_engine(w: &mut Warp, hs: &xlate::emit::HostShader, slots: &[Slot], shift: u32) -> Result<Vec<Vec<u8>>, String> {
    if !hs.root_cbvs.is_empty() || !hs.root_srvs.is_empty() || !hs.root_uavs.is_empty() {
        return Err("the engine's program takes root views (not in the harness yet)".into());
    }
    let n_user = hs.user_data_dwords().max(1);
    let mut user = vec![0u32; n_user as usize];
    let mut t = 0u32;
    for s in slots {
        let vals = if s.table {
            t += 1;
            vec![0x8000 * t]
        } else {
            constants(s.regs).into_iter().map(|c| c + shift).collect()
        };
        for (k, v) in vals.into_iter().enumerate() {
            if let Some(u) = user.get_mut(s.user as usize + k) {
                *u = v;
            }
        }
    }
    let root = unsafe {
        let params = [D3D12_ROOT_PARAMETER { ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS, Anonymous: D3D12_ROOT_PARAMETER_0 { Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: xlate::emit::USER_DATA_SPACE, Num32BitValues: n_user } }, ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL }];
        let flags = D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED;
        if !hs.static_samplers.is_empty() {
            return Err("the engine's program takes static samplers (not in the harness yet)".into());
        }
        let desc = D3D12_ROOT_SIGNATURE_DESC { NumParameters: 1, pParameters: params.as_ptr(), NumStaticSamplers: 0, pStaticSamplers: std::ptr::null(), Flags: flags };
        let mut blob: Option<ID3DBlob> = None;
        D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None).map_err(|e| format!("root signature: {e}"))?;
        let blob = blob.unwrap();
        root_from(&w.dev, std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize()))?
    };
    let pso = pipeline(&w.dev, &root, &hs.dxil)?;
    w.run(&root, &pso, slots, |w, _| unsafe { w.list.SetComputeRoot32BitConstants(0, n_user, user.as_ptr() as *const c_void, 0) }, |t| 1024 * (t as u32 + 1))
}

/// The console's own result: the kit compiler's code on the reference executor (one thread
/// group), from the same inputs in the engine contract's memory plan (lane E's compute check,
/// `inputs` with `heap`): table t at 0x8000 (t + 1) holding a raw buffer descriptor (V#) over
/// its buffer, the user registers as the engine gets them, s0..s3 a zero page.
fn on_console(container: &[u8], listing: &str, slots: &[Slot]) -> Result<Vec<Vec<u8>>, String> {
    use shader::reference::{group, Memory};
    let c = xlate::Container::parse(container).map_err(|e| e.to_string())?;
    let part = c.part(xlate::FourCC::DXIL).ok_or("no DXIL part")?;
    let code = xlate::native::native_programs(part.data).map_err(|e| e.to_string())?.into_iter().find(|n| n.stage == xlate::native::HwStage::Cs).ok_or("no compute code")?.code;
    let code = shader::isa::decode(&code).map_err(|e| format!("decode: {e:?}"))?;
    let num = |n: &str| field(listing, n).and_then(|v| v.split_whitespace().next().and_then(|x| x.parse::<u32>().ok()));
    let rsrc2 = num("reg_compute_pgm_rsrc2").ok_or("no compute resource word")?;
    let lanes = if num("enable_wave32") == Some(1) { 32 } else { 64 };
    let nt = [num("num_thread_x").unwrap_or(1), num("num_thread_y").unwrap_or(1), num("num_thread_z").unwrap_or(1)];
    let mut mem = Memory::default();
    // As many user registers as the program takes (the resource word's count).
    let mut user = vec![0u32; (rsrc2 >> 1 & 31) as usize];
    mem.map(0xe000_0000, vec![0; SIZE]);
    for r in [0, 2] {
        if let Some(u) = user.get_mut(r) {
            *u = 0xe000_0000;
        }
    }
    let mut uavs = vec![];
    let mut t = 0u64;
    for s in slots {
        if s.table {
            t += 1;
            let at = 0x100_0000 * t;
            let bytes = if s.uav { vec![0u8; SIZE] } else { pattern(t as usize - 1) };
            mem.map(at, bytes);
            if s.uav {
                uavs.push(at);
            }
            let d = [at as u32, (at >> 32) as u32 & 0xffff, SIZE as u32, 4 | 5 << 3 | 6 << 6 | 7 << 9 | 22 << 12 | 3 << 28];
            let mut table = vec![0u8; 0x8000];
            for (k, x) in d.iter().enumerate() {
                table[4 * k..4 * k + 4].copy_from_slice(&x.to_le_bytes());
            }
            mem.map(0x8000 * t, table);
            if let Some(u) = user.get_mut(s.user as usize) {
                *u = (0x8000 * t) as u32;
            }
        } else {
            for (k, v) in constants(s.regs).into_iter().enumerate() {
                if let Some(u) = user.get_mut(s.user as usize + k) {
                    *u = v;
                }
            }
        }
    }
    let waves = group::compute_waves(rsrc2, lanes, nt, [0; 3], &user)?;
    let g = group::run_group(&code, waves, (rsrc2 >> 15 & 0x1ff) as usize * 512, mem, 5_000_000)?;
    Ok(uavs.iter().map(|&a| (0..SIZE as u64 / 4).flat_map(|k| g.mem.dword(a + 4 * k).unwrap_or(0).to_le_bytes()).collect()).collect())
}

/// A comparison's words: "" when the same, else (detail, within ulps).
fn judged(who: &str, a: &[Vec<u8>], b: &[Vec<u8>]) -> Option<(String, bool)> {
    let (first, n, u) = compare_as(who, a, b);
    first.map(|d| (format!("{d} ({n} dwords{})", if u == u32::MAX { String::new() } else { format!(", at most {u} ulps") }), u <= ULPS))
}

/// (first difference, dwords differing, widest ulp distance; u32::MAX: not two same-signed
/// finite floats) between the two sides' UAVs.
fn compare(pc: &[Vec<u8>], engine: &[Vec<u8>]) -> (Option<String>, usize, u32) {
    compare_as("PC", pc, engine)
}

fn compare_as(who: &str, pc: &[Vec<u8>], engine: &[Vec<u8>]) -> (Option<String>, usize, u32) {
    let (mut first, mut n, mut widest) = (None, 0, 0u32);
    for (u, (a, b)) in pc.iter().zip(engine).enumerate() {
        for (k, (x, y)) in a.chunks(4).zip(b.chunks(4)).enumerate() {
            let (x, y) = (u32::from_le_bytes(x.try_into().unwrap()), u32::from_le_bytes(y.try_into().unwrap()));
            if x != y {
                first.get_or_insert_with(|| format!("UAV {u} dword {k}: {who} {x:#010x}, engine {y:#010x}"));
                n += 1;
                let finite = |v: u32| v >> 23 & 0xff != 0xff;
                widest = widest.max(if x >> 31 == y >> 31 && finite(x) && finite(y) { x.abs_diff(y) } else { u32::MAX });
            }
        }
    }
    (first, n, widest)
}

/// One source through the round trip: (verdict, detail).
fn one(w: &mut Warp, pc_dxc: &shader::dxc::Dxc, path: &Path, stage: &str) -> (String, String) {
    let profile = match stage {
        "cs" => "cs_6_6",
        _ => return ("not in the harness yet".into(), format!("stage {stage}")),
    };
    let text = std::fs::read_to_string(path).unwrap_or_default();
    let bin = path.with_extension("bin");
    let lst = path.with_extension("lst");
    let out = std::process::Command::new(kit_dxc()).args(["-T", profile, "-E", "main"]).arg(path).arg("-Fo").arg(&bin).arg("-Fc").arg(&lst).output();
    match out {
        Ok(o) if o.status.success() => {}
        Ok(o) => return ("kit compiler refused".into(), String::from_utf8_lossy(&o.stderr).lines().next().unwrap_or("").to_string()),
        Err(e) => return ("kit compiler refused".into(), e.to_string()),
    }
    let (Ok(container), Ok(listing)) = (std::fs::read(&bin), std::fs::read_to_string(&lst)) else { return ("kit compiler refused".into(), "no output".into()) };
    let slots = match slots(&listing) {
        Ok(s) => s,
        Err(e) => return ("not in the harness yet".into(), e),
    };
    let hs = match std::panic::catch_unwind(|| xlate::emit::translate(&container)) {
        Ok(Ok(h)) => h,
        Ok(Err(e)) => return ("translator refused".into(), e.to_string()),
        Err(_) => return ("translator refused".into(), "translator panic".into()),
    };
    // A `<name>.ref.hlsl` beside the source is what the PC side runs instead: the construct's
    // meaning written without it, where the PC cannot run it as it is (a wave width the PC
    // device does not have).
    let pc_text = std::fs::read_to_string(path.with_extension("ref.hlsl")).unwrap_or(text);
    let pc = match pc_dxc.compile(&pc_text, profile, &["-HV", "2021"]) {
        Ok(d) => d,
        Err(e) => return ("PC compiler refused".into(), e.lines().next().unwrap_or("").to_string()),
    };
    let a = match on_pc(w, &pc, &slots) {
        Ok(x) => x,
        Err(e) if e.contains("maximum wave lane count for device is") => return ("card only".into(), "the PC program needs a wave width WARP lacks (run with KIT_DEVICE=card)".into()),
        Err(e) => return ("PC side did not run".into(), e),
    };
    let b = match on_engine(w, &hs, &slots, 0) {
        Ok(x) => x,
        Err(e) if e.contains("not in the harness yet") => return ("not in the harness yet".into(), e),
        Err(e) if e.contains("maximum wave lane count for device is") => return ("card only".into(), format!("the engine's program needs a wave width WARP lacks (run with KIT_DEVICE=card): {}", e.split("CreateComputeShader: ").nth(1).unwrap_or(&e).split('.').next().unwrap_or(""))),
        Err(e) => return ("engine side did not run".into(), e),
    };
    if a.iter().all(|u| u.iter().all(|&x| x == 0)) {
        return ("writes nothing".into(), "the PC side's UAVs are all zero: the construct is not exercised".into());
    }
    // The console's own result is the target; the PC compile of the same source is the second
    // judge (where the console's arithmetic differs from the PC's, the engine is meant to follow
    // the console).
    let console = on_console(&container, &listing, &slots);
    let vs_pc = judged("PC", &a, &b);
    if vs_pc.is_some() {
        // Both sides' UAVs beside the source, for the owning lane to read.
        let _ = std::fs::write(path.with_extension("pc.out"), a.concat());
        let _ = std::fs::write(path.with_extension("engine.out"), b.concat());
    }
    let pc_words = |v: &Option<(String, bool)>| match v {
        None => "the PC agrees".to_string(),
        Some((d, true)) => format!("the PC within {ULPS} ulps: {d}"),
        Some((d, false)) => format!("the PC differs: {d}"),
    };
    match console {
        Ok(c) => {
            if let Some(_) = judged("console", &c, &b) {
                let _ = std::fs::write(path.with_extension("console.out"), c.concat());
                let _ = std::fs::write(path.with_extension("pc.out"), a.concat());
                let _ = std::fs::write(path.with_extension("engine.out"), b.concat());
            }
            match (judged("console", &c, &b), &vs_pc) {
                (None, None) => ("agrees".into(), "with the console and the PC".into()),
                (None, v) => ("matches the console".into(), pc_words(v)),
                (Some((d, true)), v) => (format!("within {ULPS} ulps of the console"), format!("{d}; {}", pc_words(v))),
                (Some((d, false)), v) => ("disagrees with the console".into(), format!("{d}; {}", pc_words(v))),
            }
        }
        Err(e) => match vs_pc {
            None => ("agrees with the PC".into(), format!("(the console's reference did not run: {e})")),
            Some((d, true)) => (format!("within {ULPS} ulps of the PC"), format!("{d} (the console's reference did not run: {e})")),
            Some((d, false)) => ("disagrees with the PC".into(), format!("{d} (the console's reference did not run: {e})")),
        },
    }
}

#[test]
#[ignore]
fn kit_round_trip() {
    let card_run = host::paths::sites_dir().parent().map(|p| p.join("CARD-RUN"));
    if let Some(c) = card_run.filter(|c| c.exists() && !card()) {
        eprintln!("SKIPPED: {} exists (a card run holds the machine; no software-renderer job meanwhile)", c.display());
        return;
    }
    let dir = work();
    let mut files: Vec<(String, PathBuf)> = vec![];
    for stage in ["cs", "ps", "vs", "ms", "gs", "rt"] {
        let Ok(rd) = std::fs::read_dir(dir.join(stage)) else { continue };
        let mut v: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|x| x == "hlsl") && !p.to_string_lossy().ends_with(".ref.hlsl")).collect();
        v.sort();
        files.extend(v.into_iter().map(|p| (stage.to_string(), p)));
    }
    assert!(!files.is_empty(), "no .hlsl under {}", dir.display());
    // Translated as the engine cache is (its index's header: max_wave=32, the RTX 3080's).
    xlate::emit::set_host_max_wave(32);
    let pc_dxc = shader::dxc::Dxc::new().unwrap();
    let mut w = Warp::new();
    let mut rows = vec![];
    let mut totals: std::collections::BTreeMap<String, usize> = Default::default();
    for (stage, path) in &files {
        let construct = std::fs::read_to_string(path).unwrap_or_default().lines().next().and_then(|l| l.strip_prefix("// construct:")).map(|c| c.trim().to_string()).unwrap_or_default();
        let (verdict, detail) = one(&mut w, &pc_dxc, path, stage);
        let name = path.file_stem().unwrap().to_string_lossy().to_string();
        eprintln!("{stage}/{name}: {verdict}{}  [{construct}]", if detail.is_empty() { String::new() } else { format!(": {detail}") });
        *totals.entry(verdict.clone()).or_default() += 1;
        rows.push(format!("{stage}\t{name}\t{construct}\t{verdict}\t{detail}"));
    }
    let t: Vec<String> = totals.iter().map(|(k, v)| format!("{v} {k}")).collect();
    eprintln!("kit round trip over {} sources: {}", files.len(), t.join(", "));
    std::fs::write(dir.join(if card() { "results-card.tsv" } else { "results.tsv" }), format!("stage\tsource\tconstruct\tverdict\tdetail\n{}\n", rows.join("\n"))).unwrap();
}
