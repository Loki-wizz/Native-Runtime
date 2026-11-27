//! The core: the console builder's work done as Direct3D 12 builds on the real device and list.
//! Every structure is ours, keyed by the game's destination address; nothing is written there.

use std::collections::BTreeMap;
use std::ffi::c_void;

use windows::core::{s, HRESULT};
use windows::Win32::Foundation::E_INVALIDARG;
use windows::Win32::Graphics::Direct3D::{Fxc::D3DCompile, ID3DBlob};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

static BUILDS: host::Counter = host::Counter::new("rt: builds");
static REFITS: host::Counter = host::Counter::new("rt: refits");
static REFIT_REBUILT: host::Counter = host::Counter::new("rt: refit made a full build (source missing or not updatable)");
static FLAGS_DROPPED: host::Counter = host::Counter::new("rt: build flags outside Direct3D 12 dropped");
static STREAMS: host::Counter = host::Counter::new("rt: console builder tuning streams ignored");
static POST_DEST_MISSING: host::Counter = host::Counter::new("rt: postbuild destination has no home");
static POST_TYPE_IGNORED: host::Counter = host::Counter::new("rt: postbuild type not answered");
static GEOM_MISSING: host::Counter = host::Counter::new("rt: geometry address has no home (geometry left empty)");
static INST_SRC_MISSING: host::Counter = host::Counter::new("rt: instance descriptions have no home");
static INST_LAYOUT: host::Counter = host::Counter::new("rt: instance array of pointers not answered");
static INST_NOT_FOUND: host::Counter = host::Counter::new("rt: instances naming a structure we never built");
static COPIES: host::Counter = host::Counter::new("rt: compaction copies");
static COPY_MODE: host::Counter = host::Counter::new("rt: copy mode not answered (console builder ignores it too)");
static COPY_SRC_MISSING: host::Counter = host::Counter::new("rt: copy source never built");
static COMPACT_NOT_READY: host::Counter = host::Counter::new("rt: compacted size not ready (copy sized as source)");
static REHYD_FOUND: host::Counter = host::Counter::new("rt: rehydrates whose geometry was found");
static REHYD_MISSING: host::Counter = host::Counter::new("rt: rehydrates whose geometry was not found");
// exe: X-87 needs a run: does the description beside a stored blob carry live geometry?
static REHYD_GEOM_PTR: host::Counter = host::Counter::new("rt: rehydrate bottom levels with a geometry pointer");
static REHYD_VB: host::Counter = host::Counter::new("rt: rehydrate bottom levels whose first vertex address is not 0");
static REHYD_IB: host::Counter = host::Counter::new("rt: rehydrate bottom levels whose first index address is not 0");
static EVICTED: host::Counter = host::Counter::new("rt: structures evicted by a new one over their range");
static GROWTH: host::Counter = host::Counter::new("rt: buffer growth");

const PERFORM_UPDATE: i32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0;
const ALLOW_UPDATE: i32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0;
const ALLOW_COMPACTION: i32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION.0;
const FAST_TRACE: i32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0;
const FAST_BUILD: i32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD.0;
static ROLE: host::Counter = host::Counter::new("rt: build flags chosen by role (VICTORY_RT_ROLE_FLAGS)");

/// Plan 16A, build choices by role, off unless `VICTORY_RT_ROLE_FLAGS` is set (gate 6 measures
/// it): a bottom level the game refits is built for fast tracing; top levels, rebuilt every
/// frame, for fast tracing (`trace`, the default when on) or fast building (`build`). The same
/// rule applies to the refit as to its build, so their flags stay equal as updates require.
/// Compaction stays the game's own (it copies what it never refits).
fn role_flags(flags: i32, tlas: bool) -> i32 {
    static MODE: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let Some(mode) = MODE.get_or_init(|| std::env::var("VICTORY_RT_ROLE_FLAGS").ok()) else { return flags };
    let speed = if tlas && mode == "build" { FAST_BUILD } else { FAST_TRACE };
    let out = if tlas || flags & ALLOW_UPDATE != 0 { flags & !(FAST_TRACE | FAST_BUILD) | speed } else { flags };
    if out != flags {
        ROLE.hit();
    }
    out
}

/// The six build flags of Direct3D 12 ray tracing tier 1.1.
const BUILD_FLAGS: i32 = 0x3f;
const ALIGN: u64 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT as u64;

// exe: X-82 (0x50 stride, postbuild count and records), X-86 and X-88 (the callers fill the
// standard parts); the tuning stream at +0x40 is request F-01's own reading (inferred).
/// The console's batched build description (0x50 bytes): the standard build description, the
/// postbuild requests of the standard build call, then the console builder's tuning stream
/// (records of build quality hints with no meaning for a PC driver).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BatchedDesc2 {
    pub desc: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC,
    pub num_postbuild: u32,
    pub postbuild: *const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC,
    pub stream_bytes: u64,
    pub stream: *const u8,
}

/// Where the game's bytes live on the card: (game address, byte count) to the real GPU address.
/// The call is also the bind: the owner of the home may send arrived bytes to the card here.
pub type Home<'a> = &'a dyn Fn(u64, u64) -> Option<u64>;

fn index_bytes(f: DXGI_FORMAT) -> u64 {
    if f == DXGI_FORMAT_R16_UINT { 2 } else { 4 }
}

/// One entry of the per-geometry table (48 bytes), the game's own values from its description.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct GeometryEntry {
    pub vertex_buffer: u64,
    pub vertex_stride: u32,
    pub vertex_format: u32,
    pub index_buffer: u64,
    pub index_format: u32,
    pub vertex_count: u32,
    pub index_count: u32,
    pub flags: u32,
    pub transform: u64,
}
/// Per-instance table entry: the game's 64-byte instance description, then the geometry base of
/// its structure and whether we found it.
pub const INSTANCE_ENTRY: u64 = 80;

struct Structure {
    buf: ID3D12Resource,
    va: u64,
    /// Our buffer's capacity.
    size: u64,
    /// The game's range we know it reserved at the key (what it was told), for eviction.
    span: u64,
    tlas: bool,
    updatable: bool,
    geom: (u32, u32),
    /// Top level: our instance descriptions and the per-instance table, and their capacity.
    instances: Option<(ID3D12Resource, ID3D12Resource, u32)>,
    /// Slot in `post` holding our own copy of the compacted size.
    post_slot: Option<u32>,
}

struct Mapped {
    buf: ID3D12Resource,
    ptr: *mut u8,
    size: u64,
}

pub struct Builder {
    dev: ID3D12Device5,
    map: BTreeMap<u64, Structure>,
    scratch: Option<(ID3D12Resource, u64)>,
    retired: Vec<ID3D12Resource>,
    geo: Mapped,
    geo_used: u32,
    keys: Mapped,
    keys_head: u64,
    keys_last: Option<(u64, u32)>,
    /// What the card writes for us: [0] instance misses, then u64 slots of compacted sizes.
    /// Written in a default-heap buffer, copied to read-back memory at the end of each call that
    /// wrote it, read by the processor after the game's own fence (memory kind 3).
    post_gpu: ID3D12Resource,
    post_rb: Mapped,
    post_cap: u32,
    post_used: u32,
    misses_seen: u32,
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    /// A structure no ray hits, for instances naming one we never built: (structure, its
    /// vertices and scratch), built on the first list that needs it.
    empty: Option<(ID3D12Resource, [ID3D12Resource; 2])>,
}
unsafe impl Send for Builder {}

fn heap(t: D3D12_HEAP_TYPE) -> D3D12_HEAP_PROPERTIES {
    D3D12_HEAP_PROPERTIES { Type: t, ..Default::default() }
}

unsafe fn transition(list: &ID3D12GraphicsCommandList4, r: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) {
    let b = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: std::mem::transmute_copy(r),
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    };
    list.ResourceBarrier(&[b]);
}

const POST_SLOTS: u32 = 8192;

unsafe fn buffer(dev: &ID3D12Device5, hp: &D3D12_HEAP_PROPERTIES, size: u64, uav: bool, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(256),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
        ..Default::default()
    };
    let mut r: Option<ID3D12Resource> = None;
    if let Err(e) = dev.CreateCommittedResource(hp, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut r) {
        host::log!("rt: buffer of {size} bytes refused by the device: {e}");
        host::stop!("rt: the device refused a buffer");
    }
    r.unwrap()
}

unsafe fn mapped(dev: &ID3D12Device5, hp: &D3D12_HEAP_PROPERTIES, size: u64, uav: bool, state: D3D12_RESOURCE_STATES) -> Mapped {
    let buf = buffer(dev, hp, size, uav, state);
    let mut ptr = std::ptr::null_mut();
    buf.Map(0, None, Some(&mut ptr)).unwrap();
    std::ptr::write_bytes(ptr as *mut u8, 0, size as usize);
    Mapped { buf, ptr: ptr as *mut u8, size }
}

/// A Mapped grown to at least `need` bytes, contents kept; the old buffer is retired.
unsafe fn grow(dev: &ID3D12Device5, m: &mut Mapped, need: u64, hp: &D3D12_HEAP_PROPERTIES, uav: bool, state: D3D12_RESOURCE_STATES, retired: &mut Vec<ID3D12Resource>) {
    if need <= m.size {
        return;
    }
    GROWTH.hit();
    let n = mapped(dev, hp, need.max(m.size * 2), uav, state);
    std::ptr::copy_nonoverlapping(m.ptr, n.ptr, m.size as usize);
    retired.push(std::mem::replace(m, n).buf);
}

fn align(v: u64) -> u64 {
    (v + ALIGN - 1) & !(ALIGN - 1)
}

unsafe fn uav_barrier(list: &ID3D12GraphicsCommandList4) {
    let b = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 { UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }) },
    };
    list.ResourceBarrier(&[b]);
}

unsafe fn slice<'a, T>(p: *const T, n: u32) -> &'a [T] {
    if p.is_null() || n == 0 { &[] } else { std::slice::from_raw_parts(p, n as usize) }
}

/// The game's geometry descriptions, whichever layout it used.
unsafe fn game_geometry(inputs: &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS) -> Vec<D3D12_RAYTRACING_GEOMETRY_DESC> {
    let n = inputs.NumDescs;
    if inputs.DescsLayout == D3D12_ELEMENTS_LAYOUT_ARRAY {
        slice(inputs.Anonymous.pGeometryDescs, n).to_vec()
    } else {
        slice(inputs.Anonymous.ppGeometryDescs, n).iter().map(|p| **p).collect()
    }
}

/// The game's geometry with every address moved to its home. A geometry whose addresses have
/// no home is left empty (its index keeps its place). Returns the table entries and the misses.
unsafe fn translate(g: &mut [D3D12_RAYTRACING_GEOMETRY_DESC], home: Home) -> (Vec<GeometryEntry>, u32) {
    let mut entries = Vec::with_capacity(g.len());
    let mut missing = 0;
    for d in g.iter_mut() {
        d.Flags = D3D12_RAYTRACING_GEOMETRY_FLAGS(d.Flags.0 & 3);
        if d.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES {
            let t = &mut d.Anonymous.Triangles;
            entries.push(GeometryEntry {
                vertex_buffer: t.VertexBuffer.StartAddress,
                vertex_stride: t.VertexBuffer.StrideInBytes as u32,
                vertex_format: t.VertexFormat.0 as u32,
                index_buffer: t.IndexBuffer,
                index_format: t.IndexFormat.0 as u32,
                vertex_count: t.VertexCount,
                index_count: t.IndexCount,
                flags: d.Flags.0 as u32,
                transform: t.Transform3x4,
            });
            let vb = home(t.VertexBuffer.StartAddress, t.VertexCount as u64 * t.VertexBuffer.StrideInBytes);
            let ib = if t.IndexFormat == DXGI_FORMAT_UNKNOWN { Some(0) } else { home(t.IndexBuffer, t.IndexCount as u64 * index_bytes(t.IndexFormat)) };
            let tr = if t.Transform3x4 == 0 { Some(0) } else { home(t.Transform3x4, 48) };
            match (vb, ib, tr) {
                (Some(vb), Some(ib), Some(tr)) => {
                    t.VertexBuffer.StartAddress = vb;
                    t.IndexBuffer = ib;
                    t.Transform3x4 = tr;
                }
                _ => {
                    missing += 1;
                    *t = D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC { VertexFormat: t.VertexFormat, ..Default::default() };
                }
            }
        } else {
            let a = &mut d.Anonymous.AABBs;
            entries.push(GeometryEntry { vertex_buffer: a.AABBs.StartAddress, vertex_stride: a.AABBs.StrideInBytes as u32, vertex_count: a.AABBCount as u32, flags: d.Flags.0 as u32, ..Default::default() });
            match home(a.AABBs.StartAddress, a.AABBCount * a.AABBs.StrideInBytes) {
                Some(va) => a.AABBs.StartAddress = va,
                None => {
                    missing += 1;
                    a.AABBCount = 0;
                    a.AABBs.StartAddress = 0;
                }
            }
        }
    }
    GEOM_MISSING.add(missing as u64);
    (entries, missing)
}

/// One build as it will be recorded.
struct Planned {
    desc: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC,
    _geoms: Vec<D3D12_RAYTRACING_GEOMETRY_DESC>,
    post: Vec<D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC>,
    /// The game's compacted-size request, emitted after the builds: a build may ask for each
    /// type once, and that one is ours.
    emit: Option<D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC>,
    /// Whether this build writes our compacted-size slot.
    ours: bool,
    scratch: u64,
    /// Top level: (game instance descriptions' home, count, our descriptions, our table).
    patch: Option<(u64, u32, u64, u64)>,
}

impl Builder {
    pub fn new(dev: ID3D12Device5) -> Builder {
        unsafe {
            let src = include_str!("patch.hlsl");
            let mut code: Option<ID3DBlob> = None;
            let mut err: Option<ID3DBlob> = None;
            if D3DCompile(src.as_ptr() as *const c_void, src.len(), s!("rt-patch"), None, None, s!("main"), s!("cs_5_1"), 0, 0, &mut code, Some(&mut err)).is_err() {
                let e = err.map(|e| String::from_utf8_lossy(std::slice::from_raw_parts(e.GetBufferPointer() as *const u8, e.GetBufferSize())).into_owned());
                host::log!("rt: patch shader: {e:?}");
                host::stop!("rt: the patch shader did not compile");
            }
            let code = code.unwrap();
            let p = |t, reg| D3D12_ROOT_PARAMETER {
                ParameterType: t,
                Anonymous: D3D12_ROOT_PARAMETER_0 { Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: reg, RegisterSpace: 0 } },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            };
            let params = [
                D3D12_ROOT_PARAMETER {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                    Anonymous: D3D12_ROOT_PARAMETER_0 { Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: 4 } },
                    ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                },
                p(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
                p(D3D12_ROOT_PARAMETER_TYPE_SRV, 1),
                p(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
                p(D3D12_ROOT_PARAMETER_TYPE_UAV, 1),
                p(D3D12_ROOT_PARAMETER_TYPE_UAV, 2),
            ];
            let rs = D3D12_ROOT_SIGNATURE_DESC { NumParameters: params.len() as u32, pParameters: params.as_ptr(), ..Default::default() };
            let mut blob: Option<ID3DBlob> = None;
            D3D12SerializeRootSignature(&rs, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None).unwrap();
            let blob = blob.unwrap();
            let root: ID3D12RootSignature = dev.CreateRootSignature(0, std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize())).unwrap();
            let pd = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.GetBufferPointer(), BytecodeLength: code.GetBufferSize() },
                ..Default::default()
            };
            let pso: ID3D12PipelineState = dev.CreateComputePipelineState(&pd).unwrap();
            drop(std::mem::ManuallyDrop::into_inner(pd.pRootSignature));
            let up = heap(D3D12_HEAP_TYPE_UPLOAD);
            Builder {
                geo: mapped(&dev, &up, 64 << 10, false, D3D12_RESOURCE_STATE_GENERIC_READ),
                keys: mapped(&dev, &up, 1 << 20, false, D3D12_RESOURCE_STATE_GENERIC_READ),
                post_gpu: buffer(&dev, &heap(D3D12_HEAP_TYPE_DEFAULT), POST_SLOTS as u64 * 8, true, D3D12_RESOURCE_STATE_COMMON),
                post_rb: mapped(&dev, &heap(D3D12_HEAP_TYPE_READBACK), POST_SLOTS as u64 * 8, false, D3D12_RESOURCE_STATE_COPY_DEST),
                post_cap: POST_SLOTS,
                dev,
                map: BTreeMap::new(),
                scratch: None,
                retired: Vec::new(),
                geo_used: 0,
                keys_head: 0,
                keys_last: None,
                post_used: 1,
                misses_seen: 0,
                root,
                pso,
                empty: None,
            }
        }
    }

    /// The PC driver's own sizes for the game's inputs.
    pub fn prebuild(&self, inputs: &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS) -> D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO {
        let mut i = *inputs;
        if i.Flags.0 & !BUILD_FLAGS != 0 {
            FLAGS_DROPPED.hit();
        }
        i.Flags.0 &= BUILD_FLAGS;
        let mut info = Default::default();
        unsafe { self.dev.GetRaytracingAccelerationStructurePrebuildInfo(&i, &mut info) };
        info
    }

    /// Our structure's GPU address for a game destination address.
    pub fn structure(&self, game: u64) -> Option<u64> {
        self.map.get(&game).map(|s| s.va)
    }
    /// A top-level structure's per-instance table (`INSTANCE_ENTRY` bytes per instance).
    pub fn instance_table(&self, game: u64) -> Option<u64> {
        self.map.get(&game)?.instances.as_ref().map(|i| unsafe { i.1.GetGPUVirtualAddress() })
    }
    /// The per-geometry table (`GeometryEntry`), indexed by an instance's geometry base plus the
    /// committed geometry index.
    pub fn geometry_table(&self) -> u64 {
        unsafe { self.geo.buf.GetGPUVirtualAddress() }
    }
    /// Buffers no longer ours to use; release them once the card is past the lists recorded so far.
    pub fn drain_retired(&mut self) -> Vec<ID3D12Resource> {
        std::mem::take(&mut self.retired)
    }

    /// The structure keyed at `key`, with room for `size` bytes: the one already there if it fits,
    /// else a new one, after evicting every structure whose game range meets [key, key + span).
    unsafe fn place(&mut self, key: u64, size: u64, span: u64, tlas: bool) -> &mut Structure {
        let fits = matches!(self.map.get(&key), Some(s) if s.size >= size && s.tlas == tlas);
        if !fits {
            let end = key + span.max(1);
            let dead: Vec<u64> = self.map.range(..end).filter(|(k, s)| **k == key || **k + s.span > key).map(|(k, _)| *k).collect();
            for k in dead {
                let s = self.map.remove(&k).unwrap();
                if k != key {
                    EVICTED.hit();
                }
                self.retired.push(s.buf);
                if let Some((a, b, _)) = s.instances {
                    self.retired.extend([a, b]);
                }
            }
            let buf = buffer(&self.dev, &heap(D3D12_HEAP_TYPE_DEFAULT), size, true, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE);
            let va = buf.GetGPUVirtualAddress();
            self.map.insert(key, Structure { buf, va, size, span, tlas, updatable: false, geom: (0, 0), instances: None, post_slot: None });
            self.keys_last = None;
        }
        let s = self.map.get_mut(&key).unwrap();
        s.span = span;
        s
    }

    unsafe fn harvest_misses(&mut self) {
        let now = std::ptr::read_volatile(self.post_rb.ptr as *const u32);
        INST_NOT_FOUND.add(now.wrapping_sub(self.misses_seen) as u64);
        self.misses_seen = now;
    }

    /// `span`: the game's reservation at the destination when known otherwise (rehydrate).
    unsafe fn plan(&mut self, d: &BatchedDesc2, home: Home, span: Option<u64>) -> Option<Planned> {
        let key = d.desc.DestAccelerationStructureData;
        let mut inputs = d.desc.Inputs;
        if inputs.Flags.0 & !BUILD_FLAGS != 0 {
            FLAGS_DROPPED.hit();
        }
        let mut flags = inputs.Flags.0 & BUILD_FLAGS;
        let tlas = inputs.Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
        if d.stream_bytes != 0 {
            STREAMS.hit();
        }
        let mut post = Vec::new();
        let mut emit = None;
        let mut want_compact = false;
        for pb in slice(d.postbuild, d.num_postbuild) {
            let t = pb.InfoType;
            if t == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE
                || t == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_SERIALIZATION
                || t == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_CURRENT_SIZE
            {
                want_compact |= t == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE;
                let bytes = if t == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_SERIALIZATION { 16 } else { 8 };
                match home(pb.DestBuffer, bytes) {
                    Some(va) => {
                        let pd = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC { DestBuffer: va, InfoType: t };
                        if t == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE { emit = Some(pd) } else { post.push(pd) }
                    }
                    None => {
                        POST_DEST_MISSING.hit();
                    }
                }
            } else {
                POST_TYPE_IGNORED.hit();
            }
        }
        let game_flags = flags;
        if want_compact {
            flags |= ALLOW_COMPACTION;
        }
        flags = role_flags(flags, tlas);

        let mut geoms = Vec::new();
        let mut entries = Vec::new();
        let mut patch_src = None;
        if tlas {
            if inputs.DescsLayout != D3D12_ELEMENTS_LAYOUT_ARRAY {
                INST_LAYOUT.hit();
                inputs.NumDescs = 0;
            } else if inputs.NumDescs != 0 {
                match home(inputs.Anonymous.InstanceDescs, inputs.NumDescs as u64 * 64) {
                    Some(va) => patch_src = Some(va),
                    None => {
                        INST_SRC_MISSING.hit();
                        inputs.NumDescs = 0;
                    }
                }
            }
            inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
            inputs.Anonymous.InstanceDescs = 0;
        } else {
            geoms = game_geometry(&inputs);
            entries = translate(&mut geoms, home).0;
            inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
            inputs.Anonymous.pGeometryDescs = geoms.as_ptr();
        }

        let src_key = d.desc.SourceAccelerationStructureData;
        let mut src_va = 0;
        if flags & PERFORM_UPDATE != 0 {
            match self.map.get(&src_key) {
                Some(s) if s.updatable && s.tlas == tlas => src_va = s.va,
                _ => {
                    REFIT_REBUILT.hit();
                    flags &= !PERFORM_UPDATE;
                }
            }
        }
        let update = flags & PERFORM_UPDATE != 0;
        inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(flags);
        let mut info = Default::default();
        self.dev.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info);
        let size = if update && src_key != key { self.map[&src_key].size } else { info.ResultDataMaxSizeInBytes };
        let scratch = if update { info.UpdateScratchDataSizeInBytes } else { info.ScratchDataSizeInBytes };
        // What the game was told for its own inputs (it sized its allocation from that).
        let span = span.unwrap_or_else(|| {
            if game_flags == flags {
                size
            } else {
                let mut g = inputs;
                g.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(game_flags & !PERFORM_UPDATE);
                let mut gi = Default::default();
                self.dev.GetRaytracingAccelerationStructurePrebuildInfo(&g, &mut gi);
                gi.ResultDataMaxSizeInBytes
            }
        });

        let n = inputs.NumDescs;
        let dev = self.dev.clone();
        let s = if update && src_key == key { self.map.get_mut(&key).unwrap() } else { self.place(key, size, span, tlas) };
        s.updatable = flags & ALLOW_UPDATE != 0;
        let va = s.va;
        let mut patch = None;
        if tlas {
            if s.instances.as_ref().map_or(true, |i| i.2 < n) {
                let dh = heap(D3D12_HEAP_TYPE_DEFAULT);
                let st = D3D12_RESOURCE_STATE_COMMON;
                let old = s.instances.replace((buffer(&dev, &dh, n as u64 * 64, true, st), buffer(&dev, &dh, n as u64 * INSTANCE_ENTRY, true, st), n.max(1)));
                if let Some((a, b, _)) = old {
                    GROWTH.hit();
                    self.retired.extend([a, b]);
                }
            }
            let s = self.map.get_mut(&key).unwrap();
            let (a, b, _) = s.instances.as_ref().unwrap();
            let ours = a.GetGPUVirtualAddress();
            inputs.Anonymous.InstanceDescs = ours;
            if let Some(src) = patch_src {
                patch = Some((src, n, ours, b.GetGPUVirtualAddress()));
            }
        } else {
            let old = s.geom;
            let geom = if old.1 >= n { old } else { (self.geo_alloc(n), n) };
            if geom != old {
                self.keys_last = None;
            }
            self.map.get_mut(&key).unwrap().geom = geom;
            let base = geom.0;
            std::ptr::copy_nonoverlapping(entries.as_ptr() as *const u8, self.geo.ptr.add(base as usize * 48), entries.len() * 48);
        }
        if want_compact {
            let slot = match self.map[&key].post_slot {
                Some(slot) => slot,
                None => self.post_alloc(),
            };
            self.map.get_mut(&key).unwrap().post_slot = Some(slot);
            post.push(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC { DestBuffer: self.post_gpu.GetGPUVirtualAddress() + slot as u64 * 8, InfoType: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE });
        }
        if update { REFITS.hit() } else { BUILDS.hit() };
        Some(Planned {
            desc: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC { DestAccelerationStructureData: va, Inputs: inputs, SourceAccelerationStructureData: src_va, ScratchAccelerationStructureData: 0 },
            _geoms: geoms,
            post,
            emit,
            ours: want_compact,
            scratch,
            patch,
        })
    }

    /// One degenerate triangle at the origin: a valid structure that no ray hits.
    unsafe fn build_empty(&mut self, list: &ID3D12GraphicsCommandList4) {
        let vb = buffer(&self.dev, &heap(D3D12_HEAP_TYPE_DEFAULT), 256, false, D3D12_RESOURCE_STATE_COMMON);
        let g = [D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                    VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                    VertexCount: 3,
                    VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: vb.GetGPUVirtualAddress(), StrideInBytes: 12 },
                    ..Default::default()
                },
            },
        }];
        let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
            NumDescs: 1,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { pGeometryDescs: g.as_ptr() },
            ..Default::default()
        };
        let mut info = Default::default();
        self.dev.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info);
        let dh = heap(D3D12_HEAP_TYPE_DEFAULT);
        let s = buffer(&self.dev, &dh, info.ResultDataMaxSizeInBytes, true, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE);
        let sc = buffer(&self.dev, &dh, info.ScratchDataSizeInBytes, true, D3D12_RESOURCE_STATE_COMMON);
        let d = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: s.GetGPUVirtualAddress(),
            Inputs: inputs,
            SourceAccelerationStructureData: 0,
            ScratchAccelerationStructureData: sc.GetGPUVirtualAddress(),
        };
        list.BuildRaytracingAccelerationStructure(&d, None);
        self.empty = Some((s, [vb, sc]));
    }

    unsafe fn geo_alloc(&mut self, n: u32) -> u32 {
        let base = self.geo_used;
        self.geo_used += n;
        let up = heap(D3D12_HEAP_TYPE_UPLOAD);
        grow(&self.dev, &mut self.geo, self.geo_used as u64 * 48, &up, false, D3D12_RESOURCE_STATE_GENERIC_READ, &mut self.retired);
        base
    }

    /// u64 slots after the miss counter (which takes slot 0); room is made by `post_room`.
    unsafe fn post_alloc(&mut self) -> u32 {
        let slot = self.post_used;
        self.post_used += 1;
        assert!(self.post_used <= self.post_cap);
        slot
    }

    /// Room for `more` slots, the card's values carried into the larger buffer on `list`.
    unsafe fn post_room(&mut self, list: &ID3D12GraphicsCommandList4, more: u32) {
        let need = self.post_used + more;
        if need <= self.post_cap {
            return;
        }
        GROWTH.hit();
        let cap = need.max(self.post_cap * 2);
        let gpu = buffer(&self.dev, &heap(D3D12_HEAP_TYPE_DEFAULT), cap as u64 * 8, true, D3D12_RESOURCE_STATE_COMMON);
        let rb = mapped(&self.dev, &heap(D3D12_HEAP_TYPE_READBACK), cap as u64 * 8, false, D3D12_RESOURCE_STATE_COPY_DEST);
        std::ptr::copy_nonoverlapping(self.post_rb.ptr, rb.ptr, self.post_cap as usize * 8);
        list.CopyBufferRegion(&gpu, 0, &self.post_gpu, 0, self.post_cap as u64 * 8);
        transition(list, &gpu, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);
        self.retired.push(std::mem::replace(&mut self.post_gpu, gpu));
        self.retired.push(std::mem::replace(&mut self.post_rb, rb).buf);
        self.post_cap = cap;
    }

    /// The sorted (game address, our address, geometry base) table of every bottom-level
    /// structure, written once per change into a ring the card reads.
    // ponytail: the ring is reused after it wraps without a fence; 1 MiB+ holds many frames of
    // snapshots. Upgrade to gfx's fence when it is on main.
    unsafe fn snapshot(&mut self) -> (u64, u32) {
        if let Some(last) = self.keys_last {
            return last;
        }
        let rows: Vec<[u64; 4]> = self.map.iter().filter(|(_, s)| !s.tlas).map(|(k, s)| [*k, s.va, s.geom.0 as u64, 0]).collect();
        let bytes = (rows.len() * 32) as u64;
        let up = heap(D3D12_HEAP_TYPE_UPLOAD);
        if bytes > self.keys.size {
            grow(&self.dev, &mut self.keys, bytes, &up, false, D3D12_RESOURCE_STATE_GENERIC_READ, &mut self.retired);
        }
        if self.keys_head + bytes > self.keys.size {
            self.keys_head = 0;
        }
        std::ptr::copy_nonoverlapping(rows.as_ptr() as *const u8, self.keys.ptr.add(self.keys_head as usize), bytes as usize);
        let at = (self.keys.buf.GetGPUVirtualAddress() + self.keys_head, rows.len() as u32);
        self.keys_head = (self.keys_head + bytes + 255) & !255;
        self.keys_last = Some(at);
        at
    }

    /// One batched build call: each description is one build or refit, in order. Returns whether
    /// the list's compute state was changed (the instance pass ran).
    pub unsafe fn build_batched(&mut self, list: &ID3D12GraphicsCommandList4, descs: &[BatchedDesc2], home: Home) -> bool {
        self.build_spans(list, descs, home, None)
    }

    unsafe fn build_spans(&mut self, list: &ID3D12GraphicsCommandList4, descs: &[BatchedDesc2], home: Home, span: Option<u64>) -> bool {
        self.harvest_misses();
        let any_top = descs.iter().any(|d| d.desc.Inputs.Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL);
        if any_top && self.empty.is_none() {
            self.build_empty(list);
        }
        let compactions = descs.iter().map(|d| slice(d.postbuild, d.num_postbuild).iter().filter(|p| p.InfoType == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE).count() as u32).sum();
        self.post_room(list, compactions);
        let plans: Vec<Planned> = descs.iter().filter_map(|d| self.plan(d, home, span)).collect();
        if plans.is_empty() {
            return false;
        }
        let total: u64 = plans.iter().map(|p| align(p.scratch)).sum();
        if self.scratch.as_ref().map_or(true, |s| s.1 < total) {
            let size = total.max(self.scratch.as_ref().map_or(0, |s| s.1 * 2));
            let b = buffer(&self.dev, &heap(D3D12_HEAP_TYPE_DEFAULT), size, true, D3D12_RESOURCE_STATE_COMMON);
            if let Some((old, _)) = self.scratch.replace((b, size)) {
                GROWTH.hit();
                self.retired.push(old);
            }
        }
        let scratch = self.scratch.as_ref().unwrap().0.GetGPUVirtualAddress();
        // Earlier work on the scratch and on structures this call reads.
        uav_barrier(list);
        let mut off = 0;
        let mut bottom_before = false;
        let mut patched = false;
        let mut emits = Vec::new();
        let mut post_written = false;
        for mut p in plans {
            post_written |= p.patch.is_some() || p.ours;
            let tlas = p.desc.Inputs.Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
            if tlas && bottom_before {
                uav_barrier(list);
                bottom_before = false;
            }
            if let Some((src, n, ours, table)) = p.patch {
                let (keys, entries) = self.snapshot();
                list.SetComputeRootSignature(&self.root);
                list.SetPipelineState(&self.pso);
                let e = self.empty.as_ref().unwrap().0.GetGPUVirtualAddress();
                list.SetComputeRoot32BitConstants(0, 4, [n, entries, e as u32, (e >> 32) as u32].as_ptr() as *const c_void, 0);
                list.SetComputeRootShaderResourceView(1, src);
                list.SetComputeRootShaderResourceView(2, keys);
                list.SetComputeRootUnorderedAccessView(3, ours);
                list.SetComputeRootUnorderedAccessView(4, table);
                list.SetComputeRootUnorderedAccessView(5, self.post_gpu.GetGPUVirtualAddress());
                list.Dispatch(n.div_ceil(64), 1, 1);
                uav_barrier(list);
                patched = true;
            }
            p.desc.ScratchAccelerationStructureData = scratch + off;
            off += align(p.scratch);
            list.BuildRaytracingAccelerationStructure(&p.desc, if p.post.is_empty() { None } else { Some(&p.post) });
            bottom_before |= !tlas;
            if let Some(e) = p.emit {
                emits.push((e, p.desc.DestAccelerationStructureData));
            }
        }
        if !emits.is_empty() {
            uav_barrier(list);
            for (e, va) in emits {
                list.EmitRaytracingAccelerationStructurePostbuildInfo(&e, &[va]);
            }
        }
        if post_written {
            // The card's values to read-back memory; the buffer back to common for the next call.
            transition(list, &self.post_gpu, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            list.CopyBufferRegion(&self.post_rb.buf, 0, &self.post_gpu, 0, self.post_used as u64 * 8);
            transition(list, &self.post_gpu, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
        }
        patched
    }

    /// Compaction copies: the console builder answers only `COMPACT` (exe: X-83).
    pub unsafe fn copy(&mut self, list: &ID3D12GraphicsCommandList4, dest: u64, src: u64, mode: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE) {
        if mode != D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT {
            COPY_MODE.hit();
            return;
        }
        let Some(s) = self.map.get(&src) else {
            COPY_SRC_MISSING.hit();
            return;
        };
        let (va, mut size, span, tlas, geom, slot) = (s.va, s.size, s.span, s.tlas, s.geom, s.post_slot);
        let compacted = slot.map_or(0, |i| std::ptr::read_volatile((self.post_rb.ptr as *const u64).add(i as usize)));
        if compacted == 0 {
            COMPACT_NOT_READY.hit();
        } else {
            size = compacted;
        }
        // The game sized the copy's destination from the compacted size we told it.
        let d = self.place(dest, size, if compacted == 0 { span } else { compacted }, tlas);
        let (dva, mine) = (d.va, d.geom);
        // The copy gets table entries of its own: the source's range is the source key's, and a
        // later build at that key rewrites it.
        if !tlas && geom.1 != 0 {
            let base = if mine.1 >= geom.1 { mine.0 } else { self.geo_alloc(geom.1) };
            std::ptr::copy(self.geo.ptr.add(geom.0 as usize * 48), self.geo.ptr.add(base as usize * 48), geom.1 as usize * 48);
            self.map.get_mut(&dest).unwrap().geom = (base, geom.1.max(mine.1));
            self.keys_last = None;
        }
        list.CopyRaytracingAccelerationStructure(dva, va, mode);
        COPIES.hit();
    }

    /// Structures arriving from disk, rebuilt from the geometry in the descriptions the game
    /// passes beside each stored blob. `blobs` (or each description's source, when it is null)
    /// is the stored blob's processor address, checked for presence as the console builder does.
    pub unsafe fn rehydrate(&mut self, list: &ID3D12GraphicsCommandList4, descs: &[D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC], blobs: *const u64, home: Home) -> HRESULT {
        for (i, d) in descs.iter().enumerate() {
            let blob = if blobs.is_null() { d.SourceAccelerationStructureData } else { *blobs.add(i) };
            if blob == 0 || d.DestAccelerationStructureData == 0 {
                return E_INVALIDARG;
            }
        }
        let mut batch = Vec::new();
        for d in descs {
            let inputs = &d.Inputs;
            if inputs.Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL && inputs.NumDescs != 0 && !inputs.Anonymous.pGeometryDescs.is_null() {
                REHYD_GEOM_PTR.hit();
                if let Some(g) = game_geometry(inputs).first() {
                    if g.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES {
                        let t = &g.Anonymous.Triangles;
                        if t.VertexBuffer.StartAddress != 0 { REHYD_VB.hit(); }
                        if t.IndexBuffer != 0 { REHYD_IB.hit(); }
                    }
                }
            }
            let found = inputs.Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL
                && inputs.NumDescs != 0
                && !inputs.Anonymous.pGeometryDescs.is_null()
                && {
                    let mut g = game_geometry(inputs);
                    g.iter().all(|g| g.Type != D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES || g.Anonymous.Triangles.VertexCount != 0)
                        && translate_probe(&mut g, home)
                };
            if found { REHYD_FOUND.hit() } else { REHYD_MISSING.hit() };
            if found {
                let mut b = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC { SourceAccelerationStructureData: 0, ScratchAccelerationStructureData: 0, ..*d };
                b.Inputs.Flags.0 &= !PERFORM_UPDATE;
                batch.push(BatchedDesc2 { desc: b, num_postbuild: 0, postbuild: std::ptr::null(), stream_bytes: 0, stream: std::ptr::null() });
            }
        }
        // The game sized each destination from the stored console blob, which we do not know:
        // only the alignment is sure, so a rebuild evicts nothing beside it.
        self.build_spans(list, &batch, home, Some(ALIGN));
        HRESULT(0)
    }
}

/// Whether every address of the geometry has a home (no counting: the build that follows counts).
unsafe fn translate_probe(g: &mut [D3D12_RAYTRACING_GEOMETRY_DESC], home: Home) -> bool {
    g.iter().all(|d| {
        if d.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES {
            let t = &d.Anonymous.Triangles;
            home(t.VertexBuffer.StartAddress, t.VertexCount as u64 * t.VertexBuffer.StrideInBytes).is_some()
                && (t.IndexFormat == DXGI_FORMAT_UNKNOWN || home(t.IndexBuffer, t.IndexCount as u64 * index_bytes(t.IndexFormat)).is_some())
                && (t.Transform3x4 == 0 || home(t.Transform3x4, 48).is_some())
        } else {
            let a = &d.Anonymous.AABBs;
            home(a.AABBs.StartAddress, a.AABBCount * a.AABBs.StrideInBytes).is_some()
        }
    })
}
