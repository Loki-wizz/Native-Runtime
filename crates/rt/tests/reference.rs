//! Plan 7's check: each lifted program against the reference executor. The console program
//! runs on the processor (`shader::reference`); lane D's HLSL runs on WARP as a real pixel
//! pipeline (a vertex stage of ours feeding the lifted pixel stage, drawn into one pixel), from
//! the same inputs. Outputs are compared bit for bit (a NaN matches any NaN): the lifted `Out`
//! is reinterpreted as uint into 32-bit integer targets, so nothing is converted on the way.
//!
//! Inputs: each vertex attribute the pixel program declares gets the same per-vertex values on
//! both sides (WARP: our vertex stage's outputs; reference: P0, P10, P20 per channel). Flat
//! (`nointerpolation`) inputs take the first vertex, as the console's P0 does. Programs reading
//! an interpolated attribute or the position are counted unchecked until the barycentric
//! inputs are modelled.

use shader::reference::{self, Wave};
use std::ffi::c_void;
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D::{ID3DBlob, D3D_FEATURE_LEVEL_11_0};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject, INFINITE};

/// The members of the lifted pixel program's `In` struct: (declaration line, field name).
fn inputs(hlsl: &str) -> Vec<(String, String)> {
    let Some(s) = hlsl.split("struct In {").nth(1) else { return vec![] };
    s.split("};").next().unwrap().lines().map(str::trim).filter(|l| !l.is_empty()).map(|l| (l.to_string(), l.split(':').next().unwrap().split_whitespace().last().unwrap().to_string())).collect()
}

/// The test value of attribute n, channel c, at vertex k.
fn attr_value(n: usize, c: usize, k: usize) -> f32 {
    ((n as f32 + 1.0) * 0.375 + c as f32 * 1.25 - k as f32 * 2.5 - 0.0625) * 1.1
}

/// The pixel stage's compiled input signature: (semantic name, index, register), from DXC's
/// disassembly. The compiler drops inputs the program never reads, so registers are known only
/// after compiling.
fn signature(dis: &str) -> Vec<(String, u32, u32)> {
    signature_of(dis, "; Input signature:")
}

fn signature_of(dis: &str, which: &str) -> Vec<(String, u32, u32)> {
    let t = dis.split(which).nth(1).unwrap_or("");
    t.lines()
        .skip(3)
        .take_while(|l| l.starts_with("; ") && l.len() > 3)
        .filter_map(|l| {
            let w: Vec<&str> = l[2..].split_whitespace().collect();
            Some((w.first()?.to_string(), w.get(1)?.parse().ok()?, w.get(3)?.parse().ok()?))
        })
        .collect()
}

/// Our vertex stage: a triangle over the one pixel, and every element of the pixel stage's
/// compiled input signature at the same register (so the pair links), each attribute with its
/// per-vertex test values. Our position goes last when the pixel stage does not read it.
fn vertex_stage(sig: &[(String, u32, u32)]) -> String {
    let mut els: Vec<_> = sig.to_vec();
    els.sort_by_key(|e| e.2);
    let mut s = String::from("struct V {
");
    for (k, (n, i, _)) in els.iter().enumerate() {
        s += &format!("    float4 e{k} : {n}{};
", if n.starts_with("SV_") { String::new() } else { i.to_string() });
    }
    let own_pos = !els.iter().any(|e| e.0 == "SV_Position");
    if own_pos {
        s += "    float4 pos_ : SV_Position;
";
    }
    s += "};
V main(uint id : SV_VertexID) {
    V o = (V)0;
    float2 p[3] = { float2(-1, -1), float2(-1, 3), float2(3, -1) };
";
    for (k, (n, i, _)) in els.iter().enumerate() {
        if n == "SV_Position" {
            s += &format!("    o.e{k} = float4(p[id], 0.5, 1);
");
            continue;
        }
        let v = |vx: usize| format!("asfloat(uint4({}))", (0..4).map(|c| format!("0x{:08x}u", attr_value(*i as usize, c, vx).to_bits())).collect::<Vec<_>>().join(", "));
        s += &format!("    {{ float4 a[3] = {{ {}, {}, {} }}; o.e{k} = a[id]; }}
", v(0), v(1), v(2));
    }
    if own_pos {
        s += "    o.pos_ = float4(p[id], 0.5, 1);
";
    }
    s + "    return o;
}
"
}

/// The lifted pixel stage with its `Out` reinterpreted as uint4 targets.
fn pixel_stage(hlsl: &str, outs: &[(String, String)], has_in: bool) -> String {
    let mut s = hlsl.replace("Out main(In i)", "Out lifted(In i)").replace("Out main()", "Out lifted()");
    s += "struct OutU {\n";
    for (f, _) in outs {
        s += &format!("    uint4 {f} : SV_Target{};\n", &f[1..]);
    }
    s += &format!("}};\nOutU main({}) {{\n    Out o = lifted({});\n    OutU u;\n", if has_in { "In i" } else { "" }, if has_in { "i" } else { "" });
    for (f, _) in outs {
        s += &format!("    u.{f} = asuint(o.{f});\n");
    }
    s + "    return u;\n}\n"
}

/// The reference's exports as the HLSL fields would hold them: `o{n}` for colour target n.
/// Per target: the four components (None when disabled) and whether each is approximate.
fn expected(d: &reference::Done, outs: &[(String, String)]) -> Result<Vec<(u32, [Option<u32>; 4], [bool; 4])>, String> {
    outs.iter()
        .map(|(n, _)| {
            let t: u32 = n.strip_prefix('o').and_then(|t| t.parse().ok()).ok_or(format!("field {n}"))?;
            let e = d.exports.iter().find(|e| e.target == t).ok_or(format!("no export to target {t}"))?;
            let lane = e.exec.trailing_zeros() as usize;
            Ok((t, [0, 1, 2, 3].map(|k| e.component(lane, k)), [0, 1, 2, 3].map(|k| e.approximate(lane, k))))
        })
        .collect()
}

fn same(a: u32, b: u32) -> bool {
    a == b || f32::from_bits(a).is_nan() && f32::from_bits(b).is_nan()
}

/// For a component the reference marks approximate (a 1-ULP transcendental upstream): equal
/// within a relative 2^-20, an allowance for the console's 1 ULP carried through a few ops.
/// ponytail: one fixed allowance; derive it per program from the op chain if checks need it.
fn near(a: u32, b: u32) -> bool {
    let (x, y) = (f32::from_bits(a) as f64, f32::from_bits(b) as f64);
    same(a, b) || (x - y).abs() <= (2f64).powi(-20) * x.abs().max(y.abs()).max(1e-30)
}

struct Warp {
    dev: ID3D12Device,
    queue: ID3D12CommandQueue,
    alloc: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    targets: Vec<ID3D12Resource>,
    rtv: ID3D12DescriptorHeap,
    readback: ID3D12Resource,
}

fn buffer_desc(size: u64) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    }
}

impl Warp {
    fn new() -> Warp {
        unsafe {
            let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            let a: IDXGIAdapter1 = f.EnumWarpAdapter().unwrap();
            // The debug layer names why a pipeline is refused (linkage above all).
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
            let rtv: ID3D12DescriptorHeap = dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: 8, ..Default::default() }).unwrap();
            let step = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) as usize;
            let mut targets = vec![];
            for k in 0..8 {
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: 1,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_R32G32B32A32_UINT,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                    ..Default::default()
                };
                let hp = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
                let mut t: Option<ID3D12Resource> = None;
                dev.CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None, &mut t).unwrap();
                let t = t.unwrap();
                let h = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: rtv.GetCPUDescriptorHandleForHeapStart().ptr + k * step };
                dev.CreateRenderTargetView(&t, None, h);
                targets.push(t);
            }
            let hp = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
            let mut readback: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &buffer_desc(8 * 256), D3D12_RESOURCE_STATE_COPY_DEST, None, &mut readback).unwrap();
            Warp { dev, queue, alloc, list, targets, rtv, readback: readback.unwrap() }
        }
    }

    fn messages(&self) -> String {
        unsafe {
            let Ok(q) = self.dev.cast::<ID3D12InfoQueue>() else { return String::new() };
            let mut out = vec![];
            for i in 0..q.GetNumStoredMessages() {
                let mut n = 0;
                q.GetMessage(i, None, &mut n).unwrap();
                let mut buf = vec![0u64; n.div_ceil(8)];
                let m = buf.as_mut_ptr() as *mut D3D12_MESSAGE;
                q.GetMessage(i, Some(m), &mut n).unwrap();
                if (*m).Severity.0 > D3D12_MESSAGE_SEVERITY_ERROR.0 {
                    continue;
                }
                out.push(String::from_utf8_lossy(std::slice::from_raw_parts((*m).pDescription as *const u8, (*m).DescriptionByteLength.saturating_sub(1))).into_owned());
            }
            q.ClearStoredMessages();
            out.join(" | ")
        }
    }

    fn transition(&self, r: &ID3D12Resource, from: D3D12_RESOURCE_STATES, to: D3D12_RESOURCE_STATES) {
        let b = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER { pResource: unsafe { std::mem::transmute_copy(r) }, Subresource: 0, StateBefore: from, StateAfter: to }),
            },
            ..Default::default()
        };
        unsafe { self.list.ResourceBarrier(&[b]) };
    }

    /// Draws the pair into one pixel; returns each target's uint4 (`targets` = the SV_Target
    /// numbers the pixel stage writes). Err: the pipeline was refused (linkage).
    /// A root signature of one root descriptor per buffer the lifted program declares, in
    /// order, each over an upload buffer holding `bytes`.
    /// Textures (`TEX` texels square, RGBA32F) go through one-SRV tables; samplers through the
    /// directly indexed sampler heap, every slot point-filtered with wrap addressing.
    fn bind(&self, bufs: &[Buf]) -> Bound {
        unsafe {
            let ranges: Vec<D3D12_DESCRIPTOR_RANGE> = bufs
                .iter()
                .map(|b| D3D12_DESCRIPTOR_RANGE { RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV, NumDescriptors: 1, BaseShaderRegister: b.reg, RegisterSpace: b.space, OffsetInDescriptorsFromTableStart: 0 })
                .collect();
            let params: Vec<D3D12_ROOT_PARAMETER> = bufs
                .iter()
                .zip(&ranges)
                .map(|(b, r)| D3D12_ROOT_PARAMETER {
                    ParameterType: if b.texture { D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE } else if b.kind == 'b' { D3D12_ROOT_PARAMETER_TYPE_CBV } else { D3D12_ROOT_PARAMETER_TYPE_SRV },
                    Anonymous: if b.texture {
                        D3D12_ROOT_PARAMETER_0 { DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE { NumDescriptorRanges: 1, pDescriptorRanges: r } }
                    } else {
                        D3D12_ROOT_PARAMETER_0 { Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: b.reg, RegisterSpace: b.space } }
                    },
                    ShaderVisibility: b.vis,
                })
                .collect();
            let flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_STREAM_OUTPUT | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED;
            let rs = D3D12_ROOT_SIGNATURE_DESC { NumParameters: params.len() as u32, pParameters: params.as_ptr(), Flags: flags, ..Default::default() };
            let mut blob: Option<ID3DBlob> = None;
            D3D12SerializeRootSignature(&rs, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None).unwrap();
            let blob = blob.unwrap();
            let root = self.dev.CreateRootSignature(0, std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize())).unwrap();
            let heap = |ty, n| -> ID3D12DescriptorHeap { self.dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: ty, NumDescriptors: n, Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, NodeMask: 0 }).unwrap() };
            let views = heap(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, bufs.len().max(1) as u32);
            let samplers = heap(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, SAMPLERS as u32);
            let sstep = self.dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER) as usize;
            for k in 0..SAMPLERS {
                let d = D3D12_SAMPLER_DESC {
                    Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
                    AddressU: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                    AddressV: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                    AddressW: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                    MipLODBias: 0.0,
                    MaxAnisotropy: 1,
                    ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
                    BorderColor: [0.0; 4],
                    MinLOD: 0.0,
                    MaxLOD: f32::MAX,
                };
                self.dev.CreateSampler(&d, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: samplers.GetCPUDescriptorHandleForHeapStart().ptr + k * sstep });
            }
            let vstep = self.dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let mut res = vec![];
            let mut keep = vec![];
            for (k, b) in bufs.iter().enumerate() {
                let up = |bytes: u64| {
                    let hp = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() };
                    let mut r: Option<ID3D12Resource> = None;
                    self.dev.CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &buffer_desc(bytes), D3D12_RESOURCE_STATE_GENERIC_READ, None, &mut r).unwrap();
                    let r = r.unwrap();
                    let mut p = std::ptr::null_mut();
                    r.Map(0, None, Some(&mut p)).unwrap();
                    std::ptr::copy_nonoverlapping(b.bytes.as_ptr(), p as *mut u8, b.bytes.len());
                    r.Unmap(0, None);
                    r
                };
                if !b.texture {
                    res.push(Slot::Root(b.kind, up(b.bytes.len() as u64)));
                    continue;
                }
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: TEX as u64,
                    Height: TEX,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    ..Default::default()
                };
                let hp = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
                let mut t: Option<ID3D12Resource> = None;
                self.dev.CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut t).unwrap();
                let t = t.unwrap();
                let src = up(b.bytes.len() as u64);
                let from = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&src),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: 0, Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT_R32G32B32A32_FLOAT, Width: TEX, Height: TEX, Depth: 1, RowPitch: 16 * TEX } } },
                };
                let to = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&t), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 } };
                self.list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                self.transition(&t, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                self.dev.CreateShaderResourceView(&t, None, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: views.GetCPUDescriptorHandleForHeapStart().ptr + k * vstep });
                res.push(Slot::Table(D3D12_GPU_DESCRIPTOR_HANDLE { ptr: views.GetGPUDescriptorHandleForHeapStart().ptr + (k * vstep) as u64 }));
                keep.push(t);
                keep.push(src);
            }
            self.submit_and_wait();
            Bound { root, res, heaps: [Some(views), Some(samplers)], _keep: keep }
        }
    }

    fn submit_and_wait(&self) {
        unsafe {
            self.list.Close().unwrap();
            self.queue.ExecuteCommandLists(&[Some(self.list.cast().unwrap())]);
            let fence: ID3D12Fence = self.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            self.queue.Signal(&fence, 1).unwrap();
            let e = CreateEventW(None, false, false, None).unwrap();
            fence.SetEventOnCompletion(1, e).unwrap();
            WaitForSingleObject(e, INFINITE);
            self.dev.GetDeviceRemovedReason().unwrap();
            self.alloc.Reset().unwrap();
            self.list.Reset(&self.alloc, None).unwrap();
        }
    }

    /// Runs a vertex stage alone over `n` points and captures its outputs by stream output, in
    /// the order of `sems` (semantic name, index), four dwords each, per vertex.
    fn stream(&self, vs: &[u8], sems: &[(String, u32)], n: u32, b: &Bound) -> Result<Vec<u32>, String> {
        unsafe {
            let names: Vec<std::ffi::CString> = sems.iter().map(|(s, _)| std::ffi::CString::new(s.as_str()).unwrap()).collect();
            let decl: Vec<D3D12_SO_DECLARATION_ENTRY> = sems
                .iter()
                .zip(&names)
                .map(|((_, i), c)| D3D12_SO_DECLARATION_ENTRY { Stream: 0, SemanticName: windows::core::PCSTR(c.as_ptr() as *const u8), SemanticIndex: *i, StartComponent: 0, ComponentCount: 4, OutputSlot: 0 })
                .collect();
            let stride = 16 * sems.len() as u32;
            let pd = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::ManuallyDrop::new(Some(b.root.clone())),
                VS: D3D12_SHADER_BYTECODE { pShaderBytecode: vs.as_ptr() as *const c_void, BytecodeLength: vs.len() },
                StreamOutput: D3D12_STREAM_OUTPUT_DESC { pSODeclaration: decl.as_ptr(), NumEntries: decl.len() as u32, pBufferStrides: &stride, NumStrides: 1, RasterizedStream: D3D12_SO_NO_RASTERIZED_STREAM },
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC { FillMode: D3D12_FILL_MODE_SOLID, CullMode: D3D12_CULL_MODE_NONE, DepthClipEnable: true.into(), ..Default::default() },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            let pso: Result<ID3D12PipelineState, _> = self.dev.CreateGraphicsPipelineState(&pd);
            drop(std::mem::ManuallyDrop::into_inner(pd.pRootSignature));
            let pso = pso.map_err(|e| format!("pipeline refused: {e}: {}", self.messages()))?;
            let size = (stride * n) as u64;
            let mk = |heap, bytes, state| {
                let hp = D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() };
                let mut r: Option<ID3D12Resource> = None;
                self.dev.CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &buffer_desc(bytes), state, None, &mut r).unwrap();
                r.unwrap()
            };
            let so = mk(D3D12_HEAP_TYPE_DEFAULT, size + 256, D3D12_RESOURCE_STATE_STREAM_OUT);
            let rb = mk(D3D12_HEAP_TYPE_READBACK, size, D3D12_RESOURCE_STATE_COPY_DEST);
            b.set(&self.list);
            self.list.SetPipelineState(&pso);
            self.list.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_POINTLIST);
            let va = so.GetGPUVirtualAddress();
            // The filled-size counter sits after the data (committed buffers start zeroed).
            self.list.SOSetTargets(0, Some(&[D3D12_STREAM_OUTPUT_BUFFER_VIEW { BufferLocation: va, SizeInBytes: size, BufferFilledSizeLocation: va + size }]));
            self.list.DrawInstanced(n, 1, 0, 0);
            self.transition(&so, D3D12_RESOURCE_STATE_STREAM_OUT, D3D12_RESOURCE_STATE_COPY_SOURCE);
            self.list.CopyBufferRegion(&rb, 0, &so, 0, size);
            self.submit_and_wait();
            let mut p = std::ptr::null_mut();
            rb.Map(0, None, Some(&mut p)).unwrap();
            let out = std::slice::from_raw_parts(p as *const u32, size as usize / 4).to_vec();
            rb.Unmap(0, None);
            Ok(out)
        }
    }

    fn draw(&self, vs: &[u8], ps: &[u8], targets: &[u32], b: &Bound) -> Result<Vec<[u32; 4]>, String> {
        unsafe {
            let n = targets.iter().max().map_or(0, |t| t + 1);
            let mut pd = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::ManuallyDrop::new(Some(b.root.clone())),
                VS: D3D12_SHADER_BYTECODE { pShaderBytecode: vs.as_ptr() as *const c_void, BytecodeLength: vs.len() },
                PS: D3D12_SHADER_BYTECODE { pShaderBytecode: ps.as_ptr() as *const c_void, BytecodeLength: ps.len() },
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC { FillMode: D3D12_FILL_MODE_SOLID, CullMode: D3D12_CULL_MODE_NONE, DepthClipEnable: true.into(), ..Default::default() },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: n,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            for k in 0..n as usize {
                pd.RTVFormats[k] = DXGI_FORMAT_R32G32B32A32_UINT;
                pd.BlendState.RenderTarget[k].RenderTargetWriteMask = 0xf;
            }
            let pso: Result<ID3D12PipelineState, _> = self.dev.CreateGraphicsPipelineState(&pd);
            drop(std::mem::ManuallyDrop::into_inner(pd.pRootSignature));
            let pso = pso.map_err(|e| format!("pipeline refused: {e}: {}", self.messages()))?;
            let step = self.dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) as usize;
            let start = self.rtv.GetCPUDescriptorHandleForHeapStart();
            for k in 0..n as usize {
                self.list.ClearRenderTargetView(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start.ptr + k * step }, &[0.0; 4], None);
            }
            self.list.OMSetRenderTargets(n, Some(&start), true, None);
            b.set(&self.list);
            self.list.SetPipelineState(&pso);
            self.list.RSSetViewports(&[D3D12_VIEWPORT { Width: 1.0, Height: 1.0, MaxDepth: 1.0, ..Default::default() }]);
            self.list.RSSetScissorRects(&[windows::Win32::Foundation::RECT { left: 0, top: 0, right: 1, bottom: 1 }]);
            self.list.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            self.list.DrawInstanced(3, 1, 0, 0);
            for &t in targets {
                let r = &self.targets[t as usize];
                self.transition(r, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
                let dst = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&self.readback),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: t as u64 * 256, Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT_R32G32B32A32_UINT, Width: 1, Height: 1, Depth: 1, RowPitch: 256 } },
                    },
                };
                let src = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(r), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 } };
                self.list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                self.transition(r, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
            }
            self.list.Close().unwrap();
            self.queue.ExecuteCommandLists(&[Some(self.list.cast().unwrap())]);
            let fence: ID3D12Fence = self.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            self.queue.Signal(&fence, 1).unwrap();
            let e = CreateEventW(None, false, false, None).unwrap();
            fence.SetEventOnCompletion(1, e).unwrap();
            WaitForSingleObject(e, INFINITE);
            self.dev.GetDeviceRemovedReason().unwrap();
            let mut p = std::ptr::null_mut();
            self.readback.Map(0, None, Some(&mut p)).unwrap();
            let out = targets.iter().map(|&t| *(p.add(t as usize * 256) as *const [u32; 4])).collect();
            self.readback.Unmap(0, None);
            self.alloc.Reset().unwrap();
            self.list.Reset(&self.alloc, None).unwrap();
            Ok(out)
        }
    }
}

/// A buffer the lifted program declares: register kind ('t' or 'b'), register, space, contents.
struct Buf {
    name: String,
    kind: char,
    reg: u32,
    space: u32,
    /// A 2D texture of TEX x TEX RGBA32F texels, rows packed, instead of a buffer.
    texture: bool,
    /// The stages that see it (a pair binds each stage's own).
    vis: D3D12_SHADER_VISIBILITY,
    bytes: Vec<u8>,
}

/// Texture side and sampler heap size of the check.
const TEX: u32 = 16;
const SAMPLERS: usize = 2048;

enum Slot {
    Root(char, ID3D12Resource),
    Table(D3D12_GPU_DESCRIPTOR_HANDLE),
}

struct Bound {
    root: ID3D12RootSignature,
    res: Vec<Slot>,
    heaps: [Option<ID3D12DescriptorHeap>; 2],
    _keep: Vec<ID3D12Resource>,
}

impl Bound {
    fn set(&self, list: &ID3D12GraphicsCommandList) {
        unsafe {
            list.SetDescriptorHeaps(&self.heaps);
            list.SetGraphicsRootSignature(&self.root);
            for (k, s) in self.res.iter().enumerate() {
                match s {
                    Slot::Root('b', r) => list.SetGraphicsRootConstantBufferView(k as u32, r.GetGPUVirtualAddress()),
                    Slot::Root(_, r) => list.SetGraphicsRootShaderResourceView(k as u32, r.GetGPUVirtualAddress()),
                    Slot::Table(h) => list.SetGraphicsRootDescriptorTable(k as u32, *h),
                }
            }
        }
    }
}

/// The lifted program's buffer and texture declarations: `ByteAddressBuffer n : register(tN,
/// spaceS);`, `Texture2D<float4> n : register(tN, spaceS);` and `cbuffer n : register(bN,
/// spaceS) { ... };`.
fn declared(hlsl: &str) -> Vec<(String, char, u32, u32)> {
    hlsl.lines()
        .filter(|l| l.starts_with("ByteAddressBuffer ") || l.starts_with("cbuffer ") || l.starts_with("Texture2D<float4> "))
        .map(|l| {
            let name = l.split_whitespace().nth(1).unwrap().to_string();
            let r = &l[l.find("register(").unwrap() + 9..];
            let (reg, rest) = r.split_once(',').unwrap();
            let space = rest.trim().trim_start_matches("space");
            let space = &space[..space.find(')').unwrap()];
            (name, reg.as_bytes()[0] as char, reg[1..].parse().unwrap(), space.parse().unwrap())
        })
        .collect()
}

/// A buffer's test contents: floats near the buffer's number, no NaN or denormals, with full
/// mantissas (times 1.1) so narrowing and rounding are exercised; distinct per buffer and dword.
fn pattern(n: usize, bytes: usize) -> Vec<u8> {
    (0..bytes / 4).flat_map(|k| (((n * 64 + k % 61) as f32 * 0.25 + 1.0) * 1.1).to_bits().to_le_bytes()).collect()
}

/// What a lifted program reads besides its inputs, given the same data on both sides: each
/// declared buffer over its own pattern; on the console side, each user table's pointer in its
/// user register, buffer descriptors (V#) at the layout's table dwords pointing at those buffers,
/// root descriptors' addresses, and root constants (small integers: they index heaps) in their
/// user registers. 2D textures are TEX x TEX RGBA32F on both sides (a T# in the table; an SRV
/// table on the host); every sampler is point-filtered with wrap addressing (a zeroed sampler
/// heap; host point samplers), so sampling compares bit for bit. Lane C's remainders and
/// per-table starts are 0, so the host views start where the descriptors do.
/// Returns (user registers to set, console memory, the host's buffers).
fn resources(l: &shader::lift::Lifted, p: &shader::store::Program, env: &shader::lift::Env) -> Result<(Vec<(usize, u32)>, reference::Memory, Vec<Buf>), String> {
    use shader::rootsig::Param;
    let not_yet: Vec<&str> = [("Texture1D", "1D images"), ("Texture3D", "3D images"), ("Texture2DArray", "image arrays"), ("ResourceDescriptorHeap", "heap views"), ("RWByteAddressBuffer", "writable buffers")].iter().filter(|(k, _)| l.hlsl.contains(k)).map(|(_, n)| *n).collect();
    if !not_yet.is_empty() {
        return Err(format!("{} (not bound yet)", not_yet.join(", ")));
    }
    const SIZE: usize = 1 << 16;
    let mut bufs: Vec<Buf> = declared(&l.hlsl)
        .into_iter()
        .enumerate()
        .map(|(n, (name, kind, reg, space))| {
            let texture = name.starts_with("tx");
            // Root constants are small integers: programs use them as heap indices.
            let bytes = if name.starts_with("lane_c_") {
                vec![0; SIZE]
            } else if name.starts_with("rc") {
                (0..SIZE as u32 / 4).flat_map(|j| (1 + (j * 37 + n as u32 * 11) % 61).to_le_bytes()).collect()
            } else {
                // Texels in [0, 1), so saturated colour paths still see them.
                let x = pattern(n, if texture { 16 * (TEX * TEX) as usize } else { SIZE });
                if texture { x.chunks(4).flat_map(|c| (f32::from_le_bytes(c.try_into().unwrap()).fract()).to_le_bytes()).collect() } else { x }
            };
            Buf { name, kind, reg, space, texture, vis: D3D12_SHADER_VISIBILITY_ALL, bytes }
        })
        .collect();
    let at = |n: usize| 0x10_0000u64 * (n as u64 + 1);
    let mut mem = reference::Memory::default();
    let mut sregs = vec![];
    let (Some(rs), Some(base)) = (&env.rootsig, shader::layout::table_base(p.stage)) else {
        for (n, b) in bufs.iter().enumerate() {
            mem.map(at(n), b.bytes.clone());
        }
        return Ok((sregs, mem, bufs));
    };
    let lay = shader::layout::parse(&p.layout);
    // Root constants: dword j of bR in user register base + off + j, and in the cbuffer.
    for &(reg, off) in &lay.constants {
        let Some(num) = rs.params.iter().find_map(|x| if let Param::Constants { reg: r, num } = x { (*r == reg).then_some(*num) } else { None }) else { continue };
        if let Some(b) = bufs.iter_mut().find(|b| b.name == format!("rc{reg}")) {
            for j in 0..num as usize {
                sregs.push(((base + off) as usize + j, u32::from_le_bytes(b.bytes[4 * j..4 * j + 4].try_into().unwrap())));
            }
        }
    }
    let index = |bufs: &[Buf], name: String| bufs.iter().position(|b| b.name == name);
    // Root descriptors: the buffer's 64-bit address in two user registers.
    for w in lay.other.iter().filter(|w| w[1] == 0x100) {
        let Some((reg, space)) = rs.params.iter().find_map(|x| if let Param::Srv { reg, space } = x { (*reg == w[3]).then_some((*reg, *space)) } else { None }) else { continue };
        if let Some(n) = index(&bufs, format!("rt{reg}_{space}")) {
            let r = (base + (w[5] >> 16 & 0xff)) as usize;
            sregs.push((r, at(n) as u32));
            sregs.push((r + 1, (at(n) >> 32) as u32));
        }
    }
    // User tables: one 4 KiB table each, zero (unbound) except the buffer descriptors.
    let spaces: Vec<u32> = rs.params.iter().filter_map(|x| if let Param::Table { space, .. } = x { Some(*space) } else { None }).collect();
    let mut tables = vec![vec![0u8; 4096]; spaces.len()];
    for b in &lay.bindings {
        let Some(&space) = spaces.get(b.table as usize) else { continue };
        let o = 4 * b.dword as usize;
        let v: Vec<u32> = if let Some(n) = index(&bufs, format!("tx{}_{space}", b.register)).filter(|_| b.kind == 0x300) {
            // Image resource (guide 8.2.10 table 45), as the executor reads it: base / 256,
            // format 77 (32_32_32_32 float), width and height - 1, dst_sel XYZW, levels 0-0,
            // SW mode 0 (linear).
            let (base, m) = (at(n) >> 8, (TEX - 1) as u64);
            let q0 = base | 77 << 52 | (m & 3) << 62;
            let q1 = m >> 2 | m << 14 | (4 | 5 << 3 | 6 << 6 | 7 << 9) << 32;
            vec![q0 as u32, (q0 >> 32) as u32, q1 as u32, (q1 >> 32) as u32, 0, 0, 0, 0]
        } else {
            let name = match b.kind {
                0x302 => format!("cb{}_{space}", b.register),
                0x300 => format!("tb{}_{space}", b.register),
                _ => continue,
            };
            let Some(n) = index(&bufs, name) else { continue };
            // Buffer resource (RDNA 2 guide 8.1.8 table 37): base, stride 0, num_records = size,
            // dst_sel XYZW, format 32_FLOAT, OOB_SELECT 3 (raw).
            vec![at(n) as u32, (at(n) >> 32) as u32 & 0xffff, SIZE as u32, 4 | 5 << 3 | 6 << 6 | 7 << 9 | 22 << 12 | 3 << 28]
        };
        for (k, d) in v.iter().enumerate() {
            tables[b.table as usize][o + 4 * k..o + 4 * k + 4].copy_from_slice(&d.to_le_bytes());
        }
    }
    if l.hlsl.contains("SamplerDescriptorHeap") {
        if rs.flags & 0x800 == 0 {
            return Err("samplers from a heap the root signature does not index".into());
        }
        // The heap pointers follow the root parameters' user registers, the view heap first
        // (as the lifter places them). An all-zero S# is point filtering with wrap addressing
        // (guide 8.2.11 table 46: filters 0 point, clamp 0 wrap), as the host's samplers are.
        let r = base + rs.params.iter().map(|x| match x { Param::Table { .. } => 1, Param::Constants { num, .. } => *num, _ => 2 }).sum::<u32>() + (rs.flags & 0x400 != 0) as u32;
        sregs.push((r as usize, 0x2000_0000));
        mem.map(0x2000_0000, vec![0; 16 * SAMPLERS]);
    }
    for (t, bytes) in tables.into_iter().enumerate() {
        let a = 0x1000_0000 + 0x1_0000 * t as u64;
        sregs.push(((base + t as u32) as usize, a as u32));
        mem.map(a, bytes);
    }
    for (n, b) in bufs.iter().enumerate() {
        mem.map(at(n), b.bytes.clone());
    }
    Ok((sregs, mem, bufs))
}

/// Each program's lift environment (root signature and packed inputs from its container), built
/// as `shader-tool lift` builds it.
fn envs() -> std::collections::HashMap<String, shader::lift::Env> {
    let dir = host::paths::cache_dir().join("shader");
    let sites = shader::pack::Sites::load(&host::paths::sites_dir().join("shader.pack.txt")).unwrap();
    let tag = sites.get("priv_tag").unwrap() as u16;
    let mut out = std::collections::HashMap::new();
    for l in std::fs::read_to_string(dir.join("index.tsv")).unwrap().lines().skip(1) {
        let f: Vec<&str> = l.split('\t').collect();
        let Ok(d) = std::fs::read(dir.join("containers").join(format!("{}.dxbc", f[6]))) else { continue };
        let rootsig = shader::container::chunk(&d, b"PRIV").and_then(|c| shader::rootsig::decode(c, tag).ok());
        let psv_inputs = shader::container::chunk(&d, b"PSV0").and_then(|c| shader::sig::psv(c).ok()).map(|p| p.inputs);
        out.insert(f[0].to_string(), shader::lift::Env { rootsig, psv_inputs, numthreads: None, ..Default::default() });
    }
    out
}

fn programs() -> Vec<(String, shader::store::Program)> {
    let mut progs = vec![];
    for e in std::fs::read_dir(shader::programs_dir()).expect("extracted programs (shader-tool extract)") {
        let p = e.unwrap().path();
        if p.extension().is_some_and(|x| x == "prog") {
            progs.push((p.file_stem().unwrap().to_string_lossy().into_owned(), shader::store::Program::from_bytes(&std::fs::read(&p).unwrap()).unwrap()));
        }
    }
    progs.sort_by(|a, b| a.0.cmp(&b.0));
    progs
}

/// The game's vertex/pixel pairs (its graphics records), by program key, as `shader-tool link`
/// reads them.
fn game_pairs() -> std::collections::BTreeSet<(String, String)> {
    let sites = shader::pack::Sites::load(&host::paths::sites_dir().join("shader.pack.txt")).unwrap();
    let cache = host::paths::cache_dir().join("shader");
    let data = std::fs::read(cache.join("entry0.bin")).unwrap();
    let st = shader::store::Store::parse(&data, sites.get("store_magic").unwrap() as u32).unwrap();
    let mut key_of = std::collections::HashMap::new();
    for l in std::fs::read_to_string(cache.join("index.tsv")).unwrap().lines().skip(1) {
        let f: Vec<&str> = l.split('\t').collect();
        if let (Ok(c), Ok(k)) = (f[1].parse::<u32>(), f[2].parse::<u32>()) {
            key_of.insert((c, k), f[0].to_string());
        }
    }
    let mut out = std::collections::BTreeSet::new();
    for g in &st.graphics {
        let (pc, vc) = (g.slots[0].0, g.slots[1].0);
        if let (Some(pk), Some(vk)) = (key_of.get(&(pc, 0)), key_of.get(&(vc, 1))) {
            out.insert((vk.clone(), pk.clone()));
        }
    }
    out
}

/// The lifted vertex stage with only its position replaced: our triangle over the one pixel,
/// by vertex id, so the pixel's weights are known (I = J = 0.25). Its own position is checked
/// by stream output; every parameter it exports goes out as it computes it.
fn vertex_pair_stage(hlsl: &str) -> String {
    // Orchestrator (train fix): the lifter now emits vertex programs for Shader Model 6.8 with the
    // start vertex beside the id; this harness draws from vertex 0, so the start is 0.
    const MAIN68: &str = "Out main(uint vid : SV_VertexID, int svl : SV_StartVertexLocation)";
    let vid68 = hlsl.contains(MAIN68);
    let vid = vid68 || hlsl.contains("Out main(uint vid : SV_VertexID)");
    let mut s = hlsl.replace(MAIN68, "Out lifted_vs(uint vid, int svl)").replace("Out main(uint vid : SV_VertexID)", "Out lifted_vs(uint vid)").replace("Out main()", "Out lifted_vs()");
    s += &format!("Out main(uint id_ : SV_VertexID) {{\n    float2 p_[3] = {{ float2(-1, -1), float2(-1, 3), float2(3, -1) }};\n    Out o = lifted_vs({});\n    o.pos = float4(p_[id_], 0.5, 1);\n    return o;\n}}\n", if vid68 { "id_, 0" } else if vid { "id_" } else { "" });
    s
}

/// Plan 7 on the game's own pairs: the lifted vertex program feeds the lifted pixel program in
/// one real pipeline on WARP, and the reference runs the vertex program on vertices 0-2, takes
/// its parameter exports as the primitive's P0, P10, P20, and runs the pixel program on them.
/// So linkage (export n reaches input n, interpolated or flat) is checked against the console's
/// meaning, not only accepted by the driver.
#[test]
fn lifted_pairs_agree_with_the_reference_executor() {
    let dxc = shader::dxc::Dxc::new().unwrap();
    let progs: std::collections::HashMap<String, shader::store::Program> = programs().into_iter().collect();
    let envs = envs();
    let no_env = shader::lift::Env::default();
    let warp = Warp::new();
    eprintln!("trace: setup done, reading pairs");
    let pairs = game_pairs();
    eprintln!("trace: {} pairs", pairs.len());
    // Orchestrator (train fix): one conversion per program, not one per pair it appears in.
    let lifts: std::cell::RefCell<std::collections::HashMap<String, std::rc::Rc<Option<shader::lift::Lifted>>>> = Default::default();
    let lift = |k: &String| lifts.borrow_mut().entry(k.clone()).or_insert_with(|| std::rc::Rc::new(progs.get(k).and_then(|p| shader::lift::lift_with(k, p, envs.get(k).unwrap_or(&no_env)).ok()))).clone();
    let (mut both, mut checked, mut varying, mut components) = (0, 0, 0, 0);
    let mut why: std::collections::BTreeMap<String, usize> = Default::default();
    let mut bad = vec![];
    for (vk, pk) in &pairs {
        let (vl_, pl_) = (lift(vk), lift(pk));
        let (Some(vl), Some(pl)) = ((*vl_).as_ref(), (*pl_).as_ref()) else { continue };
        both += 1;
        if std::env::var_os("REF_TRACE").is_some() { eprintln!("trace: both lifted {vk} {pk}"); }
        let mut skip = |w: &str| *why.entry(w.to_string()).or_default() += 1;
        if pl.void || pl.hlsl.contains("i.pos_") || !vl.outputs.iter().any(|(f, _)| f == "pos") {
            skip("pixel program void or reading the position, or vertex program without one");
            continue;
        }
        if !vl.hlsl.contains("Out main(uint vid : SV_VertexID") && !vl.hlsl.contains("Out main()") {
            skip("vertex inputs other than the vertex id");
            continue;
        }
        let (vp, pp) = (&progs[vk], &progs[pk]);
        if std::env::var_os("REF_TRACE").is_some() { eprintln!("trace: before resources {vk} {pk}"); }
        let (Ok((vs_regs, vs_mem, mut vs_bufs)), Ok((ps_regs, mut ps_mem, mut ps_bufs))) = (resources(&vl, vp, envs.get(vk).unwrap_or(&no_env)), resources(&pl, pp, envs.get(pk).unwrap_or(&no_env))) else {
            skip("resources not bound yet");
            continue;
        };
        // The vertex reference: vertices 0-2 as lanes 0-2.
        if std::env::var_os("REF_TRACE").is_some() { eprintln!("trace: before vertex reference {vk} {pk}"); }
        let mut w = Wave::new(64);
        w.set_mask(reference::EXEC, 0x7);
        for &(r, x) in &vs_regs {
            w.s[r] = x;
        }
        for lane in 0..3 {
            w.v[0][lane] = lane as u32;
        }
        let vd = match reference::run(&shader::isa::decode(&vp.code).unwrap(), w, &vs_mem, 1 << 20) {
            Ok(d) => d,
            Err(e) => {
                skip(&format!("the reference refuses the vertex program: {}", e.split(" at 0x").next().unwrap()));
                continue;
            }
        };
        // Its parameters as the primitive's: P0 = vertex 0, P10 = 1 - 0, P20 = 2 - 0. A
        // parameter or component it never exports is 0, as the lifted Out's zero start holds it.
        let ins = inputs(&pl.hlsl);
        let read: Vec<usize> = ins.iter().filter(|(_, f)| f != "pos_").map(|(_, f)| f.trim_start_matches(|c: char| c.is_ascii_alphabetic()).parse().unwrap()).collect();
        let last = read.iter().max().map_or(0, |m| m + 1);
        let mut vs_approx = false;
        let mut differs = false;
        ps_mem.params = (0..last)
            .map(|n| {
                let e = vd.exports.iter().find(|e| e.target == 32 + n as u32);
                [0, 1, 2, 3].map(|c| {
                    let at = |k: usize| e.and_then(|e| e.component(k, c)).unwrap_or(0);
                    vs_approx |= e.is_some_and(|e| (0..3).any(|k| e.approximate(k, c)));
                    differs |= read.contains(&n) && (at(1) != at(0) || at(2) != at(0));
                    let f = |k: usize| f32::from_bits(at(k));
                    [at(0), (f(1) - f(0)).to_bits(), (f(2) - f(0)).to_bits()]
                })
            })
            .collect();
        let mut w = Wave::new(64);
        for &(r, x) in &ps_regs {
            w.s[r] = x;
        }
        for lane in 0..64 {
            (w.v[0][lane], w.v[1][lane]) = (0.25f32.to_bits(), 0.25f32.to_bits());
        }
        let Ok(pd) = reference::run(&shader::isa::decode(&pp.code).unwrap(), w, &ps_mem, 1 << 20) else {
            skip("the reference refuses the pixel program");
            continue;
        };
        let want = expected(&pd, &pl.outputs).unwrap_or_else(|e| panic!("{pk}: {e}"));
        // The pair on WARP: the wrappers must keep the lifted stages' signatures.
        if std::env::var_os("REF_TRACE").is_some() {
            eprintln!("pair {vk} {pk}");
        }
        let vs_src = vertex_pair_stage(&vl.hlsl);
        let vs = dxc.compile(&vs_src, vl.profile, shader::lift::DXC_ARGS).unwrap_or_else(|e| panic!("{vk}: {e}"));
        let vs_own = dxc.compile(&vl.hlsl, vl.profile, shader::lift::DXC_ARGS).unwrap();
        assert_eq!(signature_of(&dxc.disassemble(&vs).unwrap(), "; Output signature:"), signature_of(&dxc.disassemble(&vs_own).unwrap(), "; Output signature:"), "{vk}: the wrapper changed the output signature");
        let ps = dxc.compile(&pixel_stage(&pl.hlsl, &pl.outputs, !ins.is_empty()), "ps_6_6", shader::lift::DXC_ARGS).unwrap_or_else(|e| panic!("{pk}: {e}"));
        let ps_own = dxc.compile(&pl.hlsl, "ps_6_6", shader::lift::DXC_ARGS).unwrap();
        assert_eq!(signature(&dxc.disassemble(&ps).unwrap()), signature(&dxc.disassemble(&ps_own).unwrap()), "{pk}: the wrapper changed the input signature");
        for b in &mut vs_bufs {
            b.vis = D3D12_SHADER_VISIBILITY_VERTEX;
        }
        for b in &mut ps_bufs {
            b.vis = D3D12_SHADER_VISIBILITY_PIXEL;
        }
        vs_bufs.append(&mut ps_bufs);
        let targets: Vec<u32> = want.iter().map(|w| w.0).collect();
        let got = match warp.draw(&vs, &ps, &targets, &warp.bind(&vs_bufs)) {
            Ok(g) => g,
            Err(e) => {
                bad.push(format!("{vk}+{pk}: {e}"));
                continue;
            }
        };
        checked += 1;
        varying += differs as usize;
        for ((t, w, ap), g) in want.iter().zip(&got) {
            for c in 0..4 {
                let Some(w) = w[c] else { continue };
                components += 1;
                if !(if ap[c] || vs_approx { near(g[c], w) } else { same(g[c], w) }) {
                    bad.push(format!("{vk}+{pk} o{t}.{c}: WARP {:#010x} reference {w:#010x}", g[c]));
                }
            }
        }
    }
    eprintln!("game pairs {}: both lifted {both}; checked {checked} as real pipelines ({varying} with a parameter the pixel program reads that differs between the vertices; {components} output components)", pairs.len());
    for (w, n) in &why {
        eprintln!("  not checked, {w}: {n}");
    }
    assert!(bad.is_empty(), "{bad:#?}");
    // ponytail: one pair today (its pixel program writes a constant, so it proves linkage only);
    // the floor rises as vertex programs (NGG above all) are lifted.
    assert!(checked >= 1, "checked {checked} pairs, fewer than the 1 checked before");
}

#[test]
fn lifted_programs_agree_with_the_reference_executor() {
    let dxc = shader::dxc::Dxc::new().unwrap();
    let progs = programs();
    let warp = Warp::new();
    let envs = envs();
    let no_env = shader::lift::Env::default();
    let (mut lifted, mut void, mut checked, mut with_inputs, mut components, mut approximate, mut approx_exact) = (0, 0, 0, 0, 0, 0, 0);
    let (mut checked_vs, mut components_vs) = (0, 0);
    let mut unchecked: Vec<String> = vec![];
    let mut bad = vec![];
    for (key, p) in &progs {
        let env = envs.get(key).unwrap_or(&no_env);
        let Ok(l) = shader::lift::lift_with(key, p, env) else { continue };
        if std::env::var("REF_HLSL").is_ok_and(|k| k == *key) {
            eprintln!("{}", l.hlsl);
        }
        lifted += 1;
        if l.void {
            void += 1;
            continue;
        }
        if l.profile.starts_with("vs_") {
            // Eight vertices, ids 0-7, captured by stream output; the reference runs them as
            // lanes 0-7 with the vertex id in v0, where the lifter reads it.
            if !l.hlsl.contains("SV_VertexID") && !l.hlsl.contains("Out main()") {
                unchecked.push(format!("{key}: vertex program with inputs other than the vertex id"));
                continue;
            }
            let (sregs, mem, bufs) = match resources(&l, p, env) {
                Ok(r) => r,
                Err(e) => {
                    unchecked.push(format!("{key}: {e}"));
                    continue;
                }
            };
            let code = shader::isa::decode(&p.code).unwrap();
            let mut wave = Wave::new(64);
            wave.set_mask(reference::EXEC, 0xff);
            for &(r, x) in &sregs {
                wave.s[r] = x;
            }
            for lane in 0..8 {
                wave.v[0][lane] = lane as u32;
            }
            let done = match reference::run(&code, wave, &mem, 1 << 20) {
                Ok(d) => d,
                Err(e) => {
                    unchecked.push(format!("{key}: reference refuses: {e}"));
                    continue;
                }
            };
            let sems: Vec<(String, u32)> = l
                .outputs
                .iter()
                .map(|(_, d)| {
                    let s = d.split(':').nth(1).unwrap().trim().trim_end_matches(';');
                    let n = s.trim_end_matches(|c: char| c.is_ascii_digit());
                    (n.to_string(), s[n.len()..].parse().unwrap_or(0))
                })
                .collect();
            let vs = dxc.compile(&l.hlsl, l.profile, shader::lift::DXC_ARGS).unwrap_or_else(|e| panic!("{key}: {e}"));
            let got = match warp.stream(&vs, &sems, 8, &warp.bind(&bufs)) {
                Ok(g) => g,
                Err(e) => {
                    bad.push(format!("{key}: {e}"));
                    continue;
                }
            };
            checked_vs += 1;
            for (j, (f, _)) in l.outputs.iter().enumerate() {
                let target = if f == "pos" { 12 } else { 32 + f.trim_start_matches(|c: char| c.is_ascii_alphabetic()).parse::<u32>().unwrap() };
                // A parameter below the highest that the program never exports is 0 in the HLSL
                // and has no export here: nothing to compare.
                let Some(e) = done.exports.iter().find(|e| e.target == target) else { continue };
                for k in 0..8usize {
                    for c in 0..4 {
                        let Some(w) = e.component(k, c) else { continue };
                        let g = got[(k * l.outputs.len() + j) * 4 + c];
                        components_vs += 1;
                        let ap = e.approximate(k, c);
                        approximate += ap as usize;
                        approx_exact += (ap && same(g, w)) as usize;
                        if !(if ap { near(g, w) } else { same(g, w) }) {
                            bad.push(format!("{key} vertex {k} {f}.{c}: WARP {g:#010x} reference {w:#010x}"));
                        }
                    }
                }
            }
            continue;
        }
        // Only pixel programs take the pixel path below (lane E: a program of another profile with a
        // position output now lifts, and has no pixel check).
        if !l.profile.starts_with("ps_") {
            unchecked.push(format!("{key}: profile {} is not checked here", l.profile));
            continue;
        }
        let ins = inputs(&l.hlsl);
        if l.hlsl.contains("i.pos_") {
            unchecked.push(format!("{key}: reads the position (its input registers are not modelled yet)"));
            continue;
        }
        // The reference: the same vertex values as parameters (P0, P10, P20) per attribute.
        let (sregs, mut mem, bufs) = match resources(&l, p, env) {
            Ok(r) => r,
            Err(e) => {
                unchecked.push(format!("{key}: {e}"));
                continue;
            }
        };
        let attrs = ins.iter().filter(|(_, f)| f != "pos_").map(|(_, f)| f.trim_start_matches(|c: char| c.is_ascii_alphabetic()).parse::<usize>().unwrap()).max();
        mem.params = (0..attrs.map_or(0, |m| m + 1)).map(|n| [0, 1, 2, 3].map(|c| [attr_value(n, c, 0).to_bits(), (attr_value(n, c, 1) - attr_value(n, c, 0)).to_bits(), (attr_value(n, c, 2) - attr_value(n, c, 0)).to_bits()])).collect();
        let code = shader::isa::decode(&p.code).unwrap();
        // The pixel's barycentrics: our triangle's vertex 1 and 2 weights at the one pixel's
        // centre are 0.25 and 0.25 (w = 1, so perspective and linear agree). The lifter reads
        // them as persp_center I, J in v0, v1. inferred: the console's I and J weight the
        // primitive's second and third vertices, as P10 and P20 say.
        let mut wave = Wave::new(64);
        for &(r, x) in &sregs {
            wave.s[r] = x;
        }
        for lane in 0..64 {
            (wave.v[0][lane], wave.v[1][lane]) = (0.25f32.to_bits(), 0.25f32.to_bits());
        }
        let done = match reference::run(&code, wave, &mem, 1 << 20) {
            Ok(d) => d,
            Err(e) => {
                unchecked.push(format!("{key}: reference refuses: {e}"));
                continue;
            }
        };
        // One program the harness cannot match must not stop the whole check: count it.
        let want = match expected(&done, &l.outputs) {
            Ok(w) => w,
            Err(e) => {
                unchecked.push(format!("{key}: outputs not matched to exports: {e}"));
                continue;
            }
        };
        let ps = dxc.compile(&pixel_stage(&l.hlsl, &l.outputs, !ins.is_empty()), "ps_6_6", shader::lift::DXC_ARGS).unwrap_or_else(|e| panic!("{key}: {e}"));
        let vs = dxc.compile(&vertex_stage(&signature(&dxc.disassemble(&ps).unwrap())), "vs_6_6", shader::lift::DXC_ARGS).unwrap_or_else(|e| panic!("{key} vertex stage: {e}"));
        let targets: Vec<u32> = want.iter().map(|w| w.0).collect();
        let got = match warp.draw(&vs, &ps, &targets, &warp.bind(&bufs)) {
            Ok(g) => g,
            Err(e) => {
                if std::env::var_os("REF_SIG").is_some() {
                    let sig = |b: &[u8]| dxc.disassemble(b).unwrap().lines().filter(|l| l.starts_with("; ")).take(30).collect::<Vec<_>>().join("
");
                    eprintln!("{key} PS:
{}
VS:
{}", sig(&ps), sig(&vs));
                }
                bad.push(format!("{key}: {e}"));
                continue;
            }
        };
        checked += 1;
        with_inputs += !ins.is_empty() as usize;
        for ((t, w, ap), g) in want.iter().zip(&got) {
            for c in 0..4 {
                let Some(w) = w[c] else { continue };
                components += 1;
                approximate += ap[c] as usize;
                approx_exact += (ap[c] && same(g[c], w)) as usize;
                if !(if ap[c] { near(g[c], w) } else { same(g[c], w) }) {
                    bad.push(format!("{key} o{t}.{c}: WARP {:#010x} reference {w:#010x}", g[c]));
                }
            }
        }
    }
    let disagree = bad.iter().map(|b| b.split([' ', ':']).next().unwrap()).collect::<std::collections::BTreeSet<_>>().len();
    eprintln!("lifted {lifted}: checked {checked} as real pixel pipelines ({with_inputs} with vertex inputs; {components} output components, {approximate} of them compared within a tolerance after a transcendental or an interpolation, {approx_exact} of those equal bit for bit), agree {} (pixel and vertex), disagree {disagree}; no colour output (nothing to compare) {void}", checked + checked_vs - disagree.min(checked + checked_vs));
    eprintln!("vertex programs checked by stream output: {checked_vs} (8 vertices each, {components_vs} output components)");
    eprintln!("lifted but not checked: {}", unchecked.len());
    for u in unchecked.iter().take(if std::env::var_os("REF_ALL").is_some() { usize::MAX } else { 8 }) {
        eprintln!("  {u}");
    }
    // Disagreements already reported to the lifting lane, one per line, exactly as printed
    // (kept outside the tree: they name programs). Each must still disagree, so the list is
    // removed the moment the fix lands.
    let known_at = host::paths::cache_dir().join("..").join("..").join("scratch").join("port").join("lane-f-known-disagreements.txt");
    let known: Vec<String> = std::fs::read_to_string(&known_at).unwrap_or_default().lines().filter(|l| !l.trim().is_empty()).map(String::from).collect();
    let fixed: Vec<&String> = known.iter().filter(|k| !bad.contains(k)).collect();
    assert!(fixed.is_empty(), "known disagreements that now agree (delete them from {}): {fixed:#?}", known_at.display());
    bad.retain(|b| !known.contains(b));
    eprintln!("known disagreements, reported and awaiting the lift's fix: {}", known.len());
    assert!(bad.is_empty(), "{bad:#?}");
    // A floor, so "unchecked" can never quietly swallow the programs that were checked before.
    assert!(checked >= 470, "checked {checked} programs, fewer than the 470 checked before");
    assert!(checked_vs >= 60, "checked {checked_vs} vertex programs, fewer than the 60 checked before");
}
