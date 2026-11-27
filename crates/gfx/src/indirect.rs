//! Indirect draws and dispatches (plan section 6; lane B, lent to lane C).
//!
//! The game makes five one-argument command signatures at start (device slot 41, exe: X-118):
//! Draw (16 bytes), DrawIndexed (20), Dispatch (12), DispatchMesh (12, the mesh path on the direct
//! list), and a console type 0x69 (12), used only on compute lists: a dispatch's group counts,
//! answered as a Dispatch (exe: X-446..X-453). Each ExecuteIndirect (list slot 61, both lists) is
//! the same Direct3D 12 call, made at once with the real signature and the argument buffer's real
//! resource. The game always passes one command and no count buffer, and steps its records itself.
//!
//! One thing is added for draws. Converted vertex programs read the draw's start vertex (Draw)
//! or base vertex (DrawIndexed) from the draw constants at b1 (draw.rs), and for an indirect
//! draw that number lives in the argument record on the card. So before each indirect draw the
//! constants written on the processor (the vertex-buffer table) are copied into a card slot of
//! the list's own, the record's vertex field is copied into it beside them, and the slot is bound
//! at b1. A draw of several commands would need one such number per command: a named stop until
//! a run shows one.
//!
//! Skip mode (a pipeline lacking its programs): the call is skipped and counted as a draw or a
//! dispatch; nothing of the argument buffer is read.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Mutex;
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;

/// What a signature's one argument is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Shape {
    Draw,
    DrawIndexed,
    Dispatch,
    Mesh,
    /// Console argument type 0x69 (12 bytes), answered as a dispatch.
    Console69,
}

impl Shape {
    fn of(ty: u32) -> Option<Shape> {
        match ty {
            0 => Some(Shape::Draw),
            1 => Some(Shape::DrawIndexed),
            2 => Some(Shape::Dispatch),
            10 => Some(Shape::Mesh),
            0x69 => Some(Shape::Console69),
            _ => None,
        }
    }
    fn draws(self) -> bool {
        matches!(self, Shape::Draw | Shape::DrawIndexed | Shape::Mesh)
    }
    /// The record's start vertex (Draw) or base vertex (DrawIndexed) field.
    fn vertex_field(self) -> Option<u64> {
        match self {
            Shape::Draw => Some(8),
            Shape::DrawIndexed => Some(12),
            _ => None,
        }
    }
}

/// The game's signatures: object -> (shape, stride).
static SIGS: Mutex<Option<HashMap<usize, (Shape, u32)>>> = Mutex::new(None);

pub(crate) static CALLS: host::Counter = host::Counter::new("gfx: ExecuteIndirect calls");
pub(crate) static PATCHED: host::Counter = host::Counter::new("gfx: indirect draws given their start or base vertex on the card (b1)");
static CONSOLE69: host::Counter = host::Counter::new("gfx: ExecuteIndirect with the console 0x69 signature (answered as a dispatch)");

/// At slot 41: remember what the game's signature `obj` is. One argument only (the game's five).
pub(crate) fn signature_made(obj: *mut c_void, args: &[[u32; 4]], stride: u32) {
    let shape = match args {
        [a] => Shape::of(a[0]),
        _ => None,
    };
    let Some(shape) = shape else {
        host::log!("gfx: a command signature of {} arguments {args:x?}, stride {stride}", args.len());
        host::stop!("gfx: a command signature other than the game's one-argument five");
    };
    SIGS.lock().unwrap().get_or_insert_with(HashMap::new).insert(obj as usize, (shape, stride));
}

/// Game resources the game itself transitioned into INDIRECT_ARGUMENT (seen at list slot 26).
// ponytail: "ever", not the current state; per-list state tracking if a run shows such a draw.
static ARGUMENT_STATE: Mutex<Option<std::collections::HashSet<usize>>> = Mutex::new(None);

/// At each of the game's transitions: remember a resource put into INDIRECT_ARGUMENT.
pub(crate) fn transitioned(res: *mut c_void, after: u32) {
    if after & D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT.0 as u32 != 0 {
        ARGUMENT_STATE.lock().unwrap().get_or_insert_with(Default::default).insert(res as usize);
    }
}

fn signature(obj: *mut c_void) -> Option<(Shape, u32)> {
    SIGS.lock().unwrap().as_ref()?.get(&(obj as usize)).copied()
}

/// A list's card slots for patched draw constants: a default-heap page of its own, in the state
/// mem last put it in. Dropped at the list's reset (the page itself is held with the list).
#[derive(Default)]
pub(crate) struct Page {
    page: Option<(ID3D12Resource, u64, u64, D3D12_RESOURCE_STATES)>,
}

const SLOT: u64 = 512;
const PAGE_BYTES: u64 = 256 << 10;

fn transition(r: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: unsafe { std::mem::transmute_copy(r) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

/// The draw constants of one indirect draw on the card: `src` (the processor-written constants,
/// `SLOT` bytes at an offset in an upload buffer) copied into a slot of `page`, with the record's
/// vertex field (`args`: the argument buffer and the record's offset) copied over s2 and, for a
/// Draw, v0_bias (draw.rs). Returns the slot's GPU address, to bind at b1. `fresh` is called with
/// a new page, to keep it alive with the list.
pub(crate) fn patch(l: &ID3D12GraphicsCommandList, dev: &ID3D12Device, page: &mut Page, src: (&ID3D12Resource, u64), args: (&ID3D12Resource, u64), shape: Shape, fresh: impl FnOnce(&ID3D12Resource)) -> Option<u64> {
    let field = shape.vertex_field()?;
    if page.page.as_ref().is_none_or(|p| p.2 + SLOT > PAGE_BYTES) {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: PAGE_BYTES, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default()
        };
        let mut r: Option<ID3D12Resource> = None;
        unsafe { dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut r) }.ok()?;
        let r = r?;
        fresh(&r);
        let gpu = unsafe { r.GetGPUVirtualAddress() };
        page.page = Some((r, gpu, 0, D3D12_RESOURCE_STATE_COPY_DEST));
    }
    let (r, gpu, used, state) = page.page.as_mut().unwrap();
    unsafe {
        if *state != D3D12_RESOURCE_STATE_COPY_DEST {
            l.ResourceBarrier(&[transition(r, *state, D3D12_RESOURCE_STATE_COPY_DEST)]);
        }
        let at = *used;
        l.CopyBufferRegion(&*r, at, src.0, src.1, SLOT);
        l.CopyBufferRegion(&*r, at + crate::draw::S2_OFFSET, args.0, args.1 + field, 4);
        if shape == Shape::Draw {
            l.CopyBufferRegion(&*r, at + crate::draw::S2_OFFSET + 4, args.0, args.1 + field, 4);
        }
        l.ResourceBarrier(&[transition(r, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER)]);
        *state = D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER;
        *used += SLOT;
        PATCHED.hit();
        Some(*gpu + at)
    }
}

// exe: X-118 (the five signatures), X-446..X-453 (slot 61, its arguments)
/// ExecuteIndirect as Direct3D 12 has it: (signature, MaxCommandCount, argument buffer and
/// offset, count buffer and offset), all game objects of ours.
pub(crate) unsafe extern "system" fn execute(this: *mut c_void, sig: *mut c_void, max: u32, args: *mut c_void, args_off: u64, count: *mut c_void, count_off: u64) {
    CALLS.hit();
    crate::cursor_unmoved(this);
    let Some((shape, _stride)) = signature(sig) else {
        host::stop!("gfx: ExecuteIndirect with a signature the game did not make at slot 41");
    };
    if let Some(l) = crate::lacking(this) {
        return crate::programs::skipped(l, !shape.draws());
    }
    if shape == Shape::Console69 {
        CONSOLE69.hit();
    }
    let (a, a_off, a_left) = crate::part_at(args, args_off);
    let (c, c_off, _) = if count.is_null() { (std::ptr::null_mut(), 0, 0) } else { crate::part_at(count, count_off) };
    let l = unsafe { crate::typed::<crate::List>(this) };
    // The draw constants, with the record's vertex on the card.
    if shape.vertex_field().is_some() {
        if let Some(i) = crate::root_info(crate::pre(this).graphics_root.load(std::sync::atomic::Ordering::Relaxed)).and_then(|r| r.draw) {
            if max != 1 {
                host::log!("gfx: an indirect {shape:?} of up to {max} commands");
                host::stop!("gfx: an indirect draw of several commands (each needs its own start vertex at b1)");
            }
            if ARGUMENT_STATE.lock().unwrap().as_ref().is_some_and(|s| s.contains(&(args as usize))) {
                host::stop!("gfx: an indirect draw whose argument buffer the game put in INDIRECT_ARGUMENT (its vertex cannot be copied for b1)");
            }
            if a_left < 20 {
                host::stop!("gfx: an indirect draw record across a split resource's parts");
            }
            let mut st = crate::pre(this).draw.lock().unwrap();
            let at = crate::draw::constants(this, &mut st, 0, 0);
            let (Some(at), Some((up, up_gpu)), Some(dev)) = (at, crate::draw::upload_of(&st), crate::device()) else {
                host::stop!("gfx: an indirect draw's constants could not be written");
            };
            let a_res = unsafe { ID3D12Resource::from_raw_borrowed(&a) }.unwrap();
            let slot = patch(l, &dev, &mut st.indirect, (&up, at - up_gpu), (a_res, a_off), shape, |r| crate::hold_with_list(this, r.clone()));
            let Some(slot) = slot else {
                host::stop!("gfx: an indirect draw's card slot could not be made");
            };
            unsafe { l.SetGraphicsRootConstantBufferView(i, slot) };
        }
    }
    unsafe {
        let (v, r) = crate::pc::<crate::List>(this);
        (v.ExecuteIndirect)(r, crate::real_of(sig), max, a, a_off, c, c_off)
    }
}

#[cfg(test)]
mod tests {
    //! On WARP, through the game's signature shapes: an indirect draw whose vertex program reads
    //! its start vertex from b1 (as converted programs do) and an indirect dispatch, both checked
    //! by reading back what they wrote.
    use super::*;
    use windows::core::s;
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::Graphics::Dxgi::*;
    use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject, INFINITE};

    fn compile(src: &str, target: windows::core::PCSTR) -> Vec<u8> {
        let mut code: Option<ID3DBlob> = None;
        let mut err: Option<ID3DBlob> = None;
        let r = unsafe { D3DCompile(src.as_ptr() as *const c_void, src.len(), s!("indirect-test"), None, None, s!("main"), target, 0, 0, &mut code, Some(&mut err)) };
        if r.is_err() {
            let e = err.map(|e| unsafe { String::from_utf8_lossy(std::slice::from_raw_parts(e.GetBufferPointer() as *const u8, e.GetBufferSize())).into_owned() });
            panic!("compile: {e:?}");
        }
        let c = code.unwrap();
        unsafe { std::slice::from_raw_parts(c.GetBufferPointer() as *const u8, c.GetBufferSize()) }.to_vec()
    }

    fn buffer(dev: &ID3D12Device, ty: D3D12_HEAP_TYPE, len: u64, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: len, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, Flags: flags, ..Default::default()
        };
        let mut r: Option<ID3D12Resource> = None;
        unsafe { dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: ty, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut r) }.unwrap();
        r.unwrap()
    }

    fn upload(dev: &ID3D12Device, bytes: &[u8]) -> ID3D12Resource {
        let r = buffer(dev, D3D12_HEAP_TYPE_UPLOAD, bytes.len().max(256) as u64, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
        unsafe {
            let mut p = std::ptr::null_mut();
            r.Map(0, None, Some(&mut p)).unwrap();
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), p as *mut u8, bytes.len());
        }
        r
    }

    fn sig(dev: &ID3D12Device, ty: D3D12_INDIRECT_ARGUMENT_TYPE, stride: u32) -> ID3D12CommandSignature {
        let a = D3D12_INDIRECT_ARGUMENT_DESC { Type: ty, ..Default::default() };
        let d = D3D12_COMMAND_SIGNATURE_DESC { ByteStride: stride, NumArgumentDescs: 1, pArgumentDescs: &a, NodeMask: 0 };
        let mut s: Option<ID3D12CommandSignature> = None;
        unsafe { dev.CreateCommandSignature(&d, None, &mut s) }.unwrap();
        s.unwrap()
    }

    fn root(dev: &ID3D12Device, params: &[D3D12_ROOT_PARAMETER]) -> ID3D12RootSignature {
        let d = D3D12_ROOT_SIGNATURE_DESC { NumParameters: params.len() as u32, pParameters: params.as_ptr(), Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE, ..Default::default() };
        let mut blob: Option<ID3DBlob> = None;
        unsafe { D3D12SerializeRootSignature(&d, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None) }.unwrap();
        let b = blob.unwrap();
        unsafe { dev.CreateRootSignature(0, std::slice::from_raw_parts(b.GetBufferPointer() as *const u8, b.GetBufferSize())) }.unwrap()
    }

    fn param(ty: D3D12_ROOT_PARAMETER_TYPE, register: u32, space: u32, vis: D3D12_SHADER_VISIBILITY) -> D3D12_ROOT_PARAMETER {
        D3D12_ROOT_PARAMETER { ParameterType: ty, Anonymous: D3D12_ROOT_PARAMETER_0 { Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: register, RegisterSpace: space } }, ShaderVisibility: vis }
    }

    #[test]
    fn indirect_draws_and_dispatches_through_the_games_shapes_on_warp() {
        let dev: ID3D12Device = unsafe {
            let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            let mut d: Option<ID3D12Device> = None;
            D3D12CreateDevice(&f.EnumWarpAdapter::<IDXGIAdapter>().unwrap(), D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
            d.unwrap()
        };
        let q: ID3D12CommandQueue = unsafe { dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }) }.unwrap();
        let al: ID3D12CommandAllocator = unsafe { dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.unwrap();
        let l: ID3D12GraphicsCommandList = unsafe { dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &al, None) }.unwrap();
        let space = crate::views::REMAINDER_SPACE;

        // The draw: points, one per vertex, each writing its vertex index with s2 and v0_bias (from
        // b1, as converted vertex programs read them) into a UAV at that index. The record asks for
        // 4 vertices from start vertex 5.
        let vs = compile(
            &format!("cbuffer D : register(b1, space{space}) {{ uint4 vb[16]; uint s2; uint v0_bias; }}\n\
             struct O {{ float4 p : SV_Position; nointerpolation uint v : V; }};\n\
             O main(uint id : SV_VertexID) {{ O o; o.p = float4(0, 0, 0, 1); o.v = id + s2 * 1000 + v0_bias * 100000; return o; }}"),
            s!("vs_5_1"),
        );
        let ps = compile("RWStructuredBuffer<uint> u : register(u0);\nstruct I { float4 p : SV_Position; nointerpolation uint v : V; };\nfloat4 main(I i) : SV_Target { uint id = i.v % 1000; InterlockedMax(u[id], i.v); return 0; }", s!("ps_5_1"));
        let rs = root(&dev, &[
            param(D3D12_ROOT_PARAMETER_TYPE_CBV, 1, space, D3D12_SHADER_VISIBILITY_VERTEX),
            param(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, 0, D3D12_SHADER_VISIBILITY_ALL),
        ]);
        let mut pd = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            pRootSignature: unsafe { std::mem::transmute_copy(&rs) },
            VS: D3D12_SHADER_BYTECODE { pShaderBytecode: vs.as_ptr() as _, BytecodeLength: vs.len() },
            PS: D3D12_SHADER_BYTECODE { pShaderBytecode: ps.as_ptr() as _, BytecodeLength: ps.len() },
            SampleMask: u32::MAX,
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT,
            NumRenderTargets: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        pd.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        pd.RasterizerState = D3D12_RASTERIZER_DESC { FillMode: D3D12_FILL_MODE_SOLID, CullMode: D3D12_CULL_MODE_NONE, DepthClipEnable: true.into(), ..Default::default() };
        pd.BlendState.RenderTarget[0].RenderTargetWriteMask = 0xf;
        let pso: ID3D12PipelineState = unsafe { dev.CreateGraphicsPipelineState(&pd) }.unwrap();

        // A 1x1 target, the UAV, the records.
        let rt_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 1, Height: 1, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, ..Default::default()
        };
        let mut rt: Option<ID3D12Resource> = None;
        unsafe { dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None, &mut rt) }.unwrap();
        let rt = rt.unwrap();
        let rtv_heap: ID3D12DescriptorHeap = unsafe { dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: 1, ..Default::default() }) }.unwrap();
        let rtv = unsafe { rtv_heap.GetCPUDescriptorHandleForHeapStart() };
        unsafe { dev.CreateRenderTargetView(&rt, None, rtv) };
        let uav = buffer(&dev, D3D12_HEAP_TYPE_DEFAULT, 256, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        // Draw record {VertexCount 4, InstanceCount 1, StartVertex 5, StartInstance 0}; then a
        // dispatch record {2, 1, 1} at +32 (the dispatch writes groups into the UAV's top half).
        let mut rec = [0u32; 16];
        rec[..4].copy_from_slice(&[4, 1, 5, 0]);
        rec[8..11].copy_from_slice(&[2, 1, 1]);
        let records = upload(&dev, bytemuck(&rec));
        // The processor-written draw constants (vb table zero; s2 and v0_bias written as 0).
        let consts = upload(&dev, &[0u8; 512]);

        let cs = compile("RWStructuredBuffer<uint> u : register(u0);\n[numthreads(1,1,1)] void main(uint3 g : SV_GroupID) { u[32 + g.x] = 7000 + g.x; }", s!("cs_5_1"));
        let crs = root(&dev, &[param(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, 0, D3D12_SHADER_VISIBILITY_ALL)]);
        let cpso: ID3D12PipelineState = unsafe {
            dev.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC { pRootSignature: std::mem::transmute_copy(&crs), CS: D3D12_SHADER_BYTECODE { pShaderBytecode: cs.as_ptr() as _, BytecodeLength: cs.len() }, ..Default::default() })
        }
        .unwrap();

        let (draw_sig, dispatch_sig) = (sig(&dev, D3D12_INDIRECT_ARGUMENT_TYPE_DRAW, 16), sig(&dev, D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, 12));
        let mut page = Page::default();
        let mut held = Vec::new();
        unsafe {
            l.SetGraphicsRootSignature(&rs);
            l.SetPipelineState(&pso);
            l.OMSetRenderTargets(1, Some(&rtv), false, None);
            l.RSSetViewports(&[D3D12_VIEWPORT { Width: 1.0, Height: 1.0, MaxDepth: 1.0, ..Default::default() }]);
            l.RSSetScissorRects(&[windows::Win32::Foundation::RECT { right: 1, bottom: 1, ..Default::default() }]);
            l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_POINTLIST);
            l.SetGraphicsRootUnorderedAccessView(1, uav.GetGPUVirtualAddress());
            let slot = patch(&l, &dev, &mut page, (&consts, 0), (&records, 0), Shape::Draw, |r| held.push(r.clone())).unwrap();
            l.SetGraphicsRootConstantBufferView(0, slot);
            l.ExecuteIndirect(&draw_sig, 1, &records, 0, None, 0);
            l.SetComputeRootSignature(&crs);
            l.SetPipelineState(&cpso);
            l.SetComputeRootUnorderedAccessView(0, uav.GetGPUVirtualAddress());
            l.ExecuteIndirect(&dispatch_sig, 1, &records, 32, None, 0);
        }
        let rb = buffer(&dev, D3D12_HEAP_TYPE_READBACK, 256, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        unsafe {
            l.ResourceBarrier(&[transition(&uav, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            l.CopyBufferRegion(&rb, 0, &uav, 0, 256);
            l.Close().unwrap();
            q.ExecuteCommandLists(&[Some(l.cast().unwrap())]);
            let f: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            q.Signal(&f, 1).unwrap();
            let e = CreateEventW(None, false, false, None).unwrap();
            f.SetEventOnCompletion(1, e).unwrap();
            WaitForSingleObject(e, INFINITE);
            let mut p = std::ptr::null_mut();
            rb.Map(0, None, Some(&mut p)).unwrap();
            let got = std::slice::from_raw_parts(p as *const u32, 64);
            // Four vertices; the vertex index counts from 0 (WARP), which is why converted programs
            // take the start vertex from b1: s2 = 5 and v0_bias = 5 (a Draw) reached them from the
            // record on the card, not from the processor's constants (written as 0).
            for v in 0..4u32 {
                assert_eq!(got[v as usize], v + 5 * 1000 + 5 * 100000, "vertex {v}");
            }
            assert_eq!(got[4], 0, "four vertices, as the record asks");
            assert_eq!(&got[32..35], &[7000, 7001, 0], "the dispatch's two groups");
        }
        assert_eq!(held.len(), 1);
    }

    /// What SV_VertexID holds on an adapter (WARP or the card): a Draw from start vertex 5 and a
    /// DrawIndexed with base vertex 7 over indices 0..3; and whether it has Shader Model 6.8
    /// (SV_StartVertexLocation, lane D). Run: `cargo test -p gfx --lib indirect::tests::card_vertex_ids -- --ignored --nocapture`.
    fn vertex_ids(warp: bool) {
        let dev: ID3D12Device = unsafe {
            let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            let a: IDXGIAdapter = if warp { f.EnumWarpAdapter().unwrap() } else { f.EnumAdapters(0).unwrap() };
            let mut d: Option<ID3D12Device> = None;
            D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
            d.unwrap()
        };
        let mut sm = D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_SHADER_MODEL(0x68) };
        let ok = unsafe { dev.CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &mut sm as *mut _ as _, size_of_val(&sm) as u32) }.is_ok();
        println!("highest shader model: {:#x} (query {})", sm.HighestShaderModel.0, if ok { "ok" } else { "refused" });
        let vs = compile("struct O { float4 p : SV_Position; nointerpolation uint v : V; };
O main(uint id : SV_VertexID) { O o; o.p = float4(0, 0, 0, 1); o.v = id; return o; }", s!("vs_5_1"));
        let ps = compile("RWStructuredBuffer<uint> u : register(u0);
struct I { float4 p : SV_Position; nointerpolation uint v : V; };
float4 main(I i) : SV_Target { InterlockedAdd(u[i.v], 1); return 0; }", s!("ps_5_1"));
        let rs = root(&dev, &[param(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, 0, D3D12_SHADER_VISIBILITY_ALL)]);
        let mut pd = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            pRootSignature: unsafe { std::mem::transmute_copy(&rs) },
            VS: D3D12_SHADER_BYTECODE { pShaderBytecode: vs.as_ptr() as _, BytecodeLength: vs.len() },
            PS: D3D12_SHADER_BYTECODE { pShaderBytecode: ps.as_ptr() as _, BytecodeLength: ps.len() },
            SampleMask: u32::MAX, PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT, NumRenderTargets: 0,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, ..Default::default()
        };
        pd.RasterizerState = D3D12_RASTERIZER_DESC { FillMode: D3D12_FILL_MODE_SOLID, CullMode: D3D12_CULL_MODE_NONE, DepthClipEnable: true.into(), ForcedSampleCount: 1, ..Default::default() };
        let pso: ID3D12PipelineState = unsafe { dev.CreateGraphicsPipelineState(&pd) }.unwrap();
        let q: ID3D12CommandQueue = unsafe { dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }) }.unwrap();
        let al: ID3D12CommandAllocator = unsafe { dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.unwrap();
        let l: ID3D12GraphicsCommandList = unsafe { dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &al, None) }.unwrap();
        let uav = buffer(&dev, D3D12_HEAP_TYPE_DEFAULT, 512, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        let ib = upload(&dev, bytemuck(&[0u32, 1, 2, 3]));
        let rb = buffer(&dev, D3D12_HEAP_TYPE_READBACK, 512, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        unsafe {
            l.SetGraphicsRootSignature(&rs);
            l.SetPipelineState(&pso);
            l.RSSetViewports(&[D3D12_VIEWPORT { Width: 1.0, Height: 1.0, MaxDepth: 1.0, ..Default::default() }]);
            l.RSSetScissorRects(&[windows::Win32::Foundation::RECT { right: 1, bottom: 1, ..Default::default() }]);
            l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_POINTLIST);
            l.SetGraphicsRootUnorderedAccessView(0, uav.GetGPUVirtualAddress());
            l.DrawInstanced(4, 1, 5, 0);
            l.SetGraphicsRootUnorderedAccessView(0, uav.GetGPUVirtualAddress() + 256);
            l.IASetIndexBuffer(Some(&D3D12_INDEX_BUFFER_VIEW { BufferLocation: ib.GetGPUVirtualAddress(), SizeInBytes: 16, Format: DXGI_FORMAT_R32_UINT }));
            l.DrawIndexedInstanced(4, 1, 0, 7, 0);
            l.ResourceBarrier(&[transition(&uav, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            l.CopyBufferRegion(&rb, 0, &uav, 0, 512);
            l.Close().unwrap();
            q.ExecuteCommandLists(&[Some(l.cast().unwrap())]);
            let f: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            q.Signal(&f, 1).unwrap();
            let e = CreateEventW(None, false, false, None).unwrap();
            f.SetEventOnCompletion(1, e).unwrap();
            WaitForSingleObject(e, INFINITE);
            let mut p = std::ptr::null_mut();
            rb.Map(0, None, Some(&mut p)).unwrap();
            let got = std::slice::from_raw_parts(p as *const u32, 128);
            let ids = |at: usize| (0..64).filter(|&i| got[at + i] != 0).collect::<Vec<_>>();
            println!("SV_VertexID: Draw(4, start 5) -> {:?}; DrawIndexed(indices 0..3, base 7) -> {:?}", ids(0), ids(64));
        }
    }

    #[test]
    #[ignore]
    fn warp_vertex_ids() {
        vertex_ids(true)
    }

    #[test]
    #[ignore]
    fn card_vertex_ids() {
        vertex_ids(false)
    }

    fn bytemuck(w: &[u32]) -> &[u8] {
        unsafe { std::slice::from_raw_parts(w.as_ptr() as *const u8, w.len() * 4) }
    }
}
