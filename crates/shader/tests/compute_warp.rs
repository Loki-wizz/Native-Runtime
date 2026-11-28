//! Lane H: lifted compute programs dispatched on WARP (the software renderer) with known answers.
//! Each synthetic console program is lifted, a store of chosen registers per thread is added at
//! the end of main, and the stored values are compared with what the guide's meanings give.
//! This proves the emitted HLSL runs as intended on a D3D12 device; the console-against-lifted
//! check over the game's programs is lane F's reference check.

use shader::lift::{lift_with, Env, DXC_ARGS};
use shader::store::Program;
use std::ffi::c_void;
use windows::Win32::Graphics::Direct3D::{ID3DBlob, D3D_FEATURE_LEVEL_11_0};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;

const CODE_END: u32 = 0xbf9f_0000;

/// A compute program with its 28-byte dispatch blob: word 4 bit 20 = wave32, word 5 DX10 clamp,
/// word 6 = `rsrc2` (LDS size bits 23:15).
fn cs(words: &[u32], wave32: bool, rsrc2: u32) -> Program {
    let mut blob = vec![0u8; 28];
    blob[16..20].copy_from_slice(&((wave32 as u32) << 20).to_le_bytes());
    blob[20..24].copy_from_slice(&(1u32 << 21).to_le_bytes());
    blob[24..28].copy_from_slice(&rsrc2.to_le_bytes());
    let mut w = words.to_vec();
    w.push(CODE_END);
    Program { stage: 7, code: w.iter().flat_map(|x| x.to_le_bytes()).collect(), layout: vec![], extra: vec![blob] }
}

struct Warp {
    dev: ID3D12Device,
    queue: ID3D12CommandQueue,
    alloc: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    value: u64,
}

impl Warp {
    fn new() -> Warp {
        unsafe {
            let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            let a: IDXGIAdapter1 = f.EnumWarpAdapter().unwrap();
            let mut dev: Option<ID3D12Device> = None;
            D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_11_0, &mut dev).unwrap();
            let dev = dev.unwrap();
            let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
            let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            Warp { dev, queue, alloc, list, fence, value: 0 }
        }
    }

    /// The device's wave lane counts (min, max).
    fn lanes(&self) -> (u32, u32) {
        let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
        unsafe { self.dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &mut o as *mut _ as *mut c_void, std::mem::size_of_val(&o) as u32).unwrap() };
        (o.WaveLaneCountMin, o.WaveLaneCountMax)
    }

    /// Runs `hlsl` (cs_6_6, one root UAV at u0 space7) as `groups` groups; returns the UAV's words.
    fn run(&mut self, hlsl: &str, groups: u32, words: usize) -> Vec<u32> {
        let d = shader::dxc::Dxc::new().unwrap();
        let code = d.compile(hlsl, "cs_6_6", DXC_ARGS).unwrap_or_else(|e| panic!("{e}\n{hlsl}"));
        unsafe {
            let p = D3D12_ROOT_PARAMETER { ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV, Anonymous: D3D12_ROOT_PARAMETER_0 { Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 0, RegisterSpace: 7 } }, ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL };
            let rs = D3D12_ROOT_SIGNATURE_DESC { NumParameters: 1, pParameters: &p, ..Default::default() };
            let mut blob: Option<ID3DBlob> = None;
            D3D12SerializeRootSignature(&rs, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None).unwrap();
            let blob = blob.unwrap();
            let root: ID3D12RootSignature = self.dev.CreateRootSignature(0, std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize())).unwrap();
            let pd = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr() as *const c_void, BytecodeLength: code.len() },
                ..Default::default()
            };
            let pso: ID3D12PipelineState = self.dev.CreateComputePipelineState(&pd).unwrap();
            drop(std::mem::ManuallyDrop::into_inner(pd.pRootSignature));
            let size = (words * 4).max(256) as u64;
            let hp = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_CUSTOM, CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, MemoryPoolPreference: D3D12_MEMORY_POOL_L0, ..Default::default() };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: size,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let mut r: Option<ID3D12Resource> = None;
            self.dev.CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r).unwrap();
            let r = r.unwrap();
            let mut ptr = std::ptr::null_mut();
            r.Map(0, None, Some(&mut ptr)).unwrap();
            std::ptr::write_bytes(ptr as *mut u8, 0xcd, size as usize);
            self.list.SetComputeRootSignature(&root);
            self.list.SetPipelineState(&pso);
            self.list.SetComputeRootUnorderedAccessView(0, r.GetGPUVirtualAddress());
            self.list.Dispatch(groups, 1, 1);
            self.list.Close().unwrap();
            self.queue.ExecuteCommandLists(&[Some(self.list.cast().unwrap())]);
            self.value += 1;
            self.queue.Signal(&self.fence, self.value).unwrap();
            while self.fence.GetCompletedValue() < self.value {
                std::thread::yield_now();
            }
            self.dev.GetDeviceRemovedReason().unwrap();
            self.alloc.Reset().unwrap();
            self.list.Reset(&self.alloc, None).unwrap();
            std::slice::from_raw_parts(ptr as *const u32, words).to_vec()
        }
    }
}

use windows::core::Interface;

/// The lifted HLSL with `vals` (HLSL expressions) stored as 4 words per thread at the end of
/// main (straight-line programs only: main has a single end).
fn with_store(hlsl: &str, vals: &str) -> String {
    let at = hlsl.rfind('}').unwrap();
    let decl = hlsl.find("[numthreads").unwrap();
    format!("{}RWByteAddressBuffer dbg_ : register(u0, space7);\n{}    dbg_.Store4((gid.x * 1024u + gi) * 16u, uint4({vals}));\n{}", &hlsl[..decl], &hlsl[decl..at], &hlsl[at..])
}

// Encodings (guide 13): VOP2 [30:25] op, [24:17] vdst, [16:9] vsrc1, [8:0] src0; VOPC [24:17] op;
// SOP1 [22:16] sdst, [15:8] op, [7:0] ssrc0; DS w0 [25:18] op (X-536), [15:0] offsets, w1 addr
// 7:0, data0 15:8, vdst 31:24; VOP3 w0 [25:16] op, [7:0] vdst, w1 src0 8:0, src1 17:9.
fn ds(op: u32, off: u32) -> u32 {
    (0b110110 << 26) | (op << 18) | off
}
fn vop3(op: u32, vdst: u32) -> u32 {
    (0b110101 << 26) | (op << 16) | vdst
}

/// What WARP does with a fixed wave size and how it lays threads into waves (report, run by
/// hand): for [WaveSize(32)] and none, and 1-D, 2-D and 3-D groups, whether the pipeline is made,
/// the wave's lane count, and whether every wave is an aligned run of flat thread ids in order
/// (lane i of a wave = flat id first + i, first a multiple of the lane count).
#[test]
#[ignore]
fn warp_wave_size_and_lane_order() {
    let mut w = Warp::new();
    let (lo, hi) = w.lanes();
    eprintln!("WARP wave lanes: {lo}..{hi}");
    for attr in ["[WaveSize(32)]", ""] {
        for [x, y, z] in [[64u32, 1, 1], [128, 1, 1], [8, 8, 1], [16, 4, 2], [12, 12, 1]] {
            let n = (x * y * z) as usize;
            let h = format!("RWByteAddressBuffer o_ : register(u0, space7);\n{attr}[numthreads({x}, {y}, {z})] void main(uint gi : SV_GroupIndex) {{ o_.Store(gi * 4u, WaveGetLaneCount() | (WaveGetLaneIndex() << 8) | (WaveReadLaneFirst(gi) << 16)); }}");
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| w.run(&h, 1, n)));
            let Ok(v) = r else {
                eprintln!("{attr:16} {x}x{y}x{z}: not taken");
                w = Warp::new();
                continue;
            };
            let counts: std::collections::BTreeSet<u32> = v.iter().map(|x| x & 0xff).collect();
            let ordered = v.iter().enumerate().all(|(gi, &x)| {
                let (c, l, f) = (x & 0xff, x >> 8 & 0xff, x >> 16);
                c > 0 && f % c == 0 && f + l == gi as u32
            });
            eprintln!("{attr:16} {x}x{y}x{z}: lane counts {counts:?}, aligned runs of flat ids in order: {ordered}");
        }
    }
}

#[test]
fn lifted_compute_runs_on_warp() {
    let mut w = Warp::new();
    let (lo, hi) = w.lanes();
    eprintln!("WARP wave lanes: {lo}..{hi}");
    // Wave64, groups of 64 and of 128 threads (two console waves).
    // v_lshlrev_b32 v1, 2, v0 ; ds_write_b32 v1, v0 ; s_barrier ; ds_read_b32 v2, v1 offset:4 ;
    // v_cmp_gt_u32 vcc, 40, v0 ; s_bcnt1_i32_b64 s0, vcc ; v_mov_b32 v3, s0 ;
    // v_mbcnt_lo_u32_b32 v4, -1, 0 ; v_mbcnt_hi_u32_b32 v4, -1, v4 ; s_endpgm
    for (wave, group) in [(64u32, 64u32), (64, 128), (32, 64), (32, 32)] {
        // s_bcnt1_i32_b64 (op 16) in wave64, s_bcnt1_i32_b32 (op 15) of vcc_lo in wave32.
        let bcnt = if wave == 64 { 16 } else { 15 };
        let words = [(26 << 25) | (1 << 17) | 130, ds(13, 0), 1, 0xbf8a_0000, ds(54, 4), 1 | 2 << 24, (0x3e << 25) | (196 << 17) | 168, 0xbe80_0000 | (bcnt << 8) | 106, (0x3f << 25) | (3 << 17) | (1 << 9), vop3(869, 4), 193 | 128 << 9, vop3(870, 4), 193 | (256 + 4) << 9, 0xbf81_0000];
        let e = Env { numthreads: Some([group, 1, 1]), ..Default::default() };
        // LDS: 2 x 512 bytes, so the read past the last thread's word stays inside.
        let l = lift_with("t", &cs(&words, wave == 32, 2 << 15), &e).unwrap();
        let out = w.run(&with_store(&l.hlsl, "v2, v3, v4, s0"), 2, 2 * 1024 * 4);
        let wv = wave as usize;
        for g in 0..2usize {
            for t in 0..group as usize {
                let r = &out[(g * 1024 + t) * 4..][..4];
                // v0 = t; each console wave counts its threads below 40.
                let want_count = (0..wv).filter(|l| (t / wv * wv + l) < 40).count() as u32;
                assert_eq!(r[2], (t % wv) as u32, "wave{wave} group {group} thread {t}: v_mbcnt of -1 is the lane in the console wave");
                assert_eq!(r[1], want_count, "wave{wave} group {group} thread {t}: s_bcnt1 of vcc");
                assert_eq!(r[3], want_count, "wave{wave} group {group} thread {t}: s0");
                if t + 1 < group as usize {
                    assert_eq!(r[0], t as u32 + 1, "wave{wave} group {group} thread {t}: the neighbour's LDS word after the barrier");
                }
            }
        }
    }
}

#[test]
fn carry_chain_runs_on_warp() {
    let mut w = Warp::new();
    // v_add_co_u32 v1, vcc, -1, v0 (VOP3B: carry = v0 != 0) ; v_mov_b32 v3, 0 ;
    // v_add_co_ci_u32 v2, vcc, 0, v3, vcc (VOP2: v2 = that carry) ;
    // v_sub_co_u32 v4, s[8:9], v3, v0 (borrow = v0 != 0, into a mask pair) ; s_endpgm
    let words = [vop3(783, 1) | (106 << 8), 193 | 256 << 9, 0x7e06_0280, (40 << 25) | (2 << 17) | (3 << 9) | 128, vop3(784, 4) | (8 << 8), (256 + 3) | (256 << 9), 0xbf81_0000];
    for wave32 in [false, true] {
        let e = Env { numthreads: Some([64, 1, 1]), ..Default::default() };
        let l = lift_with("t", &cs(&words, wave32, 0), &e).unwrap();
        let out = w.run(&with_store(&l.hlsl, "v1, v2, v4, 0u"), 1, 1024 * 4);
        for t in 0..64u32 {
            let r = &out[t as usize * 4..][..4];
            assert_eq!(r[0], t.wrapping_sub(1), "thread {t}: v_add_co_u32 sum");
            assert_eq!(r[1], (t != 0) as u32, "thread {t}: its carry through v_add_co_ci_u32");
            assert_eq!(r[2], 0u32.wrapping_sub(t), "thread {t}: v_sub_co_u32 difference");
        }
    }
}

#[test]
fn masks_and_data_cross_on_warp() {
    let mut w = Warp::new();
    // s_mov_b32 s0, 0x8000ff00 ; s_mov_b32 s1, 3 ; v_cndmask_b32 v1, 0, 1, s[0:1] (a number as a
    // lane mask) ; v_cmp_gt_u32 s[2:3], 5, v0 ; v_mov_b32 v2, s2 ; v_mov_b32 v3, s3 (wave64:
    // the mask as a number) ; s_endpgm
    for wave32 in [true, false] {
        let mut words = vec![0xbe80_03ff, 0x8000_ff00, 0xbe81_03ff, 3, vop3(257, 1), 128 | 129 << 9, vop3(196, 2), 133 | 256 << 9, 0x7e04_0202];
        if !wave32 {
            words.push(0x7e06_0203);
        }
        words.push(0xbf81_0000);
        let e = Env { numthreads: Some([64, 1, 1]), ..Default::default() };
        let l = lift_with("t", &cs(&words, wave32, 0), &e).unwrap();
        let out = w.run(&with_store(&l.hlsl, if wave32 { "v1, v2, 0u, 0u" } else { "v1, v2, v3, 0u" }), 1, 1024 * 4);
        let wv = if wave32 { 32 } else { 64 };
        for t in 0..64usize {
            let r = &out[t * 4..][..4];
            let lane = t % wv;
            let bit = if lane < 32 { 0x8000_ff00u32 >> lane & 1 } else { 3u32 >> (lane - 32) & 1 };
            assert_eq!(r[0], bit, "wave{wv} thread {t}: its bit of the number in s[0:1]");
            assert_eq!(r[1], if t / wv == 0 { 0x1f } else { 0 }, "wave{wv} thread {t}: the console wave's compare mask, low word");
            assert_eq!(r[2], 0, "wave{wv} thread {t}: high word");
        }
    }
}
