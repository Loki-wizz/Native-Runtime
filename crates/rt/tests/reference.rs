//! Plan 7's check: each lifted program against the reference executor. The console program
//! runs on the processor (`shader::reference`); lane D's HLSL runs on WARP. Outputs are
//! compared bit for bit (a NaN matches any NaN).
//!
//! ponytail: slice-1 programs read no inputs, so the HLSL's body runs as a compute shader that
//! stores the `Out` fields; once programs take inputs the check moves to the real pixel and
//! vertex stages fed from the same inputs.

use shader::reference::{self, Wave};
use std::ffi::c_void;
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D::{ID3DBlob, D3D_FEATURE_LEVEL_11_0};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject, INFINITE};

/// The `Out` fields of lifted HLSL, in declaration order.
fn fields(hlsl: &str) -> Vec<String> {
    let Some(s) = hlsl.split("struct Out {").nth(1) else { return vec![] };
    s.split("};").next().unwrap().lines().filter_map(|l| l.trim().strip_prefix("float4 ").map(|r| r.split(':').next().unwrap().trim().to_string())).collect()
}

/// The lifted body as a compute shader: `Out` fields stored at `base` + 16 * k.
fn as_compute(hlsl: &str, f: &[String]) -> String {
    let mut s = hlsl.replace("Out main()", "Out lifted()");
    s += "RWByteAddressBuffer outp : register(u0);\ncbuffer B : register(b0) { uint base; };\n[numthreads(1, 1, 1)]\nvoid main() {\n    Out o = lifted();\n";
    for (k, n) in f.iter().enumerate() {
        s += &format!("    outp.Store4(base + {}, asuint(o.{n}));\n", 16 * k);
    }
    s + "}\n"
}

/// The reference's exports as the HLSL fields would hold them: `o{n}` for colour target n.
fn expected(d: &reference::Done, f: &[String]) -> Result<Vec<[Option<u32>; 4]>, String> {
    f.iter()
        .map(|n| {
            let t: u32 = n.strip_prefix('o').and_then(|t| t.parse().ok()).ok_or(format!("field {n}"))?;
            let e = d.exports.iter().find(|e| e.target == t).ok_or(format!("no export to target {t}"))?;
            let lane = e.exec.trailing_zeros() as usize;
            Ok([0, 1, 2, 3].map(|k| e.component(lane, k)))
        })
        .collect()
}

fn same(a: u32, b: u32) -> bool {
    a == b || f32::from_bits(a).is_nan() && f32::from_bits(b).is_nan()
}

struct Warp {
    dev: ID3D12Device,
    queue: ID3D12CommandQueue,
    alloc: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    root: ID3D12RootSignature,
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
            let params = [
                D3D12_ROOT_PARAMETER { ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV, Anonymous: D3D12_ROOT_PARAMETER_0 { Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 0, RegisterSpace: 0 } }, ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL },
                D3D12_ROOT_PARAMETER { ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS, Anonymous: D3D12_ROOT_PARAMETER_0 { Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: 1 } }, ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL },
            ];
            let rs = D3D12_ROOT_SIGNATURE_DESC { NumParameters: 2, pParameters: params.as_ptr(), ..Default::default() };
            let mut blob: Option<ID3DBlob> = None;
            D3D12SerializeRootSignature(&rs, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None).unwrap();
            let blob = blob.unwrap();
            let root = dev.CreateRootSignature(0, std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize())).unwrap();
            Warp { dev, queue, alloc, list, root }
        }
    }

    /// Runs each compute shader once, shader k storing at 128 * k; returns the buffer's words.
    fn run(&self, shaders: &[Vec<u8>]) -> Vec<u32> {
        unsafe {
            let size = (shaders.len() as u64 * 128).max(256);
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
            let mut out: Option<ID3D12Resource> = None;
            self.dev.CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut out).unwrap();
            let out = out.unwrap();
            let mut psos = vec![];
            self.list.SetComputeRootSignature(&self.root);
            self.list.SetComputeRootUnorderedAccessView(0, out.GetGPUVirtualAddress());
            for (k, code) in shaders.iter().enumerate() {
                let pd = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::ManuallyDrop::new(Some(self.root.clone())),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr() as *const c_void, BytecodeLength: code.len() },
                    ..Default::default()
                };
                let pso: ID3D12PipelineState = self.dev.CreateComputePipelineState(&pd).unwrap();
                drop(std::mem::ManuallyDrop::into_inner(pd.pRootSignature));
                self.list.SetPipelineState(&pso);
                self.list.SetComputeRoot32BitConstant(1, k as u32 * 128, 0);
                self.list.Dispatch(1, 1, 1);
                psos.push(pso);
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
            out.Map(0, None, Some(&mut p)).unwrap();
            let words = std::slice::from_raw_parts(p as *const u32, size as usize / 4).to_vec();
            self.alloc.Reset().unwrap();
            self.list.Reset(&self.alloc, None).unwrap();
            words
        }
    }
}

#[test]
fn lifted_programs_agree_with_the_reference_executor() {
    let dxc = shader::dxc::Dxc::new().unwrap();
    let mut progs = vec![];
    for e in std::fs::read_dir(shader::programs_dir()).expect("extracted programs (shader-tool extract)") {
        let p = e.unwrap().path();
        if p.extension().is_some_and(|x| x == "prog") {
            progs.push((p.file_stem().unwrap().to_string_lossy().into_owned(), shader::store::Program::from_bytes(&std::fs::read(&p).unwrap()).unwrap()));
        }
    }
    progs.sort_by(|a, b| a.0.cmp(&b.0));
    let (mut lifted, mut void, mut unchecked) = (0, 0, 0);
    let mut cases = vec![];
    let mut shaders = vec![];
    for (key, p) in &progs {
        let Ok(l) = shader::lift::lift(key, p) else { continue };
        lifted += 1;
        if l.void {
            void += 1;
            continue;
        }
        let code = shader::isa::decode(&p.code).unwrap();
        // Orchestrator (train fix): the lifter may run ahead of the reference. A program the
        // reference cannot execute yet is counted unchecked, not failed; lane F owns closing it.
        let done = match reference::run(&code, Wave::new(64), &reference::Memory::default(), 1 << 20) {
            Ok(d) => d,
            Err(e) => {
                unchecked += 1;
                if unchecked <= 5 {
                    eprintln!("{key}: lifted but not checked: reference refuses: {e}");
                }
                continue;
            }
        };
        let f = fields(&l.hlsl);
        assert!(!f.is_empty() && f.len() <= 8, "{key}: fields {f:?}");
        let want = expected(&done, &f).unwrap_or_else(|e| panic!("{key}: {e}"));
        let obj = dxc.compile(&as_compute(&l.hlsl, &f), "cs_6_6", shader::lift::DXC_ARGS).unwrap_or_else(|e| panic!("{key}: {e}"));
        cases.push((key.clone(), f, want));
        shaders.push(obj);
    }
    let got = Warp::new().run(&shaders);
    let mut bad = vec![];
    let mut components = 0;
    for (k, (key, f, want)) in cases.iter().enumerate() {
        for (j, w) in want.iter().enumerate() {
            for c in 0..4 {
                let Some(w) = w[c] else { continue };
                let g = got[(k * 128 + j * 16) / 4 + c];
                components += 1;
                if !same(g, w) {
                    bad.push(format!("{key} {}.{c}: WARP {g:#010x} reference {w:#010x}", f[j]));
                }
            }
        }
    }
    let agree = cases.len() - bad.iter().map(|b| b.split(' ').next().unwrap()).collect::<std::collections::BTreeSet<_>>().len();
    eprintln!("lifted {lifted}: checked {} ({components} output components), agree {agree}, disagree {}; no colour output (nothing to compare) {void}", cases.len(), cases.len() - agree);
    eprintln!("lifted but not checked (the reference refuses them): {unchecked}");
    assert!(bad.is_empty(), "{bad:#?}");
    // A floor, so "unchecked" can never quietly swallow the programs that were checked before.
    assert!(cases.len() >= 221, "checked {} programs, fewer than the 221 checked before", cases.len());
}
