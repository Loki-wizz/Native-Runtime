//! The pipeline library on the software renderer: one pipeline for a repeated stream, the key
//! stable when pointers move and new when one program byte changes, the library round trip
//! through its file, a fresh library for another adapter's header, and the warm list rebuilding
//! pipelines without the game.

use super::*;
use std::ffi::CString;
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::{ID3DBlob, D3D_FEATURE_LEVEL_11_0};
use windows::Win32::Graphics::Dxgi::Common::*;

fn warp() -> ID3D12Device {
    unsafe {
        let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let a: IDXGIAdapter = f.EnumWarpAdapter().unwrap();
        let mut d: Option<ID3D12Device> = None;
        D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
        d.unwrap()
    }
}

fn compile(src: &str, target: windows::core::PCSTR) -> Vec<u8> {
    let mut code: Option<ID3DBlob> = None;
    unsafe { D3DCompile(src.as_ptr() as *const _, src.len(), windows::core::s!("t"), None, None, windows::core::s!("main"), target, 0, 0, &mut code, None) }.unwrap();
    let c = code.unwrap();
    unsafe { std::slice::from_raw_parts(c.GetBufferPointer() as *const u8, c.GetBufferSize()) }.to_vec()
}

fn bytes<T>(v: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v as *const T as *const u8, std::mem::size_of::<T>()) }
}

/// A stream in the game's layout (X-160): subobject types at fixed offsets, pointer-holding
/// contents at +8, the rest at +4.
fn stream(root: &ID3D12RootSignature, vs: &[u8], ps: &[u8], elements: &[u8], count: u32) -> Vec<u8> {
    let mut s = vec![0u8; 0x2b0];
    let mut put = |o: usize, b: &[u8]| s[o..o + b.len()].copy_from_slice(b);
    put(0x00, &0u32.to_le_bytes());
    put(0x08, &(root.as_raw() as u64).to_le_bytes());
    for (o, t, code) in [(0x10, 1u32, vs), (0x28, 2, ps)] {
        put(o, &t.to_le_bytes());
        put(o + 8, &(code.as_ptr() as u64).to_le_bytes());
        put(o + 16, &(code.len() as u64).to_le_bytes());
    }
    for (o, t) in [(0x40, 3u32), (0x58, 4), (0x70, 5)] {
        put(o, &t.to_le_bytes());
    }
    let mut blend = D3D12_BLEND_DESC::default();
    blend.RenderTarget[0] = D3D12_RENDER_TARGET_BLEND_DESC { SrcBlend: D3D12_BLEND_ONE, DestBlend: D3D12_BLEND_ZERO, BlendOp: D3D12_BLEND_OP_ADD, SrcBlendAlpha: D3D12_BLEND_ONE, DestBlendAlpha: D3D12_BLEND_ZERO, BlendOpAlpha: D3D12_BLEND_OP_ADD, LogicOp: D3D12_LOGIC_OP_NOOP, RenderTargetWriteMask: 0xf, ..Default::default() };
    assert_eq!(std::mem::size_of::<D3D12_BLEND_DESC>(), 0x148);
    put(0x88, &8u32.to_le_bytes());
    put(0x8c, bytes(&blend));
    put(0x1d8, &9u32.to_le_bytes());
    put(0x1dc, &u32::MAX.to_le_bytes());
    let rast = D3D12_RASTERIZER_DESC { FillMode: D3D12_FILL_MODE_SOLID, CullMode: D3D12_CULL_MODE_NONE, DepthClipEnable: true.into(), ..Default::default() };
    put(0x1e0, &10u32.to_le_bytes());
    put(0x1e4, bytes(&rast));
    assert_eq!(std::mem::size_of::<D3D12_DEPTH_STENCIL_DESC1>(), 56);
    put(0x210, &0x15u32.to_le_bytes());
    put(0x214, bytes(&D3D12_DEPTH_STENCIL_DESC1::default()));
    put(0x250, &0x11u32.to_le_bytes());
    put(0x254, bytes(&DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }));
    put(0x260, &0x0cu32.to_le_bytes());
    put(0x268, &(elements.as_ptr() as u64).to_le_bytes());
    put(0x270, &count.to_le_bytes());
    put(0x278, &0x0eu32.to_le_bytes());
    put(0x27c, &(D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE.0 as u32).to_le_bytes());
    let mut rt = D3D12_RT_FORMAT_ARRAY { NumRenderTargets: 1, ..Default::default() };
    rt.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    assert_eq!(std::mem::size_of::<D3D12_RT_FORMAT_ARRAY>(), 36);
    put(0x280, &0x0fu32.to_le_bytes());
    put(0x284, bytes(&rt));
    put(0x2a8, &0x10u32.to_le_bytes());
    s
}

/// One input element (POSITION, float3) naming `name`.
fn element(name: &CString) -> Vec<u8> {
    let e = D3D12_INPUT_ELEMENT_DESC { SemanticName: windows::core::PCSTR(name.as_ptr() as *const u8), Format: DXGI_FORMAT_R32G32B32_FLOAT, InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, ..Default::default() };
    assert_eq!(std::mem::size_of::<D3D12_INPUT_ELEMENT_DESC>(), ELEMENT);
    bytes(&e).to_vec()
}

#[test]
fn the_library_keys_stores_reloads_and_warms_pipelines() {
    let d = std::env::temp_dir().join(format!("pipelib-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    *TEST_DIR.lock().unwrap() = Some(d.clone());
    let dev = warp();
    let desc = D3D12_ROOT_SIGNATURE_DESC { Flags: D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT, ..Default::default() };
    let mut blob: Option<ID3DBlob> = None;
    unsafe { D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None) }.unwrap();
    let blob = blob.unwrap();
    let blob = unsafe { std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize()) }.to_vec();
    let root: ID3D12RootSignature = unsafe { dev.CreateRootSignature(0, &blob) }.unwrap();
    root_made(root.as_raw() as usize, &blob);
    let vs = compile("float4 main(float3 p : POSITION) : SV_Position { return float4(p, 1); }", windows::core::s!("vs_5_1"));
    let ps = compile("float4 main() : SV_Target { return 1; }", windows::core::s!("ps_5_1"));
    let cs = compile("[numthreads(1,1,1)] void main() {}", windows::core::s!("cs_5_1"));
    let pos = CString::new("POSITION").unwrap();
    let el = element(&pos);
    *LIB.lock().unwrap() = open(&dev);
    assert!(LIB.lock().unwrap().is_some(), "WARP has pipeline libraries");

    // One pipeline for a repeated stream.
    let made = std::sync::atomic::AtomicU32::new(0);
    let dev2: ID3D12Device2 = dev.cast().unwrap();
    let mk = |desc: &D3D12_PIPELINE_STATE_STREAM_DESC| {
        made.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        unsafe { dev2.CreatePipelineState::<ID3D12PipelineState>(desc) }
    };
    let mut s1 = stream(&root, &vs, &ps, &el, 1);
    let p1 = graphics(&mut s1, mk).unwrap();
    let (loaded, repeats) = (LOADED.get(), REPEATS.get());
    let p2 = graphics(&mut s1.clone(), mk).unwrap();
    assert_eq!(made.load(std::sync::atomic::Ordering::SeqCst), 1, "a repeat is loaded from the library, not made again");
    assert_eq!((LOADED.get() - loaded, REPEATS.get() - repeats), (1, 1));
    assert!(MAP.lock().unwrap().as_ref().is_none_or(|m| m.is_empty()), "a game-made pipeline is not held");

    // The key: stable when pointers move, new when one program byte changes.
    let k1 = graphics_key(&s1).unwrap().0;
    let (vs2, ps2, pos2) = (vs.clone(), ps.clone(), CString::new("POSITION").unwrap());
    let el2 = element(&pos2);
    let s2 = stream(&root, &vs2, &ps2, &el2, 1);
    assert_ne!(word(&s1, 0x18), word(&s2, 0x18));
    assert_eq!(graphics_key(&s2).unwrap().0, k1, "the same content at new addresses");
    let mut s4 = s2.clone();
    for r in padding() {
        s4[r].fill(0xcc); // what a stack leaves in padding
    }
    assert_eq!(graphics_key(&s4).unwrap().0, k1, "padding is not content");
    let mut ps3 = ps.clone();
    *ps3.last_mut().unwrap() ^= 1;
    assert_ne!(graphics_key(&stream(&root, &vs, &ps3, &el, 1)).unwrap().0, k1, "one program byte changed");

    // A compute pipeline the same way.
    let cdesc = D3D12_COMPUTE_PIPELINE_STATE_DESC { pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())), CS: D3D12_SHADER_BYTECODE { pShaderBytecode: cs.as_ptr() as *const _, BytecodeLength: cs.len() }, ..Default::default() };
    let c1 = compute(&cdesc, &cs, |d| unsafe { dev.CreateComputePipelineState::<ID3D12PipelineState>(d) }).unwrap();
    let kc = compute_key(root_of(root.as_raw() as usize).unwrap(), &cs).0;

    // The library round-trips through its file: a fresh map, the library reopened, the pipeline loaded.
    flush();
    assert!(d.join("library.bin").exists() && d.join("warm.tsv").exists());
    *MAP.lock().unwrap() = None;
    *LIB.lock().unwrap() = open(&dev);
    let loaded = LOADED.get();
    let p3 = graphics(&mut s1, |_| panic!("made again: not loaded from the library")).unwrap();
    assert_eq!(LOADED.get(), loaded + 1);
    drop((p1, p2, p3, c1));

    // The warm list rebuilds both without the game: a fresh map and a fresh root registry, the
    // rows read back from the file, one stale row (its root file gone) dropped.
    *MAP.lock().unwrap() = None;
    *ROOTS.lock().unwrap() = None;
    // A key the game asked for already this run is not warmed into the map: a fresh run's list.
    *WARM.lock().unwrap() = None;
    let mut rows = read_warm(&d.join("warm.tsv"));
    assert_eq!(rows.iter().map(|r| r.0).collect::<Vec<_>>(), [k1, kc], "both rows, in order of first use");
    let mut stale = rows[0].1.clone();
    stale.root ^= 1;
    rows.push((1, stale));
    let (warmed, gone) = (WARMED.get(), STALE.get());
    warm_up(&dev, rows);
    assert_eq!((WARMED.get() - warmed, STALE.get() - gone), (2, 1));
    let held = |k| MAP.lock().unwrap().as_ref().is_some_and(|m| m.contains_key(&k));
    assert!(held(k1) && held(kc), "both warmed into the map");
    let hits = MAP_HITS.get();
    // (The root registry was rebuilt from the warm-up's own root object; the game's root object
    // is registered again when the game makes it.)
    root_made(root.as_raw() as usize, &blob);
    let _ = graphics(&mut stream(&root, &vs2, &ps2, &el2, 1), |_| panic!("not warmed")).unwrap();
    assert!(MAP_HITS.get() > hits, "a warmed pipeline is a map hit");
    assert!(!held(k1) && held(kc), "the first ask takes the warmed pipeline out of the map");
    // Asked already: the warm-up keeps its rebuild out of the map.
    warm_up(&dev, read_warm(&d.join("warm.tsv")).into_iter().filter(|r| r.0 == k1).collect());
    assert!(!held(k1), "a pipeline the game asked for is not warmed into the map");

    // Another adapter's header starts a fresh library, the old file kept.
    flush();
    let mut f = std::fs::read(d.join("library.bin")).unwrap();
    f[8] ^= 0xff; // the vendor
    std::fs::write(d.join("library.bin"), f).unwrap();
    *LIB.lock().unwrap() = open(&dev);
    assert!(d.join("library.old").exists(), "the other adapter's library set aside");
    let n = name(k1);
    let l = library().unwrap();
    assert!(unsafe { l.LoadPipeline::<_, ID3D12PipelineState>(PCWSTR(n.as_ptr()), &D3D12_PIPELINE_STATE_STREAM_DESC { SizeInBytes: s1.len(), pPipelineStateSubobjectStream: s1.as_mut_ptr() as *mut _ }) }.is_err(), "a fresh library holds nothing");
    let _ = std::mem::ManuallyDrop::into_inner(cdesc.pRootSignature);
    *TEST_DIR.lock().unwrap() = None;
    let _ = std::fs::remove_dir_all(&d);
}
