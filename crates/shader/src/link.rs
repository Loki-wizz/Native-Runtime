//! The PC's own check of a converted vertex/pixel pair: create the graphics pipeline on WARP
//! (the debug layer's message names a refusal). The root signature is built from the
//! registers the two HLSL texts declare, one descriptor per register, so only the stages'
//! own validation (linkage, signatures) can refuse. Processor only: WARP, never the card.

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;

pub struct Warp {
    pub(crate) dev: ID3D12Device,
    queue: Option<ID3D12InfoQueue>,
}

/// Registers an HLSL text declares: (letter t/u/b/s, number, space).
fn registers(hlsl: &str) -> Vec<(u8, u32, u32)> {
    let mut v = Vec::new();
    for part in hlsl.split("register(").skip(1) {
        let Some(end) = part.find(')') else { continue };
        let body = &part[..end];
        let mut it = body.split(',').map(str::trim);
        let Some(r) = it.next() else { continue };
        let space = it.next().and_then(|s| s.strip_prefix("space")).and_then(|s| s.parse().ok()).unwrap_or(0);
        if let (Some(&l), Ok(n)) = (r.as_bytes().first(), r[1..].parse::<u32>()) {
            if !v.contains(&(l, n, space)) {
                v.push((l, n, space));
            }
        }
    }
    v
}

impl Warp {
    pub fn new() -> Result<Warp, String> {
        unsafe {
            let mut debug: Option<ID3D12Debug> = None;
            if D3D12GetDebugInterface(&mut debug).is_ok() {
                if let Some(d) = &debug {
                    d.EnableDebugLayer();
                }
            }
            let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).map_err(|e| format!("DXGI factory: {e}"))?;
            let a: IDXGIAdapter = f.EnumWarpAdapter().map_err(|e| format!("WARP adapter: {e}"))?;
            let mut dev: Option<ID3D12Device> = None;
            D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_12_0, &mut dev).map_err(|e| format!("D3D12CreateDevice on WARP: {e}"))?;
            let dev = dev.ok_or("no device")?;
            let queue = dev.cast::<ID3D12InfoQueue>().ok();
            Ok(Warp { dev, queue })
        }
    }

    fn messages(&self) -> String {
        let Some(q) = &self.queue else { return String::new() };
        let mut out = Vec::new();
        unsafe {
            for k in 0..q.GetNumStoredMessages() {
                let mut len = 0usize;
                if q.GetMessage(k, None, &mut len).is_err() || len == 0 {
                    continue;
                }
                let mut buf = vec![0u64; len.div_ceil(8)];
                let m = buf.as_mut_ptr() as *mut D3D12_MESSAGE;
                if q.GetMessage(k, Some(m), &mut len).is_ok() && (*m).Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0 {
                    let d = std::slice::from_raw_parts((*m).pDescription, (*m).DescriptionByteLength.saturating_sub(1));
                    out.push(String::from_utf8_lossy(d).into_owned());
                }
            }
            q.ClearStoredMessages();
        }
        out.join(" | ")
    }

    /// Create the pipeline for one pair; Err holds the refusal (debug message or HRESULT).
    pub fn link(&self, vs: &[u8], vs_hlsl: &str, ps: &[u8], ps_hlsl: &str) -> Result<(), String> {
        let mut regs = registers(vs_hlsl);
        for r in registers(ps_hlsl) {
            if !regs.contains(&r) {
                regs.push(r);
            }
        }
        let range = |(l, n, space): (u8, u32, u32)| D3D12_DESCRIPTOR_RANGE1 {
            RangeType: match l {
                b't' => D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                b'u' => D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
                b'b' => D3D12_DESCRIPTOR_RANGE_TYPE_CBV,
                _ => D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER,
            },
            NumDescriptors: 1,
            BaseShaderRegister: n,
            RegisterSpace: space,
            Flags: if l == b's' { D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE } else { D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE | D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE },
            OffsetInDescriptorsFromTableStart: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
        };
        let views: Vec<_> = regs.iter().filter(|r| r.0 != b's').map(|&r| range(r)).collect();
        let samps: Vec<_> = regs.iter().filter(|r| r.0 == b's').map(|&r| range(r)).collect();
        let mut params = Vec::new();
        for t in [&views, &samps] {
            if !t.is_empty() {
                params.push(D3D12_ROOT_PARAMETER1 {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 { DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 { NumDescriptorRanges: t.len() as u32, pDescriptorRanges: t.as_ptr() } },
                    ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                });
            }
        }
        let text = format!("{vs_hlsl}{ps_hlsl}");
        let mut flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
        if text.contains("ResourceDescriptorHeap") {
            flags |= D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED;
        }
        if text.contains("SamplerDescriptorHeap") {
            flags |= D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED;
        }
        let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 { NumParameters: params.len() as u32, pParameters: params.as_ptr(), NumStaticSamplers: 0, pStaticSamplers: std::ptr::null(), Flags: flags },
            },
        };
        unsafe {
            let mut blob: Option<ID3DBlob> = None;
            let mut err: Option<ID3DBlob> = None;
            D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut err)).map_err(|e| format!("root signature: {e}"))?;
            let blob = blob.ok_or("no root signature blob")?;
            let bytes = std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize());
            let rs: ID3D12RootSignature = self.dev.CreateRootSignature(0, bytes).map_err(|e| format!("root signature: {e} {}", self.messages()))?;
            // Colour targets: one R8G8B8A8 per SV_Target up to the highest the pixel program writes.
            let targets = (0..8u32).filter(|t| ps_hlsl.contains(&format!("SV_Target{t};"))).max().map_or(0, |t| t + 1);
            let mut p = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::ManuallyDrop::new(Some(rs)),
                VS: D3D12_SHADER_BYTECODE { pShaderBytecode: vs.as_ptr() as _, BytecodeLength: vs.len() },
                PS: D3D12_SHADER_BYTECODE { pShaderBytecode: ps.as_ptr() as _, BytecodeLength: ps.len() },
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC { FillMode: D3D12_FILL_MODE_SOLID, CullMode: D3D12_CULL_MODE_NONE, DepthClipEnable: true.into(), ..Default::default() },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: targets,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            for t in 0..targets as usize {
                p.RTVFormats[t] = DXGI_FORMAT_R8G8B8A8_UNORM;
                p.BlendState.RenderTarget[t].RenderTargetWriteMask = 0xf;
            }
            let r: windows::core::Result<ID3D12PipelineState> = self.dev.CreateGraphicsPipelineState(&p);
            std::mem::ManuallyDrop::drop(&mut p.pRootSignature);
            match r {
                Ok(_) => {
                    self.messages();
                    Ok(())
                }
                Err(e) => Err(format!("{} ({e})", self.messages())),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    // The layout before 571e51e (ATTRFLAT before ATTR on the vertex side, only what is read on
    // the pixel side) must be refused on WARP, and the fixed layout created.
    #[test]
    fn warp_refuses_mismatched_attribute_registers() {
        let d = crate::dxc::Dxc::new().unwrap();
        let vs = |body: &str| format!("struct Out {{ float4 pos : SV_Position; {body} }};\nOut main(uint vid : SV_VertexID) {{ Out o = (Out)0; o.pos = float4(vid, 0, 0, 1); return o; }}");
        let old_vs = vs("nointerpolation float4 pf0 : ATTRFLAT0; float4 p0 : ATTR0;");
        let new_vs = vs("float4 p0 : ATTR0; nointerpolation float4 pf0 : ATTRFLAT0;");
        let old_ps = "struct In { nointerpolation float4 af0 : ATTRFLAT0; };\nfloat4 main(In i) : SV_Target0 { return i.af0; }";
        let new_ps = "struct In { float4 pos_ : SV_Position; float4 a0 : ATTR0; nointerpolation float4 af0 : ATTRFLAT0; };\nfloat4 main(In i) : SV_Target0 { return i.af0; }";
        let c = |h: &str, p: &str| d.compile(h, p, crate::lift::DXC_ARGS).unwrap();
        let w = super::Warp::new().unwrap();
        let e = w.link(&c(&old_vs, "vs_6_6"), &old_vs, &c(old_ps, "ps_6_6"), old_ps).unwrap_err();
        assert!(e.contains("linkage"), "{e}");
        w.link(&c(&new_vs, "vs_6_6"), &new_vs, &c(new_ps, "ps_6_6"), new_ps).unwrap();
    }

    #[test]
    fn reads_the_registers_an_hlsl_text_declares() {
        let r = super::registers("ByteAddressBuffer a : register(t0, space3);\ncbuffer c : register(b500, space0) { uint x; };\nTexture2D<float4> t : register(t2);");
        assert_eq!(r, vec![(b't', 0, 3), (b'b', 500, 0), (b't', 2, 0)]);
    }
}
