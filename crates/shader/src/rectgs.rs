//! The console's rectangle lists (topology 17) on the PC: a generated geometry program takes
//! each three-vertex triangle and sends out a four-vertex strip. The corner k is the vertex
//! opposite the longest edge in screen space (SV_Position xy / w; lane C, as Xenia does, so the
//! console's vertex order is not assumed; for a rectangle it is the v0 of lane X's X-652 rule),
//! a and b the diagonal's ends, and the fourth vertex a + b - k for the position and every
//! interpolated output (the plane of the three vertices). Flat outputs (nointerpolation,
//! integers) are k's on all four, so both triangles see one provoking value. Its outputs are the vertex
//! program's own, so the pixel program links unchanged. One per distinct vertex output struct,
//! keyed by the struct's text.

/// The vertex program's `struct Out { ... };` fields, one per line.
fn out_fields(vs_hlsl: &str) -> Option<Vec<&str>> {
    let i = vs_hlsl.find("struct Out {")?;
    let body = &vs_hlsl[i + "struct Out {".len()..];
    let body = &body[..body.find("};")?];
    Some(body.lines().map(str::trim).filter(|l| !l.is_empty()).collect())
}

/// The generator's rule, part of every key (a new rule makes new programs, never reuses old ones).
const RULE: &str = "corner opposite the longest screen edge";

/// FNV-1a 64 of the rule and the fields' text: the generated program's key.
fn key(fields: &[&str]) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in RULE.bytes().chain(fields.join("\n").bytes()) {
        h = (h ^ b as u64).wrapping_mul(0x100_0000_01b3);
    }
    format!("{h:016x}")
}

/// The rectangle program for a vertex program's text: (key, HLSL for gs_6_6). None when the
/// text has no output struct, or an output this does not handle (an array) or a field it does
/// not understand.
pub fn source(vs_hlsl: &str) -> Option<(String, String)> {
    let fields = out_fields(vs_hlsl)?;
    let mut corner = String::new();
    let mut flat = String::new();
    let mut pos = None;
    for f in &fields {
        let decl = f.strip_suffix(';')?.split(':').next()?.trim();
        if decl.contains('[') {
            return None;
        }
        let words: Vec<&str> = decl.split_whitespace().collect();
        let (name, ty) = (*words.last()?, *words.get(words.len().checked_sub(2)?)?);
        if f.contains(": SV_Position") {
            pos = Some(name);
        }
        let is_flat = words.contains(&"nointerpolation") || ty.starts_with("uint") || ty.starts_with("int") || ty.starts_with("bool");
        if is_flat {
            flat.push_str(&format!("    a.{name} = k.{name}; b.{name} = k.{name};\n"));
        } else {
            corner.push_str(&format!("    d.{name} = a.{name} + b.{name} - k.{name};\n"));
        }
    }
    let p = pos?;
    let hlsl = format!(
        "struct V {{\n    {}\n}};\n\
float2 rect_xy(float4 p) {{ return p.xy / p.w; }}\n\
[maxvertexcount(4)]\n\
void main(triangle V v[3], inout TriangleStream<V> s) {{\n\
    float2 p0 = rect_xy(v[0].{p}), p1 = rect_xy(v[1].{p}), p2 = rect_xy(v[2].{p});\n\
    float e0 = dot(p2 - p1, p2 - p1), e1 = dot(p0 - p2, p0 - p2), e2 = dot(p1 - p0, p1 - p0);\n\
    V k = v[0], a = v[1], b = v[2];\n\
    if (e1 > e0 && e1 >= e2) {{ k = v[1]; a = v[2]; b = v[0]; }}\n\
    else if (e2 > e0 && e2 > e1) {{ k = v[2]; a = v[0]; b = v[1]; }}\n\
    V d = k;\n\
{flat}{corner}    s.Append(k);\n    s.Append(a);\n    s.Append(b);\n    s.Append(d);\n}}\n",
        fields.join("\n    ")
    );
    Some((key(&fields), hlsl))
}

#[cfg(test)]
mod tests {
    use windows::Win32::Graphics::Direct3D::*;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;

    /// A vertex program drawing the target's top left (the corner), top right and bottom left
    /// in `order`, with the texture coordinate interpolated and the vertex number flat.
    fn vs(order: [usize; 3]) -> String {
        let at = ["float2(-1, 1)", "float2(1, 1)", "float2(-1, -1)"];
        let uv = ["float2(0, 0)", "float2(1, 0)", "float2(0, 1)"];
        let pick = |t: [&str; 3]| order.map(|k| t[k]).join(", ");
        format!("struct Out {{
    float4 pos : SV_Position;
    float4 p0 : ATTR0;
    nointerpolation float4 pf0 : ATTRFLAT0;
}};
static const float2 at[3] = {{ {} }};
static const float2 uv[3] = {{ {} }};
Out main(uint vid : SV_VertexID) {{ Out o = (Out)0; o.pos = float4(at[vid], 0, 1); o.p0 = float4(uv[vid], 0, 1); o.pf0 = float4(vid, 7, 0, 1); return o; }}", pick(at), pick(uv))
    }
    const PS: &str = "struct In { float4 pos_ : SV_Position; float4 a0 : ATTR0; nointerpolation float4 af0 : ATTRFLAT0; };\n\
float4 main(In i) : SV_Target0 { return float4(i.a0.xy, i.af0.xy); }";

    #[test]
    fn generated_program_keeps_the_fields() {
        let (k, g) = super::source(&vs([0, 1, 2])).unwrap();
        assert_eq!(k.len(), 16);
        assert!(g.contains("d.pos = a.pos + b.pos - k.pos;") && g.contains("a.pf0 = k.pf0;") && !g.contains("d.pf0 ="), "{g}");
        assert!(super::source("float4 main() : SV_Target0 { return 0; }").is_none());
    }

    /// WARP: three vertices of a rectangle list (top left, top right, bottom left of the whole
    /// target) fill every pixel, with the texture coordinate interpolated over the rectangle and
    /// the flat value the corner's everywhere, whichever place the corner has in the list.
    #[test]
    fn a_rect_list_fills_its_rectangle_on_warp() {
        fills([0, 1, 2], 0.0);
        fills([1, 2, 0], 2.0);
    }

    fn fills(order: [usize; 3], corner_vid: f32) {
        let d = crate::dxc::Dxc::new().unwrap();
        let c = |h: &str, p: &str| d.compile(h, p, crate::lift::DXC_ARGS).unwrap();
        let vtext = vs(order);
        let (_, gs) = super::source(&vtext).unwrap();
        let (vs, gs, ps) = (c(&vtext, "vs_6_6"), c(&gs, "gs_6_6"), c(PS, "ps_6_6"));
        let w = crate::link::Warp::new().unwrap();
        let dev = &w.dev;
        const N: u32 = 16;
        unsafe {
            let rd = D3D12_VERSIONED_ROOT_SIGNATURE_DESC { Version: D3D_ROOT_SIGNATURE_VERSION_1_1, Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 { Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1::default() } };
            let mut blob = None;
            D3D12SerializeVersionedRootSignature(&rd, &mut blob, None).unwrap();
            let blob = blob.unwrap();
            let rs: ID3D12RootSignature = dev.CreateRootSignature(0, std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize())).unwrap();
            let bc = |b: &[u8]| D3D12_SHADER_BYTECODE { pShaderBytecode: b.as_ptr() as _, BytecodeLength: b.len() };
            let mut p = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::ManuallyDrop::new(Some(rs.clone())),
                VS: bc(&vs),
                GS: bc(&gs),
                PS: bc(&ps),
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC { FillMode: D3D12_FILL_MODE_SOLID, CullMode: D3D12_CULL_MODE_NONE, DepthClipEnable: true.into(), ..Default::default() },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            p.RTVFormats[0] = DXGI_FORMAT_R32G32B32A32_FLOAT;
            p.BlendState.RenderTarget[0].RenderTargetWriteMask = 0xf;
            let pso: ID3D12PipelineState = dev.CreateGraphicsPipelineState(&p).unwrap();
            std::mem::ManuallyDrop::drop(&mut p.pRootSignature);
            let heap = |t| D3D12_HEAP_PROPERTIES { Type: t, ..Default::default() };
            let tex_desc = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: N as u64, Height: N, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R32G32B32A32_FLOAT, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, ..Default::default() };
            let mut rt: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(&heap(D3D12_HEAP_TYPE_DEFAULT), D3D12_HEAP_FLAG_NONE, &tex_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None, &mut rt).unwrap();
            let rt = rt.unwrap();
            let pitch = N as u64 * 16;
            let buf_desc = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: pitch * N as u64, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default() };
            let mut rb: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(&heap(D3D12_HEAP_TYPE_READBACK), D3D12_HEAP_FLAG_NONE, &buf_desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut rb).unwrap();
            let rb = rb.unwrap();
            let rtv: ID3D12DescriptorHeap = dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: 1, ..Default::default() }).unwrap();
            let h = rtv.GetCPUDescriptorHandleForHeapStart();
            dev.CreateRenderTargetView(&rt, None, h);
            let q: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
            let a: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let l: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &a, &pso).unwrap();
            l.ClearRenderTargetView(h, &[-1.0, -1.0, -1.0, -1.0], None);
            l.OMSetRenderTargets(1, Some(&h), false, None);
            l.SetGraphicsRootSignature(&rs);
            l.RSSetViewports(&[D3D12_VIEWPORT { Width: N as f32, Height: N as f32, MaxDepth: 1.0, ..Default::default() }]);
            l.RSSetScissorRects(&[windows::Win32::Foundation::RECT { right: N as i32, bottom: N as i32, ..Default::default() }]);
            l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            l.DrawInstanced(3, 1, 0, 0);
            let barrier = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Anonymous: D3D12_RESOURCE_BARRIER_0 { Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER { pResource: std::mem::ManuallyDrop::new(Some(rt.clone())), Subresource: 0, StateBefore: D3D12_RESOURCE_STATE_RENDER_TARGET, StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE }) },
                ..Default::default()
            };
            l.ResourceBarrier(&[barrier]);
            let src = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::ManuallyDrop::new(Some(rt.clone())), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 } };
            let fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: 0, Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT_R32G32B32A32_FLOAT, Width: N, Height: N, Depth: 1, RowPitch: pitch as u32 } };
            let dst = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::ManuallyDrop::new(Some(rb.clone())), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp } };
            l.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            l.Close().unwrap();
            q.ExecuteCommandLists(&[Some(windows::core::Interface::cast(&l).unwrap())]);
            let f: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            q.Signal(&f, 1).unwrap();
            while f.GetCompletedValue() < 1 {
                std::thread::yield_now();
            }
            let mut ptr = std::ptr::null_mut();
            rb.Map(0, None, Some(&mut ptr)).unwrap();
            let px = std::slice::from_raw_parts(ptr as *const f32, (N * N * 4) as usize);
            for y in 0..N {
                for x in 0..N {
                    let p = &px[((y * N + x) * 4) as usize..][..4];
                    let (u, v) = ((x as f32 + 0.5) / N as f32, (y as f32 + 0.5) / N as f32);
                    assert!((p[0] - u).abs() < 1e-4 && (p[1] - v).abs() < 1e-4, "pixel {x},{y}: {p:?}, want uv {u},{v} ({order:?})");
                    assert_eq!((p[2], p[3]), (corner_vid, 7.0), "pixel {x},{y}: the flat value is the corner's ({order:?})");
                }
            }
            rb.Unmap(0, None);
        }
    }
}
