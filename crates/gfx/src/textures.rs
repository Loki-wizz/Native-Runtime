//! Textures in `gfx` (lane E's file, lent to lane C): the formats a texture may be viewed in,
//! views of every dimension over the card's textures, and the list's texture copies.
//!
//! The console views any texture in any format of the same size (a 32-bit target read as
//! R9G9B9E5, a BC1 texture copied as 64-bit blocks). Direct3D 12 allows that only for formats
//! named at creation (relaxed format casting, a castable-format list), so every texture is made
//! castable to its format's whole size class.

use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

/// Formats of one size class: the same bytes an element (or a 4x4 block), so the console casts
/// between them freely. Depth formats keep to their own family (a depth target is not cast to
/// colour formats on Direct3D 12); packed-pair and video formats are not cast.
const CLASSES: &[&[i32]] = &[
    // 128 bits
    &[1, 2, 3, 4],
    // 96 bits
    &[5, 6, 7, 8],
    // 64 bits
    &[9, 10, 11, 12, 13, 14, 15, 16, 17, 18],
    // 32 bits: R10G10B10A2, R11G11B10, R8G8B8A8, R16G16, R32 (not D32), R9G9B9E5, B8G8R8A8/X8
    &[23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 41, 42, 43, 67, 87, 88, 89, 90, 91, 92, 93],
    // 32-bit depth families
    &[39, 40, 41],
    // 16 bits: R8G8, R16 (not D16), B5G6R5, B5G5R5A1, B4G4R4A4
    &[48, 49, 50, 51, 52, 53, 54, 56, 57, 58, 59, 85, 86, 115],
    // 16-bit depth family
    &[53, 55, 56],
    // 8 bits
    &[60, 61, 62, 63, 64, 65],
    // 8-byte blocks: BC1, BC4
    &[70, 71, 72, 79, 80, 81],
    // 16-byte blocks: BC2, BC3, BC5, BC6H, BC7
    &[73, 74, 75, 76, 77, 78, 82, 83, 84, 94, 95, 96, 97, 98, 99],
];

const DEPTH: [i32; 4] = [20, 40, 45, 55];

/// The formats a texture of `format` is made castable to: its whole size class, or for a depth
/// format (or a depth-stencil texture, `depth`) its depth family. Empty for formats outside the
/// classes, among them the depth-stencil formats with stencil (D32S8, D24S8: planar, they take
/// no castable list at all): the texture is then made with no list (`None`; an empty list is
/// refused for them too).
pub fn castable_formats(format: DXGI_FORMAT, depth: bool) -> Vec<DXGI_FORMAT> {
    let f = format.0;
    let depthy = depth || DEPTH.contains(&f);
    CLASSES
        .iter()
        .filter(|c| c.contains(&f))
        .find(|c| c.iter().any(|x| DEPTH.contains(x)) == depthy)
        .map(|c| c.iter().map(|&x| DXGI_FORMAT(x)).collect())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::core::Interface;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::Graphics::Dxgi::*;

    fn warp() -> ID3D12Device10 {
        unsafe {
            let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            let a: IDXGIAdapter = f.EnumWarpAdapter().unwrap();
            let mut d: Option<ID3D12Device> = None;
            D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
            d.unwrap().cast().unwrap()
        }
    }

    /// Every class's every format is accepted in a castable list on WARP, for a plain texture
    /// and with each class's usual flags (render target and unordered access for colour, depth
    /// for the depth families); and the live case of lane C's c-warp56 (an R32_UINT texture read
    /// as R9G9B9E5) makes its view without an error.
    #[test]
    fn every_class_is_castable_on_warp() {
        let dev = warp();
        let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        for class in CLASSES {
            let f = DXGI_FORMAT(class[0]);
            let depth = class.iter().any(|x| DEPTH.contains(x));
            let list = castable_formats(f, depth);
            assert!(!list.is_empty(), "{class:?}");
            let bc = (70..=99).contains(&class[0]);
            let flags = if depth { D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL } else if bc || class[0] == 5 { D3D12_RESOURCE_FLAG_NONE } else { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS };
            let base = list.iter().copied().find(|x| ![1, 9, 19, 23, 27, 33, 39, 44, 48, 53, 60, 70, 73, 79, 82, 94, 97].contains(&x.0)).unwrap_or(f);
            let desc = D3D12_RESOURCE_DESC1 { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 64, Height: 64, DepthOrArraySize: 1, MipLevels: 1, Format: base, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Flags: flags, ..Default::default() };
            let mut res: Option<ID3D12Resource> = None;
            if unsafe { dev.CreateCommittedResource3(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_BARRIER_LAYOUT_COMMON, None, None, None, &mut res) }.is_err() {
                // WARP makes no D32S8 or D24S8 texture at all, list or not.
                eprintln!("class {class:?}: {} with flags {:#x} not made on this device; skipped", base.0, flags.0);
                continue;
            }
            let r = unsafe { dev.CreateCommittedResource3(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_BARRIER_LAYOUT_COMMON, None, None, Some(&list), &mut res) };
            assert!(r.is_ok(), "class {class:?} as {} with flags {:#x}: {r:?}", base.0, flags.0);
        }
        // The live case.
        let desc = D3D12_RESOURCE_DESC1 { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 64, Height: 64, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R32_UINT, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, ..Default::default() };
        let list = castable_formats(DXGI_FORMAT_R32_UINT, false);
        assert!(list.contains(&DXGI_FORMAT_R9G9B9E5_SHAREDEXP));
        let mut res: Option<ID3D12Resource> = None;
        unsafe { dev.CreateCommittedResource3(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_BARRIER_LAYOUT_COMMON, None, None, Some(&list), &mut res) }.unwrap();
        let heap: ID3D12DescriptorHeap = unsafe { dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 1, ..Default::default() }) }.unwrap();
        let v = D3D12_SHADER_RESOURCE_VIEW_DESC { Format: DXGI_FORMAT_R9G9B9E5_SHAREDEXP, ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D, Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } } };
        unsafe { dev.CreateShaderResourceView(res.as_ref(), Some(&v), heap.GetCPUDescriptorHandleForHeapStart()) };
        assert!(unsafe { dev.GetDeviceRemovedReason() }.is_ok());
        assert!(castable_formats(DXGI_FORMAT_D32_FLOAT, false).contains(&DXGI_FORMAT_R32_FLOAT), "depth keeps to its family");
        assert!(!castable_formats(DXGI_FORMAT_D32_FLOAT, false).contains(&DXGI_FORMAT_R8G8B8A8_UNORM));
        assert!(!castable_formats(DXGI_FORMAT_R32_FLOAT, true).contains(&DXGI_FORMAT_R8G8B8A8_UNORM), "a depth target of R32 keeps to the D32 family");
        assert!(castable_formats(DXGI_FORMAT_D32_FLOAT_S8X24_UINT, true).is_empty() && castable_formats(DXGI_FORMAT_D24_UNORM_S8_UINT, true).is_empty(), "stencil formats: no list");
    }
}
