//! Microsoft's DXC, loaded in-process from a chosen folder (dxcompiler.dll and dxil.dll, so
//! the validator signs the output). `VICTORY_DXC` names the folder; the default is the newest
//! stable DXC on this PC (PIX 2611.19's Agility SDK copy, 1.9.2602.17).

use windows::core::{Interface, GUID, HSTRING, PCWSTR};
use windows::Win32::Graphics::Direct3D::Dxc::*;
use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

const DEFAULT: &str = r"C:\Program Files\Microsoft PIX\2611.19\AgilitySDK";

type CreateInstance = unsafe extern "system" fn(*const GUID, *const GUID, *mut *mut core::ffi::c_void) -> windows::core::HRESULT;

fn create() -> Result<CreateInstance, String> {
    let dir = std::env::var("VICTORY_DXC").unwrap_or_else(|_| DEFAULT.into());
    unsafe {
        // dxil.dll first, so dxcompiler's own load of "dxil.dll" finds this one.
        LoadLibraryW(&HSTRING::from(format!(r"{dir}\dxil.dll"))).map_err(|e| format!("dxc: dxil.dll in {dir}: {e}"))?;
        let m = LoadLibraryW(&HSTRING::from(format!(r"{dir}\dxcompiler.dll"))).map_err(|e| format!("dxc: dxcompiler.dll in {dir}: {e}"))?;
        let f = GetProcAddress(m, windows::core::s!("DxcCreateInstance")).ok_or("dxc: no DxcCreateInstance")?;
        Ok(std::mem::transmute::<_, CreateInstance>(f))
    }
}

/// One compiler per thread (DXC objects are not shared between threads).
pub struct Dxc {
    c: IDxcCompiler3,
}

impl Dxc {
    pub fn new() -> Result<Dxc, String> {
        let f = create()?;
        let mut p = std::ptr::null_mut();
        unsafe { f(&CLSID_DxcCompiler, &IDxcCompiler3::IID, &mut p) }.ok().map_err(|e| format!("dxc: {e}"))?;
        Ok(Dxc { c: unsafe { IDxcCompiler3::from_raw(p) } })
    }

    /// Compile and validate; Ok(DXIL container) or Err(DXC's messages).
    pub fn compile(&self, hlsl: &str, profile: &str, args: &[&str]) -> Result<Vec<u8>, String> {
        let mut all: Vec<HSTRING> = vec!["-E".into(), "main".into(), "-T".into(), profile.into()];
        all.extend(args.iter().map(|a| HSTRING::from(*a)));
        let ptrs: Vec<PCWSTR> = all.iter().map(|h| PCWSTR(h.as_ptr())).collect();
        let buf = DxcBuffer { Ptr: hlsl.as_ptr() as _, Size: hlsl.len(), Encoding: DXC_CP_UTF8.0 };
        unsafe {
            let r: IDxcResult = self.c.Compile(&buf, Some(&ptrs), None).map_err(|e| format!("dxc: {e}"))?;
            let status = r.GetStatus().map_err(|e| e.to_string())?;
            let mut name = None;
            let mut errs: Option<IDxcBlobUtf8> = None;
            let _ = r.GetOutput(DXC_OUT_ERRORS, &mut name, &mut errs);
            let msg = errs.map(|b| String::from_utf8_lossy(std::slice::from_raw_parts(b.GetStringPointer().0, b.GetStringLength())).into_owned()).unwrap_or_default();
            if status.is_err() {
                return Err(msg);
            }
            let mut name = None;
            let mut obj: Option<IDxcBlob> = None;
            r.GetOutput(DXC_OUT_OBJECT, &mut name, &mut obj).map_err(|e| e.to_string())?;
            let obj = obj.ok_or("dxc: no object")?;
            Ok(std::slice::from_raw_parts(obj.GetBufferPointer() as *const u8, obj.GetBufferSize()).to_vec())
        }
    }
}

impl Dxc {
    /// DXC's text disassembly of a compiled container.
    pub fn disassemble(&self, obj: &[u8]) -> Result<String, String> {
        let buf = DxcBuffer { Ptr: obj.as_ptr() as _, Size: obj.len(), Encoding: 0 };
        unsafe {
            let r: IDxcResult = self.c.Disassemble(&buf).map_err(|e| format!("dxc: {e}"))?;
            let mut name = None;
            let mut t: Option<IDxcBlobUtf8> = None;
            r.GetOutput(DXC_OUT_DISASSEMBLY, &mut name, &mut t).map_err(|e| e.to_string())?;
            let t = t.ok_or("dxc: no disassembly")?;
            Ok(String::from_utf8_lossy(std::slice::from_raw_parts(t.GetStringPointer().0, t.GetStringLength())).into_owned())
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn compiles_and_validates_a_pixel_shader_and_reports_errors() {
        let d = super::Dxc::new().unwrap();
        let ok = d.compile("float4 main() : SV_Target0 { return float4(1, 0, 0, 1); }", "ps_6_6", &["-Gis", "-denorm", "ftz"]).unwrap();
        assert_eq!(&ok[..4], b"DXBC");
        assert!(d.compile("float4 main() : SV_Target0 { return nope; }", "ps_6_6", &[]).unwrap_err().contains("nope"));
    }
}
