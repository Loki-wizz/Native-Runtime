//! Proof that sound reaches the speakers, independent of our own counters: Windows' peak meter
//! for this process's audio sessions on the default render device (the game's own WASAPI
//! Spatial Audio output, X-538), read every 50 ms, summed up once a second. With
//! `VICTORY_SOUND=1` only.

use windows::core::Interface;
use windows::Win32::Media::Audio::Endpoints::IAudioMeterInformation;
use windows::Win32::Media::Audio::*;
use windows::Win32::System::Com::*;

static LOUD: host::Counter = host::Counter::new("sys: seconds with sound at the speakers (Windows' meter of this process's audio sessions)");
static QUIET: host::Counter = host::Counter::new("sys: seconds with no sound at the speakers (meter at zero, or no session of this process yet)");
static NO_METER: host::Counter = host::Counter::new("sys: speaker meter unavailable (no default render device, or Windows refused)");

/// Starts the meter thread once.
pub fn start() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let _ = std::thread::Builder::new().name("sys sound meter".into()).spawn(run);
    });
}

fn run() {
    // SAFETY: this thread's own apartment.
    let _ = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
    let mut last_log = 0u64;
    loop {
        let mut peak = 0f32;
        let mut seen = false;
        for _ in 0..20 {
            match peak_now() {
                Some(p) => {
                    seen = true;
                    peak = peak.max(p);
                }
                None => {}
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        if !seen {
            NO_METER.hit();
        }
        let n = if peak > 0.001 { LOUD.hit() } else { QUIET.hit() };
        if peak > 0.001 && (last_log == 0 || n % 10 == 0) {
            last_log = n;
            host::log!("sys: sound at the speakers: peak {peak:.3} ({n} seconds so far)");
        }
    }
}

/// The highest peak of this process's sessions now; None if the meter cannot be read.
fn peak_now() -> Option<f32> {
    // SAFETY: COM calls on interfaces Windows hands back, on an initialized thread.
    unsafe {
        let e: IMMDeviceEnumerator = CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL).ok()?;
        let dev = e.GetDefaultAudioEndpoint(eRender, eConsole).ok()?;
        let mgr: IAudioSessionManager2 = dev.Activate(CLSCTX_ALL, None).ok()?;
        let list = mgr.GetSessionEnumerator().ok()?;
        let me = std::process::id();
        let mut peak = 0f32;
        for i in 0..list.GetCount().ok()? {
            let Ok(c) = list.GetSession(i) else { continue };
            let Ok(c2) = c.cast::<IAudioSessionControl2>() else { continue };
            if c2.GetProcessId().ok() != Some(me) {
                continue;
            }
            if let Ok(m) = c.cast::<IAudioMeterInformation>() {
                peak = peak.max(m.GetPeakValue().unwrap_or(0.0));
            }
        }
        Some(peak)
    }
}

#[cfg(test)]
mod tests {
    /// The meter reads on this machine (zero: this test process plays nothing), or says it has
    /// no device; it never fails the process.
    #[test]
    fn the_meter_reads_this_process_or_says_why_not() {
        let _ = unsafe { windows::Win32::System::Com::CoInitializeEx(None, windows::Win32::System::Com::COINIT_MULTITHREADED) };
        match super::peak_now() {
            Some(p) => assert_eq!(p, 0.0, "this test plays nothing"),
            None => eprintln!("no default render device here: the meter says so in a run (counted)"),
        }
    }
}
