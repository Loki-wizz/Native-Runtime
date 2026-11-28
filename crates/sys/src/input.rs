//! Recorded input for the scripted walk (PLAN 17.3). The game polls the PC's GameInput (v0,
//! the SDK's GameInput.h layout): IGameInput::GetCurrentReading / GetNextReading (slots 4
//! and 5) hand out readings, and IGameInputReading::GetGamepadState (slot 22) gives the pad.
//! Both objects keep their own code; only their table pointers are swapped for copies with
//! those slots ours.
//!
//! `VICTORY_INPUT_RECORD=<file>`: every change of the pad is written as a line
//! `<present> <buttons hex> <lt> <rt> <lx> <ly> <rx> <ry>`. `VICTORY_INPUT_PLAY=<file>`: the
//! pad reads as the last line at or before the present the game is on, whatever the real pad
//! does. ponytail: playback needs a pad plugged in (readings come from Windows); a virtual
//! device if runs must go with none.

use std::collections::HashMap;
use std::io::Write;
use std::sync::Mutex;

#[derive(Clone, Copy, Default, PartialEq, Debug)]
#[repr(C)]
pub(crate) struct Pad {
    buttons: u32,
    axes: [f32; 6],
}

enum Mode {
    Off,
    Record(std::fs::File, Option<Pad>),
    Play(Vec<(u64, Pad)>),
}

static MODE: Mutex<Option<Mode>> = Mutex::new(None);
/// Original tables by table pointer, and our copies of them.
static TABLES: Mutex<Option<HashMap<usize, (usize, usize)>>> = Mutex::new(None);

static PLAYED: host::Counter = host::Counter::new("sys: pad readings answered from the recorded input");
static RECORDED: host::Counter = host::Counter::new("sys: pad changes recorded");

fn mode() -> std::sync::MutexGuard<'static, Option<Mode>> {
    let mut g = MODE.lock().unwrap_or_else(|e| e.into_inner());
    if g.is_none() {
        *g = Some(if let Some(p) = std::env::var_os("VICTORY_INPUT_PLAY") {
            match std::fs::read_to_string(&p) {
                Ok(t) => Mode::Play(parse(&t)),
                Err(e) => {
                    host::go_on(&format!("sys: recorded input {}: {e}", std::path::Path::new(&p).display()));
                    Mode::Off // the run goes on with live input
                }
            }
        } else if let Some(p) = std::env::var_os("VICTORY_INPUT_RECORD") {
            match std::fs::File::create(&p) {
                Ok(f) => Mode::Record(f, None),
                Err(e) => {
                    host::go_on(&format!("sys: recording input to {}: {e}", std::path::Path::new(&p).display()));
                    Mode::Off // not recorded
                }
            }
        } else {
            Mode::Off
        });
    }
    g
}

fn parse(t: &str) -> Vec<(u64, Pad)> {
    t.lines()
        .filter_map(|l| {
            let w: Vec<&str> = l.split_whitespace().collect();
            let [n, b, a @ ..] = &w[..] else { return None };
            let mut axes = [0f32; 6];
            for (x, v) in axes.iter_mut().zip(a) {
                *x = v.parse().ok()?;
            }
            (a.len() == 6).then_some(())?;
            Some((n.parse().ok()?, Pad { buttons: u32::from_str_radix(b, 16).ok()?, axes }))
        })
        .collect()
}

/// The pad the game gets at `frame`, given what the real pad read.
fn pad(frame: u64, real: Pad) -> Pad {
    match mode().as_mut() {
        Some(Mode::Record(f, last)) => {
            if *last != Some(real) {
                *last = Some(real);
                RECORDED.hit();
                let a = real.axes;
                let _ = writeln!(f, "{frame} {:x} {:?} {:?} {:?} {:?} {:?} {:?}", real.buttons, a[0], a[1], a[2], a[3], a[4], a[5]);
            }
            real
        }
        Some(Mode::Play(script)) => {
            PLAYED.hit();
            let i = script.partition_point(|(n, _)| *n <= frame);
            if i == 0 { Pad::default() } else { script[i - 1].1 }
        }
        _ => real,
    }
}

/// Swap `obj`'s table for a copy of its first `n` slots with `ours` put in.
unsafe fn wrap(obj: usize, n: usize, ours: &[(usize, usize)]) {
    let table = *(obj as *const usize);
    let mut g = TABLES.lock().unwrap_or_else(|e| e.into_inner());
    let map = g.get_or_insert_with(HashMap::new);
    if map.values().any(|&(_, copy)| copy == table) {
        return; // already ours
    }
    let copy = map.entry(table).or_insert_with(|| {
        let mut v: Vec<usize> = (0..n).map(|i| *(table as *const usize).add(i)).collect();
        for &(slot, f) in ours {
            v[slot] = f;
        }
        (table, Box::leak(v.into_boxed_slice()).as_ptr() as usize)
    }).1;
    *(obj as *mut usize) = copy;
}

/// The original slot of a wrapped object.
unsafe fn original(obj: usize, slot: usize) -> usize {
    let copy = *(obj as *const usize);
    let g = TABLES.lock().unwrap_or_else(|e| e.into_inner());
    let table = g.as_ref().and_then(|m| m.values().find(|&&(_, c)| c == copy).map(|&(t, _)| t)).unwrap_or(copy);
    *(table as *const usize).add(slot)
}

type GetReading = unsafe extern "system" fn(usize, u32, usize, *mut usize) -> i32;
type GetNext = unsafe extern "system" fn(usize, usize, u32, usize, *mut usize) -> i32;
type GetPad = unsafe extern "system" fn(usize, *mut Pad) -> bool;

unsafe extern "system" fn current_reading(this: usize, kind: u32, device: usize, out: *mut usize) -> i32 {
    let hr = std::mem::transmute::<usize, GetReading>(original(this, 4))(this, kind, device, out);
    if hr >= 0 && !out.is_null() && *out != 0 {
        wrap_reading(*out);
    }
    hr
}
unsafe extern "system" fn next_reading(this: usize, after: usize, kind: u32, device: usize, out: *mut usize) -> i32 {
    let hr = std::mem::transmute::<usize, GetNext>(original(this, 5))(this, after, kind, device, out);
    if hr >= 0 && !out.is_null() && *out != 0 {
        wrap_reading(*out);
    }
    hr
}
unsafe extern "system" fn gamepad_state(this: usize, state: *mut Pad) -> bool {
    let ok = std::mem::transmute::<usize, GetPad>(original(this, 22))(this, state);
    if !state.is_null() {
        let real = if ok { *state } else { Pad::default() };
        let p = pad(host::meter::presents(), real);
        let playing = matches!(mode().as_ref(), Some(Mode::Play(_)));
        if playing || ok {
            *state = p;
            return true;
        }
    }
    ok
}

unsafe fn wrap_reading(r: usize) {
    // IGameInputReading: IUnknown and 22 methods (GetInputKind .. GetUiNavigationState).
    wrap(r, 25, &[(22, gamepad_state as *const () as usize)]);
}

/// After GameInputCreate: the IGameInput object, wrapped when recording or playing.
pub(crate) unsafe fn created(obj: usize) {
    if obj == 0 || matches!(mode().as_ref(), Some(Mode::Off)) {
        return;
    }
    // IGameInput: IUnknown and 19 methods (GetCurrentTimestamp .. SetFocusPolicy).
    wrap(obj, 22, &[(4, current_reading as *const () as usize), (5, next_reading as *const () as usize)]);
    host::log!("sys: GameInput wrapped for recorded input");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_recording_plays_back_by_present() {
        let file = std::env::temp_dir().join(format!("victory-input-{}.txt", std::process::id()));
        let p = |b, x| Pad { buttons: b, axes: [0.0, 0.0, x, -x, 0.0, 0.0] };
        *MODE.lock().unwrap() = Some(Mode::Record(std::fs::File::create(&file).unwrap(), None));
        for (n, pd) in [(1, p(0, 0.0)), (2, p(0, 0.0)), (3, p(1, 0.5)), (9, p(0, 0.1))] {
            assert_eq!(pad(n, pd), pd, "recording passes the real pad");
        }
        *MODE.lock().unwrap() = None;
        let script = parse(&std::fs::read_to_string(&file).unwrap());
        assert_eq!(script, [(1, p(0, 0.0)), (3, p(1, 0.5)), (9, p(0, 0.1))], "only changes, exactly");
        *MODE.lock().unwrap() = Some(Mode::Play(script));
        let real = p(0xffff, 1.0);
        let got: Vec<Pad> = [0, 1, 2, 3, 8, 9, 100].iter().map(|&n| pad(n, real)).collect();
        assert_eq!(got, [Pad::default(), p(0, 0.0), p(0, 0.0), p(1, 0.5), p(1, 0.5), p(0, 0.1), p(0, 0.1)]);
        *MODE.lock().unwrap() = None;
        let _ = std::fs::remove_file(file);
    }

    /// This PC's own GameInput object, wrapped: its timestamp slot still answers and a
    /// gamepad reading goes through our slot 4 (with no pad plugged in, Windows says none).
    #[test]
    fn the_pcs_gameinput_object_wraps() {
        let mut obj = 0usize;
        if unsafe { crate::game_input_create(&mut obj) } < 0 {
            eprintln!("skipped: no GameInput here");
            return;
        }
        unsafe {
            wrap(obj, 22, &[(4, current_reading as *const () as usize), (5, next_reading as *const () as usize)]);
            let t = *(obj as *const usize) as *const usize;
            let now = std::mem::transmute::<usize, unsafe extern "system" fn(usize) -> u64>(*t.add(3))(obj);
            assert!(now > 0, "GetCurrentTimestamp through the copied table");
            let mut r = 0usize;
            let hr = std::mem::transmute::<usize, GetReading>(*t.add(4))(obj, 0x0004_0000, 0, &mut r);
            eprintln!("GetCurrentReading(gamepad): {hr:#010x}, reading {r:#x}");
            if hr >= 0 && r != 0 {
                let mut s = Pad::default();
                let rt = *(r as *const usize) as *const usize;
                std::mem::transmute::<usize, GetPad>(*rt.add(22))(r, &mut s);
                std::mem::transmute::<usize, unsafe extern "system" fn(usize) -> u32>(*rt.add(2))(r);
            }
            std::mem::transmute::<usize, unsafe extern "system" fn(usize) -> u32>(*t.add(2))(obj);
        }
    }

    #[test]
    fn a_wrapped_object_keeps_its_other_slots() {
        unsafe extern "system" fn kind(_: usize) -> u32 {
            7
        }
        unsafe extern "system" fn pad_slot(_: usize, s: *mut Pad) -> bool {
            *s = Pad { buttons: 5, axes: [0.0; 6] };
            true
        }
        unsafe extern "system" fn ours(this: usize, s: *mut Pad) -> bool {
            let ok = std::mem::transmute::<usize, GetPad>(original(this, 22))(this, s);
            (*s).buttons += 1;
            ok
        }
        let mut table = [0usize; 25];
        table[3] = kind as *const () as usize;
        table[22] = pad_slot as *const () as usize;
        let obj = Box::leak(Box::new([table.as_ptr() as usize])) as *mut _ as usize;
        unsafe {
            wrap(obj, 25, &[(22, ours as *const () as usize)]);
            wrap(obj, 25, &[(22, ours as *const () as usize)]); // twice is once
            let t = *(obj as *const usize) as *const usize;
            assert_ne!(t, table.as_ptr());
            assert_eq!(std::mem::transmute::<usize, unsafe extern "system" fn(usize) -> u32>(*t.add(3))(obj), 7);
            let mut s = Pad::default();
            assert!(std::mem::transmute::<usize, GetPad>(*t.add(22))(obj, &mut s));
            assert_eq!(s.buttons, 6);
        }
    }
}
