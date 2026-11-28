//! At the game's load-stalled watchdog trap (lane X, X-695, X-697): each streaming entry id the
//! watchdog collected, walked to the game's own record of it and its in-flight request, logged
//! while the process still holds them. Every place and offset comes from lane X's sites file
//! `sites_dir()\stream.watchdog.txt` (outside the repo: one `name value` a line, hex); the walk
//! itself is the shape lane X read:
//!   ids: `n = min(u32 [rsp+ids_kept], max_ids)` ids at `rsp+ids`, 4 bytes each (0x0fffffff unused);
//!   manager `M = u64 [exe+manager]`, its live half `h = u32 [M+half]`;
//!   a record: `B = M + (id % buckets) * bucket_stride + h * half_stride`, `count` records of
//!   `record` bytes at `u64 [B+records]`, matched on `u32 [rec] & 0xfffffff == id`;
//!   its request: from `u64 [M + request_table + (u16 [rec+slot] & 0x1f) * 8]`, `u64 [R+next]`
//!   until `u32 [R] & 0xfffffff == id`; `dump` bytes of it logged.

use std::collections::HashMap;

/// Sites file values by name.
type Sites = HashMap<String, u64>;

fn sites() -> Option<Sites> {
    let text = std::fs::read_to_string(host::paths::sites_dir().join("stream.watchdog.txt")).ok()?;
    Some(
        text.lines()
            .filter_map(|l| {
                let mut w = l.split('#').next()?.split_whitespace();
                Some((w.next()?.to_string(), u64::from_str_radix(w.next()?.trim_start_matches("0x"), 16).ok()?))
            })
            .collect(),
    )
}

/// The host's trap hook: at the watchdog's trap, the walk logged.
pub fn at_trap(at: usize, ctx: usize) {
    let Some(s) = sites() else { return };
    let base = host::exe_base();
    if s.get("trap").is_none_or(|&t| base == 0 || at != base + t as usize) {
        return;
    }
    // The CONTEXT's Rsp (0x98).
    let Some(rsp) = read(ctx + 0x98, 8).map(|b| u64::from_le_bytes(b.try_into().unwrap())) else { return };
    for line in walk(&s, base as u64, rsp, &read) {
        host::log!("WATCHDOG {line}");
    }
}

/// `len` bytes at `a` when they can be read.
fn read(a: usize, len: usize) -> Option<Vec<u8>> {
    use windows::Win32::System::Memory::*;
    let mut at = a;
    while at < a + len {
        let mut m = MEMORY_BASIC_INFORMATION::default();
        if unsafe { VirtualQuery(Some(at as *const _), &mut m, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 || m.State != MEM_COMMIT || m.Protect.0 & 0x101 != 0 || m.Protect.0 == 0 {
            return None;
        }
        at = m.BaseAddress as usize + m.RegionSize;
    }
    // SAFETY: committed and readable just now; the game's threads are held at the trap.
    Some(unsafe { std::slice::from_raw_parts(a as *const u8, len) }.to_vec())
}

/// The walk's lines, memory through `rd`.
fn walk(s: &Sites, exe: u64, rsp: u64, rd: &dyn Fn(usize, usize) -> Option<Vec<u8>>) -> Vec<String> {
    let g = |k: &str| s.get(k).copied();
    let (Some(kept), Some(ids), Some(manager), Some(half), Some(buckets), Some(bstride), Some(hstride), Some(count_at), Some(recs_at), Some(rec_len), Some(table), Some(next), Some(slot_at), Some(dump)) = (
        g("ids_kept"), g("ids"), g("manager"), g("half"), g("buckets"), g("bucket_stride"), g("half_stride"), g("count"), g("records"), g("record"), g("request_table"), g("next"), g("slot"), g("dump"),
    ) else {
        return vec!["stream.watchdog.txt is missing a value".into()];
    };
    let u = |a: u64, n: usize| -> Option<u64> { rd(a as usize, n).map(|b| b.iter().rev().fold(0u64, |x, &y| x << 8 | y as u64)) };
    let hex = |b: &[u8]| b.iter().map(|x| format!("{x:02x}")).collect::<String>();
    let mut out = vec![];
    let Some(n) = u(rsp + kept, 4) else { return vec![format!("ids kept unreadable at rsp {rsp:#x}")] };
    let n = n.min(g("max_ids").unwrap_or(32));
    let Some(m) = u(exe + manager, 8) else { return vec!["the manager pointer is unreadable".into()] };
    let h = u(m + half, 4).unwrap_or(0);
    out.push(format!("{n} ids walked; manager {m:#x}, live half {h}"));
    for i in 0..n {
        let Some(id) = u(rsp + ids + 4 * i, 4) else { break };
        let id = id & 0xfff_ffff;
        if id == 0xfff_ffff {
            continue;
        }
        let b = m + (id % buckets) * bstride + h * hstride;
        let (count, recs) = (u(b + count_at, 4).unwrap_or(0), u(b + recs_at, 8).unwrap_or(0));
        let rec = (0..count.min(1 << 16)).map(|k| recs + k * rec_len).find(|&r| u(r, 4).is_some_and(|x| x & 0xfff_ffff == id));
        let Some(rec) = rec else {
            out.push(format!("id {id:#x}: no record (bucket {:#x} holds {count} at {recs:#x})", id % buckets));
            continue;
        };
        let rb = rd(rec as usize, rec_len as usize).unwrap_or_default();
        let slot = u(rec + slot_at, 2).unwrap_or(0) & 0x1f;
        let mut r = u(m + table + slot * 8, 8).unwrap_or(0);
        let mut hops = 0;
        while r != 0 && hops < 10_000 && u(r, 4).is_some_and(|x| x & 0xfff_ffff != id) {
            r = u(r + next, 8).unwrap_or(0);
            hops += 1;
        }
        let req = if r != 0 && u(r, 4).is_some_and(|x| x & 0xfff_ffff == id) {
            rd(r as usize, dump as usize).map_or("unreadable".to_string(), |d| format!("{r:#x} after {hops} hops: {}", hex(&d)))
        } else {
            format!("none (slot {slot}, {hops} hops)")
        };
        out.push(format!("id {id:#x}: record {rec:#x} {}; request {req}", hex(&rb)));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// On a made-up manager: an id's record found in its bucket and live half, its request
    /// found down the slot's list, a missing id named.
    #[test]
    fn the_walk_finds_records_and_requests() {
        let mut mem: HashMap<usize, u8> = HashMap::new();
        let mut put = |a: u64, v: u64, n: usize| {
            for k in 0..n {
                mem.insert(a as usize + k, (v >> (8 * k)) as u8);
            }
        };
        let s: Sites = [("ids_kept", 0x8c), ("ids", 0x90), ("manager", 0x100), ("half", 0x14), ("buckets", 7), ("bucket_stride", 0xa0), ("half_stride", 0x10), ("count", 0x24), ("records", 0x28), ("record", 0x1c), ("request_table", 0x1000), ("next", 0x80), ("slot", 0x1a), ("dump", 0x10)].iter().map(|(k, v)| (k.to_string(), *v)).collect();
        let (exe, rsp, m) = (0x1_0000u64, 0x9_0000u64, 0x20_0000u64);
        put(exe + 0x100, m, 8);
        put(m + 0x14, 1, 4);
        put(rsp + 0x8c, 2, 4);
        put(rsp + 0x90, 0x123, 4);
        put(rsp + 0x94, 0x55, 4);
        // id 0x123: bucket 0x123 % 7 = 4, half 1.
        let b = m + 4 * 0xa0 + 0x10;
        put(b + 0x24, 2, 4);
        put(b + 0x28, 0x30_0000, 8);
        put(0x30_0000, 0x77, 4);
        for k in 0..0x1cu64 {
            put(0x30_001c + k, 0, 1);
        }
        put(0x30_001c, 0x1000_0123, 4);
        put(0x30_001c + 0x1a, 5 << 5 | 3, 2);
        // Slot 3's list: another request, then 0x123's.
        put(m + 0x1000 + 3 * 8, 0x40_0000, 8);
        put(0x40_0000, 0x999, 4);
        put(0x40_0080, 0x41_0000, 8);
        put(0x41_0000, 0x123, 4);
        for k in 4..0x10 {
            put(0x41_0000 + k, 0xab, 1);
        }
        let rd = |a: usize, n: usize| (0..n).map(|k| mem.get(&(a + k)).copied()).collect::<Option<Vec<u8>>>();
        let lines = walk(&s, exe, rsp, &rd);
        assert_eq!(lines[0], format!("2 ids walked; manager {m:#x}, live half 1"));
        assert!(lines[1].starts_with("id 0x123: record 0x30001c ") && lines[1].contains("request 0x410000 after 1 hops: 23010000ababab"), "{}", lines[1]);
        assert!(lines[2].starts_with("id 0x55: no record"), "{}", lines[2]);
    }
}
