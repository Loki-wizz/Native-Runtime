// Top-level build inputs: the game's instance descriptions name each bottom-level structure by
// the game's own destination address. This pass copies them into ours with the address of our
// structure, and writes the per-instance table the converted walks read after a hit. An instance
// naming an address we never built gets our empty structure and mask 0 (never hit), counted in
// post[0]. (A null structure address is legal Direct3D 12, but WARP faults on it.)
cbuffer C : register(b0) { uint count; uint entries; uint2 empty; };
ByteAddressBuffer src : register(t0);   // the game's instance descriptions, 64 bytes each
ByteAddressBuffer keys : register(t1);  // sorted: game address, our address, geometry base (32 bytes)
RWByteAddressBuffer dst : register(u0); // ours, 64 bytes each
RWByteAddressBuffer table : register(u1); // per instance, 80 bytes
RWByteAddressBuffer post : register(u2);  // [0]: instances whose structure was not found

bool less(uint2 a, uint2 b) { return a.y < b.y || (a.y == b.y && a.x < b.x); }

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint i = id.x;
    if (i >= count) return;
    uint o = i * 64;
    uint4 r0 = src.Load4(o), r1 = src.Load4(o + 16), r2 = src.Load4(o + 32), r3 = src.Load4(o + 48);
    uint2 want = r3.zw;
    uint lo = 0, hi = entries;
    [loop] while (lo < hi) {
        uint mid = (lo + hi) / 2;
        if (less(keys.Load2(mid * 32), want)) lo = mid + 1; else hi = mid;
    }
    uint4 hit = uint4(empty, 0, 0); // our address, geometry base, found
    if (lo < entries) {
        uint4 e = keys.Load4(lo * 32);
        if (e.x == want.x && e.y == want.y) hit = uint4(e.zw, keys.Load(lo * 32 + 16), 1);
    }
    if (hit.w == 0 && (want.x | want.y) != 0) { uint old; post.InterlockedAdd(0, 1, old); }
    dst.Store4(o, r0);
    dst.Store4(o + 16, r1);
    dst.Store4(o + 32, r2);
    // Instance flags: the four documented bits only.
    uint idmask = hit.w != 0 ? r3.x : (r3.x & 0x00ffffff);
    dst.Store4(o + 48, uint4(idmask, (r3.y & 0x00ffffff) | (r3.y & 0x0f000000), hit.xy));
    uint t = i * 80;
    table.Store4(t, r0);
    table.Store4(t + 16, r1);
    table.Store4(t + 32, r2);
    table.Store4(t + 48, r3);
    table.Store4(t + 64, uint4(hit.z, hit.w, 0, 0));
}
