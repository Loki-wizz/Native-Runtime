//! XStore, written new from the GDK's public documentation, in its PC form: an offline store.
//! This is the owner's own copy, so the game's license is active and full (not a trial, not
//! a disc), and every product, entitlement and update query comes back empty. There is no
//! store service to reach: the network stays blocked (PLAN section 9). The game reaches it
//! through runtime interface 0dd112ac/b09d803c (exe: SYSTEM-SLOTS.md; the slot order is the
//! GDK's XStore.h order, as the argument shapes show; request B-11 for the rest).

use super::c_void;
use crate::asyncs::{self, Block, E_INVALIDARG, S_OK};

static CONTEXTS: host::Counter = host::Counter::new("sys: XStore contexts made (offline store)");
static LICENSE: host::Counter = host::Counter::new("sys: XStore game license asked (answered: active, full)");

/// Handles the game keeps and hands back: an address of ours, never read.
static CONTEXT: u8 = 0;
static QUERY: u8 = 0;
static PACKAGE_LICENSE: u8 = 0;

unsafe fn put<T>(out: *mut T, v: T) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    out.write(v);
    S_OK
}

fn addr(p: &u8) -> usize {
    p as *const u8 as usize
}

// Slot 3: XStoreCreateContext(user, out context).
pub(crate) unsafe extern "system" fn create_context(_this: usize, _user: usize, out: *mut usize) -> i32 {
    if CONTEXTS.hit() == 1 {
        host::log!("sys: XStore: an offline store (the game's license is active and full; queries are empty)");
    }
    put(out, addr(&CONTEXT))
}
// Slot 4: XStoreCloseContextHandle(context).
pub(crate) unsafe extern "system" fn close_context(_this: usize, _c: usize) {}

static PRODUCTS: u8 = 0;
// Slots 5 and 9: XStoreQueryAssociatedProductsAsync / XStoreQueryEntitledProductsAsync
// (context, product kinds, max items to retrieve per page, block): no products.
pub(crate) unsafe extern "system" fn query_products_async(_this: usize, _c: usize, _kinds: u32, _max: u32, block: *mut Block) -> i32 {
    asyncs::finish(block, &PRODUCTS, S_OK, addr(&QUERY).to_le_bytes().to_vec())
}
// Slot 17: XStoreProductsQueryNextPageAsync(query, block): no more products.
pub(crate) unsafe extern "system" fn next_page_async(_this: usize, _q: usize, block: *mut Block) -> i32 {
    asyncs::finish(block, &PRODUCTS, S_OK, addr(&QUERY).to_le_bytes().to_vec())
}
// Slots 6, 10, 18: the Results (block, out query handle).
pub(crate) unsafe extern "system" fn query_products_result(_this: usize, block: *mut Block, out: *mut usize) -> i32 {
    let mut b = [0u8; 8];
    match asyncs::take(block, &PRODUCTS, &mut b) {
        S_OK => put(out, usize::from_le_bytes(b)),
        hr => hr,
    }
}
// Slot 15: XStoreEnumerateProductsQuery(query, context, callback): there are none to call it for.
pub(crate) unsafe extern "system" fn enumerate_products(_this: usize, _q: usize, _ctx: *mut c_void, _cb: usize) -> i32 {
    S_OK
}
// Slot 16: XStoreProductsQueryHasMorePages(query) -> false.
pub(crate) unsafe extern "system" fn has_more_pages(_this: usize, _q: usize) -> bool {
    false
}
// Slots 19, 23: XStoreCloseProductsQueryHandle(query), XStoreCloseLicenseHandle(license).
pub(crate) unsafe extern "system" fn close_handle(_this: usize, _h: usize) {}

static PACKAGE: u8 = 0;
// Slot 20: XStoreAcquireLicenseForPackageAsync(context, package identifier, block): the
// package's license is held (it is the owner's copy).
pub(crate) unsafe extern "system" fn license_for_package_async(_this: usize, _c: usize, _package: *const i8, block: *mut Block) -> i32 {
    asyncs::finish(block, &PACKAGE, S_OK, addr(&PACKAGE_LICENSE).to_le_bytes().to_vec())
}
// Slot 21: XStoreAcquireLicenseForPackageResult(block, out license).
pub(crate) unsafe extern "system" fn license_for_package_result(_this: usize, block: *mut Block, out: *mut usize) -> i32 {
    let mut b = [0u8; 8];
    match asyncs::take(block, &PACKAGE, &mut b) {
        S_OK => put(out, usize::from_le_bytes(b)),
        hr => hr,
    }
}
// Slot 22: XStoreIsLicenseValid(license) -> true.
pub(crate) unsafe extern "system" fn license_valid(_this: usize, _l: usize) -> bool {
    true
}

/// XStoreGameLicense: skuStoreId[18], isActive, isTrialOwnedByThisUser, isDiscLicense,
/// isTrial, trialTimeRemainingInSeconds (u32 at +24), trialUniqueId[64] (+28),
/// expirationDate (time_t at +96); 104 bytes.
const GAME_LICENSE: usize = 104;
static GAME: u8 = 0;
// Slot 28: XStoreQueryGameLicenseAsync(context, block).
pub(crate) unsafe extern "system" fn game_license_async(_this: usize, _c: usize, block: *mut Block) -> i32 {
    if LICENSE.hit() == 1 {
        host::log!("sys: XStoreQueryGameLicense: active, full (the owner's own copy)");
    }
    let mut l = vec![0u8; GAME_LICENSE];
    l[18] = 1; // isActive; everything else false or empty, and no expiry
    asyncs::finish(block, &GAME, S_OK, l)
}
// Slot 29: XStoreQueryGameLicenseResult(block, out license).
pub(crate) unsafe extern "system" fn game_license_result(_this: usize, block: *mut Block, out: *mut u8) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    asyncs::take(block, &GAME, std::slice::from_raw_parts_mut(out, GAME_LICENSE))
}

static UPDATES: u8 = 0;
// Slot 55: XStoreQueryGameAndDlcPackageUpdatesAsync(context, block): no updates.
pub(crate) unsafe extern "system" fn updates_async(_this: usize, _c: usize, block: *mut Block) -> i32 {
    asyncs::finish(block, &UPDATES, S_OK, 0u32.to_le_bytes().to_vec())
}
// Slot 56: its result count (block, out count): 0.
pub(crate) unsafe extern "system" fn updates_count(_this: usize, block: *mut Block, out: *mut u32) -> i32 {
    let mut b = [0u8; 4];
    match asyncs::take(block, &UPDATES, &mut b) {
        S_OK => put(out, u32::from_le_bytes(b)),
        hr => hr,
    }
}
// Slot 57: its result (block, count, packages): none to write.
pub(crate) unsafe extern "system" fn updates_result(_this: usize, block: *mut Block, _count: u32, _packages: *mut u8) -> i32 {
    asyncs::get_status(0, block, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_license_is_active_and_the_queries_empty() {
        unsafe {
            let b = Box::leak(Box::new(Block { queue: 0, context: std::ptr::null_mut(), callback: None, internal: [0; 4] }));
            let mut c = 0;
            assert_eq!(create_context(0, 0, &mut c), S_OK);
            assert_eq!(game_license_async(0, c, b), S_OK);
            let mut l = [0xffu8; GAME_LICENSE];
            assert_eq!(game_license_result(0, b, l.as_mut_ptr()), S_OK);
            assert_eq!((l[18], l[19], l[20], l[21]), (1, 0, 0, 0), "active; not a trial or disc");
            assert_eq!(query_products_async(0, c, 0xff, 25, b), S_OK);
            let mut q = 0;
            assert_eq!(query_products_result(0, b, &mut q), S_OK);
            assert!(!has_more_pages(0, q));
            assert_eq!(updates_async(0, c, b), S_OK);
            let mut n = 7;
            assert_eq!(updates_count(0, b, &mut n), S_OK);
            assert_eq!(n, 0);
        }
    }
}
