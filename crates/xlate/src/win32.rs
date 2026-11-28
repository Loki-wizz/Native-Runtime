//! xlate: the six kernel32 functions the old crate took from windows-sys, declared with the
//! same shapes so its call sites stay as they were (the card guard, the validator's loading).
#![allow(non_snake_case, clippy::upper_case_acronyms)]

use std::ffi::c_void;

pub type HANDLE = *mut c_void;
pub type FARPROC = Option<unsafe extern "system" fn() -> isize>;
pub const WAIT_OBJECT_0: u32 = 0;
pub const WAIT_ABANDONED: u32 = 0x80;

#[link(name = "kernel32")]
unsafe extern "system" {
    pub fn LoadLibraryW(name: *const u16) -> HANDLE;
    pub fn GetProcAddress(module: HANDLE, name: *const u8) -> FARPROC;
    pub fn CreateMutexW(attributes: *const c_void, initial_owner: i32, name: *const u16) -> HANDLE;
    pub fn WaitForSingleObject(handle: HANDLE, milliseconds: u32) -> u32;
    pub fn ReleaseMutex(handle: HANDLE) -> i32;
    pub fn CloseHandle(handle: HANDLE) -> i32;
}
