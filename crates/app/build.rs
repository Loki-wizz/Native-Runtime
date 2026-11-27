fn main() {
    // Leave the game exe's preferred base free (PLAN section 4).
    println!("cargo:rustc-link-arg-bins=/BASE:0x7FF500000000");
}
