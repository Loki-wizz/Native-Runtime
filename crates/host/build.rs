fn main() {
    // The probe must leave the mapped exe's preferred base free, as the program does.
    println!("cargo:rustc-link-arg-bin=probe=/BASE:0x7FF500000000");
}
