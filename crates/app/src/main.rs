//! The program. Nothing lives here: it hands every crate's import table to `host`.

fn main() {
    host::run(&[sys::exports(), mem::exports(), gfx::exports(), shader::exports(), rt::exports(), stream::exports()])
}
