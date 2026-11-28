# For every agent and person working on this repository

A port: this Rust workspace runs a console game's own x86-64 executable on Windows by answering the
console's platform and Direct3D 12 API with PC code. The owner's goal: the game on any PC stronger than the
console, at 30 fps first, then 4K, ultrawide and raised quality.

## What is where
- **Branch `orch`**: the code. The orchestrator (one Claude session on the owner's main PC) is the only one who
  commits to it.
- **Branch `notes`** (an orphan branch, no code): the approved plan (`PLAN-NEXT.md`), the state of the work
  (`HANDOFF-2026-11-28.md`, last section first), the comparison with the reference build, the lane briefs
  (`lanes\`), the pictures (`diagrams\`), the facts read from the game's executable (`exe\LEDGER.md`), the
  patch-site lists (`sites\`) and the run scripts. Get it beside the code with
  `git worktree add ../notes notes`.
- **Not in this repository, ever:** the game's files, bytes or shaders; decompiler output; anything from the
  console kit; logs and caches. Do not add them, in any branch.

## How to contribute
1. Read `PLAN-NEXT.md` and the handoff's last section on `notes`. Pick something the plan names, or a fault
   you can show.
2. Branch from `orch` as `ext/<your name>/<topic>`. Never push to `orch` or `notes`.
3. Open a pull request against `orch`. Say what you changed, how you know it is right, and what you could not
   test. The orchestrator reviews every line against the game's executable and applies it himself.
4. No game addresses in the code tree: they belong in notes, and the code refers to a ledger id (`// exe: X-123`).

## Build and test
- `cargo build --profile diag -p app` (add `--offline` once the `windows` crate is in your cargo cache).
- `cargo test --profile diag -p gfx 2>&1 | grep "^test result"` must read `ok`. Tests use the software
  renderer; nothing here needs the game.
- Running the game needs the owner's own dump and the files under `sites\` on `notes`; only the orchestrator
  runs it. If your change needs a run, say exactly what to read in its log.

## Rules that are not negotiable
- Proper fixes only: fix a class of fault at the one place all such calls pass, with a test. No time limits,
  no skipping, no "went on".
- A claim about what the game expects needs evidence: a ledger id, or the place in the executable you read.
- No `cargo fmt` over the tree, no new dependencies without asking (only `windows` is allowed).
- `crates\xlate` is GPL-3 code from an open-source project. This repository is public (the owner's
  decision, 2026-11-28), so the GPL's terms apply to it as distributed.
