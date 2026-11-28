# Working rules for every lane

The plan is `C:\Claude\Victory 30FPS Playable\scratch\port\PLAN.md`. It is final. Read it in full, word for word, before anything else, then your own section and your think-tank page (plan section 13, step 2), as facts about the game only. A problem found while building is fixed inside the plan; only a measured fact reopens a decision, and that goes to the orchestrator.

## The train
- `main` is the train. Only the orchestrator merges into it.
- You work in your own worktree on your own branch (`lane/<letter>-<name>`), and you commit there. Small commits that build: `cargo check --workspace --offline` and your crate's tests pass before each one.
- When a piece is ready, message the orchestrator with the commit hash and one line on what it proves. The orchestrator reviews `git diff main...<your branch>`, merges, and checks the workspace. After a merge, `git merge main` into your branch before going on.
- You own your crate's folder. A change in another lane's crate, in `host`'s public items, in `Cargo.toml` at the root or in this file is a request to the orchestrator, not an edit.
- Message the orchestrator only with a commit, a blocker, or a fact that changes another lane's piece.

## The seam
- `host` owns the log (`host::log!`), the stop-and-count facility (`host::stub!`, `host::stop!`, `host::Counter`), the paths (`host::paths`) and the import binder. The other six crates depend on `host` and never on each other unless the orchestrator adds the edge.
- Each crate answers console-only imports through `pub fn exports() -> host::Exports`. `app` hands the tables to `host::run`.
- Anything not written yet is `host::stub!("crate: name")` if the game survives it, `host::stop!("crate: name")` if it does not. Never a silent zero or a silent success. A zero in a log counts only beside a `Counter` that can fire.
- Nothing of ours refuses the game for a capacity of ours: it grows, and a `Counter` counts the growth.

## Which crate may depend on which
`host` <- `mem` <- `gfx` <- `stream`, `rt`. `shader` depends on `host` only; `gfx` may depend on `shader` (pipelines from the cache). `stream` and `rt` may also depend on `mem`. Never the other way: a lower crate that needs something from a higher one takes it as a value handed down at a call (for example `gfx` hands `mem` the real device when the game creates it). The orchestrator adds any other edge.

## Reporting
The orchestrator sees the first 400 characters of the last message of your turn. So end a turn only at a commit or a blocker, and start that message with: your lane, the commit hash, what it proves, and what you need from the orchestrator or another lane (or "nothing"). Do not end a turn to ask whether to continue: continue. A question you can settle from the plan, the exe or Windows' documentation you settle yourself, and say so in the commit message.

## Facts from the exe: lane X supplies and validates them
- Lane X (session name `lane-x-exe`) reads the exe and the game's DLLs for everyone. Its ledger is `C:\Claude\Victory 30FPS Playable\scratch\port\exe\LEDGER.md`, with pages beside it. Every fact there has an id (`X-123`), its evidence (where in the exe, how it was checked) and a state: **verified** (checked by lane X itself, by two independent readings where the exe allows), **inferred** (one reading, or a lane's own), **needs a run** (the exe cannot say; the log line that would is named), or **wrong**.
- Before you build on anything learnt from the exe (an import's signature, an interface slot's meaning and arguments, a structure's layout, a patch site, a constant, a format, a claim in the plan or a think-tank page), look it up in the ledger. If it is not there, or not verified, write a request: `scratch\port\exe\requests\<your lane letter>-<nn>.md` (what you need, what you believe and why, what you will build on it), then tell lane X with `SendMessage` (find `lane-x-exe` with `ListAgents`). Do not wait idle: go on with work that does not depend on the answer. You may read the exe yourself meanwhile, but your own reading stays "inferred" until lane X has checked it independently, from the exe, not from your write-up.
- Name the ledger id wherever a fact from the exe is used: beside each entry of a sites file, and in code as a comment `// exe: X-123`. Ids are not addresses and may be in the repository.
- A commit may rest on an inferred fact if its id is named. The orchestrator lists the ids at each merge; lane X verifies them in the order the next gate needs them; no gate counts as passed while a fact on its path is unverified. A fact found wrong goes to its lane and the orchestrator at once.

## Sites files are shared and unversioned: park, do not publish
`scratch\port\sites\` is read by every run of every lane and by the orchestrator's card runs, and it is outside git, so it can get ahead of `main`. A new or changed file that code on `main` cannot yet read (a new patch site, a new hook export, a new line format) is written as `<name>.after-merge` beside the live file. The orchestrator's train renames every parked file to its live name right after it has merged all lanes. For your own runs before that, copy the folder and point `VICTORY_SITES` at your copy. Never edit a live file in a way the code on `main` cannot read.

## What never enters this repository
- Game files, bytes from them, decompiler output, byte patterns, addresses or offsets in the game's code or data. Not in code, comments, tests or commit messages.
- Game-derived data our code needs at run time (patch sites with their hashes, addresses, constant tables carried over as data) lives in `host::paths::sites_dir()`, one file per crate, loaded at run time. Notes go in `scratch\port\`.
- Allowed in code, because they are the platform's interface and not the game's bytes: the names of imported functions and DLLs, the slot numbers and argument layouts of the console's interfaces, documented constants of file formats and of the console GPU's instruction set.
- Public documentation of a standard (Direct3D 12, PE, zlib, the GPU family's published instruction encoding) may be read and written from. Source code of other projects may not be copied or followed.
- Code from the old layer or any downloaded project: not as a dependency, a copy or a design reference. Exceptions: plan rule 1(b), and the owner's decision 3 (below).
- Nothing is pushed or published.

## Third-party crates
The allowed list is `[workspace.dependencies]` in the root `Cargo.toml`: today the `windows` crate only (Microsoft's bindings), with the features your crate needs. Ask before adding one. Builds are `--offline`.

## Tools and sources of truth
- The game's exe, DLLs and data in `host::paths::game_dir()`, read with the tools in `C:\Claude\tools` as `scratch\review\re-tools-setup.md` describes: GhidraMCP on `127.0.0.1:8089` (the exe) and `8090` (the DLLs) through `curl.exe`, only endpoints whose `/mcp/schema` entry is read-only; `x64dis`; the static tools.
- Windows and Direct3D 12 as documented. The measured facts in plan section 3: do not re-derive them.
- The old work (`wt-int`, `wt-native-rt`, `wt-bb-translator`) may be opened only under decision 3 (below). `victory-fork`, `ztrx*`, `build-play`, `sdk` stay closed. Do not search from the project root (it times out); search the folder you mean.

## The card and the game
- Only the orchestrator launches the game or touches the graphics card. Your tests run on the processor or on the software renderer (WARP). When you need the card, hand the orchestrator a probe command.
- You may map the exe and bind its imports in a test. You never call its entry point.

## Habits
- No `cargo fmt`. No subagents. No planning or analysis documents unless asked: findings that other lanes need go in one page of yours under `scratch\port\`.
- Speed claims come from release builds in the same camera view, measured by the orchestrator.

## The standing rule: a ground-up PC port (the owner, 2026-11-27)
"You are a game studio, game lead, tasked with porting this game to PC. Your lanes are game studios, senior devs, tasked with porting this game to PC. I should not see any old Xbox code, thought process, and thinking coming over. This is a ground-up PC port."
- Every piece takes the form a PC game ships: what the card reads lives in card memory, objects are Direct3D 12 objects made once and cached, services are the PC's services. No per-frame copy, mirror or re-creation that exists only because the console did it another way.
- The fast PC form is the default. A slower stand-in may exist only as a named fallback switch (`...=0`), never as the default "until a reading comes in".
- Work is not sized or paced by human effort. Convert everything; split it and take it in parallel.
- The exe stays the source of truth for what the game asks. What must not come over is how the old compatibility layer answered it.

## Decision 3: reading the old code for the five blockers (the owner, 2026-11-27)
"I'm giving you permission to reference the old code from the forks and everything else ... We are a native app, so this is just to help you figure out maybe how to get around these problems, not for you to take these ideas and re-implement them."
- You may read `wt-int`, `wt-native-rt` and `wt-bb-translator` to learn how a problem on your blocker was got around (which fact about the game or the console it rested on). Read only what your blocker needs; `scratch\port\BLOCKERS.md` names the files.
- Nothing is copied: no code, no structure, no names, no design. Your piece is written new, in the PC form above.
- A fact taken from the old code (a register's meaning, a layout, a method's answer) is a lead, not a fact: lane X checks it against the exe and gives it a ledger id before code rests on it.
- No addresses, offsets, byte patterns or tables from the old code into git. Game-derived data goes to `scratch\port\sites\` as before.
- Nothing is downloaded; this covers only what is on disk.

## Heavy jobs and the card run (the owner, 2026-11-27: "one run at a time")
- A card run must have the processor. Every corpus run, census, reference check and long test of yours starts at idle priority: prefix it with `powershell -NoProfile -Command "Start-Process -Wait -NoNewWindow -PriorityClass Idle -FilePath cargo -ArgumentList '<args>'"` or lower it right after start (`Get-Process <name> | % { $_.PriorityClass = 'Idle' }`). At most 8 worker threads each, as before.
- One game instance on the machine at a time. While the file `scratch\port\CARD-RUN` exists the orchestrator is on the card: do not start a software-renderer game run or a new corpus job until it is gone. Lane C holds the software-renderer launch right and creates the same file for its own runs (and removes it).

## Languages and vendor interfaces (the owner, 2026-11-27)
- Rust stays the language of everything we own. Converted shader programs are HLSL. Analysis and tooling outside this repository are Python.
- A vendor's C interface (Direct3D 12 beyond the `windows` crate, the upscaler interface, any SDK header) is used through bindings generated from the vendor's own header at build time, checked by a layout test (sizes and field offsets) against the header's version. Do not type a vendor structure by hand from memory or from a decompile.
- Vendor headers and libraries live outside this repository, under `C:\Claude\tools\`; the build reads them from there and nothing of them is committed. A missing one is a named build error, not a silent fallback.
- A small C or C++ shim is allowed only where a vendor library needs a real C++ class on our side; one file per library, named for it, with the reason in its first line.

## The standing train (2026-11-27 night)
- `scratch\port\autotrain.sh` runs all the time: whenever a lane branch is ahead of `orch` it merges, tests and advances `main` (no game run), usually within minutes. A branch that conflicts is skipped and named in `logs\native\autotrain.log`; a test failure is retried once.
- So: merge `main` into your branch before each commit, commit small, and look at the log line for your branch instead of waiting for the orchestrator. A red test on main is everybody's stop: fix or revert first.
- `scratch\port\TRAIN-PAUSE` holds the train (hand merges in the orch checkout, timing runs on the card); only the orchestrator creates it.
