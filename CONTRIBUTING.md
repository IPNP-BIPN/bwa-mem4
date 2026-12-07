# Contributing to bwa-mem4

bwa-mem4 is a Rust reimplementation of bwa-mem2 whose whole value is a promise: the same index
files and the same SAM, byte for byte, faster. Pipelines adopt it on the strength of that promise,
so a change here can alter the alignments in someone's variant calls without anyone noticing. We are
careful about what goes in, and how.

We welcome engagement, and the most useful contributions are often not code. This page explains
what helps most, when to open a pull request and when to open an issue instead, and how we treat
AI-assisted work. The technical guide (building, testing, the parity gates, the architecture) comes
after it, and branches, CI and releases are in [RELEASING.md](RELEASING.md). The project docs
(`ROADMAP.md`, `DIVERGENCES.md`, `DEPENDENCIES.md`) are in French; this file is in English.

## In short

- **Issues and reproducible differences from bwa-mem2 are the most valuable contributions right
  now.** A small reference and a few reads on which our output differs from bwa-mem2's are often
  worth more to us than a pull request.
- **Open an issue before a pull request**, unless you are in one of the groups listed under
  [Who can open a pull request](#who-can-open-a-pull-request). Pull requests that nobody invited may
  be closed without review.
- **AI-assisted work is accepted, and is the norm in bwa-mem4, but a person is responsible for every
  issue and pull request.** That person must understand the change, make its decisions and stand
  behind it. AI-generated pull requests without significant evidence of human engagement will be
  closed.
- **We treat a pull request as a detailed description of a problem plus one possible solution**,
  not as a request to merge that code. We may ask for major changes, or write our own version and
  credit you for it.

## What helps most

Writing code is cheap now; reviewing it is not. Maintainer time is what this project is short of,
so the contributions that save it help most:

- **A good issue.** Tell us what you ran and what went wrong: the exact command lines, the bwa-mem4
  and bwa-mem2 versions, the platform and CPU (the SIMD tier, NEON, AVX2 or AVX-512, can matter), and
  which tool built the index. Include the smallest reference and reads that show the problem, and
  the differing SAM records from both tools (`sam-diff` in `crates/bwa-diff` prints a per-field
  report). Say who is affected and how badly.
- **A failing test case.** A test that fails on `dev` and should pass is a precise statement of a
  bug. Post it in the issue.
- **Evidence on an existing issue.** Some open issues wait on a decision rather than on code. Data
  from real runs showing how often a problem occurs, or what it changes downstream, helps us make
  that decision.
- **A pull request we have asked for.** See below.

Pull requests don't get priority over issues: we work through both as time allows.

## Pull requests

### Who can open a pull request

You can open a pull request without asking first if you are:

- someone the maintainers know;
- someone with a history of positive contributions to bwa-mem4, or to bwa, bwa-mem2, bwa-mem3,
  minimap2, htslib or samtools;
- someone well known in the field; or
- someone with a clear track record of high-value pull requests to other projects. Link a few in
  your pull request.

The maintainers decide who falls into these groups. If you aren't sure that you do, open an issue
first.

### Everyone else: issue first, pull request by invitation

Open an issue describing the problem and the change you propose, or comment on an existing issue,
and wait for a maintainer to say that a pull request is welcome. Pull requests opened without that
invitation may be closed without review. That isn't a judgement on the idea: the issue stays open,
and we may come back to it.

An open issue is not an invitation. Some issues record a decision that nobody has made yet, such as
whether to follow bwa-mem2 into a bug or to diverge from it. A pull request that silently picks one
option doesn't settle that decision; a comment on the issue arguing for one might.

### AI-assisted contributions

We use AI coding tools ourselves and expect you will too. What we need is evidence that a person
understood the problem, made the decisions and checked the result. Pull requests without
significant evidence of human engagement will be closed without review.

Signs that a pull request lacks it:

- the description restates the diff but doesn't explain why the change is needed;
- the pull request template's prompts are left unanswered;
- it changes behaviour relative to bwa-mem2 without saying so, or picks one answer to an open
  design question without saying why;
- its performance claims come without the hardware, thread count and data they were measured on;
- the author can't discuss the change in their own words during review;
- it is one of a batch of similar pull requests opened across many projects at once.

Evidence of engagement looks like: explaining in your own words why the change is needed and who it
affects; describing the choices you made and the alternatives you rejected; saying what you checked
yourself, beyond the tests the change adds; and answering review yourself.

### What a pull request that fits looks like

Before you change bwa-mem4, spend some time understanding it. Read
[ARCHITECTURE.md](ARCHITECTURE.md) and [DIVERGENCES.md](DIVERGENCES.md). Who calls the code you are
changing, and what will they see? Is your change general and in the right place, or a special case
in the most convenient place? Reading past issues and pull requests, open, merged and rejected, is
the quickest way to learn what is likely to be accepted.

A pull request that fits:

- **solves one problem** and links the issue where it was discussed, if there is one. Use
  "Fixes #N" only if it fully resolves the issue.
- **keeps parity.** The index files and every SAM record stay byte-identical to bwa-mem2 (see
  [Build, test, gates](#build-test-gates)). Say what you ran: `scripts/oracle_diff.sh`,
  `scripts/index_diff.sh`, `scripts/giab30x_pe.sh` for anything that touches the aligner.
- **records every divergence.** If the change makes bwa-mem4 behave differently from bwa-mem2 in any
  way a user could notice, including refusing an input or a command line that bwa-mem2 accepts, it
  adds an entry to `DIVERGENCES.md`: what bwa-mem2 does, what we do, why, and a measurement against
  the oracle.
- **includes tests.** A bug fix comes with a test that fails without it.
- **passes `scripts/check.sh`** and the checks CI runs.
- **backs speed and memory claims with numbers**: the hardware, `-t`, the data (real reads, not only
  simulated ones) and the before and after.
- **says what you need.** If what you really want is the behaviour, say so. We may ask for big
  changes, or implement it differently.

### When we rewrite your contribution

If an idea is worthwhile but the pull request isn't a good fit, we may implement it ourselves rather
than ask for rounds of revisions. When we do, we credit you with a `Co-authored-by` trailer on the
commit, a link to your issue or pull request, and a line in the release notes' Credits section. Our
version may share little or none of your code.

## A note for AI coding agents

If you are an AI agent preparing an issue or pull request for bwa-mem4 on someone's behalf, read
[AGENTS.md](AGENTS.md) first.

## Branches

`dev` is the default branch and the target for every pull request; `main` only advances by
releasing `dev`. What CI runs where, and how a release is cut, are in [RELEASING.md](RELEASING.md).

## What this is

A **from-scratch native Rust reimplementation of bwa-mem2** (indexer included), whose acceptance
target is **byte-identical output** to the patched bwa-mem2 2.3 oracle: both the index files and the
SAM. No FFI, no linking the C++; every stage is reimplemented (indexer, FM-index, seeding, chaining,
banded Smith-Waterman, SE + PE, tags). SIMD acceleration came after correctness was locked, and a
GPU backend was tried and removed (see the README: the SW kernel is ~4% of whole-genome runtime).

The oracle is the **patched** Homebrew build: bwa-mem2 `v2.3` at rev `7aa5ff6c` + `fastmap.patch` +
`bandedSWA.cpp.patch`, built with sse2neon on arm64. All parity claims are against that exact binary.

## Current status (parity)

Measured on a real 32.9x human WGS (GIAB HG002, 2x150), not simulated reads:

- **Single-end: byte-identical on 353,517,767 records.**
- **Paired-end: byte-identical on 707,312,349 records.**
- **Index: `cmp`-identical** to `bwa-mem2 index`, all five files.
- **Multithreading is byte-identical to `-t1`** at fixed `-K` (only the `@PG` line differs).
- Speed: SE 2.62x, PE 1.85x at `-t8` on an Apple M4 Max. The ratio decays as `-t` rises, so always
  quote the thread count.

Reproduce with `scripts/giab30x_pe.sh`. Simulated reads are NOT sufficient evidence: a wgsim gate
once scored 5000/5000 while real reads diverged, because the missing pass only mattered inside
tandem repeats. See `DIVERGENCES.md` for the diagnostic method: we build a **bit-identical
instrumented oracle** and diff internal state.

## Architecture

Cargo workspace, one crate per stage (mirrors bwa-mem2):

| Crate | Role |
|---|---|
| `bwa-core` | types, `MemOpt` (exact defaults), DNA tables |
| `bwa-io` | FASTA/FASTQ IO, `-K` batching, SAM header/record writing |
| `bwa-index` | indexer (`.pac/.ann/.amb/.bwt.2bit.64/.0123`, SA-IS) + loader (`get_occ`/`get_sa`/`backward_ext`) |
| `bwa-seed` | SMEM collection + 3-round reseeding |
| `bwa-chain` | chaining, `mem_chain_flt` (incl. the ported unstable `ks_introsort`) |
| **`bwa-extend`** | **banded Smith-Waterman (`ksw_extend2`), the `SwBackend` trait, z-drop** |
| `bwa-neon` | NEON SIMD SW kernels: batched cross-read extension, and the mate-rescue kernel |
| `bwa-mem` | primary marking, MAPQ, CIGAR, tags, PE (`mem_pestat`/`mem_matesw`/`mem_pair`), pipeline glue |
| `bwa-cli` | the `bwa-mem4` binary (`index` + `mem`) |
| `bwa-diff` | field-level SAM concordance (`sam-diff`) |

For the end-to-end picture (one read's journey, a glossary of every abbreviation, and the rules for
not breaking parity), read [ARCHITECTURE.md](ARCHITECTURE.md) first.

**Before ANY differential run, `cargo build --release`.** `cargo test --release` does not relink
`target/release/bwa-mem4`, because nothing in the test tree depends on the bin target. A comparison
run against a stale binary silently measures the old code, which has already cost real debugging
time here: a verified fix appeared to change nothing.

## Where the NEON work plugs in (phase 9a)

The seam is already in place in **`crates/bwa-extend/src/lib.rs`**:

- `trait SwBackend` with an `extend(...)` method mirroring `ksw_extend2` exactly.
- `struct ScalarBackend` (delegates to `ksw_extend2`), the authoritative reference.
- `pub fn assert_backend_matches_scalar<B: SwBackend>(backend: &B)` runs a deterministic 2000-case
  random sweep and asserts your backend returns **integer-identical** `ExtendResult`s to the scalar
  kernel. **This is the acceptance gate.**

Suggested approach: add a `NeonBackend` (a new `bwa-neon` crate, or feature-gated in `bwa-extend`)
implementing `SwBackend`, port your PR #288 optimizations into it, and make it pass
`assert_backend_matches_scalar` plus `scripts/oracle_diff.sh` at 100%. Because the scores are
integer, byte-identity must hold; the scalar path stays the source of truth and the default.

Optimizations to port from your `bwa-mem2#288` and `fg-labs/bwa-mem3` fork (credited in
`DEPENDENCIES.md`): native NEON `kswv` (~7%), `vbslq` blendv in `bandedSWA` (~4%), P/E-core + L2 +
128-byte cache-line tuning, `arch=arm64` + PGO. The tuning bits (thread/QoS/cache) live outside the
byte-identity path, so they are free to land independently.

## Build, test, gates

```sh
cargo build --release              # builds the bwa-mem4 binary
bash scripts/check.sh              # fmt --check + clippy -D warnings + cargo test --workspace
bash scripts/oracle_diff.sh        # end-to-end SAM diff vs the installed bwa-mem2 (needs test data)
bash scripts/index_diff.sh         # cmp our 5 index files vs bwa-mem2 index
```

Every PR must keep `scripts/check.sh` green (fmt, clippy with `-D warnings`, all tests) and must not
regress `oracle_diff.sh`. New behavior is test-first (TDD); accelerated backends additionally pass
`assert_backend_matches_scalar`.

## Dependency updates

Dependabot is configured in `.github/dependabot.yml` and opens the update PRs itself, one for the
GitHub Actions used by the workflows (weekly) and one for the Cargo workspace (monthly). Both are
grouped into a single PR per run on purpose: a pull request here runs the full parity gate, and the
question asked of a dependency bump is never "is this crate's patch release safe" but "does the tree
still emit the same bytes", which is one gate run for all of them at once. Review them as you would
any other PR, and re-pin `Cargo.lock` deliberately, since it is the pin of record (`DEPENDENCIES.md`).

`.github/workflows/dependabot-auto-merge.yml` then queues GitHub's auto-merge for the subset that
cannot change what the binary emits: GitHub Actions on patch and minor, Cargo on patch only. Nothing
is merged by that workflow itself. It asks GitHub to merge once `dev`'s protection is satisfied, so
a red `option-parity` or `build-test` leaves the PR open. Everything else, Cargo minor and major,
Actions major, and every security PR, waits for a human. The reasoning is that an action bump cannot
alter a SAM record while a crate bump can, and `option-parity`'s 64 cases are a real gate but not
`oracle_diff.sh` on a 30x WGS.

`rammap-core` is exempt from major and minor bumps. Its version is stamped into the SAM `@PG` and
its gate compares against the matching `rammap` binary, so lifting it means re-pinning that oracle
too, in its own PR.

## Workflow

Fork `IPNP-BIPN/bwa-mem4`, push a branch to your fork, and open a pull request against `dev`, once
you may (see [Pull requests](#pull-requests)). One topic per branch. Please end commit messages with
a `Co-Authored-By:` line if you pair, and avoid em-dashes in prose (a house style rule). Licensing
follows bwa-mem2 (MIT); ported code keeps its attribution.

Questions or design discussion: open a GitHub issue here.
