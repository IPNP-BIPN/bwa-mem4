# Branches, CI and releases

Moved unchanged from CONTRIBUTING.md. Contribution policy and the technical guide are in
[CONTRIBUTING.md](CONTRIBUTING.md).

- **`dev` is the default branch and the target for every pull request.** `main` is the released
  line: it only ever advances by merging `dev`, so anything on `main` has been through CI and, for
  a release, through the manual gates below.
- Work happens on a topic branch off `dev` (`feat/...`, `fix/...`, `perf/...`, `ci/...`), and lands
  in `dev` by PR. Both CI workflows run on every PR, so a red gate is visible before review rather
  than after merge.
- **What runs where, and why.** A pull request builds and tests on Linux x86_64 and Linux arm64,
  plus the full 58-case parity gate. A push to `dev` or `main` additionally builds on macOS arm64
  and macOS x86_64. Nothing runs twice: `push` is limited to the long-lived branches, so a commit
  on a PR branch no longer triggers an identical second run.

  This is a cost decision, and the reason is a billing multiplier rather than a slow job. On a
  private repository GitHub bills macOS runners at 10x: measured here, macos-15-intel took 2.9
  minutes and was charged 29, macos-14 took 1.5 and was charged 15, while the two Linux jobs
  together took 2.2 and were charged 2. Two jobs that were not the slowest accounted for 96% of the
  bill. Neither SIMD path loses coverage, because `ubuntu-24.04-arm` compiles and runs the NEON
  kernels and `ubuntu-22.04` the AVX2 ones. What macOS adds is the operating system itself, checked
  before code reaches a long-lived branch and again on every release.
- **The AVX-512 kernels are checked by an emulator, and you should know why.** No GitHub-hosted
  runner reliably has AVX-512: the `ubuntu-22.04` pool is uniformly AMD EPYC 7763 (Zen 3, no
  AVX-512), and although `ubuntu-24.04` now sometimes draws a part that exposes `avx512bw`, it is
  roughly one draw in six. For months that meant three byte-identity tests self-skipped everywhere
  and CI stayed green about kernels that had never executed anywhere at all.

  `.github/workflows/avx512-check.yml` fixes that with **Intel SDE**, pinned by URL and SHA-256. It
  runs on every pull request touching `crates/bwa-neon/**`, weekly, and on dispatch. Two arms, and
  the pair is the point: `-skx` is the ISA floor, because the runtime dispatch selects those kernels
  on `avx512bw` alone and Skylake-X has it without VBMI or VNNI, so an instruction from a newer set
  slipping into a BW-gated block fails there instead of in a user's alignment; `-spr` is the target
  the kernels were tuned against. A third step reads SDE's dynamic instruction mix and fails if the
  kernel never issued an EVEX-encoded instruction, so "the test passed" cannot mean "the fallback
  passed".

  What it cannot do is **price** anything: SDE is an interpreter about two orders of magnitude off
  the hardware, with none of the port pressure the kernel tuning is about. Speed claims on AVX-512
  need a real Intel draw (`bench-x86` with `require_avx512=true`), never this workflow.

  On x86_64 Linux you can run the same thing locally with `scripts/avx512_sde.sh` (it pins the same
  SDE build by SHA-256 and runs the same two chip arms). There is no macOS or aarch64 build of SDE,
  so on those hosts the workflow is the only route.

  Note also that the **58-case parity gate** can now run on that path: dispatch `parity.yml` with
  `runner: ubuntu-24.04` and `require_avx512: true`, which forces `BWA4_RESCUE_TIER=avx512` and
  `BWA4_EXTEND_TIER=avx512` so the gate cannot quietly re-test AVX2. It also runs weekly on that
  pool and takes the 512-bit path whenever the draw allows. First green run: 64 cases, 0 failures.
- A **release** is one act: push an annotated `vX.Y.Z` tag on `dev`. Everything else is automatic.
  `.github/workflows/release.yml` then, in this order: refuses to start unless the tag matches the
  workspace version, builds the four supported targets, proves each binary rebuilds the committed
  `testdata/tiny` index byte-identically and aligns 500 pairs into exactly 1000 records,
  **fast-forwards `main` to the tagged commit**, and only then publishes the GitHub Release.

  The promotion is ordered before publishing on purpose: if `main` cannot be fast-forwarded, no
  Release appears pointing at a commit `main` does not contain. And it is a fast-forward only. If
  `main` has diverged, the job stops and asks for a human, because resolving that automatically
  inside a release job is how an unreviewed tree gets published.

  The tag's own annotation becomes the release notes, so write it as if users will read it, because
  they will. The workflow appends the download table itself, so the annotation carries only the part
  a workflow cannot know. Follow COMBINE-lab/salmon's shape, which is the reason this project's
  releases are laid out the way they are:

  - a title and a one-paragraph summary saying what KIND of release it is, and explicitly what is
    NOT affected (output? index rebuild? which platforms?);
  - one `##` section per change, named `Fix:` / `Change:` / `Improvement:` with the issue or PR
    number, explaining the ROOT CAUSE rather than the symptom, with the measurements that justify
    it and the C line numbers where upstream behaviour is at stake;
  - an `## Upgrading` section: is it drop-in, does anything about the output or the command line
    behave differently, and how to opt out;
  - anything deliberately NOT done, stated plainly. A release note that only lists wins is a
    marketing document.
  - a `## Credits` section naming who did what, per change rather than as a lump. Ideas count:
    where a change came from someone else's fork, PR or review, say so and link it, even when none
    of their code was merged. `git log <prev>..<tag> --format='%an'` and the `Co-Authored-By:`
    trailers are the starting point, not the answer, because they miss the person whose refused PR
    identified the trap the merged version avoids.
- The tag must match the workspace version in `Cargo.toml`. The release workflow refuses to build
  otherwise, and that check is not bureaucratic: the version is stamped into `@PG VN:` on every
  SAM/BAM/CRAM the binary writes, so a mismatch mislabels other people's data.

**CI and the release build on deliberately different macOS runners, in opposite directions.** CI
uses the newest (`macos-26`, `macos-26-intel`) because the point there is to learn early that the
current OS broke something. The release uses older ones (`macos-14`, `macos-15-intel`) because the
build host sets the FLOOR: `hts-sys` compiles vendored htslib with `cc`, which without an explicit
target adopts the host's deployment version, so building on macOS 26 would stamp a minimum of 26
onto the artifact and lock out every user below it. `MACOSX_DEPLOYMENT_TARGET` is pinned per target
and then verified on the built binary with `otool`, so a future runner swap cannot silently raise
the floor. Measured on the v3.0.0 artifacts (that release was deleted in the rename): arm64
requires macOS 11.0, x86_64 requires 10.12.

Release artifacts are built with an empty `RUSTFLAGS`, overriding `.cargo/config.toml`'s
`-C target-cpu=native`. A binary built with `native` runs only on CPUs at least as capable as the
build machine's, so publishing one would ship `SIGILL` to every user with an older processor.
Nothing is lost: the SIMD kernels are chosen at runtime, not by `-C target-cpu`.

**Release notes must not @-mention strangers.** Every SAM header tag starts with `@`, and GitHub
renders `@PG` in a release body as a mention of the user `pg`. That pulled an unrelated person onto
the v3.0.0 release as a participant. The publish step now wraps bare `@XX` tokens in backticks
before creating the release, and warns if any survive. Write tags with the tags quoted anyway.

**The release workflow also runs on pull requests**, building all four targets and publishing
nothing, the way COMBINE-lab/salmon and oarfish do it. It matters here more than usual: that
workflow is the only place the artifact byte-identity gate runs, so without a PR trigger a broken
release path would be discovered while tagging, which is the worst possible moment. Manual runs
take a `dry_run` switch (as FelixKrueger's repos do) that builds and validates while touching
neither `main` nor the Releases page.

**crates.io.** The workspace publishes as ten crates, all under the `bwa-mem4` prefix:
`cargo install bwa-mem4` gets the binary, and the libraries are `bwa-mem4-core`, `bwa-mem4-index`
and so on. The unprefixed names (`bwa-core`, `bwa-mem`, ...) were free and deliberately not taken:
`bwa-mem` is the name of Heng Li's algorithm, and claiming it would deny it to the upstream
ecosystem permanently. The crates.io package names differ from the Rust library names, which are
unchanged, so no source file refers to the new names.

Publishing runs from `.github/workflows/publish-crates-io.yml` after a successful Release, and
needs a `CARGO_REGISTRY_TOKEN` repository secret. It is idempotent (a crate already at that version
is skipped) and it waits for each crate to be indexed before publishing the next, because a
dependent cannot resolve a dependency the registry has not surfaced yet. `workflow_dispatch` offers
a dry run that packages everything and uploads nothing.

Before tagging, run the two manual gates that CI cannot: `scripts/alt_parity.sh` (ALT contigs,
needs the 3.2 GB GRCh38 analysis set) and, for anything touching the aligner, `scripts/giab30x_pe.sh`.

