# bwa-mem4

A native Rust reimplementation of the short-read aligner
[bwa-mem2](https://github.com/bwa-mem2/bwa-mem2), indexer included, whose acceptance criterion is
**byte-identical output**: the same index files and the same SAM bytes as the reference C binary.

Not "equivalent alignments". The same bytes.

One deliberate exception, described in full [below](#the-one-path-that-is-deliberately-not-byte-identical-long-reads):
bwa's three long-read presets are mapped by rammap rather than reproduced, because bwa-mem2's own
code tells you not to use them.

## Status

| | |
|---|---|
| Index | byte-identical, all five files |
| Single-end | byte-identical on **353,517,767** records |
| Paired-end | byte-identical on **707,312,349** records |
| ALT contigs | byte-identical on the real GRCh38 analysis set, 261 ALT contigs |
| Speed | SE **8.04x**, PE **8.81x** vs bwa-mem2 2.3 on the full 30x sample at `-t12` (4.5.0); **1.40x (SE) to 1.54x (PE)** faster than fg-labs/bwa-mem3 0.18 on GIAB (Apple M4), see [below](#against-fg-labsbwa-mem3); index build **3.57x** |
| Memory vs bwa-mem3 | peak RSS **9.4 GB vs 13.3** (PE) and **8.8 vs 12.6** (SE) on 2M GIAB pairs at `-t8` against 0.18, same SAM bytes |
| Memory | peak RSS on the full 30x sample SE **9.5 GB** vs 23.2, PE **9.8 GB** vs 22.8 against bwa-mem2; index build 73.8 GB vs 78.7 |
| Output | SAM, BGZF-compressed SAM, BAM, CRAM |
| Option surface | all three subcommands, and **every one of the 35 options `bwa-mem2 mem` accepts**; 64 of 64 per-option SAM parity cases pass |

Measured on a real 32.9x human WGS (GIAB HG002, 2x150), not simulated reads and not a sampled
subset, on 15 Nov 2026 with `scripts/giab_publication.sh` and bwa-mem4 4.5.0 (raw log and per-run
table in [docs/bench/giab-hg002-2026-11-15](docs/bench/giab-hg002-2026-11-15/)). Each tool builds
its own GRCh38 index from the same FASTA (the five files compare identical) and aligns against it.
Every run records wall, CPU, peak RSS and the md5 of its records, so identity is checked on each
run, not once:

| run | bwa-mem2 | bwa-mem4 | speedup | peak RSS, bwa-mem2 / bwa-mem4 | output |
|---|---|---|---|---|---|
| index build, GRCh38 | 499.4 s | 140.1 s | 3.57x | 78.7 / 73.8 GB | 5 files identical |
| 2M pairs SE, median of 5 | 29.5 s | 3.5 s | 8.55x | 20.6 / 9.0 GB | identical |
| 2M pairs PE, median of 5 | 101.6 s | 9.6 s | 10.64x | 20.9 / 9.5 GB | identical |
| full 30x SE, 353,517,767 records | 4776.6 s | 594.1 s | **8.04x** | 23.2 / 9.5 GB | identical |
| full 30x PE, 707,312,349 records | 17114.8 s | 1941.7 s | **8.81x** | 22.8 / 9.8 GB | identical |

What that run is and is not:

- Apple M4 Max (12P + 4E, 128 GiB), `-t12 -K 100000000`, bwa-mem2 2.3 from Homebrew (its
  `version` prints 2.2.1). bwa-mem4 is a plain `cargo build --release` of 4.5.0 (sha256
  `51c5320c...`), not PGO.
- The full sample ran once per tool. The 2M-pair subset ran 5 times, interleaved.
- Each run waited for a 1-min load average under 6 before starting (5.1-6.0 at the starts); an idle
  desktop with the other apps open sits at 4-5.
- The previous run, 5 Nov with 4.4.0 (PGO build, started at load 13-22), gave 3.63x (SE) and 3.49x
  (PE) on the full sample: bwa-mem4 took 1335.7 s and 4725.3 s then, 2.25x and 2.43x longer than
  4.5.0. Its log is in [docs/bench/giab-hg002-2026-11-05](docs/bench/giab-hg002-2026-11-05/).

Speed is on an Apple M4 Max. The ratio is not constant across thread counts: it decays as `-t`
rises, so quote it with the thread count attached.

These speed ratios are arm64/NEON measurements and do not transfer unchanged to x86_64. Both the
extension and mate-rescue Smith-Waterman kernels are vectorised on x86_64 (AVX2, and AVX-512BW where
the CPU has it, selected at runtime), so the SIMD paths are covered on both architectures; but a
head-to-head against bwa-mem2 on a full x86_64 WGS run has not yet been recorded, and the paired-end
ratio in particular (mate rescue is roughly half of PE time) should not be assumed portable until it
is. The `bench-x86` workflow records directional x86 signals on GitHub-hosted runners: a same-runner
scalar/AVX2/AVX-512 rescue-kernel A/B, and a single-chromosome bwa-mem4-vs-bwa-mem2 run; both are
cloud-noisy and small-scale, not the headline ratio.

Such draws, chr21, 1M simulated pairs, interleaved, every binary producing identical records (the
two August rows at `-t8`, the November ones at the runners' 4 threads):

| host | bwa-mem2 | bwa-mem4 | with the archive's `x86-64-v3` | ratio |
|---|---|---|---|---|
| Intel Xeon Platinum 8573C (Emerald Rapids), Aug 2026 | 128.80 s | 93.17 s | 88.28 s | 1.38x |
| AMD EPYC 9V74 (Zen 4), Aug 2026 | 129.31 s | 76.10 s | 73.12 s | 1.70x |
| AMD EPYC 9V74 (Zen 4), 6 Nov 2026 | 129.90 s | 68.33 s | - | 1.90x |
| AMD EPYC 7763 (Zen 3, AVX2 only), 6 Nov 2026 | 165.67 s | 86.30 s | - | 1.92x |

The ratio is a property of the host as much as of the code (bwa-mem2 takes the same time on both;
we do not), which is why both rows are here rather than an average that would describe neither. What
does hold across both: the AVX-512 rescue kernel is worth about 4-5% end to end over AVX2 (92.51 s
against 97.14 on the Intel part, 76.29 against 79.35 on the AMD one), and the 512-bit kernels are
1.20x the AVX2 ones on the kernel A/B. Directional and narrow: one chromosome of simulated reads on
cloud runners, not the headline ratio.

### Against fg-labs/bwa-mem3

[fg-labs/bwa-mem3](https://github.com/fg-labs/bwa-mem3) 0.18.0 run with `--compat=bwa-mem2`, its
mode that reproduces bwa-mem2. Every row below produces the same SAM bytes from both tools, and
the same bytes as bwa-mem2 on GIAB (md5 checked on each run).

Apple M4 Max, 17 Nov 2026, bwa-mem4 at the bwa-mem3 0.18 catch-up (plain `cargo build --release`,
not PGO) and bwa-mem3 0.18.0 (built from its tag with `make arm64`), `-t8 -K 100000000`, the two
tools interleaved, best of two:

| reads | bwa-mem4 | bwa-mem3 0.18.0 | speedup | CPU cycles, mem4 / mem3 | peak RSS, mem4 / mem3 |
|---|---|---|---|---|---|
| GIAB HG002, 2M pairs PE | 12.85 s | 19.74 s | **1.54x** | 401 / 612 G | 9.4 / 13.3 GB |
| GIAB HG002, 2M reads SE | 4.33 s | 6.05 s | **1.40x** | 124 / 176 G | 8.8 / 12.6 GB |

The chr21 simulated row was measured against 0.17.0 only (15 Nov): 4.90 s against 8.10 s, 1.65x.
Against 0.16.0 (14 Nov) the GIAB runs gave 1.50x and 1.37x, against 0.17.0 (15 Nov) 1.46x and
1.29x; the fork's own measurement puts 0.18.0 at 1.00x of 0.17.0, so the change is host noise
and this tree's #718 port, not a slower fork.

On other CPUs (`head-to-head` workflow, 15 Nov 2026, 4-vCPU GitHub runners, chr21, 2M pairs,
4.5.0's code, bwa-mem3 0.17.0 and bwa-mem2 2.3 from bioconda, the same records from all three;
bwa-mem4 built for `x86-64-v3` on x86 and plain `--release` on arm64; best of three interleaved
reps, and of two runs per CPU except Zen 5):

| CPU | reads | bwa-mem4 | bwa-mem3 0.17.0 | bwa-mem2 2.3 | vs bwa-mem3 | vs bwa-mem2 |
|---|---|---|---|---|---|---|
| AMD EPYC 7763 (Zen 3, AVX2) | real (GIAB) | **42.5 s** | 48.9 s | 230.7 s | 1.15x | 5.4x |
| | simulated | **48.8 s** | 73.2 s | 322.4 s | 1.50x | 6.6x |
| AMD EPYC 9V74 (Zen 4, AVX-512) | real (GIAB) | **35.5 s** | 40.9 s | 217.5 s | 1.15x | 6.1x |
| | simulated | **39.2 s** | 52.9 s | 254.2 s | 1.35x | 6.5x |
| AMD EPYC 9V45 (Zen 5, AVX-512) | real (GIAB) | **25.8 s** | 27.3 s | 164.8 s | 1.06x | 6.4x |
| | simulated | **28.7 s** | 36.1 s | 175.7 s | 1.26x | 6.1x |
| Arm Neoverse N2 (SVE2) | real (GIAB) | **25.9 s** | 28.7 s | 223.7 s | 1.11x | 8.6x |
| | simulated | **33.6 s** | 53.8 s | 306.4 s | 1.60x | 9.1x |

A build for the plain x86-64 baseline (no `target-cpu`) is about 12% slower than `x86-64-v3`: at
parity with the fork on real reads on Zen 3 and Zen 4, 8% behind it on Zen 5. A CPU-by-CPU sample count on EPYC 7763, 9V74, Xeon 6975P-C and Neoverse N2
put bwa-mem4 13-19% under the fork's CPU time; seeding (SMEM) is the one stage still behind the fork
on x86 and N2, at parity on Apple Silicon.

This section said the opposite on 6 Nov: the fork was then 1.8-2.25x ahead on x86. The gap was
closed by mate rescue (an exact k-mer window filter, banded kernels sized to the best ungapped run,
the suboptimal score computed only where SAM output reads it), extension (deduplicated and tightly
banded jobs, a proof that skips the global CIGAR DP when the diagonal must win) and memory (80-byte
alignment regions, reads kept 2-bit packed). The measurement log is `ROADMAP.md`.


What the AVX-512 kernels contributed to the August lead over fork 0.10.0 was measured directly, by timing the same binary
with the kernels forced down to AVX2 in the same interleaved loop, and the answer **depends on the
host, by an order of magnitude**:

| host | real reads, 512-bit | forced AVX2 | tier is worth | vs the fork 0.10.0, with / without |
|---|---|---|---|---|
| AMD EPYC 9V74 (Zen 4) | 87.62 s | 88.23 s | 0.7% | 1.120x / 1.113x |
| Intel Xeon 6973P-C (Granite Rapids) | 78.16 s | 83.47 s | 6.8% | 1.135x / 1.063x |

On the AMD part the 512-bit kernels are nearly free to give up, on the Intel one they carry about
half the lead over the fork (6.3 of its 13.5 points). Zen 4 executes a 512-bit operation as two
256-bit halves, so what our kernels buy there is mostly encoding density, while Granite Rapids has
the full-width datapath the kernels were written for; that is the explanation, and the two rows are
the measurement. On simulated reads the tier pays on both (5.6% and 10.1%) and closes none of the
fork's lead there. The first of these rows was published on its own for a day, as if "the lead is
not the kernels" were a property of the code. It is not; it is a property of the silicon, and one
draw could not tell the difference.

The AVX-512 kernels are verified rather than merely compiled: Intel SDE runs their byte-identity
tests on every pull request that touches the kernel crate, on an emulated Skylake-X (the ISA floor)
and Sapphire Rapids, and the full 58-case parity gate has been run on a host that has `avx512bw`
with the 512-bit dispatch forced (64 cases, 0 failures). Byte-identity to bwa-mem2 holds on every
architecture regardless.

On Apple Silicon the worker pool uses every core you ask for, Efficiency cores included. Capping it
at the Performance cores looked free on a small simulated benchmark and was the default for a while,
until the real workload said otherwise. Measured on an M4 Max (12 P + 4 E), 1M real GIAB pairs,
gzipped, `-t16`, three alternating repetitions: 23.30 s uncapped against 25.65 s capped, 9.2% faster
in all three, for more CPU, because a slow core doing some of the work beats an idle one.
`BWA4_PCORE_CAP=1` restores the cap. It applies to the pool only: `-t` still sets the default `-K`,
so the output is unchanged, verified byte-identical to the oracle with and without it.

### Trading a batch of memory for a little wall clock

The pipeline can keep TWO batches in flight: batch N's thin, low-occupancy tail (dedup, encode)
runs against batch N+1's extension. It costs one more resident batch and buys at most ~1% of wall,
within noise on GIAB at `-t8` and `-t12` (M4 Max), while peak RSS grows by 0.8 GB on chr21 and
1.4 to 2.3 GB on GRCh38, enough at `-t12` to exceed fg-labs/bwa-mem3. So it is **off by default**;
`BWA4_BATCH_OVERLAP=1` turns it on. Output is unaffected either way: batch order comes from joining
a batch before sending its bytes, never from how many are in flight, and no batch's result depends
on another's.
Lowering `-K` is NOT the same lever, since it moves batch boundaries and with them the per-batch
insert-size model, which does change the SAM.

## Why byte-identity is the hard part

Reproducing an aligner's *results* is not especially difficult. Reproducing its *bytes* means
reproducing its accidents too. Examples that cost real debugging time here, all now in the code
with an explanation next to them:

- bwa truncates a read-pair id to `int`, so at pair 2^23 a shift overflows into the sign bit and
  sign-extends. Reproducing that overflow is required; "fixing" it diverges on 3% of records.
- Two scoring thresholds are `float` literals compared against a `double`. The real thresholds are
  therefore 0.05000000074505806 and 0.89999997615814209, not 0.05 and 0.9.
- The chain filter's `break` skips its loop header's increment, so the chain that trips the cap is
  demoted. Off by one there changes which alignment survives.
- Several sorts are unstable, and the tie order is observable in the output.

## A caveat on the word "identical"

bwa-mem2 does not agree with itself across platforms under a non-default match score. Measured on
8000 simulated reads at `-A 2`, upstream's x86_64 binary against the arm64 build (Homebrew, SSE
translated through sse2neon), with our output matching the arm64 one exactly:

| | records |
|---|---|
| Identical | 7795 / 8000 |
| Differ in `XS` only | 194 |
| Differ in `POS`/`CIGAR`/`AS` | 11 |

On those 11, **our score is never lower** than the x86 build's: strictly higher on 5, equal on 6.
The x86 build soft-clips where we align through. And sweeping `-A` over one read shows the x86
build breaking a scaling law the algorithm mandates:

| `-A` | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| linear expectation | 49 | **98** | 147 | 196 | 245 | 294 |
| bwa-mem2 x86_64 | 49 | **86** | 147 | 196 | 245 | 294 |
| bwa-mem2 arm64, and bwa-mem4 | 49 | **98** | 147 | 196 | 245 | 294 |

`update_a` multiplies every scoring parameter by `A`, so the DP surface at `-A k` is an exact
scaled copy of the one at `-A 1` and every score must scale by exactly `k`. A different suboptimal
candidate would deviate at every `A`; a lone deviation at `A = 2` is a kernel artifact. The
mechanism is at `bwamem.cpp:2302`, where the 8-bit versus 16-bit SIMD kernel is chosen on
`h0 + min(len1, len2) * opt->a`, a threshold that moves with `-A`.

**At default scoring the two builds agree exactly**, so the 30x results above are unaffected.
Parity here is stated against the arm64 build, which is the side that stays consistent.

## The one path that is deliberately not byte-identical: long reads

`-x pacbio`, `-x pbref` and `-x ont2d` do **not** reproduce bwa-mem2. They are mapped by
[rammap](https://github.com/jwanglab/rammap) instead, a pure-Rust minimap2-equivalent, and produce
its output.

The reason is bwa-mem2's own: it prints `WARNING: bwa-mem2 doesn't work well with long reads or
contigs; please use minimap2 instead.` before running any of them (`fastmap.cpp:820`). The presets
only retune a short-read seed-and-extend design (cheaper gaps, a longer re-seed, no clip penalty)
and cannot turn it into a long-read mapper. Reproducing that output byte for byte, which this port
did until 4.2.x, faithfully reproduces a result its own author tells you not to use.

The substitution is never silent:

- a banner on stderr names the mapper that ran and the preset it was given;
- the `@PG` line records `rammap` and its version, not `bwa-mem4`, so the file says who made it;
- `-x intractg` is **not** routed. It is intra-species contig alignment, not long reads, and stays
  on the bwa-identical path, checked against the oracle by `scripts/opt_parity.sh` like every other
  option.

rammap needs a minimizer index, which bwa's FM-index cannot supply, so one is built from the
reference FASTA and cached beside it as `<prefix>.rammap.<preset>.mmi`. Build it up front with
`bwa-mem4 index --mmi all <ref.fa>` to keep it off the first run. The five bwa index files are
untouched either way and stay byte-identical to `bwa-mem2 index`.

The gate for this path is `scripts/longread_parity.sh`, the only test here whose oracle is not
bwa-mem2: it maps the same reads with the `rammap` binary and requires identical records, for all
three presets, plus `-t1 == -t8` and a check that `-x intractg` still comes out of bwa's code.

## Verification

Three gates, in increasing order of what they can prove:

```sh
bash scripts/check.sh          # fmt, clippy, unit tests
```

```sh
# Random COMBINATIONS of options against the oracle. Not a gate -- a green run proves little,
# because the reads are simulated -- but it is what found `-5` doing nothing, `-M` being ignored on
# the paired-end emitter, and the supplementary MAPQ cap running under `-q`. Each of those needed a
# second option to become visible, so the per-option sweep below could not see them.
python3 scripts/opt_fuzz.py --n 400 --reads work/r1.fq,work/r2.fq
```

```sh
# The same idea for the INPUTS, which every other test here holds fixed: the same reads spelled as
# wrapped / CRLF / FASTA / gzip, seventeen reference shapes (index bytes compared too), ten
# paired-end geometries, and malformed input that must never panic. It found the wrapped-FASTQ
# refusal, the abort on small references, the lost proper-pair bit on a fixed-insert library, and a
# CLI that rejected a repeated option bwa accepts.
python3 scripts/shape_fuzz.py
```

```sh
# Byte-for-byte SAM comparison against bwa-mem2 across 58 option combinations.
python3 scripts/make_test_reads.py testdata/tiny/tiny.fa /tmp/ci --n 8000
IDX=testdata/tiny/tiny.fa R1=/tmp/ci_1.fq R2=/tmp/ci_2.fq \
  bash scripts/opt_parity.sh ./target/release/bwa-mem4
```

```sh
bash scripts/alt_parity.sh     # ALT contigs: real GRCh38 analysis set + the real bwakit .alt
bash scripts/alt_project_diff.sh   # --alt-project against bwa-mem3 0.18 on the fork's ALT fixtures
bash scripts/giab_publication.sh   # the real thing: index + full 30x SE/PE, both tools, ~8 h
```

```sh
bash scripts/upstream_repros.sh   # open bwa-mem2 crash issues, run against both aligners
```

The first two run in CI on every push. The rest are manual: the ALT fixture is 3.2 GB and its
index build peaks near 80 GB of RAM, and the 30x WGS takes hours.

**A passing gate proves nothing until you have watched it fail on a bug you know is there.** Every
byte-identity bug found in this project so far has lived exactly where the gate was not looking:
past 2^23 read pairs, under an untested option, or with non-default scoring. The option harness is
verified to go red on a pre-fix binary before being trusted.

Note that `cargo test` does **not** relink `target/release/bwa-mem4`, so always
`cargo build --release` before any differential run, or you will silently measure the old binary.

## Layout

A Cargo workspace, one crate per pipeline stage. The binary is `bwa-mem4` (`index`, `mem`).

| Crate | Responsibility |
|---|---|
| `bwa-core` | Types, constants, alignment options, scoring matrix |
| `bwa-io` | FASTA/FASTQ input, hand-formatted SAM output |
| `bwa-index` | FM-index construction and loading |
| `bwa-seed` | SMEM seeding |
| `bwa-chain` | Seed chaining, plus a hand port of klib's kbtree and unstable sort |
| `bwa-extend` | Scalar reference Smith-Waterman, and the `SwBackend` acceptance harness |
| `bwa-neon` | Vectorised SW kernels: NEON on aarch64, AVX2 on x86_64 |
| `bwa-mem` | Extension, dedup, primary marking, MAPQ, CIGAR, tags, paired-end |
| `bwa-cli` | The `bwa-mem4` binary |
| `bwa-diff` | Field-level SAM concordance (`sam-diff`) |

[ARCHITECTURE.md](ARCHITECTURE.md) is the guide for someone who knows neither this code nor
bioinformatics: one read's journey from FASTQ to SAM line, a glossary of every abbreviation, and
the rules for changing this code without breaking parity.

## Methylation mode (`--meth`)

Since 4.5.0, `bwa-mem4 index --meth` and `bwa-mem4 mem --meth[=emseq|taps|5base]` align
directional bisulfite, EM-seq, TAPS and Illumina 5-base reads with the methylation mode of
fg-labs/bwa-mem3, ported to Rust, options spelled as in bwa-mem3. `--pbat` (or `--meth=pbat`)
adds PBAT libraries, which bwa-mem3 does not have. Its SAM output is byte-identical to bwa-mem3
0.18 on the test sets, `--md` and `--tie-break name` included, and `index --meth --meth-only`
writes the fork's seven files; as in 0.17, bare `--meth` scores EM-seq as `genomic`, and
`--meth-scoring collapsed` gives 4.5.0's output (bwa-mem3 0.16's). Against 0.16 it ran at
0.53-0.66 of bwa-mem3's CPU cycles on Apple M4 (150 and 250 bp, `-t1`) and 0.67-0.89 of its wall
time on x86. Without `--meth` nothing changes.
Details, options and validation: [docs/meth-mode.md](docs/meth-mode.md).

## ALT projection (`--alt-project`)

`mem --alt-project keep-alt|primary [--alt-project-exclude-bed FILE]` ports ALT projection from
fg-labs/bwa-mem3 0.18 (#775, #802). Alignments to ALT contigs are lifted onto the primary assembly
through `<idxbase>.alt` before pairing and MAPQ. An accepted lift is realigned to the primary
reference, keeps the ALT score in `AS:i`, and names its ALT in `XL:Z`.

In addition to the sidecar geometry checks (clips, ends in ALT insertions, less than half aligned,
or indels wider than `-w`, 1022, or the realignment band), MEM4 requires a positive score from
realignment to the destination's fixed endpoints under the configured scoring penalties. A rejected
hit remains an ALT candidate in `keep-alt`. `primary` drops unprojected ALT hits and omits ALT
`@SQ` entries. A read left with no alignment can carry `OA:Z`. A positive score does not establish
that the destination is the correct copy of a repeat, and stricter penalties can reject a genuine
divergent lift.

If a lift replaces an exact native primary alignment, MEM4 can bound its MAPQ using native
confidence at the same strand, read span, reference interval and rendered position and CIGAR. Native paired
confidence applies when both independently selected proper-pair alignments match, including mate
rescue when enabled. Otherwise an unshadowed native hit can supply the single-end bound.
Supplementary `SA:Z` entries use the emitted MAPQ.

`--alt-project-exclude-bed` (plain or gzipped BED) skips each `.alt` line whose primary footprint
overlaps an interval. Projection is refused with `-j` and `--meth`. Before the destination score
check and the MAPQ bound, `scripts/alt_project_diff.sh` reported parity on the bwa-mem3 0.18 ALT
fixtures. Rejected destinations and capped MAPQ can now differ from bwa-mem3. Both rules apply
only with `--alt-project`.

## GPU

There is none, deliberately. A Metal backend existed and was removed: on a whole genome the
Smith-Waterman kernel is about **4%** of runtime, while seeding is about 78%. Amdahl caps any
SW-offload backend at a few percent, and each one adds a byte-identity surface that must be proven
against the scalar reference. The Metal shader had shipped a real bug (it opened gaps from `H`
instead of `M`) precisely because that proof was too weak. It is in the git history if the profile
ever changes.

## Output formats

`-o` picks the format from the suffix: plain SAM, `.gz`/`.bgz` for BGZF-compressed SAM (compressed
in parallel on `-t` threads), `.bam`, or `.cram` (which also needs `--reference`). Omitting `-o`
writes SAM to stdout, which is all bwa-mem2 itself can do.

BAM and CRAM are produced by TRANSCODING the SAM text through htslib, not by a second formatter.
That is deliberate: byte-identity is defined on the SAM bytes, so the binary formats have to be a
lossless re-encoding of exactly those bytes. On 100,000 records the BAM decodes back to records
byte-identical to the SAM path. CRAM does not, and cannot: htslib discards `NM`/`MD` and
regenerates them from the reference, which reorders the optional tags. With the tags sorted the
records are identical, and `samtools view -C -T` on our own BAM produces the same order.

| | bytes | ratio |
|---|---|---|
| SAM | 44,957,730 | 1x |
| BAM | 8,203,307 | 5.5x |
| CRAM | 1,187,099 | 37.9x |

## Input formats

FASTQ input is plain or gzipped, and the format is sniffed from the file's magic bytes rather than
its extension, so a gzipped file named `.fq` works.

Building with `--features multi-format` also accepts **bzip2, xz and zstd** FASTQ input. It is off by
default because it costs about 11 seconds of build time and 3.5% of binary size to compile three
vendored C libraries, and adds them to the supply chain, for formats `bwa-mem2` does not read. It is
not off because of a toolchain requirement: this binary already needs a C compiler for htslib and for
libsais. The gzip path does not change when the feature is on: gzip is recognised first and keeps its
pure-Rust `zlib-rs` inflate.

`bwa-mem2` reads neither of the three, so this is an extension rather than a parity feature. The
output does not depend on it: the same reads, gzipped or zstd-compressed, produce the same SAM
(asserted by `every_compression_yields_the_same_records`, and checked end to end on a chromosome-scale
run).

## Installing

From [Bioconda](https://anaconda.org/bioconda/bwa-mem4), for Linux and macOS, x86_64 and arm64:

```sh
conda install -c conda-forge -c bioconda bwa-mem4
```

Prebuilt binaries for Linux and macOS, x86_64 and arm64, are attached to each
[release](https://github.com/IPNP-BIPN/bwa-mem4/releases), with a `SHA256SUMS` file:

```sh
tar xzf bwa-mem4-v4.5.0-linux-x86_64.tar.gz
./bwa-mem4-v4.5.0-linux-x86_64/bwa-mem4 --version
```

Every published binary is required to rebuild the committed `testdata/tiny` index byte-identically
on its own platform before the release is allowed to appear, so the artifact itself is checked and
not merely the source it was built from.

## Building

```sh
cargo build --release
```

Rust 1.96. macOS and Linux, on both x86_64 and aarch64. No system packages are needed: htslib is
vendored and built from source by `hts-sys`.

Read [CONTRIBUTING.md](CONTRIBUTING.md) before contributing: issues and reproducible differences from
bwa-mem2 help most, and outside contributors open an issue before a pull request. Pull requests go
to the `dev` branch.

## Upstream bugs

bwa-mem2's behaviour is reproduced byte for byte, and that includes its bugs. Several open upstream
issues are therefore **deliberately not fixed here**, because fixing them would break the
acceptance criterion: [#293](https://github.com/bwa-mem2/bwa-mem2/issues/293) (`-R` can produce a
technically invalid BAM), [#278](https://github.com/bwa-mem2/bwa-mem2/issues/278) (`MQ` tags absent
where bwa emits them), [#260](https://github.com/bwa-mem2/bwa-mem2/issues/260) (MAPQ of
supplementary alignments).

Crashes are the exception: a run that aborts produces no output, so there is nothing to be
identical to. `scripts/upstream_repros.sh` runs three of them against both aligners.
[#269](https://github.com/bwa-mem2/bwa-mem2/issues/269) reproduces exactly, on the 345 read pairs
attached to that issue: bwa-mem2 2.3 dies with `assert failed for seqPair size` and emits nothing,
while we align all 345 pairs.

[#297](https://github.com/bwa-mem2/bwa-mem2/issues/297), the x86-vs-arm64 disagreement described
above, was filed from this project.

## Credits

This project is a from-scratch Rust implementation, written against bwa-mem2 as its oracle rather
than forked from any existing codebase. It nonetheless owes work to others, and this section says
who.

**[bwa-mem2](https://github.com/bwa-mem2/bwa-mem2)**, by Vasimuddin Md and Sanchit Misra (Intel
Corporation) and Heng Li, is the reference this project reimplements and the standard its output is
checked against. Every acceptance gate here is a comparison to its bytes. Substantial parts of this
code are a line-by-line reimplementation of theirs.

**[bwa-mem3](https://github.com/fg-labs/bwa-mem3)**, by [Nils Homer](https://github.com/nh13)
(Fulcrum Genomics), is the source of several optimisations implemented here. They were published in
[bwa-mem2#288](https://github.com/bwa-mem2/bwa-mem2/pull/288) and in that fork, and reimplemented in
Rust rather than copied: native NEON `kswv`, the `vbslq` blendv in `bandedSWA`, Apple Silicon
P-core/E-core and cache-line tuning, and the PGO build. Per-optimisation provenance, including which
of his measured results did and did not transfer here, is recorded in
[DEPENDENCIES.md](DEPENDENCIES.md). bwa-mem3 is an independently maintained C++ project and remains
the place to go for that lineage.

Work reimplemented from the published literature (LISA/BWA-MEME, minibwa, and others), and the
measurements showing which of those techniques paid off here and which measured at zero, is written
up in [docs/perf-levers.md](docs/perf-levers.md).

What the vector kernels can still reach, and the sixteen ideas an adversarial review has already
killed with the reason for each, is in
[docs/kernel-ceiling-and-dead-ends.md](docs/kernel-ceiling-and-dead-ends.md). Read the second half
before proposing a kernel change: several of those levers were proposed twice by different people in
the same session, and the file says what would have to be new for one to be worth a third look.

Whether a GPU could help without giving up byte-identity, how much (2.45x, and an integrated GPU
already reaches it), and what would have to be built first, is in
[docs/gpu-plan.md](docs/gpu-plan.md). None of it is on this branch: the Metal backend is parked on
branch `gpu`.

A read of fg-labs/bwa-mem3's source, asking why it is faster than us on x86_64 while we are at
parity on Apple Silicon, is in [docs/fork-teardown.md](docs/fork-teardown.md). The short answer is
its build: their whole non-kernel codebase is compiled at AVX2 and ours at the x86-64 baseline.

What is left to try, and what the 2026 literature does and does not offer under byte-identity, is in
[docs/whats-left-2026.md](docs/whats-left-2026.md).

## Licence

MIT, in [LICENSE](LICENSE). This is a derivative work of
[bwa-mem2](https://github.com/bwa-mem2/bwa-mem2) (Copyright 2019 Intel Corporation, Heng Li), which
is also MIT licensed; its copyright notice is retained in full in that file. The notice of
[bwa-mem3](https://github.com/fg-labs/bwa-mem3) (Copyright 2026 Fulcrum Genomics LLC), also MIT, is
retained there too, for the optimisations described under Credits above.
