//! FMD index construction, byte-identical to `bwa-mem2 index`.
//!
//! Mirrors `bns_fasta2bntseq` (`.pac`/`.ann`/`.amb`) and `FMI_search::build_index`
//! (`.0123`/`.bwt.2bit.64`) from `reference/bwa-mem2/src`. See `docs`/the plan for the exact
//! byte layout. The suffix array is built with our own SA-IS (`crate::sais`).
//!
//! # Vocabulary used throughout this crate
//!
//! * `L` (`l_pac` in the C): the number of bases in the FORWARD reference, i.e. every contig of
//!   the FASTA concatenated head to tail with no separator. Contig `i` occupies
//!   `[anns[i].offset, anns[i].offset + anns[i].len)`; contig boundaries exist only in `.ann`, the
//!   sequence itself has no delimiter. That is exactly why `bns_fetch_seq` has to clamp an
//!   extension window to the seed's OWN contig: nothing in the packed bases stops a read at a
//!   contig edge from extending straight into the next contig.
//! * "2L space": the aligner works on `forward ++ reverse_complement(forward)`, length `2L`.
//!   Position `p >= L` denotes the reverse strand and maps back to forward coordinate
//!   `2L - 1 - p` (`bns_depos`). A hit found on the reverse half is the same hit as on the
//!   forward half, read the other way, so a single forward search finds both strands.
//! * `N = 2L + 1`: the BWT/suffix-array length. The `+1` is the sentinel, the empty suffix, which
//!   SA-IS places first (`sa[0] = 2L`, mirroring the C's `suffix_array[0] = pac_len` at
//!   `FMI_search.cpp:365`). `ref_seq_len` on disk is this `N`, not `2L`.
//! * "base codes": A=0, C=1, G=2, T=3, and 4 for anything else (`nst_nt4_table`, `bntseq.cpp:40`).
//!   Code 4 never survives into `.pac`/`.0123`: ambiguous bases are replaced by a random base
//!   (see `SEED` below). Code 4 is reused as the BWT sentinel symbol and 6 (`DUMMY_CHAR`,
//!   `FMI_search.h:44`) as the tail padding value.
//!
//! # The five files this module writes
//!
//! | file | written by | contents |
//! |---|---|---|
//! | `.pac` | [`write_pac`] | forward reference only, 2 bits/base, `L/4 + 2` bytes |
//! | `.ann` | [`write_ann`] | text: contig names, offsets, lengths |
//! | `.amb` | [`write_amb`] | text: ambiguous-base (N) runs |
//! | `.0123` | [`build_index`] | `forward ++ revcomp`, ONE byte per base, `2L` bytes |
//! | `.bwt.2bit.64` | [`write_fm_index`] | the FM index: counts, occ checkpoints, sampled SA |
//!
//! # Reading order for this file
//!
//! 1. [`build_index`]: the five-step pipeline, top to bottom. Each step's output feeds the next.
//! 2. [`write_pac`], [`write_ann`], [`write_amb`]: the three simple formats.
//! 3. [`write_fm_index`]: the one complex format, and the only place bit layouts matter.
//!
//! Every rule here exists because the index must be byte-identical to the C's. Where a comment
//! says a value is "load-bearing", changing it produces a file that still loads and still aligns
//! reads, just not the same reads.
//!
//! `.pac` is packed 4x but `.0123` is not: `.pac` is the archival copy that `bns_get_seq` unpacks
//! for the SAM MD/CIGAR path, while `.0123` is read on the hot alignment path where a shift-and-
//! mask per base would cost more than the extra 4.6 GB of address space (it is memory-mapped, see
//! `fmindex::FmIndex::load`).

//! # Rust mechanics used in this file
//!
//! Index construction is the one place in the tree that is both memory-bound and embarrassingly
//! parallel, so this file is mostly about two things: rayon, and getting rid of large allocations
//! the moment they stop being needed.
//!
//! **Parallelism.** Every parallel loop here is a rayon iterator, and each one is race-free by
//! CONSTRUCTION rather than by locking:
//!
//! * `par_iter_mut()` hands each thread an exclusive borrow of distinct elements. Two threads cannot
//!   receive the same slot, so `*dst = ...` needs no synchronisation.
//! * `split_at_mut(L)` (used to fill the reverse-complement half of `bref` while reading the forward
//!   half) splits one exclusive borrow into two non-overlapping ones. This is what makes "read from
//!   the front, write to the back, in parallel" expressible at all; without it the borrow checker
//!   would reject the aliasing and the code would need a second buffer.
//! * `.zip(other.par_iter())` walks two arrays in lockstep in parallel, pairing element `i` with
//!   element `i`. Output order is fixed by INDEX, never by which thread finishes first, which is the
//!   property byte-identity depends on.
//! * `into_par_iter()` consumes a collection in parallel rather than borrowing it.
//!
//! None of this uses `unsafe`, and none of it uses a mutex. That is the point: the safety argument
//! is "the splits are disjoint", and rayon's API is what makes the compiler check it.
//!
//! **Memory.** `drop(forward)` appears in the middle of a function, which is unusual enough to
//! explain. A value normally lives until the end of its scope; `drop` frees it early, on purpose,
//! because the next step allocates the suffix array and holding both at once would add about 3 GB of
//! peak RSS on a human reference. Peak, not total, is the number that decides whether the indexer
//! runs on a given machine.
//!
//! | Construct | What it means |
//! |-----------|---------------|
//! | `OpenOptions::new().create_new(true)` | atomically creates an output only when no directory entry already has that name. This prevents a path that appeared after the prefix preflight from being truncated. |
//! | `OsString` | a filename as the operating system represents it, which is not guaranteed to be valid UTF-8. Used to append extensions to the index prefix without assuming the user's path is text. |
//! | `write!` / `writeln!` to a `BufWriter` | formatted output whose exact spacing has to match the C's `printf`. The macros are the formatting layer; the byte-identity traps they hide are documented at each call site. |
//! | `&[u8]` parameters everywhere | the big arrays are passed as borrowed slices, so no stage copies the genome to hand it to the next one. |

use std::ffi::OsString;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use bwa_core::{dna, Error, Result};
use rayon::prelude::*;

use crate::rand48::Rand48;
// Only the ARRAY backend of `build_bwt_and_samples` materializes a suffix array, so both importers
// below are dead under `capsa`, which streams instead.
#[cfg(all(
    not(feature = "libsais"),
    not(feature = "libsais-c"),
    not(feature = "capsa")
))]
use crate::sais::suffix_array_inplace;

/// `suffix_array_inplace` equivalent backed by libsais-rs (a pure-Rust translation of libsais),
/// enabled by `--features libsais`. libsais writes the `2L`-length suffix array of `bref`; we prepend
/// the empty (sentinel) suffix at row 0 so the layout matches [`suffix_array_inplace`] exactly:
/// length `2L+1`, `sa[0] == 2L`, `sa[1..]` the suffix array of `bref`. A suffix array is unique, so
/// this is byte-identical to the SA-IS path; it is only faster to build. `fs = 0` (no extra scratch),
/// `freq = None` (we do not need the symbol histogram; `count[]` is computed separately below).
/// Suffix array via Ilya Grebnov's C libsais, the default backend.
///
/// Same array as every other backend here, because a suffix array is UNIQUE: a different
/// construction either produces the same permutation or is wrong. The `index_diff` gate checks
/// that, not this comment.
///
/// Why the C rather than the pure-Rust translation, which was the default until now: it is faster
/// at every thread count, including one. On the 2L text, arrays identical in every case:
///
/// | text | Rust translation | C, 1 thread | C, 4 | C, 8 | C, 16 |
/// |------|------------------|-------------|------|------|-------|
/// | chr21, 93 M bases | 3.27 s | 1.95 s | 1.05 s | **0.85 s** | 1.22 s |
/// | chr1, 498 M bases | 20.15 s | 12.21 s | 5.85 s | **4.63 s** | 7.27 s |
///
/// The C source is vendored by the `libsais` crate, so this adds a C COMPILER to the build and no
/// system package. The CLI already needs one for `rust-htslib`, so for the shipped binary it costs
/// nothing new; `--features libsais` still selects the translation for a build with no C at all.
///
/// With `--features libsais-c-omp` the same call runs OpenMP-parallel, which is where the 4.3x is.
/// The thread cap is measured rather than guessed: past eight, libsais's own parallel sections lose
/// to their coordination (16 threads is slower than 4 on both texts above). `BWA4_SA_THREADS`
/// overrides it for a machine whose knee sits elsewhere.
///
/// # Parameters
/// * `bref`: the 2L-space reference, one byte per base, codes `0..=3`.
///
/// # Returns
/// `2L + 1` entries: `sa[0] = 2L` (the sentinel suffix) then the suffix array of `bref`, the layout
/// every backend here returns.
#[cfg(all(feature = "libsais-c", not(feature = "capsa")))]
fn suffix_array_libsais(bref: &[u8]) -> Vec<i64> {
    let n = bref.len();
    let mut sa = vec![0i64; n + 1];
    // Built straight into `sa[1..]`: an owned buffer is a SECOND 8n-byte array copied into this one,
    // and that copy made the index build peak at 105 GB on GRCh38 against bwa-mem2's 79 GB.
    let build = libsais::SuffixArrayConstruction::for_text(bref).in_borrowed_buffer(&mut sa[1..]);
    // The builder is typed by its threading choice, so the serial and parallel arms each finish the
    // chain themselves rather than sharing a half-built value.
    #[cfg(not(feature = "libsais-c-omp"))]
    build
        .single_threaded()
        .run()
        .expect("libsais suffix-array construction");
    #[cfg(feature = "libsais-c-omp")]
    build
        .multi_threaded(libsais::ThreadCount::fixed(sa_threads() as u16))
        .run()
        .expect("libsais suffix-array construction");
    sa[0] = n as i64;
    sa
}

#[cfg(all(
    feature = "libsais",
    not(feature = "libsais-c"),
    not(feature = "capsa")
))]
fn suffix_array_libsais(bref: &[u8]) -> Vec<i64> {
    let n = bref.len();
    let mut sa = vec![0i64; n + 1];
    #[cfg(not(feature = "libsais-omp"))]
    let ret = libsais_rs::libsais64::libsais64(bref, &mut sa[1..], 0, None);
    // `--features libsais-omp`: the same translation, on several threads, with NO C toolchain. That
    // combination is the point. The C backend already threads (`libsais-c-omp`), but it needs a C
    // compiler and libomp, which is exactly what the pure-Rust backend exists to avoid; before this
    // the escape hatch for a C-free build was also the single-threaded one.
    //
    // The route is a CONTEXT, not a threads argument. libsais-rs also exposes
    // `libsais64_upstream_c_omp`, which takes a thread count directly and is the obvious-looking
    // choice, but it sits behind the crate's `upstream-c` feature: that pulls in `cc` and compiles
    // the upstream C, which is the one thing this backend exists to avoid. `create_ctx_main` is the
    // pure-Rust entry: it allocates per-thread state, and `libsais64_main_ctx` fans out through
    // rayon on `ctx.threads`.
    //
    // It has been reachable since libsais-rs 0.2.2, the version already in Cargo.lock. The
    // milestone description says the parallelisation is "merged into libsais-rs 0.2.3"; crates.io
    // publishes no 0.2.3, so nothing here was waiting on a release that does not exist.
    //
    // `create_ctx_main` is `#[doc(hidden)] pub`: reachable, and not part of the crate's promised
    // surface. If a future version removes it, this arm fails to COMPILE rather than silently
    // dropping back to one thread, which is the failure mode worth having.
    //
    // AND IT IS NOT A PORTABLE WIN. On a 100 M-base text with threads = cores, three repetitions:
    // 1.17x on an Apple M4, and 0.69x on an Intel Xeon 8573C, where the threaded arm is 45% slower
    // than its own serial path. See the feature's comment in Cargo.toml for the table. This arm is
    // opt-in for that reason.
    #[cfg(feature = "libsais-omp")]
    let ret = {
        let threads = sa_threads();
        let mut ctx = libsais_rs::libsais64::create_ctx_main(threads as i64)
            .expect("libsais64 context allocation failed");
        let r = libsais_rs::libsais64::libsais64_ctx(&mut ctx, bref, &mut sa[1..], 0, None);
        libsais_rs::libsais64::free_ctx(ctx);
        r
    };
    assert_eq!(
        ret, 0,
        "libsais64 suffix-array construction failed (ret={ret})"
    );
    sa[0] = n as i64;
    sa
}

/// Threads for a parallel suffix-array build, for whichever backend is compiled in.
///
/// One function rather than one per backend, because the policy is the same and the two were
/// already at risk of drifting: `BWA4_SA_THREADS` if set, otherwise rayon's pool capped at eight.
/// The cap is measured, not guessed. Past eight, libsais's own parallel sections lose to their
/// coordination: on the 2L text of chr21 and of chr1, sixteen threads is slower than four.
#[cfg(any(feature = "libsais-c-omp", feature = "libsais-omp"))]
fn sa_threads() -> usize {
    std::env::var("BWA4_SA_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or_else(|| rayon::current_num_threads().min(8))
        .max(1)
}

/// bwa-mem2's fixed RNG seed for ambiguous-base randomization, also echoed as the `.ann` third
/// field. Hard-coded to 11 in `bns_fasta2bntseq` (`bntseq.cpp:311`: `bns->seed = 11; srand48(...)`).
/// It must be 11, and the generator must be glibc's exactly (see [`crate::rand48`]), or every N in
/// the reference gets a different random replacement base and `.pac`/`.0123`/the whole FM index
/// diverge byte-wise from the C's.
const SEED: u32 = 11;

/// Rows per occurrence-checkpoint block, the C's `CP_BLOCK_SIZE` (`FMI_search.h:49`). The record
/// is also 64 BYTES, so one block is one cache line: that is why the stride is 64 and not some
/// other power of two. Baked into the output filename (`.bwt.2bit.64`).
const CP_BLOCK_SIZE: usize = 64;

/// Suffix-array sampling stride, `2^SA_COMPX` with `SA_COMPX = 03` octal = 3 (`macro.h:65`). Only
/// every 8th entry is stored; the reader LF-walks back to the nearest sample.
const SA_SAMPLE_STRIDE: usize = 8;

/// BWT symbol for the sentinel row: the row whose suffix is the empty one, which has no preceding
/// character. Outside `0..4`, so it sets no bit in any of the four one-hot bitmaps, which is
/// exactly the condition `FmIndex::get_sa` uses to stop its LF-walk.
const SENTINEL_CODE: u8 = 4;

/// Padding symbol for BWT rows past the end of the last checkpoint block: the C's `DUMMY_CHAR`
/// (`FMI_search.h:44`). Like the sentinel it sets no bit anywhere, so padded rows are simply
/// absent from every base's bitmap.
#[cfg(not(feature = "capsa"))]
const DUMMY_CHAR: u8 = 6;

/// One FASTA record as read: `>name comment` plus the concatenated sequence lines (whitespace
/// stripped, case and IUPAC codes preserved, since `add1` needs the RAW byte to decide whether an
/// N-run continues).
struct FastaContig {
    /// The header's first whitespace-delimited token, with the `>` stripped: the contig name as it
    /// will appear in `.ann` and in the SAM `@SQ SN:` field. Never contains a space or a tab.
    name: String,
    /// Everything on the header line after the first space/tab, verbatim (may itself contain
    /// spaces, may be empty when the header was just `>name`). Empty is turned into the literal
    /// `(null)` when it is copied into [`AnnRec::anno`], never here. Bytes, since a comment can be in
    /// any encoding and the C never looks.
    comment: Vec<u8>,
    /// The contig's sequence lines concatenated with all ASCII whitespace removed, still as RAW
    /// FASTA bytes: mixed case and IUPAC ambiguity codes are preserved, NOT decoded to 0..4 yet.
    /// [`build_index`] needs the raw byte because an `.amb` hole continues only while the literal
    /// character repeats, so `N` and `R` must stay distinguishable.
    seq: Vec<u8>,
}

/// One `.ann` contig record, i.e. the C's `bntann1_t` minus the always-zero `gi`.
struct AnnRec {
    /// Contig name, copied from [`FastaContig::name`]. Written as the second field of the `.ann`
    /// name line and read back by `bns_restore_core` to populate the SAM `@SQ` records.
    name: String,
    /// The FASTA comment, or the literal string `(null)` when there was none. The C stores
    /// `strdup("(null)")` (`bntseq.cpp:261`) rather than an empty string, so the field is never
    /// empty and `bns_dump`'s `if (p->anno[0])` branch always takes the "print it" path. Emitting a
    /// bare empty string here would drop a space and break `.ann` byte-identity.
    anno: Vec<u8>,
    /// Start of this contig in forward (1L) coordinates, i.e. the sum of all previous contig
    /// lengths. Contig 0 starts at 0. Range `[0, l_pac)`. This is a reference POSITION, not a
    /// suffix-array row. Set once when the contig's bases have all been encoded; read back by
    /// `bns_pos2rid`'s binary search, which needs these to be strictly increasing.
    offset: i64,
    /// Contig length in bases. `i32` because the C's `bntann1_t.len` is `int32_t`, which caps a
    /// single contig at 2^31-1 bases (the whole reference is `i64`, only the per-contig field is
    /// 32-bit). Always `> 0` for a contig that had any sequence lines.
    len: i32,
    /// Number of ambiguous-base RUNS (not bases) inside this contig: the count of [`AmbRec`]s whose
    /// offset falls in this contig's span. Purely informational in `.ann`; the authoritative hole
    /// list is `.amb`.
    n_ambs: i32,
}

/// One `.amb` ambiguous-base run ("hole"), i.e. the C's `bntamb1_t`.
struct AmbRec {
    /// Start of the run in forward (1L) coordinates, absolute across the whole reference (NOT
    /// relative to the containing contig, and not a suffix-array row). Range `[0, l_pac)`.
    /// Holes are pushed in ascending offset order and never overlap.
    offset: i64,
    /// Run length in bases, `>= 1`. Grown in place by the `last.len += 1` branch while the same
    /// raw character keeps repeating.
    len: i32,
    /// The literal FASTA character that formed the run (`N`, but also `R`, `Y`, ... since anything
    /// outside ACGT is ambiguous). A run only continues while the raw character is IDENTICAL, so
    /// `NNRR` is two holes, not one.
    amb: char,
}

/// Build the five index files (`.pac`, `.ann`, `.amb`, `.0123`, `.bwt.2bit.64`) next to `fasta`.
///
/// `fasta` is the path to the plain-text reference; every output is `<fasta>.<ext>`, matching the
/// C's convention that the "prefix" passed to `bwa-mem2 index` is the FASTA path itself.
///
/// Peak memory is dominated by step 4/5: `bref` is `2L` bytes and the suffix array is `8 * (2L+1)`
/// bytes, so roughly 10 bytes per forward base (about 31 GB for hg38). The `drop`s below are load-
/// bearing for that, not cosmetic.
///
/// # Parameters
///
/// * `fasta`: path to an existing plain-text (NOT gzipped) FASTA, supplied by the CLI's `index`
///   subcommand. Used both as the input to read and as the PREFIX for all five outputs, which are
///   created beside it. Any existing component is refused and left unchanged. The caller must
///   have write permission on the containing directory. The file is read fully into memory, so it
///   must fit in RAM.
///
/// # Returns
///
/// `Ok(())` once all five files are written and flushed. `Err` if the FASTA cannot be read, if it
/// parsed to zero contigs, or if any output file cannot be created or written.
pub fn build_index(fasta: &Path) -> Result<()> {
    build_index_with_prefix(fasta, fasta)
}

/// Build the index from `fasta` but name the output files after `prefix`, for `index -p`.
///
/// bwa-mem2's `index -p prefix` does exactly this: the five side files become `<prefix>.pac`,
/// `<prefix>.ann` and so on, and `<prefix>` is then what `mem` is given. The default is `prefix ==
/// fasta`, which is why every path in this project doubles as both the FASTA and the index prefix.
///
/// The CONTENTS are unaffected: the `.ann` records contig names taken from the FASTA, never the
/// file's own path, so an index built with `-p` is byte-identical to one built without it.
///
/// # Parameters
///
/// - `fasta`: the reference to read.
/// - `prefix`: the path the five output files are named after. Its directory must exist and be
///   writable; nothing here creates it. Temporary `.b4lock` markers on the ordinary and `.meth`
///   prefixes serialize cooperating builders. Forced termination can leave those markers and
///   partial components for explicit inspection and cleanup.
pub fn build_index_with_prefix(fasta: &Path, prefix: &Path) -> Result<()> {
    build_index_parts(fasta, prefix, true, true)
}

/// [`build_index_with_prefix`] with the two big files optional, for `index --meth`
/// (fg-labs/bwa-mem3 0.18). `.pac`, `.ann` and `.amb` are always written, identical either way.
///
/// - `unpacked`: also write `.0123`. Only `bwa-mem2 index` byte-identity needs it; no loader
///   reads it, so the seed index (`<prefix>.meth.*`) skips it, as the fork does.
/// - `fm_index`: also build `.bwt.2bit.64`. Off for `--meth-only`'s original reference, which
///   `mem --meth` reads only through `.pac`/`.ann`/`.amb`.
pub fn build_index_parts(
    fasta: &Path,
    prefix: &Path,
    unpacked: bool,
    fm_index: bool,
) -> Result<()> {
    let mut reservation = IndexBuildReservation::acquire(prefix)?;
    reservation.build_requested(fasta, unpacked, fm_index, || Ok(()))?;
    reservation.finish()
}

fn build_index_parts_reserved(
    fasta: &Path,
    capsa_memoization: bool,
    prefix: &Path,
    unpacked: bool,
    fm_index: bool,
    before_write: impl FnOnce() -> std::io::Result<()>,
) -> Result<()> {
    // 1. Encode the forward reference to 2-bit codes, randomizing N via lrand48, and collect the
    //    contig annotations and ambiguous-base holes (as bwa-mem2's add1 does).
    //
    // ORDER IS LOAD-BEARING: the C draws one lrand48() per ambiguous base, in reference order, in
    // the same pass that records the holes (`bntseq.cpp:283-290`). Drawing them in a different
    // order, or drawing extras, shifts the whole random stream and changes every later N's
    // replacement base. That is why this loop is strictly sequential while steps 4/5 are not.
    // `rng` is the single glibc-compatible LCG stream for the WHOLE reference: it is created once
    // here and never reset per contig, so draw number k is the k-th ambiguous base in reference
    // order. `forward` accumulates base codes 0..=3, one byte per base, and its length at any
    // moment is the absolute forward (1L) position of the next base to be written. `anns` gets one
    // record per contig, `ambs` one per ambiguous RUN, both in ascending position order.
    let mut rng = Rand48::srand48(SEED as i64);
    // Reserved for the whole 2L array (step 4 grows `forward` into `bref` in place): a FASTA has
    // at least one byte per base, so twice its size always fits, and the pages never touched cost
    // no memory. One array instead of `forward` plus a copy keeps a freed genome-sized buffer from
    // sitting under the suffix array's peak.
    let mut forward: Vec<u8> = Vec::with_capacity(2 * std::fs::metadata(fasta)?.len() as usize);
    let mut anns: Vec<AnnRec> = Vec::new();
    let mut ambs: Vec<AmbRec> = Vec::new();

    // Loop invariant at the top of each contig iteration: `forward` holds the codes for every base
    // of every PRECEDING contig and nothing else; `ambs` holds every hole that ended before this
    // contig; `rng` has been advanced exactly once per ambiguous base seen so far.
    // One contig in memory at a time: the FASTA is never held whole.
    for_each_contig(fasta, |c| {
        // `start` is this contig's first forward (1L) position, which becomes its `AnnRec::offset`.
        let start = forward.len();
        // Ambiguous RUNS seen so far in THIS contig (reset per contig, unlike `ambs`).
        let mut n_ambs = 0i32;
        // `lasts` resets per contig (bwa-mem2's `add1` does `for (i = lasts = 0; ...)`), so an
        // N-run at a contig boundary is split into one hole per contig, never merged across.
        // `lasts` holds the PREVIOUS raw FASTA byte (0 at a contig start, a value no FASTA
        // character takes), the run-continuation test's left operand.
        let mut lasts: u8 = 0;
        // Loop invariant per base: `forward.len()` is this base's absolute forward (1L) position,
        // and if the previous base was ambiguous then `ambs.last()` is its still-open run.
        for &raw in &c.seq {
            // `nt4` is `nst_nt4_table` (`bntseq.cpp:40`): ACGT/acgt -> 0..3, everything else -> 4.
            let mut code = dna::nt4(raw);
            if code >= 4 {
                // `pos` is the ABSOLUTE forward offset (across all contigs so far), because the C
                // records `(*q)->offset = p->offset + i` with `p->offset` the contig start.
                let pos = forward.len() as i64;
                // A hole continues only while the RAW character repeats (`lasts == seq->seq.s[i]`,
                // `bntseq.cpp:266`). Comparing decoded codes instead would wrongly merge `N` with
                // `R`, and comparing against 0 at a contig start is what keeps holes from spanning
                // contigs (see the `lasts` note above and the unit test at the bottom).
                if raw != lasts {
                    ambs.push(AmbRec {
                        offset: pos,
                        len: 1,
                        amb: raw as char,
                    });
                    n_ambs += 1;
                } else if let Some(last) = ambs.last_mut() {
                    last.len += 1;
                }
                // The ambiguous base is REPLACED by a random ACGT, so the packed reference contains
                // no code-4 holes at all (`if (c >= 4) c = lrand48()&3;`, `bntseq.cpp:285`). The
                // `.amb` file is the only record that the base was ever ambiguous; downstream code
                // consults it to avoid calling variants inside a hole.
                code = (rng.lrand48() & 3) as u8;
            }
            forward.push(code);
            lasts = raw;
        }
        // `len` is this contig's base count: every raw byte produced exactly one code, including
        // the ambiguous ones (they were replaced, not dropped), so this equals `c.seq.len()`.
        // `.ann` stores it as an int32 (bwa-mem2 too, which wraps); refuse rather than write a
        // negative `@SQ LN:`.
        let len = i32::try_from(forward.len() - start).map_err(|_| {
            Error::IndexFormat(format!("contig {} is longer than 2^31-1 bases", c.name))
        })?;
        let anno = if c.comment.is_empty() {
            b"(null)".to_vec()
        } else {
            c.comment.clone()
        };
        anns.push(AnnRec {
            name: c.name.clone(),
            anno,
            offset: start as i64,
            len,
            n_ambs,
        });
        Ok(())
    })?;
    // No contig, or headers with no bases (`>a\n>b\n`): bwa-mem2 asserts `seq_len > 0`, and an
    // index with `l_pac = 0` would make `mem` print `@SQ LN:0`.
    if forward.is_empty() {
        return Err(Error::Other("empty FASTA".into()));
    }

    // `l_pac` is L: the total forward reference length in bases, the sum of all contig lengths.
    // `n_seqs` is the contig count. Both are header fields of `.ann` and `.amb`.
    let l_pac = forward.len() as i64;
    let n_seqs = anns.len() as i32;

    before_write()?;

    // 2. Write .pac (2-bit packed forward reference).
    write_pac(&sibling(prefix, "pac"), &forward)?;

    // 3. Write .ann and .amb.
    write_ann(&sibling(prefix, "ann"), l_pac, n_seqs, &anns)?;
    write_amb(&sibling(prefix, "amb"), l_pac, n_seqs, &ambs)?;
    if !fm_index {
        return Ok(());
    }

    // 4. Build the forward++reverse-complement binary reference and write .0123. The RC half is
    //    filled in parallel: bref[L + i] = complement(forward[L - 1 - i]).
    //
    // This is the "2L space" the aligner searches. The C reaches the same array the long way
    // round: `pac2nt` (`FMI_search.cpp:80-140`) unpacks `.pac` into an ASCII string and then
    // appends the complement walking backwards, so `reference_seq[L + i]` is the complement of
    // `reference_seq[L - 1 - i]`. Reversing AND complementing is what makes position `p >= L`
    // decode to forward position `2L - 1 - p` (`bns_depos`), and it is why a plain forward
    // backward-search over this array finds reverse-strand hits for free.
    //
    // Worked micro-example, forward = ACGT (codes 0,1,2,3, L = 4):
    //   bref = [0,1,2,3,  0,1,2,3]   because complement(T)=A, complement(G)=C, ...
    // and 2L space position 5 maps to forward position 2*4-1-5 = 2, the `G`, complemented to `C`.
    //
    // The `if c < 4` guard is dead in practice (step 1 removed every code 4), but is kept so the
    // transform is total; the C's `pac2nt` has the same shape via its switch's missing default.
    // `forward_len` is L again (kept as a `usize` for indexing). `bref` is the 2L-space array:
    // `bref[0..L)` is the forward strand, `bref[L..2L)` the reverse complement. Indices into it are
    // 2L-space POSITIONS, never suffix-array rows.
    let forward_len = forward.len();
    let mut bref = forward;
    bref.resize(2 * forward_len, 0);
    // `fwd_half` aliases `bref[0..L)` (already filled, read-only from here), `rc_half` the empty
    // `bref[L..2L)` being written. Splitting is what lets the RC half be filled in parallel.
    let (fwd_half, rc_half) = bref.split_at_mut(forward_len);
    rc_half.par_iter_mut().enumerate().for_each(|(i, dst)| {
        // `i` is the offset WITHIN the RC half, so the 2L-space position being written is `L + i`
        // and it mirrors forward position `L - 1 - i`. `code` is that forward base's code.
        let code = fwd_half[forward_len - 1 - i];
        *dst = if code < 4 { 3 - code } else { code };
    });
    // `bref` grew from `forward` in place (step 4), so there is no second copy to free here.
    if unpacked {
        let path = sibling(prefix, "0123");
        let mut out = create_output(&path)?;
        out.write_all(&bref)?;
    }

    // 5. Build and write the FM-index (.bwt.2bit.64).
    write_fm_index(&sibling(prefix, "bwt.2bit.64"), bref, capsa_memoization)?;

    Ok(())
}

/// Append `.<ext>` to a path, producing one of the five output filenames.
///
/// # Parameters
///
/// * `prefix`: the index prefix, which for `bwa-mem2 index` is the FASTA path itself (`ref.fa`).
/// * `ext`: the extension WITHOUT its dot (`"pac"`, `"ann"`, `"amb"`, `"0123"`, `"bwt.2bit.64"`).
///   May itself contain dots, as the last one does.
///
/// # Returns
///
/// `<prefix>.<ext>`. This APPENDS rather than replacing any existing extension, so `ref.fa` becomes
/// `ref.fa.pac`, not `ref.pac`. Operates on `OsString` bytes so non-UTF-8 paths survive intact.
pub(crate) fn sibling(prefix: &Path, ext: &str) -> PathBuf {
    let mut s: OsString = prefix.as_os_str().to_owned();
    s.push(".");
    s.push(ext);
    PathBuf::from(s)
}

const INDEX_EXTENSIONS: [&str; 5] = ["pac", "ann", "amb", "0123", "bwt.2bit.64"];
// Keep `.meth.<marker>` no longer than the longest existing index suffix (`.bwt.2bit.64`).
// This preserves the basename limit on filesystems whose NAME_MAX is 255 bytes.
const BUILD_MARKER_EXTENSION: &str = "b4lock";

/// Exclusive, crash-visible reservation for one ordinary and methylation prefix pair.
///
/// A normal return, error, or unwind removes the marker. Forced termination can leave it behind,
/// which deliberately makes the next build fail until the interrupted outputs are inspected.
pub struct IndexBuildReservation {
    requested: PathBuf,
    prefix_is_utf8: bool,
    base: PrefixReservation,
    meth: PrefixReservation,
    successor: Option<PrefixReservation>,
    started: bool,
    capsa_memoization: bool,
}

struct PrefixReservation {
    prefix: PathBuf,
    path: PathBuf,
    file: Option<File>,
    active: bool,
}

impl PrefixReservation {
    fn acquire(prefix: PathBuf, allow_impossible_components: bool) -> Result<Self> {
        let path = sibling(&prefix, BUILD_MARKER_EXTENSION);
        let file = match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                return Err(Error::Other(format!(
                    "index build marker exists: {}; {}",
                    path.display(),
                    marker_diagnosis(&prefix, &path)
                )));
            }
            Err(error) => return Err(error.into()),
        };
        let mut reservation = Self {
            prefix,
            path,
            file: Some(file),
            active: true,
        };
        writeln!(
            reservation.file.as_mut().unwrap(),
            "pid={}",
            std::process::id()
        )?;
        reservation.file.as_mut().unwrap().flush()?;

        for ext in INDEX_EXTENSIONS {
            let path = sibling(&reservation.prefix, ext);
            if allow_impossible_components {
                refuse_existing_output_allow_impossible(&path)?;
            } else {
                refuse_existing_output(&path)?;
            }
        }
        Ok(reservation)
    }

    fn finish(&mut self) -> Result<()> {
        self.file.take();
        std::fs::remove_file(&self.path)?;
        self.active = false;
        Ok(())
    }
}

/// Explain a marker found at acquire time. Never removes anything: the marker records only a PID,
/// so a build on another host sharing this filesystem is indistinguishable from a dead one here.
fn marker_diagnosis(prefix: &Path, marker: &Path) -> String {
    let pid = std::fs::read_to_string(marker)
        .ok()
        .and_then(|text| text.trim().strip_prefix("pid=")?.parse::<u32>().ok());
    let leftovers: Vec<String> = INDEX_EXTENSIONS
        .iter()
        .map(|ext| sibling(prefix, ext))
        .filter(|path| path.symlink_metadata().is_ok())
        .map(|path| path.display().to_string())
        .collect();
    let leftovers = if leftovers.is_empty() {
        String::new()
    } else {
        format!(" Files it may have left: {}.", leftovers.join(", "))
    };
    match pid.map(|pid| (pid, process_running(pid))) {
        Some((pid, Some(false))) => format!(
            "the build that created it (pid {pid}) is not running on this host, so it was \
             interrupted, unless it ran on another host sharing this filesystem.{leftovers} \
             Once no build is running, delete the marker and those files, then rebuild"
        ),
        Some((pid, _)) => format!(
            "build pid {pid} may still be running, or a previous build was interrupted.\
             {leftovers}"
        ),
        None => {
            format!("another build may be running, or a previous build was interrupted.{leftovers}")
        }
    }
}

/// Whether `pid` names a live process on this host, or `None` where that cannot be told.
fn process_running(pid: u32) -> Option<bool> {
    #[cfg(unix)]
    {
        let pid = libc::pid_t::try_from(pid).ok().filter(|&pid| pid > 0)?;
        // SAFETY: signal 0 performs only the existence and permission check; nothing is sent.
        if unsafe { libc::kill(pid, 0) } == 0 {
            return Some(true);
        }
        // EPERM: the process exists but belongs to someone else.
        match std::io::Error::last_os_error().raw_os_error() {
            Some(libc::ESRCH) => Some(false),
            Some(libc::EPERM) => Some(true),
            _ => None,
        }
    }
    #[cfg(not(unix))]
    {
        // shortcut: no liveness check on Windows; the message stays the generic one there.
        let _ = pid;
        None
    }
}

impl Drop for PrefixReservation {
    fn drop(&mut self) {
        self.file.take();
        if self.active {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

impl IndexBuildReservation {
    /// Atomically reserve both sides of the semantic `<prefix>` and `<prefix>.meth` pair.
    ///
    /// A requested prefix ending in `.meth` is treated as the seed side and reserves its parent
    /// first. Every caller therefore takes the pair in the same order, and neither an ordinary CLI
    /// invocation nor a direct library builder can assemble the two sides independently.
    pub fn acquire(prefix: &Path) -> Result<Self> {
        // Preserve the caller's final dot or other lexical components because loaders
        // append suffixes to that same spelling.
        let requested = absolute_prefix(prefix)?;
        let (base_prefix, meth_prefix) =
            semantic_prefixes(&requested, directory_matches_seed_suffix)?;
        let seed_requested = requested == meth_prefix;
        let base = PrefixReservation::acquire(base_prefix, seed_requested)?;
        let meth = PrefixReservation::acquire(meth_prefix, !seed_requested)?;
        // A seed spelling can itself be interpreted as a historical base by `mem --meth`.
        // Reserving its child prevents adjacent `.meth` pairs from being populated by
        // independent builds in either order. All builders acquire parent before child.
        let successor = if seed_requested {
            Some(PrefixReservation::acquire(
                sibling(&requested, "meth"),
                true,
            )?)
        } else {
            None
        };
        // Check the converted FASTA name that the parent actually uses. An uppercase legacy
        // base also has its own converted FASTA, checked before its methylation build starts.
        let converted = sibling(&sibling(&base.prefix, "meth"), "fa");
        refuse_existing_output(&converted)?;
        Ok(Self {
            requested,
            prefix_is_utf8: prefix.to_str().is_some(),
            base,
            meth,
            successor,
            started: false,
            capsa_memoization: false,
        })
    }

    /// The absolute spelling of the prefix passed to [`Self::acquire`].
    pub fn requested_prefix(&self) -> &Path {
        &self.requested
    }

    /// Enable or disable geometric LCP memoization for all FM indexes in this build.
    #[cfg(feature = "capsa")]
    pub fn set_capsa_memoization(&mut self, enabled: bool) {
        self.capsa_memoization = enabled;
    }

    /// Build at the requested prefix while its related reservations remain held.
    pub fn build_requested(
        &mut self,
        fasta: &Path,
        unpacked: bool,
        fm_index: bool,
        before_write: impl FnOnce() -> std::io::Result<()>,
    ) -> Result<()> {
        self.start_once()?;
        build_index_parts_reserved(
            fasta,
            self.capsa_memoization,
            &self.requested,
            unpacked,
            fm_index,
            before_write,
        )
    }

    fn start_once(&mut self) -> Result<()> {
        if self.started {
            return Err(Error::Other("index reservation already used".into()));
        }
        self.started = true;
        Ok(())
    }

    /// Build the ordinary and converted seed components from one original FASTA.
    /// ALT metadata belongs to the original reference, never to the converted seed.
    pub fn build_methylation(
        &mut self,
        fasta: &Path,
        meth_only: bool,
        keep_meth_fasta: bool,
        before_write: impl FnOnce() -> std::io::Result<()>,
    ) -> Result<()> {
        if !self.prefix_is_utf8 {
            return Err(Error::Other(
                "methylation output prefix is not valid UTF-8".into(),
            ));
        }
        let requested = self.requested.as_os_str().as_encoded_bytes();
        if requested.ends_with(b".meth") {
            return Err(Error::Other(
                "methylation requires the base index prefix".into(),
            ));
        }
        self.start_once()?;
        // A methylation build writes both namespaces. Check every seed name before
        // publishing the base, even when the ordinary-only preflight skipped a name
        // that this filesystem cannot represent.
        let seed = self.successor.as_ref().unwrap_or(&self.meth);
        for ext in INDEX_EXTENSIONS {
            refuse_existing_output(&sibling(&seed.prefix, ext))?;
        }
        let meth_fasta = sibling(&seed.prefix, "fa");
        refuse_existing_output(&meth_fasta)?;
        build_index_parts_reserved(
            fasta,
            self.capsa_memoization,
            &self.requested,
            false,
            !meth_only,
            before_write,
        )?;
        write_meth_fasta(fasta, &meth_fasta)?;
        build_index_parts_reserved(
            &meth_fasta,
            self.capsa_memoization,
            &seed.prefix,
            false,
            true,
            || Ok(()),
        )?;
        if !keep_meth_fasta {
            std::fs::remove_file(meth_fasta)?;
        }
        Ok(())
    }

    /// Release both reservations after every related artifact has been published successfully.
    pub fn finish(mut self) -> Result<()> {
        let successor = match self.successor.as_mut() {
            Some(reservation) => reservation.finish(),
            None => Ok(()),
        };
        let meth = self.meth.finish();
        let base = self.base.finish();
        successor?;
        meth?;
        base
    }
}

fn semantic_prefixes(
    requested: &Path,
    matches_seed_suffix: impl FnOnce(&Path, &std::ffi::OsStr) -> Result<bool>,
) -> Result<(PathBuf, PathBuf)> {
    let bytes = requested.as_os_str().as_encoded_bytes();
    if let Some(split) = bytes.iter().rposition(|&byte| byte == b'.') {
        let suffix = &bytes[split + 1..];
        let in_basename = !suffix
            .iter()
            .any(|&byte| byte == b'/' || (cfg!(windows) && byte == b'\\'));
        if in_basename && (suffix.eq_ignore_ascii_case(b"meth") || !suffix.is_ascii()) {
            // SAFETY: the suffix starts immediately after a nonempty ASCII substring.
            let spelling = unsafe { std::ffi::OsStr::from_encoded_bytes_unchecked(suffix) };
            if suffix == b"meth" || matches_seed_suffix(requested, spelling)? {
                // SAFETY: the base ends immediately before a nonempty ASCII substring.
                let base =
                    unsafe { OsString::from_encoded_bytes_unchecked(bytes[..split].to_vec()) };
                return Ok((PathBuf::from(base), requested.to_owned()));
            }
        }
    }
    Ok((requested.to_owned(), sibling(requested, "meth")))
}

fn directory_matches_seed_suffix(prefix: &Path, spelling: &std::ffi::OsStr) -> Result<bool> {
    let output = sibling(prefix, BUILD_MARKER_EXTENSION);
    let directory = output.parent().unwrap_or(Path::new("."));
    // Let this directory compare the exact suffix spellings. Some filesystems ignore Unicode
    // formatting characters as well as case. Keep the random stem shorter than an index suffix.
    let probe = tempfile::Builder::new()
        .prefix(".b4-")
        .suffix(".meth")
        .tempfile_in(directory)?;
    let matches = probe.path().with_extension(spelling).try_exists();
    probe.close()?;
    Ok(matches?)
}

fn absolute_prefix(prefix: &Path) -> Result<PathBuf> {
    if prefix.is_absolute() {
        return Ok(prefix.to_owned());
    }
    // On Windows, `C:name` is relative to that drive's current directory. Resolve a name after
    // appending a real component suffix, then remove only that suffix. This preserves lexical
    // terminal dots, spaces, and a bare drive prefix exactly as the loader's suffixed names do.
    #[cfg(windows)]
    if matches!(
        prefix.components().next(),
        Some(std::path::Component::Prefix(_))
    ) {
        let marker = std::path::absolute(sibling(prefix, BUILD_MARKER_EXTENSION))?;
        let bytes = marker.as_os_str().as_encoded_bytes();
        let suffix = b".b4lock";
        let split = bytes
            .len()
            .checked_sub(suffix.len())
            .filter(|&split| bytes[split..] == *suffix)
            .ok_or_else(|| Error::Other("resolved build marker lost its suffix".into()))?;
        // SAFETY: `split` removes the exact nonempty ASCII suffix appended by `sibling`, so it
        // lies on an encoding boundary in bytes returned by this `OsStr`.
        let anchored = unsafe { OsString::from_encoded_bytes_unchecked(bytes[..split].to_vec()) };
        return Ok(PathBuf::from(anchored));
    }
    Ok(std::env::current_dir()?.join(prefix))
}

fn refuse_existing_output_allow_impossible(path: &Path) -> Result<()> {
    match refuse_existing_output(path) {
        #[cfg(unix)]
        Err(Error::Io(error)) if error.raw_os_error() == Some(libc::ENAMETOOLONG) => Ok(()),
        #[cfg(windows)]
        Err(Error::Io(error))
            if error.raw_os_error() == Some(123)
                && path
                    .file_name()
                    .is_some_and(|name| windows_name_units(name) > 255) =>
        {
            Ok(())
        }
        result => result,
    }
}

#[cfg(windows)]
fn windows_name_units(name: &std::ffi::OsStr) -> usize {
    use std::os::windows::ffi::OsStrExt;
    name.encode_wide().count()
}

fn refuse_existing_output(path: &Path) -> Result<()> {
    match std::fs::symlink_metadata(path) {
        Ok(_) => Err(Error::Other(format!(
            "output exists: {}; build under a fresh prefix, or remove verified \
             incomplete artifacts while no readers are using them",
            path.display()
        ))),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

/// Create a new index component without truncating a path that appeared after the preflight.
fn create_output(path: &Path) -> Result<File> {
    Ok(OpenOptions::new().write(true).create_new(true).open(path)?)
}

/// `index --meth`'s seed FASTA (`meth_index_build` in fg-labs/bwa-mem3 0.16, MIT): every contig
/// of `fasta` twice, `r<name>` with G->A then `f<name>` with C->T, uppercased first, 100 bases a
/// line. Its index (`<ref>.meth.*`) is what `mem --meth` seeds on.
pub fn write_meth_fasta(fasta: &Path, out: &Path) -> Result<()> {
    let mut w = std::io::BufWriter::new(create_output(out)?);
    // One contig at a time, so the genome is never held whole just before the `--meth` index.
    let mut bases = 0usize;
    for_each_contig(fasta, |c| {
        bases += c.seq.len();
        bwa_core::meth::write_converted(&mut w, 'r', &c.name, &c.seq, b'G', b'A')?;
        bwa_core::meth::write_converted(&mut w, 'f', &c.name, &c.seq, b'C', b'T')?;
        Ok(())
    })?;
    // No contig, or headers with no bases: refused as `build_index` refuses them.
    if bases == 0 {
        return Err(Error::Other("empty FASTA".into()));
    }
    std::io::Write::flush(&mut w)?;
    Ok(())
}

/// Minimal plain-text FASTA reader (name, comment, concatenated sequence).
///
/// # Parameters
///
/// * `path`: the FASTA to read. Must be plain text (no gzip/bgzf support here) and every
///   contig is kept, so the whole genome is in memory (see [`for_each_contig`] to stream).
///
/// # Returns
///
/// One [`FastaContig`] per `>` header, in FILE order, which is the order that fixes every contig's
/// forward offset. Sequence lines appearing before any header are silently dropped (there is no
/// `contigs.last_mut()` to append to). An empty or headerless file yields an empty vector, which
/// [`build_index`] rejects. Records with a header but no sequence lines are kept with `seq` empty
/// (rejected too when every record is).
#[cfg(test)]
fn read_fasta(path: &Path) -> Result<Vec<FastaContig>> {
    let mut contigs = Vec::new();
    for_each_contig(path, |c| {
        contigs.push(c);
        Ok(())
    })?;
    Ok(contigs)
}

/// [`read_fasta`] one contig at a time: `f` gets each contig as soon as its last line is read, and
/// only that contig is in memory. Returns the contig count. Same parsing, same errors.
fn for_each_contig(path: &Path, mut f: impl FnMut(FastaContig) -> Result<()>) -> Result<usize> {
    use std::io::BufRead;
    let mut input = std::io::BufReader::with_capacity(1 << 20, File::open(path)?);
    let mut cur: Option<FastaContig> = None;
    let mut n = 0;
    let mut buf = Vec::new();
    loop {
        buf.clear();
        if input.read_until(b'\n', &mut buf)? == 0 {
            break;
        }
        let line = buf.strip_suffix(b"\n").unwrap_or(&buf);
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        if let Some(header) = line.strip_prefix(b">") {
            let (name, comment) = match header.iter().position(|&b| b == b' ' || b == b'\t') {
                Some(i) => (&header[..i], header[i + 1..].to_vec()),
                None => (header, Vec::new()),
            };
            let name = String::from_utf8(name.to_vec()).map_err(|_| {
                Error::IndexFormat(format!(
                    "contig name is not UTF-8: {}",
                    String::from_utf8_lossy(name)
                ))
            })?;
            if let Some(done) = cur.replace(FastaContig {
                name,
                comment,
                seq: Vec::new(),
            }) {
                f(done)?;
            }
            n += 1;
        } else if let Some(cur) = cur.as_mut() {
            if !line.is_ascii() {
                return Err(Error::IndexFormat(format!(
                    "non-ASCII byte in the sequence of contig {}",
                    cur.name
                )));
            }
            cur.seq.extend_from_slice(line);
        }
    }
    if let Some(done) = cur {
        f(done)?;
    }
    Ok(n)
}

/// `.pac`: 2-bit packed FORWARD reference (first base in the high bits of each byte); the file is
/// always `floor(L/4)+2` bytes, and the final byte encodes `L mod 4`.
///
/// # Format (written by `bns_fasta2bntseq`, `bntseq.cpp:337-351`; read by `bns_restore_core`)
///
/// ```text
///   byte 0            byte 1                 ...   [pad]  [last byte]
///   b0 b1 b2 b3       b4 b5 b6 b7                          L mod 4
///   ^^ high bits = FIRST base
/// ```
///
/// * Base `i` lives in byte `i >> 2`, at bit offset `(3 - (i & 3)) * 2` counting from the LSB,
///   which is the C's `_set_pac` macro `pac[l>>2] |= c << ((~l & 3) << 1)` (`bntseq.cpp:246`):
///   `~l & 3` and `3 - (l & 3)` are the same value for the low two bits. So the first base of a
///   byte sits in bits 7..6, the fourth in bits 1..0. Big-endian WITHIN the byte, which is why you
///   cannot just `u32::from_le_bytes` a `.pac` and shift.
/// * Worked micro-example, forward = A C G T = 0,1,2,3:
///   `0<<6 | 1<<4 | 2<<2 | 3<<0` = `0b00_01_10_11` = `0x1B`, one byte, and `L mod 4 == 0`.
///   The file is then `0x1B, 0x00, 0x00`: the payload byte, the extra zero byte, the remainder.
/// * There is NO magic number and NO length field. The reader recovers `L` from the file size and
///   the last byte: `L = (size - 1) * 4 - (4 - last) mod 4`, hence the padding rule below.
/// * Only the forward strand is stored. `bwa-mem2 index` calls `bns_fasta2bntseq(fp, prefix, 1)`
///   (`bwtindex.cpp:72`) with `for_only = 1`, so the C's reverse-complement-appending branch is
///   skipped and `.pac` holds `L` bases, not `2L`. The 2L array lives in `.0123` instead. (Plain
///   bwa-0.7 passes `for_only = 0` and gets a 2L `.pac`; the two tools' `.pac` files differ.)
///
/// INVARIANT: `forward` contains only codes 0..=3. A code >= 4 would spill into the neighbouring
/// base's bits via the `|=` and silently corrupt two bases at once.
///
/// # Parameters
///
/// * `path`: the `.pac` output path from [`sibling`]. It must not already exist.
/// * `forward`: the FORWARD reference only, one base code per byte, each in `0..=3`. Length is `L`.
///   Index `i` is a forward (1L) reference POSITION. Passing the 2L array here would produce a
///   `.pac` twice the correct size (that is plain bwa-0.7's layout, not bwa-mem2's).
fn write_pac(path: &Path, forward: &[u8]) -> Result<()> {
    // `n_bases` is L. `pac` is the packed buffer, sized `L/4 + 1` bytes so that the final partial
    // base group always has a byte to land in; index `i >> 2` is a BYTE offset, not a base index.
    let n_bases = forward.len();
    let mut pac = vec![0u8; (n_bases >> 2) + 1];
    // `i` is the forward base position; `code` its 2-bit value. Invariant per iteration: every bit
    // group for bases `< i` is already OR-ed in, and this base's group is still zero.
    for (i, &code) in forward.iter().enumerate() {
        pac[i >> 2] |= code << ((3 - (i & 3)) << 1);
    }
    // `payload_bytes` = the number of bytes actually holding bases: `L/4` whole bytes plus one
    // partial byte when `L` is not a multiple of 4. Mirrors the C's
    // `(l_pac>>2) + ((l_pac&3) == 0 ? 0 : 1)` (`bntseq.cpp:344`).
    let payload_bytes = (n_bases >> 2) + usize::from(!n_bases.is_multiple_of(4));
    let mut out = BufWriter::new(create_output(path)?);
    out.write_all(&pac[..payload_bytes])?;
    // The C's comment: "the following codes make the pac file size always (l_pac/4+1+1)". When `L`
    // is a multiple of 4 there is no partial byte, so an explicit zero byte is emitted to keep the
    // size formula (and therefore the reader's length arithmetic) uniform. Dropping this byte makes
    // the file one shorter and the reader computes an `L` that is 4 too small.
    if n_bases.is_multiple_of(4) {
        out.write_all(&[0u8])?;
    }
    // Trailer: how many bases the last payload byte really holds, 0 meaning "a full 4".
    out.write_all(&[(n_bases % 4) as u8])?;
    out.flush()?;
    Ok(())
}

/// `.ann` (text): `l_pac n_seqs seed`, then per contig `gi name anno` and `offset len n_ambs`.
///
/// # Format (written by `bns_dump`, `bntseq.cpp:73-101`; read by `bns_restore_core`)
///
/// ```text
///   <l_pac> <n_seqs> <seed>            // %lld %d %u
///   <gi> <name> <anno>                 // %d %s [ %s], repeated n_seqs times
///   <offset> <len> <n_ambs>            // %lld %d %d
/// ```
///
/// Whitespace-separated ASCII, LF line endings, no trailing blank line. Byte-identity notes:
/// * `gi` is always the literal `0` (`p->gi = 0` at `bntseq.cpp:262`); bwa never populates it.
/// * `anno` is always present because the C substitutes `(null)` for a missing comment, so the
///   space before it is always emitted. See [`AnnRec::anno`].
/// * `seed` is always 11, see [`SEED`]. Readers use it for nothing; it only documents which RNG
///   stream produced the N replacements.
/// * The parser side splits the name line into at most 3 fields, because a FASTA comment may
///   contain spaces while a contig name may not.
///
/// INVARIANT: `anns[i].offset == anns[i-1].offset + anns[i-1].len` and `anns[0].offset == 0`, so
/// the offsets tile `[0, l_pac)` with no gaps. `bns_pos2rid` binary-searches on exactly that
/// assumption and returns garbage if it is broken.
///
/// # Parameters
///
/// * `path`: the `.ann` output path.
/// * `l_pac`: `L`, the forward reference length in bases. Header field 1. Must equal
///   `anns.last().offset + anns.last().len`.
/// * `n_seqs`: the contig count. Header field 2. Must equal `anns.len()`; it is passed separately
///   only to mirror the C's signature, and a mismatch would make the file unparseable.
/// * `anns`: one record per contig, in reference order (the order that defines the offsets).
fn write_ann(path: &Path, l_pac: i64, n_seqs: i32, anns: &[AnnRec]) -> Result<()> {
    let mut w = BufWriter::new(create_output(path)?);
    writeln!(w, "{l_pac} {n_seqs} {SEED}")?;
    for a in anns {
        // gi is always 0; anno is always non-empty ("(null)" when absent) so it is always printed.
        write!(w, "0 {} ", a.name)?;
        w.write_all(&a.anno)?;
        w.write_all(b"\n")?;
        writeln!(w, "{} {} {}", a.offset, a.len, a.n_ambs)?;
    }
    w.flush()?;
    Ok(())
}

/// `.amb` (text): `l_pac n_seqs n_holes`, then per hole `offset len amb_char`.
///
/// # Format (written by `bns_dump`, `bntseq.cpp:102-114`)
///
/// ```text
///   <l_pac> <n_seqs> <n_holes>   // %lld %d %u  (third field is n_holes, NOT the seed)
///   <offset> <len> <amb>         // %lld %d %c, repeated n_holes times
/// ```
///
/// The first two header fields duplicate `.ann` exactly; only the third differs. Holes are in
/// ascending `offset` order and never overlap, since they are emitted by a single forward scan.
/// `offset` is in forward (1L) coordinates, absolute across the whole reference, so a hole never
/// straddles a contig boundary (the C resets its run tracker per contig, see [`build_index`]).
///
/// `sum(len)` over all holes is the total ambiguous base count, which is also the exact number of
/// `lrand48()` draws made while building `.pac`.
///
/// # Parameters
///
/// * `path`: the `.amb` output path.
/// * `l_pac`: `L`, the forward reference length in bases. Header field 1, identical to `.ann`'s.
/// * `n_seqs`: the contig count. Header field 2, identical to `.ann`'s.
/// * `ambs`: every ambiguous run in the whole reference, in ascending `offset` order. The slice
///   LENGTH is header field 3 (`n_holes`), so this is not the place `.ann`'s per-contig `n_ambs`
///   comes from. May be empty for an N-free reference, giving a header-only file.
fn write_amb(path: &Path, l_pac: i64, n_seqs: i32, ambs: &[AmbRec]) -> Result<()> {
    let mut w = BufWriter::new(create_output(path)?);
    writeln!(w, "{} {} {}", l_pac, n_seqs, ambs.len())?;
    for a in ambs {
        writeln!(w, "{} {} {}", a.offset, a.len, a.amb)?;
    }
    w.flush()?;
    Ok(())
}

/// `i64` words per checkpoint block in `.bwt.2bit.64`: 4 counts, then 4 one-hot masks.
#[cfg(not(feature = "capsa"))]
const CP_WORDS: usize = 8;

/// What [`write_fm_index`] serializes, in the space the suffix array occupied.
#[cfg(not(feature = "capsa"))]
struct FmParts {
    /// `buf[..nb]`: the BWT, row `i` in byte `i % 8` (little-endian) of `buf[i / 8]`. `buf[nb..]`
    /// is free room, at least [`CP_WORDS`] words per checkpoint block, which the checkpoints reuse.
    buf: Vec<i64>,
    nb: usize,
    sentinel_index: i64,
    /// `sa[8k]` as the file stores it: `nb` bytes of bits 32..40 (`sa_ms_byte`), then `nb`
    /// little-endian `u32`s of the low 32 bits (`sa_ls_word`), `5 nb` bytes in all.
    samples: Vec<u8>,
}

/// Row `i`'s BWT symbol in [`FmParts::buf`]'s packed words.
#[cfg(not(feature = "capsa"))]
fn bwt_at(packed: &[i64], i: usize) -> u8 {
    (packed[i / SA_SAMPLE_STRIDE] >> (8 * (i % SA_SAMPLE_STRIDE))) as u8
}

/// The BWT, the sentinel row and the sampled suffix array: everything downstream needs from the
/// suffix array, produced without committing to how the suffix array itself is held.
///
/// The suffix array is the peak-RAM term of an index build (8 bytes x `N`, i.e. ~50 GB on GRCh38),
/// and it is also the ONLY thing these three outputs depend on. Isolating them behind one function
/// is what lets a streaming SA constructor never materialize the array at all: the array backend
/// builds `sa` and fills the three outputs in parallel, the `capsa` backend fills them row by row
/// from an emit callback. Both produce identical bytes, because a suffix array is UNIQUE: any two
/// correct constructors return the same array, so every value written here is the same either way.
///
/// The three outputs, in the layout `write_fm_index` serializes:
///
/// * `bwt[i] = SENTINEL_CODE` if `sa[i] == 0`, else `bref[sa[i] - 1]`. The textbook transform: row
///   `i` of the sorted-rotations matrix ends with the character PRECEDING suffix `sa[i]`, and the
///   empty suffix has no predecessor. Mirrors `FMI_search.cpp:170-199`. Length `n`; the tail past
///   the last full checkpoint block keeps [`DUMMY_CHAR`], the C's aligned-buffer padding.
/// * `sentinel_index`: the unique ROW (not position) with `sa[i] == 0`.
/// * `(sa_ls_word, sa_ms_byte)[k]`: `sa[8k]` split 40-bit, `sa_count` of them (see [`SA_SAMPLE_STRIDE`]).
///
/// # Parameters
///
/// * `bref`: the 2L-space reference, codes 0..=3 only, length `2L = n - 1`.
/// * `n`: `N = 2L + 1`, the ROW count. Must equal `bref.len() + 1`.
/// * `sa_count`: `(n >> 3) + 1`, the sample count. Passed rather than recomputed so the caller's
///   value and this one cannot drift apart.
///
/// # Returns
///
/// The three outputs packed as a [`FmParts`]. Errors only on the `capsa` path, which does file
/// I/O.
///
/// # Panics
///
/// If `bref` is empty (there is then no row 0 predecessor), or if the suffix array contains no
/// row with `sa[i] == 0`, which would mean the constructor is broken.
#[cfg(not(feature = "capsa"))]
fn build_bwt_and_samples(bref: Vec<u8>, n: usize, sa_count: usize) -> Result<FmParts> {
    // Length N = 2L+1, sa[0] = 2L. Default: in-tree memory-efficient SA-IS. With `--features
    // libsais` the same array is produced by libsais-rs instead (faster build; a suffix array is
    // UNIQUE so the result is byte-identical, gated by scripts/index_diff.sh).
    #[cfg(all(not(feature = "libsais"), not(feature = "libsais-c")))]
    let mut sa = suffix_array_inplace(&bref);
    #[cfg(any(feature = "libsais", feature = "libsais-c"))]
    let mut sa = suffix_array_libsais(&bref);
    debug_assert_eq!(sa.len(), n, "suffix array must have N = 2L + 1 rows");

    // Everything below happens INSIDE `sa`'s 8n bytes, so the build peaks at the suffix array plus
    // `bref` (9n) instead of also holding a separate BWT and sample array beside them (11n, 136 GB
    // for a GRCh38 `--meth` index). `position_any` is safe despite its name: exactly one row is 0.
    let sentinel_index = sa
        .par_iter()
        .position_any(|&sa_value| sa_value == 0)
        .expect("suffix array must contain the sentinel (0)") as i64;
    // Pass 1, row by row: the row's BWT symbol in the low 3 bits, and for a sampled row its SA
    // value above them (values are < 2^60). The textbook transform: row `i` ends with the base
    // PRECEDING suffix `sa[i]`; the empty suffix has none. Mirrors `FMI_search.cpp:170-199`.
    sa.par_iter_mut().enumerate().for_each(|(row, e)| {
        let sa_value = *e;
        let symbol = if sa_value == 0 {
            SENTINEL_CODE
        } else {
            bref[(sa_value - 1) as usize]
        };
        let sample = if row.is_multiple_of(SA_SAMPLE_STRIDE) {
            sa_value << 3
        } else {
            0
        };
        *e = i64::from(symbol) | sample;
    });
    // `bref` is spent: its buffer takes the samples, so they add nothing to the peak.
    pack_rows(sa, bref, n, sa_count, sentinel_index)
}

/// Pass 2 of [`build_bwt_and_samples`]: element `j` of `rows` (pass 1's per-row words) becomes the
/// 8 BWT symbols of rows `8j..8j+8`, little-endian, and the sample of row `8j` moves to the sample
/// arrays. Element `j` is written only after elements `8j..8j+8` are read, and in a round over
/// `j in lo..hi` with `hi <= 8 lo` every read is at an index `>= 8 lo >= hi`: `split_at_mut(8 lo)`
/// hands the writes and the reads disjoint borrows, so each round runs in parallel.
#[cfg(not(feature = "capsa"))]
fn pack_rows(
    mut rows: Vec<i64>,
    mut samples: Vec<u8>,
    n: usize,
    sa_count: usize,
    sentinel_index: i64,
) -> Result<FmParts> {
    let nb = n.div_ceil(SA_SAMPLE_STRIDE);
    debug_assert_eq!(
        nb, sa_count,
        "n = 2L + 1 is odd, so every block has a sampled row"
    );
    samples.resize(5 * nb, 0);
    let (sa_ms_byte, sa_ls_word) = samples.split_at_mut(nb);
    let pack = |src: &[i64], dst: &mut i64, ls: &mut [u8], ms: &mut u8| {
        let mut symbols = [DUMMY_CHAR; SA_SAMPLE_STRIDE];
        for (s, &w) in symbols.iter_mut().zip(src) {
            *s = (w & 7) as u8;
        }
        let sample = (src[0] >> 3) as u64;
        ls.copy_from_slice(&((sample & 0xFFFF_FFFF) as u32).to_le_bytes());
        *ms = ((sample >> 32) & 0xFF) as u8;
        *dst = i64::from_le_bytes(symbols);
    };
    // Element 0 reads its own slot, so it goes through a copy.
    let first: Vec<i64> = rows[..n.min(SA_SAMPLE_STRIDE)].to_vec();
    pack(
        &first,
        &mut rows[0],
        &mut sa_ls_word[..4],
        &mut sa_ms_byte[0],
    );
    let mut lo = 1;
    while lo < nb {
        let hi = (lo * SA_SAMPLE_STRIDE).min(nb);
        let (dst, src) = rows.split_at_mut(lo * SA_SAMPLE_STRIDE);
        dst[lo..hi]
            .par_iter_mut()
            .zip(sa_ls_word[4 * lo..4 * hi].par_chunks_mut(4))
            .zip(&mut sa_ms_byte[lo..hi])
            .enumerate()
            .for_each(|(t, ((d, ls), ms))| {
                let at = (lo + t) * SA_SAMPLE_STRIDE - lo * SA_SAMPLE_STRIDE;
                let end = ((lo + t + 1) * SA_SAMPLE_STRIDE).min(n) - lo * SA_SAMPLE_STRIDE;
                pack(&src[at..end], d, ls, ms);
            });
        lo = hi;
    }
    // The checkpoints go after the BWT words; tiny references can lack the room.
    let need = nb + CP_WORDS * ((n >> 6) + 1);
    if rows.len() < need {
        rows.resize(need, 0);
    }
    Ok(FmParts {
        buf: rows,
        nb,
        sentinel_index,
        samples,
    })
}

/// `.bwt.2bit.64`: `[ref_seq_len:i64 | count[5]:i64 | CP_OCC[] | sa_ms_byte[]:i8 | sa_ls_word[]:u32
/// | sentinel_index:i64]`, all little-endian. `bref` is the 2L forward++RC binary reference.
///
/// # Format (written by `FMI_search::build_fm_index`, `FMI_search.cpp:142-300`; read by
/// `FMI_search::load_index`, `FMI_search.cpp:384-450`)
///
/// Despite the name there is no magic number and no version field: the ".64" in the FILENAME is
/// the format version, being `CP_BLOCK_SIZE` (`CP_FILENAME_SUFFIX ".bwt.2bit.64"`,
/// `FMI_search.h:50`). A build compiled with a different block size writes a differently named
/// file, so a mismatched index fails to open rather than being misparsed. Every integer is native
/// little-endian (the C `fwrite`s raw structs; the format is therefore x86/ARM-LE only).
///
/// Byte layout, in order, with `N = ref_seq_len = 2L + 1`:
///
/// ```text
///   off  0                 : ref_seq_len : i64          = N = 2L + 1
///   off  8                 : count[0..5] : i64 x 5      cumulative base counts, see below
///   off 48                 : cp_occ[cp_size]            cp_size = (N >> 6) + 1, 64 bytes each
///   off 48 + 64*cp_size    : sa_ms_byte[sa_size] : i8   sa_size = (N >> 3) + 1
///   ... + sa_size          : sa_ls_word[sa_size] : u32
///   ... + 4*sa_size        : sentinel_index : i64
/// ```
///
/// Total file size is exactly `48 + 64*cp_size + 5*sa_size + 8`; `FmIndex::load` relies on that to
/// justify its bulk copies. Note the OFF-BY-ONE trap: the header stores `N = 2L+1`, one more than
/// the length of `.0123`, because the BWT has one extra row for the sentinel suffix.
///
/// ## `count[5]`
///
/// `count[c]` is the number of bases strictly less than `c` in the 2L reference, i.e. the classic
/// FM-index `C[]` array: `{0, #A, #A+#C, #A+#C+#G, 2L}`. `count[4]` is the total. `load_index`
/// then adds 1 to ALL FIVE entries (`FMI_search.cpp:424`) to make room for the sentinel row at BWT
/// index 0, so the on-disk values and the in-memory values differ by one. Writing the incremented
/// values here would double-count.
///
/// ## `CP_OCC` (the occurrence checkpoints), one per 64 BWT rows
///
/// ```text
///   struct CP_OCC {            // FMI_search.h:55, 64 bytes, _mm_malloc'd 64-aligned
///       int64_t  cp_count[4];      // occurrences of A,C,G,T in bwt[0 .. block_start)
///       uint64_t one_hot_bwt_str[4]; // bit b of word c is 1 iff bwt[block_start + b] == c
///   }
/// ```
///
/// The stride is 64 rows and the record is 64 bytes, which is the whole point: counts and bitmaps
/// for a block live in ONE cache line, so an occurrence query is a single memory touch (see
/// `FmIndex::get_occ`). A stride of 64 costs `8 * (2L+1) / 64 * 8 = 1` byte per base of index.
///
/// Bit order inside `one_hot`: the block is shifted in MSB-first (`one_hot <<= 1` then `|= 1`,
/// `FMI_search.cpp:234-244`), so row `block_start + j` is bit `63 - j`. That convention is what
/// makes `get_occ`'s mask a simple "top `y` bits set" constant, and it is why `get_sa`'s LF-walk
/// tests bit `63 - (sp & 63)`.
///
/// Worked micro-example, the first block of a BWT starting `A C A ...` (codes 0,1,0):
///   `one_hot[0] = 0b101000...0` (bits 63 and 61), `one_hot[1] = 0b010000...0` (bit 62).
///   Occurrences of A in `bwt[0..2)` = `cp_count[0] + popcount(one_hot[0] & 0b11000...)` = 0 + 1.
///
/// ## Sampled suffix array
///
/// `SA_COMPRESSION` is on and `SA_COMPX = 03` octal = 3 (`macro.h:64-66`), so only every 8th
/// suffix-array entry is stored: `sa_size = (N >> 3) + 1` samples, entry `k` holding `sa[8k]`.
/// Each value is split across two arrays rather than stored as one `i64`: the low 32 bits in
/// `sa_ls_word` and bits 32..40 in `sa_ms_byte`, giving 40 usable bits (`< 2^40`, ample for
/// `2L + 1` on any real genome). Splitting saves 3 bytes per sample versus `i64` and keeps the two
/// arrays separately contiguous. Rows not sampled are recovered by LF-walking backwards to the
/// next multiple of 8, see `FmIndex::get_sa`.
///
/// ## `sentinel_index`
///
/// The BWT row whose suffix is the empty one, i.e. the unique `i` with `sa[i] == 0`. It is stored
/// because `backward_ext` needs it to keep the bidirectional interval's reverse start `l` correct
/// (the sentinel occupies a row but is not one of the 4 bases, so it shifts `l` by one whenever it
/// falls inside the interval).
///
/// `bref` must be the `2L` forward++RC array from step 4, containing only codes 0..=3.
///
/// # Parameters
///
/// * `path`: the `.bwt.2bit.64` output path. The ".64" in it is the format version and must track
///   [`CP_BLOCK_SIZE`].
/// * `bref`: the 2L-space reference (`forward ++ revcomp(forward)`), one code per byte, every byte
///   in `0..=3`, length exactly `2 * l_pac` and even. Indices into it are 2L-space POSITIONS. A
///   code >= 4 here would be counted into no histogram bucket and would silently desynchronize
///   `count[]` from the BWT.
fn write_fm_index(path: &Path, bref: Vec<u8>, capsa_memoization: bool) -> Result<()> {
    // ---- Step A: suffix array ----------------------------------------------------------------
    // `two_l` = 2L, the number of real bases (no sentinel). `sa` maps ROW -> 2L-space POSITION:
    // `sa[row]` is where the suffix ranked `row`-th starts. `n` = N = 2L+1 is the ROW count, one
    // more than the position count because of the empty (sentinel) suffix at row 0.
    let two_l = bref.len(); // 2L
    let n = two_l + 1; // reference_seq_len = N = 2L + 1 (the +1 is the empty/sentinel suffix at row 0)
                       // `sa_count` is the number of sampled SA entries (sample `k` <-> ROW `8k`); computed here so the SA
                       // producer below can size `sa_samples`. `N = 2L+1` is odd, so `(N>>3)*8 <= N-1` and no slot is wasted.
    let sa_count = (n >> 3) + 1;

    // ---- Step B: count[5], the cumulative base counts ----------------------------------------
    // count[5] = {0, #A, #A+#C, #A+#C+#G, 2L} over the 2L binary bases (parallel histogram reduce).
    // The C builds this in `build_index` while transcoding the reference (`FMI_search.cpp:345-360`)
    // and does the same rotate-into-cumulative shuffle. Note it counts the 2L reference, NOT the
    // N-length BWT: the sentinel is excluded here and compensated by load_index's `+1` per entry.
    // Because the second half is the reverse complement of the first, #A == #T and #C == #G exactly.
    // `hist[c]` is the raw occurrence count of base code `c` in the 2L reference (not cumulative).
    // The fold/reduce pair keeps a private 4-slot histogram per rayon chunk, then sums them.
    let hist = bref
        .par_iter()
        .fold(
            || [0i64; 4],
            |mut h, &c| {
                h[c as usize] += 1;
                h
            },
        )
        .reduce(
            || [0i64; 4],
            |mut a, b| {
                for k in 0..4 {
                    a[k] += b[k];
                }
                a
            },
        );
    // `count[c]` = number of bases strictly less than `c`, i.e. the exclusive prefix sum of `hist`
    // with a final total. These are ROW offsets in the sorted BWT (where each base's block of rows
    // begins), on-disk values, one less per entry than what `load_index` keeps in memory.
    let count: [i64; 5] = [
        0,
        hist[0],
        hist[0] + hist[1],
        hist[0] + hist[1] + hist[2],
        two_l as i64,
    ];

    write_fm_body(path, bref, n, sa_count, count, capsa_memoization)
}

/// Steps C-F of [`write_fm_index`] for the array backends: the suffix array is built whole, then
/// reused in place for the BWT, checkpoints and samples before the file is written.
#[cfg(not(feature = "capsa"))]
fn write_fm_body(
    path: &Path,
    bref: Vec<u8>,
    n: usize,
    sa_count: usize,
    count: [i64; 5],
    _capsa_memoization: bool,
) -> Result<()> {
    // ---- Step C: the BWT, the sentinel row, and the sampled SA -------------------------------
    // These three are the ONLY consumers of the suffix array. `build_bwt_and_samples` produces all of
    // them: the BWT (`bwt[i] = 4 (sentinel) if sa[i]==0 else bref[sa[i]-1]`; the textbook transform,
    // where row `i` ends with the character PRECEDING suffix `sa[i]` and `sa[i]==0` has no predecessor,
    // mirroring `FMI_search.cpp:170-199`); `sentinel_index`, the unique ROW whose suffix starts at
    // position 0; and the samples `sa[8k]`. The default array backend materializes the full SA and
    // fills these in parallel; the `capsa` streaming backend fills them row-by-row from CaPS-SA's
    // external-memory emit callback, so the 8-byte-per-row SA is never resident (only `bwt`, at 1
    // byte/row). Both backends produce byte-identical output (a suffix array is UNIQUE). `bwt` is
    // indexed by ROW (length N); out-of-range tail rows keep `DUMMY_CHAR` (6), the C's aligned-buffer
    // padding, which the checkpoint loop below substitutes for rows past the end.
    let FmParts {
        mut buf,
        nb,
        sentinel_index,
        samples,
    } = build_bwt_and_samples(bref, n, sa_count)?;

    // CP_OCC checkpoints, one per 64-base block. `one_hot[block_index]` is independent per block; `cp_count[block_index]`
    // is the running base-count prefix over prior blocks. Compute both per block in parallel, then a
    // cheap sequential prefix sum turns per-block counts into the running totals.
    //
    // `cp_count` is a PREFIX count (bases in `bwt[0 .. block_index*64)`, exclusive of the block itself), so
    // the query is `cp_count + popcount(bits before the row)`. The C achieves this by snapshotting
    // its running `cp_count[]` at the top of each block, BEFORE folding the block in
    // (`FMI_search.cpp:218-249`); we instead accumulate per-block counts in parallel and shift them
    // by one block in the sequential pass below, which yields the identical array.
    //
    // Block count is `(N >> 6) + 1`, matching `cp_occ_size` at `FMI_search.cpp:207`. The `+1` makes
    // the array one block longer than strictly needed, so a query at `pp == N` (a half-open
    // interval end landing exactly on the last row) still indexes a valid block instead of running
    // off the end. INVARIANT: callers may pass `pp` in `[0, N]` inclusive, and only that.
    // ---- Step D: the occurrence checkpoints ----------------------------------------------------
    // `n_blocks` is the checkpoint-record count (one per 64 ROWS, plus the guard block).
    // `cp_count[b][c]` starts as the count of base `c` WITHIN block `b` and is rewritten below into
    // the prefix count before block `b`. `one_hot[b][c]` is the block's 64-row bitmap for base `c`.
    let n_blocks = (n >> 6) + 1;
    // Each block's record lands in the room `buf` keeps after the BWT words: 4 counts, 4 masks.
    let (bwt, cp) = buf.split_at_mut(nb);
    let cp = &mut cp[..CP_WORDS * n_blocks];
    cp.par_chunks_mut(CP_WORDS)
        .enumerate()
        .for_each(|(block_index, slot)| {
            let mut block_count = [0i64; 4];
            let mut block_one_hot = [0u64; 4];
            // `block_first_row` is this block's first BWT ROW. Loop invariant at the top of
            // iteration `j`: the four words hold rows `block_first_row .. block_first_row + j`
            // left-aligned at bit 63, and `block_count` counts those same rows.
            let block_first_row = block_index * CP_BLOCK_SIZE;
            for j in 0..CP_BLOCK_SIZE {
                // `idx` is the absolute BWT ROW for slot `j`; it may exceed `n` in the last block.
                let idx = block_first_row + j;
                // Past the end of the BWT, feed `DUMMY_CHAR` (6) so those bit positions stay 0 in
                // all four words, exactly as the C reads its 6-padded aligned buffer.
                let c = if idx < n {
                    bwt_at(bwt, idx)
                } else {
                    DUMMY_CHAR
                };
                // Shift ALL FOUR words every row, then set the one bit for this row's base. Shifting
                // first is what makes row `j` land at bit `63 - j` (MSB-first), the convention
                // `get_occ`'s mask table and `get_sa`'s `63 - (sp & 63)` both depend on. The
                // sentinel (4) and the padding (6) set no bit anywhere, so they are simply absent
                // from every base's bitmap, which is exactly the semantics `get_sa` exploits when it
                // detects "no bit set in any word" and stops the LF-walk.
                for word in block_one_hot.iter_mut() {
                    *word <<= 1;
                }
                if (c as usize) < 4 {
                    block_one_hot[c as usize] |= 1;
                    // Per-block count, converted to a running prefix below.
                    block_count[c as usize] += 1;
                }
            }
            slot[..4].copy_from_slice(&block_count);
            for (w, m) in slot[4..].iter_mut().zip(block_one_hot) {
                *w = m as i64;
            }
        });
    // Sequential prefix sum over blocks (n/64 iterations): cp_count[block_index] becomes the count of each
    // base in bwt[0..bi*64), matching the original running-total semantics.
    // `running[c]` is the invariant: at the top of iteration `b` it holds the number of `c`s in
    // `bwt[0 .. b*64)`, which is exactly the value block `b` must store.
    let mut running = [0i64; 4];
    for slot in cp.chunks_mut(CP_WORDS) {
        // Save this block's OWN counts before overwriting the slot with the prefix.
        let block = [slot[0], slot[1], slot[2], slot[3]];
        slot[..4].copy_from_slice(&running);
        for k in 0..4 {
            running[k] += block[k];
        }
    }

    // Compressed suffix array: sample every 8th entry (N is odd, so exactly (N>>3)+1 samples).
    // Stride 8 is `SA_COMPX = 03` octal (`macro.h:65`), i.e. 2^3. `N = 2L+1` is odd, so `N-1` is the
    // largest row and `(N>>3)*8 <= N-1`: every sampled index is in range and no `+1` slot is wasted.
    // Splitting each value into a low u32 and a signed-i8 high byte costs 5 bytes per sample rather
    // than 8; `sa_ms_byte` is `int8_t` in the C, which is harmless because bit 39 of a genome-scale
    // position is never set, but it does mean a reader MUST sign-extend consistently (we mirror it
    // with `i8` in `FmIndex`, not `u8`).
    // ---- Step E: the sampled suffix array ------------------------------------------------------
    // `samples` already holds `sa[8k]`'s 40-bit split, produced by
    // `build_bwt_and_samples` above (which is what lets the streaming backend avoid ever holding
    // `sa`).
    debug_assert_eq!(samples.len(), 5 * sa_count);

    // Serialize. Field ORDER here is the format: header, counts, all checkpoints, then the two SA
    // arrays as separate blocks (ms_byte first, then ls_word: the C writes them in that order at
    // `FMI_search.cpp:271-273`, and `load_index` reads them back in that order), then the sentinel
    // last. Writing `cp_count` and `one_hot` interleaved per block, as below, reproduces the C's
    // `fwrite` of the packed `CP_OCC` struct: 4 x i64 then 4 x u64, no padding (both members are
    // 8-byte aligned so `align(64)` adds none), 64 bytes exactly.
    // ---- Step F: serialize --------------------------------------------------------------------
    let mut out = BufWriter::new(create_output(path)?);
    out.write_all(&(n as i64).to_le_bytes())?;
    for c in count {
        out.write_all(&c.to_le_bytes())?;
    }
    // A mask written as its `i64` bits has the same little-endian bytes as the `u64`.
    for &v in cp.iter() {
        out.write_all(&v.to_le_bytes())?;
    }
    // `sa_ms_byte`, then `sa_ls_word`, already laid out as the file wants them.
    out.write_all(&samples)?;
    out.write_all(&sentinel_index.to_le_bytes())?;
    out.flush()?;
    Ok(())
}

/// Steps C-F of [`write_fm_index`] for the streaming `capsa` backend. CaPS-SA's external-memory
/// sort emits the suffix array in rank order, and each row goes straight into the file: a 64-row
/// checkpoint record is written as soon as its block closes, so neither the suffix array, the BWT
/// nor the checkpoint array is ever resident. Only `bref` and the `5 * sa_count`-byte samples
/// (which the format places after every checkpoint) stay in RAM.
///
/// A private same-directory file is published without replacing an existing BWT only
/// after the final flush. Failed builds leave the published path untouched.
#[cfg(feature = "capsa")]
fn write_fm_body(
    path: &Path,
    bref: Vec<u8>,
    n: usize,
    sa_count: usize,
    count: [i64; 5],
    capsa_memoization: bool,
) -> Result<()> {
    let directory = path
        .parent()
        .filter(|dir| !dir.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut builder = tempfile::Builder::new();
    builder.prefix(".bwa-fm-");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        builder.permissions(std::fs::Permissions::from_mode(0o666));
    }
    let staged = builder.tempfile_in(directory)?;
    stream_fm_file(
        staged.as_file().try_clone()?,
        &bref,
        n,
        sa_count,
        count,
        capsa_memoization,
    )?;
    staged
        .persist_noclobber(path)
        .map_err(|error| error.error)?;
    Ok(())
}

/// The body of the `capsa` [`write_fm_body`]: same bytes, in the same order, as the array path.
#[cfg(feature = "capsa")]
fn stream_fm_file(
    staged: File,
    bref: &[u8],
    n: usize,
    sa_count: usize,
    count: [i64; 5],
    capsa_memoization: bool,
) -> Result<()> {
    let two_l = bref.len();
    assert!(two_l > 0, "reference must be non-empty");
    debug_assert_eq!(n, two_l + 1);

    let mut out = BufWriter::with_capacity(1 << 20, staged);
    out.write_all(&(n as i64).to_le_bytes())?;
    for c in count {
        out.write_all(&c.to_le_bytes())?;
    }
    // `sa_ms_byte` then `sa_ls_word`, laid out as the file wants them.
    let mut samples = vec![0u8; 5 * sa_count];
    let (sa_ms_byte, sa_ls_word) = samples.split_at_mut(sa_count);
    // `-1` until row with `sa == 0` is seen; asserted below.
    let mut sentinel_index: i64 = -1;
    // Next row. Invariant at each `push`: every checkpoint for a block below `row / 64` is written;
    // `running[c]` counts `c` in rows `0 .. row / 64 * 64`, `block[c]` and `one_hot[c]` cover the
    // open block's rows, the latest in bit 0 (shifted in MSB-first, as the array path does).
    let mut row = 0usize;
    let mut running = [0i64; 4];
    let mut block = [0i64; 4];
    let mut one_hot = [0u64; 4];
    let write_cp = |out: &mut BufWriter<File>, running: &[i64; 4], one_hot: &[u64; 4]| {
        for v in running {
            out.write_all(&v.to_le_bytes())?;
        }
        for m in one_hot {
            out.write_all(&m.to_le_bytes())?;
        }
        std::io::Result::Ok(())
    };
    // `sa_value` is `sa[row]`, a 2L-space POSITION.
    let mut push = |sa_value: u64| -> std::io::Result<()> {
        let symbol = if sa_value == 0 {
            sentinel_index = row as i64;
            SENTINEL_CODE
        } else {
            bref[sa_value as usize - 1]
        };
        if row.is_multiple_of(SA_SAMPLE_STRIDE) {
            let k = row / SA_SAMPLE_STRIDE;
            sa_ls_word[4 * k..4 * k + 4].copy_from_slice(&(sa_value as u32).to_le_bytes());
            sa_ms_byte[k] = (sa_value >> 32) as u8;
        }
        for w in one_hot.iter_mut() {
            *w <<= 1;
        }
        if symbol < 4 {
            one_hot[symbol as usize] |= 1;
            block[symbol as usize] += 1;
        }
        row += 1;
        if row.is_multiple_of(CP_BLOCK_SIZE) {
            write_cp(&mut out, &running, &one_hot)?;
            for c in 0..4 {
                running[c] += block[c];
            }
            block = [0; 4];
            one_hot = [0; 4];
        }
        Ok(())
    };
    // Row 0 is the empty suffix, `sa[0] = 2L`, which `build_ext_mem` (no sentinel) never emits:
    // its `k`-th call carries `sa[k + 1]`.
    push(two_l as u64)?;
    use caps_sa::LcpMemoizationPolicy as Policy;
    let opts = caps_sa::ExtMemOpts::default().lcp_memoization(if capsa_memoization {
        Policy::geometric()
    } else {
        Policy::Disabled
    });
    if std::env::var_os("CAPS_SA_PROFILE").is_some() {
        let geometric = matches!(opts.lcp_memoization, Policy::Geometric(_));
        eprintln!("[bwa-mem4 index] geometric LCP memoization: {geometric}");
    }
    caps_sa::build_ext_mem(bref, &opts, &mut push)?;
    assert_eq!(
        row,
        n,
        "CaPS-SA emitted {} rows, expected {}",
        row - 1,
        n - 1
    );
    assert!(
        sentinel_index >= 0,
        "suffix array must contain the sentinel (0)"
    );
    // The last record, `(N >> 6) + 1` in all: the partial block (or the empty guard block when
    // 64 divides N), its rows left-aligned at bit 63 and the padding rows past N set no bit.
    let tail = n % CP_BLOCK_SIZE;
    if tail > 0 {
        for w in one_hot.iter_mut() {
            *w <<= CP_BLOCK_SIZE - tail;
        }
    }
    write_cp(&mut out, &running, &one_hot)?;
    out.write_all(&samples)?;
    out.write_all(&sentinel_index.to_le_bytes())?;
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(all(feature = "capsa", unix))]
    #[test]
    fn streaming_stage_never_truncates_hard_linked_reference() {
        let dir = tempfile::tempdir().unwrap();
        let fasta = dir.path().join("input.fa");
        let bwt = dir.path().join("index.bwt.2bit.64");
        let old_tmp = dir.path().join("index.bwt.2bit.64.tmp");
        let bytes = b">x\nACGTACGT\n";
        std::fs::write(&fasta, bytes).unwrap();
        std::fs::hard_link(&fasta, &old_tmp).unwrap();
        write_fm_index(&bwt, vec![0, 1, 2, 3, 0, 1, 2, 3], false).unwrap();
        assert_eq!(std::fs::read(&fasta).unwrap(), bytes);
        assert_eq!(std::fs::read(&old_tmp).unwrap(), bytes);
        assert_ne!(std::fs::read(&bwt).unwrap(), bytes);
    }

    #[cfg(feature = "capsa")]
    #[test]
    fn streaming_stage_never_replaces_existing_bwt() {
        let dir = tempfile::tempdir().unwrap();
        let bwt = dir.path().join("index.bwt.2bit.64");
        std::fs::write(&bwt, b"keep").unwrap();
        assert!(write_fm_index(&bwt, vec![0, 1, 2, 3, 0, 1, 2, 3], false).is_err());
        assert_eq!(std::fs::read(&bwt).unwrap(), b"keep");
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn ordinary_long_prefix_does_not_require_impossible_seed_names() {
        let dir = tempfile::tempdir().unwrap();
        let prefix = dir.path().join("x".repeat(240));
        let reservation = IndexBuildReservation::acquire(&prefix).unwrap();
        reservation.finish().unwrap();
    }

    #[cfg(windows)]
    #[test]
    fn drive_relative_prefix_keeps_component_names() {
        use std::path::Component;

        let current = std::env::current_dir().unwrap();
        let drive = match current.components().next() {
            Some(Component::Prefix(prefix)) => prefix.as_os_str(),
            _ => panic!("Windows current directory has no drive prefix"),
        };
        for remainder in [
            "relative-index",
            r"relative-index\.",
            r"relative-index\..",
            "",
        ] {
            let mut spelling = drive.to_os_string();
            spelling.push(remainder);
            let spelling = PathBuf::from(spelling);
            let anchored = absolute_prefix(&spelling).unwrap();
            assert!(anchored.is_absolute(), "{}", anchored.display());
            for extension in INDEX_EXTENSIONS {
                assert_eq!(
                    std::path::absolute(sibling(&spelling, extension)).unwrap(),
                    sibling(&anchored, extension)
                );
            }
        }
    }

    #[test]
    fn prefix_dot_component_keeps_builder_and_loader_names_equal() {
        let dir = tempfile::tempdir().unwrap();
        let subdir = dir.path().join("dot");
        std::fs::create_dir(&subdir).unwrap();
        let prefix = subdir.join(".");
        let fasta = dir.path().join("source.fa");
        std::fs::write(&fasta, b">c\nACGTACGT\n").unwrap();
        let mut reservation = IndexBuildReservation::acquire(&prefix).unwrap();
        reservation
            .build_requested(&fasta, false, true, || Ok(()))
            .unwrap();
        reservation.finish().unwrap();
        assert!(sibling(&prefix, "bwt.2bit.64").exists());
    }

    #[test]
    fn historical_mixed_case_base_can_be_built_fresh() {
        let root = tempfile::tempdir().unwrap();
        let fasta = root.path().join("source.fa");
        std::fs::write(&fasta, b">c\nACGTACGT\n").unwrap();
        let prefix = root.path().join("index.METH");
        let mut reservation = IndexBuildReservation::acquire(&prefix).unwrap();
        reservation
            .build_methylation(&fasta, true, false, || Ok(()))
            .unwrap();
        reservation.finish().unwrap();
        assert!(sibling(&prefix, "pac").exists());
        assert!(sibling(&sibling(&prefix, "meth"), "bwt.2bit.64").exists());
    }

    #[test]
    fn mixed_case_base_respects_the_directory_case_policy() {
        let dir = tempfile::tempdir().unwrap();
        let fasta = dir.path().join("source.fa");
        let base = dir.path().join("index");
        let mixed = sibling(&base, "METH");
        let case_a = dir.path().join("case-a");
        std::fs::write(&case_a, b"").unwrap();
        let folds_case = dir.path().join("case-A").exists();
        std::fs::write(&fasta, b">c\nACGTACGT\n").unwrap();
        build_index_with_prefix(&fasta, &base).unwrap();
        let original = std::fs::read(sibling(&base, "pac")).unwrap();

        let result = IndexBuildReservation::acquire(&mixed);
        if folds_case {
            assert!(result.err().unwrap().to_string().contains("output exists"));
            assert!(!sibling(&mixed, "pac").exists());
        } else {
            let mut reservation = result.unwrap();
            reservation
                .build_methylation(&fasta, true, false, || Ok(()))
                .unwrap();
            reservation.finish().unwrap();
            assert!(sibling(&mixed, "pac").exists());
            assert!(sibling(&sibling(&mixed, "meth"), "bwt.2bit.64").exists());
        }
        assert_eq!(std::fs::read(sibling(&base, "pac")).unwrap(), original);
        assert!(!sibling(&mixed, BUILD_MARKER_EXTENSION).exists());
    }

    #[test]
    fn reservation_is_single_use() {
        let dir = tempfile::tempdir().unwrap();
        let fasta = dir.path().join("source.fa");
        let prefix = dir.path().join("index");
        std::fs::write(&fasta, b">alt1\nACGTACGT\n").unwrap();
        let mut reservation = IndexBuildReservation::acquire(&prefix).unwrap();
        reservation
            .build_requested(&fasta, false, false, || Ok(()))
            .unwrap();
        let error = reservation
            .build_requested(&fasta, false, false, || Ok(()))
            .unwrap_err()
            .to_string();
        assert!(error.contains("already used"), "{error}");
        reservation.finish().unwrap();
    }

    /// Once a complete generation exists, a same-length reference must not replace any component.
    #[test]
    fn existing_index_generation_is_refused_unchanged() {
        let dir = std::env::temp_dir().join(format!(
            "bwa-reidx-refuse-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let fasta = dir.join("t.fa");
        std::fs::write(&fasta, b">c\nACGTACGTTTGACCA\n").unwrap();
        build_index(&fasta).unwrap();

        let before: Vec<_> = ["pac", "ann", "amb", "0123", "bwt.2bit.64"]
            .map(|ext| {
                let path = dir.join(format!("t.fa.{ext}"));
                (path.clone(), std::fs::read(path).unwrap())
            })
            .into_iter()
            .collect();

        std::fs::write(&fasta, b">c\nTTGACCAACGTACGT\n").unwrap();
        let err = build_index(&fasta).unwrap_err().to_string();
        assert!(err.contains("output exists"), "{err}");
        for (path, bytes) in before {
            assert_eq!(std::fs::read(path).unwrap(), bytes);
        }

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn every_component_blocks_even_when_not_requested() {
        let root = std::env::temp_dir().join(format!(
            "bwa-reidx-components-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        for ext in INDEX_EXTENSIONS {
            let dir = root.join(ext.replace('.', "-"));
            std::fs::create_dir_all(&dir).unwrap();
            let fasta = dir.join("t.fa");
            let output = dir.join(format!("t.fa.{ext}"));
            std::fs::write(&fasta, b">c\nACGT\n").unwrap();
            std::fs::write(&output, b"keep").unwrap();
            let err = build_index_parts(&fasta, &fasta, false, false)
                .unwrap_err()
                .to_string();
            assert!(err.contains("output exists"), "{ext}: {err}");
            assert_eq!(std::fs::read(&output).unwrap(), b"keep");
            assert!(!sibling(&fasta, BUILD_MARKER_EXTENSION).exists());
            assert!(!sibling(&fasta, "pac").exists() || ext == "pac");
        }
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// A marker left by a killed build names the dead PID and the partial files, and removes nothing.
    #[cfg(unix)]
    #[test]
    fn dead_builder_marker_is_explained_not_removed() {
        let dir = tempfile::tempdir().unwrap();
        let prefix = dir.path().join("t");
        let marker = sibling(&prefix, BUILD_MARKER_EXTENSION);
        let mut child = std::process::Command::new("true").spawn().unwrap();
        let pid = child.id();
        child.wait().unwrap();
        std::fs::write(&marker, format!("pid={pid}\n")).unwrap();
        std::fs::write(sibling(&prefix, "pac"), b"partial").unwrap();

        let err = match IndexBuildReservation::acquire(&prefix) {
            Ok(_) => panic!("acquired a prefix with a leftover marker"),
            Err(error) => error.to_string(),
        };
        assert!(err.contains(&format!("pid {pid}) is not running")), "{err}");
        assert!(err.contains("t.pac"), "{err}");
        assert!(marker.exists());
        assert_eq!(std::fs::read(sibling(&prefix, "pac")).unwrap(), b"partial");
    }

    #[test]
    fn build_marker_serializes_builders_and_is_removed() {
        let dir = std::env::temp_dir().join(format!(
            "bwa-reidx-marker-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let prefix = dir.join("t");
        let marker = sibling(&prefix, BUILD_MARKER_EXTENSION);

        let first = IndexBuildReservation::acquire(&prefix).unwrap();
        let err = match IndexBuildReservation::acquire(&prefix) {
            Ok(_) => panic!("a second builder acquired the same prefix"),
            Err(error) => error.to_string(),
        };
        assert!(err.contains("build marker exists"), "{err}");
        #[cfg(unix)]
        assert!(err.contains("may still be running"), "{err}");
        assert!(marker.exists());
        first.finish().unwrap();
        assert!(!marker.exists());
        assert!(!sibling(&sibling(&prefix, "meth"), BUILD_MARKER_EXTENSION).exists());

        IndexBuildReservation::acquire(&prefix)
            .unwrap()
            .finish()
            .unwrap();
        assert!(!marker.exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn base_and_seed_prefixes_cannot_be_built_independently() {
        let dir = std::env::temp_dir().join(format!(
            "bwa-reidx-pair-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let fasta = dir.join("ref.fa");
        let seed_fasta = dir.join("seed.fa");
        let prefix = dir.join("index");
        let seed_prefix = sibling(&prefix, "meth");
        std::fs::write(&fasta, b">a\nACGT\n").unwrap();
        std::fs::write(&seed_fasta, b">b\nTTTTCCCC\n").unwrap();

        build_index_with_prefix(&fasta, &prefix).unwrap();
        let err = build_index_with_prefix(&seed_fasta, &seed_prefix)
            .unwrap_err()
            .to_string();
        assert!(err.contains("output exists"), "{err}");
        assert!(!sibling(&seed_prefix, "bwt.2bit.64").exists());

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn adjacent_historical_seed_pairs_cannot_be_built_in_either_order() {
        let root = tempfile::tempdir().unwrap();
        for reverse in [false, true] {
            let dir = root
                .path()
                .join(if reverse { "reverse" } else { "forward" });
            std::fs::create_dir_all(&dir).unwrap();
            let first_fasta = dir.join("first.fa");
            let second_fasta = dir.join("second.fa");
            let historical_base = dir.join("index.METH");
            let child = sibling(&historical_base, "meth");
            std::fs::write(&first_fasta, b">a\nACGTACGT\n").unwrap();
            std::fs::write(&second_fasta, b">b\nTTTTCCCC\n").unwrap();
            let (first, second) = if reverse {
                (&historical_base, &child)
            } else {
                (&child, &historical_base)
            };

            build_index_with_prefix(&first_fasta, first).unwrap();
            let error = build_index_with_prefix(&second_fasta, second)
                .unwrap_err()
                .to_string();
            assert!(error.contains("output exists"), "{reverse}: {error}");
        }
    }

    #[test]
    fn hidden_meth_suffix_uses_the_same_pair_as_the_loader() {
        let hidden = Path::new("dir/.meth");
        let (base, seed) = semantic_prefixes(hidden, directory_matches_seed_suffix).unwrap();
        assert_eq!(base.as_os_str().as_encoded_bytes(), b"dir/");
        assert_eq!(seed, hidden);
    }

    #[test]
    fn unicode_seed_alias_uses_the_directory_match() {
        let requested = Path::new("dir/index.me\u{200d}th");
        let (base, seed) = semantic_prefixes(requested, |prefix, suffix| {
            assert_eq!(prefix, requested);
            assert_eq!(suffix, "me\u{200d}th");
            Ok(true)
        })
        .unwrap();
        assert_eq!(base, Path::new("dir/index"));
        assert_eq!(seed, requested);

        let (base, seed) = semantic_prefixes(requested, |_, _| Ok(false)).unwrap();
        assert_eq!(base, requested);
        assert_eq!(seed, sibling(requested, "meth"));
    }

    #[test]
    fn unicode_seed_prefix_respects_real_directory_equivalence() {
        let dir = tempfile::tempdir().unwrap();
        let fasta = dir.path().join("source.fa");
        std::fs::write(&fasta, b">c\nACGTACGT\n").unwrap();
        std::fs::write(dir.path().join("probe.meth"), b"").unwrap();
        let aliases_seed = dir.path().join("probe.me\u{200d}th").exists();
        for alias_first in [false, true] {
            let base = dir
                .path()
                .join(if alias_first { "reverse" } else { "forward" });
            let alias = sibling(&base, "me\u{200d}th");
            let (first, second) = if alias_first {
                (&alias, &base)
            } else {
                (&base, &alias)
            };
            build_index_with_prefix(&fasta, first).unwrap();
            let first_pac = sibling(first, "pac");
            let first_before = std::fs::read(&first_pac).unwrap();
            let second_build = build_index_with_prefix(&fasta, second);
            if aliases_seed {
                assert!(second_build
                    .unwrap_err()
                    .to_string()
                    .contains("output exists"));
                assert!(!sibling(second, "pac").exists());
            } else {
                second_build.unwrap();
                assert!(sibling(second, "pac").exists());
            }
            assert_eq!(std::fs::read(first_pac).unwrap(), first_before);
        }
    }

    #[test]
    fn reservation_anchors_relative_paths_and_preserves_name_limit() {
        let dir = PathBuf::from(format!(
            ".bwa-reidx-relative-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let reservation = IndexBuildReservation::acquire(&dir.join("index")).unwrap();
        assert!(reservation.requested_prefix().is_absolute());
        assert!(reservation.base.path.is_absolute());
        assert!(reservation.meth.path.is_absolute());
        assert!(format!(".meth.{BUILD_MARKER_EXTENSION}").len() <= ".bwt.2bit.64".len());
        reservation.finish().unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn component_appearing_after_preflight_is_not_truncated() {
        let dir = std::env::temp_dir().join(format!(
            "bwa-reidx-late-component-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let prefix = dir.join("t");
        let reservation = IndexBuildReservation::acquire(&prefix).unwrap();
        let pac = sibling(&prefix, "pac");
        std::fs::write(&pac, b"keep").unwrap();
        assert!(create_output(&pac).is_err());
        assert_eq!(std::fs::read(&pac).unwrap(), b"keep");
        drop(reservation);
        assert!(!sibling(&prefix, BUILD_MARKER_EXTENSION).exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn dangling_component_symlink_is_an_existing_output() {
        use std::os::unix::fs::symlink;

        let dir = std::env::temp_dir().join(format!(
            "bwa-reidx-dangling-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let prefix = dir.join("t");
        let pac = sibling(&prefix, "pac");
        symlink(dir.join("missing"), &pac).unwrap();
        let err = match IndexBuildReservation::acquire(&prefix) {
            Ok(_) => panic!("a dangling component symlink was accepted"),
            Err(error) => error.to_string(),
        };
        assert!(err.contains("output exists"), "{err}");
        assert!(std::fs::symlink_metadata(&pac).is_ok());
        assert!(!sibling(&prefix, BUILD_MARKER_EXTENSION).exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Headers with no bases are refused, as bwa-mem2 refuses them (`seq_len > 0`).
    #[test]
    fn headers_only_fasta_is_refused() {
        let dir = std::env::temp_dir().join(format!("bwa-empty-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let fasta = dir.join("t.fa");
        std::fs::write(&fasta, b">a\n>b\n").unwrap();
        assert!(build_index(&fasta).is_err());
        assert!(!dir.join("t.fa.pac").exists());
        assert!(!sibling(&fasta, BUILD_MARKER_EXTENSION).exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Whitespace inside a sequence line is a base for bwa-mem2 (kseq keeps it; `nt4` makes it
    /// ambiguous); only the newline, one trailing `\r` and empty lines vanish. Measured against
    /// `bwa-mem2 index`: all five files identical on each of these shapes.
    #[test]
    fn sequence_whitespace_is_kept_like_kseq() {
        let dir = std::env::temp_dir().join(format!("bwa-fa-ws-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let fasta = dir.join("t.fa");
        std::fs::write(&fasta, b">c\r\nAC GT\r\n\n   \n\tA \n").unwrap();
        let c = read_fasta(&fasta).unwrap();
        assert_eq!(c[0].seq, b"AC GT   \tA ".to_vec());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// An N-run must NOT be merged across a contig boundary: bwa-mem2's `add1` resets its
    /// `lasts` tracker to 0 at the start of every contig, so N at the end of one contig and N at
    /// the start of the next are recorded as two separate `.amb` holes, not one.
    #[test]
    fn fasta_comment_reaches_ann_as_the_bytes_it_was() {
        let dir = std::env::temp_dir().join(format!("bwa-ann-bytes-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let fasta = dir.join("t.fa");
        // Latin-1, then CRLF line ends, whose `\r` the C does not keep, then no comment at all.
        std::fs::write(&fasta, b">c1 caf\xe9 x\nACGT\n>c2 dna\r\nACGT\r\n>c3\nACGT").unwrap();

        build_index(&fasta).unwrap();
        let ann = std::fs::read(dir.join("t.fa.ann")).unwrap();
        let lines: Vec<&[u8]> = ann.split(|&b| b == b'\n').collect();

        assert_eq!(lines[1], b"0 c1 caf\xe9 x");
        assert_eq!(lines[3], b"0 c2 dna");
        assert_eq!(lines[5], b"0 c3 (null)");
        // And the loader has to take back what the indexer wrote.
        let bns = crate::bntseq::BntSeq::load(&fasta).unwrap();
        assert_eq!(bns.contigs[0].comment(), b"caf\xe9 x");

        let bad_name = dir.join("bad-name.fa");
        std::fs::write(&bad_name, b">c\xe9\nACGT\n").unwrap();
        assert!(build_index(&bad_name).is_err(), "a name has to be text");
        let bad_base = dir.join("bad-base.fa");
        std::fs::write(&bad_base, b">c\nAC\xe9GT\n").unwrap();
        assert!(build_index(&bad_base).is_err(), "a base has to be ASCII");

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn amb_holes_not_merged_across_contig_boundary() {
        let dir = std::env::temp_dir().join(format!(
            "bwa3_amb_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let fasta = dir.join("t.fa");
        // c1 ends with NN (pos 4,5); c2 starts with NN (pos 6,7). l_pac = 12.
        std::fs::write(&fasta, ">c1\nACGTNN\n>c2\nNNACGT\n").unwrap();

        build_index(&fasta).unwrap();
        let amb = std::fs::read_to_string(dir.join("t.fa.amb")).unwrap();
        let lines: Vec<&str> = amb.lines().collect();

        assert_eq!(lines[0], "12 2 2", "header l_pac n_seqs n_holes");
        assert_eq!(lines[1], "4 2 N", "chr1 trailing NN, its own hole");
        assert_eq!(lines[2], "6 2 N", "chr2 leading NN, a separate hole");

        std::fs::remove_dir_all(&dir).ok();
    }
}
