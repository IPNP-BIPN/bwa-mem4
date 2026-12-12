//! `bwa-mem4 mem` against SAM written by the oracle, bwa-mem2 2.2.1, committed in
//! `testdata/mem/expected/`. Without these, an optimization that changes a single record passes
//! `cargo test`: the parity scripts that call bwa-mem2 do not run here.
//!
//! Reads: `testdata/mem/{se,pe_1,pe_2}.fq`, made by `python3 testdata/mem/make_reads.py .`
//! (simulated FR pairs from `tiny.fa` plus hand-made cases: reverse strand, chimeric reads with
//! SA tags, soft clip, deletion, insertion, N runs, a read shorter than the seed, random reads,
//! exact repeats giving XA and MAPQ 0, a TA tandem repeat, a `-C` comment; for pairs an
//! unmappable mate, a discordant and an RF pair, a mate found only by mate rescue, a mate with an
//! N run, a too-short mate).
//!
//! Each expected file is `bwa-mem2 mem -t1 <ARGS> testdata/tiny/tiny.fa <inputs> | grep -v '^@PG'`
//! with the ARGS of its case below. `-K` is always given, because paired-end insert-size
//! statistics are computed per batch: at `-K 10000` the last batch is too small to estimate them,
//! at `-K 100000000` there is one batch and the mate-rescue pair is rescued. Each case is run at
//! `-t 1` and `-t 8`: the output must not depend on the thread count.

use std::path::{Path, PathBuf};
use std::process::Command;

fn data(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata")
        .join(rel)
}

/// Drop the `@PG` line, the only one that legitimately differs (program name, version, command).
fn strip_pg(sam: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(sam.len());
    for line in sam.split_inclusive(|&b| b == b'\n') {
        if !line.starts_with(b"@PG\t") {
            out.extend_from_slice(line);
        }
    }
    out
}

fn first_difference(got: &[u8], want: &[u8]) -> String {
    let g = String::from_utf8_lossy(got);
    let w = String::from_utf8_lossy(want);
    for (i, (a, b)) in g.lines().zip(w.lines()).enumerate() {
        if a != b {
            return format!("line {}:\n got: {a}\nwant: {b}", i + 1);
        }
    }
    format!(
        "line counts differ: got {}, want {}",
        g.lines().count(),
        w.lines().count()
    )
}

enum Input {
    Se,
    Pe,
    /// `pe_1.fq` and `pe_2.fq` interleaved into one file, for `-p`.
    Interleaved,
}

fn interleaved_file() -> PathBuf {
    let r1 = std::fs::read_to_string(data("mem/pe_1.fq")).unwrap();
    let r2 = std::fs::read_to_string(data("mem/pe_2.fq")).unwrap();
    let a: Vec<&str> = r1.lines().collect();
    let b: Vec<&str> = r2.lines().collect();
    assert_eq!(a.len(), b.len());
    let mut out = String::new();
    for (x, y) in a.chunks(4).zip(b.chunks(4)) {
        for l in x.iter().chain(y) {
            out.push_str(l);
            out.push('\n');
        }
    }
    let path = std::env::temp_dir().join(format!(
        "bwa4_oracle_sam_pe_interleaved_input_{}.fq",
        std::process::id()
    ));
    std::fs::write(&path, out).unwrap();
    path
}

fn run(args: &[&str], input: &Input, threads: &str, out_file: Option<&Path>) -> Vec<u8> {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_bwa-mem4"));
    cmd.arg("mem").arg("-t").arg(threads).args(args);
    if let Some(p) = out_file {
        cmd.arg("-o").arg(p);
    }
    cmd.arg(data("tiny/tiny.fa"));
    let mut tmp = None;
    match input {
        Input::Se => {
            cmd.arg(data("mem/se.fq"));
        }
        Input::Pe => {
            cmd.arg(data("mem/pe_1.fq")).arg(data("mem/pe_2.fq"));
        }
        Input::Interleaved => {
            let p = interleaved_file();
            cmd.arg(&p);
            tmp = Some(p);
        }
    }
    let out = cmd.output().unwrap();
    if let Some(p) = tmp {
        let _ = std::fs::remove_file(p);
    }
    assert!(
        out.status.success(),
        "bwa-mem4 mem {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    match out_file {
        Some(p) => std::fs::read(p).unwrap(),
        None => out.stdout,
    }
}

fn check(case: &str, input: Input, args: &[&str]) {
    let want = std::fs::read(data(&format!("mem/expected/{case}.sam"))).unwrap();
    for threads in ["1", "8"] {
        let got = strip_pg(&run(args, &input, threads, None));
        assert!(
            got == want,
            "{case} at -t {threads} differs from bwa-mem2: {}",
            first_difference(&got, &want)
        );
    }
}

#[test]
fn se_default() {
    check("se_default", Input::Se, &["-K", "10000"]);
}

/// `-a` (all alignments: secondaries of the repeat reads), `-Y` (soft-clipped supplementaries),
/// `-M` (supplementaries flagged secondary), `-C` (FASTQ comment appended).
#[test]
fn se_all_secondary_softclip_supplementary_comment() {
    check(
        "se_all_secondary",
        Input::Se,
        &["-K", "10000", "-a", "-Y", "-M", "-C"],
    );
}

/// Every seeding, chaining and scoring knob moved off its default at once.
#[test]
fn se_scoring_and_seeding_options() {
    check(
        "se_scoring",
        Input::Se,
        &[
            "-K", "10000", "-k", "15", "-w", "50", "-A", "2", "-B", "6", "-O", "5,7", "-E", "2,1",
            "-L", "3,7", "-T", "20", "-c", "10", "-r", "1.2",
        ],
    );
}

/// `-R` read group, `-5` (primary is the 5'-most split), `-q` (keep MAPQ of supplementaries),
/// `-h 3,10` (XA hit limits), `-U` (unpaired penalty, unused in SE).
#[test]
fn se_read_group_and_split_options() {
    check(
        "se_readgroup_clip",
        Input::Se,
        &[
            "-K",
            "10000",
            "-R",
            "@RG\\tID:grp1\\tSM:s1",
            "-5",
            "-q",
            "-h",
            "3,10",
            "-U",
            "9",
        ],
    );
}

#[test]
fn pe_default_several_batches() {
    check("pe_default", Input::Pe, &["-K", "10000"]);
}

/// One batch: insert-size statistics cover every pair and the rescue pair is rescued.
#[test]
fn pe_one_batch_with_mate_rescue() {
    check("pe_one_batch", Input::Pe, &["-K", "100000000"]);
}

/// `-I`: insert-size distribution given instead of estimated.
#[test]
fn pe_fixed_insert_size() {
    check(
        "pe_fixed_insert",
        Input::Pe,
        &["-K", "10000", "-I", "300,40"],
    );
}

/// `-S` (no mate rescue), `-P` (no pairing), `-M`.
#[test]
fn pe_skip_rescue_and_pairing() {
    check(
        "pe_skip_rescue_pairing",
        Input::Pe,
        &["-K", "10000", "-S", "-P", "-M"],
    );
}

/// `-p` interleaved input, with `-U`, `-Y` and `-C`.
#[test]
fn pe_interleaved_input() {
    check(
        "pe_interleaved",
        Input::Interleaved,
        &["-K", "10000", "-p", "-U", "9", "-Y", "-C"],
    );
}

/// `-o FILE` writes the same bytes as standard output.
#[test]
fn output_file_equals_expected() {
    let want = std::fs::read(data("mem/expected/pe_default.sam")).unwrap();
    let path = std::env::temp_dir().join(format!("bwa4_oracle_sam_out_{}.sam", std::process::id()));
    let got = strip_pg(&run(&["-K", "10000"], &Input::Pe, "8", Some(&path)));
    let _ = std::fs::remove_file(&path);
    assert!(got == want, "{}", first_difference(&got, &want));
}
