//! `bwa-mem4 index` subcommand: build the FMD index (byte-identical to `bwa-mem2 index`).
//!
//! # Rust mechanics used in this file
//!
//! | Construct | What it means |
//! |-----------|---------------|
//! | `#[derive(Args)]` | generates the option parser for this subcommand from the struct below. |
//! | `///` vs `//` on the struct | not a style choice here. `///` documents an item AND is what clap picks up as help text, so the struct carries `//` (to keep `index`'s help exactly as bwa prints it) while each field carries `///` (which IS the intended help string). |
//! | `PathBuf` | an owned filesystem path, the growable counterpart of the borrowed `&Path`. Owned because it comes from argv and must outlive the parse. |
//! | `Option<PathBuf>` | an optional path: `-p` given, or not. |
//! | `Instant` | a monotonic clock reading, used to report how long the build took. |

use std::path::PathBuf;
use std::time::Instant;

use clap::Args;

// `bwa-mem4 index`'s option set: one positional plus `-p`, matching `bwa-mem2 index`.
//
// `//` rather than `///`: clap can surface an args struct's doc comment in the subcommand's help,
// and the `index` help text must stay exactly as it is. The per-field `///` below is the intended
// help string.
#[derive(Args)]
pub struct IndexArgs {
    /// FASTA reference to index.
    pub fasta: PathBuf,
    /// Index file prefix [same as the FASTA path]. The five side files become `<prefix>.pac`,
    /// `.ann`, `.amb`, `.bwt.2bit.64` and `.0123`, and `<prefix>` is what `mem` is then given.
    #[arg(short = 'p')]
    pub prefix: Option<PathBuf>,
    // NOT a bwa flag and OFF by default, deliberately. bwa's five files are an FM-index; the
    // long-read path (`mem -x pacbio|pbref|ont2d`) is served by rammap, which needs a MINIMIZER
    // index instead and cannot read bwa's. Building it here means a long-read run does not pay for
    // it on first use, but it is opt-in because it roughly doubles index time and adds several GB
    // that a short-read user would never open.
    //
    // The five bwa files are untouched and stay byte-identical to `bwa-mem2 index` either way; this
    // only ever ADDS `<prefix>.rammap.<preset>.mmi`, which is exactly the name `mem` looks for.
    /// Also build rammap minimizer indexes for long-read mapping: `map-ont`, `map-pb`, or `all`.
    /// Repeatable. Without this, `mem -x ont2d`/`pacbio` builds and caches one on first use.
    #[arg(long = "mmi", value_name = "PRESET")]
    pub mmi: Vec<String>,
    // fg-labs/bwa-mem3 0.18's `index --meth`, same files, so its indexes and ours interchange.
    /// Also build the bisulfite seed index for `mem --meth`, `<prefix>.meth.*`, from each contig
    /// G->A as `r<name>` then C->T as `f<name>`. Neither index gets a `.0123`.
    #[arg(long = "meth")]
    pub meth: bool,
    /// With --meth, pack the original without its FM-index: seven index files, for
    /// methylation alignment only.
    #[arg(long = "meth-only")]
    pub meth_only: bool,
    /// With --meth, keep the converted reference as `<prefix>.meth.fa` (removed otherwise).
    #[arg(long = "keep-meth-fasta")]
    pub keep_meth_fasta: bool,
    /// With --meth, replace an existing index instead of refusing.
    #[arg(long = "force")]
    pub force: bool,
}

/// Build the index and report elapsed time on stderr.
///
/// One-shot and expensive: indexing a human genome takes minutes and tens of GB, but is done once
/// per reference and reused by every subsequent `mem` run. Writes several side files derived from
/// the FASTA path (the FM index itself, the packed 2-bit reference, and the contig dictionary);
/// `bwa_index::build_index` owns the exact names and formats, which are byte-compatible with
/// `bwa-mem2 index`. Overwrites any existing index without prompting.
///
/// # Parameters
///
/// - `args`: the parsed command line, supplied by `main`'s dispatch. Its single field `fasta` is
///   the reference to read; it must exist and be readable FASTA (plain or gzipped, per
///   `bwa_index`). It doubles as the index prefix, so the caller must have write permission in the
///   containing directory.
///
/// # Returns
///
/// `Ok(())` once every side file has been written. Errors from `build_index` (missing FASTA,
/// unwritable directory, malformed input) propagate unchanged; a failure can leave partially
/// written side files behind.
pub fn run(args: IndexArgs) -> anyhow::Result<()> {
    // Wall-clock origin for the one stderr progress line below. Not used for anything else.
    let t0 = Instant::now();
    // Defaulting the prefix to the FASTA path is bwa's behaviour, not just a convenience: it is
    // why a bare path can be passed to both `index` and `mem`.
    let prefix = args.prefix.clone().unwrap_or_else(|| args.fasta.clone());
    if args.meth {
        build_meth(&args, &prefix)?;
    } else if args.meth_only || args.keep_meth_fasta || args.force {
        anyhow::bail!("--meth-only, --keep-meth-fasta and --force require --meth");
    } else {
        bwa_index::build_index_with_prefix(&args.fasta, &prefix)?;
        copy_alt(&args.fasta, &prefix)?;
    }
    eprintln!(
        "[bwa-mem4 index] built index for {} in {:.3}s",
        args.fasta.display(),
        t0.elapsed().as_secs_f64()
    );
    // Optional minimizer indexes, after the bwa five so a failure here cannot leave those missing.
    for preset in resolve_mmi_presets(&args.mmi)? {
        let t = Instant::now();
        let path = crate::cmd_longread::mmi_path(&prefix, preset);
        crate::cmd_longread::build_mmi(preset, &args.fasta, &path)?;
        eprintln!(
            "[bwa-mem4 index] built {} in {:.3}s",
            path.display(),
            t.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

/// `index --meth`, as fg-labs/bwa-mem3 0.18's `meth_index_build`: the original reference (packed
/// only under `--meth-only`), the seed index `<prefix>.meth.*`, neither with `.0123`, the source `.alt`
/// copied beside a relocated prefix, and `<prefix>.meth.fa` removed unless `--keep-meth-fasta`.
/// An existing index file is an error unless `--force`, which removes the known ones first.
///
/// shortcut: the conversion is written as `<prefix>.meth.fa` rather than in a TMPDIR scratch, and
/// the fork's preflights (source aliases, symlinks, memory budget) are not ported; upgrade if a
/// user indexes into a directory that cannot hold one more copy of the reference.
fn build_meth(args: &IndexArgs, prefix: &std::path::Path) -> anyhow::Result<()> {
    let p = prefix.display().to_string();
    if p.is_empty() || p.ends_with('/') || p.ends_with(".meth") {
        anyhow::bail!("invalid methylation output prefix (must not end in .meth)");
    }
    let in_place = std::path::absolute(&args.fasta)? == std::path::absolute(prefix)?;
    let mut remove = Vec::new();
    for ext in [
        "amb",
        "ann",
        "pac",
        "bwt.2bit.64",
        "0123",
        "meth.amb",
        "meth.ann",
        "meth.pac",
        "meth.bwt.2bit.64",
        "meth.0123",
        "meth.fa",
        "alt",
    ] {
        let path = PathBuf::from(format!("{p}.{ext}"));
        // The source's own `.alt` is an input when the index is built in place.
        if !path.exists() || (ext == "alt" && in_place) {
            continue;
        }
        if !args.force {
            anyhow::bail!(
                "output exists: {}; use --force to replace known index artifacts",
                path.display()
            );
        }
        remove.push(path);
    }
    for path in remove {
        std::fs::remove_file(path)?;
    }
    // No `.0123` (as the fork, which writes it only on request): nothing loads it.
    bwa_index::build_index_parts(&args.fasta, prefix, false, !args.meth_only)?;
    let meth_prefix = PathBuf::from(format!("{p}.meth"));
    let meth_fa = PathBuf::from(format!("{p}.meth.fa"));
    bwa_index::write_meth_fasta(&args.fasta, &meth_fa)?;
    bwa_index::build_index_parts(&meth_fa, &meth_prefix, false, true)?;
    if !args.keep_meth_fasta {
        std::fs::remove_file(&meth_fa)?;
    }
    copy_alt(&args.fasta, prefix)?;
    Ok(())
}

/// Copy `<fasta>.alt` to `<prefix>.alt` when `-p` moved the index away from the FASTA: without it
/// a relocated index silently loses its ALT contigs. A missing source is fine (no ALT contigs);
/// any other failure is an error.
fn copy_alt(fasta: &std::path::Path, prefix: &std::path::Path) -> anyhow::Result<()> {
    if std::path::absolute(fasta)? == std::path::absolute(prefix)? {
        return Ok(());
    }
    let src = PathBuf::from(format!("{}.alt", fasta.display()));
    let dst = PathBuf::from(format!("{}.alt", prefix.display()));
    match std::fs::copy(&src, &dst) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound && src.symlink_metadata().is_err() => {
            Ok(())
        }
        Err(e) => Err(anyhow::anyhow!(
            "cannot copy {} to {}: {e}",
            src.display(),
            dst.display()
        )),
        Ok(_) => Ok(()),
    }
}

/// Expand the `--mmi` values into the presets to build.
///
/// # Parameters
/// - `values`: the raw `--mmi` arguments. `all` expands to every long-read preset `mem -x` can
///   route to; the names are the same ones `mem` reports.
///
/// # Returns
/// The presets to build, deduplicated and in a stable order, or an error naming the accepted values.
fn resolve_mmi_presets(values: &[String]) -> anyhow::Result<Vec<rammap::Preset>> {
    use rammap::Preset;
    let mut out: Vec<Preset> = Vec::new();
    let push = |p: Preset, out: &mut Vec<Preset>| {
        if !out.contains(&p) {
            out.push(p);
        }
    };
    for v in values {
        match v.as_str() {
            "all" => {
                push(Preset::MapOnt, &mut out);
                push(Preset::MapPb, &mut out);
            }
            "map-ont" | "ont2d" | "ont" => push(Preset::MapOnt, &mut out),
            "map-pb" | "pacbio" | "pbref" | "pb" => push(Preset::MapPb, &mut out),
            other => anyhow::bail!(
                "unknown --mmi preset '{other}': expected map-ont, map-pb or all \
                 (bwa's spellings ont2d, pacbio and pbref are accepted too)"
            ),
        }
    }
    Ok(out)
}
