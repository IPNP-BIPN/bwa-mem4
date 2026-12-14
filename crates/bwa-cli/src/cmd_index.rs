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

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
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
    /// With --meth, accepted for compatibility. Existing index files are never replaced.
    #[arg(long = "force")]
    pub force: bool,
}

/// CLI-only switches stay separate so embedders can keep constructing IndexArgs.
#[derive(Args)]
pub struct IndexCli {
    #[command(flatten)]
    args: IndexArgs,
    /// Disable CaPS-SA's bounded cache of long sequence matches, enabled by default
    /// to speed up indexing of repetitive references.
    #[cfg(feature = "capsa")]
    #[arg(long = "no-capsa-memoization", action = clap::ArgAction::SetFalse)]
    capsa_memoization: bool,
}

/// Build the index and report elapsed time on stderr.
///
/// One-shot and expensive: indexing a human genome takes minutes and tens of GB, but is done once
/// per reference and reused by every subsequent `mem` run. Writes several side files derived from
/// the FASTA path (the FM index itself, the packed 2-bit reference, and the contig dictionary);
/// `bwa_index::build_index` owns the exact names and formats, which are byte-compatible with
/// `bwa-mem2 index`. Existing index files require a fresh prefix, except that `--mmi` on a
/// complete ordinary index leaves it untouched and builds only the minimizer indexes.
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
    run_cli(IndexCli {
        args,
        #[cfg(feature = "capsa")]
        capsa_memoization: false,
    })
}

/// Run the index command with its CLI-specific options.
pub fn run_cli(cli: IndexCli) -> anyhow::Result<()> {
    let args = &cli.args;
    // Wall-clock origin for the one stderr progress line below. Not used for anything else.
    let t0 = Instant::now();
    // Defaulting the prefix to the FASTA path is bwa's behaviour, not just a convenience: it is
    // why a bare path can be passed to both `index` and `mem`.
    let prefix = args.prefix.clone().unwrap_or_else(|| args.fasta.clone());
    if args.meth {
        let name = prefix
            .to_str()
            .ok_or_else(|| anyhow::anyhow!("methylation output prefix is not valid UTF-8"))?;
        if name.is_empty() || name.ends_with('/') || name.ends_with(".meth") {
            anyhow::bail!("invalid methylation output prefix (must not end in .meth)");
        }
    } else if args.meth_only || args.keep_meth_fasta || args.force {
        anyhow::bail!("--meth-only, --keep-meth-fasta and --force require --meth");
    }

    let mmi_presets = resolve_mmi_presets(&args.mmi)?;
    if !mmi_presets.is_empty() && (args.fasta.to_str().is_none() || prefix.to_str().is_none()) {
        anyhow::bail!("MMI reference and index paths must be valid UTF-8");
    }
    let mmi_outputs: Vec<_> = mmi_presets
        .into_iter()
        .map(|preset| (preset, crate::cmd_longread::mmi_path(&prefix, preset)))
        .collect();
    for (_, path) in &mmi_outputs {
        check_mmi_destination(path).map_err(|error| {
            anyhow::anyhow!("cannot write MMI destination {}: {error}", path.display())
        })?;
    }
    // `index --mmi` on an already indexed reference only adds the minimizer indexes, as the README
    // documents. Anything short of a complete, idle ordinary index takes the normal path, which
    // refuses existing components.
    if !mmi_outputs.is_empty() && !args.meth && complete_ordinary_index(&args.fasta, &prefix)? {
        eprintln!(
            "[bwa-mem4 index] index files for {} exist; building only the MMI",
            prefix.display()
        );
    } else {
        build_core(&cli, &prefix)?;
        eprintln!(
            "[bwa-mem4 index] built index for {} in {:.3}s",
            args.fasta.display(),
            t0.elapsed().as_secs_f64()
        );
    }
    // Optional minimizer indexes, after the bwa five so a failure here cannot leave those missing.
    for (preset, path) in mmi_outputs {
        let t = Instant::now();
        crate::cmd_longread::build_mmi(preset, &args.fasta, &path)?;
        eprintln!(
            "[bwa-mem4 index] built {} in {:.3}s",
            path.display(),
            t.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

/// Whether `prefix` already holds every ordinary index file, its ALT sidecar if the FASTA has one,
/// and no build marker. A marker means a build is running or was killed, so its files are suspect.
fn complete_ordinary_index(fasta: &Path, prefix: &Path) -> anyhow::Result<bool> {
    // shortcut: a `.meth`-suffixed prefix reserves its parent's marker too; such prefixes keep the
    // normal refusal rather than resolving that pair here.
    if prefix
        .as_os_str()
        .as_encoded_bytes()
        .to_ascii_lowercase()
        .ends_with(b".meth")
    {
        return Ok(false);
    }
    for extension in ["b4lock", "meth.b4lock"] {
        if sibling(prefix, extension).symlink_metadata().is_ok() {
            return Ok(false);
        }
    }
    for extension in ["pac", "ann", "amb", "0123", "bwt.2bit.64"] {
        if !sibling(prefix, extension).is_file() {
            return Ok(false);
        }
    }
    Ok(relocated_alt(fasta, prefix, false)?.is_none())
}

/// Reserve the prefix and write the bwa index files (and, with `--meth`, the seed index).
fn build_core(cli: &IndexCli, prefix: &Path) -> anyhow::Result<()> {
    let args = &cli.args;
    let mut reservation = bwa_index::build::IndexBuildReservation::acquire(prefix)?;
    #[cfg(feature = "capsa")]
    reservation.set_capsa_memoization(cli.capsa_memoization);
    let alt = relocated_alt(&args.fasta, reservation.requested_prefix(), args.meth)?;
    let publish_alt = || match alt {
        Some((source, destination)) => copy_alt(&source, &destination),
        None => Ok(()),
    };
    if args.meth {
        reservation.build_methylation(
            &args.fasta,
            args.meth_only,
            args.keep_meth_fasta,
            publish_alt,
        )?;
    } else {
        reservation.build_requested(&args.fasta, true, true, publish_alt)?;
    }
    reservation.finish()?;
    Ok(())
}

fn append_alt(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(".alt");
    PathBuf::from(name)
}

/// Keep the existing sidecar selection. Reuse an identical regular destination left by a
/// failed build, and refuse a conflicting destination without modifying it.
fn relocated_alt(
    fasta: &Path,
    prefix: &Path,
    meth: bool,
) -> anyhow::Result<Option<(PathBuf, PathBuf)>> {
    let source = append_alt(fasta);
    let destination = append_alt(prefix);
    if std::path::absolute(&source)? == std::path::absolute(&destination)? {
        return Ok(None);
    }
    // A symlinked parent can be another spelling of the same in-place sidecar.
    if source.file_name() == destination.file_name()
        && std::fs::canonicalize(parent_dir(&source))?
            == std::fs::canonicalize(parent_dir(&destination))?
    {
        return Ok(None);
    }

    let present = match source.symlink_metadata() {
        Ok(_) => true,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
        Err(error) => return Err(error.into()),
    };
    if meth || present {
        match destination.symlink_metadata() {
            Ok(metadata)
                if present
                    && metadata.is_file()
                    && source.metadata()?.is_file()
                    && same_alt_contents(&source, &destination)? =>
            {
                return Ok(None);
            }
            Ok(_) => anyhow::bail!(
                "output exists: {}; use a fresh prefix",
                destination.display()
            ),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
    }
    Ok(present.then_some((source, destination)))
}

fn same_alt_contents(source: &Path, destination: &Path) -> std::io::Result<bool> {
    let mut source = BufReader::new(open_regular(source, false)?);
    let mut destination = BufReader::new(open_regular(destination, false)?);
    loop {
        let left = source.fill_buf()?;
        let right = destination.fill_buf()?;
        let len = left.len().min(right.len());
        if len == 0 {
            return Ok(left.is_empty() && right.is_empty());
        }
        if left[..len] != right[..len] {
            return Ok(false);
        }
        source.consume(len);
        destination.consume(len);
    }
}

fn parent_dir(path: &Path) -> &Path {
    path.parent()
        .filter(|dir| !dir.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

fn open_regular(path: &Path, write: bool) -> std::io::Result<std::fs::File> {
    let mut options = std::fs::OpenOptions::new();
    options.read(!write).write(write);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // A FIFO can replace a regular file between the path check and open.
        options.custom_flags(libc::O_NONBLOCK);
    }
    let file = options.open(path)?;
    if !file.metadata()?.is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("not a regular file: {}", path.display()),
        ));
    }
    Ok(file)
}

fn check_mmi_destination(path: &Path) -> std::io::Result<()> {
    match path.metadata() {
        Ok(metadata) if !metadata.is_file() => {
            return Err(std::io::Error::other("not a regular file"));
        }
        Ok(_) => {
            // Verify access without truncating an existing minimizer index.
            open_regular(path, true)?;
            return Ok(());
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error),
    }

    // The writer can create a missing symlink target if its parent is a directory.
    let mut target = path.to_owned();
    for _ in 0..=40 {
        match target.symlink_metadata() {
            Ok(metadata) if metadata.is_symlink() => {
                target = parent_dir(&target).join(std::fs::read_link(&target)?);
            }
            Ok(_) => {
                open_regular(&target, true)?;
                return Ok(());
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                let name = target
                    .as_os_str()
                    .as_encoded_bytes()
                    .rsplit(|&byte| byte == b'/' || (cfg!(windows) && byte == b'\\'))
                    .next();
                if matches!(name, None | Some(b"" | b"." | b"..")) {
                    return Err(std::io::Error::other("MMI destination names a directory"));
                }
                if parent_dir(&target).metadata()?.is_dir() {
                    return Ok(());
                }
                return Err(std::io::Error::new(
                    std::io::ErrorKind::NotADirectory,
                    format!(
                        "MMI destination parent is not a directory: {}",
                        target.display()
                    ),
                ));
            }
            Err(error) => return Err(error),
        }
    }
    Err(std::io::Error::other("too many MMI destination symlinks"))
}

fn copy_alt(source: &Path, destination: &Path) -> std::io::Result<()> {
    let metadata = source.metadata()?;
    if !metadata.is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("ALT source is not a regular file: {}", source.display()),
        ));
    }
    let mut input = open_regular(source, false)?;
    let mut staged = tempfile::NamedTempFile::new_in(parent_dir(destination))?;
    std::io::copy(&mut input, staged.as_file_mut())?;
    staged.as_file_mut().flush()?;
    let permissions = input.metadata()?.permissions();
    staged.as_file().set_permissions(permissions.clone())?;
    let published = staged
        .persist_noclobber(destination)
        .map_err(|error| error.error)?;
    // Windows tempfile normalizes file attributes before the rename.
    #[cfg(windows)]
    published.set_permissions(permissions)?;
    #[cfg(not(windows))]
    drop(published);
    Ok(())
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

fn sibling(prefix: &Path, extension: &str) -> PathBuf {
    let mut name = prefix.as_os_str().to_os_string();
    name.push(".");
    name.push(extension);
    PathBuf::from(name)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(label: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "bwa-{label}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ))
    }

    fn build_marker(prefix: &Path) -> PathBuf {
        sibling(prefix, "b4lock")
    }

    fn all_outputs(prefix: &Path) -> Vec<PathBuf> {
        let mut outputs = Vec::new();
        for extension in ["pac", "ann", "amb", "0123", "bwt.2bit.64"] {
            outputs.push(sibling(prefix, extension));
        }
        let meth_prefix = sibling(prefix, "meth");
        for extension in ["pac", "ann", "amb", "0123", "bwt.2bit.64"] {
            outputs.push(sibling(&meth_prefix, extension));
        }
        outputs.extend([sibling(prefix, "meth.fa"), sibling(prefix, "alt")]);
        outputs
    }

    #[test]
    fn force_is_a_noop_on_fresh_meth_prefix_but_never_overwrites() {
        let dir = temp_dir("force-no-clobber");
        std::fs::create_dir_all(&dir).unwrap();
        let fasta = dir.join("ref.fa");
        let prefix = dir.join("index");
        std::fs::write(&fasta, b">c\nACGT\n").unwrap();
        std::fs::write(sibling(&fasta, "alt"), b"legacy-sidecar\n").unwrap();
        let make_args = || IndexArgs {
            fasta: fasta.clone(),
            prefix: Some(prefix.clone()),
            mmi: Vec::new(),
            meth: true,
            meth_only: false,
            keep_meth_fasta: false,
            force: true,
        };
        run(make_args()).unwrap();
        let before: Vec<_> = all_outputs(&prefix)
            .into_iter()
            .filter(|path| path.exists())
            .map(|path| (path.clone(), std::fs::read(path).unwrap()))
            .collect();
        std::fs::write(sibling(&fasta, "alt"), b"new-sidecar\n").unwrap();
        let err = run(make_args()).unwrap_err().to_string();
        assert!(err.contains("output exists"), "{err}");
        for (path, bytes) in before {
            assert_eq!(std::fs::read(path).unwrap(), bytes);
        }
        assert!(!build_marker(&prefix).exists());
        assert!(!build_marker(&sibling(&prefix, "meth")).exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn stale_core_marker_blocks_alt_and_every_component() {
        let dir = temp_dir("stale-core-marker");
        std::fs::create_dir_all(&dir).unwrap();
        let fasta = dir.join("ref.fa");
        let prefix = dir.join("index");
        std::fs::write(&fasta, b">c\nACGT\n").unwrap();
        std::fs::write(sibling(&fasta, "alt"), b"c\n").unwrap();
        let marker = build_marker(&prefix);
        std::fs::write(&marker, b"pid=stale\n").unwrap();
        let err = run(IndexArgs {
            fasta,
            prefix: Some(prefix.clone()),
            mmi: Vec::new(),
            meth: true,
            meth_only: false,
            keep_meth_fasta: false,
            force: false,
        })
        .unwrap_err()
        .to_string();
        assert!(err.contains("index build marker exists"), "{err}");
        assert!(marker.exists());
        for output in all_outputs(&prefix) {
            assert!(!output.exists(), "unexpected output: {}", output.display());
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn existing_meth_component_or_marker_blocks_before_base_or_alt_output() {
        let root = temp_dir("existing-meth-artifact");
        for (case, existing) in ["pac", "b4lock"].into_iter().enumerate() {
            let dir = root.join(case.to_string());
            std::fs::create_dir_all(&dir).unwrap();
            let fasta = dir.join("ref.fa");
            let prefix = dir.join("index");
            std::fs::write(&fasta, b">c\nACGT\n").unwrap();
            std::fs::write(sibling(&fasta, "alt"), b"c\n").unwrap();
            let meth_prefix = sibling(&prefix, "meth");
            let existing = sibling(&meth_prefix, existing);
            std::fs::write(&existing, b"keep\n").unwrap();

            let err = run(IndexArgs {
                fasta,
                prefix: Some(prefix.clone()),
                mmi: Vec::new(),
                meth: true,
                meth_only: false,
                keep_meth_fasta: false,
                force: false,
            })
            .unwrap_err()
            .to_string();
            assert!(
                err.contains("output exists") || err.contains("index build marker exists"),
                "{err}"
            );
            assert_eq!(std::fs::read(&existing).unwrap(), b"keep\n");
            assert!(!sibling(&prefix, "alt").exists());
            for output in all_outputs(&prefix) {
                if output != existing {
                    assert!(!output.exists(), "unexpected output: {}", output.display());
                }
            }
            assert!(!build_marker(&prefix).exists());
        }
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn ordinary_relocated_build_copies_alt() {
        let dir = temp_dir("ordinary-relocated-alt");
        std::fs::create_dir_all(&dir).unwrap();
        let fasta = dir.join("ref.fa");
        let prefix = dir.join("index");
        std::fs::write(&fasta, b">c\nACGT\n").unwrap();
        std::fs::write(sibling(&fasta, "alt"), b"c\n").unwrap();

        run(IndexArgs {
            fasta,
            prefix: Some(prefix.clone()),
            mmi: Vec::new(),
            meth: false,
            meth_only: false,
            keep_meth_fasta: false,
            force: false,
        })
        .unwrap();

        assert_eq!(std::fs::read(sibling(&prefix, "alt")).unwrap(), b"c\n");
        assert!(sibling(&prefix, "bwt.2bit.64").exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn relocated_alt_is_never_replaced() {
        let dir = tempfile::tempdir().unwrap();
        let fasta = dir.path().join("ref.fa");
        let prefix = dir.path().join("index");
        let source = sibling(&fasta, "alt");
        let destination = sibling(&prefix, "alt");
        std::fs::write(&source, b"new\n").unwrap();

        std::fs::write(&destination, b"keep-before\n").unwrap();
        assert!(relocated_alt(&fasta, &prefix, false).is_err());
        assert_eq!(std::fs::read(&destination).unwrap(), b"keep-before\n");
        assert!(!sibling(&prefix, "pac").exists());

        std::fs::remove_file(&destination).unwrap();
        let (source, destination) = relocated_alt(&fasta, &prefix, false).unwrap().unwrap();
        std::fs::write(&destination, b"keep-late\n").unwrap();
        assert!(copy_alt(&source, &destination).is_err());
        assert_eq!(std::fs::read(&destination).unwrap(), b"keep-late\n");
    }

    #[test]
    fn retry_reuses_an_identical_relocated_alt() {
        for meth in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let fasta = dir.path().join("ref.fa");
            let prefix = dir.path().join("index");
            let source = sibling(&fasta, "alt");
            let destination = sibling(&prefix, "alt");
            std::fs::write(&fasta, b">c\nACGTACGT\n").unwrap();
            let alt = b"c\t0\n".repeat(5000);
            std::fs::write(&source, &alt).unwrap();

            // The first attempt published ALT and failed before creating its PAC.
            copy_alt(&source, &destination).unwrap();
            assert!(!sibling(&prefix, "pac").exists());
            assert!(relocated_alt(&fasta, &prefix, meth).unwrap().is_none());
            run(IndexArgs {
                fasta,
                prefix: Some(prefix.clone()),
                mmi: Vec::new(),
                meth,
                meth_only: false,
                keep_meth_fasta: false,
                force: false,
            })
            .unwrap();
            assert!(sibling(&prefix, "bwt.2bit.64").exists());
            assert_eq!(std::fs::read(&destination).unwrap(), alt);
        }
    }

    #[test]
    fn mmi_on_existing_index_builds_only_the_mmi() {
        let dir = tempfile::tempdir().unwrap();
        let fasta = dir.path().join("ref.fa");
        let mut reference = b">c\n".to_vec();
        reference.extend(b"ACGTTGCA".repeat(64));
        reference.push(b'\n');
        std::fs::write(&fasta, reference).unwrap();
        let args = |mmi: &[&str]| IndexArgs {
            fasta: fasta.clone(),
            prefix: None,
            mmi: mmi.iter().map(|m| m.to_string()).collect(),
            meth: false,
            meth_only: false,
            keep_meth_fasta: false,
            force: false,
        };
        run(args(&[])).unwrap();
        let core: Vec<_> = ["pac", "ann", "amb", "0123", "bwt.2bit.64"]
            .iter()
            .map(|ext| {
                let path = sibling(&fasta, ext);
                let bytes = std::fs::read(&path).unwrap();
                (path, bytes)
            })
            .collect();

        // Without --mmi a rebuild is still refused.
        let error = run(args(&[])).unwrap_err().to_string();
        assert!(error.contains("output exists"), "{error}");

        run(args(&["map-ont"])).unwrap();
        let mmi = crate::cmd_longread::mmi_path(&fasta, rammap::Preset::MapOnt);
        rammap::Aligner::from_index(mmi.to_str().unwrap(), rammap::Preset::MapOnt).unwrap();
        // Re-running rebuilds the MMI, which is how a failed MMI step is retried.
        run(args(&["map-ont"])).unwrap();
        for (path, bytes) in &core {
            assert_eq!(&std::fs::read(path).unwrap(), bytes, "{}", path.display());
        }

        // A marker (running or killed build) or a missing component keeps the refusal.
        std::fs::write(build_marker(&fasta), b"pid=1\n").unwrap();
        let error = run(args(&["map-ont"])).unwrap_err().to_string();
        assert!(error.contains("marker exists"), "{error}");
        std::fs::remove_file(build_marker(&fasta)).unwrap();
        std::fs::remove_file(sibling(&fasta, "0123")).unwrap();
        let error = run(args(&["map-ont"])).unwrap_err().to_string();
        assert!(error.contains("output exists"), "{error}");
    }

    #[test]
    fn invalid_mmi_destination_leaves_no_core_and_allows_retry() {
        let dir = tempfile::tempdir().unwrap();
        let fasta = dir.path().join("ref.fa");
        let prefix = dir.path().join("index");
        let mut reference = b">c\n".to_vec();
        reference.extend(b"ACGT".repeat(64));
        reference.push(b'\n');
        std::fs::write(&fasta, reference).unwrap();
        let path = crate::cmd_longread::mmi_path(&prefix, rammap::Preset::MapOnt);
        std::fs::create_dir(&path).unwrap();
        let args = || IndexArgs {
            fasta: fasta.clone(),
            prefix: Some(prefix.clone()),
            mmi: vec!["map-ont".into()],
            meth: false,
            meth_only: false,
            keep_meth_fasta: false,
            force: false,
        };
        assert!(run(args())
            .unwrap_err()
            .to_string()
            .contains("MMI destination"));
        assert!(all_outputs(&prefix).iter().all(|output| !output.exists()));
        assert!(!build_marker(&prefix).exists());
        assert!(path.is_dir());
        std::fs::remove_dir(&path).unwrap();

        // Existing regular files can also fail at save time. Test real access so this works
        // under privileged test runners that can still write a read-only Unix file.
        std::fs::write(&path, b"preserve until save").unwrap();
        let permissions = path.metadata().unwrap().permissions();
        let mut read_only = permissions.clone();
        read_only.set_readonly(true);
        std::fs::set_permissions(&path, read_only).unwrap();
        if std::fs::OpenOptions::new().write(true).open(&path).is_err() {
            let error = run(args()).unwrap_err().to_string();
            assert!(error.contains("cannot write MMI destination"), "{error}");
            assert!(all_outputs(&prefix).iter().all(|output| !output.exists()));
            assert_eq!(std::fs::read(&path).unwrap(), b"preserve until save");
        }
        std::fs::set_permissions(&path, permissions).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;

            std::fs::remove_file(&path).unwrap();
            for target in ["missing/output.mmi", "valid.mmi/", "missing/."] {
                symlink(target, &path).unwrap();
                let error = run(args()).unwrap_err().to_string();
                assert!(error.contains("cannot write MMI destination"), "{error}");
                assert!(all_outputs(&prefix).iter().all(|output| !output.exists()));
                std::fs::remove_file(&path).unwrap();
            }
            symlink("valid.mmi", &path).unwrap();
        }
        run(args()).unwrap();
        rammap::Aligner::from_index(path.to_str().unwrap(), rammap::Preset::MapOnt).unwrap();
        assert!(sibling(&prefix, "bwt.2bit.64").exists());
    }

    #[test]
    fn setup_errors_leave_a_retryable_prefix() {
        let dir = tempfile::tempdir().unwrap();
        let fasta = dir.path().join("ref.fa");
        let prefix = dir.path().join("index");
        let alt = sibling(&fasta, "alt");
        std::fs::write(&fasta, b">c\nACGT\n").unwrap();
        std::fs::create_dir(&alt).unwrap();
        let args = || IndexArgs {
            fasta: fasta.clone(),
            prefix: Some(prefix.clone()),
            mmi: Vec::new(),
            meth: true,
            meth_only: false,
            keep_meth_fasta: false,
            force: false,
        };
        assert!(run(IndexArgs {
            mmi: vec!["invalid".into()],
            ..args()
        })
        .unwrap_err()
        .to_string()
        .contains("unknown --mmi preset"));
        assert!(!sibling(&prefix, "pac").exists());
        assert!(run(args()).is_err());
        assert!(!sibling(&prefix, "pac").exists());
        assert!(!sibling(&prefix, "b4lock").exists());
        std::fs::remove_dir(&alt).unwrap();
        std::fs::write(&alt, b"c\n").unwrap();
        run(args()).unwrap();
        assert_eq!(std::fs::read(sibling(&prefix, "alt")).unwrap(), b"c\n");
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_in_place_alt_is_not_treated_as_a_destination() {
        use std::os::unix::fs::symlink;

        let dir = temp_dir("symlinked-in-place-alt");
        let real = dir.join("real");
        let alias = dir.join("alias");
        std::fs::create_dir_all(&real).unwrap();
        symlink(&real, &alias).unwrap();
        let fasta = real.join("ref.fa");
        let prefix = alias.join("ref.fa");
        std::fs::write(&fasta, b">c\nACGT\n").unwrap();
        std::fs::write(sibling(&fasta, "alt"), b"c\n").unwrap();

        run(IndexArgs {
            fasta,
            prefix: Some(prefix.clone()),
            mmi: Vec::new(),
            meth: false,
            meth_only: false,
            keep_meth_fasta: false,
            force: false,
        })
        .unwrap();

        assert_eq!(std::fs::read(sibling(&prefix, "alt")).unwrap(), b"c\n");
        assert!(sibling(&prefix, "bwt.2bit.64").exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
