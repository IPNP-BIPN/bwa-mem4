//! What the binary does when it is handed something wrong, or asked for something it cannot honour.
//! Each of these used to panic, abort, or quietly write the wrong thing, so what matters is the exit
//! code and that the message names the cause.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

/// `testdata/tiny/tiny.fa`, which is also the prefix of the committed index.
fn tiny() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tiny/tiny.fa")
}

/// A fresh directory holding one read taken from the reference.
fn scratch(name: &str) -> (PathBuf, PathBuf) {
    let dir = std::env::temp_dir().join(format!("bwa4_bad_{name}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let fa = std::fs::read_to_string(tiny()).unwrap();
    let seq: String = fa.lines().skip(1).collect();
    let fq = dir.join("r.fq");
    let read = &seq[1000..1150];
    std::fs::write(&fq, format!("@r\n{read}\n+\n{}\n", "I".repeat(150))).unwrap();
    (dir, fq)
}

fn mem(args: &[&std::ffi::OsStr]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_bwa-mem4"))
        .arg("mem")
        .args(args)
        .output()
        .unwrap()
}

fn mem_with_stdin(args: &[&std::ffi::OsStr], input: &[u8]) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_bwa-mem4"))
        .arg("mem")
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(input).unwrap();
    child.wait_with_output().unwrap()
}

/// Exited with an error that mentions `needle`, rather than a panic or a signal.
fn assert_refused(out: &Output, needle: &str) {
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{err}");
    assert!(err.contains(needle), "wanted {needle:?} in:\n{err}");
    assert!(!err.contains("panicked"), "{err}");
}

/// Run `mem` with two paths that already refer to the same file and prove refusal is non-destructive.
fn assert_output_alias_refused(
    output: &Path,
    reads: &Path,
    prefix: &Path,
    extra: &[&std::ffi::OsStr],
) {
    let before = std::fs::read(reads).unwrap();
    let mut args = Vec::with_capacity(extra.len() + 4);
    args.extend_from_slice(extra);
    args.extend_from_slice(&[
        "-o".as_ref(),
        output.as_os_str(),
        prefix.as_os_str(),
        reads.as_os_str(),
    ]);
    let out = mem(&args);
    assert_refused(&out, "same file as the reads input");
    assert_eq!(std::fs::read(reads).unwrap(), before, "reads were changed");
}

/// A copy of the tiny index under `dir/t`, for a test to damage.
fn copy_index(dir: &Path) -> PathBuf {
    let prefix = dir.join("t");
    for ext in ["amb", "ann", "pac", "0123", "bwt.2bit.64"] {
        let from = format!("{}.{ext}", tiny().display());
        std::fs::copy(from, format!("{}.{ext}", prefix.display())).unwrap();
    }
    prefix
}

#[test]
fn paired_input_refuses_duplicate_stdin_before_output() {
    let (dir, r1) = scratch("duplicate_stdin");
    let prefix = tiny();
    let output = dir.join("output.sam");
    std::fs::write(&output, b"sentinel").unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_bwa-mem4"))
        .arg("mem")
        .args([
            "-o".as_ref(),
            output.as_os_str(),
            prefix.as_os_str(),
            "-".as_ref(),
            "-".as_ref(),
        ])
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert_refused(&out, "R1 and R2 refer to the same file");
    assert_eq!(std::fs::read(&output).unwrap(), b"sentinel");

    // One stdin stream and one distinct regular file remain valid paired inputs.
    let reads = std::fs::read(&r1).unwrap();
    let out = mem_with_stdin(&[prefix.as_os_str(), "-".as_ref(), r1.as_os_str()], &reads);
    assert!(out.status.success(), "{:?}", out.stderr);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(
        stdout.lines().filter(|line| !line.starts_with('@')).count(),
        2
    );
    std::fs::remove_dir_all(dir).unwrap();
}

#[cfg(unix)]
#[test]
fn paired_input_refuses_duplicate_fifo_and_symlink_before_output() {
    use std::os::unix::fs::symlink;
    let dir = tempfile::tempdir().unwrap();
    let fifo = dir.path().join("reads.fq");
    make_fifo(&fifo);
    let alias = dir.path().join("alias.fq");
    symlink(&fifo, &alias).unwrap();
    let (input, _writer) = open_fifo_control(&fifo);
    for (r1, r2, stdin) in [
        (fifo.as_path(), fifo.as_path(), Stdio::null()),
        (fifo.as_path(), alias.as_path(), Stdio::null()),
        (Path::new("-"), alias.as_path(), Stdio::from(input)),
    ] {
        assert_same_mate_refused(dir.path(), r1, r2, stdin);
    }
}

#[cfg(unix)]
fn make_fifo(path: &Path) {
    use std::os::unix::ffi::OsStrExt;
    let c_path = std::ffi::CString::new(path.as_os_str().as_bytes()).unwrap();
    // SAFETY: c_path is NUL-terminated and remains live for the call.
    assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);
}

#[cfg(unix)]
fn open_fifo_control(path: &Path) -> (std::fs::File, std::fs::File) {
    use std::os::unix::fs::OpenOptionsExt;
    // Open the read end without waiting for a writer, then keep a writer alive for the test.
    let input = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NONBLOCK)
        .open(path)
        .unwrap();
    let writer = std::fs::OpenOptions::new().write(true).open(path).unwrap();
    (input, writer)
}

#[cfg(unix)]
fn assert_same_mate_refused(dir: &Path, r1: &Path, r2: &Path, stdin: Stdio) {
    let prefix = tiny();
    let output = dir.join("output.sam");
    std::fs::write(&output, b"sentinel").unwrap();
    let child = Command::new(env!("CARGO_BIN_EXE_bwa-mem4"))
        .arg("mem")
        .args([
            "-o".as_ref(),
            output.as_os_str(),
            prefix.as_os_str(),
            r1.as_os_str(),
            r2.as_os_str(),
        ])
        .stdin(stdin)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let out = wait_for_input_error(child);
    assert_refused(&out, "R1 and R2 refer to the same file");
    assert_eq!(std::fs::read(&output).unwrap(), b"sentinel");
}

#[cfg(unix)]
fn wait_for_input_error(mut child: std::process::Child) -> Output {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while child.try_wait().unwrap().is_none() {
        if std::time::Instant::now() >= deadline {
            let _ = child.kill();
            child.wait().unwrap();
            panic!("mate input blocked instead of being rejected");
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    child.wait_with_output().unwrap()
}

#[cfg(unix)]
#[test]
fn paired_input_refuses_stdin_alias_of_regular_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("reads.fq");
    std::fs::write(&path, b"@r\nACGT\n+\nIIII\n").unwrap();
    for (r1, r2) in [
        (Path::new("-"), path.as_path()),
        (path.as_path(), Path::new("-")),
    ] {
        let stdin = Stdio::from(std::fs::File::open(&path).unwrap());
        assert_same_mate_refused(dir.path(), r1, r2, stdin);
    }
    let distinct = dir.path().join("distinct.fq");
    std::fs::copy(&path, &distinct).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_bwa-mem4"))
        .arg("mem")
        .arg(tiny())
        .arg("-")
        .arg(path)
        .stdin(std::fs::File::open(distinct).unwrap())
        .output()
        .unwrap();
    assert!(out.status.success(), "{:?}", out.stderr);
    assert_eq!(
        out.stdout
            .split(|&byte| byte == b'\n')
            .filter(|line| !line.is_empty() && line[0] != b'@')
            .count(),
        2
    );
}

#[cfg(unix)]
#[test]
fn paired_r1_label_error_returns_before_reading_underfilled_r2() {
    let dir = tempfile::tempdir().unwrap();
    let r1 = dir.path().join("r1.fq");
    let r2 = dir.path().join("r2.fq");
    std::fs::write(&r1, b"@r/2\nACGT\n+\nIIII\n").unwrap();
    make_fifo(&r2);
    let (_input, mut writer) = open_fifo_control(&r2);
    writer.write_all(b"@r/2\nACGT\n+\nIIII\n").unwrap();
    let child = Command::new(env!("CARGO_BIN_EXE_bwa-mem4"))
        .arg("mem")
        .arg(tiny())
        .args([r1, r2])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let out = wait_for_input_error(child);
    assert_refused(&out, "incorrect explicit mate label for input R1");
    assert!(out
        .stdout
        .split(|&byte| byte == b'\n')
        .all(|line| line.is_empty() || line[0] == b'@'));
}

#[cfg(unix)]
#[test]
fn paired_fifo_label_error_returns_before_writer_eof() {
    use std::os::unix::fs::OpenOptionsExt;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{mpsc, Arc};
    use std::time::{Duration, Instant};

    let (dir, _) = scratch("fifo_label_error");
    let paths = [dir.join("r1.fq"), dir.join("r2.fq")];
    for path in &paths {
        make_fifo(path);
    }
    let mut child = Command::new(env!("CARGO_BIN_EXE_bwa-mem4"))
        .arg("mem")
        .args(["-t", "2"])
        .args([
            tiny().as_os_str(),
            paths[0].as_os_str(),
            paths[1].as_os_str(),
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    let release = Arc::new(AtomicBool::new(false));
    let (ready_tx, ready_rx) = mpsc::channel();
    let writers: Vec<_> = paths
        .into_iter()
        .enumerate()
        .map(|(index, path)| {
            let release = Arc::clone(&release);
            let ready_tx = ready_tx.clone();
            std::thread::spawn(move || {
                let deadline = Instant::now() + Duration::from_secs(10);
                let mut file = loop {
                    match std::fs::OpenOptions::new()
                        .write(true)
                        .custom_flags(libc::O_NONBLOCK)
                        .open(&path)
                    {
                        Ok(file) => break file,
                        Err(e)
                            if e.raw_os_error() == Some(libc::ENXIO)
                                && Instant::now() < deadline =>
                        {
                            std::thread::sleep(Duration::from_millis(10));
                        }
                        Err(e) => panic!("FIFO writer open failed: {e}"),
                    }
                };
                // Fill more than one chunk so the first can be published while the FIFO stays
                // open. An early BrokenPipe means the command already exited as intended.
                'records: for i in 0..4097 {
                    let label = if index == 1 && i == 0 { 1 } else { index + 1 };
                    let record = format!(
                        "@r{i}/{label}\n{}\n+\n{}\n",
                        "A".repeat(150),
                        "I".repeat(150)
                    );
                    let mut data = record.as_bytes();
                    while !data.is_empty() {
                        match file.write(data) {
                            Ok(n) => data = &data[n..],
                            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                                std::thread::sleep(Duration::from_millis(1));
                            }
                            Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => {
                                break 'records;
                            }
                            Err(e) => panic!("FIFO writer failed: {e}"),
                        }
                    }
                }
                ready_tx.send(()).unwrap();
                while !release.load(Ordering::Acquire) {
                    std::thread::sleep(Duration::from_millis(10));
                }
            })
        })
        .collect();
    let prepared = (0..2).all(|_| ready_rx.recv_timeout(Duration::from_secs(15)).is_ok());
    if !prepared {
        release.store(true, Ordering::Release);
        if child.try_wait().unwrap().is_none() {
            child.kill().unwrap();
        }
        child.wait().unwrap();
        for writer in writers {
            let _ = writer.join();
        }
        panic!("FIFO writers could not deliver the first chunk");
    }
    let deadline = Instant::now() + Duration::from_secs(15);
    let exited = loop {
        if child.try_wait().unwrap().is_some() {
            break true;
        }
        if Instant::now() >= deadline {
            break false;
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    release.store(true, Ordering::Release);
    for writer in writers {
        writer.join().unwrap();
    }
    if !exited && child.try_wait().unwrap().is_none() {
        child.kill().unwrap();
    }
    let out = child.wait_with_output().unwrap();
    assert!(exited, "validation waited for FIFO writer EOF");
    assert_refused(&out, "incorrect explicit mate label");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(
        stdout.lines().filter(|line| !line.starts_with('@')).count(),
        0
    );
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn paired_input_refuses_file_aliases() {
    let (dir, r1) = scratch("mate_alias");
    let link = dir.join("hardlink.fq");
    std::fs::hard_link(&r1, &link).unwrap();
    let prefix = tiny();
    let output = dir.join("output.sam");
    std::fs::write(&output, b"sentinel").unwrap();
    for r2 in [&r1, &link] {
        let out = mem(&[
            "-o".as_ref(),
            output.as_os_str(),
            prefix.as_os_str(),
            r1.as_os_str(),
            r2.as_os_str(),
        ]);
        assert_refused(&out, "R1 and R2 refer to the same file");
        assert_eq!(std::fs::read(&output).unwrap(), b"sentinel");
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn paired_input_checks_explicit_roles_without_requiring_labels() {
    let (dir, r1) = scratch("mate_labels");
    let r2 = dir.join("mate.fq");
    let [read1, read2] = mate_role_reads();
    let prefix = tiny();
    for (first, second, accepted) in [
        ("r/1", "r/2", true),
        ("r 1:N:0:ACGT+TGCA", "r 2:Y:0:", true),
        ("r", "r", true),
        ("r/3 2:other", "r/3", true),
        ("r/1", "r", true),
        ("r/2", "r/1", false),
        ("r/1", "r/1", false),
        ("r 2:N:0:1", "r 1:N:0:1", false),
        ("r", "r 1:N:0:1", false),
        ("r/1 2:N:0:1", "r/2", false),
    ] {
        std::fs::write(&r1, read1.replacen("@r", &format!("@{first}"), 1)).unwrap();
        std::fs::write(&r2, read2.replacen("@r", &format!("@{second}"), 1)).unwrap();
        let out = mem(&[prefix.as_os_str(), r1.as_os_str(), r2.as_os_str()]);
        let stdout = String::from_utf8_lossy(&out.stdout);
        let records: Vec<_> = stdout
            .lines()
            .filter(|line| !line.starts_with('@'))
            .collect();
        if accepted {
            assert!(out.status.success(), "{first}, {second}: {:?}", out.stderr);
            assert_sam_mate_roles(&records);
        } else {
            assert_refused(&out, "incorrect explicit mate label");
            assert!(records.is_empty());
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn interleaved_input_checks_explicit_roles_without_requiring_labels() {
    let (dir, reads) = scratch("interleaved_mate_labels");
    let [read1, read2] = mate_role_reads();
    let prefix = tiny();
    for (first, second, accepted) in [
        ("r/1", "r/2", true),
        ("r 1:N:0:ACGT", "r 2:N:0:ACGT", true),
        ("r", "r", true),
        ("r/1", "r", true),
        ("r/3 2:other", "r/3", true),
        ("r/2", "r/1", false),
        ("r/1", "r/1", false),
        ("r 2:N:0:ACGT", "r 1:N:0:ACGT", false),
        ("r", "r 1:N:0:ACGT", false),
        ("r/1 2:N:0:ACGT", "r/2", false),
    ] {
        let pair = format!(
            "{}{}",
            read1.replacen("@r", &format!("@{first}"), 1),
            read2.replacen("@r", &format!("@{second}"), 1)
        );
        std::fs::write(&reads, pair).unwrap();
        let out = mem(&["-p".as_ref(), prefix.as_os_str(), reads.as_os_str()]);
        let stdout = String::from_utf8_lossy(&out.stdout);
        let records: Vec<_> = stdout
            .lines()
            .filter(|line| !line.starts_with('@'))
            .collect();
        if accepted {
            assert!(out.status.success(), "{first}, {second}: {:?}", out.stderr);
            assert_sam_mate_roles(&records);
        } else {
            assert_refused(&out, "incorrect explicit mate label");
            assert!(records.is_empty());
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

/// Distinct inward-facing mates with known zero-based starts on the tiny reference.
fn mate_role_reads() -> [String; 2] {
    use bwa_core::dna::{comp2, nt4};

    let fasta = std::fs::read_to_string(tiny()).unwrap();
    let reference: String = fasta.lines().skip(1).collect();
    let first = &reference[1000..1150];
    let second: String = reference[1350..1500]
        .bytes()
        .rev()
        .map(|base| char::from(b"ACGTN"[usize::from(comp2(nt4(base)))]))
        .collect();
    assert_ne!(first, second);
    let quality = "I".repeat(150);
    [
        format!("@r\n{first}\n+\n{quality}\n"),
        format!("@r\n{second}\n+\n{quality}\n"),
    ]
}

fn assert_sam_mate_roles(records: &[&str]) {
    assert_eq!(records.len(), 2);
    // Positions distinguish the mates even when their normalized QNAMEs are identical.
    for (record, (role, position)) in records.iter().zip([(0x40, "1001"), (0x80, "1351")]) {
        let fields: Vec<_> = record.split('\t').collect();
        assert_eq!(fields[0], "r");
        let flag: u16 = fields[1].parse().unwrap();
        assert_eq!(flag & (0x1 | 0x4 | 0x40 | 0x80), 0x1 | role, "{record}");
        assert_eq!(fields[3], position, "{record}");
    }
}

#[test]
fn embedded_and_cli_reader_start_produce_the_same_records() {
    use bwa_mem4::cmd_mem::{run, MemArgs};

    let (dir, single) = scratch("embedded_reader_start");
    let prefix = copy_index(&dir);
    let sidecar = prefix.with_extension("alt");
    let sidecar_bytes = b"20:2000000-2200000\t0\n";
    std::fs::write(&sidecar, sidecar_bytes).unwrap();
    let mate = dir.join("mate.fq");
    let first = std::fs::read_to_string(&single).unwrap();
    let pair_first = dir.join("pair-first.fq");
    std::fs::write(&pair_first, first.replace("@r\n", "@r/1\n")).unwrap();
    std::fs::write(&mate, first.replace("@r\n", "@r/2\n")).unwrap();
    let interleaved = dir.join("interleaved.fq");
    std::fs::write(
        &interleaved,
        std::fs::read_to_string(&pair_first).unwrap() + &std::fs::read_to_string(&mate).unwrap(),
    )
    .unwrap();

    for (name, reads, reads2, smart_pairing, ignore_alt) in [
        ("single", single.as_path(), None, false, false),
        (
            "paired",
            pair_first.as_path(),
            Some(mate.as_path()),
            false,
            false,
        ),
        ("interleaved", interleaved.as_path(), None, true, true),
    ] {
        let cli_output = dir.join(format!("{name}-cli.sam"));
        let embedded_output = dir.join(format!("{name}-embedded.sam"));
        let mut command = Command::new(env!("CARGO_BIN_EXE_bwa-mem4"));
        command.args(["mem", "-t", "1", "-K", "300", "-o"]);
        command.arg(&cli_output);
        if smart_pairing {
            command.arg("-p");
        }
        if ignore_alt {
            command.arg("-j");
        }
        command.arg(&prefix).arg(reads);
        if let Some(reads2) = reads2 {
            command.arg(reads2);
        }
        let cli = command.output().unwrap();
        assert!(
            cli.status.success(),
            "{}",
            String::from_utf8_lossy(&cli.stderr)
        );

        let args = MemArgs {
            index_prefix: prefix.clone(),
            reads: reads.to_path_buf(),
            reads2: reads2.map(Path::to_path_buf),
            smart_pairing,
            ignore_alt,
            output: Some(embedded_output.clone()),
            threads: 1,
            k_batch: Some(300),
            ..MemArgs::default()
        };
        run(args, &["bwa-mem4".into(), "mem".into()]).unwrap();
        let records = |path: &Path| {
            std::fs::read_to_string(path)
                .unwrap()
                .lines()
                .filter(|line| !line.starts_with("@PG\t"))
                .map(str::to_owned)
                .collect::<Vec<_>>()
        };
        let cli_records = records(&cli_output);
        assert_eq!(cli_records, records(&embedded_output), "{name}");
        assert_eq!(
            cli_records
                .iter()
                .filter(|line| !line.starts_with('@'))
                .count(),
            if name == "single" { 1 } else { 2 },
            "{name}"
        );
        assert_eq!(std::fs::read(&sidecar).unwrap(), sidecar_bytes);
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Keep only the first `len` bytes of one index file.
fn truncate(prefix: &Path, ext: &str, len: usize) {
    let path = format!("{}.{ext}", prefix.display());
    let bytes = std::fs::read(&path).unwrap();
    std::fs::write(&path, &bytes[..len]).unwrap();
}

#[test]
fn index_and_alt_failures_do_not_touch_output_paths() {
    let (dir, fq) = scratch("index_output");
    let prefix = copy_index(&dir);
    let sentinel = b"existing output must survive\n";

    // A present but unreadable sidecar is fatal unless `-j` was requested. Neither a plain nor a
    // BGZF destination may be created or truncated before that validation completes.
    std::fs::create_dir(format!("{}.alt", prefix.display())).unwrap();
    for name in ["existing.sam", "existing.sam.gz"] {
        let path = dir.join(name);
        std::fs::write(&path, sentinel).unwrap();
        let out = mem(&[
            "-o".as_ref(),
            path.as_os_str(),
            prefix.as_os_str(),
            fq.as_os_str(),
        ]);
        assert_refused(&out, ".alt: cannot read:");
        assert_eq!(std::fs::read(&path).unwrap(), sentinel, "{name}");
    }
    let absent = dir.join("absent.sam");
    let out = mem(&[
        "-o".as_ref(),
        absent.as_os_str(),
        prefix.as_os_str(),
        fq.as_os_str(),
    ]);
    assert_refused(&out, ".alt: cannot read:");
    assert!(
        !absent.exists(),
        "a refused run created {}",
        absent.display()
    );

    // `-j` bypasses the sidecar entirely and therefore still produces the requested output.
    let ignored = dir.join("ignored.sam");
    let out = mem(&[
        "-j".as_ref(),
        "-o".as_ref(),
        ignored.as_os_str(),
        prefix.as_os_str(),
        fq.as_os_str(),
    ]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let sam = std::fs::read_to_string(ignored).unwrap();
    assert!(sam.lines().any(|line| line.starts_with("@SQ\t")));
    assert!(sam.lines().any(|line| {
        let mut fields = line.split('\t');
        fields.next() == Some("r")
            && fields
                .next()
                .and_then(|f| f.parse::<u16>().ok())
                .is_some_and(|flag| flag & 4 == 0)
    }));

    // The ordering applies to every index validation failure, not only the new ALT error.
    std::fs::remove_dir(format!("{}.alt", prefix.display())).unwrap();
    truncate(&prefix, "bwt.2bit.64", 10);
    let damaged = dir.join("damaged.sam");
    std::fs::write(&damaged, sentinel).unwrap();
    let out = mem(&[
        "-o".as_ref(),
        damaged.as_os_str(),
        prefix.as_os_str(),
        fq.as_os_str(),
    ]);
    assert_refused(&out, ".bwt.2bit.64 is only 10 bytes");
    assert_eq!(std::fs::read(&damaged).unwrap(), sentinel);

    std::fs::remove_dir_all(&dir).ok();
}

#[cfg(any(unix, windows))]
#[test]
fn output_aliases_to_active_index_files_are_refused() {
    let (dir, fq) = scratch("protected_index_outputs");
    let prefix = copy_index(&dir);

    for ext in ["pac", "ann"] {
        let input = prefix.with_extension(ext);
        let before = std::fs::read(&input).unwrap();
        let alias = dir.join(format!("index-{ext}.sam"));
        std::fs::hard_link(&input, &alias).unwrap();
        let out = mem(&[
            "-o".as_ref(),
            alias.as_os_str(),
            prefix.as_os_str(),
            fq.as_os_str(),
        ]);
        assert_refused(&out, "same file as index input");
        assert_eq!(std::fs::read(&input).unwrap(), before);
    }

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn missing_active_alt_is_not_created_as_output() {
    let (dir, fq) = scratch("missing_alt_output");
    let prefix = copy_index(&dir);
    let alt = prefix.with_extension("alt");
    #[cfg(unix)]
    let linked_alt = {
        let linked_parent = dir.join("linked-parent");
        std::os::unix::fs::symlink(&dir, &linked_parent).unwrap();
        linked_parent.join(alt.file_name().unwrap())
    };
    for output in [
        &alt,
        #[cfg(unix)]
        &linked_alt,
    ] {
        let out = mem(&[
            "-o".as_ref(),
            output.as_os_str(),
            prefix.as_os_str(),
            fq.as_os_str(),
        ]);
        assert_refused(&out, "reserved ALT sidecar");
        assert!(!alt.exists());
    }

    let sidecar = b"20:2000000-2200000\t0\n";
    std::fs::write(&alt, sidecar).unwrap();
    for (extra, is_alt) in [(&[][..], true), (&["-j".as_ref()][..], false)] {
        let out = mem(&[extra, &[prefix.as_os_str(), fq.as_os_str()]].concat());
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let sam = String::from_utf8(out.stdout).unwrap();
        assert_eq!(
            sam.lines()
                .any(|line| line.starts_with("@SQ\t") && line.ends_with("\tAH:*")),
            is_alt
        );
        assert!(sam
            .lines()
            .any(|line| line.starts_with("r\t") && line.contains("\t150M\t")));
        assert_eq!(std::fs::read(&alt).unwrap(), sidecar);
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[cfg(unix)]
#[test]
fn missing_active_alt_reserves_both_final_symlink_targets() {
    use std::os::unix::fs::symlink;

    let (dir, fq) = scratch("missing_alt_final_links");
    let prefix = copy_index(&dir);
    let alt = prefix.with_extension("alt");
    let first = dir.join("out.sam");
    let second = dir.join("hop.sam");
    let relocated = dir.join("relocated.alt");
    symlink("hop.sam", &first).unwrap();
    symlink("t.alt", &second).unwrap();
    let run = |output: &Path| {
        mem(&[
            "-o".as_ref(),
            output.as_os_str(),
            prefix.as_os_str(),
            fq.as_os_str(),
        ])
    };
    assert_refused(&run(&first), "reserved ALT sidecar");
    assert!(!alt.try_exists().unwrap());

    symlink("relocated.alt", &alt).unwrap();
    assert_refused(&run(&relocated), "reserved ALT sidecar");
    assert_refused(&run(&first), "reserved ALT sidecar");
    assert!(!relocated.try_exists().unwrap());

    // A dangling destination that names a different file remains usable.
    let unrelated = dir.join("unrelated.sam");
    symlink("result.sam", &unrelated).unwrap();
    let out = run(&unrelated);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(!relocated.try_exists().unwrap());
    assert!(std::fs::read_to_string(dir.join("result.sam"))
        .unwrap()
        .contains("150M"));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[cfg(any(windows, target_os = "linux", target_os = "macos"))]
#[test]
fn missing_alt_case_variant_follows_directory_mode() {
    let (dir, fq) = scratch("missing_alt_case_variant");
    let prefix = copy_index(&dir);
    let alt = prefix.with_extension("alt");
    let alternate = dir.join("T.ALT");
    // Measure the directory's actual lookup behavior using the existing lowercase ANN file.
    let ignores_case = dir.join("T.ANN").try_exists().unwrap();
    let args = [
        "-o".as_ref(),
        alternate.as_os_str(),
        prefix.as_os_str(),
        fq.as_os_str(),
    ];
    let out = mem(&args);
    if ignores_case {
        assert_refused(&out, "reserved ALT sidecar");
        assert!(!alt.try_exists().unwrap());
        assert!(!alternate.try_exists().unwrap());

        let ignore_alt = mem(&["-j".as_ref(), args[0], args[1], args[2], args[3]]);
        assert!(
            ignore_alt.status.success(),
            "{}",
            String::from_utf8_lossy(&ignore_alt.stderr)
        );
        assert!(alt.is_file());
    } else {
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(!alt.try_exists().unwrap());
    }
    assert!(alternate.is_file());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[cfg(windows)]
#[test]
fn missing_alt_reservation_follows_win32_final_name_normalization() {
    let (dir, fq) = scratch("missing_alt_win32_names");
    let prefix = copy_index(&dir);
    let alt = prefix.with_extension("alt");
    let run = |output: &Path| {
        mem(&[
            "-o".as_ref(),
            output.as_os_str(),
            prefix.as_os_str(),
            fq.as_os_str(),
        ])
    };
    for name in [
        "t.alt.",
        "t.alt ",
        "t.alt. ",
        "t.alt::$DATA",
        "t.alt:payload",
    ] {
        assert_refused(&run(&dir.join(name)), "reserved ALT sidecar");
        assert!(!alt.try_exists().unwrap());
    }
    let absolute = dir.canonicalize().unwrap();
    assert_refused(&run(&absolute.join("t.alt::$DATA")), "reserved ALT sidecar");
    assert!(!alt.try_exists().unwrap());

    let other_stream = dir.join("other.sam:payload");
    let out = run(&other_stream);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(std::fs::read_to_string(other_stream)
        .unwrap()
        .contains("150M"));
    assert!(!alt.try_exists().unwrap());

    // The same trailing period is part of the name in the verbatim namespace.
    let verbatim = absolute.join("t.alt.");
    let dotted_stream = dir.join("t.alt.::$DATA");
    let out = run(&dotted_stream);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(!alt.try_exists().unwrap());
    assert!(std::fs::read_to_string(&verbatim).unwrap().contains("150M"));
    std::fs::remove_file(&verbatim).unwrap();

    let out = run(&verbatim);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(!alt.try_exists().unwrap());
    assert!(std::fs::read_to_string(&verbatim).unwrap().contains("150M"));
    std::fs::remove_file(verbatim).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
}

#[cfg(target_os = "linux")]
#[test]
fn distinct_alt_case_variant_needs_no_directory_read_permission() {
    use std::{fs, os::unix::fs::PermissionsExt};

    let (dir, fq) = scratch("missing_alt_search_only");
    let prefix = copy_index(&dir);
    let alt = prefix.with_extension("alt");
    let alternate = dir.join("T.ALT");
    if dir.join("T.ANN").try_exists().unwrap() {
        fs::remove_dir_all(&dir).unwrap();
        return; // This control needs a case-sensitive directory.
    }

    let permissions = fs::metadata(&dir).unwrap().permissions();
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o300)).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_bwa-mem4"))
        .args(["mem", "-o"])
        .arg(&alternate)
        .arg(&prefix)
        .arg(&fq)
        .output();
    fs::set_permissions(&dir, permissions).unwrap();
    let out = out.unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(!alt.try_exists().unwrap());
    assert!(fs::read_to_string(alternate).unwrap().contains("\t150M\t"));
    fs::remove_dir_all(dir).unwrap();
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn missing_alt_unicode_variant_follows_native_lookup() {
    let (dir, fq) = scratch("missing_alt_unicode");
    let original = copy_index(&dir);
    let prefix = dir.join("caf\u{e9}");
    for suffix in ["0123", "amb", "ann", "bwt.2bit.64", "pac"] {
        std::fs::rename(
            format!("{}.{suffix}", original.display()),
            dir.join(format!("caf\u{e9}.{suffix}")),
        )
        .unwrap();
    }
    let alt = prefix.with_extension("alt");
    let alternate = dir.join("cafe\u{301}.alt");
    let equivalent = dir.join("cafe\u{301}.ann").try_exists().unwrap();
    let out = mem(&[
        "-o".as_ref(),
        alternate.as_os_str(),
        prefix.as_os_str(),
        fq.as_os_str(),
    ]);
    if equivalent {
        assert_refused(&out, "reserved ALT sidecar");
        assert!(!alternate.try_exists().unwrap());
    } else {
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(std::fs::read_to_string(&alternate)
            .unwrap()
            .contains("150M"));
    }
    assert!(!alt.try_exists().unwrap());
    assert!(dir.read_dir().unwrap().all(|entry| !entry
        .unwrap()
        .file_name()
        .to_string_lossy()
        .starts_with(".mem4-alt-")));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn binary_output_options_are_validated_before_the_index() {
    let (dir, fq) = scratch("bad_binary_output_options");
    let missing_index = dir.join("missing");
    #[cfg(feature = "hts-output")]
    let (suffix, message) = ("cram", "CRAM output needs the reference FASTA");
    #[cfg(not(feature = "hts-output"))]
    let (suffix, message) = ("bam", "this build has no BAM/CRAM writer");
    let output = dir.join("out").with_extension(suffix);
    let out = mem(&[
        "-o".as_ref(),
        output.as_os_str(),
        missing_index.as_os_str(),
        fq.as_os_str(),
    ]);
    assert_refused(&out, message);
    assert!(!output.exists());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[cfg(feature = "hts-output")]
#[test]
fn preload_is_rejected_as_binary_output() {
    let (dir, fq) = scratch("preload_output");
    let target = dir.join("sentinel.bam");
    std::fs::write(&target, b"preserve").unwrap();
    let output = format!("PreLoAd:{}", target.display());
    let out = mem(&[
        "-o".as_ref(),
        output.as_ref(),
        tiny().as_os_str(),
        fq.as_os_str(),
    ]);
    assert_refused(&out, "read-only HTSlib input scheme");
    assert_eq!(std::fs::read(&target).unwrap(), b"preserve");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[cfg(all(unix, feature = "hts-output"))]
#[test]
fn binary_file_uri_cannot_alias_an_active_index_file() {
    let (dir, fq) = scratch("binary_index_alias");
    let prefix = copy_index(&dir);
    let pac = prefix.with_extension("pac");
    let before = std::fs::read(&pac).unwrap();
    let alias = dir.join("index.bam");
    std::fs::hard_link(&pac, &alias).unwrap();
    let output = format!("file://{}", alias.display());
    let out = mem(&[
        "-o".as_ref(),
        output.as_ref(),
        prefix.as_os_str(),
        fq.as_os_str(),
    ]);
    assert_refused(&out, "same file as index input");
    assert_eq!(std::fs::read(&pac).unwrap(), before);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[cfg(any(unix, windows))]
#[test]
fn output_cannot_alias_either_methylation_pac() {
    let (dir, fq) = scratch("methylation_index_alias");
    let reference = dir.join("reference.fa");
    std::fs::copy(tiny(), &reference).unwrap();
    let built = Command::new(env!("CARGO_BIN_EXE_bwa-mem4"))
        .args(["index", "--meth"])
        .arg(&reference)
        .output()
        .unwrap();
    assert!(
        built.status.success(),
        "{}",
        String::from_utf8_lossy(&built.stderr)
    );
    for suffix in ["pac", "meth.pac"] {
        let pac = dir.join(format!("reference.fa.{suffix}"));
        let before = std::fs::read(&pac).unwrap();
        let alias = dir.join(format!("index-{suffix}.sam"));
        std::fs::hard_link(&pac, &alias).unwrap();
        let out = mem(&[
            "--meth".as_ref(),
            "-o".as_ref(),
            alias.as_os_str(),
            reference.as_os_str(),
            fq.as_os_str(),
        ]);
        assert_refused(&out, "same file as index input");
        assert_eq!(std::fs::read(&pac).unwrap(), before);
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[cfg(unix)]
struct StartupChild(std::process::Child);

#[cfg(unix)]
impl StartupChild {
    fn wait(&mut self) -> std::process::ExitStatus {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            if let Some(status) = self.0.try_wait().unwrap() {
                return status;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "MEM4 startup probe timed out"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }
}

#[cfg(unix)]
impl Drop for StartupChild {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[cfg(unix)]
#[test]
fn eager_output_failure_leaves_stdin_unread() {
    use std::io::Read;
    use std::os::{fd::OwnedFd, unix::net::UnixStream};

    let (dir, fq) = scratch("unread_stdin");
    let (reader, mut writer) = UnixStream::pair().unwrap();
    let data = std::fs::read(fq).unwrap();
    writer.write_all(&data).unwrap();
    writer.shutdown(std::net::Shutdown::Write).unwrap();
    let stdin: OwnedFd = reader.try_clone().unwrap().into();
    let mut child = StartupChild(
        Command::new(env!("CARGO_BIN_EXE_bwa-mem4"))
            .args(["mem", "-t", "2", "-o"])
            .arg(&dir)
            .arg(tiny())
            .arg("-")
            .stdin(Stdio::from(stdin))
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    assert_eq!(child.wait().code(), Some(1));
    let mut diagnostic = String::new();
    child
        .0
        .stderr
        .take()
        .unwrap()
        .read_to_string(&mut diagnostic)
        .unwrap();
    assert!(diagnostic.contains("-o "), "{diagnostic}");
    assert_eq!(
        rustix::io::ioctl_fionread(&reader).unwrap(),
        data.len() as u64
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

#[cfg(unix)]
#[test]
fn fifo_input_waits_for_eager_output_setup() {
    use rustix::fs::{open, Mode, OFlags};
    use rustix::io::Errno;
    use std::io::Read;
    use std::time::{Duration, Instant};

    let (dir, fq) = scratch("fifo_output_setup");
    let prefix = copy_index(&dir);
    let ann = std::fs::read_to_string(prefix.with_extension("ann")).unwrap();
    let contig = ann
        .lines()
        .nth(1)
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap();
    std::fs::write(prefix.with_extension("alt"), format!("{contig}\n")).unwrap();
    let progress = dir.join("progress.log");
    let input = dir.join("input.fq");
    let output = dir.join("output.sam");
    for path in [&input, &output] {
        assert!(Command::new("mkfifo").arg(path).status().unwrap().success());
    }
    let mut child = StartupChild(
        Command::new(env!("CARGO_BIN_EXE_bwa-mem4"))
            .args(["mem", "-t", "2", "-v", "3", "-o"])
            .arg(&output)
            .arg(&prefix)
            .arg(&input)
            .stdout(Stdio::null())
            .stderr(std::fs::File::create(&progress).unwrap())
            .spawn()
            .unwrap(),
    );
    let open_input = || open(&input, OFlags::WRONLY | OFlags::NONBLOCK, Mode::empty());
    // The ALT message is emitted after loading the index and before opening the blocked output.
    let ready_deadline = Instant::now() + Duration::from_secs(10);
    while !std::fs::read_to_string(&progress)
        .unwrap()
        .contains("read 1 ALT contigs")
    {
        assert!(child.0.try_wait().unwrap().is_none());
        assert!(
            Instant::now() < ready_deadline,
            "MEM4 did not reach output setup"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    let deadline = Instant::now() + Duration::from_millis(300);
    while Instant::now() < deadline {
        assert!(child.0.try_wait().unwrap().is_none());
        assert_eq!(
            open_input().err(),
            Some(Errno::NXIO),
            "input FIFO was opened early"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    let mut sink = std::fs::File::from(
        open(&output, OFlags::RDONLY | OFlags::NONBLOCK, Mode::empty()).unwrap(),
    );
    let deadline = Instant::now() + Duration::from_secs(10);
    let source = loop {
        match open_input() {
            Ok(fd) => break fd,
            Err(Errno::NXIO)
                if Instant::now() < deadline && child.0.try_wait().unwrap().is_none() =>
            {
                std::thread::sleep(Duration::from_millis(10));
            }
            other => panic!("input FIFO did not become ready after output setup: {other:?}"),
        }
    };
    std::fs::File::from(source)
        .write_all(&std::fs::read(fq).unwrap())
        .unwrap();
    assert!(child.wait().success());
    let mut sam = String::new();
    sink.read_to_string(&mut sam).unwrap();
    assert_eq!(sam.lines().filter(|line| !line.starts_with('@')).count(), 1);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn damaged_index_files_are_named() {
    let (dir, fq) = scratch("index");
    let prefix = copy_index(&dir);
    let run = || mem(&[prefix.as_os_str(), fq.as_os_str()]);

    truncate(&prefix, "pac", 10_000);
    assert_refused(&run(), "t.pac: 10000 bytes");

    let prefix2 = copy_index(&dir);
    assert_eq!(prefix, prefix2);
    truncate(&prefix, "bwt.2bit.64", 300_000);
    assert_refused(&run(), "t.bwt.2bit.64: 300000 bytes");

    truncate(&prefix, "bwt.2bit.64", 10);
    assert_refused(&run(), ".bwt.2bit.64 is only 10 bytes");

    copy_index(&dir);
    let ann = format!("{}.ann", prefix.display());
    let text = std::fs::read_to_string(&ann).unwrap();
    let (_, rest) = text.split_once(' ').unwrap();
    std::fs::write(&ann, format!("1000 {rest}")).unwrap();
    assert_refused(
        &run(),
        ".ann: 1 contigs cover 200001 bases, header says 1000",
    );

    std::fs::remove_dir_all(&dir).ok();
}

#[cfg(feature = "hts-output")]
#[test]
fn unparsable_header_line_is_refused_before_a_bam_exists() {
    let (dir, fq) = scratch("hdr");
    let bam = dir.join("x.bam");
    let out = mem(&[
        "-H".as_ref(),
        "@XX\tbad".as_ref(),
        "-o".as_ref(),
        bam.as_os_str(),
        tiny().as_os_str(),
        fq.as_os_str(),
    ]);
    assert_refused(&out, "cannot parse the SAM header");
    assert!(!bam.exists(), "a refused run must not leave a file behind");

    // A line htslib can read still goes through.
    let out = mem(&[
        "-H".as_ref(),
        "@CO\tfine".as_ref(),
        "-o".as_ref(),
        bam.as_os_str(),
        tiny().as_os_str(),
        fq.as_os_str(),
    ]);
    assert!(out.status.success());
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn long_read_mode_refuses_output_it_cannot_write() {
    let (dir, fq) = scratch("lr_out");
    for name in ["x.bam", "x.cram", "x.sam.gz", "x.BGZ"] {
        let path = dir.join(name);
        let out = mem(&[
            "-x".as_ref(),
            "ont2d".as_ref(),
            "-o".as_ref(),
            path.as_os_str(),
            tiny().as_os_str(),
            fq.as_os_str(),
        ]);
        assert_refused(&out, "SAM text only");
        assert!(!path.exists(), "{name}");
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn output_aliases_are_refused_before_the_reads_change() {
    let (dir, template) = scratch("output_alias");
    let reads = std::fs::read(&template).unwrap();
    let prefix = tiny();
    #[cfg(feature = "hts-output")]
    let cram_reference = {
        let path = dir.join("reference.fa");
        std::fs::copy(&prefix, &path).unwrap();
        path
    };

    for name in ["same.sam", "same.sam.gz"] {
        let path = dir.join(name);
        std::fs::write(&path, &reads).unwrap();
        assert_output_alias_refused(&path, &path, &prefix, &[]);
    }

    #[cfg(feature = "hts-output")]
    {
        let bam = dir.join("same.bam");
        std::fs::write(&bam, &reads).unwrap();
        assert_output_alias_refused(&bam, &bam, &prefix, &[]);

        let cram = dir.join("same.cram");
        std::fs::write(&cram, &reads).unwrap();
        let cram_args = ["--reference".as_ref(), cram_reference.as_os_str()];
        assert_output_alias_refused(&cram, &cram, &prefix, &cram_args);
    }

    #[cfg(all(feature = "hts-output", unix))]
    {
        let delimited_reads = dir.join("delimited.cram");
        std::fs::write(&delimited_reads, &reads).unwrap();
        let delimited_output =
            PathBuf::from(format!("{}##idx##ignored.cram", delimited_reads.display()));
        let cram_args = ["--reference".as_ref(), cram_reference.as_os_str()];
        assert_output_alias_refused(&delimited_output, &delimited_reads, &prefix, &cram_args);

        let uri_reads = dir.join("uri.bam");
        std::fs::write(&uri_reads, &reads).unwrap();
        for uri_output in [
            PathBuf::from(format!("file://{}", uri_reads.display())),
            PathBuf::from(format!("file://localhost{}", uri_reads.display())),
        ] {
            assert_output_alias_refused(&uri_output, &uri_reads, &prefix, &[]);
        }
    }

    let long = dir.join("long.sam");
    std::fs::write(&long, &reads).unwrap();
    let long_args = ["-x".as_ref(), "ont2d".as_ref()];
    assert_output_alias_refused(&long, &long, &prefix, &long_args);

    let r1 = dir.join("r1.fq");
    let r2 = dir.join("r2.sam");
    std::fs::write(&r1, &reads).unwrap();
    std::fs::write(&r2, &reads).unwrap();
    let out = mem(&[
        "-o".as_ref(),
        r2.as_os_str(),
        prefix.as_os_str(),
        r1.as_os_str(),
        r2.as_os_str(),
    ]);
    assert_refused(&out, "same file as the reads input");
    assert_eq!(std::fs::read(&r1).unwrap(), reads);
    assert_eq!(std::fs::read(&r2).unwrap(), reads);

    let input = dir.join("linked.fq");
    let hard = dir.join("hard.sam");
    std::fs::write(&input, &reads).unwrap();
    std::fs::hard_link(&input, &hard).unwrap();
    assert_output_alias_refused(&hard, &input, &prefix, &[]);

    #[cfg(unix)]
    {
        let link = dir.join("link.sam");
        std::os::unix::fs::symlink(&input, &link).unwrap();
        assert_output_alias_refused(&link, &input, &prefix, &[]);
    }

    let distinct = dir.join("distinct.sam");
    std::fs::write(&distinct, b"old output\n").unwrap();
    let out = mem(&[
        "-o".as_ref(),
        distinct.as_os_str(),
        prefix.as_os_str(),
        input.as_os_str(),
    ]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(std::fs::read(&input).unwrap(), reads);
    assert_ne!(std::fs::read(&distinct).unwrap(), b"old output\n");

    let stdin_output = dir.join("stdin.sam");
    std::fs::write(&stdin_output, b"old output\n").unwrap();
    let out = mem_with_stdin(
        &[
            "-o".as_ref(),
            stdin_output.as_os_str(),
            prefix.as_os_str(),
            "-".as_ref(),
        ],
        &reads,
    );
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_ne!(std::fs::read(&stdin_output).unwrap(), b"old output\n");

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn long_read_mode_carries_the_read_group_and_extra_header() {
    let (dir, fq) = scratch("lr_rg");
    // A private copy of the FASTA, so the minimizer cache is not written beside the fixture.
    let fa = dir.join("ref.fa");
    std::fs::copy(tiny(), &fa).unwrap();
    let out = mem(&[
        "-x".as_ref(),
        "ont2d".as_ref(),
        "-R".as_ref(),
        "@RG\tID:lane1\tSM:s".as_ref(),
        "-H".as_ref(),
        "@CO\thello".as_ref(),
        fa.as_os_str(),
        fq.as_os_str(),
    ]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{err}");
    let sam = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = sam.lines().collect();
    assert!(lines.contains(&"@RG\tID:lane1\tSM:s"), "{sam}");
    assert!(lines.contains(&"@CO\thello"), "{sam}");
    let pg = lines.iter().find(|l| l.starts_with("@PG")).unwrap();
    assert_eq!(pg.matches('\t').count(), 4, "a real tab split @PG: {pg}");
    let record = lines.iter().find(|l| !l.starts_with('@')).unwrap();
    assert!(record.contains("\tRG:Z:lane1"), "{record}");
    std::fs::remove_dir_all(&dir).ok();
}

#[cfg(unix)]
#[test]
fn a_non_utf8_argument_is_an_error_not_a_panic() {
    use std::os::unix::ffi::OsStrExt;
    let path = std::ffi::OsStr::from_bytes(b"/nonexistent/caf\xE9.fq");
    let out = mem(&[tiny().as_os_str(), path]);
    assert_refused(&out, "No such file");
}

#[test]
fn alt_sidecar_is_read_strictly_unless_j() {
    let (dir, fq) = scratch("alt_sidecar");
    let prefix = copy_index(&dir);
    let alt = PathBuf::from(format!("{}.alt", prefix.display()));
    let run = |extra: &[&str]| {
        let mut args: Vec<&std::ffi::OsStr> = extra.iter().map(|a| a.as_ref()).collect();
        args.extend([prefix.as_os_str(), fq.as_os_str()]);
        mem(&args)
    };

    // A present but unreadable `.alt` (here a directory) stops the run; `-j` does not read it.
    std::fs::create_dir(&alt).unwrap();
    assert_refused(&run(&[]), "cannot read");
    assert!(run(&["-j"]).status.success());
    std::fs::remove_dir(&alt).unwrap();

    // Empty, or naming no contig of this index: refused rather than zero ALT contigs.
    std::fs::write(&alt, b"").unwrap();
    assert_refused(&run(&[]), "names none of the index's contigs");
    std::fs::write(&alt, b"chrUn_other\t0\n").unwrap();
    assert_refused(&run(&[]), "names none of the index's contigs");

    // Bytes that are not UTF-8 in a field the loader ignores are fine.
    std::fs::write(&alt, b"@SQ\tSN:x\n20:2000000-2200000\t\xff\xfe\n").unwrap();
    let out = run(&[]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(String::from_utf8_lossy(&out.stderr).contains("read 1 ALT contigs"));

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn index_with_prefix_keeps_the_alt_sidecar() {
    let (dir, _) = scratch("alt_index_p");
    let fa = dir.join("ref.fa");
    std::fs::copy(tiny(), &fa).unwrap();
    std::fs::write(dir.join("ref.fa.alt"), b"20:2000000-2200000\n").unwrap();
    let prefix = dir.join("out");
    let out = Command::new(env!("CARGO_BIN_EXE_bwa-mem4"))
        .args([
            "index".as_ref(),
            "-p".as_ref(),
            prefix.as_os_str(),
            fa.as_os_str(),
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        std::fs::read(dir.join("out.alt")).unwrap(),
        b"20:2000000-2200000\n"
    );
    std::fs::remove_dir_all(&dir).ok();
}
