//! A structurally usable ALT placement must have positive support at its destination.

use std::path::{Path, PathBuf};
use std::process::Command;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/alt_target_support")
        .join(name)
}

fn run(args: &[&std::ffi::OsStr]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_bwa-mem4"))
        .args(args)
        .output()
        .unwrap()
}

fn records(output: &std::process::Output) -> Vec<Vec<&[u8]>> {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    output
        .stdout
        .split(|&b| b == b'\n')
        .filter(|line| !line.is_empty() && line[0] != b'@')
        .map(|line| line.split(|&b| b == b'\t').collect())
        .collect()
}

#[test]
fn rejects_unsupported_alt_destination_before_selection() {
    let dir = tempfile::tempdir().unwrap();
    let reference = dir.path().join("ref.fa");
    std::fs::copy(fixture("ref.fa"), &reference).unwrap();
    let prefix = dir.path().join("idx");
    let index = run(&[
        "index".as_ref(),
        "-p".as_ref(),
        prefix.as_os_str(),
        reference.as_os_str(),
    ]);
    assert!(
        index.status.success(),
        "{}",
        String::from_utf8_lossy(&index.stderr)
    );

    for (destination, expected_lift) in [("V", false), ("P", true)] {
        std::fs::write(
            dir.path().join("idx.alt"),
            format!("F\t0\t{destination}\t1001\t255\t900M\t*\t0\t0\t*\t*\n"),
        )
        .unwrap();
        for paired in [false, true] {
            let read = fixture(if paired { "read1.fq" } else { "read.fq" });
            let mate = fixture("mate.fq");
            for mode in ["off", "keep-alt", "primary"] {
                let mut args: Vec<&std::ffi::OsStr> = vec![
                    "mem".as_ref(),
                    "-t".as_ref(),
                    "1".as_ref(),
                    "-K".as_ref(),
                    "1000000".as_ref(),
                ];
                if mode != "off" {
                    args.push(std::ffi::OsStr::new("--alt-project"));
                    args.push(std::ffi::OsStr::new(mode));
                }
                args.push(prefix.as_os_str());
                args.push(read.as_os_str());
                if paired {
                    args.push(mate.as_os_str());
                }
                let output = run(&args);
                let got = records(&output);
                assert_eq!(got.len(), if paired { 2 } else { 1 });
                let first = &got[0];
                if mode == "off" || (mode == "keep-alt" && !expected_lift) {
                    assert_eq!(first[2], b"F");
                    assert_eq!(first[3], b"231");
                    assert!(first.contains(&&b"NM:i:0"[..]));
                    assert!(first.contains(&&b"AS:i:151"[..]));
                    assert!(!first.iter().any(|tag| tag.starts_with(b"XL:Z:")));
                } else if expected_lift {
                    assert_eq!(first[2], b"P");
                    assert_eq!(first[3], b"1231");
                    assert!(first.contains(&&b"NM:i:11"[..]));
                    assert!(first.contains(&&b"AS:i:151"[..]));
                    assert!(first.contains(&&b"XL:Z:F"[..]));
                } else {
                    assert_eq!(first[1], if paired { &b"69"[..] } else { &b"4"[..] });
                    assert_eq!(first[4], b"0");
                    assert_eq!(first[5], b"*");
                    assert!(first.contains(&&b"OA:Z:F,231,+,151M,60,0;"[..]));
                    assert!(!first.iter().any(|tag| tag.starts_with(b"XL:Z:")));
                }
                assert!(got.iter().all(|r| r[2] != b"V"));
                if paired {
                    assert_eq!(got[1][2], b"P");
                    assert_eq!(got[1][3], b"8001");
                    if mode == "primary" && !expected_lift {
                        assert_eq!(got[1][1], b"137");
                    }
                }
            }
        }
    }
}

#[test]
fn score_zero_is_rejected_but_score_one_is_accepted() {
    let dir = tempfile::tempdir().unwrap();
    let mut lines: Vec<String> = std::fs::read_to_string(fixture("ref.fa"))
        .unwrap()
        .lines()
        .map(str::to_owned)
        .collect();
    let f = lines[lines.iter().position(|line| line == ">F").unwrap() + 1]
        .as_bytes()
        .to_vec();
    let v_idx = lines.iter().position(|line| line == ">V").unwrap() + 1;
    let mut v = lines[v_idx].as_bytes().to_vec();
    v[1230..1381].copy_from_slice(&f[230..381]);
    for i in (0..150).step_by(5) {
        v[1230 + i] = if f[230 + i] == b'A' { b'C' } else { b'A' };
    }
    lines[v_idx] = String::from_utf8(v).unwrap();
    let reference = dir.path().join("ref.fa");
    std::fs::write(&reference, lines.join("\n") + "\n").unwrap();
    let prefix = dir.path().join("idx");
    let index = run(&[
        "index".as_ref(),
        "-p".as_ref(),
        prefix.as_os_str(),
        reference.as_os_str(),
    ]);
    assert!(
        index.status.success(),
        "{}",
        String::from_utf8_lossy(&index.stderr)
    );
    std::fs::write(
        dir.path().join("idx.alt"),
        b"F\t0\tV\t1001\t255\t900M\t*\t0\t0\t*\t*\n",
    )
    .unwrap();

    for (length, lifted) in [(150, false), (151, true)] {
        let fq = dir.path().join(format!("read{length}.fq"));
        let read = std::str::from_utf8(&f[230..230 + length]).unwrap();
        std::fs::write(&fq, format!("@f\n{read}\n+\n{}\n", "I".repeat(length))).unwrap();
        for mode in ["keep-alt", "primary"] {
            let output = run(&[
                "mem".as_ref(),
                "-t".as_ref(),
                "1".as_ref(),
                "--alt-project".as_ref(),
                std::ffi::OsStr::new(mode),
                prefix.as_os_str(),
                fq.as_os_str(),
            ]);
            let got = records(&output);
            assert_eq!(got.len(), 1);
            let first = &got[0];
            if lifted {
                assert_eq!(first[2], b"V");
                assert_eq!(first[3], b"1231");
                assert!(first.contains(&&b"NM:i:30"[..]));
                assert!(first.contains(&&b"XL:Z:F"[..]));
            } else if mode == "keep-alt" {
                assert_eq!(first[2], b"F");
                assert_eq!(first[3], b"231");
                assert!(!first.iter().any(|tag| tag.starts_with(b"XL:Z:")));
            } else {
                assert_eq!(first[1], b"4");
                assert!(first.contains(&&b"OA:Z:F,231,+,150M,60,0;"[..]));
            }
        }
    }
}
