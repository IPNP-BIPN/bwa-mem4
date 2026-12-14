use std::{fs, process::Command};

#[test]
fn capsa_memoization() {
    const OFF: &str = "--no-capsa-memoization";
    let dir = tempfile::tempdir().unwrap();
    let index = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_bwa-mem4"))
            .current_dir(dir.path())
            .env("CAPS_SA_PROFILE", "1")
            .arg("index")
            .args(args)
            .output()
            .unwrap()
    };

    let has_flag = |bytes: &[u8]| String::from_utf8_lossy(bytes).contains(OFF);
    let help = index(&["--help"]);
    assert!(help.status.success());
    assert_eq!(has_flag(&help.stdout), cfg!(feature = "capsa"));

    let fasta = format!(">ref\n{}\n", "ACGT".repeat(4096));
    fs::write(dir.path().join("ref.fa"), fasta).unwrap();
    let off = index(&[OFF, "-p", "off", "ref.fa"]);
    if !cfg!(feature = "capsa") {
        assert_eq!(off.status.code(), Some(2));
        assert!(has_flag(&off.stderr));
        return;
    }
    let default = index(&["-p", "default", "ref.fa"]);
    for (result, enabled) in [(off, false), (default, true)] {
        assert!(result.status.success(), "{result:?}");
        let stderr = String::from_utf8_lossy(&result.stderr);
        let policy = format!("geometric LCP memoization: {enabled}");
        assert!(stderr.contains(&policy), "expected {policy}, got {stderr}");
    }
    for ext in ["pac", "ann", "amb", "0123", "bwt.2bit.64"] {
        let read = |prefix: &str| fs::read(dir.path().join(format!("{prefix}.{ext}"))).unwrap();
        assert!(read("default") == read("off"), "{ext} differs");
    }
}
