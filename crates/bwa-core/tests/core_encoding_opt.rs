//! Nucleotide encoding, `mem` option defaults, scoring matrix and `-R` parsing, checked against
//! bwa-mem2's C (`nst_nt4_table`, `mem_opt_init`, `bwa_fill_scmat`, `bwa_escape`, `bwa_set_rg`).
//!
//! Nothing here calls a successful `set_rg` or `set_copy_comment`: those write process globals, and
//! this binary's tests run in parallel. The error paths of `set_rg` return before the write.

use bwa_mem4_core::dna::{comp2, nt4, nt4_in_place, NT4_N, NT4_TABLE};
use bwa_mem4_core::opt::MemOpt;
use bwa_mem4_core::rg::{append_comment, escape, set_rg};

/// The nt4 code of `b` by the `nst_nt4_table` definition: ACGT in either case to 0..=3, every other
/// byte to 4.
fn nt4_spec(b: u8) -> u8 {
    match b {
        b'A' | b'a' => 0,
        b'C' | b'c' => 1,
        b'G' | b'g' => 2,
        b'T' | b't' => 3,
        _ => 4,
    }
}

#[test]
fn nt4_table_and_in_place_follow_the_c_table_on_all_bytes() {
    let mut all: Vec<u8> = (0..=255).collect();
    nt4_in_place(&mut all);
    for b in 0..=255u8 {
        let want = nt4_spec(b);
        assert_eq!(nt4(b), want, "nt4({b:#x})");
        assert_eq!(NT4_TABLE[b as usize], want, "table[{b:#x}]");
        assert_eq!(all[b as usize], want, "nt4_in_place({b:#x})");
    }
    assert_eq!(NT4_N, 4);
}

#[test]
fn nt4_in_place_on_a_mixed_read_of_odd_length() {
    // Lengths around the vector widths (16, 32, 64) so a remainder loop is reached.
    for len in [0usize, 1, 15, 16, 17, 31, 33, 63, 64, 65, 150] {
        let read: Vec<u8> = (0..len).map(|i| b"ACGTNacgtn-RY.*"[i * 7 % 15]).collect();
        let mut got = read.clone();
        nt4_in_place(&mut got);
        let want: Vec<u8> = read.iter().map(|&b| nt4_spec(b)).collect();
        assert_eq!(got, want, "len {len}");
    }
}

#[test]
fn comp2_pairs_a_with_t_and_c_with_g_and_absorbs_the_rest() {
    // A=0<->T=3, C=1<->G=2; 4 (N) and anything larger come back as 4.
    assert_eq!([comp2(0), comp2(1), comp2(2), comp2(3)], [3, 2, 1, 0]);
    for c in 4..=255u8 {
        assert_eq!(comp2(c), 4, "comp2({c})");
    }
    // Reverse complement twice is the identity on codes 0..=4.
    let read = [0u8, 1, 2, 3, 4, 3, 3, 0, 2];
    let rc: Vec<u8> = read.iter().rev().map(|&c| comp2(c)).collect();
    assert_eq!(rc, [1, 3, 0, 0, 4, 0, 1, 2, 3]);
    let back: Vec<u8> = rc.iter().rev().map(|&c| comp2(c)).collect();
    assert_eq!(back, read);
}

/// Every field against bwa-mem2's `mem` usage text and `mem_opt_init` (bwamem.cpp).
#[test]
fn mem_opt_defaults_match_the_usage_text_and_mem_opt_init() {
    let o = MemOpt::default();
    // Usage: -t 1, -k 19, -w 100, -d 100, -r 1.5, -y 20, -c 500, -D 0.50, -W 0, -m 50.
    assert_eq!(o.n_threads, 1);
    assert_eq!(o.min_seed_len, 19);
    assert_eq!(o.w, 100);
    assert_eq!(o.zdrop, 100);
    assert_eq!(o.split_factor, 1.5);
    assert_eq!(o.max_mem_intv, 20);
    assert_eq!(o.max_occ, 500);
    assert_eq!(o.drop_ratio, 0.5);
    assert_eq!(o.min_chain_weight, 0);
    assert_eq!(o.max_matesw, 50);
    // Scoring: -A 1, -B 4, -O 6,6, -E 1,1, -L 5,5, -U 17.
    assert_eq!((o.a, o.b), (1, 4));
    assert_eq!((o.o_del, o.o_ins), (6, 6));
    assert_eq!((o.e_del, o.e_ins), (1, 1));
    assert_eq!((o.pen_clip5, o.pen_clip3), (5, 5));
    assert_eq!(o.pen_unpaired, 17);
    // Output: -T 30, -h 5,200.
    assert_eq!(o.t, 30);
    assert_eq!((o.max_xa_hits, o.max_xa_hits_alt), (5, 200));
    // mem_opt_init values with no usage line.
    assert_eq!(o.flag, 0);
    assert_eq!(o.split_width, 10);
    assert_eq!(o.max_chain_gap, 10000);
    assert_eq!(o.max_chain_extend, 1 << 30);
    assert_eq!(o.chunk_size, 10_000_000);
    assert_eq!(o.mask_level, 0.5);
    assert_eq!(o.xa_drop_ratio, 0.8);
    assert_eq!(o.mask_level_redun, 0.95);
    assert_eq!(o.max_ins, 10000);
    assert_eq!(o.mapq_coef_len, 50.0);
    // `(int)log(50)`: ln 50 = 3.912, truncated to 3.
    assert_eq!(o.mapq_coef_fac, 3.0);
}

/// `bwa_fill_scmat`: row i, column j is `a` if i == j, `-b` otherwise, for i, j < 4; column 4 and
/// row 4 (N) are -1, N against N included.
fn scmat_spec(a: i32, b: i32) -> [i8; 25] {
    std::array::from_fn(|cell| {
        let (i, j) = (cell / 5, cell % 5);
        if i == 4 || j == 4 {
            -1
        } else if i == j {
            a as i8
        } else {
            -(b as i8)
        }
    })
}

#[test]
fn default_scoring_matrix_is_bwa_fill_scmat_of_1_4() {
    #[rustfmt::skip]
    let want: [i8; 25] = [
         1, -4, -4, -4, -1,
        -4,  1, -4, -4, -1,
        -4, -4,  1, -4, -1,
        -4, -4, -4,  1, -1,
        -1, -1, -1, -1, -1,
    ];
    assert_eq!(MemOpt::default().mat, want);
    assert_eq!(scmat_spec(1, 4), want);
}

#[test]
fn fill_scmat_follows_a_and_b_after_they_change() {
    // As `-A 2 -B 7` would: the matrix is rebuilt from the edited fields, N cells stay -1.
    for (a, b) in [(2, 7), (5, 1), (1, 1), (3, 12)] {
        let mut o = MemOpt::default();
        o.a = a;
        o.b = b;
        o.fill_scmat();
        assert_eq!(o.mat, scmat_spec(a, b), "a {a} b {b}");
    }
    let mut o = MemOpt::default();
    o.a = 2;
    o.b = 7;
    o.fill_scmat();
    assert_eq!(&o.mat[..5], &[2, -7, -7, -7, -1]);
    assert_eq!(o.mat[18], 2, "T/T is row 3 column 3 = cell 18");
    assert_eq!(o.mat[24], -1, "N/N");
}

#[test]
fn escape_translates_the_four_c_escapes_only() {
    // `bwa_escape`: \t \n \r \\ become the control byte or backslash; any other escaped byte is
    // dropped together with its backslash; everything else is copied.
    assert_eq!(escape(r"@RG\tID:x\tSM:y"), "@RG\tID:x\tSM:y");
    assert_eq!(escape(r"a\nb\rc"), "a\nb\rc");
    assert_eq!(escape(r"a\\tb"), "a\\tb", r"\\ then a plain t");
    assert_eq!(escape(r"a\qb\xc"), "abc", "unknown escapes vanish");
    assert_eq!(
        escape("plain\ttab"),
        "plain\ttab",
        "a real tab passes through"
    );
    assert_eq!(escape(""), "");
    assert_eq!(escape("no escapes at all"), "no escapes at all");
}

#[test]
fn set_rg_rejects_a_line_not_starting_with_at_rg() {
    // `strstr(s, "@RG") != s`.
    for bad in [r"ID:x", r" @RG\tID:x", r"@PG\tID:x", ""] {
        let err = set_rg(bad).expect_err(bad);
        assert!(err.contains("not started with @RG"), "{bad}: {err}");
    }
}

#[test]
fn set_rg_rejects_a_line_without_a_tab_id_field() {
    // ID must follow a tab (literal or `\t`-escaped); a space or a missing field is refused.
    for bad in [
        r"@RG",
        r"@RG\tSM:x",
        r"@RG ID:x",
        r"@RG\tSM:x ID:y",
        "@RGID:x",
    ] {
        let err = set_rg(bad).expect_err(bad);
        assert!(err.contains("no ID"), "{bad}: {err}");
    }
}

#[test]
fn set_rg_rejects_an_id_of_256_characters() {
    // `q - p + 1 > 256`: an ID of 256 characters plus the terminator does not fit `bwa_rg_id[256]`.
    let id = "x".repeat(256);
    let err = set_rg(&format!(r"@RG\tID:{id}\tSM:s")).expect_err("256-char ID");
    assert!(err.contains("longer than 255"), "{err}");
    // The ID ends at a tab or newline, so a long SM does not count toward it (still refused here
    // because the ID itself is too long; the success case lives in bwa-io's globals test).
    let err = set_rg(&format!("@RG\tID:{id}x\tSM:{}", "y".repeat(400))).expect_err("257-char ID");
    assert!(err.contains("longer than 255"), "{err}");
}

#[test]
fn append_comment_writes_nothing_while_copy_comment_is_off() {
    // No test in this binary turns `-C` on, so the global stays at its default, off.
    let mut out = b"r1\t4".to_vec();
    append_comment(&mut out, Some(b"BC:Z:ACGT"));
    append_comment(&mut out, None);
    assert_eq!(out, b"r1\t4");
}
