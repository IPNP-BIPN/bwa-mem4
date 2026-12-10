//! End-to-end single-end alignment on `testdata/tiny/tiny.fa` (200 kb of chr20): synthetic reads cut
//! from the reference, aligned with `align_read_se`, finalised with `reg2aln`, and checked against
//! values derived from how each read was built (score from the scoring options, position, strand,
//! clips) and against NM/MD recomputed by walking the CIGAR over the reference. Also hand-built
//! region sets for `mem_sort_dedup_patch`.

use std::path::Path;
use std::sync::OnceLock;

use bwa_core::MemOpt;
use bwa_index::{BntSeq, FmIndex};
use bwa_mem4_mem::{
    align_read_se, cigar_string, mem_approx_mapq_se, mem_sort_dedup_patch, reg2aln, region_to_pos,
    MemAln, MemAlnReg,
};

fn index() -> &'static (FmIndex, BntSeq) {
    static IDX: OnceLock<(FmIndex, BntSeq)> = OnceLock::new();
    IDX.get_or_init(|| {
        let prefix = concat!(env!("CARGO_MANIFEST_DIR"), "/../../testdata/tiny/tiny.fa");
        (
            FmIndex::load(Path::new(prefix)).unwrap(),
            BntSeq::load(Path::new(prefix)).unwrap(),
        )
    })
}

/// Forward reference bases `[start, start + len)` as 2-bit codes.
fn slice(start: i64, len: i64) -> Vec<u8> {
    let (fm, _) = index();
    (start..start + len).map(|i| fm.base(i)).collect()
}

fn revcomp(codes: &[u8]) -> Vec<u8> {
    codes
        .iter()
        .rev()
        .map(|&c| if c < 4 { 3 - c } else { c })
        .collect()
}

/// A base different from `c` (rotate by one).
fn other(c: u8) -> u8 {
    (c + 1) % 4
}

/// Align, take the primary (`regs[0]` after marking) and finalise it.
fn align(read: &[u8]) -> (Vec<MemAlnReg>, MemAln) {
    let (fm, bns) = index();
    let opt = MemOpt::default();
    let regs = align_read_se(fm, bns, &opt, read, 0);
    assert!(!regs.is_empty(), "read did not align");
    let aln = reg2aln(fm, bns, &opt, read.len() as i32, read, &regs[0]);
    (regs, aln)
}

/// NM and MD recomputed from the CIGAR alone (bwa's `bwa_gen_cigar2` rules: MD counts match runs,
/// writes the reference base at a mismatch and `^bases` at an internal deletion; NM = mismatches +
/// inserted + deleted bases). `seq` is the read as SAM shows it (reverse-complemented for a
/// reverse-strand hit), `pos` the 0-based leftmost reference base on the single contig.
fn walk_nm_md(cigar: &[u32], seq: &[u8], pos: i64) -> (i32, String) {
    let (fm, _) = index();
    let (mut x, mut y, mut u, mut nm) = (0usize, pos, 0, 0);
    let mut md = String::new();
    for (k, &c) in cigar.iter().enumerate() {
        let (len, op) = ((c >> 4) as usize, c & 0xf);
        match op {
            0 => {
                for i in 0..len {
                    let r = fm.base(y + i as i64);
                    if seq[x + i] != r {
                        md += &format!("{u}{}", b"ACGTN"[r as usize] as char);
                        nm += 1;
                        u = 0;
                    } else {
                        u += 1;
                    }
                }
                x += len;
                y += len as i64;
            }
            1 => {
                x += len;
                nm += len as i32;
            }
            2 => {
                assert!(k > 0 && k + 1 < cigar.len(), "terminal D is squeezed out");
                md += &format!("{u}^");
                for i in 0..len {
                    md.push(b"ACGTN"[fm.base(y + i as i64) as usize] as char);
                }
                u = 0;
                nm += len as i32;
                y += len as i64;
            }
            3 => x += len,
            _ => panic!("unexpected op {op}"),
        }
    }
    assert_eq!(x, seq.len(), "CIGAR consumes the whole read");
    md += &u.to_string();
    (nm, md)
}

/// Every invariant a primary single-end hit of `read` (maybe reverse complemented) must satisfy, returning the alignment for read-specific checks.
fn check_primary(read: &[u8], is_rev: bool, score: i32) -> (MemAlnReg, MemAln) {
    let (_, bns) = index();
    let opt = MemOpt::default();
    let (regs, aln) = align(read);
    let r = &regs[0];
    assert_eq!(r.score, score, "AS");
    assert_eq!(r.secondary, -1, "regs[0] is the primary");
    let (rid, pos1, rev) = region_to_pos(bns, r);
    assert_eq!((rid, rev), (0, is_rev));
    assert_eq!(
        (aln.rid, aln.is_rev, aln.flag, aln.score),
        (0, is_rev, 0, score)
    );
    assert_eq!(aln.pos, pos1 - 1, "reg2aln POS agrees with region_to_pos");
    assert_eq!(aln.mapq, mem_approx_mapq_se(&opt, r));
    let seq = if is_rev { revcomp(read) } else { read.to_vec() };
    let (nm, md) = walk_nm_md(&aln.cigar, &seq, aln.pos);
    assert_eq!(
        (aln.nm, aln.md.as_str()),
        (nm, md.as_str()),
        "NM/MD vs CIGAR walk"
    );
    (r.clone(), aln)
}

/// Exact reads on both strands at several positions: score len*a, `<len>M`, NM 0, MD `<len>`,
/// POS where the read was cut, MAPQ = `mem_approx_mapq_se` of the region.
#[test]
fn exact_reads_both_strands() {
    for &(start, len) in &[
        (5_000i64, 150i64),
        (77_777, 150),
        (150_000, 100),
        (199_000, 251),
    ] {
        let fwd = slice(start, len);
        for rev in [false, true] {
            let read = if rev { revcomp(&fwd) } else { fwd.clone() };
            let (r, aln) = check_primary(&read, rev, len as i32);
            assert_eq!(aln.pos, start, "start {start} rev {rev}");
            assert_eq!(cigar_string(&aln.cigar), format!("{len}M"));
            assert_eq!((aln.nm, aln.md.clone()), (0, len.to_string()));
            assert_eq!((r.qb, r.qe, r.re - r.rb), (0, len as i32, len));
        }
    }
}

/// k spaced mismatches (k = 0..=4, at least 25 bases apart and 20 from either end, so seeding
/// finds the locus and extension runs through every mismatch): score = len - k*(a+b) = 150 - 5k,
/// CIGAR `150M`, NM = k, MD from the CIGAR walk and also by construction.
#[test]
fn mismatch_reads_score_nm_md() {
    let mut state = 0x1234_5678u64;
    let mut next = move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        state >> 33
    };
    let len = 150i64;
    let mut done = 0;
    while done < 40 {
        let start = (next() % 199_000) as i64;
        let fwd = slice(start, len);
        // Skip repeat-rich starts: the exact read must be unique (no overlapping second hit).
        let (regs, _) = align(&fwd);
        if regs[0].score != len as i32 || regs[0].sub != 0 || regs.len() > 1 {
            continue;
        }
        let k = (next() % 5) as usize;
        let mut read = fwd.clone();
        let mut md = String::new();
        let mut last = 0usize;
        for j in 0..k {
            let p = 20 + j * 28 + (next() % 3) as usize; // 20..=134, spaced >= 26
            read[p] = other(read[p]);
            md += &format!("{}{}", p - last, b"ACGT"[fwd[p] as usize] as char);
            last = p + 1;
        }
        md += &(len as usize - last).to_string();
        let rev = next() % 2 == 1;
        let r_read = if rev { revcomp(&read) } else { read.clone() };
        let (_, aln) = check_primary(&r_read, rev, 150 - 5 * k as i32);
        assert_eq!(aln.pos, start);
        assert_eq!(
            cigar_string(&aln.cigar),
            "150M",
            "start {start} k {k} rev {rev}"
        );
        assert_eq!(aln.nm, k as i32);
        // MD is written in forward reference order, the same for either strand.
        assert_eq!(aln.md, md, "start {start} k {k} rev {rev}");
        done += 1;
    }
}

/// Fixed position used by the hand-built reads below; asserted unique by the first check.
const P: i64 = 60_000;

/// Two mismatches at the 3' end: extending through scores 148 - 8 = 140 <= 148 - pen_clip3(5),
/// so bwa clips: `148M2S`. Submitted reverse-complemented, the clipped bases are the read's first
/// two (`qb` = 2), but SAM shows the read re-reversed onto the forward reference, so the CIGAR is
/// `148M2S` again. AS 148, NM 0.
#[test]
fn end_mismatches_soft_clip() {
    let fwd = slice(P, 150);
    let mut read = fwd.clone();
    read[148] = other(read[148]);
    read[149] = other(read[149]);
    let (r, aln) = check_primary(&read, false, 148);
    assert_eq!(cigar_string(&aln.cigar), "148M2S");
    assert_eq!((aln.pos, aln.nm, aln.md.as_str()), (P, 0, "148"));
    assert_eq!((r.qb, r.qe), (0, 148));
    let (r, aln) = check_primary(&revcomp(&read), true, 148);
    assert_eq!(cigar_string(&aln.cigar), "148M2S");
    assert_eq!((aln.pos, aln.nm, aln.md.as_str()), (P, 0, "148"));
    // In the read's own (reverse-complemented) coordinates the clip is at the start.
    assert_eq!((r.qb, r.qe), (2, 150));
}

/// A mismatch three bases from the end: the local best is 147 (stop before it) but running to the
/// end scores 147 - 4 + 2 = 145 > 147 - 5, so the alignment is taken to the end: `150M`,
/// `score` 147 (the local max, the AS) while `truesc` = 145. NM 1, MD `147<ref>2`.
#[test]
fn near_end_mismatch_extends_to_end() {
    let fwd = slice(P, 150);
    let mut read = fwd.clone();
    read[147] = other(read[147]);
    let (r, aln) = check_primary(&read, false, 147);
    assert_eq!(r.truesc, 145);
    assert_eq!(cigar_string(&aln.cigar), "150M");
    assert_eq!(aln.nm, 1);
    assert_eq!(
        aln.md,
        format!("147{}2", b"ACGT"[fwd[147] as usize] as char)
    );
}

/// An `N` in the read scores -1 against any base (the matrix's N row), and counts in NM/MD as a
/// mismatch: 149 - 1 = 148, MD `75<ref>74`.
#[test]
fn n_base_in_read() {
    let fwd = slice(P, 150);
    let mut read = fwd.clone();
    read[75] = 4;
    for rev in [false, true] {
        let r_read = if rev { revcomp(&read) } else { read.clone() };
        let (_, aln) = check_primary(&r_read, rev, 148);
        assert_eq!(cigar_string(&aln.cigar), "150M");
        assert_eq!(aln.nm, 1);
        assert_eq!(aln.md, format!("75{}74", b"ACGT"[fwd[75] as usize] as char));
    }
}

/// Lengths of the M runs and the single gap of a `M gap M` CIGAR.
fn m_gap_m(c: &[u32]) -> (u32, (u32, u32), u32) {
    assert_eq!(c.len(), 3, "M gap M: {}", cigar_string(c));
    assert_eq!((c[0] & 0xf, c[2] & 0xf), (0, 0));
    (c[0] >> 4, (c[1] >> 4, c[1] & 0xf), c[2] >> 4)
}

/// A 2-base deletion mid-read: 150 matches - (o_del + 2*e_del) = 150 - 8 = 142, one `2D`, NM 2.
/// The gap may slide within a repeat, so only the CIGAR's shape and the NM/MD walk are pinned.
#[test]
fn deletion_read() {
    let mut read = slice(P, 75);
    read.extend(slice(P + 77, 75));
    for rev in [false, true] {
        let r_read = if rev { revcomp(&read) } else { read.clone() };
        let (_, aln) = check_primary(&r_read, rev, 142);
        let (m1, gap, m2) = m_gap_m(&aln.cigar);
        assert_eq!((m1 + m2, gap), (150, (2, 2)));
        assert_eq!(aln.pos, P);
        assert_eq!(aln.nm, 2);
    }
}

/// A 1-base insertion mid-read: 150 matches - (o_ins + e_ins) = 143, one `1I`, NM 1.
#[test]
fn insertion_read() {
    let fwd = slice(P, 150);
    let mut read = fwd[..75].to_vec();
    // Differs from both neighbours, so it cannot be absorbed by sliding.
    let ins = (0..4).find(|&c| c != fwd[74] && c != fwd[75]).unwrap();
    read.push(ins);
    read.extend_from_slice(&fwd[75..]);
    for rev in [false, true] {
        let r_read = if rev { revcomp(&read) } else { read.clone() };
        let (_, aln) = check_primary(&r_read, rev, 143);
        let (m1, gap, m2) = m_gap_m(&aln.cigar);
        assert_eq!((m1 + m2, gap), (150, (1, 1)));
        assert_eq!(aln.pos, P);
        assert_eq!(aln.nm, 1);
    }
}

/// `reg2aln` on a region marked secondary: FLAG 0x100 and MAPQ 0, alignment otherwise unchanged.
#[test]
fn reg2aln_secondary_flag_and_mapq() {
    let (fm, bns) = index();
    let opt = MemOpt::default();
    let read = slice(P, 150);
    let (regs, pri) = align(&read);
    let mut r = regs[0].clone();
    r.secondary = 0;
    let aln = reg2aln(fm, bns, &opt, 150, &read, &r);
    assert_eq!((aln.flag, aln.mapq), (0x100, 0));
    assert!(pri.mapq > 0);
    assert_eq!(
        (aln.pos, &aln.cigar, &aln.md),
        (pri.pos, &pri.cigar, &pri.md)
    );
}

/// `region_to_pos` on hand-built regions: forward probes `rb`, reverse probes `re - 1` and mirrors
/// it (`2*l_pac - 1 - x`), giving the leftmost forward base, 1-based.
#[test]
fn region_to_pos_forward_and_reverse() {
    let (_, bns) = index();
    let l = bns.l_pac;
    assert_eq!(l, 200_001);
    let mut r = slice_reg(1000, 1100);
    assert_eq!(region_to_pos(bns, &r), (0, 1001, false));
    r.rb = 0;
    r.re = 1;
    assert_eq!(region_to_pos(bns, &r), (0, 1, false));
    // Reverse image of forward [1000, 1100) is [2l-1100, 2l-1000); re - 1 = 2l-1001 -> 1000.
    r.rb = 2 * l - 1100;
    r.re = 2 * l - 1000;
    assert_eq!(region_to_pos(bns, &r), (0, 1001, true));
    // The last forward base on the reverse strand: [l, l+1) mirrors to l - 1 -> POS l.
    r.rb = l;
    r.re = l + 1;
    assert_eq!(region_to_pos(bns, &r), (0, l, true));
}

/// A region on contig 0 spanning `[rb, re)` on both axes (query = reference coordinates).
fn slice_reg(rb: i64, re: i64) -> MemAlnReg {
    MemAlnReg {
        rb,
        re,
        qb: 0,
        qe: (re - rb) as i32,
        rid: 0,
        score: (re - rb) as i32,
        truesc: (re - rb) as i32,
        sub: 0,
        csub: 0,
        sub_n: 0,
        seedcov: 0,
        seedlen0: 0,
        secondary: -1,
        secondary_all: -1,
        w: 100,
        frac_rep: 0.0,
        is_alt: false,
        alt_sc: 0,
        alt_bw: 0,
    }
}

/// `mem_sort_dedup_patch` with empty `codes` (no merging), default `mask_level_redun` 0.95:
/// a pair overlapping > 95% of the shorter span on BOTH axes keeps only the higher score; anything
/// else survives; the output is sorted by (score desc, rb, qb).
#[test]
fn dedup_redundant_regions() {
    let (fm, _) = index();
    let opt = MemOpt::default();
    let r = |rb: i64, re: i64, qb: i32, qe: i32, score: i32| {
        let mut x = slice_reg(rb, re);
        x.qb = qb;
        x.qe = qe;
        x.score = score;
        x.truesc = score;
        x
    };
    let input = vec![
        // A, and B contained in it (overlap 98 > 0.95*98 on both axes, lower score) -> B dies.
        r(1000, 1100, 0, 100, 100),
        r(1002, 1100, 2, 100, 98),
        // D overlaps A by 50 on the reference -> not redundant.
        r(1050, 1150, 50, 150, 99),
        // Later-ending and lower (p loses): L dies against K.
        r(4000, 4100, 0, 100, 100),
        r(4003, 4102, 3, 102, 90),
        // Earlier-ending and lower (q loses): M dies against N.
        r(6000, 6098, 0, 98, 90),
        r(6000, 6100, 0, 100, 95),
        // Same reference, different query halves (oq 50 < 95): both survive.
        r(7000, 7100, 0, 100, 80),
        r(7000, 7100, 50, 150, 70),
    ];
    let out = mem_sort_dedup_patch(fm, &opt, &[], input);
    let got: Vec<(i64, i64, i32, i32, i32)> = out
        .iter()
        .map(|x| (x.rb, x.re, x.qb, x.qe, x.score))
        .collect();
    assert_eq!(
        got,
        [
            (1000, 1100, 0, 100, 100),
            (4000, 4100, 0, 100, 100),
            (1050, 1150, 50, 150, 99),
            (6000, 6100, 0, 100, 95),
            (7000, 7100, 0, 100, 80),
            (7000, 7100, 50, 150, 70),
        ]
    );
}

/// Exact duplicates collapse to one; a region on another contig never interacts; 0 or 1 regions
/// pass through untouched.
#[test]
fn dedup_duplicates_and_trivial_inputs() {
    let (fm, _) = index();
    let opt = MemOpt::default();
    let a = slice_reg(1000, 1100);
    let mut b = slice_reg(1000, 1100);
    b.rid = 1;
    b.rb = 150_000;
    b.re = 150_100;
    let out = mem_sort_dedup_patch(fm, &opt, &[], vec![a.clone(), a.clone(), b, a.clone()]);
    let got: Vec<(i32, i64)> = out.iter().map(|x| (x.rid, x.rb)).collect();
    assert_eq!(got, [(0, 1000), (1, 150_000)]);

    assert!(mem_sort_dedup_patch(fm, &opt, &[], vec![]).is_empty());
    let mut lone = slice_reg(5, 4);
    lone.qe = lone.qb; // even a dead region is returned as is when alone
    let out = mem_sort_dedup_patch(fm, &opt, &[], vec![lone]);
    assert_eq!((out.len(), out[0].rb), (1, 5));
}
