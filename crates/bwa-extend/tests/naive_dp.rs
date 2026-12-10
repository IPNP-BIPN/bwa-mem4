//! `ksw_extend2` and `ksw_global2` against independent 2-D dynamic programs written in this file
//! from bwa-mem2's `ksw.c`, plus hand-worked gap-asymmetry and z-drop cases.
//!
//! `ksw_align2` (local) gets only score and end position here: `third_party_oracle.rs` checks it
//! against hyalite, but compares end positions on symmetric gap schemes only.

use bwa_mem4_extend::{ksw_align2, ksw_extend2, ksw_global2, ExtendResult};

/// bwa's 5x5 matrix: `a` on the diagonal, `-b` off it, `n` on every N row/column.
fn mat5(a: i8, b: i8, n: i8) -> Vec<i8> {
    let mut m = vec![n; 25];
    for t in 0..4 {
        for q in 0..4 {
            m[t * 5 + q] = if t == q { a } else { -b };
        }
    }
    m
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// A random query and a noisy relative of it as the target (substitutions, indels, N, random tail),
/// so alignments are neither trivial nor pure noise.
fn noisy_pair(rng: &mut Lcg, max_len: u64) -> (Vec<u8>, Vec<u8>) {
    let qlen = 1 + rng.below(max_len) as usize;
    let q: Vec<u8> = (0..qlen)
        .map(|_| {
            if rng.below(40) == 0 {
                4
            } else {
                rng.below(4) as u8
            }
        })
        .collect();
    let mut t = Vec::new();
    let mut i = 0;
    while i < q.len() {
        match rng.below(20) {
            0 => {} // query base deleted from target (insertion)
            1 => {
                t.push(rng.below(5) as u8); // extra target base (deletion)
                t.push(q[i]);
            }
            2 | 3 => t.push(rng.below(4) as u8),
            _ => t.push(q[i]),
        }
        i += 1;
    }
    for _ in 0..rng.below(10) {
        t.push(rng.below(4) as u8);
    }
    (q, t)
}

/// `ksw_extend2` from `ksw.c` as a plain 2-D DP. `hm[i+1][j+1]` = H(i,j), `hm[0][*]` the seeded
/// first row, `hm[i+1][0]` = H(i,-1); `em[i][j]` = E(i,j). Cells outside the live window
/// `[beg, end)` of a row are 0, which is what the C's `eh[]` holds there. Semantics mirrored from
/// the C: a cell whose diagonal predecessor is 0 is dead (M = 0); E and F open from M, not H;
/// row max ties go to the later column, `gscore` ties to the later row, `max` needs a strict
/// increase; an all-zero row stops the DP; z-drop; the band clamp; the zero trim of `beg`/`end`.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn naive_extend(
    q: &[u8],
    t: &[u8],
    mat: &[i8],
    o_del: i32,
    e_del: i32,
    o_ins: i32,
    e_ins: i32,
    w: i32,
    end_bonus: i32,
    zdrop: i32,
    h0: i32,
) -> ExtendResult {
    let (qlen, tlen) = (q.len(), t.len());
    let (oe_del, oe_ins) = (o_del + e_del, o_ins + e_ins);
    let max_sc = i32::from(*mat.iter().max().unwrap());
    let clamp = |o: i32, e: i32| {
        ((((qlen as i32 * max_sc + end_bonus - o) as f64) / f64::from(e) + 1.0) as i32).max(1)
    };
    let w = w.min(clamp(o_ins, e_ins)).min(clamp(o_del, e_del));
    let mut hm = vec![vec![0i32; qlen + 1]; tlen + 1];
    let mut em = vec![vec![0i32; qlen + 1]; tlen + 1];
    // First row: H(-1,-1) = h0, then an insertion from h0 while it stays above e_ins.
    hm[0][0] = h0;
    hm[0][1] = if h0 > oe_ins { h0 - oe_ins } else { 0 };
    let mut j = 2;
    while j <= qlen && hm[0][j - 1] > e_ins {
        hm[0][j] = hm[0][j - 1] - e_ins;
        j += 1;
    }
    let (mut max, mut max_i, mut max_j, mut max_ie, mut gscore, mut max_off) =
        (h0, -1i32, -1i32, -1i32, -1i32, 0i32);
    let (mut beg, mut end) = (0i32, qlen as i32);
    for i in 0..tlen {
        let ii = i as i32;
        beg = beg.max(ii - w);
        end = end.min(ii + w + 1).min(qlen as i32);
        if beg == 0 {
            hm[i + 1][0] = (h0 - (o_del + e_del * (ii + 1))).max(0);
        }
        let (mut f, mut row_max, mut mj) = (0i32, 0i32, -1i32);
        for j in beg.max(0) as usize..end.max(0) as usize {
            let diag = hm[i][j];
            let s = i32::from(mat[t[i] as usize * 5 + q[j] as usize]);
            let mm = if diag != 0 { diag + s } else { 0 };
            let h = mm.max(em[i][j]).max(f);
            hm[i + 1][j + 1] = h;
            if h >= row_max {
                row_max = h;
                mj = j as i32;
            }
            em[i + 1][j] = (em[i][j] - e_del).max((mm - oe_del).max(0));
            f = (f - e_ins).max((mm - oe_ins).max(0));
        }
        // The C's column cursor after the loop is `max(beg, end)`; H(i, qlen-1) counts for
        // `gscore` only when it reached `qlen`.
        if beg.max(end) == qlen as i32 {
            let h_last = if beg < end { hm[i + 1][qlen] } else { 0 };
            if gscore <= h_last {
                gscore = h_last;
                max_ie = ii;
            }
        }
        if row_max == 0 {
            break;
        }
        if row_max > max {
            (max, max_i, max_j) = (row_max, ii, mj);
            max_off = max_off.max((mj - ii).abs());
        } else if zdrop > 0 {
            let (di, dj) = (ii - max_i, mj - max_j);
            let drop = if di > dj {
                max - row_max - (di - dj) * e_del
            } else {
                max - row_max - (dj - di) * e_ins
            };
            if drop > zdrop {
                break;
            }
        }
        // Next row's window: skip leading/trailing columns j whose H(i, j-1) and E(i+1, j) are 0.
        let live = |j: i32| hm[i + 1][j as usize] != 0 || em[i + 1][j as usize] != 0;
        let mut b = beg;
        while b < end && !live(b) {
            b += 1;
        }
        let mut e = end;
        while e >= b && !live(e) {
            e -= 1;
        }
        beg = b;
        end = (e + 2).min(qlen as i32);
    }
    ExtendResult {
        score: max,
        qle: max_j + 1,
        tle: max_i + 1,
        gtle: max_ie + 1,
        gscore,
        max_off,
    }
}

#[test]
fn extend_matches_naive_dp_on_random_pairs() {
    let mut rng = Lcg(0x5eed_0f_e47e_4d00);
    let mut nontrivial = 0;
    for round in 0..600 {
        let (q, t) = noisy_pair(&mut rng, 70);
        let a = 1 + rng.below(3) as i8;
        let mat = mat5(a, 1 + rng.below(5) as i8, -(rng.below(3) as i8));
        let (od, ed, oi, ei) = (
            rng.below(9) as i32,
            1 + rng.below(3) as i32,
            rng.below(9) as i32,
            1 + rng.below(3) as i32,
        );
        // Mostly an unbinding band and no z-drop; a third of rounds exercise both.
        let (w, zdrop) = if round % 3 == 0 {
            (1 + rng.below(20) as i32, 1 + rng.below(40) as i32)
        } else {
            (1000, 0)
        };
        let end_bonus = rng.below(10) as i32;
        let h0 = 1 + rng.below(40) as i32;
        let got = ksw_extend2(&q, &t, 5, &mat, od, ed, oi, ei, w, end_bonus, zdrop, h0);
        let want = naive_extend(&q, &t, &mat, od, ed, oi, ei, w, end_bonus, zdrop, h0);
        assert_eq!(
            got,
            want,
            "round {round}: qlen {} tlen {} gaps {od},{ed},{oi},{ei} w {w} zdrop {zdrop} h0 {h0}",
            q.len(),
            t.len()
        );
        nontrivial += usize::from(got.qle > 0 && got.gscore > 0);
    }
    assert!(nontrivial > 200, "only {nontrivial} rounds extended");
}

/// An empty target leaves the seed untouched: score h0, nothing consumed, no to-end alignment.
#[test]
fn extend_empty_target() {
    let mat = mat5(1, 4, -1);
    let r = ksw_extend2(&[0, 1, 2], &[], 5, &mat, 6, 1, 6, 1, 100, 5, 100, 7);
    assert_eq!(
        r,
        ExtendResult {
            score: 7,
            qle: 0,
            tle: 0,
            gtle: 0,
            gscore: -1,
            max_off: 0
        }
    );
}

const X: [u8; 10] = [0, 1, 2, 3, 3, 2, 1, 0, 0, 1];
/// No two adjacent bases equal and Y[0] != Z, so shifting Y by one base against itself (or against
/// Z+Y) mismatches everywhere.
const Y: [u8; 10] = [2, 0, 1, 3, 2, 1, 0, 2, 3, 1];
const Z: u8 = 3;

/// Query X+Y, target X+Z+Y: the only good to-end path is a 1-base deletion. a=1, b=4, h0=5.
/// Cheap deletion (o_del 2, e_del 1, cost 3): 5 + 10 - 3 + 10 = 22, consuming 20 query and 21
/// target bases; the best row (20) has its max in column 19, one off the diagonal -> max_off 1.
/// Expensive deletion (o_del 10, cost 11) but cheap insertion (o_ins 2), which cannot help: the
/// local best stays at the end of X, 5 + 10 = 15 (qle = tle = 10, max_off 0), while the to-end
/// path still takes the deletion: 5 + 10 - 11 + 10 = 14 at target length 21.
#[test]
fn extend_deletion_vs_insertion_penalties_are_separate() {
    let mat = mat5(1, 4, -1);
    let q: Vec<u8> = X.iter().chain(&Y).copied().collect();
    let t: Vec<u8> = X.iter().chain(&[Z]).chain(&Y).copied().collect();
    let cheap_del = ksw_extend2(&q, &t, 5, &mat, 2, 1, 10, 1, 100, 0, 0, 5);
    assert_eq!(
        cheap_del,
        ExtendResult {
            score: 22,
            qle: 20,
            tle: 21,
            gtle: 21,
            gscore: 22,
            max_off: 1
        }
    );
    let cheap_ins = ksw_extend2(&q, &t, 5, &mat, 10, 1, 2, 1, 100, 0, 0, 5);
    assert_eq!(
        cheap_ins,
        ExtendResult {
            score: 15,
            qle: 10,
            tle: 10,
            gtle: 21,
            gscore: 14,
            max_off: 0
        }
    );
    // Mirror image: the extra base in the query is an insertion, priced by o_ins/e_ins.
    let cheap = ksw_extend2(&t, &q, 5, &mat, 10, 1, 2, 1, 100, 0, 0, 5);
    assert_eq!((cheap.score, cheap.qle, cheap.tle), (22, 21, 20));
    let dear = ksw_extend2(&t, &q, 5, &mat, 2, 1, 10, 1, 100, 0, 0, 5);
    assert_eq!((dear.score, dear.qle, dear.tle), (15, 10, 10));
}

/// Seed score h0 is the DP origin: a larger h0 shifts score and gscore by the same amount on a
/// gap-free perfect match (16 matches of a=1: h0 + 16), and h0 > o_ins+e_ins lets a leading
/// insertion survive. Query = [N-free junk base] + S, target = S: with h0 = 20 and o_ins+e_ins = 7
/// the extension skips the junk base: 20 - 7 + 16 = 29 consuming all 17 query bases.
#[test]
fn extend_seed_score_h0() {
    let mat = mat5(1, 4, -1);
    let s: Vec<u8> = (0..16).map(|i| (i * 3 % 4) as u8).collect();
    for h0 in [1, 9, 50] {
        let r = ksw_extend2(&s, &s, 5, &mat, 6, 1, 6, 1, 100, 0, 100, h0);
        assert_eq!(
            (r.score, r.gscore, r.qle, r.tle),
            (h0 + 16, h0 + 16, 16, 16)
        );
    }
    let mut q = vec![(s[0] + 1) % 4];
    q.extend(&s);
    let r = ksw_extend2(&q, &s, 5, &mat, 6, 1, 6, 1, 100, 0, 100, 20);
    assert_eq!(
        (r.score, r.qle, r.tle, r.gscore, r.gtle),
        (29, 17, 16, 29, 16)
    );
}

/// Z-drop on a pure-diagonal case. Gap opens of 100 make every gapped cell 0, so only the main
/// diagonal lives. Query = target except two mismatches at 10 and 11; a=1, b=4, h0=1.
/// Diagonal H: 11 at row 9 (the max), then 7 (row 10), 3 (row 11), then +1 per match to 23 at
/// row 31. Drop at row 10 is 11-7 = 4, at row 11 is 11-3 = 8 (no off-diagonal correction).
/// zdrop 3 stops at row 10, zdrop 7 at row 11, zdrop 8 (8 > 8 false) and 0 (off) run to the end.
#[test]
fn zdrop_boundary_on_a_hand_worked_diagonal() {
    let mat = mat5(1, 4, -1);
    let t: Vec<u8> = (0..32).map(|i| ((i * 5 + i / 3) % 4) as u8).collect();
    let mut q = t.clone();
    q[10] = (q[10] + 1) % 4;
    q[11] = (q[11] + 2) % 4;
    let run = |zdrop| ksw_extend2(&q, &t, 5, &mat, 100, 1, 100, 1, 100, 0, zdrop, 1);
    let stopped = ExtendResult {
        score: 11,
        qle: 10,
        tle: 10,
        gtle: 0,
        gscore: -1,
        max_off: 0,
    };
    let full = ExtendResult {
        score: 23,
        qle: 32,
        tle: 32,
        gtle: 32,
        gscore: 23,
        max_off: 0,
    };
    assert_eq!(run(3), stopped);
    assert_eq!(run(4), stopped);
    assert_eq!(run(7), stopped);
    assert_eq!(run(8), full);
    assert_eq!(run(0), full);
}

// ------------------------------------------------------------------------------------------------
// ksw_global2
// ------------------------------------------------------------------------------------------------

const NEG: i64 = i64::MIN / 4;

/// Unbanded affine global alignment with `ksw_global2`'s recurrence: three states M (diagonal),
/// E (deletion, consumes target), F (insertion, consumes query); gaps open from M only, so an
/// insertion never directly follows a deletion or vice versa. Leading gaps: H(-1, j) is an
/// insertion of j+1 bases, H(i, -1) a deletion of i+1 bases, each feeding only the diagonal.
/// Returns the score of the full alignment, max(M, E, F) at the last cell.
fn naive_global(q: &[u8], t: &[u8], mat: &[i8], od: i64, ed: i64, oi: i64, ei: i64) -> i64 {
    let (n, m) = (t.len(), q.len());
    // H(i, j) with i, j from -1: index +1.
    let mut h = vec![vec![NEG; m + 1]; n + 1];
    let mut mm = vec![vec![NEG; m + 1]; n + 1];
    let mut e = vec![vec![NEG; m + 1]; n + 1];
    let mut f = vec![vec![NEG; m + 1]; n + 1];
    h[0][0] = 0;
    for j in 1..=m {
        h[0][j] = -(oi + ei * j as i64);
    }
    for i in 1..=n {
        h[i][0] = -(od + ed * i as i64);
    }
    for i in 1..=n {
        for j in 1..=m {
            let s = i64::from(mat[t[i - 1] as usize * 5 + q[j - 1] as usize]);
            mm[i][j] = h[i - 1][j - 1] + s;
            e[i][j] = (e[i - 1][j] - ed).max(mm[i - 1][j] - od - ed);
            f[i][j] = (f[i][j - 1] - ei).max(mm[i][j - 1] - oi - ei);
            h[i][j] = mm[i][j].max(e[i][j]).max(f[i][j]);
        }
    }
    h[n][m]
}

/// Re-score a packed CIGAR (`len << 4 | op`, 0=M 1=I 2=D) with affine gaps, checking it consumes
/// exactly both sequences.
fn rescore(cigar: &[u32], q: &[u8], t: &[u8], mat: &[i8], g: (i64, i64, i64, i64)) -> i64 {
    let (od, ed, oi, ei) = g;
    let (mut qi, mut ti, mut sc) = (0usize, 0usize, 0i64);
    for &c in cigar {
        let (len, op) = ((c >> 4) as usize, c & 0xf);
        assert!(len > 0, "zero-length op in {cigar:?}");
        match op {
            0 => {
                for _ in 0..len {
                    sc += i64::from(mat[t[ti] as usize * 5 + q[qi] as usize]);
                    qi += 1;
                    ti += 1;
                }
            }
            1 => {
                sc -= oi + ei * len as i64;
                qi += len;
            }
            2 => {
                sc -= od + ed * len as i64;
                ti += len;
            }
            _ => panic!("bad op {op}"),
        }
    }
    assert_eq!((qi, ti), (q.len(), t.len()), "cigar {cigar:?}");
    sc
}

#[test]
fn global_score_and_cigar_match_naive_dp() {
    let mut rng = Lcg(0x91_0ba1_d00d);
    for round in 0..500 {
        let (q, t) = noisy_pair(&mut rng, 90);
        let mat = mat5(
            1 + rng.below(3) as i8,
            1 + rng.below(5) as i8,
            -(rng.below(3) as i8),
        );
        let g = (
            rng.below(9) as i32,
            1 + rng.below(3) as i32,
            rng.below(9) as i32,
            1 + rng.below(3) as i32,
        );
        // Band wide enough to hold every path, sometimes just barely.
        let w = q.len().max(t.len()) as i32 + rng.below(3) as i32;
        let (score, cigar) = ksw_global2(&q, &t, 5, &mat, g.0, g.1, g.2, g.3, w);
        let g64 = (
            i64::from(g.0),
            i64::from(g.1),
            i64::from(g.2),
            i64::from(g.3),
        );
        let want = naive_global(&q, &t, &mat, g64.0, g64.1, g64.2, g64.3);
        let ctx = format!("round {round} qlen {} tlen {} gaps {g:?}", q.len(), t.len());
        assert_eq!(i64::from(score), want, "{ctx}");
        // Ties make the CIGAR non-unique; it must still realise the reported score.
        assert_eq!(rescore(&cigar, &q, &t, &mat, g64), want, "{ctx}");
    }
}

/// Hand-worked global cases. a=1, b=4.
/// - 8 vs 8 identical: 8M, score 8.
/// - query 1 base longer in the middle (a 1-base insertion): 8 - (o_ins + e_ins); with o_ins 3,
///   e_ins 2 that is 8 - 5 = 3, CIGAR 4M1I4M, and o_del is irrelevant.
/// - 1 vs 1 mismatch with gaps costing 1 each: I+D would score -2, but gaps open from M only and
///   a leading gap feeds only the diagonal, so the alignment is 1M at -4.
#[test]
fn global_hand_worked() {
    let mat = mat5(1, 4, -1);
    let s = [0u8, 1, 2, 3, 0, 1, 2, 3];
    let (sc, cg) = ksw_global2(&s, &s, 5, &mat, 6, 1, 6, 1, 10);
    assert_eq!((sc, cg), (8, vec![8 << 4]));
    let q = [0u8, 1, 2, 3, 2, 0, 1, 2, 3];
    for od in [1, 6, 20] {
        let (sc, cg) = ksw_global2(&q, &s, 5, &mat, od, 1, 3, 2, 10);
        assert_eq!(sc, 3, "o_del {od}");
        assert_eq!(cg, vec![4 << 4, 1 << 4 | 1, 4 << 4], "o_del {od}");
    }
    // 1-base vs 1-base mismatch with gaps cheaper than the mismatch: still a mismatch.
    let (sc, cg) = ksw_global2(&[0], &[1], 5, &mat, 0, 1, 0, 1, 5);
    assert_eq!((sc, cg), (-4, vec![1 << 4]));
}

/// Textbook local Smith-Waterman with affine gaps opening from H (as `ksw_u8`/`ksw_i16`), floored
/// at 0. Returns `(score, te, qe)`: `te` the first target row reaching the best score, `qe` the
/// smallest query column attaining it in that row; `(0, -1, -1)` when nothing scores.
fn naive_local(q: &[u8], t: &[u8], mat: &[i8], g: (i32, i32, i32, i32)) -> (i32, i32, i32) {
    let (od, ed, oi, ei) = g;
    let mut h_prev = vec![0i32; q.len() + 1]; // H(i-1, j-1) at index j
    let mut e = vec![0i32; q.len()];
    let (mut best, mut te, mut qe) = (0, -1, -1);
    for i in 0..t.len() {
        let mut h_cur = vec![0i32; q.len() + 1];
        let mut f = 0;
        for j in 0..q.len() {
            let s = i32::from(mat[t[i] as usize * 5 + q[j] as usize]);
            let h = (h_prev[j] + s).max(e[j]).max(f).max(0);
            h_cur[j + 1] = h;
            e[j] = (e[j] - ed).max(h - od - ed).max(0);
            f = (f - ei).max(h - oi - ei).max(0);
        }
        let row_max = *h_cur.iter().max().unwrap();
        if row_max > best {
            best = row_max;
            te = i as i32;
            qe = h_cur[1..].iter().position(|&h| h == row_max).unwrap() as i32;
        }
        h_prev = h_cur;
    }
    (best, te, qe)
}

/// `ksw_align2` score, `te` and `qe` against [`naive_local`] under asymmetric gaps, both kernel
/// widths (the `qlen * a < 250` rule) and ragged query lengths (padding columns score 0 and cannot
/// raise a real cell). `score2` and `qb`/`tb` are left to `third_party_oracle.rs` and the hand cases.
#[test]
fn local_score_and_end_match_naive_sw_with_asymmetric_gaps() {
    let mut rng = Lcg(0x10ca_15ee_d00d);
    let (mut hits, mut wide) = (0, 0);
    for round in 0..400 {
        // Every 4th round long enough (up to 140 x a<=3) to take the 8-lane width.
        let (q, mut t) = noisy_pair(&mut rng, if round % 4 == 0 { 140 } else { 60 });
        // Flank the relative with random bases so the alignment is genuinely local.
        let mut tt: Vec<u8> = (0..rng.below(30)).map(|_| rng.below(5) as u8).collect();
        tt.append(&mut t);
        let a = 1 + rng.below(3) as i8;
        let mat = mat5(a, 1 + rng.below(5) as i8, -(rng.below(3) as i8));
        let g = (
            1 + rng.below(8) as i32,
            1 + rng.below(3) as i32,
            1 + rng.below(8) as i32,
            1 + rng.below(3) as i32,
        );
        let max_sc = i32::from(a);
        let lanes = if q.len() as i32 * max_sc < 250 { 16 } else { 8 };
        let r = ksw_align2(&q, &tt, 5, &mat, g.0, g.1, g.2, g.3, 10, max_sc, lanes);
        let want = naive_local(&q, &tt, &mat, g);
        assert_eq!(
            (r.score, r.te, r.qe),
            want,
            "round {round} qlen {} tlen {} gaps {g:?} lanes {lanes}",
            q.len(),
            tt.len()
        );
        hits += usize::from(want.0 >= 10);
        wide += usize::from(lanes == 8);
    }
    assert!(hits > 150, "only {hits} rounds found an alignment");
    assert!(wide > 10, "only {wide} rounds used the 8-lane width");
}
