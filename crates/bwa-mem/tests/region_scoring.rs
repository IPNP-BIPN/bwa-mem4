//! Index-free checks of the region-level arithmetic in `bwa-mem`: single-end MAPQ, primary marking,
//! insert-size statistics, CIGAR/`pa:f` formatting and the SAM byte writers.
//!
//! Expected values come from hand-worked inputs (arithmetic in the comments) or from short
//! reference implementations transcribed from bwa-mem2's C (`bwamem.cpp` `mem_approx_mapq_se`,
//! `bwamem_pair.cpp` `mem_pestat` / `mem_infer_dir` / `cal_sub`), never from the code under test.

use bwa_core::MemOpt;
use bwa_mem4_mem::cigar::{cigar_string_which, format_pa};
use bwa_mem4_mem::emit::{push_int, push_int_str, push_qual_rev, push_seq_rev, push_xr};
use bwa_mem4_mem::{
    cigar_string, mem_approx_mapq_se, mem_mark_primary_se, mem_pestat_from, pestat_samples,
    MemAlnReg, PeStat,
};

/// Fixed-seed LCG (Knuth MMIX constants); returns values in `0..2^31`.
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn pick<T: Copy>(&mut self, xs: &[T]) -> T {
        xs[self.next() as usize % xs.len()]
    }
}

/// A region with every field set; `q`/`r` spans start at 0 unless the caller moves them.
fn reg(score: i32, qb: i32, qe: i32) -> MemAlnReg {
    MemAlnReg {
        rb: i64::from(qb),
        re: i64::from(qe),
        qb,
        qe,
        rid: 0,
        score,
        truesc: score,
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

// ------------------------------------------------------------------------------------------------
// mem_approx_mapq_se
// ------------------------------------------------------------------------------------------------

/// bwa-mem2's `mem_approx_mapq_se` (`bwamem.cpp`), transcribed line by line. `mapQ_coef_fac` is an
/// `int` in the C; `MemOpt` stores it already truncated, so it is used as is.
fn c_mapq(opt: &MemOpt, a: &MemAlnReg) -> i32 {
    let mut sub = if a.sub != 0 {
        a.sub
    } else {
        opt.min_seed_len * opt.a
    };
    sub = if a.csub > sub { a.csub } else { sub };
    if sub >= a.score {
        return 0;
    }
    let (lq, lr) = (a.qe - a.qb, (a.re - a.rb) as i32);
    let l = if lq > lr { lq } else { lr };
    let identity = 1.0 - f64::from(l * opt.a - a.score) / f64::from(opt.a + opt.b) / f64::from(l);
    let mut mapq: i32;
    if a.score == 0 {
        mapq = 0;
    } else if opt.mapq_coef_len > 0.0 {
        let mut tmp = if f64::from(l) < opt.mapq_coef_len {
            1.0
        } else {
            opt.mapq_coef_fac / f64::from(l).ln()
        };
        tmp *= identity * identity;
        mapq = (6.02 * f64::from(a.score - sub) / f64::from(opt.a) * tmp * tmp + 0.499) as i32;
    } else {
        mapq = (30.0 * (1.0 - f64::from(sub) / f64::from(a.score)) * f64::from(a.seedcov).ln()
            + 0.499) as i32;
        if identity < 0.95 {
            mapq = (f64::from(mapq) * identity * identity + 0.499) as i32;
        }
    }
    if a.sub_n > 0 {
        mapq -= (4.343 * f64::from(a.sub_n + 1).ln() + 0.499) as i32;
    }
    mapq = if mapq > 60 { 60 } else { mapq };
    mapq = if mapq < 0 { 0 } else { mapq };
    (f64::from(mapq) * (1.0 - f64::from(a.frac_rep)) + 0.499) as i32
}

/// A MAPQ region: query span `qlen`, reference span `rlen`.
#[allow(clippy::too_many_arguments)]
fn mapq_reg(
    score: i32,
    sub: i32,
    csub: i32,
    sub_n: i32,
    seedcov: i32,
    qlen: i32,
    rlen: i32,
    frac_rep: f32,
) -> MemAlnReg {
    let mut r = reg(score, 0, qlen);
    r.re = i64::from(rlen);
    r.sub = sub;
    r.csub = csub;
    r.sub_n = sub_n;
    r.seedcov = seedcov;
    r.frac_rep = frac_rep;
    r
}

/// Hand-worked MAPQ values covering each branch of the C.
#[test]
fn mapq_hand_worked_branches() {
    let opt = MemOpt::default(); // a=1 b=4 min_seed_len=19 coef_len=50 coef_fac=(int)ln 50=3
    let m = |r: &MemAlnReg| mem_approx_mapq_se(&opt, r) as i32;

    // sub == 0 falls back to min_seed_len*a = 19 < 20; l=20 < 50 so tmp = identity^2 = 1:
    // 6.02 * (20-19) / 1 + .499 = 6.519 -> 6.
    assert_eq!(m(&mapq_reg(20, 0, 0, 0, 20, 20, 20, 0.0)), 6);
    // Same with min_seed_len 20: sub = 20 >= score -> 0.
    let opt20 = MemOpt {
        min_seed_len: 20,
        ..MemOpt::default()
    };
    assert_eq!(
        mem_approx_mapq_se(&opt20, &mapq_reg(20, 0, 0, 0, 20, 20, 20, 0.0)),
        0
    );
    // An explicit sub equal to the score -> 0; one point below -> positive.
    assert_eq!(m(&mapq_reg(100, 100, 0, 0, 100, 100, 100, 0.0)), 0);
    // csub dominates sub: sub = max(19, 90) = 90. l=100 >= 50: tmp = 3/ln(100) = 0.651442,
    // tmp^2 = 0.424377; 6.02*10*0.424377 = 25.547 + .499 -> 26.
    assert_eq!(m(&mapq_reg(100, 0, 90, 0, 100, 100, 100, 0.0)), 26);
    // ... minus sub_n=2 penalty (int)(4.343*ln 3 + .499) = (int)5.27 = 5 -> 21.
    assert_eq!(m(&mapq_reg(100, 0, 90, 2, 100, 100, 100, 0.0)), 21);
    // Clamp: score 150, sub 19: 6.02*131*(3/ln 150)^2 = 6.02*131*0.35848 = 282.7 -> 60.
    assert_eq!(m(&mapq_reg(150, 0, -1, 0, 150, 150, 150, 0.0)), 60);
    // frac_rep after the clamp: (int)(60 * (1 - 0.5) + .499) = 30.
    assert_eq!(m(&mapq_reg(150, 0, -1, 0, 150, 150, 150, 0.5)), 30);
    // frac_rep 1 -> (int)(0 + .499) = 0.
    assert_eq!(m(&mapq_reg(150, 0, -1, 0, 150, 150, 150, 1.0)), 0);
    // l is the LONGER of query and reference span: qlen 40, rlen 100, score 40.
    // identity = 1 - (100-40)/5/100 = 0.88; tmp = 3/ln(100)*0.7744 = 0.504477;
    // 6.02*(40-19)*0.254497 = 32.17 + .499 -> 32.
    assert_eq!(m(&mapq_reg(40, 0, 0, 0, 40, 40, 100, 0.0)), 32);
    // score 25 sub 19 l=25: (int)(6.02*6+.499) = 36; sub_n=10 costs (int)(4.343*ln 11+.499) = 10
    // -> 26; sub_n=10000 costs (int)(4.343*9.21044+.499) = 40 -> -4, floored at 0.
    assert_eq!(m(&mapq_reg(25, 0, 0, 10, 25, 25, 25, 0.0)), 26);
    assert_eq!(m(&mapq_reg(25, 0, 0, 10_000, 25, 25, 25, 0.0)), 0);
}

/// The implementation equals the transcribed C on a grid of score/sub/csub/sub_n/seedcov/spans/
/// frac_rep under several option sets (default, `-Q 0`-style seed-coverage branch, other scoring,
/// another `min_seed_len`, a shorter `mapQ_coef_len`).
#[test]
fn mapq_matches_c_over_grid() {
    let opts = [
        MemOpt::default(),
        MemOpt {
            mapq_coef_len: 0.0,
            mapq_coef_fac: 0.0,
            ..MemOpt::default()
        },
        MemOpt {
            a: 2,
            b: 8,
            ..MemOpt::default()
        },
        MemOpt {
            min_seed_len: 30,
            ..MemOpt::default()
        },
        MemOpt {
            mapq_coef_len: 20.0,
            mapq_coef_fac: (20.0f64.ln() as i32) as f64,
            ..MemOpt::default()
        },
    ];
    let scores = [0, 1, 19, 20, 30, 38, 60, 100, 145, 150, 250, 300];
    let subs = [0, 1, 10, 19, 25, 50, 99, 140, 149, 200];
    let csubs = [-1, 0, 20, 30, 120, 160];
    let sub_ns = [0, 1, 2, 3, 10, 100];
    let seedcovs = [1, 2, 19, 50, 150, 323];
    let lens = [1, 19, 20, 49, 50, 51, 100, 150, 250];
    let fracs = [0.0f32, 0.1, 0.25, 0.5, 0.75, 0.999, 1.0];
    let mut rng = Lcg(0x5eed_0001);
    let mut nonzero = 0;
    for (oi, opt) in opts.iter().enumerate() {
        for _ in 0..300 {
            let r = mapq_reg(
                rng.pick(&scores),
                rng.pick(&subs),
                rng.pick(&csubs),
                rng.pick(&sub_ns),
                rng.pick(&seedcovs),
                rng.pick(&lens),
                rng.pick(&lens),
                rng.pick(&fracs),
            );
            let want = c_mapq(opt, &r);
            nonzero += usize::from(want > 0);
            assert_eq!(
                mem_approx_mapq_se(opt, &r) as i32,
                want,
                "opt #{oi}, region {r:?}"
            );
        }
    }
    // The grid must actually reach the formula, not only the `sub >= score` early exit.
    assert!(nonzero > 200, "only {nonzero} non-zero MAPQs");
}

// ------------------------------------------------------------------------------------------------
// mem_mark_primary_se
// ------------------------------------------------------------------------------------------------

/// Distinct scores, so the hash tie-break never decides. Defaults: mask_level 0.5, near-tie window
/// max(a+b, o_del+e_del, o_ins+e_ins) = max(5, 7, 7) = 7.
#[test]
fn mark_primary_sorts_and_assigns_secondaries() {
    let opt = MemOpt::default();
    // Given out of order; scores 100, 95, 90 share the query [0..100), 60 and 40 sit at [100..150).
    let mut a = vec![
        reg(60, 100, 150),
        reg(95, 5, 100),
        reg(40, 110, 150),
        reg(100, 0, 100),
        reg(90, 10, 100),
    ];
    // Stale values must be overwritten.
    for r in &mut a {
        r.sub = 77;
        r.secondary = 9;
    }
    let n_pri = mem_mark_primary_se(&opt, &mut a, 12345);
    assert_eq!(n_pri, 5, "no ALT regions");
    let scores: Vec<i32> = a.iter().map(|r| r.score).collect();
    assert_eq!(scores, [100, 95, 90, 60, 40], "sorted by score desc");
    let sec: Vec<i32> = a.iter().map(|r| r.secondary).collect();
    // 95 and 90 overlap 100 by 95/95 and 90/90 of the shorter -> secondary to 0; 60 does not
    // touch [0,100) -> new primary; 40 overlaps 60 fully -> secondary to 3.
    assert_eq!(sec, [-1, 0, 0, -1, 3]);
    let sec_all: Vec<i32> = a.iter().map(|r| r.secondary_all).collect();
    assert_eq!(sec_all, sec, "no ALT: secondary_all == secondary");
    // sub: the first overlapping hit's score (95, not 90); 60 gets 40. Secondaries reset to 0.
    let sub: Vec<i32> = a.iter().map(|r| r.sub).collect();
    assert_eq!(sub, [95, 0, 0, 40, 0]);
    // sub_n: 100-95 = 5 <= 7 counts, 100-90 = 10 does not; 60-40 = 20 does not.
    let sub_n: Vec<i32> = a.iter().map(|r| r.sub_n).collect();
    assert_eq!(sub_n, [1, 0, 0, 0, 0]);
}

/// The overlap test is `e_min - b_max >= min_l * mask_level`: exactly half of the shorter span is
/// enough, one base less is not.
#[test]
fn mark_primary_mask_level_boundary() {
    let opt = MemOpt::default();
    // [55,145) vs [0,100): overlap 45, min_l = min(90, 100) = 90, 45 >= 45 -> secondary.
    let mut a = vec![reg(100, 0, 100), reg(50, 55, 145)];
    mem_mark_primary_se(&opt, &mut a, 0);
    assert_eq!(a[1].secondary, 0);
    assert_eq!(a[0].sub, 50);
    // [56,146): overlap 44 < 45 -> its own primary, and the first keeps sub 0.
    let mut a = vec![reg(100, 0, 100), reg(50, 56, 146)];
    mem_mark_primary_se(&opt, &mut a, 0);
    assert_eq!(a[1].secondary, -1);
    assert_eq!(a[0].sub, 0);
    // Touching but not overlapping ([100,150) vs [0,100)): e_min == b_max -> no overlap.
    let mut a = vec![reg(100, 0, 100), reg(50, 100, 150)];
    mem_mark_primary_se(&opt, &mut a, 0);
    assert_eq!(a[1].secondary, -1);
}

/// A region is only ever compared with primaries, in the order they became primary, and files
/// under the first one it overlaps.
#[test]
fn mark_primary_compares_against_primaries_only() {
    let opt = MemOpt::default();
    let mut a = vec![
        reg(100, 0, 60),  // primary 0
        reg(90, 50, 150), // overlap 10 < 30 with #0 -> primary 1
        reg(80, 40, 70),  // overlaps #0 (20 >= 15) and #1 (20 >= 10): files under #0, the first
        reg(70, 90, 150), // misses #0, overlaps #1 (60 >= 30) -> under #1
        reg(65, 45, 65),  // overlaps #0 (15 >= 10) -> under #0, even though #2 covers it entirely
    ];
    mem_mark_primary_se(&opt, &mut a, 7);
    let sec: Vec<i32> = a.iter().map(|r| r.secondary).collect();
    assert_eq!(sec, [-1, -1, 0, 1, 0]);
    assert_eq!(a[0].sub, 80, "first overlapping hit");
    assert_eq!(a[1].sub, 70);
    assert_eq!(a[2].sub, 0, "a secondary never collects sub");
}

/// ALT handling (`mem_mark_primary_se`, second round): primary-assembly regions are moved first and
/// re-marked among themselves; `secondary_all` keeps the first-round link remapped to new indices;
/// an ALT secondary gets `secondary = INT_MAX`; a primary-assembly hit shadowed by an ALT one gets
/// `alt_sc`.
#[test]
fn mark_primary_with_alt_regions() {
    let opt = MemOpt::default();
    let alt = |score, qb, qe| {
        let mut r = reg(score, qb, qe);
        r.is_alt = true;
        r
    };
    let mut a = vec![
        reg(50, 100, 150),
        alt(80, 0, 100),
        reg(97, 0, 100),
        alt(100, 0, 100),
    ];
    let n_pri = mem_mark_primary_se(&opt, &mut a, 3);
    assert_eq!(n_pri, 2);
    // Round 1 order: alt100, pa97, alt80, pa50. pa97 and alt80 are secondary to alt100 (rank 0);
    // alt100.sub = 97 and, the primary being ALT, 100-97 = 3 <= 7 counts as a near tie.
    // Round 2 order: pa97, pa50, alt100, alt80 (non-ALT first, then score).
    let got: Vec<(i32, bool, i32, i32, i32, i32, i32)> = a
        .iter()
        .map(|r| {
            (
                r.score,
                r.is_alt,
                r.secondary,
                r.secondary_all,
                r.sub,
                r.sub_n,
                r.alt_sc,
            )
        })
        .collect();
    assert_eq!(
        got,
        [
            // Re-marked alone among primary-assembly hits: primary, sub reset to 0. secondary_all
            // still points at alt100, now at index 2; alt_sc = 100 from round 1.
            (97, false, -1, 2, 0, 0, 100),
            (50, false, -1, -1, 0, 0, 0),
            // ALT regions keep round-1 sub/sub_n (only the first n_pri are reset).
            (100, true, -1, -1, 97, 1, 0),
            (80, true, i32::MAX, 2, 0, 0, 0),
        ]
    );
}

/// A primary-assembly primary does not count an overlapping ALT hit as a near tie
/// (`a[j].is_alt || !a[i].is_alt`), but does record its score as `sub` in round 1, which round 2
/// then clears.
#[test]
fn mark_primary_alt_shadow_not_counted_in_sub_n() {
    let opt = MemOpt::default();
    let mut a = vec![reg(100, 0, 100), reg(97, 0, 100)];
    a[1].is_alt = true;
    assert_eq!(mem_mark_primary_se(&opt, &mut a, 0), 1);
    assert_eq!(
        (a[0].score, a[0].sub, a[0].sub_n, a[0].secondary),
        (100, 0, 0, -1)
    );
    assert_eq!(a[0].secondary_all, -1);
    assert_eq!((a[1].secondary, a[1].secondary_all), (i32::MAX, 0));
    // Empty input: nothing to do, returns 0.
    assert_eq!(mem_mark_primary_se(&opt, &mut [], 0), 0);
}

// ------------------------------------------------------------------------------------------------
// mem_pestat_from / pestat_samples
// ------------------------------------------------------------------------------------------------

/// bwa-mem2's `mem_pestat` step 2 + 3 (`bwamem_pair.cpp`), transcribed.
fn c_pestat(mut q: [Vec<i64>; 4]) -> [(bool, i32, i32, f64, f64); 4] {
    let mut out = [(true, 0, 0, 0.0, 0.0); 4];
    for d in 0..4 {
        let v = &mut q[d];
        if v.len() < 10 {
            continue;
        }
        v.sort();
        let n = v.len() as f64;
        let p25 = v[(0.25 * n + 0.499) as usize] as i32;
        let p75 = v[(0.75 * n + 0.499) as usize] as i32;
        let iqr = f64::from(p75 - p25);
        let mut low = (f64::from(p25) - 2.0 * iqr + 0.499) as i32;
        if low < 1 {
            low = 1;
        }
        let high = (f64::from(p75) + 2.0 * iqr + 0.499) as i32;
        let inl = |x: i64| x >= i64::from(low) && x <= i64::from(high);
        let (mut avg, mut x) = (0.0f64, 0i32);
        for &s in v.iter().filter(|&&s| inl(s)) {
            avg += s as f64;
            x += 1;
        }
        avg /= f64::from(x);
        let mut std = 0.0f64;
        for &s in v.iter().filter(|&&s| inl(s)) {
            std += (s as f64 - avg) * (s as f64 - avg);
        }
        std = (std / f64::from(x)).sqrt();
        let mut low = (f64::from(p25) - 3.0 * iqr + 0.499) as i32;
        let mut high = (f64::from(p75) + 3.0 * iqr + 0.499) as i32;
        if f64::from(low) > avg - 4.0 * std {
            low = (avg - 4.0 * std + 0.499) as i32;
        }
        if f64::from(high) < avg + 4.0 * std {
            high = (avg + 4.0 * std + 0.499) as i32;
        }
        if low < 1 {
            low = 1;
        }
        out[d] = (false, low, high, avg, std);
    }
    let max = q.iter().map(Vec::len).max().unwrap();
    for d in 0..4 {
        if !out[d].0 && (q[d].len() as f64) < max as f64 * 0.05 {
            out[d].0 = true;
        }
    }
    out
}

fn tuple(p: &PeStat) -> (bool, i32, i32, f64, f64) {
    (p.failed, p.low, p.high, p.avg, p.std)
}

/// Hand-worked: n = 10, percentile indices (int)(2.5+.499) = 2 and (int)(7.5+.499) = 7.
#[test]
fn pestat_hand_worked() {
    // 100..=109: p25 = 102, p75 = 107, IQR 5. 2x fence [92, 117] keeps all: avg 104.5,
    // var = 2*(0.25+2.25+6.25+12.25+20.25)/10 = 8.25. 3x fence: 102-15+.499 -> 87,
    // 107+15+.499 -> 122; avg -/+ 4*sqrt(8.25) = 93.01/115.99 does not widen it.
    let fr: Vec<i64> = (100..110).rev().collect(); // unsorted on purpose
    let pes = mem_pestat_from([vec![], fr, vec![], vec![]]);
    assert!(pes[0].failed && pes[2].failed && pes[3].failed);
    assert_eq!(tuple(&pes[1]), (false, 87, 122, 104.5, 8.25f64.sqrt()));

    // Tight IQR, wide tails, so the +/- 4 std.dev rule widens both ends:
    // sorted [95,95,99,100,100,100,100,101,105,105]: p25 = 99, p75 = 101, IQR 2; 2x fence
    // [95, 105] keeps all; avg = 1000/10 = 100; var = (25+25+1+0+0+0+0+1+25+25)/10 = 10.2.
    // 3x fence: 99-6+.499 -> 93, 101+6+.499 -> 107. avg -/+ 4*3.19374 = 87.225/112.775, so
    // low = (int)(87.225+.499) = 87 and high = (int)(112.775+.499) = 113.
    let rr = vec![100, 105, 95, 100, 99, 105, 100, 101, 95, 100];
    let pes = mem_pestat_from([vec![], vec![], vec![], rr]);
    let (failed, low, high, avg, std) = tuple(&pes[3]);
    assert_eq!((failed, low, high, avg), (false, 87, 113, 100.0));
    assert_eq!(std, 10.2f64.sqrt());

    // IQR 0: [50, 100 x8, 150] -> p25 = p75 = 100, fence [100,100], std 0, low = high = 100.
    let mut ff = vec![100; 8];
    ff.push(50);
    ff.push(150);
    let pes = mem_pestat_from([ff, vec![], vec![], vec![]]);
    assert_eq!(tuple(&pes[0]), (false, 100, 100, 100.0, 0.0));

    // low clamps to 1: [1..=10] p25 3, p75 8 -> 3-15+.499 -> (int)-11.5 = -11 -> 1.
    let pes = mem_pestat_from([(1..=10).collect(), vec![], vec![], vec![]]);
    assert_eq!(pes[0].low, 1);
}

/// `failed`: fewer than 10 samples, or fewer than 5% of the most populated orientation's count.
#[test]
fn pestat_failed_flags() {
    let many: Vec<i64> = (0..200).map(|i| 300 + i % 50).collect();
    // 9 samples: under MIN_DIR_CNT.
    let pes = mem_pestat_from([
        vec![],
        many.clone(),
        (0..9).map(|i| 200 + i).collect(),
        vec![],
    ]);
    assert!(!pes[1].failed);
    assert!(pes[2].failed);
    // 10 vs 200: 10 < 200 * 0.05 = 10 is false -> kept.
    let ten: Vec<i64> = (0..10).map(|i| 200 + i).collect();
    let pes = mem_pestat_from([vec![], many.clone(), ten.clone(), vec![]]);
    assert!(!pes[2].failed);
    // 10 vs 220: 10 < 11 -> failed by the ratio rule.
    let more: Vec<i64> = (0..220).map(|i| 300 + i % 50).collect();
    let pes = mem_pestat_from([vec![], more, ten, vec![]]);
    assert!(pes[2].failed);
    assert!(!pes[1].failed);
    // All empty: all failed.
    assert!(mem_pestat_from(Default::default()).iter().all(|p| p.failed));
}

/// Random sample sets (normal-ish bulk plus outliers, varying sizes and orientations) against the
/// transcribed C, every field bit for bit.
#[test]
fn pestat_matches_c_on_random_samples() {
    let mut rng = Lcg(0x9e57_a7);
    for case in 0..150 {
        let mut q: [Vec<i64>; 4] = Default::default();
        for v in q.iter_mut() {
            let n = rng.pick(&[0usize, 5, 9, 10, 11, 25, 60, 200, 400]);
            let center = 50 + (rng.next() % 600) as i64;
            let spread = 1 + (rng.next() % 80) as i64;
            for _ in 0..n {
                let x = if rng.next().is_multiple_of(20) {
                    1 + (rng.next() % 10_000) as i64 // outlier
                } else {
                    // Sum of three uniforms: a cheap bell shape.
                    center - spread
                        + (0..3)
                            .map(|_| (rng.next() % (2 * spread as u64 / 3 + 1)) as i64)
                            .sum::<i64>()
                };
                v.push(x.max(1));
            }
        }
        let want = c_pestat(q.clone());
        let got = mem_pestat_from(q);
        for d in 0..4 {
            let g = tuple(&got[d]);
            let w = want[d];
            if w.0 {
                assert!(g.0, "case {case} dir {d}: expected failed");
                continue;
            }
            assert_eq!(
                (g.0, g.1, g.2, g.3.to_bits(), g.4.to_bits()),
                (w.0, w.1, w.2, w.3.to_bits(), w.4.to_bits()),
                "case {case} dir {d}: got {g:?} want {w:?}"
            );
        }
    }
}

/// `pestat_samples`: orientation from the two top hits' `rb` (`mem_infer_dir`), and the filters
/// (unmapped end, ambiguous end, different contig, zero or over-`max_ins` insert).
#[test]
fn pestat_samples_orientation_and_filters() {
    let opt = MemOpt::default(); // max_ins 10000, mask_level 0.5, min_seed_len*a = 19
    let l_pac = 100_000i64;
    let at = |rb: i64| {
        let mut r = reg(100, 0, 100);
        r.rb = rb;
        r.re = rb + 100;
        vec![r]
    };
    // Reverse-strand coordinate of forward position p is 2*l_pac - 1 - p.
    let rev = |p: i64| 2 * l_pac - 1 - p;
    let pairs: Vec<(Vec<MemAlnReg>, Vec<MemAlnReg>)> = vec![
        // FR: read 2 reverse; p2 = 400 > 100 -> dir 1 ^ 0 = 1, dist 300.
        (at(100), at(rev(400))),
        // RF: p2 = 49 < 100 -> 1 ^ 3 = 2, dist 51.
        (at(100), at(rev(49))),
        // FF: same strand, p2 = 300 > 100 -> 0, dist 200.
        (at(100), at(300)),
        // RR: same strand, p2 = 50 < 100 -> 3, dist 50.
        (at(100), at(50)),
        // Both reverse: same strand, b2 > b1 -> 0, dist 100.
        (at(rev(900)), at(rev(800))),
        // Insert exactly max_ins is kept (dir 0, 10000) ...
        (at(0), at(10_000)),
        // ... one more is dropped.
        (at(0), at(10_001)),
        // Zero insert dropped.
        (at(500), at(500)),
        // Unmapped end dropped.
        (vec![], at(500)),
        (at(500), vec![]),
    ];
    let mut regs: Vec<&[MemAlnReg]> = Vec::new();
    for (a, b) in &pairs {
        regs.push(a);
        regs.push(b);
    }
    // Different contig.
    let mut other = at(700);
    other[0].rid = 1;
    let base = at(600);
    regs.push(&base);
    regs.push(&other);
    // Ambiguous: read 1's second hit overlaps the top one with score 81 > 0.8 * 100 -> dropped;
    // 80 is not > 80 -> kept (dir 0, dist 300). A non-overlapping second hit is ignored: cal_sub
    // falls back to 19.
    let mut amb81 = at(1000);
    amb81.push(reg(81, 0, 100));
    let mut amb80 = at(1000);
    amb80.push(reg(80, 0, 100));
    let mut far = at(2000);
    far.push(reg(99, 100, 150));
    let mate = at(1300);
    let mate2 = at(2400);
    regs.extend([
        &amb81[..],
        &mate[..],
        &amb80[..],
        &mate[..],
        &far[..],
        &mate2[..],
    ]);
    // Trailing unpaired read is ignored.
    let lone = at(5);
    regs.push(&lone);

    let s = pestat_samples(&opt, l_pac, &regs);
    assert_eq!(s[0], vec![200, 100, 10_000, 300, 400]);
    assert_eq!(s[1], vec![300]);
    assert_eq!(s[2], vec![51]);
    assert_eq!(s[3], vec![50]);
}

// ------------------------------------------------------------------------------------------------
// CIGAR, pa:f, SAM byte writers
// ------------------------------------------------------------------------------------------------

/// `len << 4 | op`, ops 0..=4 = M I D S H.
fn op(len: u32, c: u32) -> u32 {
    len << 4 | c
}

#[test]
fn cigar_string_formats_all_ops() {
    assert_eq!(cigar_string(&[]), "*");
    let c = [
        op(5, 3),
        op(90, 0),
        op(2, 1),
        op(3, 2),
        op(50, 0),
        op(10, 4),
    ];
    assert_eq!(cigar_string(&c), "5S90M2I3D50M10H");
    assert_eq!(cigar_string(&[op(1, 0)]), "1M");
    // Lengths up to 2^28 - 1 (the 28 bits above the op code).
    assert_eq!(cigar_string(&[op((1 << 28) - 1, 0)]), "268435455M");
}

/// `add_cigar`: supplementary records (`which != 0`) hard-clip, the primary soft-clips (S and H
/// both normalised), and `-Y` or an ALT hit keep the stored op.
#[test]
fn cigar_string_which_clip_rewrite() {
    let c = [op(5, 3), op(140, 0), op(1, 1), op(2, 2), op(4, 4)];
    assert_eq!(cigar_string_which(&c, 0, false, false), "5S140M1I2D4S");
    assert_eq!(cigar_string_which(&c, 1, false, false), "5H140M1I2D4H");
    assert_eq!(cigar_string_which(&c, 7, false, false), "5H140M1I2D4H");
    // ALT or -Y: verbatim.
    assert_eq!(cigar_string_which(&c, 1, true, false), "5S140M1I2D4H");
    assert_eq!(cigar_string_which(&c, 1, false, true), "5S140M1I2D4H");
    assert_eq!(cigar_string_which(&c, 0, false, true), "5S140M1I2D4H");
    assert_eq!(cigar_string_which(&[], 1, false, false), "*");
    // No clip: identical to cigar_string for any `which`.
    let m = [op(100, 0), op(3, 1), op(47, 0)];
    assert_eq!(cigar_string_which(&m, 1, false, false), cigar_string(&m));
}

/// `printf("%.3f", (double)score / alt_sc)`: exact binary ties round half to even (glibc), all
/// others to nearest. Only dyadic ratios are used, whose decimal value is exact.
#[test]
fn format_pa_matches_printf() {
    let cases = [
        (1, 1, "1.000"),
        (100, 100, "1.000"),
        (150, 100, "1.500"),
        (2, 3, "0.667"),  // 0.6666..
        (1, 3, "0.333"),  // 0.3333..
        (1, 8, "0.125"),  // exact
        (1, 16, "0.062"), // 62.5 tie -> even 62
        (3, 16, "0.188"), // 187.5 tie -> even 188
        (5, 16, "0.312"), // 312.5 tie -> even 312
        (7, 16, "0.438"), // 437.5 tie -> even 438
        (1, 32, "0.031"), // 31.25
        (1, 64, "0.016"), // 15.625
        (3, 64, "0.047"), // 46.875
        (0, 50, "0.000"),
        (199, 2, "99.500"),
        (1, 2048, "0.000"), // 0.488..
    ];
    for (s, a, want) in cases {
        assert_eq!(format_pa(s, a), want, "{s}/{a}");
    }
}

/// The writers append; they never touch what is already in the buffer.
#[test]
fn emit_writers_append_and_transform() {
    let mut out = b"X\t".to_vec();
    push_int(&mut out, i64::MIN);
    out.push(b' ');
    push_int(&mut out, -7);
    out.push(b' ');
    push_int(&mut out, 0);
    assert_eq!(out, b"X\t-9223372036854775808 -7 0");

    let mut s = String::from("NM:i:");
    push_int_str(&mut s, 0);
    push_int_str(&mut s, -42);
    assert_eq!(s, "NM:i:0-42");

    // Reverse complement of ACGTN + NNA (codes 0 1 2 3 4 4 4 0): TNNNACGT.
    let mut out = b"pre".to_vec();
    push_seq_rev(&mut out, &[0, 1, 2, 3, 4, 4, 4, 0]);
    assert_eq!(out, b"preTNNNACGT");

    let mut out = b"q".to_vec();
    push_qual_rev(&mut out, b"!#%I");
    assert_eq!(out, b"qI%#!");

    // XR: `\tXR:Z:` then the comment with tabs turned into spaces (a tab would end the field);
    // an empty comment writes nothing at all.
    let mut out = b"rec".to_vec();
    push_xr(&mut out, b"a\tb c\t\td");
    assert_eq!(out, b"rec\tXR:Z:a b c  d");
    let mut out = Vec::new();
    push_xr(&mut out, b"");
    assert!(out.is_empty());
}
