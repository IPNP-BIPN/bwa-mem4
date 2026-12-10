//! Round-1 SMEMs (`collect_smems`) against a brute-force SMEM definition over `testdata/tiny`, and
//! `seeds_from_smem` occurrence sampling against a naively sorted suffix array.
//!
//! Text model: T = forward ++ reverse complement of the reference (2L bases), sentinel smallest.
//! BWT row 0 is the sentinel suffix, rows 1..=2L the sorted suffixes of T. For a pattern P,
//! `k` = 1 + #{suffixes < P} and `s` = #{suffixes with prefix P}.
//!
//! SMEM definition (bwa's `getSMEMsAllPosOneThread` with `min_intv = t`): for each read offset m,
//! let e(m) be the largest end such that `read[m..=e]` contains no N and occurs at least t times
//! in T (undefined when `read[m]` alone does not). `[m, e(m)]` is an SMEM iff e(m) is defined and
//! m == 0 or e(m-1) is undefined or e(m-1) < e(m): it is right-maximal by construction and
//! left-maximal because `[m-1, e(m)]` would otherwise qualify. SMEMs shorter than `min_seed_len`
//! are dropped. `l` is not compared: the production walk leaves it stale by design.

use bwa_core::MemOpt;
use bwa_index::{FmIndex, Smem};
use bwa_seed::{collect_smems, mem_collect_smem, seeds_from_smem};
use std::path::Path;
use std::sync::LazyLock;

const TINY: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../testdata/tiny/tiny.fa");

struct Oracle {
    fm: FmIndex,
    text: Vec<u8>,
    /// `sa[i]` = start of the suffix at BWT row `i + 1`.
    sa: Vec<u32>,
}

static OR: LazyLock<Oracle> = LazyLock::new(|| {
    let fm = FmIndex::load(Path::new(TINY)).unwrap();
    // `reference()` is checked against tiny.fa itself in bwa-index's tests.
    let text = fm.reference();
    let mut sa: Vec<u32> = (0..text.len() as u32).collect();
    sa.sort_unstable_by(|&a, &b| text[a as usize..].cmp(&text[b as usize..]));
    Oracle { fm, text, sa }
});

/// Naive `(k, s)` of `pat` (codes 0..=3).
fn interval(pat: &[u8]) -> (i64, i64) {
    let o = &*OR;
    let less = o.sa.partition_point(|&p| &o.text[p as usize..] < pat);
    let upto = o.sa.partition_point(|&p| {
        let suf = &o.text[p as usize..];
        suf < pat || suf.starts_with(pat)
    });
    (1 + less as i64, (upto - less) as i64)
}

/// SA value of BWT row `row`.
fn sa_of(row: i64) -> i64 {
    if row == 0 {
        OR.text.len() as i64
    } else {
        i64::from(OR.sa[row as usize - 1])
    }
}

/// Brute-force SMEMs of `read` as sorted `(m, n, k, s)`.
fn brute_smems(read: &[u8], min_seed_len: i32, min_intv: i64) -> Vec<(u32, u32, i64, i64)> {
    let n = read.len();
    // e[m]: inclusive end of the longest qualifying match from m. `read[m..=e(m-1)]` is a suffix of
    // a qualifying match, so it qualifies too: the scan from m starts past e(m-1).
    let mut e: Vec<Option<usize>> = Vec::with_capacity(n);
    for m in 0..n {
        let mut end = match m.checked_sub(1).and_then(|p| e[p]) {
            Some(ep) if ep >= m => Some(ep),
            _ => None,
        };
        let mut j = end.map_or(m, |x| x + 1);
        while j < n && read[j] < 4 && interval(&read[m..=j]).1 >= min_intv {
            end = Some(j);
            j += 1;
        }
        e.push(end);
    }
    let mut out = Vec::new();
    for m in 0..n {
        let Some(em) = e[m] else { continue };
        let left_maximal = m == 0 || e[m - 1].is_none_or(|ep| ep < em);
        if left_maximal && (em - m + 1) as i32 >= min_seed_len {
            let (k, s) = interval(&read[m..=em]);
            out.push((m as u32, em as u32, k, s));
        }
    }
    out
}

fn key(v: &[Smem]) -> Vec<(u32, u32, i64, i64)> {
    let mut k: Vec<_> = v.iter().map(|s| (s.m, s.n, s.k, s.s)).collect();
    k.sort_unstable();
    k
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self, n: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) % n
    }
}

/// Reads cut from T (both strands, so reverse-strand reads too), with 0-4 planted mismatches and
/// sometimes an N; a few from the repetitive start of the contig.
fn reads() -> Vec<Vec<u8>> {
    let t = &OR.text;
    let mut rng = Lcg(0xb7a_5eed);
    let mut out = Vec::new();
    for i in 0..48 {
        let len = 40 + rng.next(111) as usize;
        let at = if i < 4 {
            rng.next(60) as usize
        } else {
            rng.next((t.len() - len) as u64) as usize
        };
        let mut r = t[at..at + len].to_vec();
        for _ in 0..rng.next(5) {
            let p = rng.next(len as u64) as usize;
            r[p] = (r[p] + 1 + rng.next(3) as u8) & 3;
        }
        if rng.next(5) == 0 {
            let p = rng.next(len as u64) as usize;
            r[p] = 4;
        }
        out.push(r);
    }
    out
}

#[test]
fn collect_smems_equals_the_brute_force_definition() {
    let fm = &OR.fm;
    let (mut overlapping, mut repeated, mut total) = (0, 0, 0);
    for (msl, mi) in [(19, 1i64), (11, 1), (8, 1), (25, 1)] {
        for (r, read) in reads().iter().enumerate() {
            let want = brute_smems(read, msl, mi);
            let got = key(&collect_smems(fm, read, msl, mi));
            assert_eq!(got, want, "read {r} msl {msl} min_intv {mi}: {read:?}");
            total += want.len();
            repeated += want.iter().filter(|w| w.3 > 1).count();
            overlapping += want.windows(2).filter(|w| w[1].0 <= w[0].1).count();
        }
    }
    // The fixture must exercise what the definition is about.
    assert!(total > 100, "{total} SMEMs");
    assert!(overlapping > 10, "{overlapping} overlapping SMEM pairs");
    assert!(repeated > 10, "{repeated} SMEMs with s > 1");
}

#[test]
fn collect_smems_with_an_occurrence_floor_equals_the_brute_force_definition() {
    // min_intv > 1 (round 2 asks for parent.s + 1): matches must occur at least that often.
    let fm = &OR.fm;
    let mut nonempty = 0;
    for mi in [2i64, 3] {
        for (r, read) in reads().iter().enumerate().take(24) {
            let want = brute_smems(read, 11, mi);
            nonempty += usize::from(!want.is_empty());
            assert_eq!(
                key(&collect_smems(fm, read, 11, mi)),
                want,
                "read {r} min_intv {mi}"
            );
        }
    }
    assert!(nonempty > 3, "{nonempty} reads with repeated SMEMs");
}

#[test]
fn collect_smems_on_degenerate_reads() {
    let fm = &OR.fm;
    // Empty, all N, shorter than min_seed_len, and an exact 30-mer split by an N in the middle.
    assert!(collect_smems(fm, &[], 19, 1).is_empty());
    assert!(collect_smems(fm, &[4; 50], 19, 1).is_empty());
    let t = &OR.text;
    assert!(collect_smems(fm, &t[1000..1010], 19, 1).is_empty());
    let mut r = t[5000..5061].to_vec();
    r[30] = 4;
    let got = key(&collect_smems(fm, &r, 19, 1));
    assert_eq!(got, brute_smems(&r, 19, 1));
    assert!(
        got.iter().all(|&(m, n, _, _)| n < 30 || m > 30),
        "no SMEM covers the N"
    );
}

#[test]
fn mem_collect_smem_with_rounds_2_and_3_off_is_round_1() {
    // Round 2 needs an SMEM of at least min_seed_len * split_factor bases; round 3 needs
    // max_mem_intv > 0. With both off the result is exactly round 1.
    let mut opt = MemOpt::default();
    opt.split_factor = 1000.0;
    opt.max_mem_intv = 0;
    for (r, read) in reads().iter().enumerate() {
        assert_eq!(
            key(&mem_collect_smem(&OR.fm, read, &opt)),
            brute_smems(read, opt.min_seed_len, 1),
            "read {r}"
        );
    }
}

#[test]
fn mem_collect_smem_defaults_keep_round_1_and_add_only_exact_matches() {
    let opt = MemOpt::default();
    let mut added = 0;
    for (r, read) in reads().iter().enumerate() {
        let got = key(&mem_collect_smem(&OR.fm, read, &opt));
        let round1 = brute_smems(read, opt.min_seed_len, 1);
        for w in &round1 {
            assert!(got.contains(w), "read {r}: round-1 SMEM {w:?} missing");
        }
        added += got.len() - round1.len();
        for &(m, n, k, s) in &got {
            let sub = &read[m as usize..=n as usize];
            assert!(sub.iter().all(|&c| c < 4), "read {r}: seed over an N");
            assert!(
                (n - m + 1) as i32 >= opt.min_seed_len,
                "read {r}: short seed"
            );
            assert_eq!((k, s), interval(sub), "read {r}: interval of [{m}, {n}]");
        }
    }
    assert!(added > 0, "rounds 2/3 added nothing on this fixture");
}

#[test]
fn seeds_from_smem_samples_rows_with_a_floored_stride_up_to_max_occ() {
    let o = &*OR;
    // Short patterns occur many times; S is their occurrence count in T.
    for pat in [&[0u8, 3, 0, 3][..], &[1, 2, 1], &[3, 3, 3, 0, 3, 3]] {
        let (k, s) = interval(pat);
        assert!(s > 20, "{pat:?} occurs {s} times");
        let smem = Smem {
            m: 7,
            n: 7 + pat.len() as u32 - 1,
            k,
            l: 0,
            s,
        };
        for max_occ in [1i32, 3, 4, 7, (s - 1) as i32, s as i32, s as i32 + 5, 500] {
            // bwa-mem2 get_sa_entries: step = s / max_occ (floored) when s > max_occ, else 1;
            // rows k, k + step, ... inside [k, k + s), at most max_occ of them.
            let step = if s > i64::from(max_occ) {
                s / i64::from(max_occ)
            } else {
                1
            };
            let rows: Vec<i64> = (0..)
                .map(|i| k + i * step)
                .take_while(|&row| row < k + s)
                .take(max_occ as usize)
                .collect();
            assert_eq!(rows.len() as i64, s.min(i64::from(max_occ)));
            let seeds = seeds_from_smem(&o.fm, &smem, max_occ);
            let got: Vec<i64> = seeds.iter().map(|x| x.rbeg).collect();
            let want: Vec<i64> = rows.iter().map(|&row| sa_of(row)).collect();
            assert_eq!(got, want, "{pat:?} s {s} max_occ {max_occ}");
            for x in &seeds {
                assert_eq!(
                    (x.qbeg, x.len, x.score),
                    (7, pat.len() as i32, pat.len() as i32)
                );
                let at = x.rbeg as usize;
                assert_eq!(&o.text[at..at + pat.len()], pat, "rbeg {at}");
            }
        }
    }
    // An interval that does not occur yields no seed.
    let none = Smem {
        m: 0,
        n: 9,
        k: 5,
        l: 0,
        s: 0,
    };
    assert!(seeds_from_smem(&o.fm, &none, 500).is_empty());
}

#[test]
fn every_seed_of_every_smem_matches_the_read_in_the_text() {
    let o = &*OR;
    let opt = MemOpt::default();
    let mut n_seeds = 0;
    for read in reads() {
        for sm in mem_collect_smem(&o.fm, &read, &opt) {
            let sub = &read[sm.m as usize..=sm.n as usize];
            let seeds = seeds_from_smem(&o.fm, &sm, opt.max_occ);
            assert_eq!(seeds.len() as i64, sm.s.min(i64::from(opt.max_occ)));
            for x in seeds {
                let at = x.rbeg as usize;
                assert_eq!(&o.text[at..at + sub.len()], sub);
                assert_eq!(x.qbeg, sm.m as i32);
                n_seeds += 1;
            }
        }
    }
    assert!(n_seeds > 50);
}
