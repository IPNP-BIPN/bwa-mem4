//! Batched extension and mate-rescue kernels against the scalar reference on job shapes and
//! scoring parameters the in-crate tests leave out: query lengths 1-3, query lengths past 255,
//! empty targets, seed scores near the i16 ceiling, asymmetric gaps, N scores other than -1 and
//! non-uniform matrices. Tier-independent: whatever kernel the host dispatches to is compared with
//! `bwa_extend`'s scalar `ksw_extend2` / `ksw_align2`; no test asserts which path ran.

use bwa_extend::{ksw_align2, ksw_extend2, ExtendJob, ExtendResult, KswAlignResult, SwBackend};
use bwa_neon::batched::{batched_extend, batched_extend_scalar};
use bwa_neon::{batched_ksw_align2, batched_mate_rescue, KswJob, NeonBackend};

struct Lcg(u64);
impl Lcg {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) % n
    }
}

/// bwa's matrix shape with a configurable N score.
fn mat5(a: i8, b: i8, n: i8) -> Vec<i8> {
    let mut m = vec![n; 25];
    for t in 0..4 {
        for q in 0..4 {
            m[t * 5 + q] = if t == q { a } else { -b };
        }
    }
    m
}

/// A transition/transversion matrix (A<->G, C<->T cheaper), which is not bwa's uniform shape.
fn ts_tv(a: i8, ts: i8, tv: i8) -> Vec<i8> {
    let mut m = mat5(a, tv, -1);
    for (x, y) in [(0, 2), (2, 0), (1, 3), (3, 1)] {
        m[x * 5 + y] = -ts;
    }
    m
}

/// Query of `qlen` bases (N at ~3%) and a target of `tlen` bases that mostly copies it.
fn pair(rng: &mut Lcg, qlen: usize, tlen: usize) -> (Vec<u8>, Vec<u8>) {
    let q: Vec<u8> = (0..qlen)
        .map(|_| {
            if rng.below(33) == 0 {
                4
            } else {
                rng.below(4) as u8
            }
        })
        .collect();
    let t: Vec<u8> = (0..tlen)
        .map(|i| {
            if i < qlen && rng.below(10) != 0 {
                q[i]
            } else {
                rng.below(5) as u8
            }
        })
        .collect();
    (q, t)
}

struct Params {
    mat: Vec<i8>,
    gaps: (i32, i32, i32, i32),
    w: i32,
    end_bonus: i32,
    zdrop: i32,
}

fn random_params(rng: &mut Lcg, round: usize) -> Params {
    let a = 1 + rng.below(3) as i8;
    let b = 1 + rng.below(5) as i8;
    let mat = match round % 4 {
        0 => mat5(a, b, -1),
        1 => mat5(a, b, 0),
        2 => mat5(a, b, -(1 + rng.below(4) as i8)),
        _ => ts_tv(a, 1 + rng.below(2) as i8, 2 + rng.below(4) as i8),
    };
    Params {
        mat,
        gaps: (
            rng.below(9) as i32,
            1 + rng.below(3) as i32,
            rng.below(9) as i32,
            1 + rng.below(3) as i32,
        ),
        w: [5, 30, 100, 500][rng.below(4) as usize],
        end_bonus: rng.below(10) as i32,
        zdrop: [0, 20, 100][rng.below(3) as usize],
    }
}

/// What `bwa-mem`'s extension caller reads of an [`ExtendResult`]: score, qle, tle and max_off
/// always; the clip decision `gscore > 0 && gscore > score - end_bonus` (`end_bonus` is the
/// caller's `pen_clip`); and gscore/gtle only when that decision extends to the end. The SIMD
/// path's tight band and exact early stop are documented to move gscore/gtle only outside this
/// (`batched.rs`, `exact_stop_enabled`), and in a non-test build of the library they are on.
fn seen(r: &ExtendResult, end_bonus: i32) -> (i32, i32, i32, i32, Option<(i32, i32)>) {
    let to_end = r.gscore > 0 && r.gscore > r.score - end_bonus;
    (
        r.score,
        r.qle,
        r.tle,
        r.max_off,
        to_end.then_some((r.gscore, r.gtle)),
    )
}

/// `batched_extend_scalar` equals per-job `ksw_extend2` field for field; `batched_extend` and
/// `NeonBackend::extend_batch` equal it on what the caller reads ([`seen`]).
fn check_extend_batch(jobs: &[ExtendJob], p: &Params, ctx: &str) {
    let (od, ed, oi, ei) = p.gaps;
    let (w, eb, zd) = (p.w, p.end_bonus, p.zdrop);
    let want: Vec<_> = jobs
        .iter()
        .map(|j| {
            ksw_extend2(
                j.query, j.target, 5, &p.mat, od, ed, oi, ei, w, eb, zd, j.h0,
            )
        })
        .collect();
    let simd = batched_extend(jobs, 5, &p.mat, od, ed, oi, ei, w, eb, zd);
    let scalar = batched_extend_scalar(jobs, 5, &p.mat, od, ed, oi, ei, w, eb, zd);
    let backend = NeonBackend.extend_batch(jobs, 5, &p.mat, od, ed, oi, ei, w, eb, zd);
    for (k, j) in jobs.iter().enumerate() {
        let c = format!(
            "{ctx} job {k}: qlen {} tlen {} h0 {} gaps {:?} w {w} eb {eb} zdrop {zd} mat {:?}",
            j.query.len(),
            j.target.len(),
            j.h0,
            p.gaps,
            p.mat
        );
        assert_eq!(seen(&simd[k], eb), seen(&want[k], eb), "batched_extend {c}");
        assert_eq!(scalar[k], want[k], "batched_extend_scalar {c}");
        assert_eq!(
            seen(&backend[k], eb),
            seen(&want[k], eb),
            "NeonBackend::extend_batch {c}"
        );
    }
    assert_eq!((simd.len(), scalar.len()), (jobs.len(), jobs.len()));
}

/// Query lengths 1-3 and empty targets, mixed into batches with ordinary jobs so the short ones
/// share SIMD groups with long ones.
#[test]
fn extend_tiny_queries_and_empty_targets() {
    let mut rng = Lcg(0x7e57_0001);
    for round in 0..60 {
        let p = random_params(&mut rng, round);
        let mut bufs = Vec::new();
        for k in 0..24 {
            let qlen = if k % 3 == 2 {
                4 + rng.below(80) as usize
            } else {
                1 + rng.below(3) as usize
            };
            let tlen = match k % 4 {
                0 => 0,
                1 => 1 + rng.below(3) as usize,
                _ => qlen + rng.below(20) as usize,
            };
            bufs.push(pair(&mut rng, qlen, tlen));
        }
        let jobs: Vec<ExtendJob> = bufs
            .iter()
            .map(|(q, t)| ExtendJob {
                query: q,
                target: t,
                h0: 1 + rng.below(40) as i32,
            })
            .collect();
        check_extend_batch(&jobs, &p, &format!("round {round}"));
    }
}

/// Query lengths past 255 (the u8 column limit) with read-scale seeds.
#[test]
fn extend_long_queries() {
    let mut rng = Lcg(0x7e57_0002);
    for round in 0..8 {
        let p = random_params(&mut rng, round);
        let bufs: Vec<_> = (0..6)
            .map(|_| {
                let qlen = 250 + rng.below(150) as usize;
                {
                    let tlen = qlen + rng.below(40) as usize;
                    pair(&mut rng, qlen, tlen)
                }
            })
            .collect();
        let jobs: Vec<ExtendJob> = bufs
            .iter()
            .map(|(q, t)| ExtendJob {
                query: q,
                target: t,
                h0: 1 + rng.below(100) as i32,
            })
            .collect();
        check_extend_batch(&jobs, &p, &format!("round {round}"));
    }
}

/// Seed scores whose extension ends near or beyond `i16::MAX`, so any 16-bit kernel must either
/// hold the value exactly or hand the job to a wider path.
#[test]
fn extend_seed_scores_near_i16_ceiling() {
    let mut rng = Lcg(0x7e57_0003);
    for round in 0..12 {
        let p = random_params(&mut rng, round);
        let bufs: Vec<_> = (0..16)
            .map(|_| {
                let qlen = 1 + rng.below(120) as usize;
                {
                    let tlen = qlen + rng.below(10) as usize;
                    pair(&mut rng, qlen, tlen)
                }
            })
            .collect();
        let jobs: Vec<ExtendJob> = bufs
            .iter()
            .enumerate()
            .map(|(k, (q, t))| ExtendJob {
                query: q,
                target: t,
                // Around the ceiling minus the best reachable gain, on both sides of it.
                h0: 32767 - 3 * q.len() as i32 + rng.below(400) as i32 - 200 + (k as i32 % 2),
            })
            .collect();
        check_extend_batch(&jobs, &p, &format!("round {round}"));
    }
}

/// Single-job `NeonBackend::extend` on the same awkward parameter space (caller-read fields).
#[test]
fn neon_backend_single_extend_matches_scalar() {
    let mut rng = Lcg(0x7e57_0004);
    for round in 0..300 {
        let p = random_params(&mut rng, round);
        let qlen = 1 + rng.below(if round % 10 == 0 { 300 } else { 40 }) as usize;
        let tlen = rng.below(qlen as u64 + 20) as usize;
        let (q, t) = pair(&mut rng, qlen, tlen);
        let h0 = 1 + rng.below(60) as i32;
        let (od, ed, oi, ei) = p.gaps;
        let want = ksw_extend2(
            &q,
            &t,
            5,
            &p.mat,
            od,
            ed,
            oi,
            ei,
            p.w,
            p.end_bonus,
            p.zdrop,
            h0,
        );
        let got = NeonBackend.extend(
            &q,
            &t,
            5,
            &p.mat,
            od,
            ed,
            oi,
            ei,
            p.w,
            p.end_bonus,
            p.zdrop,
            h0,
        );
        assert_eq!(
            seen(&got, p.end_bonus),
            seen(&want, p.end_bonus),
            "round {round} qlen {qlen} tlen {tlen}"
        );
    }
}

// ------------------------------------------------------------------------------------------------
// Mate rescue
// ------------------------------------------------------------------------------------------------

/// The kernel width `mem_matesw` picks for `ksw_align2`; it changes `score2`.
fn lanes(qlen: usize, max_sc: i32) -> usize {
    if qlen as i32 * max_sc < 250 {
        16
    } else {
        8
    }
}

fn rescue_jobs(rng: &mut Lcg, n: usize, long: bool) -> Vec<(Vec<u8>, Vec<u8>)> {
    (0..n)
        .map(|k| {
            let qlen = match k % 4 {
                0 => 1 + rng.below(3) as usize,
                _ if long => 256 + rng.below(60) as usize,
                _ => 4 + rng.below(140) as usize,
            };
            let tlen = qlen + rng.below(if long { 80 } else { 300 }) as usize;
            let (q, mut t) = pair(rng, qlen, qlen);
            // Plant the (noisy) query copy somewhere inside a random window.
            let mut window: Vec<u8> = (0..tlen).map(|_| rng.below(5) as u8).collect();
            let at = rng.below((tlen - qlen + 1) as u64) as usize;
            window[at..at + qlen].swap_with_slice(&mut t);
            (q, window)
        })
        .collect()
}

fn rescue_params(rng: &mut Lcg, round: usize) -> (Vec<i8>, i32, (i32, i32, i32, i32), i32) {
    let a = [1i8, 1, 2, 3][round % 4];
    let mat = match round % 3 {
        0 => mat5(a, 1 + rng.below(5) as i8, -1),
        1 => mat5(a, 1 + rng.below(5) as i8, -(rng.below(3) as i8)),
        _ => ts_tv(a, 1 + rng.below(2) as i8, 2 + rng.below(4) as i8),
    };
    let gaps = (
        1 + rng.below(8) as i32,
        1 + rng.below(3) as i32,
        1 + rng.below(8) as i32,
        1 + rng.below(3) as i32,
    );
    let max_sc = i32::from(a);
    (mat, max_sc, gaps, 19 * max_sc)
}

fn scalar_align(
    q: &[u8],
    t: &[u8],
    mat: &[i8],
    g: (i32, i32, i32, i32),
    minsc: i32,
    max_sc: i32,
) -> KswAlignResult {
    ksw_align2(
        q,
        t,
        5,
        mat,
        g.0,
        g.1,
        g.2,
        g.3,
        minsc,
        max_sc,
        lanes(q.len(), max_sc),
    )
}

/// `batched_ksw_align2` equals `ksw_align2` on every field; `batched_mate_rescue` equals it where
/// the score reaches `minsc` and otherwise reports `score < minsc` with no start (`qb = tb = -1`),
/// its documented contract.
fn check_rescue(
    bufs: &[(Vec<u8>, Vec<u8>)],
    mat: &[i8],
    max_sc: i32,
    g: (i32, i32, i32, i32),
    minsc: i32,
    ctx: &str,
) {
    let jobs: Vec<KswJob> = bufs
        .iter()
        .map(|(q, t)| KswJob {
            query: q,
            target: t,
        })
        .collect();
    let all = batched_ksw_align2(&jobs, 5, mat, g.0, g.1, g.2, g.3, minsc, max_sc);
    let rescued = batched_mate_rescue(&jobs, 5, mat, g.0, g.1, g.2, g.3, minsc, max_sc);
    assert_eq!((all.len(), rescued.len()), (jobs.len(), jobs.len()));
    for (k, (q, t)) in bufs.iter().enumerate() {
        let want = scalar_align(q, t, mat, g, minsc, max_sc);
        let c = format!(
            "{ctx} job {k}: qlen {} tlen {} gaps {g:?} minsc {minsc} mat {mat:?}",
            q.len(),
            t.len()
        );
        assert_eq!(all[k], want, "batched_ksw_align2 {c}");
        if want.score >= minsc {
            assert_eq!(rescued[k], want, "batched_mate_rescue {c}");
        } else {
            let r = rescued[k];
            assert!(
                r.score < minsc && r.qb == -1 && r.tb == -1,
                "batched_mate_rescue {c}: {r:?}"
            );
        }
    }
}

#[test]
fn rescue_tiny_queries_asymmetric_gaps_and_matrices() {
    let mut rng = Lcg(0x7e57_0005);
    let mut hits = 0;
    for round in 0..24 {
        let (mat, max_sc, g, minsc) = rescue_params(&mut rng, round);
        let bufs = rescue_jobs(&mut rng, 24, false);
        // Low minsc on odd rounds so the reverse pass and score2 list run for short queries too.
        let minsc = if round % 2 == 1 {
            1 + rng.below(6) as i32
        } else {
            minsc
        };
        check_rescue(&bufs, &mat, max_sc, g, minsc, &format!("round {round}"));
        hits += bufs
            .iter()
            .filter(|(q, t)| scalar_align(q, t, &mat, g, minsc, max_sc).qb >= 0)
            .count();
    }
    assert!(hits > 200, "only {hits} jobs ran the start recovery");
}

/// Mates longer than 255 bases (i16 kernels, wide padding).
#[test]
fn rescue_long_queries() {
    let mut rng = Lcg(0x7e57_0006);
    for round in 0..4 {
        let (mat, max_sc, g, minsc) = rescue_params(&mut rng, round);
        let bufs = rescue_jobs(&mut rng, 8, true);
        check_rescue(&bufs, &mat, max_sc, g, minsc, &format!("round {round}"));
    }
}
