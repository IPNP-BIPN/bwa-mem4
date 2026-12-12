//! Chain building, weighting and filtering against bwa-mem2's `bwamem.c` semantics
//! (`test_and_merge`, `mem_chain`, `mem_chain_weight`, `mem_chain_flt`).
//!
//! Every expected value is either hand-worked (arithmetic in the comments) or comes from the small
//! naive model of `mem_chain` in [`naive_chains`], written from the C. The merge is driven through
//! [`build_chains_from_resolved`] with a hand-built two-contig [`BntSeq`], so no FM index is needed.
//! Weights are kept distinct and chain positions unique wherever the result would otherwise depend on
//! the klib introsort / kbtree tie order (those are covered by the crate's own unit tests).

use bwa_core::MemOpt;
use bwa_index::{BntSeq, Smem};
use bwa_mem4_chain::{build_chains_from_resolved, mem_chain_flt, mem_chain_weight, MemChain};
use bwa_seed::MemSeed;

/// Contig `a` = [0, 1000), contig `b` = [1000, 1500); `l_pac` = 1500, so the reverse strand is
/// [1500, 3000) and reverse position `p` maps to forward `2999 - p`. `b` is ALT when `b_alt`.
fn two_contigs(b_alt: bool) -> BntSeq {
    // Through `BntSeq::load` on a hand-written `.ann`/`.amb` (and `.alt`), not a struct literal,
    // so the test does not depend on the index's internal lookup tables.
    let dir = std::env::temp_dir().join(format!(
        "bwa4_chain_rules_{}_{}_{b_alt}",
        std::process::id(),
        SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let prefix = dir.join("ref.fa");
    let p = prefix.display();
    std::fs::write(
        format!("{p}.ann"),
        "1500 2 11\n0 a (null)\n0 1000 0\n0 b (null)\n1000 500 0\n",
    )
    .unwrap();
    std::fs::write(format!("{p}.amb"), "1500 2 0\n").unwrap();
    if b_alt {
        std::fs::write(format!("{p}.alt"), "b\t0\t*\t0\t0\t*\t*\t0\t0\t*\t*\n").unwrap();
    }
    let bns = BntSeq::load(&prefix).unwrap();
    std::fs::remove_dir_all(&dir).ok();
    assert_eq!(bns.contigs[1].is_alt, b_alt);
    bns
}

static SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// One SMEM per `(qbeg, len, rbeg)` seed, one occurrence each, already in `(m, n)` order as
/// `sa_positions_for_read` leaves them. `s` is the occurrence count (only `frac_rep` reads it).
fn chains_of(
    bns: &BntSeq,
    opt: &MemOpt,
    read_len: usize,
    seeds: &[(u32, u32, i64)],
) -> Vec<MemChain> {
    let mut sorted = seeds.to_vec();
    sorted.sort_by_key(|&(q, l, _)| (q, q + l - 1));
    let smems: Vec<Smem> = sorted
        .iter()
        .map(|&(q, l, _)| Smem {
            m: q,
            n: q + l - 1,
            s: 1,
            ..Default::default()
        })
        .collect();
    let counts = vec![1i64; smems.len()];
    let rbegs: Vec<i64> = sorted.iter().map(|s| s.2).collect();
    let codes = vec![0u8; read_len];
    build_chains_from_resolved(bns, opt, &codes, 0, &smems, &counts, &rbegs)
}

/// `(pos, rid, [(qbeg, len, rbeg)])` per chain, for compact asserts.
type ChainView = (i64, i32, Vec<(i32, i32, i64)>);
fn view(chains: &[MemChain]) -> Vec<ChainView> {
    chains
        .iter()
        .map(|c| {
            let seeds = c.seeds.iter().map(|s| (s.qbeg, s.len, s.rbeg)).collect();
            (c.pos, c.rid, seeds)
        })
        .collect()
}

fn seed(qbeg: i32, len: i32, rbeg: i64) -> MemSeed {
    MemSeed {
        rbeg,
        qbeg,
        len,
        score: len,
    }
}

fn chain(seeds: &[MemSeed], is_alt: bool) -> MemChain {
    MemChain {
        seqid: 0,
        rid: 0,
        pos: seeds[0].rbeg,
        // Deliberately wrong: `mem_chain_flt` must recompute the weight from the seeds.
        w: 999,
        kept: 0,
        is_alt,
        first: -1,
        frac_rep: 0.0,
        seeds: seeds.iter().copied().collect(),
    }
}

/// A single-seed chain covering query `[qbeg, qbeg + len)`: its weight is `len`.
fn span(qbeg: i32, len: i32) -> MemChain {
    chain(&[seed(qbeg, len, 10_000 + i64::from(qbeg))], false)
}

// ------------------------------------------------------------------------------------------------
// mem_chain_weight
// ------------------------------------------------------------------------------------------------

/// Query spans [0,20) [10,30) [40,50): union 20 + 10 + 10 = 40.
/// Reference spans [100,120) [105,125) [140,150): union 20 + 5 + 10 = 35. min(40, 35) = 35.
#[test]
fn weight_is_min_of_union_coverages() {
    let c = chain(
        &[seed(0, 20, 100), seed(10, 20, 105), seed(40, 10, 140)],
        false,
    );
    assert_eq!(mem_chain_weight(&c), 35);
    // Query-limited: query [0,20) [10,30) [40,50) -> 40; reference [100,120) [120,140) [150,160)
    // -> 50. min = 40.
    let c = chain(
        &[seed(0, 20, 100), seed(10, 20, 120), seed(40, 10, 150)],
        false,
    );
    assert_eq!(mem_chain_weight(&c), 40);
}

/// The C sweeps in seed (= ascending `qbeg`) order with one running `end`, so a seed whose reference
/// span lies wholly before an earlier one adds nothing: query 20 + 20 = 40, reference [200,220) then
/// [100,120) -> 20 + 0 = 20.
#[test]
fn weight_reference_sweep_follows_seed_order() {
    let c = chain(&[seed(0, 20, 200), seed(30, 20, 100)], false);
    assert_eq!(mem_chain_weight(&c), 20);
}

/// Nested seeds count once; a lone seed weighs its length.
#[test]
fn weight_of_nested_and_single_seeds() {
    assert_eq!(mem_chain_weight(&chain(&[seed(5, 31, 500)], false)), 31);
    // [0,50) contains [10,30) on both sides: 50.
    let c = chain(&[seed(0, 50, 100), seed(10, 20, 110)], false);
    assert_eq!(mem_chain_weight(&c), 50);
}

/// `return w < 1<<30? w : (1<<30)-1;`
#[test]
fn weight_is_clamped_below_two_to_the_thirty() {
    let c = chain(&[seed(0, 1 << 30, 0)], false);
    assert_eq!(mem_chain_weight(&c), (1 << 30) - 1);
    let c = chain(&[seed(0, (1 << 30) - 1, 0)], false);
    assert_eq!(mem_chain_weight(&c), (1 << 30) - 1);
}

// ------------------------------------------------------------------------------------------------
// mem_chain_flt
// ------------------------------------------------------------------------------------------------

/// `(w, kept, first)` of each surviving chain, in output (weight-descending) order.
fn flt_view(opt: &MemOpt, chains: Vec<MemChain>) -> Vec<(i32, u8, i32)> {
    mem_chain_flt(opt, chains)
        .iter()
        .map(|c| (c.w, c.kept, c.first))
        .collect()
}

/// A = q[0,100) w100, B = q[10,40) w30, C = q[20,49) w29 (input order shuffled).
/// B vs A: overlap 30 >= 0.5 * min(30,100); 30 < 100*0.5 and 100-30 = 70 >= 38 -> shadowed, and B is
/// A's first shadow. C: same against A -> shadowed, not first. Resurrection raises B to kept 1.
/// Sorted indices A=0, B=1, C=2, so A.first = 1.
#[test]
fn flt_first_shadow_survives_later_ones_vanish() {
    let opt = MemOpt::default();
    let got = flt_view(&opt, vec![span(20, 29), span(0, 100), span(10, 30)]);
    assert_eq!(got, vec![(100, 3, 1), (30, 1, -1)]);
}

/// A = q[0,60) w60, B = q[0,25) w25, C = q[30,30+wc).
/// B: 25 < 30 but 60-25 = 35 < 38 (`min_seed_len << 1`) -> not dropped, kept 2, then A's first
/// shadow -> kept 1. C (no overlap with B): overlap with A = wc >= wc/2; 60-wc >= 38 iff wc <= 22.
/// So wc = 22 is dropped and wc = 23 survives with kept 2 (large overlap, not first shadow).
#[test]
fn flt_drop_needs_both_ratio_and_absolute_gap() {
    let opt = MemOpt::default();
    let got = flt_view(&opt, vec![span(0, 60), span(0, 25), span(30, 22)]);
    assert_eq!(got, vec![(60, 3, 1), (25, 1, -1)]);
    let got = flt_view(&opt, vec![span(0, 60), span(0, 25), span(30, 23)]);
    assert_eq!(got, vec![(60, 3, 1), (25, 1, -1), (23, 2, -1)]);
}

/// Overlap below `mask_level` of the shorter span is not significant: A = q[0,100), B = q[90,130)
/// overlaps 10 < 0.5 * 40 -> B kept 3. At B = q[80,120): 20 >= 20 -> significant, and B is
/// dominated (40 < 50 and 100-40 = 60 >= 38) but survives as A's first shadow with kept 1.
#[test]
fn flt_mask_level_threshold() {
    let opt = MemOpt::default();
    assert_eq!(
        flt_view(&opt, vec![span(0, 100), span(90, 40)]),
        vec![(100, 3, -1), (40, 3, -1)]
    );
    assert_eq!(
        flt_view(&opt, vec![span(0, 100), span(80, 40)]),
        vec![(100, 3, 1), (40, 1, -1)]
    );
    // Same overlap with mask_level 0.6: 20 < 24 -> clean again.
    let opt = MemOpt {
        mask_level: 0.6,
        ..MemOpt::default()
    };
    assert_eq!(
        flt_view(&opt, vec![span(0, 100), span(80, 40)]),
        vec![(100, 3, -1), (40, 3, -1)]
    );
}

/// `min_chain_weight` drops light chains before any overlap logic; the weight is recomputed from
/// seeds, not read from `c.w` (which `chain()` sets to 999).
#[test]
fn flt_min_chain_weight_gate() {
    let opt = MemOpt {
        min_chain_weight: 30,
        ..MemOpt::default()
    };
    let got = flt_view(&opt, vec![span(0, 29), span(200, 30), span(400, 50)]);
    assert_eq!(got, vec![(50, 3, -1), (30, 3, -1)]);
    let opt = MemOpt {
        min_chain_weight: 51,
        ..MemOpt::default()
    };
    assert!(mem_chain_flt(&opt, vec![span(0, 29), span(400, 50)]).is_empty());
}

/// An ALT chain never shadows a primary one (`!a[j].is_alt || a[i].is_alt`), but a primary chain
/// shadows an ALT one.
#[test]
fn flt_alt_does_not_shadow_primary() {
    let opt = MemOpt::default();
    let alt_a = chain(&[seed(0, 100, 5000)], true);
    let got = flt_view(&opt, vec![alt_a, span(10, 30)]);
    assert_eq!(got, vec![(100, 3, -1), (30, 3, -1)]);
    let alt_b = chain(&[seed(10, 30, 5010)], true);
    let got = flt_view(&opt, vec![span(0, 100), alt_b]);
    assert_eq!(got, vec![(100, 3, 1), (30, 1, -1)]);
}

/// A w100, B w80, C w70, D w60, all q[0, w): each overlaps every heavier one significantly and none
/// is dominated (ratio fails), so B, C, D are accepted with kept 2. Each accepted chain's first
/// shadow is the next one (A.first=1, B.first=2, C.first=3), and resurrection sets B, C, D to 1.
/// `max_chain_extend` counts kept 1|2 chains in order and the chain that reaches the cap is itself
/// demoted (`bwamem.c`'s `break` skips the `++i`): cap 2 keeps A, B; cap 3 keeps A, B, C.
#[test]
fn flt_max_chain_extend_drops_the_triggering_chain() {
    let mk = || vec![span(0, 60), span(0, 100), span(0, 70), span(0, 80)];
    let opt = MemOpt::default();
    let all = vec![(100, 3, 1), (80, 1, 2), (70, 1, 3), (60, 1, -1)];
    assert_eq!(flt_view(&opt, mk()), all);
    for (cap, n) in [(1, 1), (2, 2), (3, 3), (4, 4)] {
        let opt = MemOpt {
            max_chain_extend: cap,
            ..MemOpt::default()
        };
        assert_eq!(flt_view(&opt, mk()), all[..n].to_vec(), "cap {cap}");
    }
}

/// `drop_ratio` is honoured: A w100 q[0,100), B w45 q[0,45). With 0.5: 45 < 50 and 55 >= 38 ->
/// shadowed (first shadow, kept 1). With 0.4: 45 >= 40 -> accepted with kept 2, then resurrected
/// to kept 1 as A's first shadow; a third chain C w40 q[50,90) tells the two apart: under 0.5 it is
/// dropped (40 < 50, 60 >= 38), under 0.4 it is kept 2 (40 < 40 fails).
#[test]
fn flt_drop_ratio() {
    let mk = || vec![span(0, 100), span(0, 45), span(50, 40)];
    assert_eq!(
        flt_view(&MemOpt::default(), mk()),
        vec![(100, 3, 1), (45, 1, -1)]
    );
    let opt = MemOpt {
        drop_ratio: 0.4,
        ..MemOpt::default()
    };
    assert_eq!(
        flt_view(&opt, mk()),
        vec![(100, 3, 1), (45, 1, -1), (40, 2, -1)]
    );
}

// ------------------------------------------------------------------------------------------------
// Chain building (test_and_merge through build_chains_from_resolved)
// ------------------------------------------------------------------------------------------------

/// Colinear seeds merge; `x - y` (diagonal drift) up to `opt.w` = 100 is tolerated, 101 is not.
#[test]
fn colinear_seeds_merge_within_band() {
    let bns = two_contigs(false);
    let opt = MemOpt::default();
    // x = 30, y = 30.
    let got = view(&chains_of(&bns, &opt, 100, &[(0, 20, 100), (30, 20, 130)]));
    assert_eq!(got, vec![(100, 0, vec![(0, 20, 100), (30, 20, 130)])]);
    // x = 30, y = 130: |x - y| = 100 <= w.
    let got = chains_of(&bns, &opt, 100, &[(0, 20, 100), (30, 20, 230)]);
    assert_eq!(got.len(), 1);
    // y = 131: drift 101 -> the seed opens its own chain, emitted in pos order.
    let got = view(&chains_of(&bns, &opt, 100, &[(0, 20, 100), (30, 20, 231)]));
    assert_eq!(
        got,
        vec![(100, 0, vec![(0, 20, 100)]), (231, 0, vec![(30, 20, 231)])]
    );
    // Drift the other way: x = 130, y = 30 (100 extra query bases) merges, x = 131 does not.
    assert_eq!(
        chains_of(&bns, &opt, 200, &[(0, 20, 100), (130, 20, 130)]).len(),
        1
    );
    assert_eq!(
        chains_of(&bns, &opt, 200, &[(0, 20, 100), (131, 20, 130)]).len(),
        2
    );
}

/// The gap beyond the last seed's end must be `< max_chain_gap` on both axes.
/// With gap 50 and a 20-base seed at q0/r100: x = 69 -> x - 20 = 49 < 50 merges; x = 70 splits.
#[test]
fn max_chain_gap_splits() {
    let bns = two_contigs(false);
    let opt = MemOpt {
        max_chain_gap: 50,
        ..MemOpt::default()
    };
    assert_eq!(
        chains_of(&bns, &opt, 200, &[(0, 20, 100), (69, 20, 169)]).len(),
        1
    );
    assert_eq!(
        chains_of(&bns, &opt, 200, &[(0, 20, 100), (70, 20, 170)]).len(),
        2
    );
}

/// A seed inside the chain's query AND reference span is absorbed silently, whatever its diagonal;
/// one that sticks out past the last seed is appended.
#[test]
fn contained_seed_is_dropped() {
    let bns = two_contigs(false);
    let opt = MemOpt::default();
    // [10,30) within q[0,50); [115,135) within r[100,150) (off-diagonal by 5, still contained).
    let got = view(&chains_of(&bns, &opt, 100, &[(0, 50, 100), (10, 20, 115)]));
    assert_eq!(got, vec![(100, 0, vec![(0, 50, 100)])]);
    // q[40,60) sticks out: appended.
    let got = view(&chains_of(&bns, &opt, 100, &[(0, 50, 100), (40, 20, 140)]));
    assert_eq!(got, vec![(100, 0, vec![(0, 50, 100), (40, 20, 140)])]);
}

/// A seed is only offered to the chain with the largest `pos <= rbeg`, and refused when it lies
/// behind that chain's last seed on the reference (`y < 0`).
/// Chain 1 = (q0,r100) + (q30,r130). Seed (q60, r120): lower chain is pos 100, y = 120 - 130 < 0
/// -> new chain at 120. A later seed (q90, r150) then sees pos 120 as its lower chain: x = 30,
/// y = 30 -> joins chain 2, not chain 1 (with which it would also be colinear).
#[test]
fn seed_is_offered_only_to_the_closest_lower_chain() {
    let bns = two_contigs(false);
    let opt = MemOpt::default();
    let got = view(&chains_of(
        &bns,
        &opt,
        150,
        &[(0, 20, 100), (30, 20, 130), (60, 20, 120), (90, 20, 150)],
    ));
    assert_eq!(
        got,
        vec![
            (100, 0, vec![(0, 20, 100), (30, 20, 130)]),
            (120, 0, vec![(60, 20, 120), (90, 20, 150)]),
        ]
    );
}

/// Forward chain at r1440 (contig b) and a reverse-strand seed at r1500 (forward 1480..1499, also
/// contig b): x = y = 60, so only the strand test refuses it.
#[test]
fn opposite_strand_splits() {
    let bns = two_contigs(false);
    let opt = MemOpt::default();
    let got = view(&chains_of(
        &bns,
        &opt,
        100,
        &[(0, 20, 1440), (60, 20, 1500)],
    ));
    assert_eq!(
        got,
        vec![
            (1440, 1, vec![(0, 20, 1440)]),
            (1500, 1, vec![(60, 20, 1500)])
        ]
    );
    // Two reverse-strand seeds on the same diagonal do merge.
    let got = chains_of(&bns, &opt, 100, &[(0, 20, 1600), (30, 20, 1630)]);
    assert_eq!(got.len(), 1);
}

/// Different contig refuses (rid 0 vs 1); a seed straddling the a/b boundary (rid -1) or the
/// forward/reverse boundary (-2) is discarded and makes no chain.
#[test]
fn contig_boundaries() {
    let bns = two_contigs(true);
    let opt = MemOpt::default();
    let got = chains_of(&bns, &opt, 100, &[(0, 20, 970), (30, 20, 1000)]);
    assert_eq!(
        view(&got),
        vec![
            (970, 0, vec![(0, 20, 970)]),
            (1000, 1, vec![(30, 20, 1000)])
        ]
    );
    // Contig b is ALT here, and the chain records it.
    assert_eq!(
        got.iter().map(|c| c.is_alt).collect::<Vec<_>>(),
        vec![false, true]
    );
    let got = view(&chains_of(
        &bns,
        &opt,
        100,
        &[(0, 20, 990), (30, 20, 1490), (60, 20, 2000)],
    ));
    assert_eq!(got, vec![(2000, 0, vec![(60, 20, 2000)])]);
}

/// `frac_rep` = union of query spans of SMEMs with `s > max_occ`, over the read length.
/// Repetitive SMEMs [0,30) and [20,50) union to 50 bases; [60,80) is not repetitive (s = 500 is
/// not > 500). Read of 200 bases -> 0.25, stamped on every chain.
#[test]
fn frac_rep_is_union_of_repetitive_spans() {
    let bns = two_contigs(false);
    let opt = MemOpt::default();
    let smems = [(0u32, 29u32, 501i64), (20, 49, 9000), (60, 79, 500)];
    let smems: Vec<Smem> = smems
        .iter()
        .map(|&(m, n, s)| Smem {
            m,
            n,
            s,
            ..Default::default()
        })
        .collect();
    let counts = [1i64, 1, 1];
    let rbegs = [100i64, 400, 700];
    let got = build_chains_from_resolved(&bns, &opt, &[0u8; 200], 0, &smems, &counts, &rbegs);
    assert_eq!(got.len(), 3);
    for c in &got {
        assert_eq!(c.frac_rep, 0.25);
        assert_eq!(c.seqid, 0);
    }
}

/// An SMEM with several occurrences contributes one seed per occurrence, each opening (or joining)
/// a chain on its own.
#[test]
fn multi_occurrence_smem_seeds_each_position() {
    let bns = two_contigs(false);
    let opt = MemOpt::default();
    let smems = [
        Smem {
            m: 0,
            n: 19,
            s: 3,
            ..Default::default()
        },
        Smem {
            m: 30,
            n: 49,
            s: 1,
            ..Default::default()
        },
    ];
    // First SMEM at 100, 400 and reverse 1700 (forward 1280..1299, contig b); second at 430, colinear with the 400 occurrence only.
    let got = build_chains_from_resolved(
        &bns,
        &opt,
        &[0u8; 60],
        0,
        &smems,
        &[3, 1],
        &[100, 400, 1700, 430],
    );
    assert_eq!(
        view(&got),
        vec![
            (100, 0, vec![(0, 20, 100)]),
            (400, 0, vec![(0, 20, 400), (30, 20, 430)]),
            (1700, 1, vec![(0, 20, 1700)]),
        ]
    );
}

// ------------------------------------------------------------------------------------------------
// Randomized: build_chains_from_resolved vs a naive mem_chain
// ------------------------------------------------------------------------------------------------

/// Naive `mem_chain` (`bwamem.c`): seeds in SMEM order; each is offered to the chain with the
/// largest `pos <= rbeg` (linear scan; positions are unique in the generator) via `test_and_merge`
/// written with the C's short-circuit order; else it opens a chain. Output in `pos` order.
fn naive_chains(bns: &BntSeq, opt: &MemOpt, seeds: &[(i32, i32, i64)]) -> Vec<ChainView> {
    let l_pac = bns.l_pac;
    let mut chains: Vec<ChainView> = Vec::new();
    for &(qbeg, len, rbeg) in seeds {
        let rid = bns.intv2rid(rbeg, rbeg + i64::from(len));
        if rid < 0 {
            continue;
        }
        let lower = chains
            .iter_mut()
            .filter(|c| c.0 <= rbeg)
            .max_by_key(|c| c.0);
        if let Some(c) = lower {
            // test_and_merge
            if c.1 == rid {
                let (fq, _, fr) = c.2[0];
                let &(lq, ll, lr) = c.2.last().unwrap();
                let (qend, rend) = (lq + ll, lr + i64::from(ll));
                if qbeg >= fq && qbeg + len <= qend && rbeg >= fr && rbeg + i64::from(len) <= rend {
                    continue; // contained
                }
                if (lr < l_pac || fr < l_pac) && rbeg >= l_pac {
                    // different strand: refused
                } else {
                    let x = i64::from(qbeg - lq);
                    let y = rbeg - lr;
                    if y >= 0
                        && (x - y).abs() <= i64::from(opt.w)
                        && x - i64::from(ll) < i64::from(opt.max_chain_gap)
                        && y - i64::from(ll) < i64::from(opt.max_chain_gap)
                    {
                        c.2.push((qbeg, len, rbeg));
                        continue;
                    }
                }
            }
        }
        chains.push((rbeg, rid, vec![(qbeg, len, rbeg)]));
    }
    chains.sort_by_key(|c| c.0);
    chains
}

#[test]
fn random_seed_sets_chain_like_naive_mem_chain() {
    let bns = two_contigs(false);
    let mut state = 0x0bad_5eed_1234_5678u64;
    let mut next = move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) as i64
    };
    let mut multi = 0;
    for round in 0..400 {
        let opt = MemOpt {
            w: [100, 5, 30][round % 3],
            max_chain_gap: [10000, 40, 200][(round / 3) % 3],
            ..MemOpt::default()
        };
        // A few loci on both strands; seeds sit near them on drifting diagonals, so merges, drift
        // refusals, containments, `y < 0` refusals and boundary drops all occur.
        let loci: Vec<i64> = (0..1 + next() % 3).map(|_| next() % 3000).collect();
        let n = 1 + (next() % 10) as usize;
        let mut smems = Vec::new();
        let mut counts = Vec::new();
        let mut rbegs = Vec::new();
        let mut used = std::collections::HashSet::new();
        let mut qs: Vec<(u32, u32)> = (0..n)
            .map(|_| {
                let m = (next() % 150) as u32;
                (m, m + 10 + (next() % 40) as u32)
            })
            .collect();
        qs.sort();
        for &(m, nn) in &qs {
            let c = 1 + (next() % 3) as usize;
            let mut k = 0;
            while k < c {
                let base = loci[(next() as usize) % loci.len()];
                let r = (base + i64::from(m) + next() % 60 - 30).rem_euclid(2940);
                // Unique positions: equal chain keys would pin kbtree duplicate order.
                if used.insert(r) {
                    rbegs.push(r);
                    k += 1;
                }
            }
            smems.push(Smem {
                m,
                n: nn,
                s: c as i64,
                ..Default::default()
            });
            counts.push(c as i64);
        }
        let mut seeds = Vec::new();
        let mut at = 0;
        for (s, &c) in smems.iter().zip(&counts) {
            for _ in 0..c {
                seeds.push((s.m as i32, (s.n + 1 - s.m) as i32, rbegs[at]));
                at += 1;
            }
        }
        let got = build_chains_from_resolved(&bns, &opt, &[0u8; 200], 3, &smems, &counts, &rbegs);
        let want = naive_chains(&bns, &opt, &seeds);
        assert_eq!(view(&got), want, "round {round}");
        assert!(got.iter().all(|c| c.seqid == 3));
        multi += usize::from(want.iter().any(|c| c.2.len() > 1));
    }
    // The generator must actually produce merges, or the comparison is vacuous.
    assert!(multi > 100, "only {multi} rounds merged seeds");
}
