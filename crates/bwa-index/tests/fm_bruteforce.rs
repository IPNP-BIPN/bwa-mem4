//! The loaded FM index of `testdata/tiny` against a reference parsed here from `tiny.fa` and a
//! naively sorted suffix array of it, plus `BntSeq` coordinate helpers on hand-written `.ann`/`.amb`
//! layouts and `Packed40` edge values.
//!
//! Text model (bwa-mem2 `bwa_idx_build`): T = forward ++ reverse complement (2L bases, codes 0..=3),
//! then a sentinel smaller than every base. BWT row 0 is the sentinel suffix; rows 1..=2L are the
//! suffixes `T[p..]` sorted. An interval of pattern P is `k` = 1 + #{p : T[p..] < P},
//! `s` = #{p : P is a prefix of T[p..]}, and `l` is the `k` of revcomp(P).

use bwa_index::packed::Packed40;
use bwa_index::{BntSeq, FmIndex, Smem};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

const TINY: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../testdata/tiny/tiny.fa");

struct Oracle {
    fm: FmIndex,
    /// T, 2L codes.
    text: Vec<u8>,
    /// `sa[i]` = start of the suffix at BWT row `i + 1`.
    sa: Vec<u32>,
}

static OR: LazyLock<Oracle> = LazyLock::new(|| {
    let fm = FmIndex::load(Path::new(TINY)).unwrap();
    // tiny.fa: one record, no ambiguous bases (.amb has 0 holes).
    let fasta = std::fs::read_to_string(TINY).unwrap();
    let fwd: Vec<u8> = fasta
        .lines()
        .filter(|l| !l.starts_with('>'))
        .flat_map(|l| l.trim_end().bytes())
        .map(|b| match b {
            b'A' | b'a' => 0,
            b'C' | b'c' => 1,
            b'G' | b'g' => 2,
            b'T' | b't' => 3,
            _ => panic!("unexpected base {b}"),
        })
        .collect();
    let mut text = fwd.clone();
    text.extend(fwd.iter().rev().map(|&c| 3 - c));
    let mut sa: Vec<u32> = (0..text.len() as u32).collect();
    sa.sort_unstable_by(|&a, &b| text[a as usize..].cmp(&text[b as usize..]));
    Oracle { fm, text, sa }
});

/// The naive `(k, s)` of `pat` by binary search over the sorted suffixes.
fn naive_interval(o: &Oracle, pat: &[u8]) -> (i64, i64) {
    let less = o.sa.partition_point(|&p| &o.text[p as usize..] < pat);
    let upto = o.sa.partition_point(|&p| {
        let suf = &o.text[p as usize..];
        suf < pat || suf.starts_with(pat)
    });
    (1 + less as i64, (upto - less) as i64)
}

fn revcomp(p: &[u8]) -> Vec<u8> {
    p.iter().rev().map(|&c| 3 - c).collect()
}

/// Expected `(k, l, s)` of `pat`; `None` when it does not occur (then `k`/`l` are meaningless).
fn naive_kls(o: &Oracle, pat: &[u8]) -> Option<(i64, i64, i64)> {
    let (k, s) = naive_interval(o, pat);
    (s > 0).then(|| (k, naive_interval(o, &revcomp(pat)).0, s))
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

/// Patterns: slices of T at random places, across the forward/reverse seam, the prefix and suffix
/// of T, and random strings (which mostly die after a few bases).
fn patterns() -> Vec<Vec<u8>> {
    let t = &OR.text;
    let l = t.len() / 2;
    let mut rng = Lcg(0x5eed_1234);
    let mut out: Vec<Vec<u8>> = vec![
        t[..25].to_vec(),
        t[t.len() - 25..].to_vec(),
        t[l - 12..l + 12].to_vec(),
        t[l - 1..l + 20].to_vec(),
        vec![3; 12], // poly-T: the tiny contig opens with TTTATTTATTT...
        vec![0, 3, 0, 3, 0, 3],
    ];
    for _ in 0..40 {
        let len = 1 + rng.next(40) as usize;
        let at = rng.next((t.len() - len) as u64) as usize;
        let mut p = t[at..at + len].to_vec();
        if rng.next(3) == 0 {
            let i = rng.next(len as u64) as usize;
            p[i] = (p[i] + 1 + rng.next(3) as u8) & 3;
        }
        out.push(p);
    }
    for _ in 0..10 {
        out.push((0..1 + rng.next(15)).map(|_| rng.next(4) as u8).collect());
    }
    out
}

#[test]
fn reference_and_base_ranges_equal_the_parsed_fasta() {
    let o = &*OR;
    let l = o.fm.l_pac();
    assert_eq!(l, 200_001);
    assert_eq!(o.fm.reference(), o.text);
    let mut rng = Lcg(77);
    let mut ranges: Vec<(i64, i64)> = vec![
        (0, 0),
        (0, 200),
        (l - 70, l),
        (l, l + 70),
        (2 * l - 9, 2 * l),
    ];
    for _ in 0..300 {
        let rb = rng.next(2 * l as u64) as i64;
        let re = (rb + rng.next(300) as i64).min(if rb < l { l } else { 2 * l });
        ranges.push((rb, re));
    }
    for (rb, re) in ranges {
        let want = &o.text[rb as usize..re as usize];
        assert_eq!(o.fm.bases(rb, re), want, "bases [{rb},{re})");
        assert_eq!(
            o.fm.base(rb.min(2 * l - 1)),
            o.text[rb.min(2 * l - 1) as usize]
        );
        let mut buf = vec![7u8; 3];
        o.fm.bases_into(rb, re, &mut buf);
        assert_eq!(buf, want, "bases_into clears first");
        let mut buf = vec![7u8; 3];
        o.fm.bases_append(rb, re, &mut buf);
        assert_eq!((&buf[..3], &buf[3..]), (&[7u8; 3][..], want));
        let mut buf = vec![7u8; 3];
        o.fm.bases_append_rev(rb, re, &mut buf);
        let rev: Vec<u8> = want.iter().rev().copied().collect();
        assert_eq!(
            (&buf[..3], &buf[3..]),
            (&[7u8; 3][..], &rev[..]),
            "rev [{rb},{re})"
        );
    }
}

#[test]
fn counts_are_one_plus_bases_smaller_than_c() {
    let o = &*OR;
    let mut n = [0i64; 4];
    for &c in &o.text {
        n[c as usize] += 1;
    }
    // Reverse complement doubles the text: #A = #T and #C = #G.
    assert_eq!((n[0], n[1]), (n[3], n[2]));
    let want = [
        1,
        1 + n[0],
        1 + n[0] + n[1],
        1 + n[0] + n[1] + n[2],
        1 + o.text.len() as i64,
    ];
    assert_eq!(o.fm.counts(), want);
}

#[test]
fn get_occ_equals_prefix_counts_of_the_naive_bwt() {
    let o = &*OR;
    // BWT[row] is the base before that row's suffix: row 0 (the sentinel suffix) has T[2L-1];
    // the row of the suffix starting at 0 has the sentinel, which no base count includes.
    let n_rows = o.text.len() + 1;
    let mut bwt = vec![4u8; n_rows];
    bwt[0] = o.text[o.text.len() - 1];
    for (i, &p) in o.sa.iter().enumerate() {
        bwt[i + 1] = if p == 0 { 4 } else { o.text[p as usize - 1] };
    }
    let mut occ = [0i64; 4];
    for pp in 0..=n_rows {
        for (c, &want) in occ.iter().enumerate() {
            assert_eq!(o.fm.get_occ(pp as i64, c), want, "occ({pp}, {c})");
        }
        if pp < n_rows && bwt[pp] < 4 {
            occ[bwt[pp] as usize] += 1;
        }
    }
}

#[test]
fn sa_step_walks_and_get_sa_batch_equal_the_naive_suffix_array() {
    let o = &*OR;
    let l2 = o.text.len() as i64;
    let want = |row: i64| {
        if row == 0 {
            l2
        } else {
            i64::from(o.sa[row as usize - 1])
        }
    };
    let n_rows = l2 + 1;
    for row in 0..n_rows {
        let (mut r, mut off) = (row, 0i64);
        let got = loop {
            match o.fm.sa_step(r, off) {
                Ok(v) => break v,
                Err(next) => {
                    r = next;
                    off += 1;
                }
            }
        };
        assert_eq!(got, want(row), "sa_step walk from row {row}");
    }
    let mut rng = Lcg(99);
    let rows: Vec<i64> = (0..3000).map(|_| rng.next(n_rows as u64) as i64).collect();
    let mut out = vec![0i64; rows.len()];
    o.fm.get_sa_batch(&rows, &mut out);
    for (&r, &v) in rows.iter().zip(&out) {
        assert_eq!(v, want(r), "get_sa_batch row {r}");
        assert_eq!(o.fm.get_sa(r), want(r), "get_sa row {r}");
    }
}

#[test]
fn full_interval_is_every_row() {
    let o = &*OR;
    let f = o.fm.full_interval();
    assert_eq!((f.k, f.l, f.s), (0, 0, o.text.len() as i64 + 1));
}

#[test]
fn backward_extension_intervals_equal_the_naive_suffix_ranks() {
    let o = &*OR;
    for pat in patterns() {
        let mut sm = o.fm.full_interval();
        for i in (0..pat.len()).rev() {
            let a = pat[i] as usize;
            let konly = o.fm.backward_ext_konly(sm, a);
            sm = o.fm.backward_ext(sm, a);
            assert_eq!((konly.k, konly.s), (sm.k, sm.s), "konly {pat:?} at {i}");
            match naive_kls(o, &pat[i..]) {
                Some(want) => assert_eq!((sm.k, sm.l, sm.s), want, "{:?}", &pat[i..]),
                None => {
                    assert_eq!(sm.s, 0, "{:?} does not occur", &pat[i..]);
                    break;
                }
            }
        }
    }
}

#[test]
fn forward_extension_intervals_equal_the_naive_suffix_ranks() {
    let o = &*OR;
    let c = o.fm.counts();
    for pat in patterns() {
        // Start from the one-base interval, as seeding does: k = count[a], l = count[3 - a].
        let a = pat[0] as usize;
        let mut sm = Smem {
            m: 0,
            n: 0,
            k: c[a],
            l: c[3 - a],
            s: c[a + 1] - c[a],
        };
        assert_eq!(Some((sm.k, sm.l, sm.s)), naive_kls(o, &pat[..1]));
        for j in 1..pat.len() {
            let next = o.fm.forward_ext(sm, pat[j] as usize);
            if sm.s == 1 {
                assert_eq!(
                    o.fm.forward_ext_s1(sm, pat[j] as usize),
                    next,
                    "s1 {pat:?} {j}"
                );
            }
            sm = next;
            match naive_kls(o, &pat[..=j]) {
                Some(want) => assert_eq!((sm.k, sm.l, sm.s), want, "{:?}", &pat[..=j]),
                None => {
                    assert_eq!(sm.s, 0, "{:?} does not occur", &pat[..=j]);
                    break;
                }
            }
        }
    }
}

/// A temp index prefix holding hand-written `.ann`/`.amb` (and optionally `.alt`) files.
struct Layout(PathBuf);

impl Layout {
    /// Contigs `(name, len)` laid end to end, no holes.
    fn new(test: &str, contigs: &[(&str, i32)], alt: Option<&str>) -> Self {
        let dir = std::env::temp_dir().join(format!("bwa4_bns_{test}_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let prefix = dir.join("ref.fa");
        let l_pac: i64 = contigs.iter().map(|&(_, l)| i64::from(l)).sum();
        let mut ann = format!("{l_pac} {} 11\n", contigs.len());
        let mut off = 0i64;
        for &(name, len) in contigs {
            ann.push_str(&format!("0 {name} (null)\n{off} {len} 0\n"));
            off += i64::from(len);
        }
        std::fs::write(format!("{}.ann", prefix.display()), ann).unwrap();
        std::fs::write(
            format!("{}.amb", prefix.display()),
            format!("{l_pac} {} 0\n", contigs.len()),
        )
        .unwrap();
        if let Some(alt) = alt {
            std::fs::write(format!("{}.alt", prefix.display()), alt).unwrap();
        }
        Layout(prefix)
    }
}

impl Drop for Layout {
    fn drop(&mut self) {
        std::fs::remove_dir_all(self.0.parent().unwrap()).ok();
    }
}

#[test]
fn tiny_bntseq_coordinates() {
    let bns = BntSeq::load(Path::new(TINY)).unwrap();
    // l_pac = 200001, so 2L = 400002 and the reverse strand is [200001, 400002).
    assert_eq!(bns.l_pac, 200_001);
    assert_eq!(bns.n_alt(), 0);
    assert_eq!(bns.contigs[0].comment(), b"");
    // depos: reverse position p maps to 2L - 1 - p = 400001 - p.
    assert_eq!(bns.depos(0), (0, false));
    assert_eq!(bns.depos(200_000), (200_000, false));
    assert_eq!(bns.depos(200_001), (200_000, true));
    assert_eq!(bns.depos(400_001), (0, true));
    assert_eq!(bns.pos2rid(0), 0);
    assert_eq!(bns.pos2rid(200_000), 0);
    assert_eq!(bns.pos2rid(200_001), -1);
    assert_eq!(bns.intv2rid(10, 20), 0);
    assert_eq!(bns.intv2rid(300_000, 300_100), 0);
    assert_eq!(bns.intv2rid(199_990, 200_010), -2, "spans the strand seam");
    // fetch_bounds clamps [beg, end) to the contig on mid's strand.
    assert_eq!(bns.fetch_bounds(100, 300, 150), (100, 300, 0));
    assert_eq!(bns.fetch_bounds(-50, 250, 10), (0, 250, 0));
    assert_eq!(
        bns.fetch_bounds(199_900, 200_100, 199_950),
        (199_900, 200_001, 0)
    );
    // Reverse: the contig is [400002 - 200001, 400002 - 0) = [200001, 400002).
    assert_eq!(
        bns.fetch_bounds(199_990, 400_100, 300_000),
        (200_001, 400_002, 0)
    );
}

#[test]
fn multi_contig_layout_pos2rid_intv2rid_fetch_bounds() {
    // Offsets: A [0,100), B [100,70100), C [70100,70105), D [70105,100105). l_pac = 100105,
    // 2L = 200210. B is longer than 64 kb, so whole rid buckets resolve without a search.
    let lay = Layout::new(
        "multi",
        &[("A", 100), ("B", 70_000), ("C", 5), ("D", 30_000)],
        None,
    );
    let bns = BntSeq::load(&lay.0).unwrap();
    assert_eq!((bns.l_pac, bns.n_seqs), (100_105, 4));
    let names: Vec<&str> = bns.contigs.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(names, ["A", "B", "C", "D"]);
    for (pos, rid) in [
        (0, 0),
        (99, 0),
        (100, 1),
        (65_535, 1),
        (65_536, 1),
        (70_099, 1),
        (70_100, 2),
        (70_104, 2),
        (70_105, 3),
        (100_104, 3),
        (100_105, -1),
        (150_000, -1),
    ] {
        assert_eq!(bns.pos2rid(pos), rid, "pos2rid({pos})");
    }
    // Every forward position against a linear scan of the offsets.
    for pos in 0..bns.l_pac {
        let lin = bns.contigs.iter().rposition(|c| c.offset <= pos).unwrap() as i32;
        assert_eq!(bns.pos2rid(pos), lin, "pos {pos}");
    }
    // depos: 2L - 1 - p = 200209 - p.
    assert_eq!(bns.depos(100_105), (100_104, true));
    assert_eq!(bns.depos(130_107), (70_102, true));
    // C reversed is [200210 - 70105, 200210 - 70100) = [130105, 130110).
    assert_eq!(bns.intv2rid(70_100, 70_105), 2);
    assert_eq!(bns.intv2rid(70_099, 70_105), -1, "B and C");
    assert_eq!(bns.intv2rid(130_105, 130_110), 2);
    assert_eq!(
        bns.intv2rid(130_104, 130_110),
        -1,
        "200209 - 130104 = 70105 is in D"
    );
    assert_eq!(bns.intv2rid(100_000, 100_200), -2);
    assert_eq!(bns.intv2rid(5, 5), 0, "empty interval: the contig of rb");
    // fetch_bounds on each strand.
    assert_eq!(bns.fetch_bounds(0, 200_210, 70_102), (70_100, 70_105, 2));
    assert_eq!(bns.fetch_bounds(0, 200_210, 130_107), (130_105, 130_110, 2));
    assert_eq!(
        bns.fetch_bounds(130_000, 130_106, 130_105),
        (130_105, 130_106, 2)
    );
    assert_eq!(bns.fetch_bounds(50, 500, 120), (100, 500, 1));
    // D reversed: [200210 - 100105, 200210 - 70105) = [100105, 130105).
    assert_eq!(
        bns.fetch_bounds(100_000, 100_300, 100_200),
        (100_105, 100_300, 3)
    );
}

#[test]
fn alt_file_marks_named_contigs_and_load_without_alt_ignores_it() {
    let alt = "@SQ\tSN:x\tLN:1\nB\t0\t*\t0\t0\t*\nnot_a_contig\t0\n";
    let lay = Layout::new("alt", &[("A", 10), ("B", 20), ("C", 30)], Some(alt));
    let bns = BntSeq::load(&lay.0).unwrap();
    assert_eq!(bns.n_alt(), 1);
    let flags: Vec<bool> = bns.contigs.iter().map(|c| c.is_alt).collect();
    assert_eq!(flags, [false, true, false]);
    assert_eq!(BntSeq::load_without_alt(&lay.0).unwrap().n_alt(), 0);
    drop(lay);
    let lay = Layout::new("alt_none", &[("A", 10)], Some("Z\t0\n"));
    assert!(BntSeq::load(&lay.0).is_err(), ".alt naming no contig");
}

#[test]
fn packed40_holds_its_extreme_values_without_bleeding() {
    let max = (1i64 << 40) - 1;
    let vals = [0, max, 1, max - 1, 0x12_3456_789A, 0, max];
    let p = Packed40::from_slice(&vals);
    assert_eq!(p.len(), vals.len());
    assert!(!p.is_empty());
    for (i, &v) in vals.iter().enumerate() {
        assert_eq!(p.get(i), v as u64, "elem {i}");
    }
    assert_eq!(p.range_i64(0, vals.len()), vals);
    assert!(!p.is_sorted());
    let q = Packed40::from_fn(vals.len(), |i| vals[i] as u64);
    assert_eq!(q.range_i64(0, vals.len()), vals);
    let sorted = Packed40::from_slice(&[0, 1, 1 << 39, max, max]);
    assert!(sorted.is_sorted());
    assert_eq!(sorted.partition_point_in(0, 5, |x| x < max as u64), 3);
    assert_eq!(sorted.partition_point_in(1, 5, |x| x <= 1), 1);
    assert_eq!(sorted.partition_point_in(0, 5, |_| true), 5);
    let empty = Packed40::from_slice(&[]);
    assert!(empty.is_empty() && empty.is_sorted());
}
