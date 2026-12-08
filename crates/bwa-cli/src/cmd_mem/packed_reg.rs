//! A paired-end batch's regions at rest: 64 bytes a region instead of [`MemAlnReg`]'s 80.
//!
//! Between dedup and SAM emit no region has been through primary marking yet, so three of its
//! fields hold the values the region was built with: `secondary` is -1, `alt_sc` is 0 and
//! `secondary_all` is -1 (extension) or 0 (mate rescue). `re` is kept as its distance from `rb`.
//! The batch holds every region over that span, so the 16 bytes are peak RSS.

use bwa_mem::MemAlnReg;

#[derive(Clone)]
pub(super) struct PackedReg {
    rb: i64,
    span: i32,
    qb: i32,
    qe: i32,
    rid: i32,
    score: i32,
    truesc: i32,
    sub: i32,
    csub: i32,
    sub_n: i32,
    seedcov: i32,
    seedlen0: i32,
    w: i32,
    frac_rep: f32,
    alt_bw: u16,
    is_alt: bool,
    /// `secondary_all == 0` (a rescued region), else -1.
    sa_zero: bool,
}

const _: () = assert!(std::mem::size_of::<PackedReg>() == 64);

impl PackedReg {
    /// Packs an unmarked region. Panics on a region that does not hold the unmarked values.
    pub(super) fn pack(r: &MemAlnReg) -> Self {
        assert!(
            r.secondary == -1 && r.alt_sc == 0 && (r.secondary_all == -1 || r.secondary_all == 0),
            "packing a marked region"
        );
        PackedReg {
            rb: r.rb,
            span: i32::try_from(r.re - r.rb).expect("region span out of i32 range"),
            qb: r.qb,
            qe: r.qe,
            rid: r.rid,
            score: r.score,
            truesc: r.truesc,
            sub: r.sub,
            csub: r.csub,
            sub_n: r.sub_n,
            seedcov: r.seedcov,
            seedlen0: r.seedlen0,
            w: r.w,
            frac_rep: r.frac_rep,
            alt_bw: r.alt_bw,
            is_alt: r.is_alt,
            sa_zero: r.secondary_all == 0,
        }
    }

    pub(super) fn unpack(&self) -> MemAlnReg {
        MemAlnReg {
            rb: self.rb,
            re: self.rb + i64::from(self.span),
            qb: self.qb,
            qe: self.qe,
            rid: self.rid,
            score: self.score,
            truesc: self.truesc,
            sub: self.sub,
            csub: self.csub,
            sub_n: self.sub_n,
            seedcov: self.seedcov,
            seedlen0: self.seedlen0,
            secondary: -1,
            secondary_all: if self.sa_zero { 0 } else { -1 },
            w: self.w,
            frac_rep: self.frac_rep,
            is_alt: self.is_alt,
            alt_sc: 0,
            alt_bw: self.alt_bw,
        }
    }
}

/// One read's regions packed into an exact-size list.
pub(super) fn pack_list(v: Vec<MemAlnReg>) -> Vec<PackedReg> {
    v.iter().map(PackedReg::pack).collect()
}

pub(super) fn unpack_list(v: &[PackedReg]) -> Vec<MemAlnReg> {
    v.iter().map(PackedReg::unpack).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_keeps_every_field() {
        for (i, sa) in [-1, 0].into_iter().enumerate() {
            let r = MemAlnReg {
                rb: 6_000_000_000 + i as i64,
                re: 6_000_000_151,
                qb: 3,
                qe: 148,
                rid: 21,
                score: 140,
                truesc: 139,
                sub: 7,
                csub: -5,
                sub_n: 2,
                seedcov: 99,
                seedlen0: 41,
                secondary: -1,
                secondary_all: sa,
                w: 100,
                frac_rep: 0.25,
                is_alt: i == 0,
                alt_sc: 0,
                alt_bw: 9,
            };
            let u = PackedReg::pack(&r).unpack();
            assert_eq!(format!("{u:?}"), format!("{r:?}"));
        }
    }

    #[test]
    #[should_panic(expected = "packing a marked region")]
    fn refuses_a_marked_region() {
        let mut r = PackedReg {
            rb: 0,
            span: 1,
            qb: 0,
            qe: 1,
            rid: 0,
            score: 1,
            truesc: 1,
            sub: 0,
            csub: 0,
            sub_n: 0,
            seedcov: 1,
            seedlen0: 1,
            w: 1,
            frac_rep: 0.0,
            alt_bw: 0,
            is_alt: false,
            sa_zero: false,
        }
        .unpack();
        r.secondary = 0;
        PackedReg::pack(&r);
    }
}
