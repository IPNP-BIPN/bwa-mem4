//! A paired-end batch's regions at rest: 64 bytes a region instead of [`MemAlnReg`]'s 80.
//!
//! Between dedup and SAM emit no region has been through primary marking yet, so three of its
//! fields hold the values the region was built with: `secondary` is -1, `alt_sc` is 0 and
//! `secondary_all` is -1 (extension) or 0 (mate rescue). `re` is kept as its distance from `rb`.
//! The batch holds every region over that span, so the 16 bytes are peak RSS.
//!
//! A list is held in a 40-byte form ([`NarrowReg`]) when every region of it fits one, which is
//! every list of short reads at default options, and in the 64-byte one otherwise. A narrow list
//! whose regions share one `frac_rep` and carry no `alt_bw` drops both to 32 bytes ([`Reg32`]):
//! every extension region of a read carries the read's one `frac_rep` and every rescued one 0.0.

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

/// A [`PackedReg`] in 40 bytes: `rb` in 40 bits (below `2 * l_pac`), `csub` and `frac_rep` in 32,
/// the rest in 16. Lossless; a region that does not fit is held as a [`PackedReg`].
#[derive(Clone)]
pub(super) struct NarrowReg {
    rb_lo: u32,
    csub: i32,
    frac_rep: f32,
    span: i16,
    qb: i16,
    qe: i16,
    rid: i16,
    score: i16,
    truesc: i16,
    sub: i16,
    sub_n: i16,
    seedcov: i16,
    seedlen0: i16,
    w: i16,
    alt_bw: u16,
    rb_hi: u8,
    /// bit 0 `is_alt`, bit 1 `sa_zero`.
    flags: u8,
}

const _: () = assert!(std::mem::size_of::<NarrowReg>() == 40);

impl NarrowReg {
    fn narrow(p: &PackedReg) -> Option<Self> {
        let h = |x: i32| i16::try_from(x).ok();
        Some(NarrowReg {
            rb_lo: p.rb as u32,
            csub: p.csub,
            frac_rep: p.frac_rep,
            span: h(p.span)?,
            qb: h(p.qb)?,
            qe: h(p.qe)?,
            rid: h(p.rid)?,
            score: h(p.score)?,
            truesc: h(p.truesc)?,
            sub: h(p.sub)?,
            sub_n: h(p.sub_n)?,
            seedcov: h(p.seedcov)?,
            seedlen0: h(p.seedlen0)?,
            w: h(p.w)?,
            alt_bw: p.alt_bw,
            rb_hi: u8::try_from(u64::try_from(p.rb).ok()? >> 32).ok()?,
            flags: u8::from(p.is_alt) | u8::from(p.sa_zero) << 1,
        })
    }

    fn widen(&self) -> PackedReg {
        let w = i32::from;
        PackedReg {
            rb: i64::from(self.rb_hi) << 32 | i64::from(self.rb_lo),
            span: w(self.span),
            qb: w(self.qb),
            qe: w(self.qe),
            rid: w(self.rid),
            score: w(self.score),
            truesc: w(self.truesc),
            sub: w(self.sub),
            csub: self.csub,
            sub_n: w(self.sub_n),
            seedcov: w(self.seedcov),
            seedlen0: w(self.seedlen0),
            w: w(self.w),
            frac_rep: self.frac_rep,
            alt_bw: self.alt_bw,
            is_alt: self.flags & 1 != 0,
            sa_zero: self.flags & 2 != 0,
        }
    }
}

/// A [`NarrowReg`] in 32 bytes, without `frac_rep` and `alt_bw`: the list holds the one
/// `frac_rep` of its extension regions, rescued regions (`sa_zero`) have 0.0, `alt_bw` is 0.
#[derive(Clone)]
pub(super) struct Reg32 {
    rb_lo: u32,
    csub: i32,
    span: i16,
    qb: i16,
    qe: i16,
    rid: i16,
    score: i16,
    truesc: i16,
    sub: i16,
    sub_n: i16,
    seedcov: i16,
    seedlen0: i16,
    w: i16,
    rb_hi: u8,
    flags: u8,
}

const _: () = assert!(std::mem::size_of::<Reg32>() == 32);

impl Reg32 {
    fn from_narrow(n: NarrowReg) -> Self {
        Reg32 {
            rb_lo: n.rb_lo,
            csub: n.csub,
            span: n.span,
            qb: n.qb,
            qe: n.qe,
            rid: n.rid,
            score: n.score,
            truesc: n.truesc,
            sub: n.sub,
            sub_n: n.sub_n,
            seedcov: n.seedcov,
            seedlen0: n.seedlen0,
            w: n.w,
            rb_hi: n.rb_hi,
            flags: n.flags,
        }
    }

    fn to_narrow(&self, frac: f32) -> NarrowReg {
        NarrowReg {
            rb_lo: self.rb_lo,
            csub: self.csub,
            frac_rep: if self.flags & 2 != 0 { 0.0 } else { frac },
            span: self.span,
            qb: self.qb,
            qe: self.qe,
            rid: self.rid,
            score: self.score,
            truesc: self.truesc,
            sub: self.sub,
            sub_n: self.sub_n,
            seedcov: self.seedcov,
            seedlen0: self.seedlen0,
            w: self.w,
            alt_bw: 0,
            rb_hi: self.rb_hi,
            flags: self.flags,
        }
    }
}

/// One read's regions at rest, in an exact-size block: narrow when every region fits.
pub(super) enum PackedList {
    /// `frac` is the `frac_rep` of every region not rescued.
    Narrow32 {
        frac: f32,
        regs: Box<[Reg32]>,
    },
    Narrow(Box<[NarrowReg]>),
    Wide(Box<[PackedReg]>),
}

impl PackedList {
    pub(super) fn iter_unpacked(&self) -> impl ExactSizeIterator<Item = MemAlnReg> + Clone + '_ {
        (0..self.len()).map(|i| match self {
            Self::Narrow32 { frac, regs } => regs[i].to_narrow(*frac).widen().unpack(),
            Self::Narrow(regs) => regs[i].widen().unpack(),
            Self::Wide(regs) => regs[i].unpack(),
        })
    }

    pub(super) fn len(&self) -> usize {
        match self {
            PackedList::Narrow32 { regs, .. } => regs.len(),
            PackedList::Narrow(v) => v.len(),
            PackedList::Wide(v) => v.len(),
        }
    }
}

const _: () = assert!(std::mem::size_of::<PackedList>() == 24);

impl Default for PackedList {
    fn default() -> Self {
        PackedList::Narrow(Box::default())
    }
}

/// The `frac_rep` a [`PackedList::Narrow32`] holds for `v`, when every region but the rescued
/// ones (which must have +0.0) shares it bit for bit and no region has an `alt_bw`.
fn shared_frac(v: &[MemAlnReg]) -> Option<f32> {
    let mut frac = None;
    for r in v {
        let bits = r.frac_rep.to_bits();
        let ok = if r.secondary_all == 0 {
            bits == 0
        } else {
            *frac.get_or_insert(bits) == bits
        };
        if !ok || r.alt_bw != 0 {
            return None;
        }
    }
    Some(f32::from_bits(frac.unwrap_or(0)))
}

/// Every region of `v` narrowed and mapped by `f`, or `None` when one does not fit.
fn narrow_all<T>(v: &[MemAlnReg], f: impl Fn(NarrowReg) -> T) -> Option<Box<[T]>> {
    // Filled in place, not collected through `Option`: that grows by doubling, and mimalloc keeps
    // a block shrunk by less than half, so the list would not be exact.
    let mut out = Vec::with_capacity(v.len());
    for r in v {
        out.push(f(NarrowReg::narrow(&PackedReg::pack(r))?));
    }
    Some(out.into_boxed_slice())
}

/// One read's regions packed into an exact-size list.
pub(super) fn pack_list(v: Vec<MemAlnReg>) -> PackedList {
    let narrow = match shared_frac(&v) {
        Some(frac) => {
            narrow_all(&v, Reg32::from_narrow).map(|regs| PackedList::Narrow32 { frac, regs })
        }
        None => narrow_all(&v, |n| n).map(PackedList::Narrow),
    };
    narrow.unwrap_or_else(|| PackedList::Wide(v.iter().map(PackedReg::pack).collect()))
}

pub(super) fn unpack_list(v: &PackedList) -> Vec<MemAlnReg> {
    match v {
        PackedList::Narrow32 { frac, regs } => regs
            .iter()
            .map(|n| n.to_narrow(*frac).widen().unpack())
            .collect(),
        PackedList::Narrow(v) => v.iter().map(|n| n.widen().unpack()).collect(),
        PackedList::Wide(v) => v.iter().map(PackedReg::unpack).collect(),
    }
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
            // Both list forms: this one fits the narrow form, and one out-of-range field of one
            // region moves its whole list to the wide one.
            let mut big = r.clone();
            big.seedlen0 = 40_000;
            for (list, narrow) in [
                (vec![r.clone(), r.clone()], true),
                (vec![r.clone(), big], false),
            ] {
                let p = pack_list(list.clone());
                assert_eq!(matches!(p, PackedList::Narrow(_)), narrow);
                assert_eq!(format!("{:?}", unpack_list(&p)), format!("{list:?}"));
            }
        }
    }

    #[test]
    fn narrow32_only_for_one_frac_and_no_alt_bw() {
        let ext = MemAlnReg {
            rb: 6_000_000_000,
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
            secondary_all: -1,
            w: 100,
            frac_rep: 0.25,
            is_alt: true,
            alt_sc: 0,
            alt_bw: 0,
        };
        let res = MemAlnReg {
            secondary_all: 0,
            frac_rep: 0.0,
            is_alt: false,
            truesc: 0,
            ..ext.clone()
        };
        let with = |f: fn(&mut MemAlnReg)| {
            let mut r = ext.clone();
            f(&mut r);
            r
        };
        let neg = |f: f32| MemAlnReg {
            frac_rep: f,
            ..res.clone()
        };
        let big = with(|r| r.seedlen0 = 40_000);
        let cases: [(Vec<MemAlnReg>, u8); 9] = [
            (vec![], 32),
            (vec![ext.clone(), res.clone(), ext.clone()], 32),
            (vec![res.clone(), res.clone()], 32),
            (vec![with(|r| r.frac_rep = -0.0), res.clone()], 32),
            (vec![ext.clone(), with(|r| r.frac_rep = 0.5)], 40),
            (vec![ext.clone(), neg(-0.0)], 40),
            (vec![ext.clone(), neg(0.25)], 40),
            // An `--alt-project` lifted region carries its source's `alt_bw`.
            (vec![ext.clone(), with(|r| r.alt_bw = 3)], 40),
            (vec![ext.clone(), big], 64),
        ];
        for (list, form) in cases {
            let p = pack_list(list.clone());
            let got = match p {
                PackedList::Narrow32 { .. } => 32,
                PackedList::Narrow(_) => 40,
                PackedList::Wide(_) => 64,
            };
            assert_eq!(got, form, "{list:?}");
            let u = unpack_list(&p);
            assert_eq!(format!("{u:?}"), format!("{list:?}"));
            let bits = |l: &[MemAlnReg]| l.iter().map(|r| r.frac_rep.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&u), bits(&list));
        }
    }

    #[test]
    fn every_field_out_of_range_falls_back() {
        let r = PackedReg::pack(&MemAlnReg {
            rb: (1 << 40) - 1,
            re: (1 << 40) + 32_766,
            qb: -32_768,
            qe: 32_767,
            rid: -1,
            score: 32_767,
            truesc: -32_768,
            sub: 1,
            csub: i32::MIN,
            sub_n: 2,
            seedcov: 3,
            seedlen0: 4,
            secondary: -1,
            secondary_all: 0,
            w: 5,
            frac_rep: 1.5,
            is_alt: true,
            alt_sc: 0,
            alt_bw: u16::MAX,
        });
        let n = NarrowReg::narrow(&r).expect("the edges fit");
        assert_eq!(
            format!("{:?}", n.widen().unpack()),
            format!("{:?}", r.unpack())
        );
        let bump: [fn(&mut PackedReg); 13] = [
            |p| p.rb += 1,
            |p| p.rb = -1,
            |p| p.span = 32_768,
            |p| p.qb = -32_769,
            |p| p.qe = 32_768,
            |p| p.rid = 32_768,
            |p| p.score = 32_768,
            |p| p.truesc = -32_769,
            |p| p.sub = 32_768,
            |p| p.sub_n = 32_768,
            |p| p.seedcov = 32_768,
            |p| p.seedlen0 = 32_768,
            |p| p.w = 32_768,
        ];
        for b in bump {
            let mut p = r.clone();
            b(&mut p);
            assert!(NarrowReg::narrow(&p).is_none());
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
