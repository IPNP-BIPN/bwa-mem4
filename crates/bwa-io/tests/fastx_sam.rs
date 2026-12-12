//! FASTQ/FASTA reading (`Record` accessors in all three base storages, the single, paired and
//! interleaved readers) and the SAM line writers, on hand-written inputs whose expected values are
//! spelled out here. Read-group and `-C` globals are never set in this binary (see
//! `sam_globals.rs`), so no RG tag or comment is appended.

use bwa_core::dna::nt4;
use bwa_mem4_io::sam::write_mapped_se;
use bwa_mem4_io::{
    write_header, write_unmapped, FastqReader, InterleavedFastqReader, PairedFastqReader, Record,
    SqRecord,
};
use std::path::PathBuf;

/// A per-test scratch directory under the system temp dir, removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new(test: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("bwa4_io_{test}_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Scratch(dir)
    }

    fn file(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let p = self.0.join(name);
        std::fs::write(&p, bytes).unwrap();
        p
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).ok();
    }
}

/// Everything a record exposes, with the bases as nt4 codes (the only form all storages give).
#[derive(Debug, PartialEq, Eq)]
struct Seen {
    name: Vec<u8>,
    codes: Vec<u8>,
    qual: Option<Vec<u8>>,
    comment: Option<Vec<u8>>,
}

fn seen(r: &Record) -> Seen {
    let mut codes = Vec::new();
    r.codes_into(&mut codes);
    assert_eq!(codes.len(), r.seq_len());
    Seen {
        name: r.name().to_vec(),
        codes,
        qual: r.qual().map(<[u8]>::to_vec),
        comment: r.comment().map(<[u8]>::to_vec),
    }
}

fn read_all(p: &std::path::Path, coded: bool) -> Vec<Seen> {
    let mut r = FastqReader::from_path(p).unwrap();
    if coded {
        r = r.nt4();
    }
    let mut out = Vec::new();
    while let Some(rec) = r.next_record().unwrap() {
        out.push(seen(&rec));
    }
    out
}

fn codes(s: &[u8]) -> Vec<u8> {
    s.iter().map(|&b| nt4(b)).collect()
}

fn seen_of(name: &str, seq: &[u8], qual: Option<&[u8]>, comment: Option<&str>) -> Seen {
    Seen {
        name: name.as_bytes().to_vec(),
        codes: codes(seq),
        qual: qual.map(<[u8]>::to_vec),
        comment: comment.map(|c| c.as_bytes().to_vec()),
    }
}

/// A deterministic base string of length `n` over `alphabet`.
fn bases(n: usize, salt: usize, alphabet: &[u8]) -> Vec<u8> {
    (0..n)
        .map(|i| alphabet[(i * 7 + i / 3 + salt) % alphabet.len()])
        .collect()
}

#[test]
fn codes_into_agrees_across_ascii_codes_and_packed_storage() {
    // Lengths around the 4-bases-a-byte packing and the 64-base pack blocks; the plain reader keeps
    // ASCII, `.nt4()` packs all-ACGT reads and keeps an N read as one code a byte.
    let scratch = Scratch::new("codes_storage");
    let mut text = Vec::new();
    let mut want = Vec::new();
    let lens = [
        1usize, 2, 3, 4, 5, 15, 16, 17, 63, 64, 65, 127, 128, 129, 151,
    ];
    for (i, &len) in lens.iter().enumerate() {
        // Upper and lower case ACGT: packed.
        let s = bases(len, i, b"ACGTacgtTtGc");
        // Same with an N first, last, or in the middle: coded one a byte.
        let mut n = bases(len, i + 3, b"ACGTacgt");
        let at = [0, len - 1, len / 2][i % 3];
        n[at] = b"NnR"[i % 3];
        for (tag, seq) in [("p", s), ("n", n)] {
            let name = format!("{tag}{len}");
            let qual: Vec<u8> = (0..len).map(|k| b'!' + (k % 40) as u8).collect();
            text.extend_from_slice(format!("@{name} c{len}\n").as_bytes());
            text.extend_from_slice(&seq);
            text.extend_from_slice(b"\n+\n");
            text.extend_from_slice(&qual);
            text.push(b'\n');
            want.push(seen_of(&name, &seq, Some(&qual), Some(&format!("c{len}"))));
        }
    }
    let p = scratch.file("mixed.fq", &text);
    assert_eq!(read_all(&p, false), want, "ASCII storage");
    assert_eq!(read_all(&p, true), want, "coded storage");
}

#[test]
fn codes_into_appends_to_what_the_buffer_holds() {
    let scratch = Scratch::new("codes_append");
    let p = scratch.file(
        "a.fq",
        b"@r1\nACGTA\n+\nIIIII\n@r2\nNNA\n+\nIII\n@r3\nTTTT\n+\nIIII\n",
    );
    for coded in [false, true] {
        let mut r = FastqReader::from_path(&p).unwrap();
        if coded {
            r = r.nt4();
        }
        let mut out = vec![9u8, 9];
        while let Some(rec) = r.next_record().unwrap() {
            rec.codes_into(&mut out);
        }
        // r1 ACGTA = 0 1 2 3 0, r2 NNA = 4 4 0, r3 TTTT = 3 3 3 3, after the two 9s.
        assert_eq!(
            out,
            [9, 9, 0, 1, 2, 3, 0, 4, 4, 0, 3, 3, 3, 3],
            "coded {coded}"
        );
    }
}

#[test]
fn plain_reader_keeps_the_sequence_bytes_as_written() {
    // `seq()` is the ASCII as sequenced: neither uppercased nor validated.
    let scratch = Scratch::new("ascii_seq");
    let p = scratch.file("s.fq", b"@r\nacGTnR.\n+\nABCDEFG\n");
    let mut r = FastqReader::from_path(&p).unwrap();
    let rec = r.next_record().unwrap().unwrap();
    assert_eq!(rec.seq(), b"acGTnR.");
    assert_eq!(rec.seq_len(), 7);
    assert_eq!(rec.qual(), Some(&b"ABCDEFG"[..]));
    assert!(r.next_record().unwrap().is_none());
    assert!(r.next_record().unwrap().is_none(), "stays at the end");
}

#[test]
fn names_drop_comment_and_mate_suffix_like_kseq_and_trim_readno() {
    // kseq splits the header at the first whitespace; bwa's trim_readno then drops a trailing
    // "/<digit>" from names longer than two bytes. The comment is the rest of the line after the
    // separating whitespace byte.
    let scratch = Scratch::new("names");
    let p = scratch.file(
        "n.fq",
        b"@frag/1 BC:Z:AC\tRG:Z:x\nA\n+\nI\n\
          @frag/2\nC\n+\nI\n\
          @a/1\nG\n+\nI\n\
          @x/12\nT\n+\nI\n\
          @tab\tsep\nA\n+\nI\n\
          @odd/z q\nA\n+\nI\n",
    );
    let got: Vec<(Vec<u8>, Option<Vec<u8>>)> = read_all(&p, false)
        .into_iter()
        .map(|s| (s.name, s.comment))
        .collect();
    let want: Vec<(Vec<u8>, Option<Vec<u8>>)> = vec![
        (b"frag".to_vec(), Some(b"BC:Z:AC\tRG:Z:x".to_vec())),
        (b"frag".to_vec(), None),
        (b"a".to_vec(), None),
        (b"x/12".to_vec(), None),
        (b"tab".to_vec(), Some(b"sep".to_vec())),
        (b"odd/z".to_vec(), Some(b"q".to_vec())),
    ];
    assert_eq!(got, want);
}

#[test]
fn fasta_records_have_no_quality_and_multi_line_sequence_is_joined() {
    // kseq reads FASTA: lines after the header are concatenated up to the next '>', and no quality
    // exists (SAM QUAL becomes '*').
    let scratch = Scratch::new("fasta");
    let p = scratch.file(
        "r.fa",
        b">r1 first read\nACGTACGT\nTTGG\n>r2/1\nNACG\n>r3\nacgt\nACGT\nAC\n",
    );
    let want = vec![
        seen_of("r1", b"ACGTACGTTTGG", None, Some("first read")),
        seen_of("r2", b"NACG", None, None),
        seen_of("r3", b"acgtACGTAC", None, None),
    ];
    assert_eq!(read_all(&p, false), want, "plain");
    assert_eq!(read_all(&p, true), want, "packed / coded");
}

#[test]
fn wrapped_fastq_is_joined_through_the_reader() {
    // A FASTQ whose sequence and quality span several lines is read like kseq reads it.
    let scratch = Scratch::new("wrapped");
    let p = scratch.file(
        "w.fq",
        b"@r1 c\nACGT\nAC\n+\nIIII\nJJ\n@r2\nGG\nTT\n+r2\nAB\nCD\n",
    );
    let want = vec![
        seen_of("r1", b"ACGTAC", Some(b"IIIIJJ"), Some("c")),
        seen_of("r2", b"GGTT", Some(b"ABCD"), None),
    ];
    assert_eq!(read_all(&p, false), want);
    assert_eq!(read_all(&p, true), want);
}

#[test]
fn crlf_line_ends_are_not_part_of_the_record() {
    // kseq drops a '\r' before the '\n' of a line; the record carries no carriage return.
    let scratch = Scratch::new("crlf");
    let fq = scratch.file(
        "c.fq",
        b"@r1 cm\r\nACGT\r\n+\r\nIIII\r\n@r2\r\nGN\r\n+\r\nAB\r\n",
    );
    let want = vec![
        seen_of("r1", b"ACGT", Some(b"IIII"), Some("cm")),
        seen_of("r2", b"GN", Some(b"AB"), None),
    ];
    assert_eq!(read_all(&fq, false), want);
    assert_eq!(read_all(&fq, true), want);
    let fa = scratch.file("c.fa", b">r1\r\nACG\r\nTT\r\n>r2\r\nA\r\n");
    let want = vec![
        seen_of("r1", b"ACGTT", None, None),
        seen_of("r2", b"A", None, None),
    ];
    assert_eq!(read_all(&fa, false), want);
}

#[test]
fn blank_lines_between_fasta_records_are_skipped() {
    // kseq ignores empty lines inside FASTA sequence; a blank line before the next header adds no
    // bases.
    let scratch = Scratch::new("blank");
    let p = scratch.file("b.fa", b">r1\nACGT\n\nGG\n\n>r2\nTT\n\n");
    let want = vec![
        seen_of("r1", b"ACGTGG", None, None),
        seen_of("r2", b"TT", None, None),
    ];
    assert_eq!(read_all(&p, false), want);
}

#[test]
fn next_batch_returns_every_record_once_in_order() {
    let scratch = Scratch::new("batches");
    let mut text = String::new();
    for i in 0..37 {
        let len = 1 + i % 9;
        text.push_str(&format!(
            "@r{i}\n{}\n+\n{}\n",
            "A".repeat(len),
            "I".repeat(len)
        ));
    }
    let p = scratch.file("b.fq", text.as_bytes());
    for k in [1usize, 5, 13, 1000] {
        let mut r = FastqReader::from_path(&p).unwrap();
        let mut names = Vec::new();
        loop {
            let batch = r.next_batch(k).unwrap();
            if batch.is_empty() {
                break;
            }
            names.extend(batch.iter().map(|rec| rec.name().to_vec()));
        }
        let want: Vec<Vec<u8>> = (0..37).map(|i| format!("r{i}").into_bytes()).collect();
        assert_eq!(names, want, "k_batch {k}");
    }
}

fn write_pair_files(scratch: &Scratch) -> (PathBuf, PathBuf, PathBuf, Vec<(Seen, Seen)>) {
    let (mut r1, mut r2, mut il) = (Vec::new(), Vec::new(), Vec::new());
    let mut want = Vec::new();
    for i in 0..25usize {
        let s1 = bases(30 + i, i, b"ACGT");
        let mut s2 = bases(40 - i, i + 1, b"ACGT");
        if i % 4 == 0 {
            let at = i % s2.len();
            s2[at] = b'N';
        }
        let q1 = vec![b'5'; s1.len()];
        let q2 = vec![b'#'; s2.len()];
        let rec = |mate: u8, seq: &[u8], q: &[u8], out: &mut Vec<u8>| {
            out.extend_from_slice(format!("@p{i}/{mate} m{mate}\n").as_bytes());
            out.extend_from_slice(seq);
            out.extend_from_slice(b"\n+\n");
            out.extend_from_slice(q);
            out.push(b'\n');
        };
        rec(1, &s1, &q1, &mut r1);
        rec(2, &s2, &q2, &mut r2);
        rec(1, &s1, &q1, &mut il);
        rec(2, &s2, &q2, &mut il);
        let name = format!("p{i}");
        want.push((
            seen_of(&name, &s1, Some(&q1), Some("m1")),
            seen_of(&name, &s2, Some(&q2), Some("m2")),
        ));
    }
    (
        scratch.file("r1.fq", &r1),
        scratch.file("r2.fq", &r2),
        scratch.file("il.fq", &il),
        want,
    )
}

#[test]
fn paired_and_interleaved_readers_yield_the_same_mates() {
    let scratch = Scratch::new("pairs");
    let (p1, p2, il, want) = write_pair_files(&scratch);
    for nt4 in [false, true] {
        for k in [1usize, 100, usize::MAX] {
            let mut pe = PairedFastqReader::from_paths(&p1, &p2, nt4).unwrap();
            let mut got_pe = Vec::new();
            loop {
                let b = pe.next_batch(k).unwrap();
                if b.is_empty() {
                    break;
                }
                got_pe.extend(b.iter().map(|(a, b)| (seen(a), seen(b))));
            }
            let mut ilr = InterleavedFastqReader::from_path(&il, nt4).unwrap();
            let mut got_il = Vec::new();
            loop {
                let b = ilr.next_batch(k).unwrap();
                if b.is_empty() {
                    break;
                }
                got_il.extend(b.iter().map(|(a, b)| (seen(a), seen(b))));
            }
            assert_eq!(got_pe, want, "paired nt4 {nt4} k {k}");
            assert_eq!(got_il, want, "interleaved nt4 {nt4} k {k}");
        }
    }
}

#[test]
fn interleaved_reader_refuses_an_odd_count_and_non_mates() {
    let scratch = Scratch::new("il_bad");
    let odd = scratch.file("odd.fq", b"@a/1\nA\n+\nI\n@a/2\nC\n+\nI\n@b/1\nG\n+\nI\n");
    let mut r = InterleavedFastqReader::from_path(&odd, false).unwrap();
    assert!(r.next_batch(usize::MAX).is_err(), "unpaired last read");
    let mixed = scratch.file("mix.fq", b"@a/1\nA\n+\nI\n@b/2\nC\n+\nI\n");
    let mut r = InterleavedFastqReader::from_path(&mixed, false).unwrap();
    assert!(
        r.next_batch(usize::MAX).is_err(),
        "consecutive reads not mates"
    );
    let empty = scratch.file("e.fq", b"");
    let mut r = InterleavedFastqReader::from_path(&empty, false).unwrap();
    assert!(r.next_batch(usize::MAX).unwrap().is_empty());
}

fn sq(name: &str, len: i64, is_alt: bool) -> SqRecord {
    SqRecord {
        name: name.into(),
        len,
        is_alt,
    }
}

#[test]
fn header_bytes_for_two_contigs_and_a_user_block() {
    // bwa_print_sam_hdr: one @SQ per contig (AH:* on ALT), then the -H/-R block, then @PG.
    let mut out = Vec::new();
    write_header(
        &mut out,
        &[sq("chr1", 1000, false), sq("chr1_alt", 30, true)],
        Some("@RG\tID:g\tSM:s\n@CO\thello"),
        "bwa-mem2",
        "bwa-mem2",
        "2.2.1",
        "bwa-mem2 mem ref r.fq",
    )
    .unwrap();
    assert_eq!(
        String::from_utf8(out).unwrap(),
        "@SQ\tSN:chr1\tLN:1000\n\
         @SQ\tSN:chr1_alt\tLN:30\tAH:*\n\
         @RG\tID:g\tSM:s\n@CO\thello\n\
         @PG\tID:bwa-mem2\tPN:bwa-mem2\tVN:2.2.1\tCL:bwa-mem2 mem ref r.fq\n"
    );
}

#[test]
fn header_keeps_generated_sq_when_the_block_only_mentions_sq_mid_line() {
    // Only a line STARTING with "@SQ\t" replaces the generated @SQ lines.
    let mut out = Vec::new();
    write_header(
        &mut out,
        &[sq("c", 5, false)],
        Some("@CO\tsee @SQ\tlines"),
        "i",
        "p",
        "v",
        "cl",
    )
    .unwrap();
    assert_eq!(
        String::from_utf8(out).unwrap(),
        "@SQ\tSN:c\tLN:5\n@CO\tsee @SQ\tlines\n@PG\tID:i\tPN:p\tVN:v\tCL:cl\n"
    );
    let mut out = Vec::new();
    write_header(
        &mut out,
        &[sq("c", 5, false)],
        Some("@CO\tx\n@SQ\tSN:u\tLN:9"),
        "i",
        "p",
        "v",
        "cl",
    )
    .unwrap();
    assert_eq!(
        String::from_utf8(out).unwrap(),
        "@CO\tx\n@SQ\tSN:u\tLN:9\n@PG\tID:i\tPN:p\tVN:v\tCL:cl\n"
    );
}

#[test]
fn unmapped_record_with_oa_and_empty_quality() {
    // Comment is dropped (-C off in this binary); OA follows AS/XS; an empty quality prints '*'.
    let mut out = Vec::new();
    write_unmapped(
        &mut out,
        b"q",
        b"NNAC",
        Some(b""),
        Some(b"chr1,5,+,4M,60,0;"),
        Some(b"BC:Z:x"),
    )
    .unwrap();
    assert_eq!(
        out,
        b"q\t4\t*\t0\t0\t*\t*\t0\t0\tNNAC\t*\tAS:i:0\tXS:i:0\tOA:Z:chr1,5,+,4M,60,0;\n"
    );
}

#[test]
fn mapped_se_line_layout() {
    // QNAME FLAG RNAME POS MAPQ CIGAR, then RNEXT/PNEXT/TLEN as "*\t0\t0", SEQ, QUAL, tags.
    let mut out = Vec::new();
    write_mapped_se(
        &mut out,
        b"read7",
        16,
        "chr2",
        12345,
        60,
        "3S47M",
        b"ACGT",
        Some(b"IIII"),
        b"NM:i:0\tMD:Z:47\tAS:i:47\tXS:i:0",
    )
    .unwrap();
    assert_eq!(
        out,
        b"read7\t16\tchr2\t12345\t60\t3S47M\t*\t0\t0\tACGT\tIIII\tNM:i:0\tMD:Z:47\tAS:i:47\tXS:i:0\n"
    );
    // No quality and no tags: '*' and no trailing tab.
    let mut out = Vec::new();
    write_mapped_se(&mut out, b"r", 0, "c", 1, 0, "4M", b"ACGT", None, b"").unwrap();
    assert_eq!(out, b"r\t0\tc\t1\t0\t4M\t*\t0\t0\tACGT\t*\n");
    let mut out = Vec::new();
    write_mapped_se(
        &mut out,
        b"r",
        2048,
        "c",
        1,
        0,
        "4M",
        b"AC",
        Some(b""),
        b"x",
    )
    .unwrap();
    assert_eq!(out, b"r\t2048\tc\t1\t0\t4M\t*\t0\t0\tAC\t*\tx\n");
}
