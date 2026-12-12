//! The two process globals `mem -R` and `mem -C` set (`bwa_core::rg::set_rg`,
//! `set_copy_comment`), and where their output lands in an unmapped SAM line. One test in its own
//! binary, so no other test reads the globals while this one writes them.

use bwa_core::rg::{append_comment, append_rg_tag, rg_id, set_copy_comment, set_rg};
use bwa_mem4_io::write_unmapped;

#[test]
fn read_group_and_comment_globals_drive_the_trailing_tags() {
    // Before -R / -C: no RG tag, no comment.
    let mut out = Vec::new();
    append_rg_tag(&mut out);
    append_comment(&mut out, Some(b"x"));
    assert!(out.is_empty());

    // `bwa_set_rg`: the returned line is the escaped one; the ID runs from "\tID:" to the next tab.
    let line = set_rg(r"@RG\tID:grp1\tSM:s1\tPL:ILLUMINA").unwrap();
    assert_eq!(line, "@RG\tID:grp1\tSM:s1\tPL:ILLUMINA");
    assert_eq!(rg_id(), Some("grp1"));
    let mut out = Vec::new();
    append_rg_tag(&mut out);
    assert_eq!(out, b"\tRG:Z:grp1");

    // Unmapped line without -C: RG after AS/XS, then OA; the comment is not copied.
    let mut sam = Vec::new();
    write_unmapped(
        &mut sam,
        b"r1",
        b"ACGT",
        Some(b"IIII"),
        Some(b"c,1,+,4M,0,0;"),
        Some(b"BC:Z:AAA"),
    )
    .unwrap();
    assert_eq!(
        sam,
        b"r1\t4\t*\t0\t0\t*\t*\t0\t0\tACGT\tIIII\tAS:i:0\tXS:i:0\tRG:Z:grp1\tOA:Z:c,1,+,4M,0,0;\n"
    );

    // With -C the comment goes last, verbatim, after a tab.
    set_copy_comment(true);
    let mut sam = Vec::new();
    write_unmapped(
        &mut sam,
        b"r1",
        b"ACGT",
        None,
        Some(b"c,1,+,4M,0,0;"),
        Some(b"BC:Z:AAA\tXX:i:1"),
    )
    .unwrap();
    assert_eq!(
        sam,
        b"r1\t4\t*\t0\t0\t*\t*\t0\t0\tACGT\t*\tAS:i:0\tXS:i:0\tRG:Z:grp1\tOA:Z:c,1,+,4M,0,0;\tBC:Z:AAA\tXX:i:1\n"
    );
    // A read without a comment adds nothing, even under -C.
    let mut sam = Vec::new();
    write_unmapped(&mut sam, b"r2", b"A", Some(b"I"), None, None).unwrap();
    assert_eq!(
        sam,
        b"r2\t4\t*\t0\t0\t*\t*\t0\t0\tA\tI\tAS:i:0\tXS:i:0\tRG:Z:grp1\n"
    );
    set_copy_comment(false);
}
