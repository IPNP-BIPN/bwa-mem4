#!/usr/bin/env python3
"""Run from the repo root as `python3 testdata/mem/make_reads.py .`. Builds testdata/mem/{pe_1.fq,pe_2.fq,se.fq}: reads for the bwa-mem2 oracle fixtures.

PE: 150 simulated FR pairs (scripts/make_test_reads.py, seed 7, 101 bp, insert 300) plus
hand-made pairs: an unmappable mate, a discordant (far) pair, an RF pair, a mate with many
mismatches (rescue candidate), a mate with Ns, a mate shorter than the min seed length.
SE: the 150 R1 reads plus two exact repeats (XA, MAPQ 0), a TA tandem repeat, and R1 reads plus hand-made single reads: reverse strand, chimeric (supplementary),
soft-clipped tail, deletion, insertion, N run, too short, random, with a SAM comment (-C)."""
import subprocess, sys, os
repo = sys.argv[1]
out = os.path.join(repo, "testdata/mem"); os.makedirs(out, exist_ok=True)
ref = "".join(l.strip().upper() for l in open(os.path.join(repo, "testdata/tiny/tiny.fa")) if not l.startswith(">"))
tmp = os.path.join(out, "_sim")
subprocess.check_call([sys.executable, os.path.join(repo, "scripts/make_test_reads.py"), os.path.join(repo, "testdata/tiny/tiny.fa"),
                       tmp, "--n", "150", "--len", "101", "--seed", "7", "--insert", "300", "--sub-rate", "10", "--indel-rate", "2"])
C = str.maketrans("ACGTN", "TGCAN")
rc = lambda s: s.translate(C)[::-1]
class Lcg:
    def __init__(s, seed): s.x = (seed ^ 0x5DEECE66D) & ((1 << 48) - 1)
    def below(s, n):
        s.x = (s.x * 0x5DEECE66D + 0xB) & ((1 << 48) - 1); return (s.x >> 17) % n
g = Lcg(99)
rnd = lambda n: "".join("ACGT"[g.below(4)] for _ in range(n))
def mism(s, every):
    s = list(s)
    for i in range(every // 2, len(s), every): s[i] = "ACGT"[("ACGT".index(s[i]) + 1) % 4]
    return "".join(s)
def fq(name, seq, comment=None):
    return f"@{name}{' ' + comment if comment else ''}\n{seq}\n+\n{''.join(chr(33 + 10 + (i * 7) % 31) for i in range(len(seq)))}\n"

pe1 = open(tmp + "_1.fq").read(); pe2 = open(tmp + "_2.fq").read()
se = open(tmp + "_1.fq").read().replace("/1\n", "\n")
os.remove(tmp + "_1.fq"); os.remove(tmp + "_2.fq")
L = 101
pairs = [
    ("hand_unmappable_mate", ref[10000:10000 + L], rnd(L)),
    ("hand_discordant", ref[20000:20000 + L], rc(ref[150000:150000 + L])),
    ("hand_rf_orientation", rc(ref[30000:30000 + L]), ref[30250:30250 + L]),
    ("hand_rescue_mate", ref[40000:40000 + L], rc(mism(ref[40200:40200 + L], 15))),
    ("hand_n_mate", ref[50000:50000 + L], rc(ref[50220:50220 + 40] + "N" * 21 + ref[50281:50321])),
    ("hand_short_mate", ref[60000:60000 + L], rc(ref[60250:60265])),
    ("hand_both_random", rnd(L), rnd(L)),
]
for n, a, b in pairs:
    pe1 += fq(n + "/1", a); pe2 += fq(n + "/2", b)
singles = [
    ("hand_reverse", rc(ref[70000:70000 + 120])),
    ("hand_chimeric", ref[80000:80000 + 70] + ref[160000:160000 + 70]),
    ("hand_chimeric_rc", ref[90000:90000 + 80] + rc(ref[170000:170000 + 60])),
    ("hand_softclip_tail", ref[100000:100000 + 110] + rnd(30)),
    ("hand_deletion", ref[110000:110000 + 60] + ref[110005 + 60:110005 + 120]),
    ("hand_insertion", ref[120000:120000 + 60] + "GATTA" + ref[120060:120120]),
    ("hand_n_run", ref[130000:130000 + 50] + "N" * 10 + ref[130060:130110]),
    ("hand_too_short", ref[140000:140000 + 15]),
    ("hand_random", rnd(150)),
    ("hand_long", mism(ref[145000:145000 + 250], 31)),
    ("hand_repeat_51", ref[21491:21491 + 51]),
    ("hand_repeat_62_rc", rc(ref[36405:36405 + 62])),
    ("hand_tandem_ta", ref[77540:77540 + 130]),
    ("hand_with_comment", ref[5000:5000 + 100], "BC:Z:ACGTACGT"),
]
for s in singles:
    se += fq(s[0], s[1], s[2] if len(s) > 2 else None)
open(os.path.join(out, "pe_1.fq"), "w").write(pe1)
open(os.path.join(out, "pe_2.fq"), "w").write(pe2)
open(os.path.join(out, "se.fq"), "w").write(se)
