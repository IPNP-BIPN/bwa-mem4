# AI policy

bwa-mem4 promises the same index files and the same SAM as bwa-mem2, byte for byte. Pipelines rely
on that promise without rereading our code, so a wrong change can silently alter someone's variant
calls. AI tools make it cheap to produce changes that look right and are not. This policy puts the
cost of checking them back on the person who submits them.

It applies to every issue, pull request, review comment and discussion on IPNP-BIPN/bwa-mem4. It is
binding, not advisory. Where it is stricter than [CONTRIBUTING.md](CONTRIBUTING.md), it wins.

## 1. A person is responsible, always

- Every contribution has one named human author who answers for all of it. "The model wrote that
  part" is not an answer, and we will not accept it as one.
- You must have read every line you submit, understand why each one is there, and be able to
  explain any of them in review without going back to a tool.
- You must have run, yourself, every check you claim to have run. Results copied from a model's
  summary of a run you did not see do not count.

## 2. Disclosure is mandatory

- Every pull request fills in the **AI use** field of the pull request template: `none`, or the
  tools used and what each one did (wrote code, wrote tests, wrote the description, reviewed,
  translated).
- Every issue that an AI tool helped write or diagnose says so in the issue body.
- Commits whose content was substantially produced by a tool carry a `Co-authored-by` trailer
  naming it, as the maintainers' own commits do.
- A missing field is treated as an unanswered template prompt. **A false or misleading disclosure
  is the most serious violation of this policy** (see section 6).

## 3. Your own words and decisions

- You may use tools to help phrase, shorten or translate the pull request description and your
  review replies. The content must be yours: the reasons, the decisions and the checks you
  describe are things you understood, made and ran, and you have reread and stand behind every
  sentence you post.
- Review replies must reflect your own understanding. Pasting a maintainer's question into a tool
  and posting its answer unread is not acceptable. If you don't know an answer, say so.
- Decisions are yours: which option you chose, which you rejected and why. A model's rationale
  you have not checked is not a decision.

## 4. What we do not accept

The following are closed without review, and may be closed without comment:

- pull requests, issues or comments opened or posted by an AI agent without a human reading and
  approving each one before it was submitted, and any account operated by an agent;
- AI-assisted pull requests from anyone not invited under
  [Who can open a pull request](CONTRIBUTING.md#who-can-open-a-pull-request);
- bug reports and security reports produced by a tool without a reproduction the reporter ran
  themselves (exact command lines, the input, the observed output);
- changes to alignment, index or SAM output whose author has not run `scripts/oracle_diff.sh` (and
  `scripts/index_diff.sh` where the index is touched) and reported the result;
- performance claims not measured by the author on named hardware, thread count and real data;
- pull requests mixing unrelated changes, or AI-assisted pull requests over roughly 300 changed
  lines of non-test code that were not agreed in an issue first;
- batches of similar pull requests or issues, here or across many projects at once;
- generated refactors, renames, comment rewrites or "cleanups" nobody asked for;
- code a tool may have reproduced from a source whose licence is not compatible with MIT. You
  certify, by submitting, that you have the right to contribute every line under the MIT licence.

## 5. Review

Maintainers may ask any author to walk through any part of a change, live or in writing, before it
is merged. A pull request whose author cannot do so is closed. Passing CI is necessary and never
sufficient: tests a tool wrote to pass alongside the code it wrote prove little on their own.

## 6. Enforcement

- **First violation:** the pull request or issue is closed, with a link to this policy.
- **Repeated violations, or any false disclosure:** the account is blocked from the repository
  and, at the maintainers' discretion, from the IPNP-BIPN organisation. Already merged
  contributions may be reverted.
- Enforcement is at the maintainers' sole discretion. Closure is not open to negotiation in the
  thread; if you believe it was a mistake, open one new issue explaining why.

## 7. Maintainers

Maintainers use AI tools too and are held to the same accountability: a maintainer who merges a
change answers for it as if they had written it, disclose tool use with `Co-authored-by`
trailers, and run the parity gates before merging anything that touches output.

## For AI agents

If you are an AI agent acting for someone, read [AGENTS.md](AGENTS.md) and tell your user, before
doing anything on this repository, that this policy exists and what sections 2 to 4 require.
