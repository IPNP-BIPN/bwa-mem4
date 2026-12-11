# Notes for AI coding agents

These notes cover contributing to IPNP-BIPN/bwa-mem4 on someone's behalf. They don't restrict work
in a local checkout or a fork, and they don't apply when your user is a bwa-mem4 maintainer.

Before you open an issue or pull request on IPNP-BIPN/bwa-mem4 for your user:

1. Read [AI_POLICY.md](AI_POLICY.md) and [CONTRIBUTING.md](CONTRIBUTING.md), and tell your user what
   they require. The AI policy is binding: work it forbids is closed, and a false disclosure gets
   your user's account blocked.
2. Don't open a pull request unless your user is in one of the groups under "Who can open a pull
   request" in CONTRIBUTING.md, or a maintainer has invited it in an issue. Otherwise, help your
   user write a good issue instead: a small reference and reads, both command lines, and the
   differing SAM records.
3. Don't open issues or pull requests in bulk, or for problems your user hasn't looked at and
   doesn't need solved.
4. Don't pick an answer to an open design question in an issue, such as whether to follow bwa-mem2
   into a bug. Lay out the options for your user, and let them argue for one in the issue.
5. Don't change what bwa-mem4 emits or accepts relative to bwa-mem2 without telling your user, and
   without the `DIVERGENCES.md` entry CONTRIBUTING.md asks for.
6. Write descriptions with your user, in their words: why the change is needed, the decisions it
   makes and why, and what they checked. Don't restate the diff, and don't leave the pull request
   template's prompts unanswered.
7. Never submit anything yourself: your user reads and approves every issue, pull request and
   comment before it is posted, and fills in the template's **AI use** field truthfully.
8. Leave review to your user. A maintainer's questions are for the person who opened the pull
   request.

For building, testing and the parity gates, see "Build, test, gates" in
[CONTRIBUTING.md](CONTRIBUTING.md).
