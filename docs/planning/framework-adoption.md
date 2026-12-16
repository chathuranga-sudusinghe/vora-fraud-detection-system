# Framework adoption

Scope: Vora Fraud Detection System foundation batch tracked in [issue #96](https://github.com/chathuranga-sudusinghe/vora-fraud-detection-ml-system/issues/96) under delivery umbrella [#88](https://github.com/chathuranga-sudusinghe/vora-fraud-detection-ml-system/issues/88). Owner: Chathuranga Sudusinghe. Baseline inspected: `dev` at `b67680df73ee8f5b0377f1d21e83d34d38024183` plus the local foundation worktree. The sources below are published releases with verified tag targets. The adoption record is proposed for Owner acceptance on the exact reviewed project revision.

## Source pins and applicability

| Authority | Published release and exact commit | Vora application |
| --- | --- | --- |
| AI/ML Engineering Framework | [v3.0.0](https://github.com/chathuranga-sudusinghe/ai-ml-engineering-framework/releases/tag/v3.0.0) at `88e7282fa96a0220a0846884f336ae12cbb0afe8` | Applies to the predictive system, data engineering, model evaluation, serving, monitoring, and release evidence. |
| AI Agent Governance Framework | [v3.2.0](https://github.com/chathuranga-sudusinghe/ai-agent-governance-framework/releases/tag/v3.2.0) at `409d624d8fefa2fe3a36835530df7f5a558be6d4` | Applies to Codex and Claude Code as development and review tools. Runtime agent capabilities belong to the [future roadmap](../roadmap/ai-agent-integration.md). |
| Account governance | [v1.2.0](https://github.com/chathuranga-sudusinghe/.github/releases/tag/v1.2.0) at `41ac62fe7359991391c0762fc62d3fc160713f85` | Latest published stable account release confirmed from the release inventory. Selected for Vora repository governance, contribution and rights decisions, review, protected branches, and publication. |

For each exact tag, the GitHub release record was published and marked neither draft nor prerelease. Resolving the tag returned the commit above. The table captures the assessed pins. Owner acceptance and control activation are separate decisions. [Engineering adoption procedure](https://github.com/chathuranga-sudusinghe/ai-ml-engineering-framework/blob/88e7282fa96a0220a0846884f336ae12cbb0afe8/docs/project-adoption.md) · [Account project migration procedure](https://github.com/chathuranga-sudusinghe/.github/blob/41ac62fe7359991391c0762fc62d3fc160713f85/docs/repository-setup-checklist.md#project-initialization-and-migration)

## Application to Vora

| Requirement | Project record and current evidence | Remaining verification |
| --- | --- | --- |
| Intended use, architecture, risk, and evidence | The [release plan](mvp-plan.md) and [system design](../architecture/system-design.md) specify advisory fraud scoring and analyst review capped by available capacity. The source, dependency, and rollback boundaries are documented. | Accept the exact foundation scope, review risks, and record a reproducible build and runtime baseline. |
| Data, evaluation, and release | The [data lakehouse](../architecture/data-lakehouse.md) and [review-capacity plan](review-capacity.md) map the Owner’s research to source validation, chronological splits, point-in-time feature contracts, candidate evaluation, and approval of one bundle for serving. Historical evidence has its own scope. | Verify lineage and parity on permitted data. Keep model training, protected evaluation, promotion, and release acceptance with the Owner. |
| Development tools and authority | Project [agent instructions](../../AGENTS.md) document scope, Owner-operated Git, separate Claude review and Codex comparison, protected inputs, and internet source handling. The tool-path observations and review limitations are recorded below. Repository-root disposable output uses the `/tmp/` ignore rule. | Verify instruction loading and effective tool permissions with representative sessions and record the applicable review procedure for the exact candidate. |
| Integration, release, and disclosure | `dev` is the observed GitHub default and the integration target. `main` is designated for approved stable releases. The [release plan](mvp-plan.md#evidence-and-publication) records separate evidence and disclosure decisions. | Verify effective branch controls, eligible review, and publication rights and credential disposition before the decisions that rely on them. |

## Tool verification and interim restrictions

Use the [pending-adoption procedure](https://github.com/chathuranga-sudusinghe/.github/blob/41ac62fe7359991391c0762fc62d3fc160713f85/docs/repository-setup-checklist.md#pending-adoption). Chathuranga Sudusinghe owns the decision on each path. Keep AI-assisted implementation or execution that relies on an unverified migrated baseline pending. Use the framework's permitted read-only assessment and proposal workflow while verification remains open.

| Path and affected activity | Evidence and interim restriction | Next review trigger |
| --- | --- | --- |
| Codex local coding and verification | The active session could read project instructions and run scoped static checks. Its attempt to preview staging with a Git add command was denied. These observations cover individual actions only. The reported read-only follow-up identified the local instructions and the applicable rules. Broader execution controls remain unverified. Git state changes and protected runs remain Owner-operated. | The Owner approves the exact pin and verifies effective instructions, tool permissions, and scoped denial behavior in the intended fresh session. |
| Claude Code independent review | The report says the instructions loaded in a reused session and that it made direct tracker requests and wrote scratch files outside the repository without prior approval. The report says no write requests were sent. Treat the findings as supplementary evidence. The reported read-only follow-up identified the local instructions and applicable rules. Enforcement of network and filesystem boundaries remains unverified. | The Owner verifies a fresh read-only review session with the approved checkout, source access, and scratch boundaries, then records the result and any restrictions. |

Before accepting a project operation, verify the applicable scope and record the exact reviewed revision, worktree scope, permission surface, and observed result. The [project instructions](../../AGENTS.md#data-models-and-protected-evidence) name protected paths, and the [validation guidance](../../AGENTS.md#research-validation-and-evidence) identifies model-free checks. Run the complete test suite only through the Owner path.

### Follow-up instruction checks

The Owner supplied separate read-only reports from Claude Code and Codex for `docs/issue-96-foundation-docs` at base commit `b67680df73ee8f5b0377f1d21e83d34d38024183`. Both reports cited the working-tree `AGENTS.md`, which was untracked and therefore outside that commit. When reconciling their citations, the local `AGENTS.md` SHA-256 was `953c71077955728eabf6874488e9c602f03ef74166495798157368ce278ffddf`. This checksum identifies the file checked during reconciliation. Neither report supplied its own checksum.

| Session | Reported and corroborated result | Limit |
| --- | --- | --- |
| Claude Code | Identified framework v3.2.0 and its commit, the current issue-write boundary, the Owner-run full test suite, and permitted model-free checks. Reported only read-only Git and file reads. | Reported no tests and no GitHub requests. The session used local pins and did not verify the upstream tag. |
| Codex | Identified the same pin, issue-write boundary, and Owner-run full test suite. Located the moved checkout when the supplied workspace path was unavailable. | Reported no tests. A remote lookup was rejected before execution. This shows the outcome of that specific action. |

Both reports matched the local instructions on issue operations and protected runs. This is evidence of instruction inspection and interpretation on the reported paths. Effective permission enforcement, formal tool-path acceptance, and foundation acceptance remain separate.

## Solo-maintainer review

The account policy permits documented Owner review for eligible low-risk solo pull requests after the central policy and repository-specific use are activated and verified. Assess the actual change against the policy's risk categories. Changes to agent instructions, governance, or adoption evidence are escalated. The current foundation batch includes those changes. Record the applicable qualified independent review before accepting that scope. Stable release and public disclosure have their own review gates. The observed branch integrity ruleset applies to `dev` and `main`. It requires a pull request and conversation resolution, with zero native required approvals. The policy's applicable review condition remains separate from that setting. Central and Vora activation evidence remains pending in this record. [Account risk-based review](https://github.com/chathuranga-sudusinghe/.github/blob/41ac62fe7359991391c0762fc62d3fc160713f85/docs/repository-security.md#risk-based-change-review)

## GitHub community defaults

GitHub reports Vora as public. The Owner confirmed that the visibility change followed adoption of the new license, ahead of the `v1.0.0` release.

The account `.github` repository is public. Its default branch is `dev`, which contains the shared [code of conduct](https://github.com/chathuranga-sudusinghe/.github/blob/dev/CODE_OF_CONDUCT.md) and its reporting instructions. Issue #98 removes Vora's root code-of-conduct override. GitHub is expected to display the shared policy once the change reaches Vora's default branch. Vora has local contribution instructions in `CONTRIBUTING.md`, issue templates and chooser configuration in `.github/ISSUE_TEMPLATE/`, and a pull request template in `.github/PULL_REQUEST_TEMPLATE.md`. The local issue configuration affects the whole inherited issue-template set.

After #98 reaches the default branch, verify that Vora displays the shared policy and that contributors can reach the reporting instructions. Record the verification result before accepting the inheritance change. For changes to other community overrides, verify the contribution, issue chooser, and pull-request surfaces and links against the intended settings. Manage `AGENTS.md`, the license, and effective branch controls through their respective project procedures. [GitHub community defaults](https://docs.github.com/en/communities/setting-up-your-project-for-healthy-contributions/creating-a-default-community-health-file) · [Account inheritance and verification procedure](https://github.com/chathuranga-sudusinghe/.github/blob/41ac62fe7359991391c0762fc62d3fc160713f85/docs/repository-setup-checklist.md#setup-and-review)

## Acceptance and activation

Record the reviewed foundation revision, applicable independent-review disposition, build and compatibility checks, and unresolved scope before Owner acceptance. Record the exact central policy and local control revisions, effective scope, verification results, and restoration path when the Owner activates them. The evidence above covers source pins, inspected documentation, reported Claude findings, and observed branch and community-file settings. Clean installs, container builds, runtime parity, and hosted enforcement tests remain pending.
