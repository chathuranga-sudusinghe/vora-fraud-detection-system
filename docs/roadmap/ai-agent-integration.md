# AI-agent integration

Status: deferred roadmap. The [v1.0.0 plan](../planning/mvp-plan.md) covers predictive ML serving and its frontend. Runtime AI-agent integration is a candidate for a later version. Choose the version and scope after v1.0.0 acceptance.

## Candidate direction

Consider a read-only assistant that helps an authorized user interpret a scored transaction or locate relevant project-approved context. Start by comparing the proposed workflow with the existing scoring UI and a deterministic explanation or summary. Identify the intended user, permission boundary, permitted inputs, expected improvement, and failure conditions before deciding whether an agent adds enough value.

Runtime agent work is planned after the `v1.0.0` release. Commit `d3e8d4f52043d7f010c1e9a2dd197cd6099a5822` preserves the earlier prototype and its evaluation scaffolding at `ml/agents/` and `tests/evaluation/`. Use those files as historical reference when defining the future issue and its verification scope.

## Evidence needed before integration

- Record the proposed capability and the data it can read. If it generates content, apply GEN. If it retrieves context, apply DATA, RAG, and INT where relevant. If it can act or invoke executable tools, assess AUTH, INT, and RISK, plus PROTO when a protocol is introduced. Keep any proposed external action subject to its own approval and operating limits. [Capability profiles](https://github.com/chathuranga-sudusinghe/ai-ml-engineering-framework/blob/88e7282fa96a0220a0846884f336ae12cbb0afe8/framework/profiles.md)
- Record scoped identity and permissions, untrusted inputs, safety and fallback behavior, redacted audit evidence, and an owner for acceptance. Use permitted fixtures to test denied access, untrusted instructions, service failures, and recovery as applicable. Keep the predictive scoring path usable if the assistant is unavailable.
- Open a separate issue after the Owner accepts the future use case and verification scope. Reassess data rights, operational exposure, model or provider choices, and any policy-required review for the exact candidate. [Framework decision criteria](https://github.com/chathuranga-sudusinghe/ai-ml-engineering-framework/blob/88e7282fa96a0220a0846884f336ae12cbb0afe8/framework/verification-and-acceptance.md#decision-criteria)
