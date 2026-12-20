# v0.5.0 rollback baseline evidence

[Issue #99](https://github.com/chathuranga-sudusinghe/vora-fraud-detection-system/issues/99) establishes a rollback baseline using the `v0.4.0` methodology. The historical tag points to `2b752dd4294f116f66b4cc845d1c0c6f599a1760`. Candidate verification is in progress. No retraining result, restoration, or release acceptance has been recorded.

CatBoost is the single rollback model for `v0.5.0`, with
`POST /predict/catboost` as its only scoring route. The rollback
configuration uses `FDS_SCORING_MODE=catboost-only`. A fresh CatBoost
candidate and its runtime rehearsal remain pending.

## Historical LightGBM feature contract

The Owner reported `6 passed in 1.87s` for `tests/test_feature_contract_guards.py` on Python 3.12, in the `chore/issue-99-release-v0.5.0` working tree based on `7c270e7`. The test command used `PYTHONPATH="$PWD/src"`, disabled bytecode and pytest cache writes, and kept temporary output under the ignored repository `tmp/` directory. This result applies to the working-tree snapshot used for that run. Repeat the check on the exact release candidate.

- The existing LightGBM feature metadata, transformer, and booster agreed on the original 445 ordered feature names. The legacy transformer and its historical time-delta fallback remained compatible with the representative input.
- The fresh transformer froze the five UID aggregates into its schema, excluded the two unsupported UID time deltas, and preserved ordered column names and dtypes on the synthetic serving input with an unseen UID. The Owner-run checks loaded existing artifacts and fit preprocessing on synthetic rows. They did not fit a LightGBM model or use project data for training.
- The historical 438-feature result describes the earlier implementation. See the [feature reconciliation evidence](feature-contract-reconciliation.md) for the original comparison and the limitations of the historical 445-column serving path.

At `31548e8102e0e56ed4b4ef1b68c37d776a26e52f` on `dev`, the Owner used
PyArrow 24.0.0 in the WSL Python 3.12 environment to inspect the Train and
Validation feature-file schemas. Both had 445 input columns and projected to
the expected 443 feature names in order. The retained input fields matched in
Arrow type. The Owner also verified that the Train feature file matched the
SHA-256 in the [historical training manifest](../../artifacts/runs/training_20260304T155620Z/manifest.json).
The manifest records only a path for the Validation feature file, and no
Validation checksum was found in reachable local Git history. The identity
of the current Validation file against the historical run remains unverified.

## CatBoost reproduction and restoration

On `dev` at `dacb2c1cf02ecfa1e8d24ec5dbe5e84756f9c1c4`, the Owner
verified that the local CatBoost archive matches the published release asset's
SHA-256, `416d632ea257c939347428ba47fcdeab2df1f00fde3ede0e742471093f86e0b2`.
The archive validator in WSL on Python 3.12.3 confirmed all six expected
files, 831 feature names, and the `0.10` threshold. The model and transformer
deserialized successfully. The check did not send a scoring request or verify
runtime restoration. The archive remains historical evidence for the
CatBoost methodology.

Retraining remains on hold. If a later run is approved, the
[historical CatBoost readiness evidence](catboost-readiness.md) describes the
831-feature contract and `0.10` threshold. The fresh training entry point
requires separate, approved chronological Train and Validation inputs with
matching column types and independently recorded checksums. It verifies each
checksum before decoding that split.
It fits preprocessing on Train, uses Validation for best-iteration
selection and reporting, and retains seed 42. It writes one canonical
CatBoost candidate with a source, input, split, environment, and output
checksum manifest. Held-out Test remains sealed and explicitly pending in
the evaluation report. Confirm the input identities, execution device, and
performance criteria before approving training.

After a fresh candidate is generated, the Owner verifies the bundle and
runs the [CatBoost-only rehearsal](../operations/local-development.md#rehearse-the-catboost-only-rollback).
Structural validation and the rehearsal remain separate from held-out Test
evaluation and release acceptance.

The canonical bundle writer assigns a distinct `catboost-...` model version.
The directory validator checks that the manifest, metadata, and report agree,
along with output checksums and feature order in the serialized model and
transformer. The Owner compares source and input identities with the approved
run record. The earlier 18 passing checks on
Python 3.12 in the working tree based on `7c270e7` predate the fresh-training
rewrite. They used purpose-built fixtures and stubs, with no project artifacts
or model training.

The Owner then reported `49 passed in 1.68s` for the rewritten creation and
validation test files in the WSL checkout, in the uncommitted
`fix/issue-99-catboost-fresh-training` working tree based on `71873f3`. These
checks used synthetic fixtures and stubs. They predate the fixes for the
independent review findings. Repeat them on the exact release candidate.
