# v0.5.0 rollback baseline evidence

[Issue #99](https://github.com/chathuranga-sudusinghe/vora-fraud-detection-system/issues/99) establishes a rollback baseline using the `v0.4.0` methodology. The historical tag points to `2b752dd4294f116f66b4cc845d1c0c6f599a1760`. Candidate verification is in progress. No retraining result, restoration, or release acceptance has been recorded.

## LightGBM feature contract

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

Use the [historical CatBoost readiness evidence](catboost-readiness.md) as the methodology reference for the 831 ordered features and `0.10` threshold. The current entry point uses chronological 70/15/15 Train, Validation, and Test splits and a seed of 42. Confirm the input and split identities, execution device, and performance tolerances before the Owner runs training. Record the exact source revision, input references, split boundaries, dependency environment, distinct bundle identity, and output checksums. Validate the new bundle and rehearse restoration with the corresponding serving image before proposing it as the rollback baseline.

The canonical bundle writer assigns a distinct `catboost-...` model version. The directory validator checks the feature order in the serialized model and transformer against the feature list. The creation and validation test files passed 18 checks on Python 3.12 in the working tree based on `7c270e7`. They used purpose-built fixtures and stubs. They did not load project artifacts or train a project model.
