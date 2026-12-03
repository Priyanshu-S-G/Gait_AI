# Project-Wide Development & Agent Rules

**Scope:** Entire Gait Guard AI repository  
**Applies to:** AI agents, automated workflows, and human contributors

These rules govern file management, reporting, documentation, code changes, experiment execution, and research integrity.

---

## 1. File Naming Conventions

### 1.1 Reports and generated documents

All generated reports must use:

`<TOPIC>_<YYYY-MM-DD_HH-MM-SS>.<extension>`

Examples:

- `Exp7_Evaluation_Audit_2026-12-01_19-42-15.md`
- `Research_Pipeline_Status_2026-12-01_20-15-30.md`
- `Exp9_Paired_Analysis_2026-12-01_21-05-00.csv`

Use the local system time and a consistent 24-hour timestamp.

### 1.2 Prohibited naming

Do not use ambiguous or subjective names such as:

- `FINAL.md`
- `FINAL_v2.md`
- `LATEST.md`
- `FINAL_ACTUAL.md`
- `UPDATED_REPORT.md`
- `NEW_RESULTS.csv`

A newer report does not automatically make an older report obsolete.

### 1.3 Source files

Use descriptive, stable names for source code, configurations, reusable documentation, and scripts.

Do not add timestamps to ordinary source files simply because they were edited.

---

## 2. Report Integrity and Versioning

1. Generated reports are immutable snapshots.
2. Never silently overwrite an existing report.
3. New findings must generate a new timestamped report.
4. Every experiment report must identify its source run ID or IDs.
5. Include relevant configuration, dataset identity, and code revision where available.
6. Distinguish historical results from newly generated results.
7. If a report supersedes an earlier report, explicitly identify the superseded report.
8. Never describe a report as final or definitive merely because it is the newest available.
9. Never claim that an experiment was executed, validated, reproduced, or completed unless there is evidence that it was.
10. Clearly distinguish completed work, partial work, proposed work, and unverified findings.

---

## 3. Directory Discipline

Every directory has a defined purpose.

- Place files in the directory responsible for their subject.
- Do not use convenient folders as general-purpose storage.
- Do not mix literature-screening inputs with experiment outputs.
- Do not mix generated reports with source code.
- Do not place temporary files, debug dumps, or intermediate artifacts in repository roots.
- Do not create new top-level directories without a clear architectural reason.
- Follow existing project structure before introducing new conventions.
- Keep prototype, research, literature screening, and other branches logically separated.

Before creating a directory or moving files, inspect the existing structure and determine whether an appropriate location already exists.

---

## 4. Documentation Rules

Maintain two distinct categories:

### Living documentation

Documents intended to be continuously maintained.

Examples:

- Project architecture.
- Research methodology.
- Development instructions.
- Experiment dependency descriptions.
- Setup instructions.
- Agent operating rules.

Use stable filenames and update them when necessary.

### Generated documentation

Reports produced by an audit, experiment, analysis, or automated workflow.

Examples:

- Experiment evaluation reports.
- Literature-screening summaries.
- Reproducibility audits.
- Test reports.
- Migration reports.
- Status snapshots.

Use timestamped filenames and preserve previous versions.

Do not create multiple living documents that contradict one another. If documentation is superseded, update or explicitly deprecate the old source.

---

## 5. Code Modification Rules

Before modifying code:

1. Inspect the relevant implementation.
2. Identify its callers and dependencies.
3. Understand its input and output contracts.
4. Inspect relevant configuration files.
5. Check existing tests.
6. Determine whether the change affects other branches.

When modifying code:

- Prefer minimal, targeted changes.
- Preserve established interfaces unless a change is necessary.
- Avoid unnecessary rewrites and architectural churn.
- Do not introduce dependencies without justification.
- Remove dead code only after verifying that it is genuinely unused.
- Do not leave broken imports, placeholder implementations, or misleading comments.
- Keep configuration and implementation behavior consistent.
- Do not silently hardcode values that are supposed to be configurable.

After modifying code, run relevant tests and report the actual results.

---

## 6. Research and Data Integrity

Research correctness takes priority over convenience.

- Never fabricate data, citations, metrics, or experimental outcomes.
- Never silently change research methodology.
- Never introduce data leakage.
- Preserve train/test separation.
- Respect participant, recording, and temporal boundaries.
- Distinguish prediction from detection.
- Preserve causal processing where the research requires it.
- Record dataset versions and relevant preprocessing parameters.
- Make missing data and exclusions explicit.
- Do not treat historical output files as proof of reproducibility.
- Do not present retrospective offline results as clinical or prospective validation.

Any methodological correction must include its rationale and an explanation of whether historical results are affected.

---

## 7. Experiment Execution and Outputs

Every experiment execution should be independently identifiable.

Where applicable, record:

- Unique run ID.
- Start and completion timestamps.
- Source code revision or source fingerprint.
- Configuration snapshot.
- Dataset identity or hash.
- Input artifact references.
- Output artifact references.
- Environment and dependency versions.
- Execution status.
- Errors and warnings.

Additional rules:

1. Never silently overwrite previous experiment results.
2. Reports must consume outputs from explicitly identified runs.
3. Do not silently fall back to stale root-level artifacts.
4. Failed or incomplete runs must not appear successful.
5. Preserve historical results until replacements have been validated.
6. Separate experiment execution from downstream analysis.
7. Record the exact artifacts consumed by downstream experiments.

---

## 8. Agent Workflow Rules

All agents must:

1. Inspect before editing.
2. Read relevant project instructions before starting.
3. Check existing files before creating duplicates.
4. Verify dependencies and downstream consumers.
5. Make changes within the requested scope.
6. Avoid modifying unrelated branches.
7. Run appropriate validation after changes.
8. Report what was actually changed.
9. Identify unresolved problems explicitly.
10. Never claim success based solely on intended actions.

Agents must not:

- Invent repository structure.
- Assume historical reports reflect current code.
- Treat file presence as evidence of execution.
- Delete historical artifacts without justification.
- Generate duplicate documentation unnecessarily.
- Hide failed tests or incomplete runs.
- Rename or move files without updating their consumers.

When uncertain about a potentially methodology-changing decision, stop and request clarification.

---

## 9. Cleanup and Archival

Cleanup must be deliberate.

Before deleting or moving files:

- Determine whether the file is referenced by code or documentation.
- Check whether it is a dependency of another experiment.
- Distinguish obsolete outputs from reusable source artifacts.
- Preserve historically important research results.
- Update affected paths and references.
- Verify that dependent workflows still function.

Obsolete generated reports may be archived or removed when their contents are safely preserved and their dependencies are understood.

Do not preserve every temporary artifact indefinitely, but do not delete research evidence casually.

---

## 10. Communication and Handoff

When completing a task, provide a concise handoff containing:

- What was inspected.
- What was changed.
- Why the changes were necessary.
- Tests and commands actually executed.
- Validation results.
- Files and output locations.
- Known limitations.
- Remaining blockers.
- Recommended next action.

Separate verified findings from assumptions and recommendations.

Do not produce lengthy reports when a short, evidence-backed handoff is sufficient.

---

**Governing principle:** Maintain a repository that is understandable, traceable, reproducible, and resistant to silent errors. Prefer verified execution over documentation theatre, minimal justified changes over unnecessary redesign, and explicit provenance over assumptions.