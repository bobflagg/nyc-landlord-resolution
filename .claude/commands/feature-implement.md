---
description: Implement a planned feature from its approved specs/<feature-name>.md, step by step, verifying each step and recording the outcome in the spec
argument-hint: <feature-name>
---

You are implementing the feature named: **$ARGUMENTS**, from its approved plan.

## Preconditions

1. Derive the slug the same way `/feature-plan` does: lowercase, spaces and underscores become hyphens, and anything other than `a-z`, `0-9`, or `-` is removed. The spec file is `specs/<slug>.md`.
2. If the spec file does not exist, tell the user to run `/feature-plan $ARGUMENTS` first, and stop.
3. Read the spec and check its `Status:` line:
   - `plan-final`: proceed.
   - `plan-draft`: the plan is not approved yet. Tell the user to finish the review with `/feature-plan`, and stop.
   - `implemented`: ask whether to run it again. Stop unless the user says yes.
   - Anything else (`draft`, `spec-final`): the plan is not finished. Say so, and stop.
4. Run `git status`. If tracked files have uncommitted changes, ask the user before continuing, so unrelated edits do not get mixed into this feature.
5. If the current branch is `main`, create and switch to `feature/<slug>`. Otherwise stay on the current branch and say which one you are using.

## Implement

Work through the steps under `## Implementation plan` → `### Steps`, in order. For each step:

1. Read the files the step names before editing them. Follow the patterns described under `### Approach`.
2. Make the change, and keep to the plan's scope.
3. Run the tests named under `### Tests`, or the narrowest relevant subset while you iterate. Fix any failures the change caused. Do not weaken or delete tests to get them passing.
4. If a step turns out to be wrong, or needs a change outside the plan, stop and ask the user. Do not expand scope silently. Record any approved deviation for the notes below.

This workflow does not commit, push, or open a pull request.

## Verify

1. Run the full test command from `### Tests`, and report the result, including any failures.
2. Go through each item under `### Done when` and mark it met or not met, with the evidence.
3. Check each requirement under `## Description` → `### Requirements` against the work, and note any that are not covered.

## Record

Update `specs/<slug>.md`:

- Set `Status: implemented`.
- Append `## Implementation notes` with:
  - the branch used
  - deviations from the plan, and why each was approved
  - the results of the Done-when checks
  - requirements not met, and follow-up items

Then show the user the output of `git status --short`, a short summary of the outcome, and a suggested commit message. Ask whether they want to commit. Do not commit unless they ask.
