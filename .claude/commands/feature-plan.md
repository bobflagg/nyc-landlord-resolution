---
description: Plan a new feature in three gated phases (preliminary description, spec discussion, implementation plan), saved to specs/<feature-name>.md
argument-hint: <feature-name>
---

You are running the feature-planning workflow for the feature named: **$ARGUMENTS**

If no feature name was given, ask the user for one and stop.

The workflow has three phases with a pause for the user between each. Do not start the next phase until the user has replied at the current gate. Ask questions in plain text.

## Setup

1. Derive a slug from the feature name: lowercase, spaces and underscores become hyphens, and anything other than `a-z`, `0-9`, or `-` is removed. The spec file is `specs/<slug>.md`. Create `specs/` if it does not exist.
2. If `specs/<slug>.md` already exists, read it and check its `Status:` line. Ask the user whether to resume from that phase, revise the existing file, or start over. Do not overwrite it without an answer.
3. Read `CLAUDE.md` and `README.md` if they exist, to pick up project conventions and quality constraints.

## Phase 1: Preliminary description

Ask the user to describe the feature in a few sentences: the problem it solves, who it is for, and any must-haves they already know. Tell them rough notes are fine. Then stop and wait for their reply.

When they reply, create `specs/<slug>.md` from the template below with `Status: draft`. Record their description verbatim under `## Preliminary description`.

## Phase 2: Discuss and finalize the spec

1. Read the preliminary description. Explore the codebase only as far as needed to ask informed questions, such as the modules the feature would touch.
2. Ask up to six numbered clarifying questions. Cover the goal and success criteria, scope and non-goals, inputs and outputs and data sources, interaction with existing pipeline stages, correctness or quality constraints from the project docs, and expected tests or evaluation. Skip anything the description already answers.
3. Wait for answers. Then draft the finalized description under `## Description`, with these subsections:
   - **Summary**: two or three sentences.
   - **Goals**
   - **Non-goals**
   - **Requirements**: numbered and testable. Carry over any project quality constraints stated in the docs.
   - **Open questions**: anything still unresolved, or "None".
4. Show the draft and ask the user to confirm it or amend it. Keep iterating until the user explicitly approves, for example "finalize", "approved", or "looks good".
5. Write the approved description into the spec file and set `Status: spec-final`.

## Phase 3: Implementation plan

1. Explore the code the feature touches. Find existing patterns to reuse and the modules and tests that will change. Use Grep and Read directly, or the Explore or Plan agent for a broad sweep.
2. Write the plan under `## Implementation plan` in the spec file:
   - **Approach**: the chosen design, why it fits the codebase, and the alternatives you rejected.
   - **Files**: a table of path, create or modify, and purpose.
   - **Steps**: ordered, each small enough to verify on its own.
   - **Tests**: what to add or update, and the command to run them. Check `pyproject.toml` for the test setup. The project uses uv and pytest.
   - **Risks and open questions**
   - **Done when**: acceptance checks that map back to the requirements.
3. Set `Status: plan-draft`. Tell the user the file path and give a short summary of the approach. Do not paste the whole plan into chat. Ask the user to review it.
4. When they approve, set `Status: plan-final`.

This workflow produces the plan only. Do not implement the feature.

## Spec file template

```markdown
# <Feature title>

Status: draft
Feature name: <feature name as given>

## Preliminary description

<verbatim from the user>

## Description

### Summary
### Goals
### Non-goals
### Requirements
### Open questions

## Implementation plan

### Approach
### Files
### Steps
### Tests
### Risks and open questions
### Done when
```
