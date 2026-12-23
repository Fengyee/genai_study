# Maintainer instructions

Read docs/content-guide.md first: it is the primary standard for all teaching content (reader, goal, chapter template, writing style) and overrides other guidance on writing and structure. Then read docs/notation.md, docs/curriculum.md (the book blueprint) and records/book-status.md (current state and next steps). Read README.md and docs/learning-path.md when a change affects navigation. records/PROGRESS.md and records/BACKLOG.md are history from the first course version: search them when you need a past result. Preserve user edits. Work in the existing checkout on `main`; create no worktree unless asked.

Work in reviewable rounds: identify one reader problem, collect primary evidence, implement, validate, update records, commit directly on main and push. Never force push. Do not represent an unmerged workflow as deployed or a planned chapter as complete.

Use Chinese explanations with English technical names at first occurrence. State capabilities, results and applicability directly. Avoid repetitive defensive contrasts such as "X, not Y"; express necessary assumptions and limitations as specific facts, and keep mathematical counterexamples when they serve the lesson. Follow the chapter template in docs/content-guide.md. Distinguish measured results, mathematical claims, and hypotheses. Use docs/notation.md conventions; changes to shared notation require cross-chapter review.

Keep examples cheap and CPU runnable. For algorithm changes use analytic properties, independent derivations and meaningful numerical tests. Run `bash scripts/quality.sh` for shared code/dependency/convention changes. For documentation changes run `.venv/bin/python scripts/check_docs.py` plus relevant algorithm tests. Do not weaken assertions to clear checks. Record the exact command, outcome and limits; no fake benchmark numbers.

Do not execute paid model API calls, introduce secrets into files, or claim production image/video capability from toy distributions. Report credentials by presence only. Dependencies must retain TLS, hashes and artifact verification.

Continue highest-priority independent backlog work when an external operation is blocked. Save unfinished work and concrete recovery steps in records/book-status.md. Automated writers must acquire the workspace lock documented in docs/automation.md. Scheduling, pushing a branch, creating a PR, and publishing an environment are separate states to report honestly.
