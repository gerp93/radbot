# This branch does not belong in KVG_Standards

If you are reading this in the `gerp93/KVG_Standards` repository, it is a
**temporary holding branch**, not a contribution to the standards.

`KVG_Standards/CLAUDE.md` states that the repo has no application code. That
is still correct. This branch exists only because the work below was built in
an ephemeral container that was about to be reclaimed, and this was the only
repository the session had push access to.

## What this is

`radbot` — the desktop-first control stack for the RAD 1.0 robot retrofit.
See `README.md`. It has its own unrelated git history: this branch shares no
commits with `main` and **must not be merged into it**.

## What to do with it

Move it to its own repository and delete this branch:

```bash
git clone https://github.com/gerp93/KVG_Standards radbot
cd radbot
git checkout claude/toycom-rad-ai-retrofit-vg8a4t
git remote set-url origin https://github.com/gerp93/radbot
git branch -M main
git push -u origin main

# then, from a clone of KVG_Standards:
git push origin --delete claude/toycom-rad-ai-retrofit-vg8a4t
```

Delete this file once the code is in its own repository.

## If the robot project ever needs a standard

Some of this may eventually earn a place in KVG_Standards proper — a release
pipeline for Python-on-Pi projects, for instance. That follows the process in
`CLAUDE.md`: design the standard, get it approved, add it here as a reusable
workflow, then wire it into the app repo. Not by leaving the app code parked
in this repository.
