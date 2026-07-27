---
name: nlvs-agent-context
description: >-
  Maintains AGENT_CONTEXT.md and session logs as the single source of truth for
  NLVS thesis project state. Use after completing quantization, deploy, benchmark,
  or any multi-step pipeline; when the user asks to update project status; or at
  end of significant agent sessions.
---

# NLVS Agent Context Sync

## When to update

Update **after** any of:
- Pipeline step completes or fails (vision_deploy, compile, awq_bert)
- New artifacts copied to `thesis-project/`
- Board benchmark or smoke test run
- Blocker discovered or resolved
- End of a session where work was done

**Do not** update on read-only Q&A unless user asks.

## Files to maintain

| File | Purpose |
|------|---------|
| `AGENT_CONTEXT.md` | Living status, gates, next tasks |
| `logs/sessions/YYYYMMDDTHHMMSSZ_<topic>.md` | Per-session audit trail |

## AGENT_CONTEXT.md update rules

1. Bump **Last updated:** line with date + one-line summary
2. Update §3 artifact table (sizes, ✅/❌, paths)
3. Update §6 measured performance only with **real** benchmark numbers
4. Update §7 checklist — mark `[x]` / `[ ]` accurately
5. Replace §12 **Next agent task** with 3–5 prioritized items (no stale tasks)
6. Append row to §10 Session log table

**Keep concise** — tables over prose. Remove completed items from §12 after 2 sessions if done.

## Session log template

Create `logs/sessions/<timestamp>_<topic>.md`:

```markdown
# Session: <topic>
**Date:** YYYY-MM-DD
**Agent action:** ...

## Before
- ...

## After
- ...

## Commands run
\`\`\`bash
...
\`\`\`

## Blockers / follow-ups
- [ ] ...
```

## Status verification commands

Run before writing status (don't guess):

```bash
# BLIP pipeline
cat /home/tienc/clip_rn50_diag/blip1_itm/results/pipeline_status.json
ls /home/tienc/clip_rn50_diag/blip1_itm/results/checkpoints/*.done 2>/dev/null

# Key artifacts
ls -la /home/tienc/thesis-project/quantized/blip1/compiled/ 2>/dev/null
ls -la /home/tienc/thesis-project/exported_models/blip1_bert_awq_int4/

# RN50 metrics
cat /home/tienc/clip_rn50_diag/cursor/results/metrics.json 2>/dev/null | head -20
```

## Anti-patterns

- ❌ Copying old §3 text without re-verifying files exist
- ❌ Marking deploy "done" when only `*_int.xmodel` exists (need **compiled** xmodel)
- ❌ Stating cosine/ RAM numbers without log source path
