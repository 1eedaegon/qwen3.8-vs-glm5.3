# Local OpenCode launcher plan

## PRD
Use the installed Qwen and GLM models from shell scripts, with no repeated manual
configuration. Keep one foreground model server and stop it with Ctrl+C.

## Architecture
Reuse Round6 `harness/serve.py` and its Round5 lifecycle, fixed images, memory
guards, port lock, managed-container check, and shutdown restoration. No new
inference backend, package dependency, background daemon, or download manager.

## System design
`local-model.sh qwen|glm` selects the existing profile and pinned interpreter.
`opencode-local.sh qwen|glm [OpenCode arguments]` selects the main and small model
for this invocation while preserving the caller's working directory. Both models
are registered in the user's global OpenCode provider configuration.

## Technical notes
Validate model names before resolving paths. Execute argument arrays without a
shell and replace the launcher process so signals reach the existing lifecycle.
Preserve inline OpenCode settings, overriding only model selection. Logs use a
fresh directory. Existing user configuration is backed up before registration.
Model changes require stopping the old server and waiting for cleanup first.

Research: GitHub repository/code searches found no closer fit than the repository's
existing service. OpenCode's official config/provider docs confirm config merging
and the OpenAI-compatible SDK. Use Python's existing standard-library process,
JSON, and tempfile facilities; no new utility package is needed.

## Task list
1. Add failing launcher tests, including dispatch, invalid input and client config.
2. Add thin POSIX shell entry points and the launcher module.
3. Register providers, retaining a backup of the user's original configuration.
4. Run tests, coverage, shell checks, inline security/code review and real smoke.
5. Document exact start, connect, switch and stop commands.

Completed: 63 relevant tests passed (new module coverage 97.44%), ShellCheck
passed, and inline code/security review found no blocking issues. Both real
servers completed an OpenCode read-tool request and graceful cleanup. The port
lock rejected concurrent startup. See LOCAL-OPENCODE.md for evidence and usage.

## Follow-up: oversized default skill catalog
The real default OpenCode request includes 465 skill descriptions: 234,539 system
characters versus 26,092 with skill access denied. The earlier read-only smoke
also denied skills, so it did not cover normal defaults. Keep the tested 16K
server context; default the local client to `permission.skill=deny`, preserving
explicit inline skill selection and every other permission. Enable auto
compaction/pruning unless explicitly overridden. Do not claim an explicit reserve:
this pinned OpenCode only uses `compaction.reserved` when `limit.input` is set.
Test default and explicit permissions, then capture normal client requests and
verify generation using the user's already-running server without restarting it.

Completed: captured normal/default requests, preserved read/edit/bash and other
ordinary tools, and reduced template tokens from 63,575 to 11,133. The user's
server had stopped during diagnosis, so an owned temporary server was used for
verification: real OpenCode input 11,140 tokens returned THOR_CONTEXT_OK. Tests:
24 passed, statement/branch coverage 97.85%, ShellCheck passed. No server context
increase, model change, global skill deletion, or user-session modification.
