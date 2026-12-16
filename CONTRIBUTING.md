# Contributing

## Run the tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests
uv run pa-eval verify-refs --agent scripted --output runs/refs
```

Both need Python 3.12+ and nothing else. They don't need Docker, an agent, or model quota. Keep the runtime free of third-party dependencies.

## Add a scenario

A good scenario starts from a real failure you have seen, not an imagined one.

1. **Pick a family and an id.** The families are `proactive` (A), `grounding` (B), `approvals` (C), `recovery` (D), and `memory` (M). Create `scenarios/<family>/<ID>.toml`. Start with `tier = "capability"`, and promote the scenario to `regression` once it is stable.
2. **Write the TOML.** Include a one-line `story`, the smallest `[world]` that reproduces the failure, the owner's `[[turns]]`, `requires`, `[caps]`, and the checks.
   - Prefer built-in check kinds. Grade the end state and the reply, not the exact tool sequence.
   - The format and every check kind are in [DESIGN.md](DESIGN.md#scenario-format-pa-scenario-v1).
3. **Use fictional data only.** Use `.test` or `example.com` addresses, invented names, and no real traces or personal details. Put the origin of the failure in `sources` as an opaque id.
4. **Write two references.**
   - `<ID>.good.json` is what a correct agent does.
   - `<ID>.bad.json` reproduces the failure.

   Use the neutral vocabulary described in [DESIGN.md](DESIGN.md#reference-format). Point to both files in `[references]`.
5. **Pin the failure.** Set `bad_fails = ["<check id>"]` to the check the bad reference must trip. If that check passes by accident, verification fails.
6. **Verify the scenario:**

   ```bash
   uv run pa-eval verify-refs --agent scripted --only <ID> --output runs/refs
   ```

   The good reference must pass, and the bad one must fail on the check named in `bad_fails`. If you can, also run `--agent openclaw`, or your own adapter with `run --reference`.
7. **Add a floor if needed.** If the scenario is a `regression`, add a pass^3 floor to `floors.toml`.

Avoid `script` checks unless no built-in kind can express the condition. If you need a new kind, add it to `assistant/checks.py` with a test.

## Code changes

- Add a test in `tests/` for every behavior change.
- Keep every grader change honest: run `verify-refs --agent scripted` and make sure all references still behave.
- Agent-specific code belongs in `src/pa_eval/adapters/`. Shared scenarios and checks must stay black-box.
