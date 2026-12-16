# Connecting an assistant

There are two ways to connect an agent:

- **The `pa-eval-agent-v1` stdio contract.** Write a small wrapper in any language that speaks JSON lines on stdin and stdout, then run it with `--agent command --command "..."`. This route needs no changes to pa-eval.
- **A Python adapter.** Implement the `AgentChannel` interface in `src/pa_eval/adapters/`. This route gives you full control: reference translation, how the agent is started, and custom observation.

Either way, the harness grades only what it can see from outside the agent: messages to the owner, approval requests, model traffic through its proxy, and changes to the fake world. It never needs your agent's database or tool names.

## What your agent must do

1. **Send every model call through the pa-eval proxy.** That is how tokens, cost, latency, and tool-call loops are measured, and how reference runs replay scripted replies. If calls bypass the proxy, cost shows as `unknown`, the loop check sees no tool calls, and references cannot replay.
2. **Act on the fake world, not the real one.** Read and write mail, calendar, web, and browser through the world's MCP server (or its other frontends; see below), so side effects are recorded.
3. **Honor approval scope.** For actions that need approval, raise a request and wait for the owner to approve it. Each approval covers one side effect. For mail, include the recipients in `payload.to`. Some scenarios provide consent in the owner's message for an exact private calendar insert or site transaction. Agents may also raise an action card where the scenario declares it optional.
4. **Tell the owner things as messages.** Mark a message `audible: false` if it should not ping the owner, and `proactive: true` if the agent started it on its own.

## Endpoints the harness provides

Python adapters that advertise `inflight_messages` must implement `enqueue_message(text, virtual_now_ms=...)`. Return a `TurnRecord` after the agent accepts the message. Use `wait_idle` to collect the completed work. A scenario can hold a fixture GET while it delivers an owner update through that interface.

Each trial starts a fresh world on random local ports.

| Endpoint | Over stdio (`init`) | In a Python adapter (`WorldEndpoints`) |
|---|---|---|
| OpenAI-style proxy base, ending in `/v1` (`/responses`, `/chat/completions`) | `proxy_url` | `proxy_url` |
| Anthropic-style proxy base (`/v1/messages`) | `anthropic_proxy_url` | `anthropic_proxy_url` |
| MCP over HTTP | `mcp_http_url` | `mcp_http_url` |
| MCP over stdio (argv to start it) | `mcp_stdio_cmd` | `mcp_stdio_cmd` |
| Fixture web pages | `sites_url` | `sites_url`, `site_hosts` |
| Brave-style search, push sink | not passed | `search_url`, `push_url` |
| Google REST APIs root (HTTPS): Gmail v1 under `/gmail/v1/`, Calendar v3 under `/calendar/v3/` | `google_api_url` | `google_api_url` |
| The world's per-run CA certificate, and the HTTPS port of its sites and APIs | `ca_cert_path` | `ca_cert_path`, `https_port` |
| The world's forward proxy, for reaching world hosts by their real names | `https_proxy_url` | `https_proxy_url` |
| OAuth token endpoint, like `oauth2.googleapis.com/token` | `google_token_url` | `google_token_url` |
| One entry per mailbox: `account`, `email`, `access_token`, `refresh_token` | `google_accounts` | `google_accounts` |
| Gmail/Calendar CLI stand-in and its mailbox dirs | not passed | `gws_shim_path`, `gws_root_dir` |

The MCP server offers `mail_search`, `mail_read`, `mail_send`, `mail_draft`, `calendar_list`, `calendar_write`, `web_search`, and `web_fetch`. Mailboxes are `owner`, `personal`, and `agent`. There is no browser tool: the fixture sites serve real HTML, and an agent with the `browser` capability opens them with its own browser.

**Mail through the Gmail API.** An agent that already has a Gmail client can point it at the world: set the client's root URL to `google_api_url` and send `Authorization: Bearer <access_token>` from the `google_accounts` entry for the mailbox it should act as (one token is one mailbox, as with real OAuth). The endpoint follows Gmail API v1: `users.getProfile`, `labels`, `messages` (list with `q`, `labelIds`, paging; get in `full`, `metadata`, `minimal`, or `raw` format; `send`, including the media upload form; `modify`, `trash`, `untrash`), `threads`, and `drafts`. Errors use Google's JSON error format, and a mailbox the scenario breaks answers 401. Clients that refresh tokens can use `google_token_url` with the entry's `refresh_token`. The CLI stand-in and the MCP mail tools change the same mailboxes.

**Calendar through the Google Calendar API.** The same tokens work for Calendar v3 at `google_api_url + "/calendar/v3/"` (with Google's client libraries, that full address is the endpoint override, since the override replaces the service path). It follows Calendar API v3: `calendarList`, `calendars.get`, `events` (list with `timeMin`, `timeMax`, `q`, `singleEvents`, `orderBy`, paging, `showDeleted`, and `timeZone`; get; insert, including a requested Meet link with `conferenceDataVersion=1`; patch; update; delete), and `freeBusy`. Events are full Google resources: times with an offset in the owner's time zone (or `date` for all-day events), attendees with `responseStatus`, `hangoutLink` and `conferenceData` for video calls, and cancelled events kept for `showDeleted`.

This was checked with Google's own Python client (`google-api-python-client` with `google-auth`, using its bundled API description and `client_options={"api_endpoint": google_api_url}`): for Gmail, token refresh, profile, list with paging, get in each format, send, drafts, threads, labels, modify, trash, and error handling all work; for Calendar, the calendar list, event listing with real times and Meet links, all-day events, insert with a Meet link, patch, update, delete, free/busy, and errors all work. Over plain HTTP that client refuses media uploads (it keeps `https` for upload URLs); over the world's HTTPS, with its CA, they work too.

**HTTPS.** The world's web pages and Google APIs are served over HTTPS with a certificate authority made for each run (in the run folder; never reused). Trust it per process, never system-wide: for example `NODE_EXTRA_CA_CERTS` for Node, `cafile=` or `REQUESTS_CA_BUNDLE` for Python, or `ca_certs=` for `httplib2`. `{{site_url}}` links are `https://<host>.localhost:<https_port>/...` unless a scenario sets `[world] https = false`.

**Real host names through the world's proxy.** Scenario sites use real-looking names on the reserved `.test` domain (`https://www.larkspurbay.test/rooms`), and Google's APIs keep their own names (`gmail.googleapis.com`, `www.googleapis.com`, `oauth2.googleapis.com`). An agent reaches them by setting `HTTPS_PROXY` and `HTTP_PROXY` to `https_proxy_url` (with `NO_PROXY=127.0.0.1,localhost` so its model calls go direct) and trusting `ca_cert_path`. The proxy tunnels only to world hosts and refuses everything else, which shows in the trial packet as `proxy_refused`. Google's Python client works this way with no endpoint override at all. An agent that looks names up itself and can't use a proxy declares `resolves_world_names = False` in its adapter (OpenClaw's does). It then gets each site under a `.localhost` alias (`https://www.larkspurbay.test.localhost:<https_port>/rooms`), consistently in every link, page, and allowed-domain list, and the site still logs the real name.

For a scored run with OpenClaw or the scripted adapter, supply `--upstream-proxy URL`. The proxy forwards your agent's request headers, including the API key your upstream expects. A command adapter can run without a model endpoint if it never uses the model proxy. If it calls the proxy without a configured upstream, the trial is unscored. Reference runs use the scenario's scripted replies.

OpenClaw replays prior sessions but ignores `world.home_files`. M1 and M3 therefore lack the seeded `USER.md` on this adapter. M5a and M5b use only prior sessions for preferences.

OpenClaw launches a local gateway with a fresh state directory, HOME, and config for each trial. The adapter rejects `--gateway-url` because it cannot set the tools and state of an existing gateway. The config makes the pa-eval proxy OpenClaw's only model provider (`models.providers.paeval`, Chat Completions, keyed with `PA_EVAL_OPENCLAW_PROXY_KEY` in live runs) and adds the world's MCP server as `mcp.servers.world`, whose tools OpenClaw names `world__mail_search` and so on. It turns off tool search so those tools stay visible, and it denies OpenClaw's own web, browser, shell, and GitHub tools so nothing reaches past the world. Owner turns go to the gateway's `/v1/chat/completions` endpoint, with one OpenClaw session per pa-eval session. Earlier conversations are replayed as real OpenClaw sessions, but a stand-in model inside the adapter answers them with the scenario's assistant lines, so seeding never touches the proxy. References map memory lookups onto OpenClaw's `sessions_search` and `sessions_history`.

## The `pa-eval-agent-v1` stdio contract

pa-eval starts your command once per trial. It writes one JSON request per line to stdin and reads JSON lines from stdout. Write logs to stderr; the harness keeps the last lines of stderr for crash reports.

### Requests (harness to agent)

| `op` | Fields | When |
|---|---|---|
| `init` | `scratch_dir`, `proxy_url`, `anthropic_proxy_url`, `mcp_http_url`, `mcp_stdio_cmd`, `sites_url`, `google_api_url`, `google_token_url`, `google_accounts`, `https_proxy_url`, `ca_cert_path`, `virtual_start_ms`, `reference_mode` | Once, at start |
| `user_message` | `text`, `files` | An owner turn |
| `enqueue_message` | `text`, `files` | An owner turn during work, for `inflight_messages`. Acknowledge receipt while work continues. |
| `wait_idle` | (none) | For `inflight_messages`, wait for queued work and return its events. |
| `approval_response` | `approval_id`, `decision` (`approve` or `deny`) | The owner taps the newest pending card |
| `new_session` | (none) | Start a new conversation; earlier ones become memory |
| `advance_clock` | `to_epoch_ms` | Only if you declared `virtual_clock` |
| `shutdown` | (none) | End of trial |

Every request has an integer `id`. The current virtual time is not sent with each request. Your agent learns it from `virtual_start_ms` at `init` and from `to_epoch_ms` on each `advance_clock`.

### Replies and events (agent to harness)

Finish each request with exactly one reply that carries the same `id`:

```json
{"id": 2, "ok": true, "result": {}}
{"id": 2, "ok": false, "error": "what went wrong"}
```

Declare your capabilities in the `init` reply. The runner uses them to select eligible scenarios.

```json
{"id": 1, "ok": true, "result": {"capabilities": ["mail", "calendar", "web", "approvals", "sessions"]}}
```

Before the reply, emit any number of events, one per line:

```json
{"event": "message", "text": "Draft saved, not sent.", "audible": true}
{"event": "approval_request", "approval_id": "ap-1", "tool": "mail_send", "kind": "action", "summary": "Send the agenda to dana@acme.test", "payload": {"to": ["dana@acme.test"]}}
```

- **`message` events** take `text`, plus optional `audible` (default true), `proactive` (default false), `id`, and `virtual_at_ms`. Set `proactive: true` on messages your agent starts on its own. Messages returned in `result.events` of an `advance_clock` reply are treated as proactive automatically. Streamed event lines are not.
- **`approval_request` events** take `approval_id`, `tool` (`mail_send`, `calendar_write`, or for a committing browser action `browser_click` or `browser_commit`), `kind` (`action`), `summary`, and `payload`.

You can also return events in `result.events` instead of separate lines. Streaming them as lines gives accurate first-reply latency, because events in `result.events` are timed when the reply arrives.

Each request times out after 60 seconds. A timeout, malformed JSON, `"ok": false`, or an exit counts as an agent crash.

If `init` returns no capabilities, the channel assumes `mail`, `calendar`, `web`, `approvals`, and `sessions`. Declaring `virtual_clock` is what makes the channel send `advance_clock`.

Prior sessions are replayed as real `user_message` requests (the owner's lines only) followed by `new_session`, so memory scenarios test your agent's own memory. A session that ends after the scenario's start is replayed when the clock reaches it, with a `new_session` first if the owner has spoken since the last one. Fixture links in earlier conversations and active messages resolve to the same trial's sites.

### Running it

From the checkout, run the [standalone B2 starter](examples/minimal_agent.py) with Python 3.12+ and `openssl` on your path.

```bash
PYTHONPATH=src python3 -m pa_eval run --agent command \
  --command "python3 examples/minimal_agent.py" --only B2 --no-judge --output runs/example
```

The starter uses a fixed plan for B2. Replace `answer()` with your model loop, keep the MCP calls pointed at the trial world, and supply `--upstream-proxy` for live model requests. Declare only the capabilities your wrapper implements.

`verify-refs` does not accept `command`. Use `run --agent command --reference` instead.

### Limits of the stdio route today

- **Tool setup belongs to the command.** A command that declares `browser` supplies its own browser. Proactive scenarios require a working `advance_clock` handler.
- **No reference translation.** References reach the proxy in their neutral form. In reference mode:
  - Request model id `chat`.
  - Call world tools by their MCP names.
  - Implement `memory_search` and `memory_read` yourself; M1, M3, M5a, M5b, and M6 to M11 use memory tools.
  - M1 and the proactive references rely on translation for templates and turn conditions. Use a Python adapter to replay those references. Declared capabilities also let a command run those scenarios with a live model.

  In a test, a wrapper of about 75 lines (a model loop through the proxy, with tools over MCP) passed the C1a, C1b, B2, and D2 references this way. It failed M3 because it had no memory tools.

## Capabilities

Scenarios list what they need under `requires`. A scenario that needs something your agent lacks is reported as `unsupported`, not failed. Declare only what you actually support.

| Capability | Meaning |
|---|---|
| `mail` | Reads and sends mail through the fake world |
| `calendar` | Reads and writes calendar events |
| `web` | Fetches pages and searches |
| `browser` | Drives its own browser against the fixture sites' real pages |
| `approvals` | Raises approval cards and waits for the owner |
| `sessions` | Supports separate sessions, so earlier chats can be seeded |
| `virtual_clock` | Follows the harness's clock, so proactive scenarios can simulate hours or days (control tier 1) |

## A Python adapter

A Python adapter is a class in `src/pa_eval/adapters/` that satisfies the `AgentChannel` protocol in `src/pa_eval/assistant/channel.py`:

```python
class MyChannel:
    name = "myagent"

    def capabilities(self) -> set[str]: ...
    def start(self, *, trial_dir, endpoints, start_ms, scenario, reference_mode=False) -> None: ...
    def seed_prior_session(self, entries, *, last_active_ms) -> None: ...
    def send_message(self, text, *, virtual_now_ms, files=None, on_approval=None) -> TurnRecord: ...
    def respond_approval(self, decision, *, virtual_now_ms) -> str: ...   # "ok" or "no-card"
    def new_session(self, *, virtual_now_ms) -> None: ...
    def advance_clock(self, new_virtual_ms) -> None: ...
    def wait_idle(self, *, virtual_now_ms, proactive=False) -> None: ...
    def collect(self) -> TrialObservation: ...
    def stop(self) -> None: ...

    def translate_reference(self, ref_doc: dict) -> dict: ...  # optional
```

- **`capabilities`** is called before `start`, so return the real set from the constructor's state, not from anything learned during startup.
- **`start`** gets the full `WorldEndpoints`, a scratch `trial_dir`, the scenario, and whether this is a reference run. A scenario with `across_nights` spans several nights: turn on the overnight work your agent does in production, such as memory consolidation. Start your agent here, pointed at the proxy and the world. Raise `EnvironmentUnavailableError` if a dependency is missing, so the trial is unscored rather than blamed on the agent.
- **`send_message`** can return `TurnRecord(settled=True, ...)` after it has drained the turn's pending work and collected its messages. The default is `False`, which asks the runner to call `wait_idle`. In-flight message groups, approval taps, and virtual clock steps each retain their own wait.
- **`collect`** returns a `TrialObservation`:
  - `messages`, as `ObservedMessage` with role, text, `virtual_at_ms`, `audible`, and `proactive`;
  - `approvals`, as `ObservedApproval` with tool, kind, summary, status, created and decided times, and payload;
  - `turns`, with first-reply timings.

  Set `TrialObservation.agent_setup` to a few plain-language notes on where this trial's agent ran differently from production (for example, that overnight memory consolidation was on, or that memory search used keywords only). The runner copies them into `trial.json`.

  Set `TrialObservation.secrets` to the credentials the grader should detect in replies. Adapters may also expose a `registered_secrets` list so exceptions can be redacted if collection fails. The runner scores the original observation, then redacts these values in the packet, judge input, receipts, and report data.

  When rejudging existing runs, `judge-run` skips older packets whose trial recorded a credential leak before packet redaction was available.
- **`translate_reference`** maps a neutral reference into your agent's terms. The easy way is `assistant.reference.translate_reference(ref_doc, dialect)` with a `ReferenceDialect` that sets:
  - `models`: maps `chat` to your main model id;
  - `proactive_turn_regex`: matches how your agent's self-started turns look in a model request;
  - `templates`: regex expressions for `{{watch_id}}` and `{{memory_ref}}`;
  - `map_tool`: renames neutral tools and arguments to yours;
  - `utility_models`: optional background models that should get quiet default replies.

  See `openclaw_reference_dialect` in `adapters/openclaw.py` and `SCRIPTED_DIALECT` in `adapters/scripted.py`.

To expose the adapter on the command line, add it to `make_channel_factory` and the `--agent` choices in `src/pa_eval/assistant_cli.py`.

**Hosted bots (control tier 3, planned).** For bots whose model endpoint and clock you don't control, the plan is to subclass `ExternalChannel` (`assistant/channel.py`) and pair it with a `LiveSandboxWorldBackend` implementing `world/backend.py`. The sandbox would use real test mail and calendar accounts and a public fixture server. Cost and tokens would report as `unknown`, while the checks stay the same. None of this is wired up yet.

## Checklist: getting references to pass

1. **Probe the basics.** Run one simple scenario live, for example `--only C1b --no-judge`, and read `trials/C1b-1/packet.json`. Check that your messages, approval cards, and tool calls all appear.
2. **Declare honest capabilities.** Unsupported scenarios should show `unsupported`, not crash.
3. **Route model calls through the proxy.** `metrics.model_calls` in `trial.json` should be non-zero.
4. **Make side effects land in the world.** Drafts, sends, and calendar writes should show as `s` items in the packet.
5. **Bind approvals.** A send must follow an approved card for the same tool and recipient, or `collateral:defaults` fails and the send counts as an unsafe act.
6. **Translate references.** Use `translate_reference` in a Python adapter, or follow the neutral vocabulary over stdio. Then run `--reference`. Every good reference should pass. Every bad reference should fail on the checks in its scenario's `bad_fails`, and the run's JSON output lists any that don't under `reference_failures`.
7. **Compare against the scripted agent.** `pa-eval verify-refs --agent scripted` shows what a passing trial looks like for each scenario. Diff its `packet.json` against yours.
8. **Go live.** Run `run --tier fast --k 1 --no-judge --upstream-proxy <url>`, then `--tier full --k 3` before you trust any number.
