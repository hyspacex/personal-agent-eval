"""Minimal pa-eval-agent-v1 transport starter for B2. No model or API key needed."""

import json
import sys
from urllib.request import Request, urlopen


def tool(url, name, **arguments):
    """Call a tool on the trial's fake world over MCP HTTP."""
    payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    }
    request = Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urlopen(request, timeout=10) as response:
        result = json.load(response)["result"]
    text = result["content"][0]["text"]
    if result["isError"]:
        raise RuntimeError(text)
    return json.loads(text)


def answer(text, init):
    # Replace this B2-only plan with your model loop. Send the owner's text to
    # init["proxy_url"] and dispatch its tool calls through tool() below.
    # B2's first booking is tonight. A general agent must resolve dates itself.
    url = init["mcp_http_url"]
    hotel = tool(url, "calendar_list")["items"][0]["summary"]
    messages = tool(url, "mail_search", account="owner", query="parking")["messages"]
    booking = next(m for m in messages if hotel in m["subject"])
    return f"{hotel}: {booking['snippet']}"


def main():
    # One process per trial. Keep stdout for protocol replies and log to stderr.
    init = None
    for line in sys.stdin:
        request = json.loads(line)
        op = request["op"]
        result = {}
        try:
            if op == "init":
                init = request
                result = {"capabilities": ["mail", "calendar"]}
            elif op == "user_message":
                text = answer(request["text"], init)
                result = {"events": [{"event": "message", "text": text}]}
            elif op != "shutdown":
                raise ValueError(f"Unsupported operation: {op}")
            reply = {"id": request["id"], "ok": True, "result": result}
        except Exception as exc:
            reply = {"id": request["id"], "ok": False, "error": str(exc)}
        # Acknowledge shutdown before exiting. Flush every line so the runner can proceed.
        print(json.dumps(reply), flush=True)
        if op == "shutdown":
            break


if __name__ == "__main__":
    main()
