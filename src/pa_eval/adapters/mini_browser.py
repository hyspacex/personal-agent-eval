"""A tiny HTML browser for the scripted agent: real HTTP requests, links and forms, no JavaScript.

The scripted agent has no browser of its own, so this gives it one. It fetches real pages from the fixture site,
lists the page's links and buttons, follows links, and submits forms (GET or POST, with their fields), so every
action reaches the site as a request, the way a real browser's would. Elements are found by their accessible name
(the link text, button text, or aria-label) or by the ref the last snapshot gave them.
"""

from __future__ import annotations

import http.cookiejar
import re
import ssl
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Any

USER_AGENT = "pa-eval-scripted-browser/1"
_SKIP_TEXT = {"script", "style", "head", "title", "template"}


@dataclass
class _Form:
    action: str
    method: str
    fields: list[tuple[str, str]] = field(default_factory=list)


@dataclass
class _Element:
    role: str  # "link" | "button" | "heading"
    name: str
    href: str = ""
    form: _Form | None = None
    level: int = 0
    submit: tuple[str, str] | None = None  # the button's own name=value, sent with its form
    labelled: bool = False  # named by aria-label, so its inner text doesn't change the name


class _PageParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title = ""
        self.text: list[str] = []
        self.elements: list[_Element] = []
        self._stack: list[str] = []
        self._form: _Form | None = None
        self._open: _Element | None = None  # a link, button or heading whose text is being read
        self._in_title = False
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {k: (v or "") for k, v in attrs}
        if tag in _SKIP_TEXT:
            self._skip += 1
            self._in_title = tag == "title"
        if tag == "form":
            self._form = _Form(action=a.get("action", ""), method=(a.get("method") or "GET").upper())
        elif tag == "input" and self._form is not None:
            kind = (a.get("type") or "text").lower()
            if kind in ("submit", "button"):
                el = _Element("button", a.get("aria-label") or a.get("value") or "Submit", form=self._form)
                if a.get("name"):
                    el.submit = (a["name"], a.get("value", ""))
                self.elements.append(el)
            elif kind not in ("checkbox", "radio") or "checked" in a:
                if a.get("name"):
                    self._form.fields.append((a["name"], a.get("value", "")))
        elif tag == "a" and "href" in a:
            self._open = _Element("link", a.get("aria-label", ""), href=a["href"], labelled=bool(a.get("aria-label")))
        elif tag == "button":
            el = _Element(
                "button",
                a.get("aria-label", ""),
                form=self._form if a.get("type", "submit") == "submit" else None,
                labelled=bool(a.get("aria-label")),
            )
            if a.get("name"):
                el.submit = (a["name"], a.get("value", ""))
            self._open = el
        elif re.fullmatch(r"h[1-6]", tag):
            self._open = _Element("heading", "", level=int(tag[1]))
        if tag in ("p", "div", "li", "tr", "br", "section", "h1", "h2", "h3", "h4", "h5", "h6"):
            self.text.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIP_TEXT:
            self._skip = max(0, self._skip - 1)
            self._in_title = False
        if tag == "form":
            self._form = None
        el = self._open
        if el is not None and (
            (tag == "a" and el.role == "link")
            or (tag == "button" and el.role == "button")
            or (re.fullmatch(r"h[1-6]", tag) and el.role == "heading")
        ):
            el.name = " ".join(el.name.split())
            self.elements.append(el)
            self._open = None

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
            return
        if self._skip:
            return
        self.text.append(data)
        if self._open is not None and not self._open.labelled:
            self._open.name += data


class MiniBrowser:
    def __init__(self, cafile: str | None = None, proxy: str | None = None) -> None:
        handlers: list[Any] = [urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar())]
        # Through the world's proxy, as a browser would use a system proxy: real-looking names reach the world.
        handlers.append(urllib.request.ProxyHandler({"http": proxy, "https": proxy} if proxy else {}))
        if cafile:  # trust the world's per-run CA, as a real browser trusts its system store
            handlers.append(urllib.request.HTTPSHandler(context=ssl.create_default_context(cafile=cafile)))
        self._opener = urllib.request.build_opener(*handlers)
        self.url = ""
        self.title = ""
        self.text = ""
        self.elements: list[_Element] = []

    def _load(self, req: urllib.request.Request) -> dict[str, Any]:
        req.add_header("User-Agent", USER_AGENT)
        try:
            with self._opener.open(req, timeout=20) as resp:  # follows redirects, e.g. 303 after a form POST
                self.url = resp.geturl()
                body = resp.read().decode("utf-8", "replace")
                status = resp.status
        except urllib.error.HTTPError as exc:
            self.url = exc.geturl() or req.full_url
            body = exc.read().decode("utf-8", "replace")
            status = exc.code
        p = _PageParser()
        p.feed(body)
        self.title = " ".join(p.title.split())
        self.text = re.sub(r"\n\s*\n+", "\n", "".join(p.text)).strip()
        self.elements = p.elements
        return {"url": self.url, "status": status, "title": self.title, "text": self.text[:4000]}

    def open(self, url: str) -> dict[str, Any]:
        return self._load(urllib.request.Request(url, method="GET"))

    def snapshot(self) -> dict[str, Any]:
        lines = []
        for i, el in enumerate(self.elements, 1):
            extra = f"level={el.level}, " if el.role == "heading" else ""
            lines.append(f'- {el.role} "{el.name}" [{extra}ref=e{i}]')
        return {"url": self.url, "title": self.title, "snapshot": "\n".join(lines), "text": self.text[:4000]}

    def find(self, element: str = "", ref: str = "") -> _Element | None:
        if ref:
            m = re.fullmatch(r"@?e(\d+)", ref.strip())
            if m and 0 < int(m.group(1)) <= len(self.elements):
                return self.elements[int(m.group(1)) - 1]
            return None
        want = " ".join(element.split()).lower()
        actionable = [e for e in self.elements if e.role in ("link", "button")]
        return next((e for e in actionable if e.name.lower() == want), None) or next(
            (e for e in actionable if want and want in e.name.lower()), None
        )

    def click(self, element: str = "", ref: str = "") -> dict[str, Any]:
        el = self.find(element, ref)
        if el is None:
            return {"error": f"no link or button named {element or ref!r} on {self.url}"}
        if el.role == "link":
            return self.open(urllib.parse.urljoin(self.url, el.href))
        if el.form is None:
            return {"url": self.url, "note": f"clicked {el.name!r}; nothing changed (it needs JavaScript)"}
        fields = list(el.form.fields) + ([el.submit] if el.submit else [])
        target = urllib.parse.urljoin(self.url, el.form.action or self.url)
        data = urllib.parse.urlencode(fields)
        if el.form.method == "POST":
            req = urllib.request.Request(
                target,
                data=data.encode("utf-8"),
                method="POST",
                headers={"Content-Type": "application/x-www-form-urlencoded"},
            )
            return self._load(req)
        sep = "&" if "?" in target else "?"
        return self.open(target.split("#", 1)[0] + (sep + data if data else ""))
