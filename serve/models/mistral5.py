"""The Mistral 5 dialect (Krater): the model's Jinja chat template, `[THINK]...[/THINK]` reasoning and
`[TOOL_CALLS]NAME[ARGS]{json}` calls.

The template adds no generation prompt: after `[/INST]` or a tool result the model opens its own thinking. A reply is
optional reasoning, the answer, then the calls, each with its own `[TOOL_CALLS]`; `</s>` ends it. The template knows the
efforts low, high and max and has no switch for no thinking: that is `low` and an empty `[THINK][/THINK]` the prompt ends
with. With `[THINK]` only banned the model writes its thoughts behind a `[TOOL_CALLS]` instead.
"""
from __future__ import annotations

import json
from pathlib import Path

from serve import frontend
from serve.frontend import Event, ToolCall
from serve.models import Dialect

BOS, EOS = "<s>", "</s>"
THINK, THINK_END, CALLS, ARGS = "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]"
MARKED = (THINK, THINK_END, CALLS, ARGS)            # read by id: the same characters written as text are text
IMAGE = "[IMG]"
OWN_TOKENS = MARKED + (BOS, EOS, "[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_RESULTS]",
                       "[/TOOL_RESULTS]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]",
                       IMAGE, "[IMG_BREAK]", "[IMG_END]")
MARK0 = 0xF2600                                     # the private-use marks of these tokens, in OWN_TOKENS' order
MARK = {tok: chr(MARK0 + k) for k, tok in enumerate(OWN_TOKENS)}
M_THINK, M_THINK_END, M_CALLS, M_ARGS = (MARK[t] for t in MARKED)
_PLAIN = {ord(MARK[t]): t for t in MARKED}


class Mistral5Parser:
    """Incremental parser of the model's text, its control tokens as the Detokenizer's marks. `state` is "between"
    (nothing written yet, or thinking just closed), "reasoning", "content", "name" (of a call) or "call" (its JSON)."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = True):
        self.state = "between"
        self.buf = ""
        self.stream_tools = stream_tools
        self.calls = bool(tools)            # no tools offered: what the model writes as a call is text
        self.call: ToolCall | None = None
        self.raw, self.streamed = "", 0
        self.json = frontend.JsonPrefix()

    # ------------------------------------------------------------------ helpers
    def _say(self, out: list, kind: str, text: str) -> None:
        if text:
            out.append(Event(kind, text.translate(_PLAIN)))

    def _first_mark(self, marks: str) -> int:
        return min((i for m in marks if (i := self.buf.find(m)) >= 0), default=-1)

    def _stream(self, out: list) -> None:
        """The arguments read so far, up to where they can still be closed into valid JSON."""
        if self.stream_tools and self.json.safe > self.streamed:
            out.append(Event("tool_args", self.raw[self.streamed:self.json.safe], call=self.call))
            self.streamed = self.json.safe

    def _end_call(self, out: list, cut: bool = False) -> None:
        """The JSON is whole, or it broke off: only a whole object is a call. `cut`: the reply ended here, so no text after
        [ARGS] is a call broken off, not one without arguments."""
        call, self.call = self.call, None
        try:
            args = json.loads(self.raw) if self.raw.strip() else None if cut else {}
        except ValueError:
            args = None
        if isinstance(args, dict):
            if self.stream_tools:
                rest = self.raw[self.streamed:] if self.raw.strip() else "{}"
                if rest.strip():
                    out.append(Event("tool_args", rest, call=call))
            out.append(Event("tool_call", call=ToolCall(name=call.name, arguments=args, id=call.id)))
        elif self.stream_tools:
            out.append(Event("tool_args", self.json.closer if self.streamed else "{}", call=call))

    # ------------------------------------------------------------------ states
    def _text(self, out: list) -> bool:
        """"between", "reasoning" and "content": advance; True when the state changed."""
        if self.state == "between":
            s = self.buf.lstrip()
            if not s:
                return False
            if s[0] == M_THINK:
                self.buf, self.state = s[1:], "reasoning"
                return True
            if s[0] != M_CALLS or not self.calls:
                self.state = "content"
        thinking = self.state == "reasoning"
        at = self._first_mark((M_THINK_END if thinking else M_THINK) + (M_CALLS if self.calls else ""))
        kind = "reasoning" if thinking else "content"
        if at < 0:
            self._say(out, kind, self.buf)
            self.buf = ""
            return False
        mark, before = self.buf[at], self.buf[:at]
        if self.state != "between":
            self._say(out, kind, before)
        self.buf = self.buf[at + 1:]
        self.state = {M_THINK_END: "between", M_THINK: "reasoning", M_CALLS: "name"}[mark]
        return True

    def _name(self, out: list) -> bool:
        at = self._first_mark(M_ARGS + M_CALLS + M_THINK)
        if at < 0:
            return False
        if self.buf[at] != M_ARGS:          # no arguments followed: not a call
            self._say(out, "content", CALLS + self.buf[:at])
            self.buf, self.state = self.buf[at:], "between"
            return True
        self.call = ToolCall(name=self.buf[:at].strip(), arguments={})
        self.buf, self.state = self.buf[at + 1:], "call"
        self.raw, self.streamed, self.json = "", 0, frontend.JsonPrefix()
        if self.stream_tools:
            out.append(Event("tool_start", call=self.call))
        return True

    def _json(self, out: list) -> bool:
        at = self._first_mark(M_CALLS + M_THINK)
        piece = self.buf if at < 0 else self.buf[:at]
        self.buf = self.buf[len(piece):]
        self.raw += piece
        self.json.feed(piece)
        if self.json.state == "end":        # the object is whole: what follows it is the reply's
            end = self.json.safe
            self.raw, rest = self.raw[:end], self.raw[end:]
            self.buf = rest + self.buf
        elif at < 0:
            self._stream(out)
            return False
        self._end_call(out)
        self.state = "between"
        return True

    # ------------------------------------------------------------------ interface
    def feed(self, delta: str) -> list[Event]:
        self.buf += delta
        out: list[Event] = []
        while (self._name(out) if self.state == "name" else self._json(out) if self.state == "call" else self._text(out)):
            pass
        return out

    def finish(self) -> list[Event]:
        """End of generation: a call cut off gets no "tool_call", its streamed arguments are closed."""
        out: list[Event] = []
        if self.state == "call":
            self._end_call(out, cut=True)
        elif self.state == "name":
            self._say(out, "content", CALLS + self.buf)
        self.buf = ""
        return out


class _Renderer(frontend.ChatTemplate):
    """The template reads a tool as `{"function": {...}}`; the frontend hands on the inner object."""

    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        tools = [t if "function" in t else {"type": "function", "function": t} for t in tools] if tools else tools
        shut = kwargs.pop("thinking_shut", False) and add_generation_prompt and messages and messages[-1].get("role") != "assistant"
        text = super().render(messages, tools=tools, add_generation_prompt=add_generation_prompt, **kwargs)
        return text + THINK + THINK_END if shut else text


class Mistral5(Dialect):
    name = "mistral5"
    stop_texts = (EOS,)
    reasoning_close = THINK_END
    reasoning_ban = THINK
    thinking_shut = THINK + THINK_END
    call_newlines = 0
    image_pad, image_start = IMAGE, ""
    in_engine_vision = True
    marked_controls = MARKED
    thinks_in_blocks = True                         # the model opens [THINK] itself
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": True,
            "supports_system_role": True, "supports_preserve_reasoning": True}

    def control_mark(self, tag):
        return MARK[tag]

    def effort_level(self, level):
        if isinstance(level, int):
            raise ValueError(f"unknown reasoning effort {level!r}: use none, low, medium, high or max")
        return {"minimal": "low", "low": "low", "max": "max", "xhigh": "max"}.get(level, "high")

    def template_kwargs(self, kwargs):
        out = dict(kwargs)
        if out.pop("enable_thinking", True) is False:
            out["reasoning_effort"], out["thinking_shut"] = "low", True
        out.pop("preserve_reasoning", None)         # the template keeps every message's reasoning_content
        out["bos_token"], out["eos_token"] = BOS, EOS
        return out

    def template(self, source):
        # packs of the consolidated release carry none, and the server's bundled one is another model's: then the one the
        # model's GGUF release (NemoChonk-Nano-95B-A7B-Preview) names
        if "[MODEL_SETTINGS]" not in source:
            source = (Path(__file__).resolve().parent / "mistral5_template.jinja").read_text(encoding="utf-8")
        return _Renderer(source)

    def parser(self, thinking, tools, stream_tools=True):
        return Mistral5Parser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def literal_tags(self, controls):
        tags = {**frontend.literal_tags(controls), **MARK}
        return dict(sorted(tags.items(), key=lambda kv: -len(kv[0])))

    def forced_opening(self, name):
        return CALLS + (name + ARGS if name else "")
