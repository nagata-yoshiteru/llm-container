#!/usr/bin/env python3
"""Anthropic Messages (/v1/messages) compatibility proxy in front of ergofront.

Fixes three upstream ergofront /v1/messages issues while transparently forwarding
all other routes (/health, /v1/models, /v1/chat/completions, /v1/responses):

1. Translates Anthropic /v1/messages -> ergofront /v1/chat/completions so each
   tool_result becomes its own Ergo `CodeExecutor<ctrl0>...<ctrl100>` turn in
   the exact order of the preceding assistant tool_use calls, and folds
   Claude Code `<system-reminder>` text blocks attached to tool_result turns
   without turning tool_result messages into `User<ctrl0>`.
2. Generates globally unique `toolu_<24hex>` IDs for every tool_use block
   instead of resetting to `toolu_0` / `toolu_1` on every request.
3. Never masks empty (0 output tokens) or truncated upstream streams as HTTP 200
   `stop_reason: "end_turn"`; returns Anthropic `api_error` (HTTP 502 or SSE
   error event) so clients such as Claude Code retry instead of aborting cleanly.

Stdlib only. Safe to run directly with `python3 -u`.
"""
import argparse
import hmac
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import re
import socket
import sys
import threading
import time
import urllib.parse
import uuid

SYSTEM_REMINDER_RE = re.compile(
    r'^\s*(?:<system-reminder>.*?</system-reminder>\s*)+$',
    re.DOTALL,
)

HOP_BY_HOP_HEADERS = frozenset({
    'connection',
    'keep-alive',
    'proxy-authenticate',
    'proxy-authorization',
    'te',
    'trailers',
    'transfer-encoding',
    'upgrade',
    'host',
})


def _extract_text_blocks(content):
    """Flatten string or list of content blocks to plain text."""
    if content is None:
        return ''
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content)
    parts = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict):
            btype = block.get('type')
            if btype == 'text':
                parts.append(block.get('text') or '')
            elif btype == 'image':
                parts.append('[image omitted]')
            elif 'text' in block and isinstance(block['text'], str):
                parts.append(block['text'])
            elif 'content' in block:
                parts.append(_extract_text_blocks(block['content']))
    return '\n'.join(p for p in parts if p != '')


def _extract_system(system):
    if system is None:
        return ''
    if isinstance(system, str):
        return system
    if isinstance(system, list):
        parts = []
        for block in system:
            if isinstance(block, str):
                if block:
                    parts.append(block)
            elif isinstance(block, dict) and block.get('type') == 'text':
                text = block.get('text') or ''
                if text:
                    parts.append(text)
        return '\n\n'.join(parts)
    return str(system)


def _is_system_reminder_only(text):
    return bool(text and SYSTEM_REMINDER_RE.match(text))


def _resolve_enable_thinking(req):
    if req.get('enable_thinking') is False:
        return False
    if req.get('enable_thinking') is True:
        return True
    thinking = req.get('thinking')
    if isinstance(thinking, dict):
        ttype = str(thinking.get('type', '')).lower()
        if ttype == 'disabled':
            return False
        if ttype in ('enabled', 'adaptive'):
            return True
    elif thinking is False:
        return False
    output_cfg = req.get('output_config')
    if isinstance(output_cfg, dict) and str(output_cfg.get('effort', '')).lower() == 'none':
        return False
    if str(req.get('reasoning_effort', '')).lower() == 'none':
        return False
    return True


def _convert_tools(tools):
    if not tools or not isinstance(tools, list):
        return None
    converted = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        if tool.get('type') == 'function' and isinstance(tool.get('function'), dict):
            fn = tool['function']
            name = fn.get('name')
            if not name:
                continue
            params = fn.get('parameters')
            if not isinstance(params, dict):
                params = {'type': 'object', 'properties': {}}
            converted.append({
                'type': 'function',
                'function': {
                    'name': name,
                    'description': fn.get('description') or '',
                    'parameters': params,
                },
            })
            continue
        name = tool.get('name')
        if not name:
            continue
        schema = tool.get('input_schema')
        if not isinstance(schema, dict):
            # Skip Anthropic built-in server tools that lack a callable JSON schema.
            if tool.get('type') and tool.get('type') != 'custom':
                continue
            schema = {'type': 'object', 'properties': {}}
        converted.append({
            'type': 'function',
            'function': {
                'name': name,
                'description': tool.get('description') or '',
                'parameters': schema,
            },
        })
    return converted or None


def anthropic_to_openai_request(req, default_model='ergo-uncensored-janght3'):
    """Convert an Anthropic Messages request dict into an ergofront Chat Completions dict."""
    messages = []
    system_text = _extract_system(req.get('system'))
    if system_text:
        messages.append({'role': 'system', 'content': system_text})

    last_tool_use_ids = []
    for msg in req.get('messages') or []:
        if not isinstance(msg, dict):
            continue
        role = msg.get('role', 'user')
        content = msg.get('content')

        if role == 'assistant':
            if isinstance(content, str):
                messages.append({'role': 'assistant', 'content': content})
                last_tool_use_ids = []
                continue
            thinking_parts = []
            text_parts = []
            tool_calls = []
            last_tool_use_ids = []
            for block in content or []:
                if isinstance(block, str):
                    text_parts.append(block)
                    continue
                if not isinstance(block, dict):
                    continue
                btype = block.get('type')
                if btype == 'thinking':
                    t = block.get('thinking') or ''
                    if t:
                        thinking_parts.append(t)
                elif btype == 'text':
                    t = block.get('text') or ''
                    if t:
                        text_parts.append(t)
                elif btype == 'tool_use':
                    call_id = str(block.get('id') or f'toolu_{uuid.uuid4().hex[:24]}')
                    name = str(block.get('name') or '')
                    inp = block.get('input')
                    if isinstance(inp, str):
                        args_str = inp
                    else:
                        args_str = json.dumps(
                            inp if isinstance(inp, dict) else {},
                            ensure_ascii=False,
                            separators=(',', ':'),
                        )
                    last_tool_use_ids.append(call_id)
                    tool_calls.append({
                        'id': call_id,
                        'type': 'function',
                        'function': {'name': name, 'arguments': args_str},
                    })
            out_msg = {
                'role': 'assistant',
                'content': '\n'.join(text_parts) if text_parts else '',
            }
            if thinking_parts:
                out_msg['reasoning_content'] = '\n'.join(thinking_parts)
            if tool_calls:
                out_msg['tool_calls'] = tool_calls
            messages.append(out_msg)
            continue

        if role == 'user':
            if isinstance(content, str):
                messages.append({'role': 'user', 'content': content})
                last_tool_use_ids = []
                continue
            tool_results = []
            reminder_texts = []
            user_texts = []
            for block in content or []:
                if isinstance(block, str):
                    if _is_system_reminder_only(block):
                        reminder_texts.append(block)
                    else:
                        user_texts.append(block)
                    continue
                if not isinstance(block, dict):
                    continue
                btype = block.get('type')
                if btype == 'tool_result':
                    call_id = str(block.get('tool_use_id') or '')
                    text = _extract_text_blocks(block.get('content'))
                    if block.get('is_error'):
                        text = f'[Tool Error]\n{text}' if text else '[Tool Error]'
                    tool_results.append((call_id, text))
                elif btype == 'text':
                    t = block.get('text') or ''
                    if _is_system_reminder_only(t):
                        reminder_texts.append(t)
                    elif t:
                        user_texts.append(t)
                elif btype == 'image':
                    user_texts.append('[image omitted]')

            if tool_results:
                # Emit one `role: "tool"` turn per tool_result, ordered to match
                # the preceding assistant's tool_use order (Ergo matches positionally).
                ordered = []
                used = set()
                for expected_id in last_tool_use_ids:
                    for idx, (cid, text) in enumerate(tool_results):
                        if idx not in used and cid == expected_id:
                            ordered.append((cid, text))
                            used.add(idx)
                for idx, item in enumerate(tool_results):
                    if idx not in used:
                        ordered.append(item)
                if reminder_texts and ordered:
                    last_cid, last_text = ordered[-1]
                    suffix = '\n\n'.join(reminder_texts)
                    combined = f'{last_text}\n\n{suffix}' if last_text else suffix
                    ordered[-1] = (last_cid, combined)
                for cid, text in ordered:
                    messages.append({
                        'role': 'tool',
                        'tool_call_id': cid,
                        'content': text,
                    })
                if user_texts:
                    messages.append({'role': 'user', 'content': '\n\n'.join(user_texts)})
            else:
                all_texts = user_texts + reminder_texts
                messages.append({'role': 'user', 'content': '\n\n'.join(all_texts)})
            last_tool_use_ids = []
            continue

        # Fallback for any other role (e.g. system/developer inside messages).
        messages.append({'role': role, 'content': _extract_text_blocks(content)})
        last_tool_use_ids = []

    out = {
        'model': req.get('model') or default_model,
        'messages': messages,
        'stream': bool(req.get('stream', False)),
        'enable_thinking': _resolve_enable_thinking(req),
    }
    if req.get('max_tokens') is not None:
        out['max_tokens'] = int(req['max_tokens'])
    if req.get('temperature') is not None:
        out['temperature'] = req['temperature']
    if req.get('top_p') is not None:
        out['top_p'] = req['top_p']
    if req.get('use_dspark') is not None:
        out['use_dspark'] = bool(req['use_dspark'])
    tools = _convert_tools(req.get('tools'))
    if tools:
        out['tools'] = tools
    return out


def _new_tool_use_id():
    return f'toolu_{uuid.uuid4().hex[:24]}'


def _new_message_id():
    return f'msg_ergo_{uuid.uuid4().hex[:24]}'


def _parse_tool_arguments(raw_args):
    if isinstance(raw_args, dict):
        return raw_args
    if not isinstance(raw_args, str) or not raw_args.strip():
        return {}
    try:
        parsed = json.loads(raw_args)
        if isinstance(parsed, dict):
            return parsed
        return {'value': parsed}
    except json.JSONDecodeError:
        return {}


def _map_stop_reason(finish_reason, has_tool_use):
    if has_tool_use or finish_reason == 'tool_calls':
        return 'tool_use'
    if finish_reason == 'length':
        return 'max_tokens'
    return 'end_turn'


def _sse_frame(event_name, payload):
    return (
        f'event: {event_name}\n'
        f'data: {json.dumps(payload, ensure_ascii=False, separators=(",", ":"))}\n\n'
    ).encode('utf-8')


def openai_to_anthropic_response(oai_resp, fallback_model='ergo-uncensored-janght3'):
    """Convert a non-streaming ergofront Chat Completions dict to Anthropic Messages dict.

    Returns (status_code, body_dict). Empty/0-token outputs become HTTP 502 api_error.
    """
    choices = oai_resp.get('choices') or []
    if not choices:
        return 502, {
            'type': 'error',
            'error': {'type': 'api_error', 'message': 'Upstream returned no choices'},
        }
    choice = choices[0]
    msg = choice.get('message') or {}
    usage = oai_resp.get('usage') or {}
    input_tokens = int(usage.get('prompt_tokens') or 0)
    output_tokens = int(usage.get('completion_tokens') or 0)

    blocks = []
    reasoning = msg.get('reasoning_content') or ''
    if reasoning:
        blocks.append({'type': 'thinking', 'thinking': reasoning})
    text = msg.get('content') or ''
    if text:
        blocks.append({'type': 'text', 'text': text})
    tool_calls = msg.get('tool_calls') or []
    for tc in tool_calls:
        fn = (tc or {}).get('function') or {}
        name = fn.get('name') or ''
        if not name:
            continue
        blocks.append({
            'type': 'tool_use',
            'id': _new_tool_use_id(),
            'name': name,
            'input': _parse_tool_arguments(fn.get('arguments')),
        })

    if not blocks and output_tokens == 0:
        return 502, {
            'type': 'error',
            'error': {
                'type': 'api_error',
                'message': 'Upstream returned empty 0-token response',
            },
        }
    if not blocks:
        blocks.append({'type': 'text', 'text': ''})

    has_tool_use = any(b['type'] == 'tool_use' for b in blocks)
    return 200, {
        'id': _new_message_id(),
        'type': 'message',
        'role': 'assistant',
        'model': oai_resp.get('model') or fallback_model,
        'content': blocks,
        'stop_reason': _map_stop_reason(choice.get('finish_reason'), has_tool_use),
        'stop_sequence': None,
        'usage': {
            'input_tokens': input_tokens,
            'output_tokens': output_tokens,
        },
    }


class AnthropicSseTranslator:
    """Stateful translator from ergofront OpenAI SSE events to Anthropic Messages SSE frames."""

    # When tools are enabled and ergofront silently drops a malformed <ctrl3>...<ctrl4>
    # tool call, usage.completion_tokens exceeds streamed visible deltas by the entire
    # hidden tool call (typically 20-300+ tokens vs 0-3 control tokens normally).
    DROPPED_TOOL_CALL_HIDDEN_THRESHOLD = 16

    def __init__(
        self,
        model_name,
        tools_enabled=False,
        thinking_coalesce_chars=512,
        thinking_coalesce_seconds=5.0,
        clock=time.monotonic,
    ):
        self.model_name = model_name
        self.tools_enabled = bool(tools_enabled)
        self.thinking_coalesce_chars = int(thinking_coalesce_chars)
        self.thinking_coalesce_seconds = float(thinking_coalesce_seconds)
        self._clock = clock
        self.message_id = _new_message_id()
        self.started = False
        self.next_index = 0
        self.open_kind = None
        self.open_index = None
        self._thinking_buf = []
        self._thinking_buf_len = 0
        self._thinking_last_flush = None
        self.has_tool_use = False
        self.visible_deltas = 0
        self.finish_reason = None
        self.input_tokens = 0
        self.output_tokens = 0
        self.saw_done = False

    def _ensure_started(self):
        if self.started:
            return []
        self.started = True
        return [_sse_frame('message_start', {
            'type': 'message_start',
            'message': {
                'id': self.message_id,
                'type': 'message',
                'role': 'assistant',
                'model': self.model_name,
                'content': [],
                'stop_reason': None,
                'stop_sequence': None,
                'usage': {
                    'input_tokens': self.input_tokens,
                    'output_tokens': 0,
                },
            },
        })]

    def _flush_thinking(self, now=None):
        if not self._thinking_buf or self.open_kind != 'thinking':
            return []
        text = ''.join(self._thinking_buf)
        self._thinking_buf = []
        self._thinking_buf_len = 0
        self._thinking_last_flush = self._clock() if now is None else now
        return [_sse_frame('content_block_delta', {
            'type': 'content_block_delta',
            'index': self.open_index,
            'delta': {'type': 'thinking_delta', 'thinking': text},
        })]

    def _close_open_block(self):
        if self.open_kind is None:
            return []
        frames = self._flush_thinking()
        idx = self.open_index
        self.open_kind = None
        self.open_index = None
        self._thinking_last_flush = None
        frames.append(_sse_frame('content_block_stop', {
            'type': 'content_block_stop',
            'index': idx,
        }))
        return frames

    def feed_line(self, raw_line):
        """Consume one raw line from upstream SSE and return a list of encoded Anthropic SSE frames."""
        if not raw_line.startswith(b'data:'):
            return []
        payload_bytes = raw_line[5:].strip()
        if not payload_bytes:
            return []
        if payload_bytes == b'[DONE]':
            self.saw_done = True
            return []
        event = json.loads(payload_bytes.decode('utf-8'))
        if event.get('model'):
            self.model_name = event['model']
        usage = event.get('usage')
        if isinstance(usage, dict):
            if usage.get('prompt_tokens') is not None:
                self.input_tokens = int(usage['prompt_tokens'])
            if usage.get('completion_tokens') is not None:
                self.output_tokens = int(usage['completion_tokens'])

        frames = []
        for choice in event.get('choices') or []:
            delta = choice.get('delta') or {}
            rc = delta.get('reasoning_content')
            if rc:
                self.visible_deltas += 1
                frames.extend(self._ensure_started())
                if self.open_kind != 'thinking':
                    frames.extend(self._close_open_block())
                    self.open_kind = 'thinking'
                    self.open_index = self.next_index
                    self.next_index += 1
                    self._thinking_last_flush = self._clock()
                    frames.append(_sse_frame('content_block_start', {
                        'type': 'content_block_start',
                        'index': self.open_index,
                        'content_block': {'type': 'thinking', 'thinking': ''},
                    }))
                if self.thinking_coalesce_chars <= 0 and self.thinking_coalesce_seconds <= 0:
                    frames.append(_sse_frame('content_block_delta', {
                        'type': 'content_block_delta',
                        'index': self.open_index,
                        'delta': {'type': 'thinking_delta', 'thinking': rc},
                    }))
                else:
                    self._thinking_buf.append(rc)
                    self._thinking_buf_len += len(rc)
                    now = self._clock()
                    chars_hit = (
                        self.thinking_coalesce_chars > 0
                        and self._thinking_buf_len >= self.thinking_coalesce_chars
                    )
                    time_hit = (
                        self.thinking_coalesce_seconds > 0
                        and self._thinking_last_flush is not None
                        and (now - self._thinking_last_flush) >= self.thinking_coalesce_seconds
                    )
                    if chars_hit or time_hit:
                        frames.extend(self._flush_thinking(now=now))

            ct = delta.get('content')
            if ct:
                self.visible_deltas += 1
                frames.extend(self._ensure_started())
                if self.open_kind != 'text':
                    frames.extend(self._close_open_block())
                    self.open_kind = 'text'
                    self.open_index = self.next_index
                    self.next_index += 1
                    frames.append(_sse_frame('content_block_start', {
                        'type': 'content_block_start',
                        'index': self.open_index,
                        'content_block': {'type': 'text', 'text': ''},
                    }))
                frames.append(_sse_frame('content_block_delta', {
                    'type': 'content_block_delta',
                    'index': self.open_index,
                    'delta': {'type': 'text_delta', 'text': ct},
                }))

            for tc in delta.get('tool_calls') or []:
                fn = (tc or {}).get('function') or {}
                name = fn.get('name') or ''
                if not name:
                    continue
                frames.extend(self._ensure_started())
                frames.extend(self._close_open_block())
                idx = self.next_index
                self.next_index += 1
                self.has_tool_use = True
                parsed_args = _parse_tool_arguments(fn.get('arguments'))
                partial_json = json.dumps(parsed_args, ensure_ascii=False, separators=(',', ':'))
                frames.append(_sse_frame('content_block_start', {
                    'type': 'content_block_start',
                    'index': idx,
                    'content_block': {
                        'type': 'tool_use',
                        'id': _new_tool_use_id(),
                        'name': name,
                        'input': {},
                    },
                }))
                frames.append(_sse_frame('content_block_delta', {
                    'type': 'content_block_delta',
                    'index': idx,
                    'delta': {'type': 'input_json_delta', 'partial_json': partial_json},
                }))
                frames.append(_sse_frame('content_block_stop', {
                    'type': 'content_block_stop',
                    'index': idx,
                }))

            if choice.get('finish_reason'):
                self.finish_reason = choice['finish_reason']

        return frames

    def finalize(self):
        """Return (ok, frames_or_error_dict).

        If nothing was started and output is empty, returns (False, error_dict) so the
        HTTP handler can reply with HTTP 502 instead of an empty 200 end_turn.
        If started but truncated before completion, emits an SSE `error` event.
        """
        if not self.started:
            if self.output_tokens == 0 or not self.saw_done:
                return False, {
                    'type': 'error',
                    'error': {
                        'type': 'api_error',
                        'message': 'Upstream stream produced 0 tokens or closed before output',
                    },
                }
            # Non-zero tokens but no visible content (e.g. control tokens only).
            frames = self._ensure_started()
            frames.append(_sse_frame('message_delta', {
                'type': 'message_delta',
                'delta': {
                    'stop_reason': _map_stop_reason(self.finish_reason, self.has_tool_use),
                    'stop_sequence': None,
                },
                'usage': {
                    'input_tokens': self.input_tokens,
                    'output_tokens': self.output_tokens,
                },
            }))
            frames.append(_sse_frame('message_stop', {'type': 'message_stop'}))
            return True, frames

        frames = self._close_open_block()
        if not self.saw_done and self.finish_reason is None:
            frames.append(_sse_frame('error', {
                'type': 'error',
                'error': {
                    'type': 'api_error',
                    'message': 'Upstream stream terminated unexpectedly before completion',
                },
            }))
            return True, frames

        hidden_tokens = self.output_tokens - self.visible_deltas
        if (
            self.tools_enabled
            and not self.has_tool_use
            and self.finish_reason == 'stop'
            and hidden_tokens >= self.DROPPED_TOOL_CALL_HIDDEN_THRESHOLD
        ):
            print(
                f'[ergo-proxy] Detected silently dropped tool_call '
                f'(output_tokens={self.output_tokens}, visible_deltas={self.visible_deltas}, '
                f'hidden={hidden_tokens}); emitting SSE error for retry',
                file=sys.stderr,
                flush=True,
            )
            frames.append(_sse_frame('error', {
                'type': 'error',
                'error': {
                    'type': 'api_error',
                    'message': (
                        f'Upstream dropped malformed tool_call ({hidden_tokens} hidden tokens); '
                        f'please retry'
                    ),
                },
            }))
            return True, frames

        frames.append(_sse_frame('message_delta', {
            'type': 'message_delta',
            'delta': {
                'stop_reason': _map_stop_reason(self.finish_reason, self.has_tool_use),
                'stop_sequence': None,
            },
            'usage': {
                'input_tokens': self.input_tokens,
                'output_tokens': self.output_tokens,
            },
        }))
        frames.append(_sse_frame('message_stop', {'type': 'message_stop'}))
        return True, frames


_INPUT_TOKEN_FIELDS = ('system', 'messages', 'tools', 'input', 'instructions', 'prompt')


def _estimate_tokens(payload):
    """Lightweight UTF-8 byte-based token estimate for count_tokens and input-length gating."""
    if isinstance(payload, dict):
        subset = {k: payload[k] for k in _INPUT_TOKEN_FIELDS if k in payload}
        target = subset if subset else payload
    else:
        target = payload
    raw = json.dumps(target, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    return max(1, len(raw) // 4)


def check_input_length(payload, max_model_len):
    """Return (allowed, estimated_tokens) for a request payload against max_model_len."""
    est = _estimate_tokens(payload)
    if not max_model_len or max_model_len <= 0:
        return True, est
    return est <= max_model_len, est


def rewrite_models_response(raw_body, max_model_len):
    """Clamp /v1/models data[].max_model_len to the configured KV pool limit."""
    if not max_model_len or max_model_len <= 0:
        return raw_body
    try:
        payload = json.loads(raw_body.decode('utf-8'))
    except Exception:
        return raw_body
    data = payload.get('data') if isinstance(payload, dict) else None
    if not isinstance(data, list):
        return raw_body
    changed = False
    for entry in data:
        if not isinstance(entry, dict):
            continue
        orig = entry.get('max_model_len')
        if isinstance(orig, int) and orig > max_model_len:
            entry['max_model_len'] = max_model_len
            changed = True
        elif orig is None:
            entry['max_model_len'] = max_model_len
            changed = True
    if not changed:
        return raw_body
    return json.dumps(payload, ensure_ascii=False, separators=(',', ':')).encode('utf-8')


class RequestTracker:
    """Thread-safe tracker for in-flight inference requests and periodic status logging."""

    def __init__(self, max_conc=4):
        self.max_conc = max(1, int(max_conc))
        self._lock = threading.Lock()
        self._active = {}  # req_id -> [start_mono, streaming_bool]
        self._completed = 0
        self._errors = 0

    def begin(self):
        req_id = uuid.uuid4().hex
        with self._lock:
            self._active[req_id] = [time.monotonic(), False]
        return req_id

    def mark_streaming(self, req_id):
        with self._lock:
            entry = self._active.get(req_id)
            if entry is not None:
                entry[1] = True

    def end(self, req_id, ok=True):
        with self._lock:
            self._active.pop(req_id, None)
            if ok:
                self._completed += 1
            else:
                self._errors += 1

    def snapshot(self, now=None):
        now = time.monotonic() if now is None else now
        with self._lock:
            in_flight = len(self._active)
            streaming = sum(1 for _, st in self._active.values() if st)
            wait_or_pf = in_flight - streaming
            oldest_s = max((now - t0 for t0, _ in self._active.values()), default=0.0)
            queued_min = max(0, in_flight - self.max_conc)
            return {
                'in_flight': in_flight,
                'max_conc': self.max_conc,
                'queued_min': queued_min,
                'wait_or_pf': wait_or_pf,
                'streaming': streaming,
                'oldest_s': oldest_s,
                'total_ok': self._completed,
                'total_err': self._errors,
            }

    def format_status(self, now=None):
        s = self.snapshot(now=now)
        if s['in_flight'] == 0:
            return (
                f"[ergo-proxy] status: in_flight=0 (max_conc={s['max_conc']}, queued=0) "
                f"total_ok={s['total_ok']} total_err={s['total_err']}"
            )
        return (
            f"[ergo-proxy] status: in_flight={s['in_flight']} "
            f"(max_conc={s['max_conc']}, queued>={s['queued_min']}, "
            f"wait_or_pf={s['wait_or_pf']}, streaming={s['streaming']}, "
            f"oldest={s['oldest_s']:.1f}s) "
            f"total_ok={s['total_ok']} total_err={s['total_err']}"
        )


class ErgoProxyServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address,
        upstream_host,
        upstream_port,
        api_key='',
        default_model='ergo-uncensored-janght3',
        max_model_len=0,
        max_conc=4,
        thinking_coalesce_chars=512,
        thinking_coalesce_seconds=5.0,
    ):
        self.upstream_host = upstream_host
        self.upstream_port = upstream_port
        self.api_key = api_key
        self.default_model = default_model
        self.max_model_len = max_model_len
        self.thinking_coalesce_chars = int(thinking_coalesce_chars)
        self.thinking_coalesce_seconds = float(thinking_coalesce_seconds)
        self.tracker = RequestTracker(max_conc=max_conc)
        super().__init__(server_address, ErgoProxyHandler)


class ErgoProxyHandler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, format, *args):
        # Suppress per-request noise; print errors via stderr explicitly.
        pass

    def _check_auth(self):
        expected = self.server.api_key
        if not expected:
            return True
        auth = self.headers.get('Authorization', '')
        x_api_key = self.headers.get('x-api-key', '')
        bearer = auth[7:].strip() if auth.lower().startswith('bearer ') else ''
        if (bearer and hmac.compare_digest(bearer, expected)) or (
            x_api_key and hmac.compare_digest(x_api_key, expected)
        ):
            return True
        self._send_json(401, {
            'type': 'error',
            'error': {'type': 'authentication_error', 'message': 'Invalid API key'},
        })
        return False

    def _read_body(self):
        length_hdr = self.headers.get('Content-Length')
        if length_hdr is not None:
            return self.rfile.read(int(length_hdr))
        if self.headers.get('Transfer-Encoding', '').lower() == 'chunked':
            chunks = []
            while True:
                line = self.rfile.readline().strip()
                if not line:
                    break
                size = int(line.split(b';', 1)[0], 16)
                if size == 0:
                    self.rfile.readline()
                    break
                chunks.append(self.rfile.read(size))
                self.rfile.readline()
            return b''.join(chunks)
        return b''

    def _send_json(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Connection', 'close')
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()

    def _upstream_headers(self, extra=None):
        headers = {'Content-Type': 'application/json'}
        if self.server.api_key:
            headers['Authorization'] = f'Bearer {self.server.api_key}'
        if extra:
            headers.update(extra)
        return headers

    def _passthrough(self, method, track=False):
        body = self._read_body()
        if track and body and self.server.max_model_len > 0 and len(body) >= self.server.max_model_len:
            try:
                req_obj = json.loads(body.decode('utf-8'))
            except Exception:
                req_obj = None
            if isinstance(req_obj, dict):
                ok_len, est_toks = check_input_length(req_obj, self.server.max_model_len)
                if not ok_len:
                    print(
                        f'[ergo-proxy] Rejected {self.path}: estimated {est_toks} input tokens > '
                        f'{self.server.max_model_len}',
                        file=sys.stderr,
                        flush=True,
                    )
                    self._send_json(400, {
                        'error': {
                            'type': 'invalid_request_error',
                            'code': 'context_length_exceeded',
                            'message': (
                                f"This model's maximum context length is {self.server.max_model_len} tokens. "
                                f'However, your input resulted in approximately {est_toks} tokens.'
                            ),
                        },
                    })
                    return
        fwd_headers = {}
        for k, v in self.headers.items():
            if k.lower() not in HOP_BY_HOP_HEADERS:
                fwd_headers[k] = v
        if body:
            fwd_headers['Content-Length'] = str(len(body))
        req_id = self.server.tracker.begin() if track else None
        ok_status = False
        conn = http.client.HTTPConnection(self.server.upstream_host, self.server.upstream_port, timeout=3600)
        try:
            conn.request(method, self.path, body=body if body else None, headers=fwd_headers)
            resp = conn.getresponse()
            ok_status = resp.status < 400
            self.send_response(resp.status, resp.reason)
            is_sse = 'text/event-stream' in (resp.getheader('Content-Type') or '').lower()
            for k, v in resp.getheaders():
                lk = k.lower()
                if lk in HOP_BY_HOP_HEADERS:
                    continue
                if is_sse and lk == 'content-length':
                    continue
                self.send_header(k, v)
            if is_sse:
                self.send_header('Transfer-Encoding', 'chunked')
            self.send_header('Connection', 'close')
            self.end_headers()
            if is_sse:
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                while True:
                    line = resp.readline()
                    if not line:
                        break
                    if req_id is not None and line.startswith(b'data:'):
                        self.server.tracker.mark_streaming(req_id)
                    self.wfile.write(f'{len(line):x}\r\n'.encode('ascii') + line + b'\r\n')
                    self.wfile.flush()
                self.wfile.write(b'0\r\n\r\n')
                self.wfile.flush()
            else:
                if req_id is not None:
                    self.server.tracker.mark_streaming(req_id)
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
        except BrokenPipeError:
            pass
        except Exception as exc:
            ok_status = False
            print(f'[ergo-proxy] passthrough error on {method} {self.path}: {exc}', file=sys.stderr, flush=True)
            try:
                self._send_json(502, {
                    'type': 'error',
                    'error': {'type': 'api_error', 'message': f'Upstream error: {exc}'},
                })
            except Exception:
                pass
        finally:
            if req_id is not None:
                self.server.tracker.end(req_id, ok=ok_status)
            conn.close()

    def _handle_anthropic_messages(self):
        if not self._check_auth():
            return
        raw_body = self._read_body()
        try:
            req = json.loads(raw_body.decode('utf-8'))
            if not isinstance(req, dict):
                raise ValueError('Request body must be a JSON object')
        except Exception as exc:
            self._send_json(400, {
                'type': 'error',
                'error': {'type': 'invalid_request_error', 'message': f'Invalid JSON: {exc}'},
            })
            return

        if self.server.max_model_len > 0:
            ok_len, est_toks = check_input_length(req, self.server.max_model_len)
            if not ok_len:
                print(
                    f'[ergo-proxy] Rejected /v1/messages: estimated {est_toks} input tokens > '
                    f'{self.server.max_model_len}',
                    file=sys.stderr,
                    flush=True,
                )
                self._send_json(400, {
                    'type': 'error',
                    'error': {
                        'type': 'invalid_request_error',
                        'message': f'prompt is too long: {est_toks} tokens > {self.server.max_model_len} maximum',
                    },
                })
                return

        oai_req = anthropic_to_openai_request(req, default_model=self.server.default_model)
        oai_bytes = json.dumps(oai_req, ensure_ascii=False).encode('utf-8')
        stream = bool(oai_req.get('stream'))

        req_id = self.server.tracker.begin()
        ok_status = False
        conn = http.client.HTTPConnection(self.server.upstream_host, self.server.upstream_port, timeout=3600)
        try:
            conn.request(
                'POST',
                '/v1/chat/completions',
                body=oai_bytes,
                headers=self._upstream_headers({'Content-Length': str(len(oai_bytes))}),
            )
            resp = conn.getresponse()
            if resp.status >= 400:
                err_bytes = resp.read()
                try:
                    err_json = json.loads(err_bytes.decode('utf-8', errors='replace'))
                    msg = (err_json.get('error') or {}).get('message') or err_bytes.decode('utf-8', errors='replace')
                except Exception:
                    msg = err_bytes.decode('utf-8', errors='replace')
                self._send_json(resp.status, {
                    'type': 'error',
                    'error': {'type': 'api_error', 'message': msg},
                })
                return

            if not stream:
                resp_bytes = resp.read()
                self.server.tracker.mark_streaming(req_id)
                oai_resp = json.loads(resp_bytes.decode('utf-8'))
                status, ant_resp = openai_to_anthropic_response(oai_resp, fallback_model=oai_req['model'])
                ok_status = status < 400
                self._send_json(status, ant_resp)
                return

            translator = AnthropicSseTranslator(
                model_name=oai_req['model'],
                tools_enabled=bool(oai_req.get('tools')),
                thinking_coalesce_chars=self.server.thinking_coalesce_chars,
                thinking_coalesce_seconds=self.server.thinking_coalesce_seconds,
            )
            headers_sent = False

            def write_frames(frames):
                nonlocal headers_sent
                if not frames:
                    return
                if not headers_sent:
                    headers_sent = True
                    self.server.tracker.mark_streaming(req_id)
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
                    self.send_header('Cache-Control', 'no-cache')
                    self.send_header('Transfer-Encoding', 'chunked')
                    self.send_header('Connection', 'close')
                    self.end_headers()
                    self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                for frame in frames:
                    self.wfile.write(f'{len(frame):x}\r\n'.encode('ascii') + frame + b'\r\n')
                self.wfile.flush()

            while True:
                line = resp.readline()
                if not line:
                    break
                write_frames(translator.feed_line(line))

            ok, tail = translator.finalize()
            if not ok:
                self._send_json(502, tail)
            else:
                ok_status = not any(b'event: error' in f for f in tail)
                write_frames(tail)
                if headers_sent:
                    self.wfile.write(b'0\r\n\r\n')
                    self.wfile.flush()
        except BrokenPipeError:
            pass
        except Exception as exc:
            print(f'[ergo-proxy] /v1/messages error: {exc}', file=sys.stderr, flush=True)
            try:
                self._send_json(502, {
                    'type': 'error',
                    'error': {'type': 'api_error', 'message': f'Upstream error: {exc}'},
                })
            except Exception:
                pass
        finally:
            self.server.tracker.end(req_id, ok=ok_status)
            conn.close()

    def _handle_count_tokens(self):
        if not self._check_auth():
            return
        raw_body = self._read_body()
        try:
            req = json.loads(raw_body.decode('utf-8'))
        except Exception as exc:
            self._send_json(400, {
                'type': 'error',
                'error': {'type': 'invalid_request_error', 'message': f'Invalid JSON: {exc}'},
            })
            return
        self._send_json(200, {'input_tokens': _estimate_tokens(req)})

    def _handle_models(self):
        fwd_headers = {}
        for k, v in self.headers.items():
            if k.lower() not in HOP_BY_HOP_HEADERS:
                fwd_headers[k] = v
        conn = http.client.HTTPConnection(self.server.upstream_host, self.server.upstream_port, timeout=30)
        try:
            conn.request('GET', self.path, headers=fwd_headers)
            resp = conn.getresponse()
            raw = resp.read()
            if resp.status == 200 and self.server.max_model_len > 0:
                raw = rewrite_models_response(raw, self.server.max_model_len)
            self.send_response(resp.status, resp.reason)
            for k, v in resp.getheaders():
                lk = k.lower()
                if lk in HOP_BY_HOP_HEADERS or lk == 'content-length':
                    continue
                self.send_header(k, v)
            self.send_header('Content-Length', str(len(raw)))
            self.send_header('Connection', 'close')
            self.end_headers()
            self.wfile.write(raw)
            self.wfile.flush()
        except BrokenPipeError:
            pass
        except Exception as exc:
            print(f'[ergo-proxy] /v1/models error: {exc}', file=sys.stderr, flush=True)
            try:
                self._send_json(502, {
                    'type': 'error',
                    'error': {'type': 'api_error', 'message': f'Upstream error: {exc}'},
                })
            except Exception:
                pass
        finally:
            conn.close()

    def do_GET(self):
        path = urllib.parse.urlsplit(self.path).path.rstrip('/')
        if path == '/v1/models':
            self._handle_models()
        else:
            self._passthrough('GET')

    def do_HEAD(self):
        self._passthrough('HEAD')

    def do_OPTIONS(self):
        self._passthrough('OPTIONS')

    def do_POST(self):
        path = urllib.parse.urlsplit(self.path).path.rstrip('/')
        if path == '/v1/messages':
            self._handle_anthropic_messages()
        elif path == '/v1/messages/count_tokens':
            self._handle_count_tokens()
        elif path in ('/v1/chat/completions', '/v1/responses'):
            self._passthrough('POST', track=True)
        else:
            self._passthrough('POST')


def _start_status_logger(tracker, interval_s, stop_event):
    if interval_s <= 0:
        return None

    def loop():
        while not stop_event.wait(interval_s):
            print(tracker.format_status(), flush=True)

    thread = threading.Thread(target=loop, name='ergo-status-logger', daemon=True)
    thread.start()
    return thread


def main():
    default_kv_pages = int(os.environ.get('KV_PAGES', '12288'))
    default_max_model_len = min(
        int(os.environ.get('MAX_MODEL_LEN', '524288')),
        default_kv_pages * 64,
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bind-host', default='0.0.0.0')
    parser.add_argument('--bind-port', type=int, default=int(os.environ.get('HOST_PORT', '8910')))
    parser.add_argument('--upstream-host', default='127.0.0.1')
    parser.add_argument('--upstream-port', type=int, default=int(os.environ.get('ERGOFRONT_PORT', '8911')))
    parser.add_argument('--model-name', default=os.environ.get('SERVED_MODEL_NAME', 'ergo-uncensored-janght3'))
    parser.add_argument('--max-model-len', type=int, default=default_max_model_len)
    parser.add_argument('--max-conc', type=int, default=int(os.environ.get('MAX_CONC', '3')))
    parser.add_argument(
        '--status-interval',
        type=float,
        default=float(os.environ.get('STATUS_LOG_INTERVAL', '30')),
        help='Periodic queue/in-flight status log interval in seconds (0 to disable)',
    )
    parser.add_argument(
        '--thinking-coalesce-chars',
        type=int,
        default=int(os.environ.get('THINKING_COALESCE_CHARS', '512')),
        help='Coalesce thinking_delta SSE chunks up to this many chars (0 to disable)',
    )
    parser.add_argument(
        '--thinking-coalesce-seconds',
        type=float,
        default=float(os.environ.get('THINKING_COALESCE_SECONDS', '5')),
        help='Flush buffered thinking_delta at least this often in seconds (0 to disable)',
    )
    parser.add_argument('--api-key', default=os.environ.get('ERGO_API_KEY', ''))
    args = parser.parse_args()

    server = ErgoProxyServer(
        (args.bind_host, args.bind_port),
        upstream_host=args.upstream_host,
        upstream_port=args.upstream_port,
        api_key=args.api_key,
        default_model=args.model_name,
        max_model_len=args.max_model_len,
        max_conc=args.max_conc,
        thinking_coalesce_chars=args.thinking_coalesce_chars,
        thinking_coalesce_seconds=args.thinking_coalesce_seconds,
    )
    stop_event = threading.Event()
    _start_status_logger(server.tracker, args.status_interval, stop_event)
    print(
        f'[ergo-proxy] Listening on http://{args.bind_host}:{args.bind_port} '
        f'-> ergofront http://{args.upstream_host}:{args.upstream_port} '
        f'(/v1/messages adapter active, max_model_len={args.max_model_len}, '
        f'status_interval={args.status_interval:g}s, '
        f'thinking_coalesce={args.thinking_coalesce_chars}ch/{args.thinking_coalesce_seconds:g}s)',
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        server.server_close()


if __name__ == '__main__':
    main()
