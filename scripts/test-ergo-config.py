#!/usr/bin/env python3
"""CPU checks and daemon-free Compose expansion; no Docker build/run or sudo."""
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
from ergo_anthropic_proxy import (
    AnthropicSseTranslator,
    RequestTracker,
    anthropic_to_openai_request,
    check_input_length,
    openai_to_anthropic_response,
    rewrite_models_response,
)
from ergo_config import (
    HOST_OCTET,
    LOCK,
    ROLES,
    ROOT,
    check_model,
    check_packed,
    check_settings,
    expected_provenance,
    gid_index,
    header,
    read_env,
    render_fleet_conf,
    ring_links,
)


class Configuration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = read_env()
        cls.composes = {}
        for role in ROLES:
            # `config` only parses local files; does not connect to a Docker daemon.
            cls.composes[role] = json.loads(subprocess.check_output(
                ['docker', 'compose', '--profile', role, 'config', '--format', 'json'],
                cwd=ROOT,
                text=True,
            ))

    def test_profiles_and_runtime_contract(self):
        for rank, role in enumerate(ROLES):
            services = self.composes[role]['services']
            self.assertEqual(set(services), {role})
            service = services[role]
            env = service['environment']
            check_settings(env)
            self.assertEqual(env['NODE_RANK'], str(rank))
            self.assertEqual(env['HOST_IP'], self.env[f'{role.upper()}_NODE_IP'])
            self.assertEqual(env['MODEL_PATH'], self.env['MODEL_CONTAINER_PATH'])
            self.assertEqual(env['PACKED_DIR'], '/packed')
            self.assertEqual(env['STATE_PATH'], '/state')
            self.assertEqual(service['network_mode'], 'host')
            self.assertEqual(service['ipc'], 'host')
            self.assertEqual(service['pull_policy'], 'build')
            self.assertEqual(service['entrypoint'], ['bash', '/opt/llm/entrypoint.sh'])
            mounts = {m['target']: m for m in service['volumes']}
            for target in (env['MODEL_PATH'], '/packed'):
                self.assertTrue(mounts[target]['read_only'])
                self.assertFalse(mounts[target]['bind']['create_host_path'])
            if rank:
                self.assertTrue(service['healthcheck']['disable'])
            else:
                self.assertNotIn('healthcheck', service)  # inherits image healthcheck
            build = service['build']
            self.assertEqual((Path(build['context']) / build['dockerfile']).resolve(), ROOT / 'Dockerfile.ergo')
            for path in build['additional_contexts'].values():
                self.assertTrue(Path(path).is_dir())

    def test_ring_links_and_fleet_conf_match_cables_at_both_ends(self):
        edges = {}
        for rank in range(4):
            links = ring_links(rank)
            previous, following = (rank - 1) % 4, (rank + 1) % 4
            self.assertEqual([peer for _, peer in links], [following, following, previous, previous])
            for subnet, peer in links:
                edges.setdefault(subnet, []).append((rank, peer))
        self.assertEqual(set(edges), set(range(8)))
        for ends in edges.values():
            self.assertEqual(len(ends), 2)
            self.assertEqual(ends[0], ends[1][::-1])

        conf_text = render_fleet_conf(self.env, gid='3')
        conf = {}
        for line in conf_text.splitlines():
            line = line.strip()
            if line and not line.startswith('#'):
                k, v = line.split('=', 1)
                conf[k] = v
        self.assertEqual(conf['GID_INDEX'], '3')
        self.assertEqual(conf['NEXT_DEV0'], 'rocep1s0f0')
        self.assertEqual(conf['NEXT_DEV1'], 'roceP2p1s0f0')
        self.assertEqual(conf['PREV_DEV0'], 'rocep1s0f1')
        self.assertEqual(conf['PREV_DEV1'], 'roceP2p1s0f1')
        # Verify each rank r's NEXT_IP{0,1} shares a /24 subnet with rank (r+1)%4's PREV_IP{0,1}.
        for r in range(4):
            nxt = (r + 1) % 4
            for d in (0, 1):
                src = conf[f'RANK{r}_NEXT_IP{d}']
                dst = conf[f'RANK{nxt}_PREV_IP{d}']
                self.assertEqual(src.rsplit('.', 1)[0], dst.rsplit('.', 1)[0])
                self.assertEqual(int(src.rsplit('.', 1)[1]), HOST_OCTET[r])
                self.assertEqual(int(dst.rsplit('.', 1)[1]), HOST_OCTET[nxt])

    def test_reject_invalid_settings(self):
        check_settings(self.env)
        for key, value in [
            ('NNODES', '3'),
            ('WORKER3_NODE_IP', self.env['HEAD_NODE_IP']),
            ('MODEL_REVISION', 'main'),
            ('ROCE_ADDR_RANGE', '192.0.2.0/24'),
            ('KV_PAGES', '32768'),
            ('PREFILL_CHUNK', '500'),
            ('MAX_CONC', '8'),
            ('MAX_MODEL_LEN', str(int(self.env.get('KV_PAGES', '12288')) * 64 + 1)),
            ('MAX_MODEL_LEN', '512'),
            ('USE_DSPARK', 'maybe'),
            ('ERGOFRONT_PORT', self.env['HOST_PORT']),
            ('IPC_PORT', self.env['HOST_PORT']),
            ('ERGO_UID', '0'),
            ('ERGO_GID', '0'),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_settings(dict(self.env, **{key: value}))

    def test_dockerfile_pins_and_upstream_binaries(self):
        upstream = ROOT / '.cache/ergo-tp4/upstream'
        dockerfile = (ROOT / 'Dockerfile.ergo').read_text()
        self.assertIn('@sha256:', dockerfile)
        self.assertNotIn('python3-minimal', dockerfile)
        self.assertIn("python3 -S -c 'import argparse, hashlib, ipaddress, json, struct'", dockerfile)
        for rel_path, expected in LOCK['upstream']['binaries'].items():
            path = upstream / rel_path
            self.assertTrue(path.is_file(), rel_path)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected)

    def test_public_docs_have_no_concrete_ips_or_site_hostnames(self):
        ip_re = re.compile(r'\b(?:\d{1,3}\.){3}\d{1,3}\b')
        host_re = re.compile(r'\bspark-[0-9a-f]{4}\b', re.IGNORECASE)
        for name in ('.env.example', 'README.md'):
            text = (ROOT / name).read_text()
            self.assertIsNone(ip_re.search(text), f'Unexpected IPv4 in {name}')
            self.assertIsNone(host_re.search(text), f'Unexpected site hostname in {name}')

    def test_reject_truncated_safetensors_and_foreign_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t = root / 'tiny.safetensors'
            meta = json.dumps({'a': {'dtype': 'U8', 'shape': [4], 'data_offsets': [0, 4]}}).encode()
            data = struct.pack('<Q', len(meta)) + meta + b'abcd'
            t.write_bytes(data)
            self.assertIn('a', header(t))
            t.write_bytes(data[:-1])
            with self.assertRaises(ValueError):
                header(t)
            (root / 'config.json').write_text('{}')
            with self.assertRaises(ValueError):
                check_model(root)

    def test_packed_rank_and_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'rank2.e3w').write_bytes(b'ERGO_TEST_SHARD')
            receipt = root / 'provenance-r2.json'
            receipt.write_text(json.dumps(expected_provenance(use_dspark=True)))
            check_packed(root, 2, use_dspark=True)
            with self.assertRaises(FileNotFoundError):
                check_packed(root, 0, use_dspark=True)
            with self.assertRaises(ValueError):
                check_packed(root, 2, use_dspark=False)
            receipt.write_text('{}')
            with self.assertRaises(ValueError):
                check_packed(root, 2, use_dspark=True)

    def test_gid_discovery_and_bad_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for hca in ('roce0', 'roce1'):
                port = root / hca / 'ports/1'
                for sub in ('gids', 'gid_attrs/types'):
                    (port / sub).mkdir(parents=True)
                (port / 'state').write_text('4: ACTIVE\n')
                for idx, gid, kind in [
                    ('0', 'fe80::1', 'RoCE v2'),
                    ('3', '::ffff:192.0.2.1', 'RoCE v1'),
                    ('5', '::ffff:192.0.2.1', 'RoCE v2'),
                ]:
                    (port / 'gids' / idx).write_text(gid)
                    (port / 'gid_attrs/types' / idx).write_text(kind)
            self.assertEqual(gid_index('=roce0,roce1', sysfs=root), '5')
            with self.assertRaises(ValueError):
                gid_index('roce0,roce1', '3', sysfs=root)
            (root / 'roce1/ports/1/state').write_text('2: INIT')
            with self.assertRaises(ValueError):
                gid_index('roce0,roce1', sysfs=root)

    def test_anthropic_proxy_tool_results_and_reminders(self):
        oai = anthropic_to_openai_request({
            'model': 'ergo-uncensored-janght3',
            'max_tokens': 1024,
            'stream': True,
            'thinking': {'type': 'adaptive'},
            'system': [
                {'type': 'text', 'text': 'Line A.'},
                {'type': 'text', 'text': 'Line B.'},
            ],
            'tools': [
                {'name': 'Bash', 'description': 'Run cmd', 'input_schema': {'type': 'object', 'properties': {}}},
                {'name': 'web_search', 'type': 'web_search_20250305'},
            ],
            'messages': [
                {'role': 'user', 'content': [{'type': 'text', 'text': 'Review PR.'}]},
                {'role': 'assistant', 'content': [
                    {'type': 'thinking', 'thinking': 'Plan.'},
                    {'type': 'tool_use', 'id': 't1', 'name': 'Bash', 'input': {'cmd': 'a'}},
                    {'type': 'tool_use', 'id': 't2', 'name': 'Bash', 'input': {'cmd': 'b'}},
                ]},
                {'role': 'user', 'content': [
                    # Deliberately reversed order vs assistant tool_use order
                    {'type': 'tool_result', 'tool_use_id': 't2', 'content': 'OUT_2'},
                    {'type': 'tool_result', 'tool_use_id': 't1', 'content': [{'type': 'text', 'text': 'OUT_1'}]},
                    {'type': 'text', 'text': '<system-reminder>Keep reviewing.</system-reminder>'},
                ]},
            ],
        })
        self.assertTrue(oai['enable_thinking'])
        self.assertEqual(len(oai['tools']), 1)
        self.assertEqual(oai['messages'][0], {'role': 'system', 'content': 'Line A.\n\nLine B.'})
        # Tool results must be reordered to match t1, t2 and <system-reminder> folded without a User turn.
        self.assertEqual([m['role'] for m in oai['messages']], ['system', 'user', 'assistant', 'tool', 'tool'])
        self.assertEqual(oai['messages'][3], {'role': 'tool', 'tool_call_id': 't1', 'content': 'OUT_1'})
        self.assertEqual(
            oai['messages'][4],
            {'role': 'tool', 'tool_call_id': 't2', 'content': 'OUT_2\n\n<system-reminder>Keep reviewing.</system-reminder>'},
        )

    def test_anthropic_proxy_unique_ids_and_empty_error(self):
        # 0-token empty response must fail closed with HTTP 502, never 200 end_turn.
        status, err = openai_to_anthropic_response({
            'choices': [{'message': {'content': ''}, 'finish_reason': 'stop'}],
            'usage': {'prompt_tokens': 100, 'completion_tokens': 0},
        })
        self.assertEqual(status, 502)
        self.assertEqual(err['type'], 'error')

        # Unique tool_use IDs across repeated responses.
        ids = set()
        for _ in range(3):
            st, body = openai_to_anthropic_response({
                'model': 'ergo-uncensored-janght3',
                'choices': [{
                    'message': {
                        'content': '',
                        'tool_calls': [{'id': 'call_0', 'type': 'function', 'function': {'name': 'ping', 'arguments': '{"h":"a"}'}}],
                    },
                    'finish_reason': 'tool_calls',
                }],
                'usage': {'prompt_tokens': 20, 'completion_tokens': 10},
            })
            self.assertEqual(st, 200)
            self.assertEqual(body['stop_reason'], 'tool_use')
            ids.add(body['content'][0]['id'])
        self.assertEqual(len(ids), 3)

        # Streaming: empty 0-token upstream returns ok=False.
        tr_empty = AnthropicSseTranslator('ergo-uncensored-janght3')
        tr_empty.feed_line(b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":50,"completion_tokens":0}}\n')
        tr_empty.feed_line(b'data: [DONE]\n')
        ok, payload = tr_empty.finalize()
        self.assertFalse(ok)
        self.assertEqual(payload['type'], 'error')

        # Streaming: truncated mid-stream emits SSE error event, not end_turn.
        tr_trunc = AnthropicSseTranslator('ergo-uncensored-janght3')
        frames = tr_trunc.feed_line(b'data: {"choices":[{"delta":{"content":"hi"},"finish_reason":null}]}\n')
        self.assertTrue(any(b'event: message_start' in f for f in frames))
        ok, tail = tr_trunc.finalize()
        self.assertTrue(ok)
        self.assertTrue(any(b'event: error' in f for f in tail))
        self.assertFalse(any(b'end_turn' in f for f in tail))

    def test_entrypoint_log_timestamp_format(self):
        script = (ROOT / 'scripts/entrypoint.sh').read_text()
        self.assertIn('ERGO_LOG_TIMESTAMPS', script)
        out = subprocess.check_output(
            ['bash', '-c', r'''
exec > >(python3 -S -u -c '
import datetime, signal, sys
signal.signal(signal.SIGTERM, signal.SIG_IGN)
signal.signal(signal.SIGINT, signal.SIG_IGN)
out = sys.stdout.buffer
for line in sys.stdin.buffer:
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z "
    out.write(ts.encode("ascii") + line)
    out.flush()
') 2>&1
echo "hello stdout"
echo "hello stderr" >&2
'''],
            text=True,
        )
        lines = out.strip().splitlines()
        self.assertEqual(len(lines), 2)
        ts_re = re.compile(r'^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z ')
        for line in lines:
            self.assertRegex(line, ts_re)

    def test_rewrite_models_max_model_len_and_oom_score_adj(self):
        raw = json.dumps({
            'object': 'list',
            'data': [{'id': 'ergo-uncensored-janght3', 'max_model_len': 1048576}],
        }).encode()
        clamped = json.loads(rewrite_models_response(raw, 524288).decode())
        self.assertEqual(clamped['data'][0]['max_model_len'], 524288)
        unchanged = json.loads(rewrite_models_response(raw, 2097152).decode())
        self.assertEqual(unchanged['data'][0]['max_model_len'], 1048576)
        for role in ROLES:
            svc = self.composes[role]['services'][role]
            self.assertEqual(svc['oom_score_adj'], -250)
            self.assertEqual(svc['user'], f"{self.env.get('ERGO_UID', '61234')}:{self.env.get('ERGO_GID', '61234')}")

    def test_dropped_tool_call_detection(self):
        # Normal non-tool Japanese/English response: completion_tokens ~= visible_deltas -> end_turn.
        tr_ok = AnthropicSseTranslator('ergo-uncensored-janght3', tools_enabled=True)
        for tok in ('Hi', ' there', '!'):
            tr_ok.feed_line(
                ('data: ' + json.dumps({'choices': [{'delta': {'content': tok}, 'finish_reason': None}]}) + '\n').encode()
            )
        tr_ok.feed_line(b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":100,"completion_tokens":5}}\n')
        tr_ok.feed_line(b'data: [DONE]\n')
        ok, tail = tr_ok.finalize()
        self.assertTrue(ok)
        self.assertTrue(any(b'"stop_reason":"end_turn"' in f for f in tail))

        # Silently dropped malformed <ctrl3>...<ctrl4> tool call: 250 hidden tokens -> SSE error!
        tr_drop = AnthropicSseTranslator('ergo-uncensored-janght3', tools_enabled=True)
        for tok in ('Checking', ' file', '.'):
            tr_drop.feed_line(
                ('data: ' + json.dumps({'choices': [{'delta': {'content': tok}, 'finish_reason': None}]}) + '\n').encode()
            )
        tr_drop.feed_line(b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":100,"completion_tokens":253}}\n')
        tr_drop.feed_line(b'data: [DONE]\n')
        ok, tail = tr_drop.finalize()
        self.assertTrue(ok)
        self.assertTrue(any(b'event: error' in f for f in tail))
        self.assertFalse(any(b'end_turn' in f for f in tail))

    def test_egress_firewall_render_contract(self):
        out = subprocess.check_output(['bash', 'scripts/egress-firewall.sh', 'render'], cwd=ROOT, text=True)
        uid = self.env.get('ERGO_UID', '61234')
        self.assertIn(f'meta skuid != {uid} accept', out)
        self.assertIn('oifname "lo" accept', out)
        for iface in self.env['ROCE_IF_NAME'].split(','):
            self.assertIn(f'"{iface.strip()}"', out)
        self.assertIn('ct state established,related accept', out)
        self.assertIn('counter drop', out)
        self.assertIsNone(re.search(r'\b(?:\d{1,3}\.){3}\d{1,3}\b', out))

    def test_request_tracker_status_formatting(self):
        tr = RequestTracker(max_conc=4)
        self.assertIn('in_flight=0 (max_conc=4, queued=0)', tr.format_status())
        ids = [tr.begin() for _ in range(6)]
        tr.mark_streaming(ids[0])
        tr.mark_streaming(ids[1])
        line = tr.format_status()
        self.assertIn('in_flight=6', line)
        self.assertIn('queued>=2', line)
        self.assertIn('wait_or_pf=4', line)
        self.assertIn('streaming=2', line)
        tr.end(ids[0], ok=True)
        tr.end(ids[1], ok=False)
        snap = tr.snapshot()
        self.assertEqual(snap['in_flight'], 4)
        self.assertEqual(snap['queued_min'], 0)
        self.assertEqual(snap['total_ok'], 1)
        self.assertEqual(snap['total_err'], 1)

    def test_max_model_len_input_limit_gate(self):
        small_req = {'messages': [{'role': 'user', 'content': 'hello world'}]}
        ok, est = check_input_length(small_req, 524288)
        self.assertTrue(ok)
        self.assertLess(est, 100)

        huge_req = {'messages': [{'role': 'user', 'content': 'x' * 5000}]}
        ok_over, est_over = check_input_length(huge_req, 1024)
        self.assertFalse(ok_over)
        self.assertGreater(est_over, 1024)
        ok_under, _ = check_input_length(huge_req, 2048)
        self.assertTrue(ok_under)

        # Output-only fields like max_tokens do not push a small input over the limit.
        small_with_meta = {'messages': [{'role': 'user', 'content': 'hi'}], 'max_tokens': 32000}
        ok_meta, est_meta = check_input_length(small_with_meta, 64)
        self.assertTrue(ok_meta)
        self.assertLess(est_meta, 64)

    def test_thinking_delta_coalescing(self):
        now = [100.0]
        tr = AnthropicSseTranslator(
            'ergo-uncensored-janght3',
            tools_enabled=True,
            thinking_coalesce_chars=64,
            thinking_coalesce_seconds=5.0,
            clock=lambda: now[0],
        )
        all_frames = []
        # 1st token immediately emits message_start + content_block_start, but buffers thinking text.
        first = tr.feed_line(b'data: {"choices":[{"delta":{"reasoning_content":"abcd"},"finish_reason":null}]}\n')
        all_frames.extend(first)
        self.assertTrue(any(b'event: message_start' in f for f in first))
        self.assertTrue(any(b'event: content_block_start' in f for f in first))
        self.assertFalse(any(b'"thinking_delta"' in f for f in first))

        # Feed 31 more 4-char tokens (total 128 chars -> 2 char-threshold flushes of 64 chars each).
        for _ in range(31):
            all_frames.extend(
                tr.feed_line(b'data: {"choices":[{"delta":{"reasoning_content":"abcd"},"finish_reason":null}]}\n')
            )
        # Feed 2 more tokens (8 chars), advance clock by 5.1s, feed 1 more token (4 chars) -> time-based flush.
        for _ in range(2):
            all_frames.extend(
                tr.feed_line(b'data: {"choices":[{"delta":{"reasoning_content":"efgh"},"finish_reason":null}]}\n')
            )
        now[0] += 5.1
        all_frames.extend(
            tr.feed_line(b'data: {"choices":[{"delta":{"reasoning_content":"ijkl"},"finish_reason":null}]}\n')
        )
        # Feed 1 trailing thinking token, then transition to text -> flushes remainder before content_block_stop.
        all_frames.extend(
            tr.feed_line(b'data: {"choices":[{"delta":{"reasoning_content":"tail"},"finish_reason":null}]}\n')
        )
        all_frames.extend(
            tr.feed_line(b'data: {"choices":[{"delta":{"content":"Done."},"finish_reason":null}]}\n')
        )
        all_frames.extend(
            tr.feed_line(b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":50,"completion_tokens":37}}\n')
        )
        all_frames.extend(tr.feed_line(b'data: [DONE]\n'))
        ok, tail = tr.finalize()
        self.assertTrue(ok)
        all_frames.extend(tail)

        thinking_chunks = []
        for frame in all_frames:
            if b'"thinking_delta"' in frame:
                data_line = [ln for ln in frame.splitlines() if ln.startswith(b'data: ')][0]
                thinking_chunks.append(json.loads(data_line[6:].decode())['delta']['thinking'])

        # 36 raw tokens coalesced into 4 thinking_delta frames without losing a single character.
        self.assertEqual(len(thinking_chunks), 4)
        self.assertEqual(''.join(thinking_chunks), 'abcd' * 32 + 'efgh' * 2 + 'ijkl' + 'tail')
        # visible_deltas still counts raw upstream tokens (36 thinking + 1 text = 37) for dropped-tool check.
        self.assertEqual(tr.visible_deltas, 37)
        self.assertTrue(any(b'"stop_reason":"end_turn"' in f for f in all_frames))


if __name__ == '__main__':
    unittest.main(verbosity=2)
