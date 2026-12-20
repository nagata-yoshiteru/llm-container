#!/usr/bin/env python3
"""Offline TP4 tests. No live .env, GPU, Docker, SSH or network probes."""
import hashlib
import json
from pathlib import Path
import re
import runpy
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import yaml

from deepseek41_config import (ROOT, LOCK, ROLES, ring_links, read_env, check_settings,
                               header, check_model, check_packed, gid_index, fleet, listen_addrs)


class Configuration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = read_env(ROOT / '.env.example')
        cls.env['NCCL_IB_ADDR_RANGE'] = '192.168.0.0/21'
        for rank, role in enumerate(ROLES):
            cls.env[f'{role.upper()}_NODE_IP'] = f'10.0.0.{rank+1}'

    def test_profiles_and_runtime_contract(self):
        compose = yaml.safe_load((ROOT / 'docker-compose.yml').read_text())
        rev = LOCK['recipe']['revision'][:8]
        pin = LOCK['dmr_patch']
        tag = f"{rev}-pr{pin['pull_request']}-{pin['revision'][:8]}"
        self.assertEqual(self.env['DS_IMAGE'], f'llm-dsgb10:1214-{tag}')
        self.assertEqual(self.env['VISION'], '1')
        for name, service in compose['services'].items():
            context = rev if name == 'vision' else tag
            self.assertEqual(service['build']['context'], f'./.cache/ds1214-tp4/upstream-{context}')
        for rank, role in enumerate(ROLES):
            service = compose['services'][role]
            self.assertEqual(service['profiles'], [role])
            raw = service['environment']
            self.assertEqual(raw['VISION'], '${VISION:-1}')
            self.assertNotIn('DSGB10_PF_W2_DMR', raw)
            self.assertEqual(raw['NODE_RANK'], str(rank))
            self.assertEqual('DS_API_KEY' in raw, rank == 0)
            env = {k: re.sub(r'\$\{(\w+)(?::[?-].*?)?\}', lambda x: self.env[x[1]], v)
                   for k, v in raw.items()}
            check_settings(env)
            self.assertEqual(service['network_mode'], 'host')
            self.assertEqual(service['user'], '${DS_UID:-61234}:${DS_GID:-61234}')
            self.assertEqual(service['cap_add'], ['IPC_LOCK'])
            self.assertFalse(service.get('privileged'))
            self.assertNotRegex(str(service['volumes']), r'docker\.sock|spark-attic|\.ssh')
            self.assertTrue(service['volumes'][0]['read_only'])
            self.assertEqual(service['volumes'][0]['target'], '/packed')
            self.assertFalse(service['volumes'][0]['bind']['create_host_path'])
            self.assertEqual('healthcheck' in service, rank == 0)
            self.assertIn('seccomp-io-uring.json', service['security_opt'][0])
        vision = compose['services']['vision']
        self.assertEqual(vision['image'], f'llm-dsgb10-vision:1214-{rev}')
        self.assertEqual(vision['build']['target'], 'vision')
        self.assertTrue(vision['volumes'][0]['read_only'])
        pack = compose['services']['pack']
        self.assertEqual(pack['command'], ['pack'])
        self.assertEqual(pack['network_mode'], 'none')
        self.assertTrue(pack['volumes'][0]['read_only'])
        self.assertEqual(pack['volumes'][1]['target'], '/packed')
        self.assertFalse(pack['volumes'][1].get('read_only'))

    def test_vision_default_and_opt_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / '.env'
            for line, expected in [('', '1'), ('VISION=', '1'), ('VISION=0', '0')]:
                path.write_text(line)
                self.assertEqual(read_env(path)['VISION'], expected)
        with self.assertRaisesRegex(ValueError, 'reserved for the vision encoder'):
            check_settings(dict(self.env, HOST_PORT='18950'))
        check_settings(dict(self.env, VISION='0', HOST_PORT='18950'))

    def test_fleet(self):
        conf = dict(line.split('=') for line in fleet(self.env, '5').splitlines())
        self.assertEqual(conf['GID_INDEX'], '5')
        for i, key in enumerate(('NEXT_DEV0', 'NEXT_DEV1', 'PREV_DEV0', 'PREV_DEV1')):
            self.assertEqual(conf[key], self.env['IB_HCA_NAME'].split(',')[i])
        for rank in range(4):
            self.assertEqual(conf[f'RANK{rank}_WEIGHTS'], f'/packed/rank{rank}.dsw')
            for rail in range(2):
                a = conf[f'RANK{rank}_NEXT_IP{rail}']
                b = conf[f'RANK{(rank+1)%4}_PREV_IP{rail}']
                self.assertEqual(a.rsplit('.', 1)[0], b.rsplit('.', 1)[0])
                self.assertNotEqual(a, b)
        self.assertEqual(conf['RANK0_NEXT_IP0'], '192.168.4.1')
        self.assertEqual(conf['RANK1_PREV_IP0'], '192.168.4.3')

    def test_ring_links_match_cables_at_both_ends(self):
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
        self.assertEqual(ring_links(3), [(0, 0), (1, 0), (6, 2), (7, 2)])

    def test_reject_wrong_settings(self):
        check_settings(self.env)
        for key, value in [('MODEL_REPO', 'Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw'),
                           ('MODEL_REVISION', 'main'), ('NNODES', '3'), ('TP_SIZE', '2'),
                           ('NCCL_IB_ADDR_RANGE', '192.168.0.0/24'), ('NCCL_IB_GID_INDEX', '300'),
                           ('WORKER2_NODE_IP', self.env['HEAD_NODE_IP']), ('HOST_PORT', '0'),
                           ('IB_HCA_NAME', 'a,b,c,c'), ('BIG_SLOTS', '17'), ('SLOTS', '2'),
                           ('DS_UID', '0'), ('DS_GID', '0'),
                           ('LISTEN_IFACES', 'bad iface'), ('EXTRA_LISTEN_IPS', '0.0.0.0')]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_settings(dict(self.env, **{key: value}))

    def test_cached_source_cannot_repin_itself(self):
        prep = runpy.run_path(str(ROOT / 'scripts/prepare-deepseek41-tp4.py'))
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'upstream'
            source.mkdir()
            (source / 'file').write_text('changed')
            receipt = dict(LOCK['recipe'], tree_sha256=prep['tree_hash'](source))
            source.with_suffix('.json').write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError, 'modified source'):
                prep['stage_source'](source, LOCK['recipe'], LOCK['source_tree_sha256'])

    def test_dmr_patch_pin(self):
        pin = LOCK['dmr_patch']
        diff = ROOT / 'patches/deepseek41' / f"dmr-pr{pin['pull_request']}.patch"
        self.assertEqual(hashlib.sha256(diff.read_bytes()).hexdigest(), pin['sha256'])

    def test_dmr_staging(self):
        prep = runpy.run_path(str(ROOT / 'scripts/prepare-deepseek41-tp4.py'))
        stage = prep['stage_dmr']
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'upstream'
            source.mkdir()
            (source / 'file').write_text('base\n')
            diff = root / 'dmr-pr40.patch'
            diff.write_bytes(b'--- a/file\n+++ b/file\n@@ -1 +1 @@\n-base\n+patched\n')
            pin = dict(LOCK['dmr_patch'], sha256=hashlib.sha256(diff.read_bytes()).hexdigest(),
                       tree_sha256=hashlib.sha256(b'file\0patched\n').hexdigest())
            with self.assertRaisesRegex(ValueError, 'patched source checksum'):
                stage(source, dict(pin, tree_sha256='0'*64), root)
            dest = stage(source, pin, root)
            self.assertEqual((source / 'file').read_text(), 'base\n')
            self.assertEqual((dest / 'file').read_text(), 'patched\n')
            self.assertEqual(stage(source, pin, root), dest)
            # A symlink could match the pinned bytes while leaving the build context.
            (dest / 'file').rename(root / 'outside')
            (dest / 'file').symlink_to(root / 'outside')
            with self.assertRaisesRegex(ValueError, 'unexpected symlink'):
                stage(source, pin, root)
            (dest / 'file').unlink()
            (dest / 'file').write_text('changed\n')
            with self.assertRaisesRegex(ValueError, 'modified patched source'):
                stage(source, pin, root)
            diff.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'patch checksum'):
                stage(source, pin, root)

    def test_pinned_recipe_arguments(self):
        source = ROOT / '.cache/ds1214-tp4' / ("upstream-" + LOCK['recipe']['revision'][:8])
        if not source.exists():
            self.skipTest('Run scripts/prepare-deepseek41-tp4.py to check upstream flags')
        seccomp = source.parent / 'seccomp-io-uring.json'
        self.assertEqual(hashlib.sha256(seccomp.read_bytes()).hexdigest(), LOCK['seccomp']['sha256'])
        entry = (ROOT / 'scripts/entrypoint.sh').read_text()
        args = entry[entry.index('source /opt/mia'):entry.index('if [[ $rank != 0')]
        with tempfile.TemporaryDirectory() as tmp:
            conf = Path(tmp) / 'fleet.conf'
            conf.write_text(fleet(self.env, '3'))
            args = args.replace('/opt/mia/scripts', str(source / 'scripts')).replace('/tmp/fleet.conf', str(conf))
            args += 'printf "%s\\n" "${engine[@]}" "${front_args[@]}" "guard=$DSGB10_MEMORY_GUARD"'
            cmd = subprocess.check_output(['bash', '-euc', args], text=True,
                env=dict(self.env, rank='0', HOME=tmp, VISION='0'))
            vision = subprocess.check_output(['bash', '-euc', args], text=True,
                env=dict(self.env, rank='0', HOME=tmp, VISION_HOST='remote', ATTIC='1'))
        self.assertIn('--vision-addr\n127.0.0.1:18950\n', vision)
        self.assertIn('--session-margin-gib\n4\n', vision)
        self.assertNotIn('--vision-addr', cmd)
        for flags in (cmd, vision):
            self.assertIn('guard=1\n', flags)
            self.assertIn('SPARK_ATTIC=0\n', flags)
            self.assertNotIn('SPARK_ATTIC_SOCK', flags)
            self.assertNotIn('SPARK_ATTIC_KEY_FILE', flags)
            self.assertNotIn('--listen', flags)
            self.assertIn('--max-tokens\n32768\n', flags)
        self.assertIn('--prefill-rows\n12288\n', cmd)
        self.assertIn('--session-margin-gib\n2\n', cmd)
        self.assertIn('DSGB10_CF_MLP=/opt/mia/cfmlp_cml.bin', cmd)
        self.assertNotIn('DSGB10_RING_DIRECT', cmd)
        self.assertNotIn('DSGB10_RING_RSBAL', cmd)
        self.assertIn('--encoding\n1214', cmd)
        self.assertIn('--model-name\n' + self.env['SERVED_MODEL_NAME'], cmd)
        self.assertIn('--tokenizer\n/packed/tokenizer.json', cmd)
        self.assertIn('--max-ctx\n1048576', cmd)
        self.assertIn('--slots\n8\n', cmd)
        self.assertIn('--big-slots\n8\n', cmd)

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

    @patch('deepseek41_config.check_hash')
    def test_packed_rank_and_provenance(self, check_hash):
        # Sparse files expose the real byte counts without allocating the weights.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / 'rank3.dsw'
            size, start = 77719715840, 831488
            with path.open('wb') as handle:
                handle.write(struct.pack('<8s6I4Q', b'DSGB10W1', 2, 4096, 3, 4, 1609, 512,
                                         4096, start, size - start, size))
                handle.truncate(size)
            for layer, rows in ((1, 384006168), (14, 384016682)):
                lo = rows * 3 // 4
                with (root / f'engram-l{layer}-r3of4.bin').open('wb') as handle:
                    handle.write(struct.pack('<6Q', 0x31344E4531565344, layer, lo, rows, rows, 264))
                    handle.truncate(4096 + (rows-lo) * 264)
            receipt = root / 'provenance-r3.json'
            receipt.write_text(json.dumps(dict(model=LOCK['model'], recipe=LOCK['recipe'], rank=3)))
            check_packed(root, 3)
            self.assertEqual(check_hash.call_count, 2)
            old, = LOCK['compatible_pack_recipes']
            self.assertEqual(old['revision'], '69c70358cf9db869623f98299aca9d4e7c4223a4')
            valid = dict(model=LOCK['model'], recipe=old, rank=3)
            receipt.write_text(json.dumps(valid))
            check_packed(root, 3)
            for bad in (dict(valid, rank=2), dict(valid, model={}),
                        dict(valid, recipe=dict(old, revision='main')),
                        dict(valid, recipe=dict(old, sha256='0' * 64))):
                receipt.write_text(json.dumps(bad))
                with self.assertRaisesRegex(ValueError, 'provenance'):
                    check_packed(root, 3)
            with self.assertRaises(FileNotFoundError):
                check_packed(root, 0)
            receipt.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'provenance'):
                check_packed(root, 3)
            with path.open('r+b') as handle:
                handle.truncate(size - 1)
            with self.assertRaisesRegex(ValueError, 'Incomplete DSW'):
                check_packed(root, 3)

    def test_kernel_default_and_explicit_kho(self):
        check_kho = runpy.run_path(str(ROOT / 'scripts/preflight-deepseek41.py'))['check_kho']
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / 'config'
            check_kho('quiet kho=off', config)
            with self.assertRaises(ValueError):
                check_kho('quiet', config)
            config.write_text('# CONFIG_KEXEC_HANDOVER_ENABLE_DEFAULT is not set\n')
            check_kho('quiet', config)
            with self.assertRaises(ValueError):
                check_kho('quiet kho=on', config)
            config.write_text('CONFIG_KEXEC_HANDOVER_ENABLE_DEFAULT=y\n')
            with self.assertRaises(ValueError):
                check_kho('quiet', config)
            check_kho('quiet kho=off', config)

    def test_gid_discovery_and_bad_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for hca in ('roce0', 'roce1'):
                port = root / hca / 'ports/1'
                for sub in ('gids', 'gid_attrs/types'):
                    (port / sub).mkdir(parents=True)
                (port / 'state').write_text('4: ACTIVE\n')
                for idx, gid, kind in [('0', 'fe80::1', 'RoCE v2'),
                                        ('3', '::ffff:192.0.2.1', 'RoCE v1'),
                                        ('5', '::ffff:192.0.2.1', 'RoCE v2')]:
                    (port / 'gids' / idx).write_text(gid)
                    (port / 'gid_attrs/types' / idx).write_text(kind)
            self.assertEqual(gid_index('=roce0,roce1', sysfs=root), '5')
            with self.assertRaises(ValueError):
                gid_index('roce0,roce1', '3', sysfs=root)
            with self.assertRaises(ValueError):
                gid_index('roce0,roce1', sysfs=root, expected=['wrong', 'wrong'])
            (root / 'roce1/ports/1/state').write_text('2: INIT')
            with self.assertRaises(ValueError):
                gid_index('roce0,roce1', sysfs=root)

    def test_listen_addrs_and_deduplication(self):
        env = dict(self.env, LISTEN_IFACES='tailscale0', EXTRA_LISTEN_IPS='10.0.0.1,100.64.0.9')
        addrs = listen_addrs(env, resolver=lambda iface: {'tailscale0': '100.64.0.5'}[iface])
        self.assertEqual(addrs, [
            '127.0.0.1:8910',
            '10.0.0.1:8910',
            '100.64.0.5:8910',
            '100.64.0.9:8910',
        ])
        with self.assertRaises(ValueError):
            listen_addrs(dict(self.env, EXTRA_LISTEN_IPS='0.0.0.0'))

    def test_egress_firewall_render_contract(self):
        out = subprocess.check_output(['bash', 'scripts/egress-firewall.sh', 'render'], cwd=ROOT, text=True)
        uid = self.env.get('DS_UID', '61234')
        self.assertIn('table inet llm_ds1214_egress', out)
        self.assertIn(f'meta skuid != {uid} accept', out)
        self.assertIn('oifname "lo" accept', out)
        for iface in self.env['ROCE_IF_NAME'].split(','):
            self.assertIn(f'"{iface.strip()}"', out)
        self.assertIn('ct state established,related accept', out)
        self.assertIn('counter drop', out)
        self.assertIsNone(re.search(r'\b(?:\d{1,3}\.){3}\d{1,3}\b', out))


if __name__ == '__main__':
    unittest.main(verbosity=2)
