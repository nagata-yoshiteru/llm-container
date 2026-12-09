#!/usr/bin/env python3
"""Read-only Ergo TP=4 preflight. No Docker, sudo, SSH, GPU allocation or network changes."""
import argparse
import json
from pathlib import Path
import socket
import subprocess
import sys

from ergo_config import (
    HOST_OCTET,
    ROLES,
    ROOT,
    check_model,
    check_packed,
    check_settings,
    fabric_subnets,
    gid_index,
    read_env,
    ring_links,
)


def run(*args):
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT, timeout=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--role', choices=ROLES)
    parser.add_argument(
        '--network-only',
        action='store_true',
        help='check only settings and links; not startup readiness',
    )
    args = parser.parse_args()
    env = read_env()
    errors = []

    def check(label, action):
        try:
            result = action()
            print(f'OK: {label}' + (f': {result}' if result is not None else ''))
            return result
        except Exception as exc:
            errors.append(label)
            print(f'FAIL: {label}: {exc}')
            return None

    check('settings', lambda: check_settings(env))
    print(f'host: {socket.gethostname()}')
    check('GPU', lambda: run('nvidia-smi', '--query-gpu=name,driver_version', '--format=csv,noheader').strip())
    addresses = json.loads(run('ip', '-j', '-4', 'addr', 'show'))
    local = {item['local'] for interface in addresses for item in interface.get('addr_info', [])}
    roles = [role for role in ROLES if env[f'{role.upper()}_NODE_IP'] in local]
    if len(roles) != 1 or (args.role and roles != [args.role]):
        print('FAIL: local management IP does not match the chosen role; check DHCP and .env')
        return 1
    role, rank = roles[0], ROLES.index(roles[0])
    print(f'role: {role}, rank: {rank}')
    for peer in ROLES:
        if peer != role:
            check(
                f'management {peer}',
                lambda p=peer: run('ping', '-c', '1', '-W', '2', env[f'{p.upper()}_NODE_IP']).splitlines()[-1],
            )
    interfaces = [x.strip() for x in env['ROCE_IF_NAME'].split(',') if x.strip()]
    # Ordered f0 root0/root1, f1 root0/root1; verify both subnet and peer identity.
    if len(interfaces) != 4:
        print('FAIL: expected four RoCE interfaces')
        return 1
    subnets = fabric_subnets(env)
    for interface, (subnet, peer_rank) in zip(interfaces, ring_links(rank)):
        own_ip = str(subnets[subnet][HOST_OCTET[rank]])
        peer_ip = str(subnets[subnet][HOST_OCTET[peer_rank]])

        def link(interface=interface, own_ip=own_ip, peer_ip=peer_ip):
            info = next(x for x in addresses if x['ifname'] == interface)
            ipv4 = [(x['local'], x['prefixlen']) for x in info['addr_info']]
            if ipv4 != [(own_ip, 24)] or info['mtu'] != 9000:
                raise ValueError(f'Expected one /24 IP and MTU 9000; got {ipv4}, MTU={info["mtu"]}')
            run('ping', '-M', 'do', '-c', '1', '-W', '2', '-s', '8972', '-I', interface, peer_ip)
            return f'{peer_ip}, 9000-byte DF ping'

        check(interface, link)
    check('RoCEv2 GID', lambda: gid_index(env['IB_HCA_NAME'], env.get('ROCE_GID_INDEX', '')))
    if not args.network_only:
        use_dspark = env.get('USE_DSPARK', '1') == '1'
        check(
            'checkpoint (135 shards + dspark)' if use_dspark else 'checkpoint (135 shards)',
            lambda: check_model(ROOT / env['MODEL_PATH'], check_shards=True, check_dspark=use_dspark) and 'complete',
        )
        check(
            f'local packed shard (rank{rank}.e3w)',
            lambda: check_packed(ROOT / env['PACKED_PATH'], rank, use_dspark=use_dspark).name,
        )

        def memory():
            mem = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
            available = int(mem['MemAvailable'].split()[0]) / 1024**2
            if available < 110:
                raise ValueError(
                    f'MemAvailable={available:.1f} GiB; stop old model workloads before startup '
                    f'(need ~110 GiB free for ~97.8 GiB weights + ~8.1 GiB 1M KV pool)'
                )
            return f'{available:.1f} GiB available'

        check('unified memory', memory)
    suffix = ' (network only; model readiness not checked)' if args.network_only else ''
    print(('FAIL' if errors else 'PASS') + suffix)
    return bool(errors)


if __name__ == '__main__':
    sys.exit(main())
