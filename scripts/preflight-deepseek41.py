#!/usr/bin/env python3
"""Read-only preflight. No Docker, sudo, SSH, GPU allocation or network changes."""
import argparse
import json
import platform
from pathlib import Path
import socket
import subprocess
import sys

from deepseek41_config import ROOT, ROLES, HOST_OCTET, fabric_subnets, ring_links, read_env, check_settings, check_packed, rank_gid


def run(*args):
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT, timeout=10)


def check_kho(cmdline, kernel_config):
    # Linux initializes kho_enable from CONFIG_KEXEC_HANDOVER_ENABLE_DEFAULT.
    # An explicit early boot parameter takes precedence over that default.
    args = [arg for arg in cmdline.split() if arg == 'kho' or arg.startswith('kho=')]
    if args:
        if args[-1].lower() in ('kho=off', 'kho=0', 'kho=no', 'kho=n'):
            return 'KHO disabled by boot argument'
        raise ValueError('KHO must be off; check /proc/cmdline')
    if kernel_config.is_file():
        flags = kernel_config.read_text().splitlines()
        if ('# CONFIG_KEXEC_HANDOVER_ENABLE_DEFAULT is not set' in flags or
                '# CONFIG_KEXEC_HANDOVER is not set' in flags):
            return 'KHO disabled by kernel default'
    raise ValueError('Cannot confirm KHO is disabled; check boot settings (kho=off)')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--role', choices=ROLES)
    parser.add_argument('--network-only', action='store_true', help='check only settings and links; not startup readiness')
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
    if errors:
        return 1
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
            check(f'management {peer}', lambda p=peer: run('ping', '-c', '1', '-W', '2', env[f'{p.upper()}_NODE_IP']).splitlines()[-1])
    interfaces = env['ROCE_IF_NAME'].split(',')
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
    check('RoCEv2 GID', lambda: rank_gid(env, rank))
    if not args.network_only:
        check('local DSW, Engram and tokenizer', lambda: check_packed(ROOT / env['PACKED_PATH'], rank))

        def seccomp():
            import hashlib
            from deepseek41_config import LOCK
            path = ROOT / '.cache/ds1214-tp4/seccomp-io-uring.json'
            if hashlib.sha256(path.read_bytes()).hexdigest() != LOCK['seccomp']['sha256']:
                raise ValueError('Unexpected seccomp profile')
        check('io_uring profile', seccomp)

        def kernel():
            status = check_kho(Path('/proc/cmdline').read_text(), Path('/boot') / f'config-{platform.release()}')
            disabled = Path('/proc/sys/kernel/io_uring_disabled')
            if disabled.exists() and disabled.read_text().strip() != '0':
                raise ValueError('io_uring restricted on this host')
            return status
        check('kernel', kernel)

        def memory():
            mem = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
            available = int(mem['MemAvailable'].split()[0]) / 1024**2
            if available < 110:
                raise ValueError(f'MemAvailable={available:.1f} GiB; stop old model workloads before startup (need ~110 GiB free)')
            return f'{available:.1f} GiB available; runtime margin still needs GPU validation'
        check('unified memory', memory)
    suffix = ' (network only; model readiness not checked)' if args.network_only else ''
    print(('FAIL' if errors else 'PASS') + suffix)
    return bool(errors)


if __name__ == '__main__':
    sys.exit(main())
