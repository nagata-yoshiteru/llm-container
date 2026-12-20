"""Shared, stdlib-only checks. Safe to run with python3 -S before engine imports."""
import hashlib
import ipaddress
import json
import os
import re
from pathlib import Path
import socket
import struct

ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = ROOT / 'patches/deepseek41/source-lock.json'
if not LOCK_PATH.exists():
    LOCK_PATH = Path('/opt/llm/source-lock.json')
LOCK = json.loads(LOCK_PATH.read_text())


ROLES = ('head', 'worker1', 'worker2', 'worker3')
TP_SIZE = len(ROLES)
# f0 reaches the next rank. Keep the existing 4-Spark cable order.
F0_SUBNET = (4, 2, 6, 0)
HOST_OCTET = (1, 3, 2, 4)


def ring_links(rank):
    """Return (subnet octet, peer rank) in f0 then f1 PCI-domain order."""
    previous, following = (rank - 1) % TP_SIZE, (rank + 1) % TP_SIZE
    return [(base + domain, peer)
            for base, peer in ((F0_SUBNET[rank], following), (F0_SUBNET[previous], previous))
            for domain in (0, 1)]


def fabric_subnets(env):
    network = ipaddress.IPv4Network(env['NCCL_IB_ADDR_RANGE'])
    if network.prefixlen != 21:
        raise ValueError('NCCL_IB_ADDR_RANGE must be a /21 containing eight /24 subnets')
    return tuple(network.subnets(new_prefix=24))


def csv_names(env, key):
    names = env[key].split(',')
    if len(names) != 4 or len(set(names)) != 4 or not all(
            re.fullmatch(r'[a-zA-Z0-9_.-]+', item) for item in names):
        raise ValueError(f'{key}: expected four distinct interface names')
    return names


def fleet(env, gid):
    if not str(gid).isdigit() or not 0 <= int(gid) <= 255:
        raise ValueError('Invalid IPv4 RoCEv2 GID index')
    addresses = [ipaddress.IPv4Address(env[role.upper() + '_NODE_IP']) for role in ROLES]
    if len(set(addresses)) != 4:
        raise ValueError('Four distinct management addresses required')
    subnets = fabric_subnets(env)
    csv_names(env, 'ROCE_IF_NAME')
    devices = csv_names(env, 'IB_HCA_NAME')
    directions = ('NEXT', 'NEXT', 'PREV', 'PREV')
    lines = [f'GID_INDEX={gid}']
    for i, device in enumerate(devices):
        lines.append(f'{directions[i]}_DEV{i % 2}={device}')
    for rank, role in enumerate(ROLES):
        prefix = f'RANK{rank}_'
        lines.append(f'{prefix}NAME={role}')
        for i, (subnet, _) in enumerate(ring_links(rank)):
            ip = subnets[subnet][HOST_OCTET[rank]]
            lines.append(f'{prefix}{directions[i]}_IP{i % 2}={ip}')
        lines.extend([
            f'{prefix}WEIGHTS=/packed/rank{rank}.dsw',
            f'{prefix}HASHMAP=/packed/engram_hashmap.bin',
            f'{prefix}ENGRAM=/packed',
            f'{prefix}SPILL=/state/spill',
        ])
    return '\n'.join(lines) + '\n'


def read_env(path=ROOT / '.env'):
    values = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        key, value = line.split('=', 1)
        if value[:1] in ('"', "'") and value[-1:] == value[:1]:
            value = value[1:-1]
        values[key] = value
    # Match Compose's ${VISION:-1} when preflight reads the host file directly.
    values['VISION'] = values.get('VISION') or '1'
    return values


def check_settings(env):
    for key in ('TP_SIZE', 'NNODES'):
        if env.get(key) != '4':
            raise ValueError(f'{key} must be 4')
    for key in ('MODEL_REPO', 'MODEL_REVISION'):
        expected = LOCK['model']['repository' if key == 'MODEL_REPO' else 'revision']
        if env.get(key) != expected:
            raise ValueError(f'{key} must match the pinned 1214 native checkpoint (EXL3 is incompatible)')
    if not re.fullmatch(r'[a-zA-Z0-9_./-]+', env['SERVED_MODEL_NAME']):
        raise ValueError('Invalid model name')
    if not 1 <= int(env['HOST_PORT']) <= 65535:
        raise ValueError('Invalid HOST_PORT')
    if env['MAX_CTX'] != '1048576' or not 1 <= int(env['BIG_SLOTS']) <= int(env['SLOTS']) <= 16:
        raise ValueError('Require MAX_CTX=1048576 and 1 <= BIG_SLOTS <= SLOTS <= 16')
    for key in ('THINKING', 'VISION'):
        if env[key] not in ('0', '1'):
            raise ValueError(f'{key} must be 0 or 1')
    if env['VISION'] == '1' and int(env['HOST_PORT']) == 18950:
        raise ValueError('Port 18950 is reserved for the vision encoder')
    for id_key in ('DS_UID', 'DS_GID'):
        raw_id = env.get(id_key, '').strip()
        if raw_id:
            val = int(raw_id)
            if not 1000 <= val <= 65533:
                raise ValueError(f'{id_key} must be a dedicated non-root ID in 1000..65533')
    for iface in _split_csv(env.get('LISTEN_IFACES', '')):
        if not re.fullmatch(r'[a-zA-Z0-9_.-]{1,15}', iface):
            raise ValueError(f'LISTEN_IFACES: invalid interface name: {iface}')
    for raw_ip in _split_csv(env.get('EXTRA_LISTEN_IPS', '')):
        ip = ipaddress.IPv4Address(raw_ip)
        if ip.is_unspecified:
            raise ValueError('EXTRA_LISTEN_IPS cannot contain 0.0.0.0 (dsfront refuses unspecified addresses)')
    fleet(env, env.get('NCCL_IB_GID_INDEX') or '0')


def _split_csv(value):
    return [item.strip() for item in value.split(',') if item.strip()]


def iface_ipv4(iface):
    """Resolve the IPv4 address bound to a Linux network interface using stdlib ioctl."""
    import fcntl
    SIOCGIFADDR = 0x8915
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        req = struct.pack('256s', iface.encode('ascii')[:15])
        try:
            res = fcntl.ioctl(sock.fileno(), SIOCGIFADDR, req)
        except OSError as exc:
            raise ValueError(f'Cannot resolve IPv4 address for interface {iface!r}: {exc}') from exc
    return socket.inet_ntoa(res[20:24])


def listen_addrs(env, resolver=iface_ipv4):
    """Return deduplicated IP:PORT listen addresses for dsfront (loopback, HEAD_NODE_IP, plus extras)."""
    port = int(env['HOST_PORT'])
    ips = ['127.0.0.1', str(ipaddress.IPv4Address(env['HEAD_NODE_IP']))]
    for iface in _split_csv(env.get('LISTEN_IFACES', '')):
        ip = str(ipaddress.IPv4Address(resolver(iface)))
        if ip == '0.0.0.0':
            raise ValueError(f'Interface {iface!r} resolved to unspecified address 0.0.0.0')
        if ip not in ips:
            ips.append(ip)
    for raw_ip in _split_csv(env.get('EXTRA_LISTEN_IPS', '')):
        ip = str(ipaddress.IPv4Address(raw_ip))
        if ip == '0.0.0.0':
            raise ValueError('EXTRA_LISTEN_IPS cannot contain 0.0.0.0')
        if ip not in ips:
            ips.append(ip)
    return [f'{ip}:{port}' for ip in ips]


def check_hash(path, key):
    if hashlib.sha256(path.read_bytes()).hexdigest() != LOCK['model'][key]:
        raise ValueError(f'{path}: unexpected checksum for pinned 1214 model')


def header(path):
    with path.open('rb') as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise ValueError(f'Truncated safetensors: {path}')
        length = struct.unpack('<Q', prefix)[0]
        if not 0 < length <= 64 * 1024 * 1024:
            raise ValueError(f'Invalid safetensors header: {path}')
        tensors = json.loads(handle.read(length))
    end = max(t['data_offsets'][1] for k, t in tensors.items() if k != '__metadata__')
    if path.stat().st_size != 8 + length + end:
        raise ValueError(f'Incomplete safetensors: {path}')
    return tensors


def check_model(root):
    root = Path(root).resolve()
    for filename, key in [('config.json', 'config_sha256'),
                          ('tokenizer.json', 'tokenizer_sha256'),
                          ('inference/config.json', 'inference_sha256'),
                          ('model.safetensors.index.json', 'index_sha256')]:
        check_hash(root / filename, key)
    config = json.loads((root / 'config.json').read_text())
    index = json.loads((root / 'model.safetensors.index.json').read_text())['weight_map']
    shards = set(index.values())
    if len(shards) != 48 or shards != {p.name for p in root.glob('*.safetensors')}:
        raise ValueError('Expected 48 native FP8/FP4 shards')
    for shard in sorted(shards):
        path = (root / shard).resolve()
        if path.parent != root:
            raise ValueError('Shard outside checkpoint directory')
        tensors = header(path)
        if not {key for key, value in index.items() if value == shard} <= tensors.keys():
            raise ValueError(f'Index references missing tensors in {shard}')
    for layer, rows in zip((1, 14), config['text_config']['engram_num_embeddings']):
        prefix = f'layers.{layer}.engram.embed.'
        if index[prefix + 'weight'] != index[prefix + 'scale']:
            raise ValueError('Engram weights/scales must share a shard')
        tensors = header(root / index[prefix + 'weight'])
        for suffix, dtype, width in [('weight', 'F8_E4M3', 256), ('scale', 'F8_E8M0', 8)]:
            t = tensors[prefix + suffix]
            if t['dtype'] != dtype or t['shape'] != [rows, width]:
                raise ValueError(f'Unexpected Engram format: {prefix}{suffix}')
    return config


def check_dsw(path, rank):
    with path.open('rb') as handle:
        magic, version, header_bytes, owner, world, tensors, entry_bytes, toc, start, data, size = (
            struct.unpack('<8s6I4Q', handle.read(64)))
    if (magic, version, header_bytes, owner, world, entry_bytes, toc) != (
            b'DSGB10W1', 2, 4096, rank, TP_SIZE, 512, 4096):
        raise ValueError(f'Wrong DSW format or rank: {path}')
    if (tensors != 1609 or size != 77719715840 or start != (toc + tensors * entry_bytes + 4095) // 4096 * 4096
            or start + data != size or path.stat().st_size != size):
        raise ValueError(f'Incomplete DSW: {path}')


def check_packed(directory, rank):
    if rank not in range(TP_SIZE):
        raise ValueError(f'NODE_RANK must be in 0..{TP_SIZE - 1}')
    directory = Path(directory)
    check_dsw(directory / f'rank{rank}.dsw', rank)
    check_hash(directory / 'engram_hashmap.bin', 'hashmap_sha256')
    check_hash(directory / 'tokenizer.json', 'tokenizer_sha256')
    for layer, rows in ((1, 384006168), (14, 384016682)):
        path = Path(directory) / f'engram-l{layer}-r{rank}of{TP_SIZE}.bin'
        lo, hi = rows * rank // TP_SIZE, rows * (rank + 1) // TP_SIZE
        with path.open('rb') as handle:
            actual = struct.unpack('<6Q', handle.read(48))
        if actual != (0x31344E4531565344, layer, lo, hi, rows, 264):
            raise ValueError(f'Wrong Engram rank/header: {path}')
        if path.stat().st_size != 4096 + (hi - lo) * 264:
            raise ValueError(f'Incomplete Engram pack: {path}')
    receipt = json.loads((Path(directory) / f'provenance-r{rank}.json').read_text())
    # Only the packer may differ. Older images bind-mount this file with a v1.2 lock.
    recipes = [LOCK['recipe'], *LOCK.get('compatible_pack_recipes', [])]
    if not any(receipt == dict(model=LOCK['model'], recipe=recipe, rank=rank) for recipe in recipes):
        raise ValueError('Pack provenance differs; prepare from the selected checkpoint')


def rank_gid(env, rank):
    subnets = fabric_subnets(env)
    expected = [subnets[subnet][HOST_OCTET[rank]] for subnet, _ in ring_links(rank)]
    return gid_index(env['IB_HCA_NAME'], env.get('NCCL_IB_GID_INDEX', ''), expected=expected)


def gid_index(hcas, override='', sysfs=Path('/sys/class/infiniband'), expected=None):
    """Find a common RoCEv2 IPv4 GID; never assume that index 3 is correct."""
    ports = []
    for hca in hcas.removeprefix('=').split(','):
        if not hca or '/' in hca or ':' in hca:
            raise ValueError('Use exact HCA names without port suffixes')
        port = sysfs / hca / 'ports/1'
        if (port / 'state').read_text().strip() != '4: ACTIVE':
            raise ValueError(f'{hca} is not ACTIVE')
        ports.append(port)
    candidates = [override] if override else sorted(p.name for p in (ports[0] / 'gids').iterdir())
    for idx in candidates:
        if not idx.isdigit():
            continue
        try:
            for index, port in enumerate(ports):
                if (port / 'gid_attrs/types' / idx).read_text().strip() != 'RoCE v2':
                    break
                ip = ipaddress.IPv6Address((port / 'gids' / idx).read_text().strip()).ipv4_mapped
                if ip is None or ip.is_unspecified or (expected is not None and ip != expected[index]):
                    break
            else:
                return idx
        except (OSError, ValueError):
            continue
    raise ValueError('No common IPv4 RoCEv2 GID on the selected HCAs')


def main():
    import sys
    env = os.environ
    check_settings(env)
    if sys.argv[1:] == ['listen-addrs']:
        for addr in listen_addrs(env):
            print(addr)
        return
    rank = int(env['NODE_RANK'])
    if rank not in range(TP_SIZE):
        raise ValueError('Invalid rank')
    directory = Path('/packed')
    if sys.argv[1:] == ['pack']:
        check_model('/checkpoint')
        return
    if sys.argv[1:] == ['receipt']:
        path = directory / f'provenance-r{rank}.json'
        path.write_text(json.dumps(dict(model=LOCK['model'], recipe=LOCK['recipe'], rank=rank)) + '\n')
    check_packed(directory, rank)
    if not sys.argv[1:]:
        gid = rank_gid(env, rank)
        Path('/tmp/fleet.conf').write_text(fleet(env, gid))


if __name__ == '__main__':
    main()
