"""Shared, stdlib-only checks and fleet.conf generator for Ergo TP=4 on 4x DGX Spark.

Safe to run with `python3 -S` before engine startup.
"""
import argparse
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = ROOT / 'patches/ergo/source-lock.json'
if not LOCK_PATH.exists():
    LOCK_PATH = Path('/opt/llm/source-lock.json')
LOCK = json.loads(LOCK_PATH.read_text())

ROLES = ('head', 'worker1', 'worker2', 'worker3')
TP_SIZE = len(ROLES)
# f0 reaches the next rank in the switchless 4-node ring.
# Matches the existing 4-Spark dual-PCI-domain cable layout.
F0_SUBNET = (4, 2, 6, 0)
HOST_OCTET = (1, 3, 2, 4)


def ring_links(rank):
    """Return (subnet octet, peer rank) in f0 then f1 PCI-domain order."""
    previous, following = (rank - 1) % TP_SIZE, (rank + 1) % TP_SIZE
    return [(base + domain, peer)
            for base, peer in ((F0_SUBNET[rank], following), (F0_SUBNET[previous], previous))
            for domain in (0, 1)]


def fabric_subnets(env):
    addr_range = env.get('ROCE_ADDR_RANGE') or env.get('NCCL_IB_ADDR_RANGE', '')
    network = ipaddress.IPv4Network(addr_range)
    if network.prefixlen != 21:
        raise ValueError('ROCE_ADDR_RANGE must be a /21 containing eight /24 subnets')
    return tuple(network.subnets(new_prefix=24))


def read_env(path=ROOT / '.env'):
    values = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        key, value = line.split('=', 1)
        if value[:1] in ('"', "'") and value[-1:] == value[:1]:
            value = value[1:-1]
        values[key] = value
    return values


def _parse_csv4(env, key):
    items = [item.strip() for item in env.get(key, '').split(',') if item.strip()]
    if len(items) != 4 or len(set(items)) != 4:
        raise ValueError(f'{key} must list 4 distinct names (f0 root0/root1, f1 root0/root1)')
    return items


def check_settings(env):
    if env.get('NNODES') != str(TP_SIZE):
        raise ValueError(f'NNODES must be {TP_SIZE} for this profile')
    for key in ('MODEL_REPO', 'MODEL_REVISION'):
        expected = LOCK['model']['repository' if key == 'MODEL_REPO' else 'revision']
        if env.get(key) != expected:
            raise ValueError(f'{key} does not match patches/ergo/source-lock.json')
    served = env.get('SERVED_MODEL_NAME', '').strip()
    if not served or any(ch.isspace() for ch in served):
        raise ValueError('SERVED_MODEL_NAME must be a non-empty identifier without whitespace')
    addresses = [ipaddress.IPv4Address(env[f'{role.upper()}_NODE_IP']) for role in ROLES]
    if len(set(addresses)) != TP_SIZE:
        raise ValueError('Four distinct management IPv4 addresses are required')
    fabric_subnets(env)
    _parse_csv4(env, 'ROCE_IF_NAME')
    _parse_csv4(env, 'IB_HCA_NAME')
    host_port = int(env.get('HOST_PORT', '8910'))
    ergofront_port = int(env.get('ERGOFRONT_PORT', '8911'))
    ipc_port = int(env.get('IPC_PORT', '18700'))
    ports = (host_port, ergofront_port, ipc_port)
    if any(not (1 <= p <= 65535) for p in ports) or len(set(ports)) != 3:
        raise ValueError('HOST_PORT, ERGOFRONT_PORT, and IPC_PORT must be distinct valid TCP ports')
    kv_pages = int(env.get('KV_PAGES', '12288'))
    if not 1024 <= kv_pages <= 16384:
        raise ValueError('KV_PAGES must be in 1024..16384 (16384 = 1,048,576 context tokens)')
    prefill_chunk = int(env.get('PREFILL_CHUNK', '8192'))
    if not (512 <= prefill_chunk <= 16384 and prefill_chunk % 256 == 0):
        raise ValueError('PREFILL_CHUNK must be a multiple of 256 in 512..16384')
    max_conc = int(env.get('MAX_CONC', '3'))
    if not 1 <= max_conc <= 4:
        raise ValueError('MAX_CONC must be in 1..4')
    kv_pool_tokens = kv_pages * 64
    max_model_len_raw = env.get('MAX_MODEL_LEN', '').strip()
    max_model_len = int(max_model_len_raw) if max_model_len_raw else min(524288, kv_pool_tokens)
    if not 1024 <= max_model_len <= kv_pool_tokens:
        raise ValueError(f'MAX_MODEL_LEN must be in 1024..{kv_pool_tokens} (KV_PAGES * 64)')
    use_dspark = env.get('USE_DSPARK', '1')
    if use_dspark not in ('0', '1'):
        raise ValueError('USE_DSPARK must be 0 or 1')
    for id_key in ('ERGO_UID', 'ERGO_GID'):
        if env.get(id_key, '').strip():
            val = int(env[id_key])
            if not 1000 <= val <= 65533:
                raise ValueError(f'{id_key} must be a dedicated non-root ID in 1000..65533')


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def header(path):
    path = Path(path)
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


def check_tokenizer(root):
    root = Path(root).resolve()
    tokenizer = root / 'tokenizer.json'
    if not tokenizer.is_file():
        raise ValueError(f'Missing tokenizer.json in {root}')
    pin = LOCK['model']
    if tokenizer.stat().st_size != pin['tokenizer_size']:
        raise ValueError(f'tokenizer.json size mismatch: expected {pin["tokenizer_size"]}')
    if sha256_file(tokenizer) != pin['tokenizer_sha256']:
        raise ValueError('tokenizer.json SHA-256 mismatch; fetch the pinned checkpoint')
    return tokenizer


def check_model(root, check_shards=True, check_dspark=True):
    root = Path(root).resolve()
    pin = LOCK['model']
    for filename, key in [('config.json', 'config_sha256'),
                          ('model.safetensors.index.json', 'index_sha256')]:
        path = root / filename
        if not path.is_file():
            raise ValueError(f'Missing {filename} in {root}')
        if hashlib.sha256(path.read_bytes()).hexdigest() != pin[key]:
            raise ValueError(f'{filename}: wrong model/revision or modified config; fetch the pinned checkpoint')
    check_tokenizer(root)
    config = json.loads((root / 'config.json').read_text())
    if check_shards:
        index = json.loads((root / 'model.safetensors.index.json').read_text())['weight_map']
        shards = set(index.values())
        if len(shards) != pin['num_shards']:
            raise ValueError(f'Expected {pin["num_shards"]} safetensors shards, found {len(shards)}')
        for shard in sorted(shards):
            path = (root / shard).resolve()
            if path.parent != root:
                raise ValueError('Shard outside checkpoint directory')
            tensors = header(path)
            if not {key for key, value in index.items() if value == shard} <= tensors.keys():
                raise ValueError(f'Index references missing tensors in {shard}')
    if check_dspark:
        dspark_cfg = root / 'dspark/config.json'
        dspark_weights = root / 'dspark/model.safetensors'
        if not dspark_cfg.is_file() or hashlib.sha256(dspark_cfg.read_bytes()).hexdigest() != pin['dspark_config_sha256']:
            raise ValueError('dspark/config.json missing or checksum mismatch')
        if not dspark_weights.is_file():
            raise ValueError('Missing dspark/model.safetensors')
        if dspark_weights.stat().st_size != pin['dspark_model_size']:
            raise ValueError(f'dspark/model.safetensors size mismatch: expected {pin["dspark_model_size"]}')
        header(dspark_weights)
    return config


def expected_provenance(use_dspark=True):
    return {
        'model': LOCK['model'],
        'upstream_revision': LOCK['upstream']['revision'],
        'ergo_pack_sha256': LOCK['upstream']['binaries']['bin/ergo_pack'],
        'use_dspark': bool(use_dspark),
    }


def check_packed(directory, rank, use_dspark=True):
    if rank not in range(TP_SIZE):
        raise ValueError(f'NODE_RANK must be in 0..{TP_SIZE - 1}')
    directory = Path(directory)
    shard = directory / f'rank{rank}.e3w'
    if not shard.is_file() or shard.stat().st_size == 0:
        raise FileNotFoundError(f'Missing or empty packed shard: {shard}')
    receipt_path = directory / f'provenance-r{rank}.json'
    if not receipt_path.is_file():
        raise FileNotFoundError(f'Missing packed provenance receipt: {receipt_path}')
    receipt = json.loads(receipt_path.read_text())
    if receipt != expected_provenance(use_dspark=use_dspark):
        raise ValueError('Packed .e3w provenance differs; re-pack from the pinned checkpoint/settings')
    return shard


def gid_index(hcas, override='', sysfs=Path('/sys/class/infiniband')):
    """Find a common RoCEv2 IPv4 GID; never assume that index 3 is always correct."""
    ports = []
    for hca in hcas.removeprefix('=').split(','):
        hca = hca.strip()
        if not hca or '/' in hca or ':' in hca:
            raise ValueError('Use exact HCA names without port suffixes')
        port = Path(sysfs) / hca / 'ports/1'
        if (port / 'state').read_text().strip() != '4: ACTIVE':
            raise ValueError(f'{hca} is not ACTIVE')
        ports.append(port)
    candidates = [override] if override else sorted(
        (p.name for p in (ports[0] / 'gids').iterdir() if p.name.isdigit()),
        key=int,
    )
    for idx in candidates:
        if not idx.isdigit():
            continue
        try:
            if all((port / 'gid_attrs/types' / idx).read_text().strip() == 'RoCE v2'
                   and ipaddress.IPv6Address((port / 'gids' / idx).read_text().strip()).ipv4_mapped
                   not in (None, ipaddress.IPv4Address('0.0.0.0')) for port in ports):
                return idx
        except (OSError, ValueError):
            continue
    raise ValueError('No common IPv4 RoCEv2 GID on the selected HCAs')


def render_fleet_conf(env, gid, weights_dir='/packed', state_dir='/state', bin_dir='/opt/ergo/bin'):
    """Render an ergospark-compatible fleet.conf from .env + discovered RoCEv2 GID."""
    hcas = _parse_csv4(env, 'IB_HCA_NAME')
    next_dev0, next_dev1, prev_dev0, prev_dev1 = hcas
    subnets = fabric_subnets(env)
    lines = [
        '# Auto-generated at container startup from .env + sysfs RoCEv2 GID',
        f'GID_INDEX={gid}',
        f'NEXT_DEV0={next_dev0}',
        f'NEXT_DEV1={next_dev1}',
        f'PREV_DEV0={prev_dev0}',
        f'PREV_DEV1={prev_dev1}',
        '',
        f'BIN_DIR={bin_dir}',
        f'LOG_DIR={state_dir}/logs',
        f'SERVICE_DIR={state_dir}/run',
        f'RING_LOCK={state_dir}/run/ring.lock',
        '',
    ]
    for rank, role in enumerate(ROLES):
        links = ring_links(rank)
        own_octet = HOST_OCTET[rank]
        next_ip0 = str(subnets[links[0][0]][own_octet])
        next_ip1 = str(subnets[links[1][0]][own_octet])
        prev_ip0 = str(subnets[links[2][0]][own_octet])
        prev_ip1 = str(subnets[links[3][0]][own_octet])
        mgmt_ip = str(ipaddress.IPv4Address(env[f'{role.upper()}_NODE_IP']))
        hostname = env.get(f'{role.upper()}_NODE_HOST', '').strip() or f'rk{rank}'
        lines.extend([
            f'RANK{rank}_NAME=rk{rank}',
            f'RANK{rank}_HOSTNAME={hostname}',
            f'RANK{rank}_SSH={mgmt_ip}',
            f'RANK{rank}_NEXT_IP0={next_ip0}',
            f'RANK{rank}_NEXT_IP1={next_ip1}',
            f'RANK{rank}_PREV_IP0={prev_ip0}',
            f'RANK{rank}_PREV_IP1={prev_ip1}',
            f'RANK{rank}_WEIGHTS={weights_dir}/rank{rank}.e3w',
            f'RANK{rank}_SPILL={state_dir}/spill',
            '',
        ])
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description='Validate Ergo TP4 runtime env and write fleet.conf.')
    parser.add_argument('--write-fleet', help='Output path for generated fleet.conf')
    args = parser.parse_args()
    check_settings(os.environ)
    rank = int(os.environ['NODE_RANK'])
    use_dspark = os.environ.get('USE_DSPARK', '1') == '1'
    check_packed(os.environ.get('PACKED_DIR', '/packed'), rank, use_dspark=use_dspark)
    if rank == 0:
        check_tokenizer(os.environ['MODEL_PATH'])
    gid = gid_index(os.environ['IB_HCA_NAME'], os.environ.get('ROCE_GID_INDEX', ''))
    if args.write_fleet:
        out = Path(args.write_fleet)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(render_fleet_conf(
            os.environ,
            gid,
            weights_dir=os.environ.get('PACKED_DIR', '/packed'),
            state_dir=os.environ.get('STATE_PATH', '/state'),
        ))
    # stdout is consumed by entrypoint.sh, so print only the GID index.
    print(gid)


if __name__ == '__main__':
    main()
