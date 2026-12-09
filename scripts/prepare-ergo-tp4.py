#!/usr/bin/env python3
"""Prepare pinned Ergo runtime binaries or pack this node's .e3w shard.

Never invokes Docker, sudo, or SSH.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
from urllib.request import urlopen

from ergo_config import (
    LOCK,
    ROLES,
    ROOT,
    check_model,
    check_packed,
    check_settings,
    expected_provenance,
    read_env,
    sha256_file,
)

CACHE = ROOT / '.cache/ergo-tp4'


def tree_hash(root):
    digest = hashlib.sha256()
    for path in sorted(Path(root).rglob('*')):
        if '__pycache__' in path.parts or not path.is_file():
            continue
        digest.update(str(path.relative_to(root)).encode() + b'\0')
        digest.update(path.read_bytes())
    return digest.hexdigest()


def verify_upstream_binaries(root):
    pin = LOCK['upstream']
    for rel_path, expected in pin['binaries'].items():
        path = root / rel_path
        if not path.is_file():
            raise ValueError(f'Missing upstream binary: {path}')
        if sha256_file(path) != expected:
            raise ValueError(f'Checksum mismatch for {rel_path}')
        path.chmod(0o755)
    lic = root / 'LICENSE'
    if not lic.is_file() or sha256_file(lic) != pin['license_sha256']:
        raise ValueError('Checksum mismatch for upstream LICENSE')


def sources():
    CACHE.mkdir(parents=True, exist_ok=True)
    pin = LOCK['upstream']
    destination, receipt = CACHE / 'upstream', CACHE / 'upstream.json'
    if destination.exists():
        expected_receipt = dict(pin, tree_sha256=tree_hash(destination))
        if not receipt.exists() or json.loads(receipt.read_text()) != expected_receipt:
            raise ValueError(f'{destination}: missing/different receipt or modified source; move it aside and rerun')
        verify_upstream_binaries(destination)
        print(f'Verified upstream: {pin["repository"]}@{pin["revision"]}')
        return destination

    url = f'https://codeload.github.com/{pin["repository"]}/tar.gz/{pin["revision"]}'
    data = urlopen(url, timeout=120).read()
    if hashlib.sha256(data).hexdigest() != pin['sha256']:
        raise ValueError('upstream: source archive checksum mismatch')

    temp = Path(tempfile.mkdtemp(prefix='.upstream-', dir=CACHE))
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as archive:
            for member in archive.getmembers():
                _, _, relative = member.name.partition('/')
                if not relative:
                    continue
                member.name = relative
                archive.extract(member, temp, filter='data')
        verify_upstream_binaries(temp)
        checksum = tree_hash(temp)
        temp.rename(destination)
        receipt.write_text(json.dumps(dict(pin, tree_sha256=checksum), indent=2) + '\n')
    finally:
        if temp.exists():
            shutil.rmtree(temp)
    print(f'Prepared upstream: {pin["repository"]}@{pin["revision"]}')
    print('Pinned upstream binaries ready; no weights downloaded and no containers started.')
    return destination


def pack(role):
    env = read_env()
    check_settings(env)
    use_dspark = env.get('USE_DSPARK', '1') == '1'
    model = ROOT / env['MODEL_PATH']
    destination = ROOT / env['PACKED_PATH']
    check_model(model, check_shards=True, check_dspark=use_dspark)

    rank = ROLES.index(role)
    destination.mkdir(parents=True, exist_ok=True)
    shard = destination / f'rank{rank}.e3w'
    receipt = destination / f'provenance-r{rank}.json'
    want_receipt = expected_provenance(use_dspark=use_dspark)

    if shard.exists():
        if not receipt.exists() or json.loads(receipt.read_text()) != want_receipt:
            raise ValueError('Existing packed shard has unknown/different provenance; move it aside or use a fresh PACKED_PATH')
        check_packed(destination, rank, use_dspark=use_dspark)
        print(f'{role}: packed shard already complete ({shard})')
        return

    upstream = sources()
    cmd = [
        str(upstream / 'bin/ergo_pack'),
        '--model-dir', str(model),
        '--out-dir', str(destination),
        '--rank', str(rank),
    ]
    if not use_dspark:
        cmd.append('--no-dspark')
    print(f'Packing {role} (rank {rank}) -> {shard} ...', flush=True)
    subprocess.run(cmd, check=True)
    receipt.write_text(json.dumps(want_receipt, indent=2) + '\n')
    check_packed(destination, rank, use_dspark=use_dspark)
    size_gib = shard.stat().st_size / 2**30
    print(f'{role}: packed {shard.name} ({size_gib:.2f} GiB) and verified provenance.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--pack',
        choices=ROLES,
        help='pack only this local node into PACKED_PATH/rank<r>.e3w',
    )
    args = parser.parse_args()
    if args.pack:
        pack(args.pack)
    else:
        sources()


if __name__ == '__main__':
    main()
