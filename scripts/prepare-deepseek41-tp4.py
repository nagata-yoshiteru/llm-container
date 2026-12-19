#!/usr/bin/env python3
"""Stage the pinned dsgb10 source and io_uring profile. Never invokes Docker/sudo/SSH."""
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
from urllib.request import urlopen

from deepseek41_config import ROOT, LOCK

CACHE = ROOT / '.cache/ds1214-tp4'


def tree_hash(root):
    digest = hashlib.sha256()
    for path in sorted(root.rglob('*')):
        if path.is_symlink():
            raise ValueError(f'{path}: unexpected symlink in build source')
        if '__pycache__' in path.parts or not path.is_file():
            continue
        digest.update(str(path.relative_to(root)).encode() + b'\0')
        digest.update(path.read_bytes())
    return digest.hexdigest()


def stage_source(destination, pin, expected_tree):
    cache = destination.parent
    cache.mkdir(parents=True, exist_ok=True)
    name = destination.name
    receipt = cache / f'{name}.json'
    if destination.exists():
        if (not receipt.exists() or json.loads(receipt.read_text()) != dict(pin, tree_sha256=expected_tree)
                or tree_hash(destination) != expected_tree):
            raise ValueError(f'{destination}: missing/different receipt or modified source; move it aside and rerun')
        print(f'Verified {name}: {pin["revision"]}')
        return
    url = f'https://codeload.github.com/{pin["repository"]}/tar.gz/{pin["revision"]}'
    data = urlopen(url, timeout=120).read()
    if hashlib.sha256(data).hexdigest() != pin['sha256']:
        raise ValueError(f'{name}: source archive checksum mismatch')
    temp = Path(tempfile.mkdtemp(prefix=f'.{name}-', dir=cache))
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as archive:
            for member in archive.getmembers():
                _, _, relative = member.name.partition('/')
                if not relative:
                    continue
                member.name = relative
                archive.extract(member, temp, filter='data')
        checksum = tree_hash(temp)
        if checksum != expected_tree:
            raise ValueError(f'{name}: extracted source checksum mismatch')
        temp.rename(destination)
        receipt.write_text(json.dumps(dict(pin, tree_sha256=checksum), indent=2) + '\n')
    finally:
        if temp.exists():
            shutil.rmtree(temp)


def stage_dmr(source, pin, patches):
    """Keep the base recipe intact for vision and verify the patched engine separately."""
    tag = f"pr{pin['pull_request']}-{pin['revision'][:8]}"
    destination = source.with_name(f'{source.name}-{tag}')
    diff = (patches / f"dmr-pr{pin['pull_request']}.patch").read_bytes()
    if hashlib.sha256(diff).hexdigest() != pin['sha256']:
        raise ValueError(f'{tag}: patch checksum mismatch')
    if destination.exists():
        if destination.is_symlink() or tree_hash(destination) != pin['tree_sha256']:
            raise ValueError(f'{destination}: modified patched source; move it aside and rerun')
    else:
        with tempfile.TemporaryDirectory(dir=source.parent, prefix=f'.{tag}-') as tmp:
            staged = Path(tmp) / 'src'
            shutil.copytree(source, staged, ignore=shutil.ignore_patterns('__pycache__'))
            subprocess.run(['patch', '--batch', '--forward', '--fuzz=0', '-p1'],
                           cwd=staged, input=diff, check=True)
            if tree_hash(staged) != pin['tree_sha256']:
                raise ValueError(f'{tag}: patched source checksum mismatch')
            staged.rename(destination)
    print(f'Verified {destination.name}: {pin["revision"]}')
    return destination


def seccomp():
    pin = LOCK['seccomp']
    path = CACHE / 'seccomp-io-uring.json'
    if not path.exists():
        url = (f'https://raw.githubusercontent.com/{pin["repository"]}/{pin["revision"]}'
               '/scripts/seccomp-io-uring.json')
        data = urlopen(url, timeout=60).read()
        if hashlib.sha256(data).hexdigest() != pin['sha256']:
            raise ValueError('seccomp download checksum mismatch')
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != pin['sha256']:
        raise ValueError(f'{path}: wrong io_uring profile')


if __name__ == '__main__':
    pin = LOCK['recipe']
    source = CACHE / f"upstream-{pin['revision'][:8]}"
    stage_source(source, pin, LOCK['source_tree_sha256'])
    stage_dmr(source, LOCK['dmr_patch'], ROOT / 'patches/deepseek41')
    seccomp()
    print('Build sources ready. No model download or Docker operation.')
