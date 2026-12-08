"""Stage the pinned vLLM checkout and TP4 ring profiles on this Spark (no Docker)."""
import argparse
import getpass
import ipaddress
import json
from pathlib import Path
import socket
import subprocess
import tempfile

from deepseek41_config import LOCK, ROOT, ROLES, fabric_subnets, ring_links, check_model, gid_index, read_env


TAG = 'spark-ds41f-1120'
REVISION = 'd3d40d941f2752fea95aa770eb10d41b5ad5aa1a'
CHECKOUT = ROOT / '.cache' / TAG
# f0 connects each rank to the next rank, over both PCI domains.
PORTS = (('rocep1s0f0', 'roceP2p1s0f0'), ('rocep1s0f1', 'roceP2p1s0f1'))


def node_map(env):
    nodes = []
    subnets_by_index = fabric_subnets(env)
    hosts = [env.get(f'{role.upper()}_NODE_HOST', '').strip() for role in ROLES]
    if not all(hosts) or len(set(hosts)) != len(ROLES):
        raise ValueError('Set a distinct *_NODE_HOST in .env for each role')
    for rank, (name, role) in enumerate(zip(hosts, ROLES, strict=True)):
        links = ring_links(rank)
        f0_peer, f1_peer = links[0][1], links[2][1]
        hcas = PORTS[0] + PORTS[1]
        subnets = {hca: str(subnets_by_index[subnet])
                   for hca, (subnet, _) in zip(hcas, links, strict=True)}
        nodes.append({
            'name': name, 'rank': rank, 'head': rank == 0,
            'management_ip': str(ipaddress.IPv4Address(env[f'{role.upper()}_NODE_IP'])),
            'roce_peer_hcas': {str(f0_peer): list(PORTS[0]), str(f1_peer): list(PORTS[1])},
            'roce_subnets': subnets, 'roce_gid_index': 3,
        })
    return {'schema_version': 1, 'ssh_user': getpass.getuser(), 'nodes': nodes}


def verify_node(node, interface):
    links = json.loads(subprocess.check_output(['ip', '-j', '-4', 'addr', 'show', 'dev', interface]))
    if node['management_ip'] not in [a['local'] for a in links[0]['addr_info']]:
        raise SystemExit(f"Management IP on {interface} differs from .env")
    gid_index(','.join(node['roce_subnets']), '3')
    for hca, subnet in node['roce_subnets'].items():
        gid = Path('/sys/class/infiniband') / hca / 'ports/1/gids/3'
        address = ipaddress.IPv6Address(gid.read_text().strip()).ipv4_mapped
        if address not in ipaddress.IPv4Network(subnet):
            raise SystemExit(f'{hca} has GID {address}, expected {subnet}')


def write_config(name, data):
    target = CHECKOUT / 'config' / name
    with tempfile.NamedTemporaryFile(mode='w', dir=target.parent, delete=False) as f:
        json.dump(data, f, indent=2)
        f.write('\n')
    Path(f.name).replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage-only', action='store_true',
                        help='render local configs before cabling and checkpoint transfer finish')
    args = parser.parse_args()
    env = read_env()
    nodes = node_map(env)
    node = next((n for n in nodes['nodes'] if n['name'] == socket.gethostname()), None)
    if not node:
        raise SystemExit('Local hostname does not match a *_NODE_HOST in .env')
    if len({n['management_ip'] for n in nodes['nodes']}) != len(ROLES):
        raise SystemExit('Expected four distinct management IPs')
    model = (ROOT / env['MODEL_PATH']).resolve()
    if (env['MODEL_REPO'], env['MODEL_REVISION']) != (LOCK['model']['repository'], LOCK['model']['revision']):
        raise SystemExit('Expected the pinned dealignai FP8 checkpoint')
    if not args.stage_only:
        verify_node(node, env['GLOO_SOCKET_IFNAME'])
        check_model(model)
    if not CHECKOUT.exists():
        CHECKOUT.parent.mkdir(exist_ok=True)
        subprocess.run(['git', 'clone', '--depth', '1', '--branch', TAG,
                        'https://github.com/christopherowen/spark-ds41f.git', str(CHECKOUT)], check=True)
    revision = subprocess.check_output(['git', '-C', str(CHECKOUT), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != REVISION:
        raise SystemExit(f'{CHECKOUT}: expected {REVISION}, found {revision}')
    (CHECKOUT / 'cache').mkdir(exist_ok=True)
    write_config('nodes-ring4.local.json', nodes)
    # Let the pinned recipe derive graph capture sizes and the prefill threshold
    # from the two-sequence limit, including the speculative decode rows.
    base = 'config/cluster.json'
    local_recipe = 'config/llm-tp4-shapes.local.json'
    recipe = json.loads((CHECKOUT / base).read_text())
    shape_1m_4k = 'tp4-ring-4k-1m-x2'
    recipe['shapes'][shape_1m_4k] = {
        'extends': 'tp4-ring',
        'host': {'kernel': recipe['shapes']['tp3-triangle-4k']['host']['kernel']},
        'sizing': {'max_model_len': 1048576, 'max_num_seqs': 2,
                   'max_num_batched_tokens': 4096, 'kv_cache_memory_bytes': 2362232012},
    }
    write_config(Path(local_recipe).name, recipe)
    for name, source, shape in [('4k-1m-x2', local_recipe, shape_1m_4k),
                                ('1m', base, 'tp4-ring')]:
        profile = f'config/llm-tp4-{name}.local.json'
        data = {
            'extends': {'config': source, 'shape': shape},
            'set': {
                'deployment': {'path': str(CHECKOUT),
                               'ready_url': f"http://127.0.0.1:{env['HOST_PORT']}/v1/models"},
                'host': {'home': str(Path.home())},
                'distributed': {'master_addr': env['HEAD_NODE_IP']},
                'environment': {'NCCL_SOCKET_IFNAME': env['NCCL_SOCKET_IFNAME'],
                                'GLOO_SOCKET_IFNAME': env['GLOO_SOCKET_IFNAME'],
                                'TP_SOCKET_IFNAME': env['GLOO_SOCKET_IFNAME']},
                'model': env['MODEL_REPO'],
                'models': {env['MODEL_REPO']: {'hub': str(model), 'snapshot': '.'}},
            },
            'serve_options': {'--port': env['HOST_PORT'], '--served-model-name': env['SERVED_MODEL_NAME']},
            'unset': ['glp'],
        }
        write_config(Path(profile).name, data)
        subprocess.run([str(CHECKOUT / 'bin/spark'), '--cluster-config', profile, 'doctor'],
                       cwd=CHECKOUT, check=True)
    if args.stage_only:
        print('Draft only: rerun without --stage-only after cabling and model transfer.')
    print(f"{node['name']}: staged 4 KiB 1M x 2 and 64 KiB 1M profiles in {CHECKOUT / 'config'}")


if __name__ == '__main__':
    main()
