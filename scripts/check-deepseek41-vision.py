#!/usr/bin/env python3
"""Send a generated red PNG to the local head through OpenAI Chat Completions."""
import base64
import http.client
import json
import struct
import zlib

from deepseek41_config import read_env


def red_png():
    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))

    header = struct.pack('>2I5B', 256, 256, 8, 2, 0, 0, 0)
    row = b'\0' + b'\xff\0\0' * 256
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header)
            + chunk(b'IDAT', zlib.compress(row * 256)) + chunk(b'IEND', b''))


def main():
    env = read_env()
    url = 'data:image/png;base64,' + base64.b64encode(red_png()).decode()
    content = [
        {'type': 'text', 'text': 'What color is this image? Answer in one English word.'},
        {'type': 'image_url', 'image_url': {'url': url}},
    ]
    request = {
        'model': env['SERVED_MODEL_NAME'],
        'messages': [{'role': 'user', 'content': content}],
        'max_tokens': 16, 'temperature': 0, 'chat_template_kwargs': {'thinking': False},
    }
    headers = {'Content-Type': 'application/json'}
    if env.get('DS_API_KEY'):
        headers['Authorization'] = 'Bearer ' + env['DS_API_KEY']
    conn = http.client.HTTPConnection('127.0.0.1', int(env['HOST_PORT']), timeout=120)
    try:
        conn.request('POST', '/v1/chat/completions', json.dumps(request), headers)
        response = conn.getresponse()
        body = response.read().decode()
    except (OSError, http.client.HTTPException) as exc:
        raise SystemExit(f'Cannot reach dsfront: {exc}') from exc
    finally:
        conn.close()
    if response.status != 200:
        raise SystemExit(f'HTTP {response.status} {body[:500]}')
    answer = json.loads(body)['choices'][0]['message']['content'] or ''
    print(f'HTTP 200  Answer: {answer}')
    if answer.strip().rstrip('.!').lower() != 'red':
        raise SystemExit('Expected red for a solid red PNG.')


if __name__ == '__main__':
    main()
