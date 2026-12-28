"""Qwen-Image 2.1 Turbo: Comfy-Org INT8 weights + official configuration.
Python 3.10+, standard library. Run with --help for options.
"""
import argparse
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock
from urllib.request import Request, urlopen


IO_LOCK = Lock()


def log(message):
    with IO_LOCK:
        print(message, flush=True)


W = {
    'vae/qwen_image_2.1_vae_bf16.safetensors': 'bb21f7473051e1ac368515dd3f2e15cd44d7a11748ee8823e1ddca3e4876b7c9',
    'diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors': '8144a0182964aa8403ad6dbc011db837304167d235161b9aabaa8532e967314c',
    'text_encoders/qwen3vl_8b_int8_convrot.safetensors': '8bfd0f6e12abf2d2d697ecc888e5e90b0d6741d6708f05799f53afa560452e8f',
}
C = ['model_index.json', 'scheduler/scheduler_config.json', 'transformer/config.json',
     'vae/config.json', 'text_encoder/config.json', 'text_encoder/generation_config.json',
     'processor/processor_config.json', 'processor/tokenizer_config.json',
     'processor/tokenizer.json', 'processor/chat_template.jinja', 'LICENSE']
MIRROR = 'https://hf-mirror.com'
MS = 'https://www.modelscope.cn/models/Qwen/Qwen-Image-2.1-Turbo/resolve/master/'
HF = 'https://huggingface.co'

def check(path, key):
    if key in W:
        h = hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda: f.read(8*1024*1024), b''):
                h.update(block)
        if h.hexdigest() != W[key]:
            raise ValueError('SHA256 mismatch: ' + str(path))
    else:
        s = path.read_text(encoding='utf-8-sig').strip()
        if not s or s.startswith(('<', 'version https://git-lfs')):
            raise ValueError('Empty, HTML or pointer file')
        if key.endswith('.json'):
            obj = json.loads(s)
            if not isinstance(obj, dict) or not obj:
                raise ValueError('Not a config object')
            if key == 'model_index.json' and len(obj.get('sample_sigmas', [])) != 8:
                raise ValueError('Expected 8 Turbo sigmas')
            if key == 'processor/tokenizer.json' and 'model' not in obj:
                raise ValueError('Tokenizer incomplete')
        if key.endswith('.jinja') and '{' not in s:
            raise ValueError('Invalid chat template')
        if key == 'LICENSE' and 'qwen' not in s.lower():
            raise ValueError('Unexpected license')

def fetch(url, dest, key):
    part = dest.with_name(dest.name + '.part')
    offset = part.stat().st_size if key in W and part.exists() else 0
    if offset and offset >= int(WIDTH[key] * 0.999):
        try:
            check(part, key)
        except ValueError:
            pass
        else:
            part.replace(dest)
            return
    headers = {'User-Agent': 'qwen21-downloader/1.0', 'Accept-Encoding':'identity'}
    if offset:
        headers['Range'] = f'bytes={offset}-'
    with urlopen(Request(url, headers=headers), timeout=90) as r:
        if 'html' in r.headers.get('Content-Type','').lower():
            raise ValueError('Mirror returned HTML')
        if r.status == 206:
            m = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', r.headers.get('Content-Range',''))
            if not m or int(m[1]) != offset:
                raise ValueError('Invalid resume offset')
            total = int(m[3])
        elif r.status == 200:
            if offset:
                print('Server ignored Range. Restarting this partial download.')
            offset = 0
            total = int(r.headers.get('Content-Length', '0'))
        else:
            raise ValueError(f'HTTP {r.status}')
        if key in W and total and total < WIDTH[key]*0.95:
            raise ValueError('Response too small for weight file')
        done, last = offset, 0
        with part.open('ab' if offset else 'wb') as f:
            while True:
                chunk = r.read(1024*1024)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if key in W and time.monotonic()-last > 3:
                    log(f'{dest.parent.name}/{dest.name}  {done/1e9:.3f} / {(total or WIDTH[key])/1e9:.3f} GB')
                    last = time.monotonic()
        if total and done != total:
            raise IOError('Incomplete file. Resume on retry.')
    check(part, key)
    part.replace(dest)

WIDTH = dict(zip(W, (676000000, 7260000000, 9350000000)))

FOLDERS = {'diffusion_models':'dit', 'transformer':'dit', 'scheduler':'dit',
           'text_encoders':'qwen-vl', 'text_encoder':'qwen-vl', 'processor':'qwen-vl',
           'vae':'vae'}

def local_path(key):
    folder, _, name = key.rpartition('/')
    return Path(FOLDERS[folder] if folder else 'dit') / name

def process(key, dest, source, verify):
    """复用现有的断点续传和校验逻辑。目标路径由调用方指定。"""
    rel = local_path(key)
    if dest.exists() or verify:
        check(dest, key)
        return
    dest.parent.mkdir(parents=True,exist_ok=True)
    base = MIRROR if source == 'cn' else HF
    repo = 'Comfy-Org/Qwen-Image-2.1' if key in W else 'Qwen/Qwen-Image-2.1-Turbo'
    urls = [f'{base}/{repo}/resolve/main/{key}']
    if key in C and source == 'cn':
        urls.append(MS+key)
    for attempt in range(4):
        url = urls[attempt % len(urls)]
        try:
            log(f'[{attempt+1}/4] {rel} <- {url.split("/")[2]}')
            fetch(url,dest,key)
            return
        except Exception as e:
            if 'SHA256 mismatch' in str(e) or getattr(e,'code',None)==416:
                raise ValueError(f'{e}. Inspect or rename {dest.name}.part before retrying.') from e
            if attempt == 3:
                raise
            log(f'{rel}: {str(e)[:180]} (retrying)')
            time.sleep(3*(attempt+1))

def download_files(files, *, source='cn', workers=6, verify=False):
    """files 为远端文件名到本地目标路径的映射。所有任务结束后统一报告失败项。"""
    if not files:
        return True
    failures = []
    with ThreadPoolExecutor(max_workers=min(workers, len(files))) as pool:
        jobs = {pool.submit(process, key, dest, source, verify): dest for key, dest in files.items()}
        for i, job in enumerate(as_completed(jobs), 1):
            dest = jobs[job]
            try:
                job.result()
                log(f'[{i}/{len(files)}] OK {dest}')
            except Exception as exc:
                log(f'[{i}/{len(files)}] FAILED {dest}: {exc}')
                failures.append(str(dest))
    if failures:
        log('Failed files: ' + ', '.join(failures))
    return not failures


# ---------- 服务启动前检查 ----------

def ensure_models(model_paths, root):
    """正常启动只检查文件是否存在，避免每次启动都重新计算全部权重的 SHA256。"""
    weights = {name: root / path for name, path in model_paths.items()}
    required = {key: weights[local_path(key).parent.name] for key in W}

    # 采样器、分词器和 VAE 直接读取这些配套文件，位置跟随各自的权重目录。
    for key in ('model_index.json', 'text_encoder/config.json', 'processor/tokenizer.json', 'vae/config.json'):
        rel = local_path(key)
        required[key] = weights[rel.parent.name].parent / rel.name

    missing = {key: path for key, path in required.items() if not path.is_file()}
    if not missing:
        return True

    log('缺少以下模型文件：')
    for path in missing.values():
        log(f'  {path}')
    size = sum(WIDTH.get(key, 0) for key in missing)
    if size:
        log(f'缺失权重总大小约 {size / 1e9:.2f} GB，已有文件将保留。')
    try:
        answer = input('是否下载缺失的模型文件？输入 yes 确认，其他输入退出：')
    except EOFError:
        answer = ''
    if answer.strip().lower() != 'yes':
        log('未确认下载，已取消启动。')
        return False

    if not download_files(missing) or not all(path.is_file() for path in required.values()):
        log('模型文件未准备完成，已停止启动。重新运行 index.py 可继续下载。')
        return False
    log('模型文件已就绪，继续启动。')
    return True


# ---------- 独立下载工具 ----------

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parent,
                   help='Save dit, vae and qwen-vl here (default: script directory)')
    p.add_argument('--workers', type=int, default=6, help='Concurrent files (default 6)')
    p.add_argument('--source', choices=['cn','hf'], default='cn', help='cn: HF-Mirror and ModelScope; hf: official Hugging Face')
    p.add_argument('--verify', action='store_true', help='offline verification only')
    p.add_argument('--configs-only', action='store_true')
    args = p.parse_args()
    if args.workers < 1:
        p.error('--workers must be positive')
    keys = ([] if args.configs_only else list(W)) + C
    files = {key: args.root / local_path(key) for key in keys}
    workers = min(args.workers, len(files))
    log(f'Directory: {args.root.resolve()} | files: {len(files)} | workers: {workers}')
    if not download_files(files, source=args.source, workers=workers, verify=args.verify):
        return 1
    log(f'OK: {len(files)} files. Config formats checked.' + ('' if args.configs_only else ' Weight SHA256 verified.'))
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
