"""Immutable ScienceQA inputs. No browser, no dashboard and no training controller required."""
from pathlib import Path
import json
import os
import random
import tempfile
import hashlib
import sys
from ctdata import load, digest, disjoint

N_DEV, N_TEST = 1719, 2017
SEEDS = (13,21,42)
ROOT = Path(__file__).resolve().parent


def canonical(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',',':'))


def hash_data(data):
    return hashlib.sha256(canonical(data).encode()).hexdigest()


def read(p):
    return Path(p).read_text(encoding='utf8')


def atomic(path, write):
    path = Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.'+path.name+'.',
                                     delete=False) as f:
        tmp = Path(f.name)
    try:
        write(tmp)
        with tmp.open('rb') as f:
            os.fsync(f.fileno())
        os.replace(tmp,path)
        fd=os.open(path.parent,os.O_RDONLY)
        try:os.fsync(fd)
        finally:os.close(fd)
    finally:
        tmp.unlink(missing_ok=True)


def dump(path, data):
    atomic(path, lambda f:f.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,
                                                indent=2)+'\n',encoding='utf8'))


def lines(path, data):
    atomic(path, lambda f:f.write_text(''.join(canonical(x)+'\n' for x in data),encoding='utf8'))


def split_paths(args):
    folder = Path(args.data).expanduser().resolve() if args.data else None
    result = {}
    for part,names in [('train',['train.jsonl']),('dev',['dev.jsonl','val.jsonl','validation.jsonl']),
                       ('test',['test.jsonl'])]:
        v = getattr(args,part)
        choices = [Path(v).expanduser()] if v else [folder/n for n in names if folder and (folder/n).is_file()]
        if len(choices)!=1 or not choices[0].is_file():
            raise ValueError('Specify one CT manifest for --'+part+' or use --data DIR')
        result[part] = choices[0].resolve()
    return result


def dataset(paths, strict=True):
    rows = {k:load(p) for k,p in paths.items()}
    for part, group in rows.items():
        for x in group:
            if x['dataset']!='ScienceQA' or len(x['_paths'])!=1 or x['facts'] or not x['choices']:
                raise ValueError(f'{part} / {x["id"]}: expected single-image multiple-choice ScienceQA without facts')
    for a,b in [('train','dev'),('train','test'),('dev','test')]:
        disjoint(rows[a],rows[b])
    if strict and (len(rows['dev']),len(rows['test']))!=(N_DEV,N_TEST):
        raise ValueError('Expected 1719 dev and 2017 test examples. Check the full CT manifests, not the 256-item pilot.')
    info = {k:dict(n=len(v), manifest_sha256=digest(paths[k]),
                   image_digest=hash_data([(x['id'],x['_hashes']) for x in v]),
                   ids=hash_data(sorted(x['id'] for x in v))) for k,v in rows.items()}
    return rows, info


def schedule(rows,seed,step,batch):
    # rows must be sorted once by string ID. Equivalent to ctdata.draw for ScienceQA alone.
    rng = random.Random(f'ctmcot:{seed}:{step}')
    return [rng.choice(rows) for _ in range(batch)]


def snapshot(name, revision, local):
    if local:
        root = Path(local).expanduser().resolve()
    else:
        from huggingface_hub import snapshot_download
        try:
            root = Path(snapshot_download(name,revision=revision,local_files_only=True))
        except Exception as e:
            raise FileNotFoundError(f'No cached snapshot {name}@{revision}. Supply explicit --lm and --vision paths.') from e
    if not (root/'config.json').is_file() or not list(root.glob('*.safetensors')):
        raise FileNotFoundError(f'Incomplete local safetensors snapshot {root}')
    return root


def weights(root):
    # Hash shard contents once per invocation, including symlink targets in HF caches.
    names = sorted(x for x in root.iterdir() if x.is_file() and
                   x.suffix in {'.json','.txt','.model','.safetensors','.jinja'})
    return {x.name:digest(x) for x in names}


def discover(roots):
    """List likely local inputs. Only walk explicitly requested locations, without symlink recursion."""
    for root in roots:
        top = Path(root).expanduser().resolve()
        if not top.is_dir():
            print('Missing',top)
            continue
        for dirname, dirs, names in os.walk(top,followlinks=False):
            p = Path(dirname)
            dirs[:] = [x for x in dirs if not x.startswith('.') and x not in
                       {'node_modules','__pycache__','site-packages','venv','images','blobs'}]
            if len(p.relative_to(top).parts)>8:
                dirs.clear()
                continue
            if 'OmniMod_base.py' in names:
                print('OmniMod candidate --omni',p/'OmniMod_base.py')
            if 'config.json' in names and any(s.endswith('.safetensors') for s in names):
                try:
                    data = json.loads(read(p/'config.json'))
                    if data.get('model_type') in ('qwen2','llama','clip','clip_vision_model'):
                        print('Model',data['model_type'],p)
                except (ValueError,OSError):
                    pass
            for n in sorted(names):
                if n.endswith('.jsonl') and any(t in n.lower() for t in ('train','dev','test','val')):
                    try:
                        with (p/n).open(encoding='utf8') as fp:
                            q = json.loads(fp.readline())
                            if isinstance(q,dict) and q.get('dataset')=='ScienceQA' and q.get('images') and 'choices' in q:
                                print('Manifest',1+sum(1 for s in fp if s.strip()),p/n)
                    except (OSError,ValueError):
                        continue
