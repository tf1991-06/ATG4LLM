"""Build disjoint, balanced follow-up panels after public_inputs.py.

Run in the same directory as public_inputs.py.  The data-containing .novel.json
is for local use. novel_manifest.json contains source indices and checksums only.
"""
import hashlib
import json
import os
from pathlib import Path
import unicodedata
from collections import defaultdict
import zipfile
import duckdb
from tokenizers import Tokenizer

DATA = Path(os.getenv("ATG_DATA", "public_data"))
SEED = 'atg-disjoint-panel-20261223-1'
TASKS = {'S':2, 'N':4, 'Q':4}
PROMPTS = {'S':'Assign a code for the sentiment of this movie review. Give one letter.\nReview: ',
           'N':'Assign a code for the topic of this news item. Give one letter.\nNews: ',
           'Q':'Assign a code for the type of answer to this question. Give one letter.\nQuestion: '}
BASELINE = 'f5f7966d19fe36cc3d3a3508b5c7f6fca3f1c106b746921abb8bb3588c18c48d'
TREC = ('ABBR', 'ENTY', 'DESC', 'HUM', 'LOC', 'NUM')


def checksum(item):
    return hashlib.sha256(str(item).encode()).hexdigest()


def norm(x):
    return ' '.join(unicodedata.normalize('NFKC', x).casefold().split())


def trec(name):
    for row in (DATA/('trec_'+name)).read_bytes().decode('latin-1').splitlines():
        yield row.split(' ', 1)[1].strip(), TREC.index(row.split(':')[0])


def load():
    holdout = {norm(x) for x, y in trec('TREC_10.label')}
    rows = {}
    for x, y in trec('train_5500.label'):
        if norm(x) not in holdout:
            rows.setdefault(norm(x), (x, y))
    data = {'Q':[(x, y-2) for x, y in rows.values() if y>=2]}
    with zipfile.ZipFile(DATA/'SST-2.zip') as fp:
        a = fp.read('SST-2/train.tsv').decode().splitlines()[1:]
        data['S'] = [(x.strip(), int(y)) for x,y in (v.rsplit('\t',1) for v in a)]
    with duckdb.connect(config={'threads':1}) as con:
        data['N'] = con.read_parquet(str(DATA/'ag_news_train.parquet')).fetchall()
    return data


def main():
    old = json.loads(Path('.inputs.json').read_text())
    assert checksum(old)==BASELINE
    splits = json.loads(Path('split.json').read_text())
    data = load()
    tok = Tokenizer.from_file(str(DATA/'tokenizer.json'))
    enc = lambda x: tok.encode(x,add_special_tokens=False).ids
    def features(x):
        body = enc(x.strip())[:14]
        return body, {norm(x), norm(tok.decode(body,skip_special_tokens=False))}
    prefix = {t:enc(p) for t,p in PROMPTS.items()}
    suffix = enc('\nCode:')
    used_txt, used_tok = set(), set()
    for t,k in TASKS.items():
        for name,indices in splits[t].items():
            for i,j in enumerate(indices):
                x,y = data[t][j]
                body,keys = features(x)
                assert y == i%k and old[t][name][i]==prefix[t]+body+suffix
                used_txt.update(keys)
                used_tok.add(tuple(body))
    assert len(used_tok)==1680
    for s in old['wiki']:
        used_tok.add(tuple(s[:14]))
        used_txt.add(norm(tok.decode(s[:14],skip_special_tokens=False)))
    # Filter text collisions and conflicting original labels before hash ranking.
    output = {}
    manifest = {'seed':SEED, 'base_hash':BASELINE, 'source_indices':{},
                'counts':{}, 'per_class_pool':{}}
    # Sample Q first because this pool is the limiting one.
    for t in ('Q','S','N'):
        k = TASKS[t]
        labels = defaultdict(set)
        for x,y in data[t]:
            labels[norm(x)].add(int(y))
        indices = sorted(range(len(data[t])),key=lambda j:checksum((SEED,t,j,norm(data[t][j][0]))))
        pools = [[] for _ in range(k)]
        limit = len(indices) if t=='Q' else 2048//k
        for j in indices:
            x,y = data[t][j]
            y = int(y)
            if len(pools[y])>=limit or len(labels[norm(x)])!=1:
                continue
            body,keys = features(x)
            if len(body)<5 or tuple(body) in used_tok or used_txt.intersection(keys):
                continue
            pools[y].append((j,prefix[t]+body+suffix))
            used_txt.update(keys)
            used_tok.add(tuple(body))
            if all(len(p)>=limit for p in pools):
                break
        m = min(map(len,pools))
        assert m*k >= (64 if t=='Q' else 320)
        interleaved = [p[i] for i in range(m) for p in pools]
        output[t] = [row for j,row in interleaved]
        manifest['source_indices'][t] = [j for j,row in interleaved]
        manifest['per_class_pool'][t] = list(map(len,pools))
        manifest['counts'][t] = len(interleaved)
        assert set(manifest['source_indices'][t]).isdisjoint(j for split in splits[t].values() for j in split)
        assert all(data[t][j][1]==i%k for i,(j,row) in enumerate(interleaved))
    output = {t:output[t] for t in TASKS}
    manifest['tokens_sha256'] = checksum(output)
    manifest['task_sha256'] = {t:checksum(output[t]) for t in TASKS}
    Path('.novel.json').write_text(json.dumps(output))
    Path('novel_manifest.json').write_text(json.dumps(manifest,indent=1)+'\n')
    print({k:v for k,v in manifest.items() if k!='source_indices'})

if __name__=='__main__':
    main()
