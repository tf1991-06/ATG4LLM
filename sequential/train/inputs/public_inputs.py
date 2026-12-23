"""Reconstruct and verify the public inputs for the local sequential study."""
import hashlib
import json
import os
import subprocess
import unicodedata
import zipfile
from pathlib import Path

import duckdb
from tokenizers import Tokenizer


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def get(url, path, expected):
    if not path.exists():
        tmp = path.with_name(path.name + ".download")
        subprocess.run(
            ["curl", "-q", "--proto", "=https", "--proto-redir", "=https",
             "--fail", "--location", "--silent", "--show-error",
             "--retry", "3", "--retry-max-time", "600", "--connect-timeout", "30",
             "--speed-time", "90", "--speed-limit", "1024", "--max-time", "900",
             "--output", str(tmp), url],
            check=True,
            timeout=1200,
        )
        if digest(tmp) != expected:
            raise ValueError("SHA256 mismatch: " + str(path))
        tmp.replace(path)
    elif digest(path) != expected:
        raise ValueError("SHA256 mismatch: " + str(path))


def main():
    folder=Path(os.getenv('ATG_DATA','public_data'))
    folder.mkdir(parents=True,exist_ok=True)
    files=json.load(open('corpora.json'))
    for split,n,h in [('train','train_5500.label','9e4c8bdcaffb96ed61041bd64b564183d52793a8e91d84fc3a8646885f466ec3'),('test','TREC_10.label','033f22c028c2bbba9ca682f68ffe204dc1aa6e1cf35dd6207f2d4ca67f0d0e8e')]:
        files['trec_'+n]=['https://cogcomp.seas.upenn.edu/Data/QA/QC/'+n,h]
    for fn,(url,h) in files.items():get(url,folder/fn,h)
    tokenizer=Tokenizer.from_file(str(folder/'tokenizer.json'))
    enc=lambda x:tokenizer.encode(x,add_special_tokens=False).ids
    def trec(name):
        raw=(folder/('trec_'+name)).read_bytes().decode('latin-1').splitlines()
        return [(x.split(' ',1)[1].strip(),('ABBR','ENTY','DESC','HUM','LOC','NUM').index(x.split(':')[0])) for x in raw]
    norm=lambda x:' '.join(unicodedata.normalize('NFKC',x).casefold().split())
    exclude={norm(x) for x,_ in trec('TREC_10.label')}
    rows={}
    for x,y in trec('train_5500.label'):
        if norm(x) not in exclude:rows.setdefault(norm(x),(x,y))
    train={'Q':[(x,y-2) for x,y in rows.values() if y>=2]}
    with zipfile.ZipFile(folder/'SST-2.zip') as fp:
        a=fp.read('SST-2/train.tsv').decode().splitlines()[1:]
        train['S']=[(x.strip(),int(y)) for x,y in (v.rsplit('\t',1) for v in a)]
    with duckdb.connect(config={'threads':1}) as con:
        train['N']=con.read_parquet(str(folder/'ag_news_train.parquet')).fetchall()
        wiki=con.read_parquet(str(folder/'wiki_validation.parquet')).fetchall()
    prompts={'S':'Assign a code for the sentiment of this movie review. Give one letter.\nReview: ',
             'N':'Assign a code for the topic of this news item. Give one letter.\nNews: ',
             'Q':'Assign a code for the type of answer to this question. Give one letter.\nQuestion: '}
    split=json.load(open('split.json'))
    result={}
    for t in 'SNQ':
        result[t]={}
        for part,indices in split[t].items():
            records=[train[t][j] for j in indices]
            assert all(int(y)==i%(2 if t=='S' else 4) for i,(x,y) in enumerate(records))
            result[t][part]=[enc(prompts[t])+enc(x.strip())[:14]+enc('\nCode:') for x,y in records]
    result['wiki']=[]
    for line, in wiki:
        s=line.strip()
        if not s or s.startswith('=') or '<unk>' in s:continue
        u=enc(s)[:24]
        if len(u)==24 and u not in result['wiki']: result['wiki'].append(u)
        if len(result['wiki'])==128:break
    check=hashlib.sha256(str(result).encode()).hexdigest()
    assert check=='f5f7966d19fe36cc3d3a3508b5c7f6fca3f1c106b746921abb8bb3588c18c48d',check
    Path('.inputs.json').write_text(json.dumps(result))
    print('Token hashes match the initial run',check)
if __name__=='__main__':main()
