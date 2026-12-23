import json, hashlib
from pathlib import Path
from sample import inputs,NCLASS
from tokenizers import Tokenizer
from functools import lru_cache

TASKS='SNQ'
K=[2,4,4]
@lru_cache
def panels():
 b=json.loads(Path('.novel.json').read_text())
 assert hashlib.sha256(str(b).encode()).hexdigest()=='fdc65e6b5f0dcfb705bbd75f574ec205c0b267fdda7a8940e86edf0161a52744'
 return b
def prompts(t,name):
 if name=='base':return sum([inputs()[t][f'train{d}'] for d in range(3)],[])
 if name=='pilot':return inputs()[t]['dev']+inputs()[t]['test'] # 176
 if name=='verify':return panels()[t][:256]
 if name=='blind':return panels()[t][256:512]
 if name=='extra':return panels()[t][512:768]
 raise ValueError(name)
@lru_cache
def tok():return Tokenizer.from_file('model/tokenizer.json')
def enc(s):return tok().encode(s,add_special_tokens=False).ids
@lru_cache
def prefix(t):
 return enc({'S':'Assign a code for the sentiment of this movie review. Give one letter.\nReview: ','N':'Assign a code for the topic of this news item. Give one letter.\nNews: ','Q':'Assign a code for the type of answer to this question. Give one letter.\nQuestion: '}[t])
def body(x,t):
 y=enc('\nCode:')
 p=prefix(t)
 assert x[:len(p)]==p and x[-len(y):]==y
 return x[len(p):-len(y)]
def shared(x,t):
 return enc('Text: ')+body(x,t)+enc('\nCode:')
def cases(name):
 return [(t,x) for t in TASKS for x in prompts(t,name)]
