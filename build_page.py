"""Build index.html: embed data.json into page_template.html so the page works
when opened straight from disk (browsers block fetch() on file:// pages)."""
import json

d = json.load(open('data.json'))
ex = json.load(open('exit.json'))          # exit_exp.py
for v in ex['single'].values():
    v.pop('stores', None)
d['exit'] = ex
d['snap'] = json.load(open('snap.json'))   # snap_exp.py
data = json.dumps(d, separators=(',', ':')).replace('</', '<\\/')
page = open('page_template.html').read()
assert page.count('__MODEL_DATA__') == 1
open('index.html', 'w').write(page.replace('__MODEL_DATA__', data))
print('wrote index.html')
