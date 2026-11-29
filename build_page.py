"""Build index.html: embed data.json into page_template.html so the page works
when opened straight from disk (browsers block fetch() on file:// pages)."""
import json

data = json.dumps(json.load(open('data.json')), separators=(',', ':')).replace('</', '<\\/')
page = open('page_template.html').read()
assert page.count('__MODEL_DATA__') == 1
open('index.html', 'w').write(page.replace('__MODEL_DATA__', data))
print('wrote index.html')
