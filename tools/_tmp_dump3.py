import json, io

d = json.load(io.open('config/studio.json', encoding='utf-8'))
for r in d['regions']:
    if r.get('group') == 'g004':
        print(json.dumps(r, ensure_ascii=False))
print('--- steps:')
for s in d['steps']:
    print(json.dumps(s, ensure_ascii=False))
