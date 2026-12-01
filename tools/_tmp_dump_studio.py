import json, io

d = json.load(io.open('config/studio.json', encoding='utf-8'))
print("keys:", list(d.keys()))
gs = d.get('groups') or []
for g in gs:
    print('=== group', g.get('id'), g.get('name'))
    for b in g.get('blocks', []):
        print('  block:', b.get('block'), 'id=', b.get('id'))
        print('    params:', json.dumps(b.get('params'), ensure_ascii=False))
        regs = b.get('regions') or []
        for r in regs:
            print('    region:', json.dumps(r, ensure_ascii=False))
