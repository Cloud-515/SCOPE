import json, io

d = json.load(io.open('config/studio.json', encoding='utf-8'))
print("group g004:", json.dumps(d['groups'][3], ensure_ascii=False)[:1500])
print()
print("vision keys:", list(d['vision'].keys()) if isinstance(d['vision'], dict) else type(d['vision']))
print(json.dumps(d['vision'], ensure_ascii=False)[:4000])
print()
print("regions sample:", json.dumps(d['regions'], ensure_ascii=False)[:3000])
print()
print("targets:", json.dumps(d['targets'], ensure_ascii=False)[:1500])
