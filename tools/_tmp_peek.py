import io
s = io.open('config/recipes/RP01.json', encoding='utf-8').read()
i = s.find('"detector": "corner_shim"')
print(s[i - 1000:i + 1200])
