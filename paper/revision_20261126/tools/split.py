import re, json, pathlib
src = pathlib.Path('/tmp/webar_revision/main_original.tex')
lines = src.read_text().splitlines()
out = pathlib.Path('/tmp/webar_revision')
secs = []
for i, l in enumerate(lines):
    m = re.match(r'\\section\{([^}]*)\}', l)
    if m:
        secs.append((i, m.group(1)))
# section ranges: from section line to next section or appendix
manifest = []
for idx, (start, title) in enumerate(secs):
    end = secs[idx+1][0] if idx+1 < len(secs) else len(lines)
    # stop at appendix if this is the conclusion / statements
    name = f"sec_{idx+1:02d}"
    body = '\n'.join(lines[start:end])
    (out/'sections'/f'{name}.tex').write_text(body + '\n')
    manifest.append({'file': name, 'title': title, 'start': start+1, 'end': end, 'lines': end-start})
# floats
i = 0
floats = []
while i < len(lines):
    m = re.match(r'\\begin\{(table|scaledtable|figure)\}', lines[i])
    if m:
        env = m.group(1)
        j = i
        while j < len(lines) and not re.match(r'\\end\{'+env+r'\}', lines[j]):
            j += 1
        block = '\n'.join(lines[i:j+1])
        lab = re.search(r'\\label\{([^}]+)\}', block)
        label = lab.group(1) if lab else f'float_{len(floats):02d}'
        safe = re.sub(r'[^A-Za-z0-9_.-]+', '_', label)
        (out/'floats'/f'{safe}.tex').write_text(block + '\n')
        floats.append({'file': safe+'.tex', 'env': env, 'label': label, 'start': i+1, 'end': j+1, 'lines': j-i+1})
        i = j
    i += 1
(out/'blocks'/'manifest.json').write_text(json.dumps({'sections': manifest, 'floats': floats}, indent=2))
print('sections:')
for s in manifest: print(f"  {s['file']:10s} L{s['start']:4d}-{s['end']:4d} {s['title'][:70]}")
print('floats:')
for f in floats: print(f"  {f['file']:45s} {f['env']:12s} L{f['start']:4d}-{f['end']:4d} {f['label']}")
