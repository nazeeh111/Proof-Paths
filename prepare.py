"""Generate public projections, fixed support families and deterministic edit logs."""
import csv
import gzip
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

# Explicit subset. No external country table required.
CODES = dict(zip("Argentina Australia Austria Brazil Canada Chile China Colombia Croatia Denmark Egypt Finland France Germany Greece Hungary India Indonesia Italy Japan Kenya Malaysia Mexico Morocco Nigeria Norway Pakistan Peru Philippines Poland Portugal Romania Spain Sweden Switzerland Thailand Ukraine Vietnam".split(),
                 "AR AU AT BR CA CL CN CO HR DK EG FI FR DE GR HU IN ID IT JP KE MY MX MA NG NO PK PE PH PL PT RO ES SE CH TH UA VN".split()))
CODES.update({"United States":"US","United Kingdom":"GB","New Zealand":"NZ","South Africa":"ZA"})
DIGEST = {"airports":"59d6dd5e2caf6c7fe6ef44d7d61b2d8f5d98698cf3f9879437e55631a95b262e",
          "world-cities":"b01e213681752f7f314abc04ba5810e9500627e78c14dfac526f568b2c4831fd"}


def rows(root, source):
    f = root / (source + '.csv')
    with f.open('rb') as raw:
        assert hashlib.file_digest(raw,'sha256').hexdigest() == DIGEST[source]
    with f.open(encoding='utf8', newline='') as raw:
        yield from csv.DictReader(raw)


def project(root):
    land, air, city = {}, [], []
    for d in rows(root, 'airports'):
        cc, region = d['iso_country'], d['iso_region']
        if not cc or not d['continent'] or not region or region.endswith('-U-A'):
            continue
        land.setdefault(cc, set()).add(d['continent'])
        air.append((region, 'a'+d['id'], cc))
    for d in rows(root,'world-cities'):
        if d['country'] in CODES and d['subcountry']:
            cc = CODES[d['country']]
            city.append((cc+'|'+d['subcountry'], 'c'+d['geonameid'],cc))
    for name, records in [('air',air),('cities',city)]:
        # The anchor never contains the country label.
        edges = set()
        for region, entity, cc in records:
            if len(land.get(cc,())) != 1:
                continue
            anchor = 'r'+hashlib.sha256(region.encode()).hexdigest()[:12]
            edges.update([(anchor,'member',entity),(entity,'country','k'+cc),
                          ('k'+cc,'continent','z'+next(iter(land[cc])))])
        payload = ''.join('%s %s %s\n'%e for e in sorted(edges)).encode()
        Path(f'data/{name}.txt.gz').write_bytes(gzip.compress(payload,mtime=0))
        print(name,len(edges))


def triples(name):
    if name.startswith('s'):
        n = int(name[1:])
        # First 64 anchors always have the same 2 paths. Hard negatives at
        # those anchors grow along with an unrelated background.
        for i in range(64):
            for j in range(2):
                yield f'r{i}','member',f'p{i}_{j}'
                yield f'p{i}_{j}','country',f'k{i}'
            yield f'k{i}','continent',f'z{i%6}'
        for i in range(n-320):
            if i % 1024 == 0:
                yield f'r{(i//1024)%64}','member',f'dead{i}'
            elif i % 32 == 1:
                yield f'r{(i//32)%64}','near',f'p{i%64}_0'
            else:
                yield f'b{i//4}',('member','country','continent','near')[i%4],f'x{i}'
    else:
        with gzip.open(f'data/{name}.txt.gz','rt') as f:
            for line in f:
                yield tuple(line.split())


def stream(name):
    roots, countries, continents = defaultdict(list), {}, {}
    size = 0
    for size,(s,r,t) in enumerate(triples(name),1):
        if r=='member' and s.startswith('r') and not t.startswith('dead'):
            roots[s].append((size,t))
        elif r=='country' and not s.startswith('b'):
            countries[s] = (size,t)
        elif r=='continent' and not s.startswith('b'):
            continents[s] = (size,t)
    pool = sorted(a for a, members in roots.items() if len(members)==2 and
                  len({countries[x][1] for _,x in members})==1)
    print(name, len(pool),'eligible')
    random.Random(1729).shuffle(pool)
    assert len(pool)>=28
    questions, events = [], []
    entity = {'cities':'a city','air':'an airport'}.get(name,'a site')
    for i, a in enumerate(pool[:28]):
        word = ['country','continent','nation','continent'][i%4]
        text = (f'Which {word} contains {entity} in region "{a}"?' if i%4<2 else
                f'Name the {word} where {entity} belonging to "{a}" is located.')
        questions.append(dict(id=i, question=text, anchor=a, hops=2+i%2, split='dev' if i<4 else 'test'))
        (_,first),(_,second)=roots[a]
        gone,cc = countries[first]
        last,_ = countries[second]
        other = next(x for x in sorted(continents) if continents[x][1]!=continents[cc][1])
        # New assertion IDs are stable across all controlled sizes.
        b = 100000000+10*i
        events.extend([('initial',[],[]),
                       ('irrelevant',[],[[b,'u'+str(i),'country',other]]),
                       ('alternate',[gone],[]),
                       ('replace',[last],[[b+1,second,'country',other]]),
                       ('last',[b+1],[]),
                       ('restore',[],[[b+2,first,'country',cc],[b+3,second,'country',cc]])])
    return dict(questions=questions, events=[
        dict(id=j//6, phase=phase, remove=remove, add=add, version=j-j//6)
        for j,(phase,remove,add) in enumerate(events)])


if __name__=='__main__':
    if len(sys.argv)>1:
        project(Path(sys.argv[1]))
    for source in ['air','cities','s1000']:
        path = Path('data/'+('scale' if source.startswith('s') else source)+'.json')
        path.write_text(json.dumps(stream(source),indent=1)+'\n')
