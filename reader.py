"""Paired one-token reader controls with the same candidate set at every version."""
import json
import sys
from pathlib import Path
from model.decide import Model, SHA
from prepare import triples
from paths import Graph,REL


def cases(name,i):
    data=json.loads(Path(f'data/{name}.json').read_text())
    q=data['questions'][i]
    graph=Graph(((j,*e) for j,e in enumerate(triples('s1000' if name=='scale' else name),1)))
    snapshots=[]
    for e in data['events']:
        if e['phase']!='initial':
            graph.edit(e['remove'],e['add'])
        if e['id']!=i:
            continue
        version,paths=graph.ask((q['anchor'],REL[:q['hops']]))
        ids=sorted({x for _,path in paths for x in path})
        # Check that the precise union passed to the reader suffices by itself.
        evidence=Graph([(j,*graph.live[j]) for j in ids])
        assert evidence.ask((q['anchor'],REL[:q['hops']]))[1]==paths
        facts=[' '.join(graph.live[j]) for j in ids]
        snapshots.append((version,e['phase'],ids,' / '.join(facts) or 'none',
                          paths[0][0] if paths else None))
    choices=sorted(set(a for *_,a in snapshots if a))
    assert len(choices)==2
    options=f"A={choices[0]}, B={choices[1]}, C=unknown."
    for version,phase,ids,facts,answer in snapshots:
        for mode in ['closed','evidence']:
            context='Facts: '+facts+'. ' if mode=='evidence' else ''
            prompt=f'{context}{q["question"]} {options} Reply A, B or C.'
            yield dict(graph=name,id=i,version=version,phase=phase,mode=mode,prompt=prompt,
                       choices=choices,evidence=ids if mode=='evidence' else [],gold=answer)


if __name__=='__main__':
    model=Model(sys.argv[1])
    out=Path('profiles/reader.jsonl')
    done={row['prompt']:row for row in map(json.loads,out.read_text().splitlines())} if out.exists() else {}
    with out.open('a') as f:
        for i in [4,5,6,7]:
            for graph in ['air','cities','scale']:
                for case in cases(graph,i):
                    prompt=case['prompt']
                    if prompt in done:
                        continue
                    row=dict(sha256=SHA,load_ns=model.load_ns,**model.run(prompt,3))
                    print(json.dumps(row),file=f,flush=True)
                    done[prompt]=row
                    print(len(done),graph,i,row['token'],row['ttft_ns'],flush=True)
    model.close()
