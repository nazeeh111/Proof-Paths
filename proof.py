"""Run a versioned question against the live index."""
import argparse
import json
import re
from bench import data, mask, plans, rows
from paths import Graph, REL


def replay(name, number, text=None, weight=None):
    d=data(name)
    text=text or d['questions'][number]['question']
    table,threshold=plans()
    if weight:
        from model.decide import Model
        from model.plan import prompt
        model=Model(weight)
        result=model.run(prompt(mask(text)))
        model.close()
        a,b=result['logits']
        hops=2+(b-a>threshold)
        meta=dict(logits=[a,b],ttft_ns=result['ttft_ns'],load_ns=model.load_ns)
    else:
        hops=table[mask(text)][1]
        meta=dict(template=mask(text))
    plan=re.search(r'"([^"]+)"',text).group(1),REL[:hops]
    graph=Graph(rows(name))
    previous=None
    for e in d['events']:
        if e['id']>number:
            break
        if e['phase']!='initial':
            graph.edit(e['remove'],e['add'])
        if e['id']!=number:
            continue
        version,paths=graph.ask(plan)
        answer=paths[0][0] if paths else None
        proof=paths[0][1] if paths else ()
        survives=bool(previous and answer and previous[0]==answer and
                      previous[1]!=proof and previous not in paths)
        yield dict(graph=name,id=number,question=text,planner=meta,relations=plan[1],
                   version=version,phase=e['phase'],answer=answer,proof=proof,
                   facts=[[i,*graph.live[i]] for i in proof],
                   alternate_after_loss=survives,supports=len(paths))
        previous=(answer,proof)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--graph',default='air')
    parser.add_argument('--id',default=5,type=int,choices=range(28))
    parser.add_argument('--question',help='Use double quotes around the anchor')
    parser.add_argument('--weight',help='Query the frozen GGUF directly')
    args=parser.parse_args()
    for row in replay(args.graph,args.id,args.question,args.weight):
        print(json.dumps(row))
