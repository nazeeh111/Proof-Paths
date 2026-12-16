"""Compile anonymized NL templates to one of two executable path lengths."""
import json
import re
import sys
from pathlib import Path
from model.decide import Model, SHA


def mask(q):
    return re.sub(r'"[^"]+"','X',q.replace('an airport','a site').replace('a city','a site'))


def prompt(q):
    return f'{q} Classify the requested answer type: A) country or nation B) continent. Output just A or B.'


if __name__ == '__main__':
    out=Path('profiles/plans.jsonl')
    model=Model(sys.argv[1])
    with out.open('w') as f:
        seen=set()
        for q in json.loads(Path('data/scale.json').read_text())['questions']:
            text=mask(q['question'])
            if text in seen:
                continue
            seen.add(text)
            row = dict(text=text, sha256=SHA, load_ns=model.load_ns, **model.run(prompt(text)))
            print(json.dumps(row),file=f,flush=True)
            print(row,flush=True)
    model.close()
