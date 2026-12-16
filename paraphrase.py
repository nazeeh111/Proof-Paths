"""Evaluate the four-template calibration on eight additional question forms."""
import json
import sys
from pathlib import Path
from model.decide import Model, SHA
from model.plan import prompt
from bench import plans

TEST = [
    ('To which country does a site in X belong?',2),
    ('To which continent does a site in X belong?',3),
    ('Find the nation that hosts a site in X.',2),
    ('Find the continent that hosts a site in X.',3),
    ('A site in X lies in what country?',2),
    ('A site in X lies on what continent?',3),
    ('Return the country of a site from X.',2),
    ('Return the continent of a site from X.',3),
]


if __name__=='__main__':
    model=Model(sys.argv[1])
    _,threshold=plans()
    with Path('profiles/paraphrases.jsonl').open('w') as f:
        for text,hops in TEST:
            result=model.run(prompt(text))
            a,b=result['logits']
            row=dict(text=text,sha256=SHA,expected=hops,raw=2+(b>a),calibrated=2+(b-a>threshold),
                     **result)
            print(json.dumps(row),file=f,flush=True)
    model.close()
