import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

SHA = "7f4030143c1c477224c5434f8272c662a8b042079a0a584f0a27a1684fe2e1fa"


class Model:
    def __init__(self, path):
        if hashlib.file_digest(open(path, 'rb'), 'sha256').hexdigest() != SHA:
            raise ValueError("Unexpected model digest")
        start = time.perf_counter_ns()
        self.proc = subprocess.Popen(['local/choose', path], stdin=-1, stdout=-1, text=True)
        assert self.proc.stdout.readline().strip() == 'ready'
        self.load_ns = time.perf_counter_ns() - start

    def run(self, prompt, k=2):
        assert '\n' not in prompt
        start = time.perf_counter_ns()
        self.proc.stdin.write(str(k) + prompt + '\n')
        self.proc.stdin.flush()
        row = self.proc.stdout.readline().split()
        dt = time.perf_counter_ns() - start
        if not row:
            raise RuntimeError(f"Engine stopped, exit {self.proc.poll()}")
        return dict(token=row[0], prompt_tokens=int(row[1]), peak_bytes=int(row[2]) *
                    (1 if sys.platform == 'darwin' else 1024), logits=list(map(float,row[3:])),
                    ttft_ns=dt, prompt=prompt)

    def close(self):
        self.proc.stdin.close()
        if self.proc.wait():
            raise RuntimeError("Decoder failed")


def plan_prompt(q):
    return ("Classify by requested answer. A = country. B = continent. "
            "Which nation? A. On which continent? B. Which country? A. "
            "What continent? B. " + q + " Answer with the letter A or B only.")


if __name__ == '__main__':
    model = Model(sys.argv[1])
    print(model.load_ns, flush=True)
    for w in ['country', 'continent', 'nation', 'continent']:
        print(model.run(plan_prompt(f'Which {w} contains a city in region "R19"?')),flush=True)
    model.close()
