"""Independent AIM Lab check. Usage: python demos/oferty18/verify_wasm.py dist/site/cena-za-kilogram.html"""
from __future__ import annotations

import base64
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from html.parser import HTMLParser
from itertools import product
import json
from pathlib import Path
import random
import struct
import subprocess
import sys

DEFAULT = Path(__file__).resolve().parents[2] / "dist/site/cena-za-kilogram.html"


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.collect = False
        self.payloads = []

    def handle_starttag(self, tag, attrs):
        if tag == 'script' and dict(attrs).get('id') == 'model':
            if dict(attrs).get('type') != 'application/json':
                raise AssertionError('Expected script#model type application/json')
            self.collect = True
            self.payloads.append('')

    def handle_data(self, data):
        if self.collect:
            self.payloads[-1] += data

    def handle_endtag(self, tag):
        if tag == 'script':
            self.collect = False


NODE = r"""
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {data, at, inputs} = JSON.parse(fs.readFileSync(0,'utf8'));
const bytes = Buffer.from(data, 'base64');
const wasm = new WebAssembly.Module(bytes);
assert.deepEqual(WebAssembly.Module.imports(wasm), []);
const {run, memory} = new WebAssembly.Instance(wasm).exports;
assert(Number.isInteger(at) && at >= 8 && at+16 <= memory.buffer.byteLength);
const mem = new Uint8Array(memory.buffer);
const decoder = new TextDecoder('utf-8', {fatal:true});
const outputs = inputs.map(hex => {
  const row = Buffer.from(hex, 'hex');
  assert.equal(row.length,8);
  mem.set(row,0);
  const n = run();
  if (n === (1 << 16)) {
    assert(mem.subarray(at, at+16).every(x=>x===0));
    return null;
  }
  assert(Number.isInteger(n) && n >= 0 && n <= 16, JSON.stringify({hex,n}));
  return decoder.decode(mem.subarray(at,at+n));
});
process.stdout.write(JSON.stringify(outputs));
"""


def cases():
    seed = random.Random(18)
    fixtures = [(1199,750,1599,1000),(1599,1000,1199,750),(799,500,1598,1000),
                (800,0,750,500),(65535,10000,65534,10000),(200,10002,1500,1000),
                (1,65535,1,1),(799,500,829,520)]
    for row in fixtures:
        yield 'fixtures', row
    for _ in range(500):
        yield 'random', (seed.randint(1,65535),seed.randint(1,10000),
                         seed.randint(1,65535),seed.randint(1,10000))
    prices = (0,1,255,256,49999,50000,50001,65534,65535)
    masses = (0,1,255,256,9999,10000,10001,10002,65535)
    for row in product(prices,masses,prices,masses):
        yield 'boundaries', row
    # Products differ by exactly 1 even when close to 600 million.
    for factor, mass in product(range(1,7), (9999,10000)):
        for addend in (-1,0,1):
            a, b = mass * factor + addend, (mass-1) * factor + addend
            yield 'near_tie', (a,mass,b,mass-1)
            yield 'near_tie', (b,mass-1,a,mass)
    # Interleave a short answer after each type of rejected mass, to expose stale output.
    for row in [(1,0,1,10001),(2,3,4,5),(100,65535,1,2),(4,5,2,3)]:
        yield 'reuse',row


def oracle(row):
    a,m,b,n = row
    if m == 0 or n == 0 or m > 10000 or n > 10000 or a > 50000 or b > 50000:
        return None
    left, right = Fraction(a,m), Fraction(b,n)
    return 'A' if left < right else 'B' if left > right else 'Remis'


def main(page):
    parser = Page()
    html = page.read_bytes()
    parser.feed(html.decode('utf-8-sig'))
    parser.close()
    if parser.collect or len(parser.payloads) != 1:
        raise AssertionError('Expected one complete script#model')
    payload = json.loads(parser.payloads[0])
    model = base64.b64decode(payload['data'], validate=True)
    if not model.startswith(b'\0asm'):
        raise AssertionError('Invalid WASM magic')
    print('Page SHA256',sha256(html).hexdigest())
    print('Model SHA256',sha256(model).hexdigest(),'bytes',len(model),'at',payload['at'])
    batch = list(cases())
    encoded = [struct.pack('<HHHH',*row).hex() for _,row in batch]
    request = {'data':payload['data'],'at':payload['at'],'inputs':encoded}
    result = subprocess.run(['node','-e',NODE],input=json.dumps(request),text=True,
                            encoding='utf-8',capture_output=True,timeout=30)
    if result.returncode:
        raise AssertionError(result.stderr[:1000])
    outputs = json.loads(result.stdout)
    errors = []
    summary = Counter()
    for (group,row),actual in zip(batch,outputs,strict=True):
        expected = oracle(row)
        if actual != expected:
            errors.append((group,row,expected,actual))
        else:
            summary[group]+=1
    print('OK',sum(summary.values()),'/',len(batch),dict(summary))
    print('Outputs',dict(Counter(outputs)))
    if errors:
        raise AssertionError((len(errors),errors[:5]))


if __name__ == '__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else DEFAULT)
