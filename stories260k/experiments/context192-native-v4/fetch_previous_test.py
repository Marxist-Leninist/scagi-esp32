import pathlib,urllib.request,hashlib
P=pathlib.Path(__file__).resolve().parent.parent/'cpu-qa-context-v3'/'everyday-data';P.mkdir(exist_ok=True)
p=P/'test_sft-0.json';sha='99d2f3fc86c431e75f8cf804ab584c8c98b1aea87f44b65c67ad3569237ba21d'
if p.exists():b=p.read_bytes()
else:
 with urllib.request.urlopen('https://datasets-server.huggingface.co/rows?dataset=HuggingFaceTB%2Feveryday-conversations-llama3.1-2k&config=default&split=test_sft&offset=0&length=100',timeout=60) as f:b=f.read()
 assert hashlib.sha256(b).hexdigest()==sha;p.write_bytes(b)
assert hashlib.sha256(b).hexdigest()==sha
