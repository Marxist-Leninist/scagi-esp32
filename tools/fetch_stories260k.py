"""Get MIT upstream baseline from pinned HF model repo, verify exact weights."""
import hashlib,pathlib,urllib.request
ROOT=pathlib.Path(__file__).resolve().parents[1];OUT=ROOT/'data'/'pretrained';OUT.mkdir(parents=True,exist_ok=True)
REV='0bd21da7698eaf29a0d7de3992de8a46ef624add'
files={'stories260K.bin':'b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696','tok512.bin':'037cb335abb25d1fa9e8ecae30ed2a3a8ace9302862ebcdc05d51a6bbb10c312','tok512.model':'dfff07d929db979913f166ec94a6f5ecad4c70cfed8eb5c9cbe7e464455e46f5'}
for name,sha in files.items():
 p=OUT/name
 if not p.exists():
  with urllib.request.urlopen(f'https://huggingface.co/karpathy/tinyllamas/resolve/{REV}/stories260K/{name}',timeout=25) as r:b=r.read(2_000_000)
  assert hashlib.sha256(b).hexdigest()==sha
  p.write_bytes(b)
 assert hashlib.sha256(p.read_bytes()).hexdigest()==sha
 print(name,p.stat().st_size,sha)

# Exact official upstream host reference for differential tests; source only in ignored data/.
import subprocess
u=OUT/'upstream';u.mkdir(exist_ok=True)
uprev='350e04fe35433e6d2941dce5a1f53308f87058eb'
for name,sha in [('run.c','9c4f2d5c6ae01b71726d1cc37530d71e60bff0ec7cc012565f16a43c1ca658bd'),('LICENSE','e87b912002f04cdfa837eaf7f70548ab79b9cb62a285495edf575f3da875aec4')]:
 p=u/name
 if not p.exists():
  with urllib.request.urlopen(f'https://raw.githubusercontent.com/karpathy/llama2.c/{uprev}/{name}',timeout=15) as r:b=r.read(200000)
  assert hashlib.sha256(b).hexdigest()==sha;p.write_bytes(b)
 assert hashlib.sha256(p.read_bytes()).hexdigest()==sha
for name in ('check_tokens','check_logits'):
 src=ROOT/'stories260k'/'tests'/'upstream'/f'{name}.c'
 if src.exists():subprocess.run(['cc','-O2','-I',str(u),str(src),'-lm','-o',str(u/name)],check=True)
