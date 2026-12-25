from pathlib import Path
import urllib.request,hashlib
P=Path(__file__).resolve().parent
spec=[('gpu-selected.bin','https://raw.githubusercontent.com/Marxist-Leninist/scagi-esp32/569ac0e7da25f32c88e47aeb2091dd59f826debf/stories260k/experiments/gpu-rattle-mixed-v1/selected.bin','06ba09a0f4d01647bebf1cce3b932dc4f25eac7bbc39dcb23940affc0d938c76'),('stories_val_500.json','https://datasets-server.huggingface.co/rows?dataset=roneneldan%2FTinyStories&config=default&split=validation&offset=500&length=100','37677f78f4f49501e3dd2f527112f25dcc7df7313f6da6f87688308615d733f5')]
for name,url,sha in spec:
 p=P/name
 if p.exists():b=p.read_bytes()
 else:
  with urllib.request.urlopen(url,timeout=60) as f:b=f.read()
  assert hashlib.sha256(b).hexdigest()==sha;p.write_bytes(b)
 assert hashlib.sha256(b).hexdigest()==sha
