import pathlib,urllib.request,hashlib
P=pathlib.Path(__file__).resolve().parent;name='stories_weights.h';p=P/name;sha='be9f04f663088ea73422ffdaf7cd52bf9f7ca55f5560781636a2e9faf45b25ff'
if p.exists():b=p.read_bytes()
else:
 with urllib.request.urlopen('https://raw.githubusercontent.com/Marxist-Leninist/scagi-esp32/569ac0e7da25f32c88e47aeb2091dd59f826debf/stories260k/main/'+name,timeout=60) as f:b=f.read()
 assert hashlib.sha256(b).hexdigest()==sha;p.write_bytes(b)
assert hashlib.sha256(b).hexdigest()==sha
