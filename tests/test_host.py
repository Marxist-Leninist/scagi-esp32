import json,subprocess,pathlib,tempfile
r=pathlib.Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as d:
 exe=pathlib.Path(d)/"scagi"
 subprocess.run(["cc","-std=c11","-Wall","-Wextra","-Werror","-O2",str(r/"main/model.c"),str(r/"main/host.c"),"-o",str(exe)],check=True)
 rows=json.loads((r/"tests/fixtures.json").read_text())
 for q in rows:
  a,b=subprocess.check_output([str(exe),q["prompt"],"--dump"],text=True).splitlines()
  assert list(map(int,a.split()))==q["hidden"]
  assert list(map(int,b.split()))==q["logits"]
 print(f"{len(rows)} prompts: exact hidden-state and logit parity")
 print(subprocess.check_output([str(exe),"the oak"],text=True),end="")
