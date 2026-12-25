"""Independent stdlib integer reference; no NumPy or training needed."""
import json, pathlib, random, re, subprocess, tempfile
r=pathlib.Path(__file__).resolve().parents[1]
text=(r/"main/weights.h").read_text()
vocab=json.loads(re.search(r'scagi_vocab\[\] = (.+);',text).group(1))
H=int(re.search(r"#define SCAGI_H (\d+)",text).group(1));V=len(vocab)
def vector(n):
 return list(map(int,re.search(r'scagi_'+n+r'\[\d+\] = \{([^}]+)\};',text).group(1).split(',')))
E,W,O,B=[vector(n) for n in ('E','W','O','B')]
assert [len(x) for x in (E,W,O,B)]==[V*H,H*H,V*H,V]
def reference(prompt):
 h=[0]*H
 for c in prompt:
  x=vocab.find(c.lower());x=max(x,0)
  z=[E[x*H+j]*127+sum(W[j*H+i]*h[i] for i in range(H)) for j in range(H)]
  h=[(-1 if a<0 else 1)*(127*abs(a)//(8128+abs(a))) for a in z]
 return h,[B[t]*127+sum(O[t*H+j]*h[j] for j in range(H)) for t in range(V)]
rng=random.Random(20261225)
cases=[" ",vocab,"A\tunknown","the oak"]+[''.join(rng.choice(vocab+'ABC\t') for _ in range(1+i%127)) for i in range(128)]
with tempfile.TemporaryDirectory() as d:
 p=pathlib.Path(d);exe=p/'scagi'
 c=['cc','-std=c11','-Wall','-Wextra','-Werror','-O2']
 subprocess.run(c+[str(r/'main/model.c'),str(r/'main/host.c'),'-o',str(exe)],check=True)
 for prompt in cases:
  rows=subprocess.check_output([str(exe),prompt,'--dump'],text=True).splitlines()
  got=tuple(list(map(int,row.split())) for row in rows)
  assert got==reference(prompt),repr(prompt)
 # Seeded sampler is reproducible and actually differs from greedy.
 s1=subprocess.check_output([str(exe),"the history of","--sample","123"],text=True)
 s2=subprocess.check_output([str(exe),"the history of","--sample","123"],text=True)
 assert s1==s2 and s1!=subprocess.check_output([str(exe),"the history of"],text=True)
 print("seeded sample:",s1.strip())
 # Syntax-check actual firmware entry on host with two minimal API declarations.
 # This does NOT emulate FreeRTOS or qualify ESP-IDF compilation.
 (p/'freertos').mkdir()
 (p/'freertos/FreeRTOS.h').write_text('#define pdMS_TO_TICKS(x) (x)\n')
 (p/'freertos/task.h').write_text('void vTaskDelay(unsigned int ticks);\n')
 subprocess.run(c+['-I',str(p),'-fsyntax-only',str(r/'main/app_main.c')],check=True)
 print(f'{len(cases)} independent integer parity cases; firmware entry host syntax passed (FreeRTOS declarations only)')
