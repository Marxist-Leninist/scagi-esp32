from pathlib import Path
import time,subprocess,resource,signal,os,json,hashlib
P=Path(__file__).resolve().parent;compiler=Path(os.environ['RATTLE_COMPILER']).resolve();B=Path(os.environ['RATTLE_LOGIC_BUNDLE']).resolve();expected={'compiler':(compiler,'f33002fbf311d44a0c1d4df229dbcbed5bdb06e401a992fb12f615fdc35747e0'),'logic':(B/'logic.hashes','7687711a4d6877d1e9086934145c6e92cda9b10fcd5c7fcdbdb13c5b9ca1f985'),'core_theorem':(B/'core.theorem','0b17c876bc7e2c66fc7b1ad633ba786dc7971837b3ad56b7ef5a2e7feedd4435'),'core_contracts':(B/'core.contracts','64aa0cfaec99617ede0e9135485bc82310c0601301fe4a99db3433667d042a6d'),'core_rti':(B/'core.rti','c2ae040363a50bcfe61830343995755b37359bbc3318c4bbee7c9370b8f02f6d')}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for k,(p,h) in expected.items():assert sha(p)==h,k
logic=Path(os.environ.get('RATTLE_LOGIC_ARGS',str(B/'logic.args'))).read_text().splitlines();common=['--threads','1','--crate-name','peer_layout','--library-crates','core','--checked-logic','checked','--logic-hashes','logic.hashes']+logic;withcore=common+['--interface','core.rti','--contracts','core.contracts']
def headroom():return int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))
def admission():
 vals=[]
 for i in range(3):
  a=headroom();l=float(Path('/proc/loadavg').read_text().split()[0]);vals.append([a,l]);assert a>=6*1024*1024 and l<5,(a,l);time.sleep(1)
 return vals
admit=admission();result={'pinned':{k:h for k,(p,h) in expected.items()},'admission':admit,'artifacts':{}}
def run(name,args,timeout=90):
 log=P/(name+'.log');t=time.monotonic();mx=0;reason='exit';
 def limits():resource.setrlimit(resource.RLIMIT_AS,(4*1024**3,4*1024**3))
 with log.open('wb') as o:
  p=subprocess.Popen(['taskset','-c','0','nice','-n','19',str(compiler)]+args,cwd=B,stdout=o,stderr=subprocess.STDOUT,preexec_fn=limits,start_new_session=True)
  while p.poll() is None:
   try:rss=int(next(x.split()[1] for x in Path(f'/proc/{p.pid}/status').read_text().splitlines() if x.startswith('VmRSS:')));mx=max(mx,rss)
   except (FileNotFoundError,StopIteration):rss=0
   if time.monotonic()-t>timeout or headroom()<5*1024*1024 or rss>1250000:
    reason='guard';os.killpg(p.pid,signal.SIGTERM)
    try:p.wait(timeout=5)
    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
    break
   time.sleep(.25)
  rc=p.wait()
 r={'rc':rc,'reason':reason,'rss_peak_kib':mx,'seconds':time.monotonic()-t,'log_sha256':sha(log)};result['artifacts'][name]=r;(P/'rattle-run-receipt.json').write_text(json.dumps(result,indent=2)+'\n');print(name,r,flush=True);return rc
src=P/'peer_layout.rt';theorem=P/'peer.theorem';typing=P/'peer.typing';result['source_sha256']=sha(src)
r=run('positive-theorem',['theorem']+withcore+['--antt',f'Lib.antt={P/"Lib.antt"}','--output',str(theorem),str(src)]);assert r==0
r=run('positive-typing',['typing']+withcore+['--output',str(typing),str(theorem)]);assert r==0
for m in sorted((P/'mutants').glob('*.rt')):
 rc=run(m.stem,['theorem']+withcore+['--antt',f'Lib.antt={P/"Lib.antt"}','--output',str(P/(m.stem+'.theorem')),str(m)],60);txt=(P/(m.stem+'.log')).read_text();assert rc==1 and 'has goals that its tactic' in txt,(m,rc,txt[-200:]);result['artifacts'][m.stem]['failure_line']=next(l for l in txt.splitlines() if 'has goals that its tactic' in l);result['artifacts'][m.stem]['source_sha256']=sha(m)
elf=P/'peer.elf';rc=run('native-verdict',['verdict']+common+['--output',str(elf),'core.theorem',str(theorem)],60);assert rc==0
r=subprocess.run(['timeout','5',str(elf)],capture_output=True);assert r.returncode==0;result['native_exit']=r.returncode
result['theorem_sha256']=sha(theorem);result['typing_sha256']=sha(typing);result['native_sha256']=sha(elf);(P/'rattle-run-receipt.json').write_text(json.dumps(result,indent=2)+'\n');print('FINAL',result,flush=True)
