import urllib.request,urllib.parse,concurrent.futures,json,hashlib,pathlib
p=pathlib.Path(__file__).resolve().parent
expected={x['path']:x for x in json.loads((p/'data-pins.json').read_text())}
revs={'rajpurkar/squad_v2':'3ffb306f725f7d2ce8394bc1873b24868140c412','databricks/databricks-dolly-15k':'bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a'}
def pins():
 for ds,rev in revs.items():
  with urllib.request.urlopen('https://huggingface.co/api/datasets/'+ds,timeout=60) as f:assert json.load(f)['sha']==rev
pins()
spec=[('rajpurkar/squad_v2','squad_v2','train',i,'squad-train') for i in range(0,40000,2000)]+[('rajpurkar/squad_v2','squad_v2','validation',i,'squad-val') for i in range(0,11000,1000)]+[('databricks/databricks-dolly-15k','default','train',i,'dolly') for i in range(0,15000,500)]
def get(x):
 ds,cf,sp,i,name=x; url='https://datasets-server.huggingface.co/rows?'+urllib.parse.urlencode(dict(dataset=ds,config=cf,split=sp,offset=i,length=100)); path=p/f'{name}-{i}.json'
 try:
  if not path.exists():
   with urllib.request.urlopen(url,timeout=50) as f: b=f.read()
   z=json.loads(b);assert len(z['rows'])>0; path.write_bytes(b)
  b=path.read_bytes();z=json.loads(b);assert hashlib.sha256(b).hexdigest()==expected[path.name]['sha256'] and len(z['rows'])==expected[path.name]['n']; return dict(path=path.name,url=url,sha256=hashlib.sha256(b).hexdigest(),n=len(z['rows']))
 except Exception as e: return dict(path=path.name,error=str(e))
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as e:
 r=[]
 for x in e.map(get,spec):r.append(x);print(x,flush=True)
 assert len(r)==len(expected) and not any('error' in x for x in r)
pins()
