import pathlib,json,hashlib,urllib.request,urllib.parse,concurrent.futures
P=pathlib.Path(__file__).resolve().parent; expected={x['file']:x for x in json.loads((P/'fresh-data-pins.json').read_text())}
spec=[('HuggingFaceTB/everyday-conversations-llama3.1-2k','default','train_sft',i,'new-every') for i in range(1000,2200,100)]+[('HuggingFaceTB/everyday-conversations-llama3.1-2k','default','test_sft',100,'fresh-every-test')]+[('databricks/databricks-dolly-15k','default','train',i,'new-dolly') for i in range(250,15000,1000)]
rev={'HuggingFaceTB/everyday-conversations-llama3.1-2k':'14f543216b9ba42b6b951dc5bd199460d193b162','databricks/databricks-dolly-15k':'bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a'}
def check():
 for ds,r in rev.items():
  with urllib.request.urlopen('https://huggingface.co/api/datasets/'+ds,timeout=50) as f:assert json.load(f)['sha']==r
check()
def get(a):
 ds,c,sp,i,n=a;url='https://datasets-server.huggingface.co/rows?'+urllib.parse.urlencode(dict(dataset=ds,config=c,split=sp,offset=i,length=100));p=P/f'{n}-{i}.json'
 try:
  if not p.exists():
   with urllib.request.urlopen(url,timeout=50) as f:b=f.read()
   assert json.loads(b)['rows'];p.write_bytes(b)
  b=p.read_bytes();assert hashlib.sha256(b).hexdigest()==expected[p.name]['sha256'] and len(json.loads(b)['rows'])==expected[p.name]['n'];return dict(file=p.name,url=url,sha256=hashlib.sha256(b).hexdigest(),n=len(json.loads(b)['rows']),revision=rev[ds])
 except Exception as e:return dict(file=p.name,error=str(e))
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as e:
 out=[]
 for r in e.map(get,spec):out.append(r);print(r,flush=True)
check();assert not any('error' in x for x in out)
