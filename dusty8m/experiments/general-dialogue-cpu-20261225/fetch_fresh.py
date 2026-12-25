import urllib.request, urllib.parse, hashlib, json, pathlib,time
P=pathlib.Path(__file__).parent/'fresh-source';sources=[]
datasets=[('rajpurkar/squad_v2','3ffb306f725f7d2ce8394bc1873b24868140c412','squad_v2','validation','squad-val',list(range(100,10100,1000))+list(range(200,10200,1000))),('databricks/databricks-dolly-15k','bdd27f4d94b9c1f951818a7da7ea5dbff1a','default','train','dolly',list(range(100,15100,1000)))]
def get(u):
 with urllib.request.urlopen(u,timeout=25) as r:return r.read(3_000_000)
for ds,rev,cfg,split,name, offsets in datasets:
 metadata='https://huggingface.co/api/datasets/'+ds
 assert json.loads(get(metadata))['sha']==rev
 for off in offsets:
  url='https://datasets-server.huggingface.co/rows?'+urllib.parse.urlencode({'dataset':ds,'config':cfg,'split':split,'offset':off,'length':100})
  raw=get(url);r=json.loads(raw);assert r.get('rows') and all(x['row_idx']==off+i for i,x in enumerate(r['rows']))
  f=P/(name+'-fresh-'+str(off)+'.json');f.write_bytes(raw);sources.append({'path':f.name,'url':url,'sha256':hashlib.sha256(raw).hexdigest(),'n':len(r['rows']),'revision':rev,'dataset':ds})
  print(f.name,len(r['rows']),flush=True)
 assert json.loads(get(metadata))['sha']==rev
(P/'manifest.json').write_text(json.dumps(sources,indent=2)+'\n');print('DONE',len(sources))
