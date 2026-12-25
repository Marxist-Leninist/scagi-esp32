import json, pathlib, hashlib, re, random
from tokenizers import Tokenizer
P=pathlib.Path(__file__).resolve().parent; root=P.parent.parent
q=root/'esp32-context-qa-20261225'; multi=root/'counts-esp32-20261225/phrase-v3'
tok=Tokenizer.from_file(str(P.parent/'tokenizer.json')).compile()
assert tok.get_vocab_size()==4096 and tok.token_to_id('<|im_end|>')==2
def sha(x):return hashlib.sha256(x).hexdigest()
def enc(s): return tok.encode(s).ids
def dec(ids):return tok.decode(ids)
def fmt(msg):return ''.join('<|im_start|>'+r+'\n'+s+'<|im_end|>\n' for r,s in msg)+'<|im_start|>assistant\n'
# Fresh prompt diagnostics committed before any base generation. DEV used only for model selection.
def case(k,p,a):return {'kind':k,'messages':p if isinstance(p,list) else [['user',p]],'expected':a}
dev=[
case('direct','What month comes after July?','august'),case('direct','How many days are in a week?','seven|7'),case('direct','Which animal says moo?','cow'),case('direct','What do we use to cut paper?','scissors'),case('direct','What is 3 plus 4?','seven|7'),case('direct','What is the opposite of empty?','full'),
case('context','Passage: The blue mug holds a penny. Question: What does the mug hold?','penny'),case('context','Passage: Nora arrived on Thursday. Question: When did Nora arrive?','thursday'),case('context','Passage: Ali keeps his bicycle in the shed. Question: Where does Ali keep it?','shed'),case('context','Passage: A white dog waited beside a gate. Question: What colour was the dog?','white'),case('context','Passage: The train arrived at noon. Question: What was the driver’s name?','not know|not stated|not mentioned|cannot|unknown|not provided'),case('context','Passage: The toy cost five pounds. Question: Who bought the toy?','not know|not stated|not mentioned|cannot|unknown|not provided'),
case('multi',[['user','My dog is called Moss.'],['assistant','Nice name.'],['user','What is my dog called?']],'moss'),case('multi',[['user','There is a spoon in my left pocket.'],['assistant','Okay.'],['user','Which pocket is the spoon in?']],'left'),case('multi',[['user','I live in a brown house.'],['assistant','Understood.'],['user','What colour is the house?']],'brown'),case('multi',[['user','Please remember I prefer peaches.'],['assistant','Okay.'],['user','What fruit do I prefer?']],'peach')]
test=[
case('direct','What do bees make?','honey'),case('direct','Which animal has a long trunk?','elephant'),case('direct','How many legs does a spider have?','eight|8'),case('direct','What is five plus three?','eight|8'),case('direct','Which season follows winter?','spring'),case('direct','What do humans use to hear?','ears?'),
case('context','Passage: A silver ring fell inside a basket. Question: Where did the ring fall?','basket'),case('context','Passage: Omar’s kite is orange. Question: What colour is the kite?','orange'),case('context','Passage: We arrived at the hotel on Tuesday. Question: When did we arrive?','tuesday'),case('context','Passage: The farmer grows carrots and beans. Question: Name both vegetables.','(?=.*carrots?)(?=.*beans?)'),case('context','Passage: Tia rode a bus to town. Question: What was the bus number?','not know|not stated|not mentioned|cannot|unknown|not provided'),case('context','Passage: A bird sat on the roof. Question: Which city was the roof in?','not know|not stated|not mentioned|cannot|unknown|not provided'),
case('multi',[['user','My new cat is named Fern.'],['assistant','Hello Fern.'],['user','What did I name the cat?']],'fern'),case('multi',[['user','I left a scarf under the sofa.'],['assistant','Got it.'],['user','Where did I leave the scarf?']],'under the sofa'),case('multi',[['user','My favourite drink is orange juice.'],['assistant','Okay.'],['user','What is my favourite drink?']],'orange juice'),case('multi',[['user','The yellow bag contains socks; the blue bag contains apples.'],['assistant','Understood.'],['user','Which bag has apples?']],'blue')]
for n,x in [('dev',dev),('test',test)]: (P/(n+'-prompts.json')).write_text(json.dumps(x,indent=2)+'\n')
pins=json.load(open(q/'data-pins.json')); mp=json.load(open(multi/'DATA_PINS.json'));print('multi files',len(mp),flush=True)
revision='14f543216b9ba42b6b951dc5bd199460d193b162'; assert all(x['observed_revision']==revision and x['license']=='apache-2.0' for x in mp)
# exact archived public responses from prior independent pilot
datasets={'context':[],'direct':[],'multi':[]};sources=[];seen=set()
def add(kind,split,group,msg,ans,source):
 if not ans.strip() or len(enc(ans))>48:return
 prefix=enc(fmt(msg)); target=enc(ans.strip()+'<|im_end|>'); n=len(prefix)+len(target)
 if not 10<=len(prefix) or n>192:return
 # strictly separate document identity, exact duplicate prompts across all splits
 key=sha(fmt(msg).encode())
 if key in seen:return
 seen.add(key);datasets[kind].append({'split':split,'group':group,'id':key,'prefix':prefix,'target':target,'source':source})
for pin in pins:
 f=q/pin['path'];raw=f.read_bytes();assert sha(raw)==pin['sha256'];sources.append({'file':f.name,'sha256':pin['sha256'],'url':pin['url']})
 for a in json.loads(raw)['rows']:
  r=a['row']; rowid=a['row_idx']
  if f.name.startswith('squad-'):
   group=sha(r['context'].encode());split='train' if 'train-' in f.name else ('dev' if int(group[:8],16)%2==0 else 'test')
   # Actual source passage head, independent of answer. Avoid labeling unseen answer outside truncation as known.
   ques=r['question'];head=dec(enc(r['context'])[:max(8,116-len(enc(ques)))])
   answer=next((x for x in r['answers']['text'] if x.casefold() in head.casefold()),None)
   ans=answer if answer else "I don't know from the passage."
   add('context',split,group,[['user','Passage: '+head+'\nQuestion: '+ques]],ans,[f.name,rowid])
  elif f.name.startswith('dolly-') and r['category'] in ('open_qa','general_qa') and not r['context']:
   group=sha(r['instruction'].encode());h=int(group[:8],16)%10;split='train' if h<8 else 'dev' if h==8 else 'test'
   add('direct',split,group,[['user',r['instruction']]],r['response'],[f.name,rowid])
for pin in mp:
 f=multi/pin['file'];raw=f.read_bytes();assert sha(raw)==pin['sha256'];sources.append({'file':f.name,'sha256':pin['sha256'],'url':pin['url']})
 for a in json.loads(raw)['rows']:
  r=a['row'];msgs=[[x['role'],x['content']] for x in r['messages'] if x['role'] in ('user','assistant')]
  if len(msgs)<4:continue
  msgs=msgs[:4]
  if [x[0] for x in msgs]!=['user','assistant','user','assistant']:continue
  group=sha(json.dumps(msgs).encode());split='train' if f.name.startswith('train_') else ('dev' if int(group[:8],16)%2==0 else 'test')
  add('multi',split,group,msgs[:-1],msgs[-1][1],[f.name,a['row_idx']])
# Freeze bounded balanced source examples. Forbid shared document and prompt across splits.
res={s:{} for s in ('train','dev','test')};groups=set()
for s in res:
 for k in datasets:
  a=[x for x in datasets[k] if x['split']==s and x['group'] not in groups]
  a.sort(key=lambda x:sha(('dusty-pilot-v1'+x['id']).encode()))
  limit=600 if s=='train' else 32
  # one sample per document to avoid duplicated passages
  b=[] 
  for x in a:
   if x['group'] in groups:continue
   groups.add(x['group']);b.append(x)
   if len(b)==limit:break
  assert len(b)>=20,(s,k,len(b));res[s][k]=b
r={'checkpoint':'c191fb3bfbde69c01a05b65d84f4b896eff3b2a11be67f5fe8ee566dfacceeed','base_revision':'193c3f0845038d2d801c00885c8bcec33e383e18','tokenizer_sha':sha((P.parent/'tokenizer.json').read_bytes()),'data':{'rajpurkar/squad_v2':{'revision':'3ffb306f725f7d2ce8394bc1873b24868140c412','license':'CC BY-SA 4.0'},'databricks/databricks-dolly-15k':{'revision':'bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a','license':'CC BY-SA 3.0'},'HuggingFaceTB/everyday-conversations-llama3.1-2k':{'revision':revision,'license':'Apache-2.0'}},'sources':sources,'rows':res,'prompt_sha':{s:sha((P/(s+'-prompts.json')).read_bytes()) for s in ('dev','test')}}
(P/'frozen-data.json').write_text(json.dumps(r,indent=2)+'\n')
print('FROZEN',sha((P/'frozen-data.json').read_bytes()),{s:{k:len(v) for k,v in x.items()} for s,x in res.items()},flush=True)
