# Source-only second pilot. Tested separately; raw public datasets not redistributed.
import json, pathlib, hashlib, re, random
from tokenizers import Tokenizer
P=pathlib.Path(__file__).resolve().parent; root=P.parent.parent
q=root/'esp32-context-qa-20261225';multi=root/'counts-esp32-20261225/phrase-v3'
tok=Tokenizer.from_file(str(P.parent/'tokenizer.json')).compile()
def sha(x):return hashlib.sha256(x).hexdigest()
def enc(s):return tok.encode(s).ids
def dec(a):return tok.decode(a)
def fmt(msg):return ''.join('<|im_start|>'+r+'\n'+s+'<|im_end|>\n' for r,s in msg)+'<|im_start|>assistant\n'
def context(passg,ques):return 'Read the passage and answer the question briefly. If the answer is not stated, say Unknown.\nPassage: '+passg+'\nQuestion: '+ques
def case(k,p,a):return {'kind':k,'messages':p if isinstance(p,list) else [['user',p]],'expected':a}
def c(p,q,x):return case('unknown' if x=='unknown' else 'context',context(p,q),x)
def m(p,q,x):return case('multi',[['user',p],['assistant','Understood.'],['user',q]],x)
dev=[case('direct','What do people wear on their feet?','shoes'),case('direct','What is one plus three?','four|4'),case('direct','What is the opposite of night?','day'),case('direct','What do chickens lay?','eggs'),c('A bottle of milk is on the shelf.','What is in the bottle?','milk'),c('The keys are under a cushion.','Where are the keys?','under a cushion|under the cushion'),c('The runner finished in June.','In what month did the runner finish?','june'),c('Mira bought a book.','What was the colour of the book?','unknown'),c('A child waved at a bus.','Where was the bus going?','unknown'),m('I put a coin in a box.','What did I put in the box?','coin'),m('Our picnic is on Saturday.','When is our picnic?','saturday'),m('The little goat is called Pipkin.','What is the goat called?','pipkin'),m('My jacket is orange.','What colour is my jacket?','orange')]
test=[case('direct','What do we call a baby dog?','puppy'),case('direct','How many fingers are on one hand?','five|5'),case('direct','What is the opposite of tall?','short'),case('direct','What number comes after nine?','ten|10'),c('The glass was filled with lemonade.','What did the glass contain?','lemonade'),c('Finn’s yellow boots are by the window.','Where are the boots?','by the window'),c('The festival opened on Wednesday.','On what day did it open?','wednesday'),c('A small red boat tied up at the dock.','Who owned the boat?','unknown'),c('A musician played a song at the park.','What was the song called?','unknown'),m('My notebook is green.','What colour is my notebook?','green'),m('I named the turtle Doodle.','What is the turtle called?','doodle'),m('My biscuits are in the kitchen cupboard.','Where did I say the biscuits are?','kitchen cupboard'),m('I have a meeting on Friday.','When is my meeting?','friday')]
for s,cases in [('dev',dev),('test',test)]: (P/('balanced-'+s+'-prompts.json')).write_text(json.dumps(cases,indent=2)+'\n')
old=json.loads((P/'frozen-data.json').read_text());old_groups={r['group'] for s in old['rows'].values() for a in s.values() for r in a}
old_hold={r['group'] for s in ['dev','test'] for a in old['rows'][s].values() for r in a}
res={s:{k:[] for k in ('context','unknown','direct','multi')} for s in ('train','dev','test')};seen=set()
def mk(k,s,g,msg,ans,src):
 prefix=enc(fmt(msg));target=enc(ans.strip()+'<|im_end|>');ident=sha(fmt(msg).encode())
 if not ans.strip() or len(target)>48 or len(prefix)+len(target)>192 or ident in seen:return
 seen.add(ident);res[s][k].append({'split':s,'group':g,'id':ident,'prefix':prefix,'target':target,'source':src})
fresh=json.load(open(P/'fresh-source/manifest.json')); source_pins=[(q,p) for p in json.load(open(q/'data-pins.json'))]+[(P/'fresh-source',p) for p in fresh]
for folder,pin in source_pins:
 f=folder/pin['path']; raw=f.read_bytes();assert sha(raw)==pin['sha256']
 for a in json.loads(raw)['rows']:
  r=a['row'];rowid=a['row_idx'];name=f.name
  if name.startswith('squad-'):
   g=sha(r['context'].encode())
   # Native heldout partition by ARTICLE title, not by para. Existing pilot groups excluded.
   s='train' if 'train-' in name else ('dev' if int(sha(r['title'].encode())[:8],16)%2==0 else 'test')
   if (s!='train' and g in old_groups) or (s=='train' and g in old_hold):continue
   question=r['question'];head=dec(enc(r['context'])[:max(8,106-len(enc(question)))])
   # Head and query form independent of annotated answer location. Only label if exact visible.
   ans=next((x for x in r['answers']['text'] if x.casefold() in head.casefold()),None)
   k='context' if ans else 'unknown';fmt1=context(head,question)
   # Real SQuAD source passage, sometimes as a prior user turn. No answer is injected.
   msg=[['user',fmt1]] if int(g[:8],16)%2==0 else [['user','Read this passage: '+head],['assistant','Understood.'],['user','Answer briefly, or say Unknown if not stated. '+question]]
   mk(k,s,g,msg,ans or 'Unknown.',[name,rowid])
  elif name.startswith('dolly-') and r['category'] in ('open_qa','general_qa') and not r['context']:
   g=sha(r['instruction'].encode());h=int(g[:8],16)%10;s='train' if h<8 else 'dev' if h==8 else 'test'
   if (s!='train' and g in old_groups) or (s=='train' and g in old_hold):continue
   mk('direct',s,g,[['user',r['instruction']]],r['response'],[name,rowid])
for pin in json.load(open(multi/'DATA_PINS.json')):
 f=multi/pin['file'];raw=f.read_bytes();assert sha(raw)==pin['sha256']
 for a in json.loads(raw)['rows']:
  msgs=[[x['role'],x['content']] for x in a['row']['messages'] if x['role'] in ('user','assistant')][:4]
  if [x[0] for x in msgs]!=['user','assistant','user','assistant']:continue
  g=sha(json.dumps(msgs).encode());s='train' if f.name.startswith('train_') else ('dev' if int(g[:8],16)%2==0 else 'test')
  if (s!='train' and g in old_groups) or (s=='train' and g in old_hold):continue
  mk('multi',s,g,msgs[:-1],msgs[-1][1],[f.name,a['row_idx']])
# Keep distinct public passage groups globally. Balance positive and negative source examples exactly.
groups=set()
train_counts={}
for s in res:
 for k,a in res[s].items():
  b=[]
  for x in sorted(a,key=lambda x:sha(('balanced-v2-'+x['id']).encode())):
   g=x['group']
   if s=='train':
    if train_counts.get(g,0)>=3:continue
    train_counts[g]=train_counts.get(g,0)+1
    groups.add(g);b.append(x)
   else:
    if g in groups:continue
    groups.add(g);b.append(x)
  res[s][k]=b
 n=min(len(res[s]['context']),len(res[s]['unknown']),300 if s=='train' else 24)
 assert n>=8,(s,n)
 for k in ('context','unknown'):res[s][k]=res[s][k][:n]
 # Keep direct/multi real data where available; novel generation prompts separate.
 for k in ('direct','multi'):res[s][k]=res[s][k][:500 if s=='train' else 24]
 assert all(res[s][k] for k in ('context','unknown'))
 if s=='train':assert all(res[s][k] for k in ('direct','multi'))
initial=json.loads((P/'balanced-frozen-initial.json').read_text()); held={r['group'] for split in ('dev','test') for a in initial['rows'][split].values() for r in a};
assert not ({r['group'] for a in res['train'].values() for r in a}&held)
for split in ('dev','test'):res[split]=initial['rows'][split]
# Keep full source provenance and no original test group in new holdout.
for s in ('dev','test'):assert not ({x['group'] for a in res[s].values() for x in a}&old_groups)
r={'old_frozen_sha256':sha((P/'frozen-data.json').read_bytes()),'data':old['data'],'sources':old['sources']+fresh,'tokenizer_sha':old['tokenizer_sha'],'rows':res,'prompt_sha':{s:sha((P/('balanced-'+s+'-prompts.json')).read_bytes()) for s in ('dev','test')},'note':'Balanced source categories; context head crop independent of answer, unknown label for absent. Actual passage reused as earlier user turn on half. Newly frozen generation tests. Old holdout groups excluded from all current training and new holdout.'}
(P/'balanced-frozen-data.json').write_text(json.dumps(r,indent=2)+'\n');print('FROZEN',sha((P/'balanced-frozen-data.json').read_bytes()),{s:{k:len(v) for k,v in a.items()} for s,a in res.items()})
