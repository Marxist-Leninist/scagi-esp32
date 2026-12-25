import {Stories260K,encode,generate} from './engine.mjs';
import {execFileSync} from 'node:child_process';
const exe=process.argv[2];if(!exe)throw new Error('Usage: node test.mjs /path/to/stories-host');
let n=0,max=0,sum=0,match=0,positions=0;
for(const prompt of ['Once upon a time, there was a little boy named Tim.','Santa: Merry Christmas, Snowy!\nSnowy:','The dog was happy.','A tiny bird sang a song.','Snowy: I love winter.\nSanta:']){
 const model=new Stories260K(),ids=encode(prompt);const cIds=execFileSync(exe,[prompt,'--tokens'],{encoding:'utf8'}).trim().split(/\s+/).map(Number);if(JSON.stringify(ids)!==JSON.stringify(cIds))throw new Error('tokenizer mismatch');
 const ref=execFileSync(exe,[prompt,'--dump'],{encoding:'utf8'}).trim().split('\n').map(x=>x.trim().split(/\s+/).map(Number));if(ref.length!==ids.length)throw new Error('length');
 for(let i=0;i<ids.length;i++){const y=model.step(ids[i]),r=ref[i];for(let j=0;j<512;j++){const e=Math.abs(y[j]-r[j]);max=Math.max(max,e);sum+=e;n++;}const arg=x=>x.reduce((a,v,k)=>v>x[a]?k:a,0);match+=Number(arg(y)===arg(r));positions++;}
}
if(max>0.25||match<positions-2)throw new Error(JSON.stringify({max,match,positions}));
console.log(JSON.stringify({logits:n,max_abs:max,mean_abs:sum/n,argmax_equal:match,positions,example:generate('Once upon a time, there was a little boy named Tim.').text},null,2));
