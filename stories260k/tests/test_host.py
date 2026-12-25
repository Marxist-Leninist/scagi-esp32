"""Actual quantized C forward vs original pretrained native C reference."""
import ctypes as C, json,pathlib,subprocess,sys,tempfile,numpy as np
import sentencepiece as sp
R=pathlib.Path(__file__).resolve().parents[2];DATA=R/'data/pretrained'
cc=['cc','-std=c11','-Wall','-Wextra','-Werror','-O2']
with tempfile.TemporaryDirectory() as work:
 p=pathlib.Path(work);exe=p/'stories';libfile=p/'stories.so'
 subprocess.run(cc+[str(R/'stories260k/main/stories.c'),str(R/'stories260k/main/host.c'),'-lm','-o',str(exe)],check=True)
 subprocess.run(cc+['-fPIC','-shared',str(R/'stories260k/main/stories.c'),'-lm','-o',str(libfile)],check=True)
 lib=C.CDLL(str(libfile));lib.stories_new.restype=C.c_void_p;lib.stories_reset.argtypes=[C.c_void_p];lib.stories_free.argtypes=[C.c_void_p];lib.stories_step.argtypes=[C.c_void_p,C.c_int];lib.stories_step.restype=C.POINTER(C.c_float);lib.stories_state_bytes.restype=C.c_size_t
 state=lib.stories_new();assert state
 tok=sp.SentencePieceProcessor(model_file=str(DATA/'tok512.model'))
 prompts=['Once upon a time, there was a little boy named Tim.','Santa: Merry Christmas, Snowy!\nSnowy:','The dog was happy.','A tiny bird sang a song.','Snowy: I love winter.\nSanta:']
 cases=[]
 for text in prompts:
  ids=list(map(int,subprocess.check_output([str(exe),text,'--tokens'],text=True).split()))
  expected=tok.encode(text,add_bos=True)
  # Native C BPE adds dummy prefix and preserves whitespace; SentencePiece
  # may normalize newline differently. Require exact upstream tokenizer separately.
  raw=subprocess.check_output([str(DATA/'upstream/check_tokens'),str(DATA/'tok512.bin'),text],text=True)
  assert ids==list(map(int,raw.split()))
  lib.stories_reset(state)
  out=np.stack([np.ctypeslib.as_array(lib.stories_step(state,t),shape=(512,)).copy() for t in ids])
  f32=np.array([[float(x) for x in line.split()] for line in subprocess.check_output([str(DATA/'upstream/check_logits'),str(DATA/'stories260K.bin'),*map(str,ids)],text=True).splitlines()])
  assert np.isfinite(out).all()
  cases.append({'prompt':text,'tokens':len(ids),'sentencepiece_ids_equal':ids==expected,'logits':out.size,'max_abs':float(abs(out-f32).max()),'mean_abs':float(abs(out-f32).mean()),'argmax_equal':int((out.argmax(-1)==f32.argmax(-1)).sum())})
 # Frozen test first 32 docs prefixes, exact same native ids and targets.
 stem=R/'data/stories260k/test_native';z=np.load(str(stem)+'_ids.npy');off=np.load(str(stem)+'_offsets.npy')
 n=0;loss=[0.,0.];correct=[0,0]
 for j in range(32):
  ids=z[off[j]:off[j+1]][:65].tolist();lib.stories_reset(state)
  pred=[np.stack([np.ctypeslib.as_array(lib.stories_step(state,t),shape=(512,)).copy() for t in ids[:-1]]),np.array([[float(x) for x in line.split()] for line in subprocess.check_output([str(DATA/'upstream/check_logits'),str(DATA/'stories260K.bin'),*map(str,ids[:-1])],text=True).splitlines()])]
  y=np.array(ids[1:]);n+=len(y)
  for k,a in enumerate(pred):
   b=a-a.max(axis=1,keepdims=True);loss[k]+=float(np.log(np.exp(b).sum(axis=1)).sum()-b[np.arange(len(y)),y].sum());correct[k]+=int((a.argmax(1)==y).sum())
 report={'prompt_parity':cases,'quantized_nll':loss[0]/n,'fp32_nll':loss[1]/n,'quantized_accuracy':correct[0]/n,'fp32_accuracy':correct[1]/n,'test_positions':n,'state_bytes':lib.stories_state_bytes()}
 lib.stories_free(state)
 print(json.dumps(report,indent=2));(R/'stories260k/tests/host_results.json').write_text(json.dumps(report,indent=2)+'\n')
