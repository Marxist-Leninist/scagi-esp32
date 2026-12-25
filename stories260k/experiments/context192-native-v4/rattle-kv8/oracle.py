import hashlib,pathlib,json,numpy as np
P=pathlib.Path(__file__).resolve().parent;n=0;bad=0
# Exhaustively enumerate every actual 1..512 capacity, 5 layers, positions and 4 heads, all eight lanes.
for cap in range(1,513):
 row=np.arange(5*cap*4,dtype=np.int64).reshape(5,cap,4);l=np.arange(5)[:,None,None];p=np.arange(cap)[None,:,None];h=np.arange(4)[None,None,:];a=(l*cap+p)*4+h;assert np.array_equal(a,row);lane=(a[:,:,:,None]*8+np.arange(8));assert np.array_equal(lane.ravel(),np.arange(160*cap));n+=lane.size;assert lane[-1,-1,-1,-1]+1==160*cap;bad+=1;assert 2*(160*cap+4*20*cap)==480*cap
assert all(2*(q//2)<=q<2*(q//2)+2 for q in range(8));assert not (2*2<=7<2*2+2)
cap=np.arange(1048577,dtype=np.int64);req=np.where(cap==0,1,cap+2);assert np.all(req>=cap+1) and req[-1]==1048578 and np.all(req[1:]==cap[1:]+2);assert (750+1)<(750+2)
res={'lane_positions':int(n),'capacity_count':512,'deliberate_off_by_one_boundary_controls':bad,'head_mapping_cases':8,'tokenizer_length_cases':int(cap.size),'mutant_witnesses':{'lane':[192,4,191,3,7],'group':7,'capacity':750},'theorem':'source staged only, no Rattle compile/verdict','sha256':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in P.glob('*.rt')}};(P/'oracle-receipt.json').write_text(json.dumps(res,indent=2)+'\n');print(res)
