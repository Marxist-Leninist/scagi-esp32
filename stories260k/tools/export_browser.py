"""Encode exact C weight arrays to an offline browser JS module."""
import pathlib,re,struct,base64,hashlib,json
R=pathlib.Path(__file__).resolve().parents[2];h=(R/'stories260k/main/stories_weights.h').read_text()
out={}
for typ,name,n,body in re.findall(r'static const (int8_t|float|unsigned char|uint16_t) (\w+)\[(\d+)\] = \{([^}]+)\};',h):
 fmt={'int8_t':'b','float':'f','unsigned char':'B','uint16_t':'H'}[typ]
 x=[float(v.rstrip('f')) if typ=='float' else int(v) for v in body.split(',')]
 assert len(x)==int(n)
 out[name]={'type':typ,'base64':base64.b64encode(struct.pack('<'+fmt*len(x),*x)).decode()}
assert len(out)==22
p=R/'stories260k/browser/weights.mjs';p.write_text('export const weightData = '+json.dumps(out,separators=(',',':'))+';\n')
print('browser weights',p.stat().st_size,hashlib.sha256(p.read_bytes()).hexdigest())
