import json,hashlib,subprocess,pathlib
P=pathlib.Path
m=json.load(open('source.json'))
for name in ['config.json','tokenizer_config.json','spm.model','pytorch_model.bin']:
 r=next(v for v in m['siblings'] if v['rfilename']==name)
 p=P('model')/name
 p.parent.mkdir(exist_ok=True)
 if not p.exists():
    subprocess.run(['curl','-fsSL','--connect-timeout','10','--max-time','600','--retry','2','-o',str(p)+'.part','https://hf-mirror.com/microsoft/deberta-v3-large/resolve/'+m['sha']+'/'+name],check=True)
    P(str(p)+'.part').rename(p)
 b=p.read_bytes()
 sha=hashlib.sha256(b).hexdigest()
 if 'lfs' in r:assert sha==r['lfs']['sha256']
 else:assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==r['blobId']
 print(name,sha,flush=True)
P('verified').write_text(m['sha'])
