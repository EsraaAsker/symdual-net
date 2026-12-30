"""PHYTMO: contiguous range download of KFE and SQT lower-limb files (fewer requests than one per member)."""
import re,os,struct,zlib,time,requests
from remotezip import RemoteZip
U='https://zenodo.org/api/records/6319979/files/PHYTMO.zip/content';D='./ext/phytmo/'
with RemoteZip(U) as z:L=sorted(z.infolist(),key=lambda i:i.header_offset)
W=[i for i in L if re.search('inertial/lower.*(KFE[LR]|SQT)',i.filename)]
G=[];cur=[]
for i in W:
    if cur and (i.header_offset-(cur[-1].header_offset+cur[-1].compress_size)>400000 or i.header_offset-cur[0].header_offset>25e6):G.append(cur);cur=[]
    cur.append(i)
G.append(cur);print(len(W),len(G),sum(g[-1].header_offset+g[-1].compress_size-g[0].header_offset for g in G)/1e6,flush=True)
from concurrent.futures import ThreadPoolExecutor
def f(g):
    if all(os.path.exists(D+i.filename) and os.path.getsize(D+i.filename)==i.file_size for i in g):return
    a=g[0].header_offset;b=g[-1].header_offset+g[-1].compress_size+2000
    for t in range(8):
        try:
            r=requests.get(U,headers={'Range':f'bytes={a}-{b}'},timeout=90);assert r.status_code==206,r.status_code;break
        except Exception as e:time.sleep(3+t*3);print(repr(e)[:70],flush=True)
    c=r.content
    for i in g:
        o=i.header_offset-a;n,m=struct.unpack('<HH',c[o+26:o+30]);s=o+30+n+m;d=c[s:s+i.compress_size];d=zlib.decompress(d,-15) if i.compress_type==8 else d
        assert zlib.crc32(d)==i.CRC;p=D+i.filename;os.makedirs(os.path.dirname(p),exist_ok=True);open(p,'wb').write(d)
with ThreadPoolExecutor(3) as e:list(e.map(f,G))
print('done',sum(os.path.exists(D+i.filename) for i in W),len(W))
