"""Fetch only the needed members of the two public archives (HTTP range requests)."""
import sys,json,re,os
from remotezip import RemoteZip
from concurrent.futures import ThreadPoolExecutor
D='./ext/';w=sys.argv[1]
U=dict(phytmo='https://zenodo.org/api/records/6319979/files/PHYTMO.zip/content',gaitex='https://zenodo.org/api/records/15729056/files/data.zip/content')[w]
L=[x[0] for x in json.load(open(D+w+'_list.json'))]
if w=='phytmo':L=[x for x in L if x.startswith('inertial/lower') and re.search('KFE[LR]|SQT',x)]
else:L=[x for x in L if re.search(r'data/[^/]+/(rd|rgs)/(xsens_imu_data_segment_registered|timestamps|metadata)[^/]*$',x)]
L=[x for x in L if not os.path.exists(D+w+'/'+x)];print(len(L),flush=True)
def f(c):
    for t in range(4):
        try:
            with RemoteZip(U) as z:
                for x in c:
                    if not os.path.exists(D+w+'/'+x):z.extract(x,D+w)
            return
        except Exception as e:print(repr(e)[:100],flush=True)
n=16
with ThreadPoolExecutor(n) as e:list(e.map(f,[L[i:i+20] for i in range(0,len(L),20)] if w=='phytmo' else [[x] for x in L]))
print('done',sum(os.path.exists(D+w+'/'+x) for x in L),len(L))
