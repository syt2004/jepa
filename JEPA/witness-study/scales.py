"""Stream action moments. For incomplete Cube use the first 90% of archive frames."""
import io,json,sys
from pathlib import Path
import numpy as np
import h5py,pyarrow as pa
from data import HERE,ROOT,Prefix

class Chain(io.RawIOBase):
    def __init__(self,paths):self.paths=iter(paths);self.f=None
    def readable(self):return True
    def readinto(self,buf):
        while True:
            if self.f is None:
                p=next(self.paths,None)
                if p is None:return 0
                self.f=p.open('rb')
            n=self.f.readinto(buf)
            if n:return n
            self.f.close();self.f=None

def main(task):
    folder=ROOT/'LeWM-Datasets'/task;path=next(folder.glob('*.zst*'))
    pieces=[path]
    if task=='cube':
        pos=path.stat().st_size
        for f in sorted((folder/'segments').glob('*.part'),key=lambda f:int(f.stem)):
            if int(f.stem)!=pos:break
            pieces.append(f);pos+=f.stat().st_size
    with pa.CompressedInputStream(pa.PythonFile(io.BufferedReader(Chain(pieces),8<<20)),'zstd') as s:
        head=s.read(32<<20);off=head.index(b'\x89HDF\r\n\x1a\n')
        with h5py.File(Prefix(head[off:])) as f:
            d=f['action']; total=len(d);limit=total if task!='cube' else int(.90*total)
            req=[]
            for lo in range(0,limit,d.chunks[0]):
                ck=d.id.get_chunk_info_by_coord((lo,0));req.append((ck.byte_offset+off,ck.size,lo))
            pos=len(head);a=np.zeros(d.shape[1]);b=a.copy();n=0
            for at,size,lo in sorted(req):
                while pos<at:
                    buf=s.read(min(at-pos,32<<20))
                    if not buf:raise EOFError(at)
                    pos+=len(buf)
                early=head[at:min(at+size,len(head))]
                tail=s.read(size-len(early)) if size>len(early) else b'';pos+=len(tail)
                x=np.frombuffer(early+tail,d.dtype).reshape(d.chunks)[:min(limit-lo,d.chunks[0])].astype(float)
                x=x[np.isfinite(x).all(1)];a+=x.sum(0);b+=(x*x).sum(0);n+=len(x)
            mu=a/n;sd=(b/n-mu**2)**.5
            (HERE/task/'scale.json').write_text(json.dumps(dict(total=total,used=limit,finite=n,mean=mu.tolist(),sd=sd.tolist())))
            print(task,n,flush=True)
if __name__=='__main__':main(sys.argv[1])
