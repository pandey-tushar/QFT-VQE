import zlib,re,sys,os
def extract(path):
    d=open(path,'rb').read(); pages=[]
    for m in re.finditer(rb'stream\r?\n',d):
        s=m.end(); e=d.find(b'endstream',s)
        if e<0: continue
        try: t=zlib.decompress(d[s:e])
        except Exception: continue
        if not (b'Tj' in t or b'TJ' in t): continue
        # reject font programs
        if t.count(b'\x00')>len(t)//8: continue
        txt=[]
        for mm in re.finditer(rb'\[((?:[^\[\]\\]|\\.)*)\]\s*TJ|\(((?:[^()\\]|\\.)*)\)\s*Tj',t):
            g=mm.group(1) or mm.group(2) or b''
            for p in re.finditer(rb'\((?:[^()\\]|\\.)*\)',g if mm.group(1) else b'('+g+b')'):
                txt.append(p.group()[1:-1])
        s2=b' '.join(txt).decode('latin1')
        s2=re.sub(r'\\(\d{1,3})',lambda m:chr(int(m.group(1),8)),s2)
        s2=re.sub(r'\s+',' ',s2).strip()
        if len(s2)>60: pages.append(s2)
    return pages
for p in extract(sys.argv[1]):
    print("\n----- STREAM -----"); print(p[:8000])
