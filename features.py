"""HGC-uslubidagi izohlanadigan belgilar (features) va gold 500 dataset."""
import re, unicodedata, pandas as pd, numpy as np
def norm(s):
    s=unicodedata.normalize('NFC',str(s)).lower()
    s=re.sub("[ʻʼ’‘`´]","'",s); s=re.sub(r'\s+',' ',s).strip(" .;:,()-–—_")
    return s
def toks(s): return [t for t in re.findall(r"[a-zа-яё'ʻ]+",norm(s)) if len(t)>2]
def stem(t,n=5): return t[:n]
STOP={'va','bilan','uchun','yoki','bir','shu','kabi','bo\'lgan','qilish','qiladigan','ham','har','biror','narsa','etc'}
REL={'Antonimiya':'antonym','Giperonimiya':'hypernym','Giponimiya':'hyponym','Meronimiya':'meronym','Holonimiya':'holonym'}
PART_W=("qism","a'zo","tarkib","bo'lak","bo'lag","detal","tarmog","qatlam")
NEG_W=("emas","yo'q","qarshi","teskari","aksi","zid")
def feats(w1,g1,w2,g2,rel,pool_pairs,pool_rel):
    w1,w2=norm(w1),norm(w2); t1=[t for t in toks(g1) if t not in STOP]; t2=[t for t in toks(g2) if t not in STOP]
    s1,s2={stem(t) for t in t1},{stem(t) for t in t2}
    f={}
    for r in REL.values(): f['rel_'+r]=int(rel==r)
    f['w2_in_w1']=int(len(w2)>2 and w2 in w1 and w1!=w2)          # kitobfurush ⊃ furush
    f['w1_in_w2']=int(len(w1)>2 and w1 in w2 and w1!=w2)
    f['w2_head_of_w1']=int(w1.endswith(w2) or w1.split()[-1:]==w2.split()[-1:])
    f['w2stem_in_g1']=int(any(stem(t) in s1 for t in toks(w2)))    # genus so'zi ta'rifda
    f['w1stem_in_g2']=int(any(stem(t) in s2 for t in toks(w1)))
    f['g1_last_eq_w2']=int(bool(t1) and stem(t1[-1])==stem(toks(w2)[-1]) if toks(w2) else 0)
    f['gloss_jacc']=len(s1&s2)/max(1,len(s1|s2))
    f['gloss_shared']=len(s1&s2)
    f['neg_cue']=int(any(c in norm(g1)+' '+norm(g2) for c in NEG_W))
    f['affix_ant']=int(any(a+w2.replace(a,'',1)==w1 or a+w1.replace(a,'',1)==w2 for a in ('be','no','ba')) or
                       w1.endswith('siz')!=w2.endswith('siz') and w1[:4]==w2[:4])
    f['part_cue']=int(any(c in norm(g1) for c in PART_W) or any(c in norm(g2) for c in PART_W))
    f['multiword1']=int(' ' in w1); f['multiword2']=int(' ' in w2)
    f['len_ratio']=min(len(w1),len(w2))/max(len(w1),len(w2))
    key=frozenset((w1,w2))
    f['crowd_any']=np.log1p(pool_pairs.get(key,0))                 # nechta talaba shu juftlikni bergan
    f['crowd_same']=np.log1p(pool_rel.get((key,rel),0))
    return f
def pool_index(pool):
    fam={'hypernym':'tur','hyponym':'tur','meronym':'qism','holonym':'qism','antonym':'antonym'}
    pp={}; pr={}
    inv={'hypernym':'hyponym','hyponym':'hypernym','meronym':'holonym','holonym':'meronym','antonym':'antonym'}
    for h,r,t in zip(pool['head'],pool.relation,pool.target):
        k=frozenset((h,t)); pp[k]=pp.get(k,0)+1
        for rr in {r,inv[r]}: pr[(k,rr)]=pr.get((k,rr),0)+1
    return pp,pr
