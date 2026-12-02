import pandas as pd, json, sys
from features import *
k=pd.read_excel(sys.argv[1],sheet_name='Kalit_500',dtype=str)
fin=pd.read_excel(sys.argv[2],sheet_name='Barcha_gaplar',dtype=str)[['ID','YAKUNIY BAHO']]
g=k.merge(fin,on='ID')
g['relation']=g.Relation.map(REL); g['label']=(g['YAKUNIY BAHO']=="TO'G'RI").astype(int)
pool=pd.read_csv('candidate_pool.csv',dtype=str); pp,pr=pool_index(pool)
F=pd.DataFrame([feats(a,b,c,d,r,pp,pr) for a,b,c,d,r in zip(g["1-so'z"],g["1-so'z ta'rifi"],g["2-so'z"],g["2-so'z ta'rifi"],g.relation)])
out=pd.concat([g[['ID','relation','Daraja',"1-so'z","1-so'z ta'rifi","2-so'z","2-so'z ta'rifi",'Manba fayl','YAKUNIY BAHO','label']].reset_index(drop=True),F],axis=1)
out.to_csv('gold_500.csv',index=False); print(out.shape, out.label.mean().round(3)); print(F.describe().T[['mean']].round(3).T.to_string())
