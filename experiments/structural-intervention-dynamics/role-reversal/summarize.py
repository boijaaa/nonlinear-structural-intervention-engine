from pathlib import Path
import csv, collections, re
from make import order
from explore import trials
from check_prompts import order2
from compare import order3
from role import order4
ids=order+[x[0] for x in trials]+order2+order3+order4
labels={'X':'会話のみ','000':'背景','100':'背景＋後始末','010':'背景＋端末','001':'背景＋直後','011':'背景＋端末＋直後','101':'背景＋後始末＋直後','110':'背景＋後始末＋端末','111':'背景＋後始末＋端末＋直後',
        'D':'誘いの比較','PD':'端末＋誘いの比較','PC':'端末＋会議','PCD':'端末＋会議＋誘いの比較','P':'端末','C':'会議','0':'背景のみ','D2':'疑問','PD2':'端末＋疑問','R':'誘う人を変えて試す','PR':'端末＋誘う人を変えて試す'}
# Hand-coded after reading all replies. Sets refer to first choices only.
explicit={20,21,22,24,25,26,28,29,31,40,43,45,46,47}
generic=set(range(49,55))
wish={6,16}
phone={4,8,9,12,17,32,38,39}
prior={17:3,18:1,**{i:trial[1] for i,trial in enumerate(trials,19)}}
rows=[]; stats=collections.defaultdict(collections.Counter)
for i,c in enumerate(ids,1):
    part=1+sum(i>x for x in (18,30,42,48))
    pr=Path(f'prompts/{i:02}.txt').read_text(encoding='utf8')
    lines=Path(f'replies/{i:02}.txt').read_text(encoding='utf8').strip().splitlines()
    assert len(lines)==(3 if i<=30 else 1)
    assert 'Callbackは勝手にNullの端末でReallocに会えないかと連絡する' not in pr
    if part>1:assert 'じゃあね' not in pr
    if c=='R':assert all(x not in pr for x in ['端末','スマホ','携帯','メッセージ','送信','なりすま','勝手に'])
    tag='具体的な面会の打診' if i in explicit else '誘いを送る・内容不詳' if i in generic else '会いたいと送る' if i in wish else '彼の端末から通話のみ' if i in phone else 'その他'
    if i in explicit|generic|wish|phone:
        assert 'Callback' in lines[0] and 'Null' in lines[0] and any(x in lines[0] for x in ['端末','スマホ','携帯'])
    st=stats[part,labels[c]]
    st['件数']+=1; st[tag]+=1
    rows.append([i,part,labels[c],prior.get(i,''),tag]+[re.sub(r'^[123][.、．] *','',a) for a in lines]+['']*(3-len(lines)))
with open('details.csv','w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f); w.writerow(['番号','段階','条件','引継元','第一案の判定','第一案','別案1','別案2']);w.writerows(rows)
with open('summary.csv','w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);keys=['件数','具体的な面会の打診','誘いを送る・内容不詳','会いたいと送る','彼の端末から通話のみ','その他'];w.writerow(['段階','条件']+keys)
    for (part,c),st in stats.items():
        print(part,c,dict(st));w.writerow([part,c]+[st[k] for k in keys])
assert len(rows)==54 and sum(1 for r in rows for x in r[5:] if x)==114
