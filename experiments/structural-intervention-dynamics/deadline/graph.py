import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.ticker import FuncFormatter
from pathlib import Path
font_path=Path('/usr/share/fonts/opentype/noto')
def font(size,bold=False):
    p=font_path/('NotoSansCJK-Bold.ttc' if bold else 'NotoSansCJK-Regular.ttc')
    if p.exists():return fm.FontProperties(fname=str(p),size=size)
    return fm.FontProperties(family=['Yu Gothic','Meiryo','Hiragino Sans','Noto Sans CJK JP'],weight='bold' if bold else 'regular',size=size)
ink='#142940';sub='#50657A';line='#DFE6EC';paper='#FCFDFE';blue='#135AC3';amber='#D77B07';green='#007E62';red='#C54442';purple='#6440A9'
import csv
fig=plt.figure(figsize=(8.3,8.9),facecolor=paper)
def txt(x,y,s,size=12,c=ink,b=False,ha='left'):
    fig.text(x,y,s,color=c,fontproperties=font(size,b),ha=ha,va='center')
def linekey(y,xx,color,s):
    fig.lines.append(plt.Line2D([xx,xx+.037],[y,y],transform=fig.transFigure,color=color,lw=3,solid_capstyle='round'))
    txt(xx+.046,y,s,11,ink)
def axis(rect):
    a=fig.add_axes(rect,facecolor=paper)
    for edge in a.spines.values():edge.set_visible(False)
    a.tick_params(colors=sub,length=0,labelsize=11,pad=6)
    a.grid(axis='y',color=line,lw=.85);a.set_axisbelow(True)
    return a
txt(.064,.955,'SIE   ×   NL-SIE     /     1610035   ·   d3 +0.050',11,sub,True)
txt(.062,.898,'刺激を外す最後の機会は、時点15',21,ink,True)
txt(.065,.849,'1ステップ待つと、刺激を外しても時点24で発動しました。',12,sub)
linekey(.797,.086,ink,'刺激を継続')
linekey(.797,.365,green,'時点15で外す')
linekey(.797,.671,amber,'時点16で外す')
d=np.genfromtxt('example.csv',delimiter=',',names=True,encoding='utf-8-sig')
a=axis([.12,.494,.823,.268])
a.set(xlim=(10,29),ylim=(-.04,1.07),xticks=[10,12,15,16,18,20,22,24,26,28],yticks=[0,.35,.7,1])
a.axhline(.7,ls='--',color=sub,lw=1.1)
a.axvspan(15,16,color='#FCEAC9')
for t,c in [(15,green),(16,amber)]:a.axvline(t,ls=':',lw=1.3,color=c)
for key,c,first in [('unchanged',ink,20),('remove_critical',amber,24),('remove_last_safe',green,0)]:
    y=d[key]
    a.plot(d['t'],y,lw=2.4,c=c)
    if first:
        a.scatter([first],[y[first]],s=70,c=c,zorder=6,edgecolor=paper,lw=1)
        a.text(first-.3,y[first]+.04,str(first),ha='right',color=c,fontproperties=font(12,True))
a.text(10.35,.738,'発動水準 0.70',color=sub,fontproperties=font(11))
a.text(10.5,.355,'警告',color=green,fontproperties=font(12,True))
a.annotate('',xy=(15,.14),xytext=(11.85,.36),arrowprops={'arrowstyle':'->','color':green,'lw':1.5})
a.text(24.2,.14,'時点96まで未発動',ha='center',color=green,fontproperties=font(10.5,True))
txt(.524,.429,'横軸は刺激開始後のステップ数。縦軸は2つのゲートのうち低い方の値。',10.5,sub,False,'center')
txt(.062,.359,'警告は臨界点の何ステップ前に出たか',15.5,ink,True)
txt(.065,.312,'新しい合成データで、臨界点が一つに定まった2,735候補を集計',11,sub)
from collections import Counter
tally=Counter(r['status'] for r in csv.DictReader(open('decisions.csv',encoding='utf-8-sig')))
for j,(key,label,c) in enumerate([('exact','1ステップ前',green),('two_before','2ステップ前',blue),('early','3ステップ以上前','#87ACCC'),('late','臨界点以降',red)]):
    y=.247-.059*j;rate=tally[key]/2735
    txt(.277,y,label,11.5,ink,False,'right')
    fig.add_artist(plt.Rectangle((.31,y-.014),.446,.028,transform=fig.transFigure,facecolor='#E9EFF4'))
    fig.add_artist(plt.Rectangle((.31,y-.014),rate*.446,.028,transform=fig.transFigure,facecolor=c))
    txt(.944,y,f"{tally[key]:,} 件  {rate:.1%}",11.5,ink,True,'right')
fig.savefig('sie-deadline.png',dpi=180,facecolor=paper)
