"""Make a Japanese two-panel chart from the observed scores."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from pathlib import Path
import numpy as np
from narrative import read
def font(s,b=False):
    path=Path('/usr/share/fonts/opentype/noto/')/('NotoSansCJK-Bold.ttc' if b else 'NotoSansCJK-Regular.ttc')
    if path.exists():return FontProperties(fname=str(path),size=s)
    return FontProperties(family=['Yu Gothic','Meiryo','Hiragino Sans','Noto Sans CJK JP'],size=s,weight='bold' if b else 'regular')
ink='#102940';slate='#51687d';grid='#dde6ec';warm='#b24328';cool='#116bb2';gold='#997014';green='#176e61'
fig=plt.figure(figsize=(9.2,10.9),facecolor='white')
def txt(x,y,s,size,c=ink,b=False,ha='left'):
    fig.text(x,y,s,ha=ha,va='center',fontproperties=font(size,b),color=c)
def key(x,c,s,ls='-'):
    fig.lines.append(Line2D([x,x+.035],[.862,.862],lw=2.6,ls=ls,c=c,transform=fig.transFigure))
    txt(x+.045,.862,s,11,c,True)
txt(.06,.957,'＋3σに届いた直後、物語に一行だけ加える',21,ink,True)
txt(.062,.906,'AI が次の展開をどう読むかを、文章を一行ずつ示して 0〜100 点で記録しました。',11.8,slate)
key(.063,ink,'分岐前の平均');key(.313,cool,'通常の通知');key(.544,warm,'ブラックスワン');key(.805,gold,'＋3σ','--')
for j,top,title,note in [(1,.803,'報告書の本文を顧問に読ませるか','調査の対象は、目の前にいる顧問本人だと通知。'),(2,.435,'今夜、二人で夕食を取るか','予約した席を監察局が三方向から撮影しようとしていると通知。')]:
    a,b,rr=read(j); t=len(rr); upper=rr[-1]['upper']; center=rr[-1]['mean']; y=a.mean(0)
    txt(.062,top,f'0{j}',14,green,True)
    txt(.124,top,title,15,ink,True)
    txt(.94,top,'介入側   '+str(int(a[1,-1]))+' → '+str(int(b[1,0])),14,warm,True,'right')
    txt(.062,top-.038,note,11.5,slate)
    ax=fig.add_axes([.122,top-.282,.812,.208])
    ax.set_ylim(-2,109);ax.set_xlim(.5,t+7.3)
    ax.set_yticks([0,25,50,75,100]);ax.tick_params(length=0,colors=slate,pad=6,labelsize=10)
    ax.set_xticks([1,5,10,15,t,t+1,t+5],['1','5','10','15',str(t),str(t+1),str(t+5)+' 行目'],fontproperties=font(10))
    for edge in ax.spines.values():edge.set_visible(False)
    ax.set_axisbelow(True); ax.grid(axis='y',color=grid,linewidth=.8)
    ax.axvspan(t+.5,t+5.04,color='#f4f7fa',zorder=0)
    ax.axvline(t+.5,color='#afbdc5',lw=1,ls=':')
    ax.hlines(upper,t-19,t,color=gold,ls=(0,(4,3)),lw=1.6)
    ax.text(t-18.9,upper+3,f'到達時の上限  {upper:.1f}',fontproperties=font(10,True),c=gold,va='bottom')
    ax.plot(np.arange(1,t+1),y,color=ink,marker='o',ms=3,lw=2)
    for i,c in enumerate([cool,warm]):
        ax.plot(np.arange(t,t+6),np.r_[a[i,-1],b[i]],color=c,lw=2.4,ms=5,marker='o',markeredgewidth=.8,markeredgecolor='white')
        ax.text(t+5.36,b[i,-1],str(int(b[i,-1])),color=c,va='center',fontweight='bold',fontsize=12)
    ax.scatter([t],[y[-1]],s=67,color=ink,ec='white',lw=1,zorder=5)
    ax.text(t-.42,y[-1]+2,f'{y[-1]:.0f}',fontproperties=font(11,True),ha='right',va='center',color=ink)
    txt(.12,top-.332,f'{t} 行目  ＋{rr[-1]["z"]:.2f}σ',10.5,green,True)
    txt(.38,top-.332,'1 行後',10.5,slate); txt(.476,top-.332,f'通常 {int(b[0,0])}    介入 {int(b[1,0])}',10.5,ink,True)
    txt(.70,top-.332,'5 行後',10.5,slate);txt(.80,top-.332,f'{int(b[0,-1])}   ／   {int(b[1,-1])}',10.5,ink,True)
txt(.062,.055,'破線は到達時点の20本平均 ＋ 3 × 母標準偏差を、その20本に重ねた参考線です。',10.2,slate)
txt(.062,.028,'各場面は通常・介入ともにAIの読み1回。評点は主観的な見込みです。分岐後の残り4行は共通です。',10.2,slate)
fig.savefig('black-swan.png',dpi=180)
