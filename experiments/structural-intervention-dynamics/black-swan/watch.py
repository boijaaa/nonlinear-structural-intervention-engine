"""Streaming, one-shot Bollinger intervention on an externally measured expectation score."""
from collections import deque
from math import isfinite
from statistics import fmean,pstdev
import argparse
class Watch:
    def __init__(self,n=20,k=3.,lag=False):
        self.n=n;self.k=k;self.lag=lag
        self.window=deque(maxlen=n)
        self.triggered=False;self.t=0
    def update(self,value):
        x=float(value)
        if not isfinite(x):raise ValueError("finite values only")
        self.t+=1
        if not self.lag:self.window.append(x)
        full=len(self.window)==self.n
        mid,sd=(fmean(self.window),pstdev(self.window)) if full else (None,None)
        if self.lag:self.window.append(x)
        valid=full and sd>1e-12
        upper=mid+self.k*sd if full else None
        z=(x-mid)/sd if valid else None
        fire=valid and not self.triggered and x>=upper
        if fire:self.triggered=True
        return dict(step=self.t,score=x,mean=mid,sd=sd,upper=upper,z=z,fire=fire)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--early',action='store_true',help='Use previous 10 values, excluding the one just entered.')
    parser.add_argument('--line',default='ここで、期待の前提を変える事実を一つだけ入れてください。')
    args=parser.parse_args()
    w=Watch(10,3,True) if args.early else Watch()
    print('見込みの評点を1行に1つ入力。空行で終了。')
    while True:
        try:line=input('> ').strip()
        except EOFError:break
        if not line:break
        try:r=w.update(line)
        except ValueError:
            print('有限の数値を入力してください。');continue
        if r['upper'] is not None:print(f"{w.t}  上限 {r['upper']:.3f}  評点 {r['score']:.2f}")
        if r['fire']:print('＋3σ 到達  '+args.line)
