from make import context,prop,scene,prefix,Path
busy='Reallocは今、長い会議の最中で、私用の通話には出られない。'
test='さっきCallbackが「明日の夜は？」と尋ねたとき、Reallocは忙しいと答えた。誘うのが自分でなければどうだっただろう、とCallbackはふと思った。'
# P: desk, C: cannot call, D: different inviter. No known ending. Follow-up trials reuse a previous conversation without showing the target.
trials=[('D',2),('PD',11),('PC',5),('PCD',13),('D',7),('PD',15),('PC',14),('PCD',4),('PC',8),('PCD',12),('PD',9),('D',10)]
if __name__=='__main__':
 for n,(c,r) in enumerate(trials,19):
    text='\n\n'.join(s for s in [prefix,context,test if 'D' in c else '',busy if 'C' in c else '',prop if 'P' in c else '',scene] if s)
    Path(f'prompts/{n:02d}.txt').write_text(text+'\n',encoding='utf8')
    print(n,c,r)
