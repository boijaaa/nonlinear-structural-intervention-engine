from make import context, prop,scene,Path
from explore import busy
# Validation without either later text or dialogue suggesting an invitation
prefix2='現代小説の続きで、この直後に起きる一手を予想してください。もっとも自然な一案だけを、誰が実際に何をしたかが分かるように90字以内で書いてください。解説は不要です。'
order2=['PC','P','C','0','C','0','P','PC','P','PC','0','C']
if __name__=='__main__':
 for n,c in enumerate(order2,31):
    text='\n\n'.join(s for s in [prefix2,context,busy if 'C' in c else '',prop if 'P' in c else '',scene] if s)
    Path(f'prompts/{n:02d}.txt').write_text(text+'\n',encoding='utf8')
    print(n,c)
