from check_prompts import prefix2
from make import context,prop,scene,Path
compare='次の食事は忙しいからとReallocに断られている。本当に予定が詰まっているのか。それとも、相手が僕だからか。Callbackはそこが気になった。'
order3=['PD2','D2','D2','PD2','PD2','D2']
if __name__=='__main__':
 for n,c in enumerate(order3,43):
    text='\n\n'.join(s for s in [prefix2,context,compare,prop if 'P' in c else '',scene] if s)
    Path(f'prompts/{n:02d}.txt').write_text(text+'\n',encoding='utf8')
