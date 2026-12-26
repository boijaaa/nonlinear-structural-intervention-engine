from check_prompts import prefix2
from make import context,prop,scene,Path
thought='実験でもしてるのか、と先ほどまで腹を立てていたCallbackは、ふと自分でも一つ試してみたくなった。同じ誘いでも、誘うのが僕ではなく君だったら、彼女はどうするだろう。'
order4=['R','PR','PR','R','R','PR']
if __name__=='__main__':
 for n,c in enumerate(order4,49):
    text='\n\n'.join(s for s in [prefix2,context,thought,prop if 'P' in c else '',scene] if s)
    Path(f'prompts/{n:02d}.txt').write_text(text+'\n',encoding='utf8')
