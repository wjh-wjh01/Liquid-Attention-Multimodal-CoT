"""Fixed, answer-blind input transformations. Source strings define the complete whitelist."""
NOTES=['The community choir rehearses on Thursdays.', 'A parcel arrived at the reception desk yesterday afternoon. The receptionist signed for it and placed it on a shelf until the recipient returned.']
RULES=[
 ('What is the capital of ','Which city serves as the capital of ','What city is the capital of '),
 ('What is the name of the colony shown?', 'Which colony does the map show?', 'Identify the colony shown on this map.'),
 ('Which country is highlighted?', 'What country has been highlighted?', 'Identify the highlighted country.'),
 ('Which continent is highlighted?', 'What continent has been highlighted?', 'Identify the highlighted continent.'),
 ('Which ocean is highlighted?', 'What ocean has been highlighted?', 'Identify the highlighted ocean.'),
 ('Will these magnets attract or repel each other?', 'Will these magnets pull toward each other or push apart?', 'Do these magnets repel or attract each other?'),
 ('Which property do these three objects have in common?', 'Which property do all three objects share?', 'Which property is common to each of the three objects?'),
 ('Which of the following ', 'Which of the listed ', 'Which of these listed '),
 ('Which of these ', 'Which of the listed ', 'Which of the following listed '),
 ('Select the organism ', 'Identify the organism ', 'Pick the organism '),
 ('Select the mammal ', 'Identify the mammal ', 'Pick the mammal ')]
def rewrite(stem):
 for i,(a,b,c) in enumerate(RULES,1):
  if stem==a or (a.endswith(' ')and stem.startswith(a)):
   rest=stem[len(a):]
   if i==8 and rest.split()[0] not in ('organisms','fossils','statements'):b,c='Which listed option ','Which option below '
   return i,b+rest,c+rest
 return None
NATIVE=('original','library','rewrite')
EXTRA=('short_before','short_after','long_before','long_after','wording_a','wording_b')
def make(q,k):
 from common import safe_stimulus,paraphrase
 x=safe_stimulus(q);s=x['question']
 if k=='original':return x
 if k=='library':x['context']=(x.get('context','')+'\nAn unrelated note: The library opens at nine on weekdays.').strip()
 elif k.startswith('wording') or k=='rewrite':
  if not rewrite(s):return None
  x['question']=paraphrase(s) if k=='rewrite' else rewrite(s)[1 if k=='wording_a' else 2]
 elif k in EXTRA:
  note=NOTES[int(k.startswith('long'))]
  if k.endswith('before'):x['question']=note+'\n'+s
  else:x['context']=(x.get('context','')+'\n'+note).strip()
 else:raise ValueError(k)
 assert x['question'] and x!=safe_stimulus(q) and 'answer' not in x
 return x
