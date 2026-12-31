from pathlib import Path as P
from statistics import mean,stdev
import csv,json,shutil,subprocess,os
import sys, re
assert __debug__, "Please run without -O"
folder=P(__file__).resolve().parent
E=folder.parent/'Evidence'
def read(fn):return list(csv.DictReader((E/fn).open(encoding='utf-8-sig')))
fits=read('AllFits/fits.csv'); assert len(fits)==18 and all(int(i['n_test'])==2017 for i in fits)
configs=list(dict.fromkeys(i['configuration'] for i in fits));assert configs[:4]==['RK4-12','Discrete-48','Adapted MCOUT-Multi','Instantaneous RK4'] and len(configs)==6
C=read('contrasts.csv');I=read('Instant/contrasts.csv')[0]; assert I['name']=='rk4'
gaps=[tuple(float(r[k]) for k in ('mean_pp','lower95_pp','upper95_pp')) for r in C[:2]]+[tuple(float(I[k])*100 for k in ('delta','low','high'))]
def fmt(z):
 a,b,c=z;return '$'+(f'{a:+.2f}' if abs(a)>.005 else '0.00')+r'\;['+f'{b:.2f}, {c:.2f}'+']$'
def frows(n):return [int(r['correct_test'])*100/2017 for r in fits if r['configuration']==configs[n]]
main=[]
for n,l in enumerate([r'\textbf{CT-MCoT (RK4-12)}','Discrete-48','MCOUT-Multi (adapted)','Instantaneous RK4']):
 r=frows(n);assert len(r)==3 and (not n or abs(mean(frows(0))-mean(r)-gaps[n-1][0])<1e-10);main.append(' & '.join([l,*[f'{v:.2f}' for v in r],f'${mean(r):.2f}\\pm{stdev(r):.2f}$',fmt(gaps[n-1]) if n else 'Reference'])+r' \\')
h=json.loads((E/'History/result.json').read_bytes())['summary'];strict=[]
for r in h['pairs']:
 a,b=r['carry'],r['reset'];assert a-b==r['net']==r['win']-r['loss'];strict.append(' & '.join([str(r['seed']),f'{a} ({100*a/2017:.2f})',f'{b} ({100*b/2017:.2f})',str(r['win']),str(r['loss']),f"+{a-b}",f"+{(a-b)*100/2017:.2f}"])+r' \\')
strict.append(r'\midrule '+ ' & '.join([r'\textbf{Pooled}']+[f"{sum(r[k]for r in h['pairs']):,} ({mean(frows(n)):.2f})" for n,k in [(4,'carry'),(5,'reset')]]+[str(sum(r[k]for r in h['pairs'])) for k in ('win','loss')]+[f"+{sum(r['net'] for r in h['pairs'])}",f"+{h['pp']:.2f}"])+r' \\')
cells=read('CrossSolver/cells.csv');cons=read('CrossSolver/contrasts.csv');cross=[]
for dev,gpu in [('48','5090'),('56','4090')]:
 for key,name in [('rk4','RK4-12'),('discrete','Discrete-48')]:
  c=[i for i in cells if i['host']==dev and i['trained']==key];assert [i['solver']for i in c]==['rk4','discrete'];z=next(i for i in cons if i['host']==dev and i['contrast']==key); assert all(int(t['responses'])==6051 and abs(float(t['accuracy'])-int(t['correct'])/6051)<1e-10 for t in c);assert abs(float(c[0]['accuracy'])-float(c[1]['accuracy'])-float(z['delta']))<1e-10;cross.append(' & '.join([gpu,name,*[f"{100*float(i['accuracy']):.2f}" for i in c],fmt([float(z[k])*100 for k in ['delta','low','high']])])+r' \\')

source=P(sys.argv[1]) if len(sys.argv)>1 else folder/'tables_3_5.tex'
body=source.read_text(encoding='utf-8')
for i,expected in enumerate((main,cross,strict),3):
 section=body.split(r'\label{tab:'+str(i)+'}',1)[1].split(r'\begin{tabular*}',1)[1].split(r'\end{tabular*}',1)[0]
 actual=[x.strip() for x in section.splitlines() if ' & ' in x][1:]
 assert actual==expected,(i,actual,expected)
 print('Verified all data in Table',i,'against the archived data,',len(actual),'rows.')
