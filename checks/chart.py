"""Render a self-contained comparison from committed aggregates without accessing any phone trace."""
from pathlib import Path
import json

ROOT=Path(__file__).resolve().parents[1]
def build():
    test=json.loads((ROOT/'compass/test.json').read_text())
    rows=[test[k][test['selected']] for k in ('0_10','10_30','30_60','60_plus')]
    assert sum(x['n'] for x in rows)==test['all'][test['selected']]['n']
    out=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 940 414" role="img" aria-labelledby="title desc">',
      '<title id="title">단일 층의 경과 시간별 수평 위치 정확도</title>',
      '<desc id="desc">5m 이내에 든 비율은 출발 직후 98.86%에서 60초가 지나면 61.69%로 내려갑니다.</desc>',
      '<rect width="940" height="414" rx="14" fill="#F5F8FA"/>',
      '<g font-family="Pretendard, Noto Sans KR, Malgun Gothic, sans-serif" fill="#142C3A">']
    def label(x,y,s,size=16,color='#183747',bold=False,align='start'):
        weight='700' if bold else '500'
        out.append(f'<text x="{x}" y="{y}" font-weight="{weight}" font-size="{size}" text-anchor="{align}" fill="{color}">{s}</text>')
    label(32,43,'출발 후 경과 시간별 수평 위치 정확도',24,bold=True)
    label(32,73,'출발점과 층을 제공한 2,458개 실측 경로',16,'#49616A')
    for i,(key,c) in enumerate([('3m 이내','#2963C2'),('5m 이내','#087C71')]):
        x=637+130*i
        out.append(f'<circle cx="{x}" cy="45" r="6" fill="{c}"/>')
        label(x+14,51,key,17,c,True)
    for tick in [0,25,50,75,100]:
        x=197+6*tick
        label(x,104,str(tick)+'%',13,'#526772',align='middle')
        out.append(f'<path d="M{x} 113v268" stroke="#D9E2E8"/>')
    for i,entry in enumerate(rows):
        y=125+i*68
        label(32,y+15,['10초 이내','10초 초과~30초','30초 초과~60초','60초 초과'][i],16,bold=True)
        label(32,y+38,f"{entry['n']:,}개 지점",14,'#526772')
        for j,(key,c) in enumerate([('pct3','#2963C2'),('pct5','#087C71')]):
            p=entry[key];u=y+j*24
            out.append(f'<rect x="197" y="{u}" width="{p*6:.2f}" height="17" rx="3" fill="{c}"/>')
            label(209+p*6,u+15,f'{p:.2f}%',16,c,True)
    return '\n'.join(out+['</g></svg>',''])

if __name__=='__main__':
    (ROOT/'docs/duration.svg').write_text(build(),encoding='utf8',newline='\n')
