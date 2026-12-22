"""Build a self-contained, deterministic comparison from the recorded validation report."""
from pathlib import Path
import json

HERE=Path(__file__).resolve().parent


def chart():
    r=json.loads((HERE/'factor.json').read_text('utf8'))
    s=r['scores']
    x=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 860 466" role="img" aria-labelledby="title desc">',
        '<title id="title">실측 검증 691곳에서 추적 방식별 결과</title>',
        '<desc id="desc">기존 540곳, 첫 화면 보정 569곳, 층과 수평 보정을 분리하면 579곳을 맞혔다.</desc>',
        '<rect width="860" height="466" rx="18" fill="#f5f8fc"/>',
        '<g font-family="Pretendard, Malgun Gothic, Noto Sans KR, sans-serif">']
    def text(a,b,msg,size=15,color='#183557',align='start',strong=False):
        x.append(f'<text x="{a}" y="{b}" font-size="{size}" font-weight="{700 if strong else 400}" fill="{color}" text-anchor="{align}">{msg}</text>')
    text(24,38,'같은 층에서 5m 이내로 맞힌 비율',21,strong=True)
    text(828,37,'공개 검증 63개 기록 · 25개 동선',14,'#516980','end')
    text(700,83,'맞힌 위치',14,'#516980','end')
    text(824,83,'급반전 비율',14,'#516980','end')
    for i,(key,name,fill) in enumerate([('prior','기존','#8594a7'),('legacy','첫 화면 보정','#2666c2'),('floor_input','층·수평 분리','#007b6c')]):
        y=110+37*i
        v=s['all'][key]
        text(24,y+5,name,15,strong=i>0)
        for ratio,color in [(100,'#e1e7f0'),(v['joint_pct'],fill)]:
            x.append(f'<rect x="169" y="{y-8}" width="{ratio*3.95:.2f}" height="16" rx="5" fill="{color}"/>')
        text(694,y+6,f"{v['pass5']} / {v['references']}",16,fill,'end',True)
        text(815,y+6,f"{r['motion'][key]['reverse_pct']:.2f}%",16,'#183557','end',True)
    x.append('<path d="M544.25 92 V202" stroke="#bd4f1f" stroke-dasharray="3 3" stroke-width="2"/>')
    text(544,82,'목표 95%',13,'#9b4113','middle')
    x.append('<rect x="15" y="223" width="830" height="225" rx="12" fill="white"/>')
    text(33,254,'층과 수평 보정을 분리한 결과와 기존 추적 비교',17,strong=True)
    text(818,254,'지점 수 변화',14,'#526b86','end')
    for i,yr in enumerate(('2018','2019','2020','2022','2025')):
        y=284+i*32
        a=s[yr]['prior']['pass5']
        b=s[yr]['floor_input']['pass5']
        color='#007b6c' if b>=a else '#b84a27'
        text(33,y+5,'IPIN '+yr,15)
        text(139,y+5,f'{a} → {b}',15)
        x.append(f'<rect x="{340+min(0,b-a)*15}" y="{y-6}" width="{abs(b-a)*15}" height="12" rx="3" fill="{color}"/>')
        text(810,y+5,f'{b-a:+d}곳',15,color,'end',True)
    x.append('<path d="M340 269 V426" stroke="#7b90a8"/>')
    return '\n'.join(x+['</g></svg>',''])


if __name__=='__main__':(HERE/'result.svg').write_text(chart(),'utf8',newline='\n')
