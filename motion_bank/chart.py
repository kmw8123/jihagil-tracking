"""Render the measured venue breakdown from the frozen report, without raw tracks."""
import json
from pathlib import Path
HERE=Path(__file__).parent


def chart():
    stats = json.loads((HERE/'display_combined.json').read_text('utf8'))
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 860 396" role="img" aria-labelledby="title desc">',
           '<title id="title">같은 층과 수평 5m를 함께 맞힌 비율</title>',
           '<desc id="desc">IPIN 공개 실측 5개 장소의 개발 비교. 이전 최고점 보정과 30초 국소 후보의 성공 비율을 비교한다.</desc>',
           '<rect width="860" height="396" rx="16" fill="#f6f9fc"/>',
           '<g font-family="Pretendard,Malgun Gothic,Noto Sans KR,Arial,sans-serif">']
    def text(x,y,msg,size=15,col='#17314d',anchor='start',bold=False):
        svg.append(f'<text x="{x}" y="{y}" fill="{col}" text-anchor="{anchor}" font-size="{size}" font-weight="{700 if bold else 500}">{msg}</text>')
    text(24,35,'층 일치와 수평 5m 이내',22,bold=True)
    text(24,62,'IPIN 실측 기록 63개  ·  검증 기준점 691곳',14,'#48627a')
    text(452,36,'●  이전 8초 보정',14,'#67778e')
    text(594,36,'●  새 30초 보정',14,'#00785f')
    x0 = 160
    for value in (0,25,50,75,100):
        x = x0+value*4.8
        svg.append(f'<path d="M{x} 101 V351" stroke="#dce5ed" stroke-width="1"/>')
        text(x,91,f'{value}%',12,'#62778e','middle')
    text(711,91,'성공률',13,'#45627a','end')
    text(832,91,'성공 / 전체',13,'#45627a','end')
    for i,key in enumerate(('2018','2019','2020','2022','2025','all')):
        d = stats[key]['all']
        m = d['capped']
        y = 123+41*i
        label = '다섯 곳 합계' if key=='all' else 'IPIN '+key
        text(24,y+5,label,15,bold=i==5)
        for mode,offset,shade,h in [('greedy',-9,'#8798ae',6),('capped',0,'#00846b',9)]:
            width = d[mode]['joint_pct']*4.8
            svg.append(f'<rect x="{x0}" y="{y+offset}" width="{width:.2f}" height="{h}" rx="3" fill="{shade}"/>')
        text(711,y+5,f"{m['joint_pct']:.2f}%",16,'#006a55','end',True)
        text(832,y+5,f"{m['pass5']} / {m['references']}",15,'#234056','end',i==5)
    text(24,377,'같은 동선을 반대로 걸은 경우를 합치면 25개 동선입니다. 2025년 두 기록은 한 동선입니다.',13,'#48627a')
    return '\n'.join(svg+['</g></svg>',''])


if __name__=='__main__':
    (HERE/'venues.svg').write_text(chart(),'utf8',newline='\n')
