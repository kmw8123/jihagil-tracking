"""Synthetic archives only. Original archive readers must accept all three schemas."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from recorder.recording import validate
from recorder.wifi_reader import summary,packets

root=Path(sys.argv[1])
channels={}
for i in range(3):
    pair=root/f'sensors-{i}.zip',root/f'wireless-{i}.zip'
    assert 'wifi' not in validate(pair[0])['events']
    assert summary(*pair)==dict(state='ON',requests=2,refused=1,results=3,accepted=3,rejected=14,
                                distinct_channels=2,receipts=2,max_delay_ms=5000.)
    values=list(packets(*pair,channels,survey=i==0))
    assert len(channels)==2
    if i<2:
        assert [x['source'] for x in values]==[0,1,0]
        assert values[-1]['age']==5.0 and values[0]['time']==values[1]['time']
    else:
        assert not values
    try:
        summary(pair[0],root/f'wireless-{(i+1)%3}.zip')
    except ValueError:
        pass
    else:
        raise AssertionError('Mismatched archives accepted')
print('Wi-Fi pairing and local reader checks passed')
