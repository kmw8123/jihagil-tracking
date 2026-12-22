"""Stage only the additional development walks, never a competition answer file."""
import argparse
import json
from zipfile import ZipFile
from . import stage

NAME = 'Four_Phones.zip'
SPEC = stage.FOUR_PHONES


def archive(offline=True):
    root = stage.destination()
    path = root/NAME
    if path.is_symlink() or path.resolve()!=path:
        raise ValueError('Unexpected link')
    raw = (root/stage.META).read_bytes()
    stage.check_record(raw)
    record, = json.loads(raw)['ResultData']
    entry, = [x for x in record['components'] if x.get('filepath')==NAME]
    if (entry['downloadURL']!=stage.DOWNLOAD+NAME or entry['size']!=SPEC[0]
            or entry['checksum']['algorithm']['tag']!='sha256'
            or entry['checksum']['hash']!=SPEC[1]):
        raise ValueError('Unrecognized NIST development source')
    if not offline and not path.exists():
        stage.fetch(path,entry['downloadURL'],SPEC[0])
    stage.verify(path,NAME)
    return ZipFile(path)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--fetch',action='store_true',help='Download the development archive if absent')
    with archive(offline=not cli.parse_args().fetch) as z:
        print('Verified NIST development archive',SPEC[0],len(z.namelist()))
