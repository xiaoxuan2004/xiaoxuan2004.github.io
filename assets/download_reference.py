"""Download the fixed PIC mortality CSV and verify its integrity."""
from pathlib import Path
from urllib.request import urlretrieve
import hashlib, shutil
ROOT=Path(__file__).resolve().parent
COMMIT='54cc540a8bed3e2cbc6d56dfa3cf0b05ce6b5c81'
SHA256='c0c27036909fcd017894fee3150cb99a5b0d6de20c82f51d4e95ef4e15379469'
source=ROOT/'reference/PIC_mortality_upstream/icu_first24hours.csv'
source.parent.mkdir(parents=True,exist_ok=True)
if not source.exists():
    urlretrieve(f'https://raw.githubusercontent.com/hsd1503/PIC_mortality/{COMMIT}/icu_first24hours.csv',source)
assert hashlib.sha256(source.read_bytes()).hexdigest()==SHA256
target=ROOT/'data/icu_first24hours.csv'
target.parent.mkdir(exist_ok=True)
if target.exists():
    assert hashlib.sha256(target.read_bytes()).hexdigest()==SHA256
else:shutil.copy2(source,target)
print('Data available:',target)
