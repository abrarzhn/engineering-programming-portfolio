"""Reproduce slide 4 using the official Fashion-MNIST test IDX files."""
import argparse, gzip, hashlib, json, struct, urllib.request
from pathlib import Path
import numpy as np
from lab4_validation import indices, dataset, sha256
FILES={'t10k-images-idx3-ubyte.gz':'bef4ecab320f06d8554ea6380940ec79', 't10k-labels-idx1-ubyte.gz':'bb300cfdad3c16e7a12a480ee83cd310'}
BASE='https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/'
def prepare(root):
 root=Path(root);root.mkdir(parents=True,exist_ok=True);cache=root/'data'/'FashionMNIST'/'raw';cache.mkdir(parents=True,exist_ok=True)
 for name,md5 in FILES.items():
  f=cache/name
  if not f.exists():urllib.request.urlretrieve(BASE+name,f)
  if hashlib.md5(f.read_bytes()).hexdigest()!=md5:raise ValueError(f'Dataset checksum mismatch: {f}')
 image_bytes=gzip.decompress((cache/'t10k-images-idx3-ubyte.gz').read_bytes()); label_bytes=gzip.decompress((cache/'t10k-labels-idx1-ubyte.gz').read_bytes())
 if struct.unpack('>IIII',image_bytes[:16])!=(2051,10000,28,28) or struct.unpack('>II',label_bytes[:8])!=(2049,10000):raise ValueError('IDX header mismatch')
 images=np.frombuffer(image_bytes[16:],dtype=np.uint8).reshape(10000,28,28); labels=np.frombuffer(label_bytes[8:],dtype=np.uint8)
 selected=indices();raw=root/'eval_raw';raw.mkdir(exist_ok=True)
 if any(f.name not in {f'img_{i:04d}.raw' for i in range(100)} for f in raw.glob('*.raw')):raise ValueError('Existing unexpected raw inputs; use a clean working directory')
 paths=[]
 for i,index in enumerate(selected):
  arr=images[index].astype(np.float32)/np.float32(255.0)
  arr=(arr-np.float32(.2860))/np.float32(.3530)
  f=raw/f'img_{i:04d}.raw';arr.reshape(1,1,28,28).astype('<f4').tofile(f);paths.append(f'eval_raw/{f.name}')
 np.save(root/'eval_labels.npy',labels[selected].astype(np.int64));(root/'eval_list.txt').write_text('\n'.join(paths)+'\n')
 provenance={'split':'test','seed':42,'sampling':'Python random.Random(42).sample(range(10000),100)','indices':selected,'mean':[.2860],'std':[.3530],'layout':'NCHW','shape':[1,1,28,28],'file_dtype':'little-endian float32','source':BASE,'dataset_md5':FILES}
 provenance['files']={line:sha256(root/line) for line in paths};(root/'eval_indices.json').write_text(json.dumps(provenance,indent=2));dataset(root);print('Validated exactly 100 normalized test images and aligned labels')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',default='.');prepare(p.parse_args().root)
