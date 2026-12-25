"""Strict artifact checks; no measurements are inferred from missing files."""
from pathlib import Path
import hashlib, random, struct
import numpy as np

def sha256(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()

def indices():return random.Random(42).sample(range(10000),100)

def elf_machine(path, expected):
 b=Path(path).read_bytes()[:64]
 if len(b)<20 or b[:4]!=b'\x7fELF' or b[5]!=1:raise ValueError(f'Not little-endian ELF: {path}')
 actual=struct.unpack('<H',b[18:20])[0]
 if actual!=expected:raise ValueError(f'ELF machine {actual}, expected {expected}: {path}')
 return actual

def dataset(root):
 root=Path(root);labels=np.load(root/'eval_labels.npy',allow_pickle=False)
 lines=(root/'eval_list.txt').read_text().splitlines()
 if labels.shape!=(100,) or labels.dtype.kind not in 'iu' or not ((labels>=0)&(labels<10)).all():raise ValueError('Invalid labels')
 expected=[f'eval_raw/img_{i:04d}.raw' for i in range(100)]
 if lines!=expected or len(list((root/'eval_raw').glob('*.raw')))!=100:raise ValueError('Input order/count mismatch')
 for line in lines:
  f=root/line;a=np.fromfile(f,dtype='<f4')
  if f.stat().st_size!=3136 or a.shape!=(784,) or not np.isfinite(a).all():raise ValueError(f'Invalid tensor: {line}')
 return labels

def outputs(root, labels):
 root=Path(root);labels=np.asarray(labels)
 if labels.shape!=(100,):raise ValueError('Expected exactly 100 labels')
 if {p.name for p in root.glob('Result_*')}!={f'Result_{i}' for i in range(100)}:raise ValueError(f'Expected exactly Result_0..99: {root}')
 values=[]
 for i in range(100):
  files=list((root/f'Result_{i}').glob('*.raw'))
  if len(files)!=1:raise ValueError(f'Expected one output tensor: {root}/Result_{i}')
  f=files[0];a=np.fromfile(f,dtype='<f4')
  if f.stat().st_size!=40 or a.shape!=(10,) or not np.isfinite(a).all():raise ValueError(f'Invalid float32 1x10 output: {f}')
  values.append(a)
 a=np.stack(values);correct=int((a.argmax(1)==labels).sum())
 return {'correct':correct,'count':100,'top1_percent':float(correct),'dtype':'float32','shape_per_result':[1,10], 'predictions':a.argmax(1).tolist()}
