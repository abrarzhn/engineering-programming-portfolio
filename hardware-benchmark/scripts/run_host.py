"""QAIRT 2.29 Linux x86_64 host stages. Each stage checkpoints its evidence."""
import argparse,json,os,platform,shutil,subprocess,sys,time,datetime,re,tarfile
from pathlib import Path
from lab4_validation import sha256,dataset,outputs,elf_machine
FP='resnet18_fashionmnist.dlc';INT='resnet18_fashionmnist_quantized.dlc'
HASHES={FP:'13de33ffe41cbb00ddab1e36e6e2ac51f6b3f5806055b468e3f7ac772993fb5a',INT:'c6c134222ee82c76c929ee184472f1dc72ceb0fcb91980c098883790499be6eb'}
class Host:
 def __init__(self,source,root,sdk):
  if platform.system()!='Linux' or platform.machine()!='x86_64':raise RuntimeError('QAIRT host execution requires Linux x86_64; never execute these binaries on macOS')
  self.source=Path(source);self.root=Path(root).resolve();self.sdk=Path(sdk).resolve();self.root.mkdir(parents=True,exist_ok=True);(self.root/'logs').mkdir(exist_ok=True)
  self.lib=self.sdk/'lib/x86_64-linux-clang';self.bin=self.sdk/'bin/x86_64-linux-clang'
  self.env=os.environ.copy();self.env['PATH']=str(Path(sys.executable).parent)+':'+self.env.get('PATH','');self.env.update(QAIRT_SDK_ROOT=str(self.sdk),QNN_SDK_ROOT=str(self.sdk))
  for key,p in [('PATH',self.bin),('LD_LIBRARY_PATH',self.lib),('PYTHONPATH',self.sdk/'lib/python')]:self.env[key]=str(p)+':'+self.env.get(key,'')
 def command(self,name,args,check=True):
  log=self.root/'logs'/f'{name}.log';start=time.perf_counter()
  with log.open('w') as f:
   f.write('COMMAND '+json.dumps(list(map(str,args)))+'\n');f.flush()
   r=subprocess.run(list(map(str,args)),cwd=self.root,env=self.env,stdout=f,stderr=subprocess.STDOUT)
  elapsed=time.perf_counter()-start
  meta={'command':list(map(str,args)),'exit_code':r.returncode,'wall_seconds':elapsed,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
  log.with_suffix('.json').write_text(json.dumps(meta,indent=2));print(name,'exit',r.returncode,'wall_s',round(elapsed,3),flush=True)
  if check and r.returncode:raise RuntimeError(f'{name} failed; inspect {log}')
  return log.read_text(errors='replace')
 def audit(self):
  result={}
  for name,expected in HASHES.items():
   src=self.source/'lab3'/name
   if sha256(src)!=expected:raise ValueError(f'Protected model checksum mismatch: {src}')
   dest=self.root/name
   if not dest.exists():shutil.copy2(src,dest)
   if sha256(dest)!=expected:raise ValueError(f'Working model checksum mismatch: {dest}')
   result[name]={'bytes':dest.stat().st_size,'sha256':expected}
  for tool in ['qnn-net-run','qnn-context-binary-generator','qnn-profile-viewer']:
   elf_machine(self.bin/tool,62);self.command(tool+'_help',[self.bin/tool,'--help'],check=False)
  for name in HASHES:
   text=self.command(name+'_info',[self.bin/'qairt-dlc-info','-i',self.root/name])
   if 'Info of graph: resnet18_fashionmnist' not in text or not re.search(r'1\s*,\s*1\s*,\s*28\s*,\s*28',text):raise ValueError('Unexpected DLC graph/input dimensions')
   if '2.29.0.241129' not in text:raise ValueError('DLC converter version mismatch')
   if name==INT and not all(x in text for x in ['uFxp_8','scale','offset']):raise ValueError('Missing 8-bit encoding metadata')
  self.command('host_environment',['bash','-c','uname -a; lscpu; ldd --version; python3 --version'])
  (self.root/'model_manifest.json').write_text(json.dumps(result,indent=2))
 def prepare(self):
  from prepare_eval_fmnist import prepare
  prepare(self.root)
 def context(self):
  dataset(self.root)
  conf={'graphs':[{'graph_names':['resnet18_fashionmnist'],'vtcm_mb':0}],'devices':[{'dsp_arch':'v68','soc_id':35}]}
  (self.root/'htp_backend_extensions.json').write_text(json.dumps(conf,indent=2))
  wrapper={'backend_extensions':{'shared_library_path':str(self.lib/'libQnnHtpNetRunExtensions.so'),'config_file_path':str(self.root/'htp_backend_extensions.json')}}
  (self.root/'config_file.json').write_text(json.dumps(wrapper,indent=2))
  for f in ['libQnnModelDlc.so','libQnnHtp.so','libQnnHtpNetRunExtensions.so']:
   if not (self.lib/f).is_file():raise FileNotFoundError(self.lib/f)
  self.command('context_generator',[self.bin/'qnn-context-binary-generator','--model',self.lib/'libQnnModelDlc.so','--backend',self.lib/'libQnnHtp.so','--dlc_path',INT,'--config_file','config_file.json','--output_dir','output_ctx','--binary_file','resnet18_htp_ctx'])
  binary=self.root/'output_ctx/resnet18_htp_ctx.bin'
  if not binary.is_file() or binary.stat().st_size==0:raise ValueError('Context generator produced no binary')
  (self.root/'context_manifest.json').write_text(json.dumps({'sha256':sha256(binary),'bytes':binary.stat().st_size,'source_dlc_sha256':HASHES[INT],'target':{'soc_id':35,'dsp_arch':'v68'},'generator_log':'logs/context_generator.log'},indent=2))
 def cpu(self):
  labels=dataset(self.root)
  for mode,model in [('fp32',FP),('int8',INT)]:
   out='output_cpu_host_'+mode
   if (self.root/out).exists():raise FileExistsError(f'Preserve existing results; use a new run directory: {out}')
   args=[self.bin/'qnn-net-run','--model',self.lib/'libQnnModelDlc.so','--backend',self.lib/'libQnnCpu.so','--dlc_path',model,'--input_list','eval_list.txt','--output_dir',out,'--num_inferences','100','--profiling_level','basic']
   self.command('cpu_'+mode,args)
   report=outputs(self.root/out,labels);(self.root/f'accuracy_{mode}.json').write_text(json.dumps(report,indent=2))
   self.command('profile_cpu_'+mode,[self.bin/'qnn-profile-viewer','--input_log',f'{out}/qnn-profiling-data.log','--output',f'profile_cpu_{mode}.csv'])
  from summarize_results import summarize
  summarize(self.root)
 def package(self):
  dataset(self.root);binary=self.root/'output_ctx/resnet18_htp_ctx.bin'
  cm=json.loads((self.root/'context_manifest.json').read_text())
  if sha256(binary)!=cm['sha256']:raise ValueError('Context binary hash mismatch')
  stage=self.root/'rubikpi3_deploy'
  if stage.exists():raise FileExistsError('Preserve existing deployment directory; use a new run directory')
  stage.mkdir();(stage/'qairt_lib').mkdir();(stage/'dsp_lib').mkdir()
  shutil.copy2(binary,stage/binary.name)
  for name in ['eval_list.txt','eval_labels.npy','eval_indices.json','context_manifest.json','model_manifest.json']:shutil.copy2(self.root/name,stage/name)
  shutil.copytree(self.root/'eval_raw',stage/'eval_raw')
  arm='aarch64-ubuntu-gcc9.4';libsrc=self.sdk/'lib'/arm;binsrc=self.sdk/'bin'/arm;dspsrc=self.sdk/'lib/hexagon-v68/unsigned'
  for src,dest,machine in [(libsrc,stage/'qairt_lib',183),(dspsrc,stage/'dsp_lib',164)]:
   files=list(src.glob('*.so'))
   if not files:raise FileNotFoundError(src)
   for f in files:elf_machine(f,machine);shutil.copy2(f,dest/f.name)
  for name in ['qnn-net-run','qnn-profile-viewer']:
   f=binsrc/name;elf_machine(f,183);shutil.copy2(f,stage/name);(stage/name).chmod(0o755)
  for name in ['libQnnHtp.so','libQnnSystem.so','libQnnHtpV68Stub.so']:
   if not (stage/'qairt_lib'/name).exists():raise FileNotFoundError(name)
  if not any((stage/'dsp_lib').glob('*V68*Skel*')):raise FileNotFoundError('v68 HTP Skel missing')
  shutil.copy2(Path(__file__).with_name('run_device.sh'),stage/'run_device.sh');(stage/'run_device.sh').chmod(0o755)
  needed={}
  for f in [stage/'qnn-net-run',stage/'qnn-profile-viewer',*sorted((stage/'qairt_lib').glob('*.so'))]:
   txt=self.command('elf_'+f.name,['readelf','-d',f]);needed[str(f.relative_to(stage))]=re.findall(r'Shared library: \[(.*?)\]',txt)
  (stage/'elf_dependencies.json').write_text(json.dumps(needed,indent=2))
  # DT_NEEDED system dependencies must be validated on the actual board by run_device.sh.
  manifest={str(f.relative_to(stage)):sha256(f) for f in stage.rglob('*') if f.is_file()}
  (stage/'SHA256SUMS').write_text(''.join(f'{h}  {name}\n' for name,h in sorted(manifest.items())))
  archive=self.root/'rubikpi3_deploy.tar.gz'
  with tarfile.open(archive,'w:gz') as tar:tar.add(stage,arcname=stage.name)
  with tarfile.open(archive) as tar:
   for member in tar.getmembers():
    if member.name.startswith('/') or '..' in Path(member.name).parts or member.issym() or member.islnk():raise ValueError('Unsafe archive member')
   for name,h in manifest.items():
    import hashlib
    if hashlib.sha256(tar.extractfile('rubikpi3_deploy/'+name).read()).hexdigest()!=h:raise ValueError('Archive checksum mismatch')
  (self.root/'deployment_archive_manifest.json').write_text(json.dumps({'sha256':sha256(archive),'bytes':archive.stat().st_size,'files':len(manifest),'static_validation':'PASS','device_compatibility':'NOT_VERIFIED'},indent=2));print('Deployment archive statically validated; board compatibility remains unverified',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['audit','prepare','context','cpu','package']);p.add_argument('--source',required=True);p.add_argument('--root',required=True);p.add_argument('--sdk',default='/content/qairt');a=p.parse_args();getattr(Host(a.source,a.root,a.sdk),a.stage)()
