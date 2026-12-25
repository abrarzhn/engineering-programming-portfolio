"""Validate output tensors and record only metrics supported by profile text."""
import argparse,csv,json,re
import numpy as np
from pathlib import Path
from lab4_validation import dataset,outputs,sha256

def parse_profile(text):
 # qnn-profile-viewer human-readable statistics. Preserve unsupported layouts as null.
 metrics={key:None for key in ['avg_us','min_us','max_us','init_us','deinit_us','throughput_ips','spread_us']}
 sections={'avg_us':r'Execute Stats \(Average\)', 'min_us':r'Execute Stats \(Min\)', 'max_us':r'Execute Stats \(Max\)', 'init_us':r'(?<!De-)Init Stats', 'deinit_us':r'De-Init Stats'}
 for key,heading in sections.items():
  match=re.search(heading+r':\s*\n(.*?)(?=\n(?:Execute Stats|Init Stats|De-Init Stats)|\Z)',text,re.I|re.S)
  if match:
   value=re.search(r'^\s*NetRun:\s*([\d.]+)\s*us',match.group(1),re.M)
   if value:metrics[key]=float(value.group(1))
 m=re.search(r'NetRun\s+IPS(?:\s*\([^\n]*?\))?\s*:\s*([\d.]+)\s*inf/sec',text,re.I)
 if m:metrics['throughput_ips']=float(m.group(1))
 if metrics['min_us'] is not None and metrics['max_us'] is not None:metrics['spread_us']=metrics['max_us']-metrics['min_us']
 return metrics

def parse_csv_profile(path):
 text=Path(path).read_text(errors='replace');lines=text.splitlines()
 start=next((i for i,line in enumerate(lines) if line.startswith('Msg Timestamp,')),None)
 if start is None:raise ValueError('Unsupported QNN profile CSV header')
 rows=list(csv.DictReader(lines[start:],skipinitialspace=True))
 values=[float(r['Time']) for r in rows if r['Message'].strip()=='EXECUTE' and r['Timing Source'].strip()=='NETRUN' and r['Unit of Measurement'].strip()=='US' and r['Event Level'].strip()=='ROOT']
 if len(values)!=100 or not np.isfinite(values).all() or min(values)<=0:raise ValueError('Expected exactly 100 finite positive NETRUN execute profile events')
 a=np.asarray(values);ips=[float(r['Time']) for r in rows if r['Message'].strip()=='EXECUTE IPS' and r['Timing Source'].strip()=='NETRUN' and r['Unit of Measurement'].strip()=='INF/SEC']
 if len(ips)!=1 or not np.isfinite(ips[0]) or ips[0]<=0:raise ValueError('Invalid throughput profile event')
 result={'profiled_inferences':100,'avg_us':float(a.mean()),'min_us':float(a.min()),'max_us':float(a.max()),'spread_us':float(np.ptp(a)),'stddev_us':float(a.std(ddof=0)),'p50_us':float(np.percentile(a,50)),'p95_us':float(np.percentile(a,95)),'throughput_ips':ips[0]}
 for message,key in [('INIT','init_us'),('DE-INIT','deinit_us')]:
  times=[float(r['Time']) for r in rows if r['Message'].strip()==message and r['Timing Source'].strip()=='NETRUN' and r['Unit of Measurement'].strip()=='US']
  result[key]=times[0] if len(times)==1 else None
 return result

def summarize(root):
 root=Path(root);labels=dataset(root);rows=[]
 for mode,directory,log in [('fp32_cpu','output_cpu_host_fp32','logs/profile_cpu_fp32.log'),('int8_cpu','output_cpu_host_int8','logs/profile_cpu_int8.log'),('int8_htp','output_bench','profile_htp.txt')]:
  row={'mode':mode,'status':'NOT_RUN','top1_percent':None,**parse_profile(''),'profiled_inferences':None,'stddev_us':None,'p50_us':None,'p95_us':None}
  if (root/directory).is_dir():
   result=outputs(root/directory,labels);row.update(status='OUTPUTS_VALIDATED',top1_percent=result['top1_percent']);(root/f'accuracy_{mode}.json').write_text(json.dumps(result,indent=2))
   if (root/log).exists():row.update(parse_profile((root/log).read_text(errors='replace')))
   profile_csv=root/('profile_htp.csv' if mode=='int8_htp' else 'profile_cpu_'+mode.split('_')[0]+'.csv')
   if profile_csv.is_file():row.update(parse_csv_profile(profile_csv))
   if mode=='int8_htp':
    # This gate confirms provenance linkage, successful execution and explicit accelerator evidence.
    required=['inference_htp.log','device_preflight.log','command.txt','executed_inputs.sha256','inference_exit_code.txt']
    missing=[f for f in required if not (root/f).is_file()]
    if missing:raise ValueError(f'HTP provenance incomplete: {missing}')
    if (root/'inference_exit_code.txt').read_text().strip()!='0':raise ValueError('HTP command failed')
    cmd=(root/'command.txt').read_text()
    if '--retrieve_context resnet18_htp_ctx.bin' not in cmd or 'libQnnHtp.so' not in cmd:raise ValueError('HTP command provenance mismatch')
    digest_lines=(root/'executed_inputs.sha256').read_text().splitlines()
    names=[line.split(None,1)[1].strip() for line in digest_lines]
    expected={'resnet18_htp_ctx.bin','eval_list.txt','eval_labels.npy'}|{f'eval_raw/img_{i:04d}.raw' for i in range(100)}
    if len(names)!=103 or set(names)!=expected:raise ValueError('Incomplete or duplicate physical input manifest')
    for line in digest_lines:
     h,name=line.split(None,1);name=name.strip();p=root/('output_ctx/'+name if name=='resnet18_htp_ctx.bin' else name)
     if Path(name).is_absolute() or '..' in Path(name).parts or not p.is_file() or sha256(p)!=h:raise ValueError('Executed input/context mismatch')
    text=(root/log).read_text(errors='replace') if (root/log).exists() else ''
    if not re.search(r'(Accelerator.*execute|HTP.*execute)',text,re.I):raise ValueError('No HTP accelerator execute profile evidence')
    row['status']='PHYSICAL_HTP_EVIDENCE_REQUIRES_FINAL_REVIEW'
    proof=root/'htp_execution_verification.json'
    if proof.is_file():
     v=json.loads(proof.read_text())
     if v.get('status')=='PHYSICAL_HTP_VERIFIED' and v.get('profile_sha256')==sha256(root/'profile_htp.csv') and v.get('inference_log_sha256')==sha256(root/'inference_htp.log') and v.get('metadata_sha256')==sha256(root/'output_bench/execution_metadata.yaml'):
      row['status']='PHYSICAL_HTP_VERIFIED'
  rows.append(row)
 result={'rows':rows,'accuracy_difference_percentage_points':{},'limitations':['Host CPU and board HTP are different hardware: these results do not establish a controlled same-device speedup.','Missing metrics are null; slide example values are never used.','Basic profiling may not provide per-operation attribution; inspect verbose backend logs before claiming no fallback.','Host output files were written to mounted Google Drive; overall throughput includes I/O and is environment dependent.','Variability is population standard deviation over 100 profiled inferences; no warmup is excluded.']}
 by={r['mode']:r for r in rows}
 for left,right in [('fp32_cpu','int8_cpu'),('int8_cpu','int8_htp')]:
  a=by[left]['top1_percent'];b=by[right]['top1_percent'];result['accuracy_difference_percentage_points'][left+'_minus_'+right]=None if a is None or b is None else a-b
 (root/'comparison.json').write_text(json.dumps(result,indent=2))
 with (root/'comparison.csv').open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
 print(json.dumps(result,indent=2));return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',default='.');summarize(p.parse_args().root)
