"""Full-spectrum NSS of per-matrix equal-length Math->Science probes."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path


def spectrum(gram):
    import numpy as np
    from scipy.linalg import eigvalsh
    eig=eigvalsh(gram,driver="evr",check_finite=False)
    if eig[0]<-max(float(eig[-1]),1e-300)*1e-10:
        raise ValueError("Gram eigenvalue exceeds negative roundoff tolerance")
    return np.sqrt(np.maximum(eig[::-1],0))


def analyze(w,target,lengths):
    import numpy as np
    delta=target-w
    base=float(np.einsum('ij,ij->',w,w));update=float(np.einsum('ij,ij->',delta,delta))
    if not base or not update:raise ValueError("Nonzero base and update required")
    h=delta*math.sqrt(base/update)
    a,b=(w,h) if w.shape[0]<=w.shape[1] else (w.T,h.T)
    g0=a@a.T;gh=b@b.T;cross=a@b.T;cross+=cross.T.copy()
    initial=spectrum(g0)
    if not math.isclose(float(initial@initial),base,rel_tol=1e-10):
        raise ValueError("Base singular spectrum and direct energy disagree")
    rows=[];spectra={'base':initial,'lengths':np.array(lengths,dtype=np.float64)}
    for index,r in enumerate(lengths):
        current=spectrum(g0+r*cross+r*r*gh)
        change=float(np.sum((current-initial)**2))
        value=math.sqrt(change/base)
        if value>r*(1+1e-7)+1e-12:raise ValueError("Full NSS exceeds relative update length")
        rows.append(dict(r=r,full_nss=value,spectral_change_sq=change,
                         A64= float(np.linalg.norm(current[:64]-initial[:64])/np.linalg.norm(initial[:64])) if len(initial)>=64 else None))
        spectra[f'probe_{index}']=current
    return dict(shape=list(w.shape),spectrum_slots=len(initial),base_energy=base,
                delta_energy=update,actual_r=math.sqrt(update/base),probes=rows),spectra


def write_csv(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def collect(m,output,previous):
    old=json.loads((previous/'results.json').read_text())
    old_rows={(r['model'],r['matrix']):r for r in old['matrices']}
    summaries=[];matrices=[];checks=[];catalog=[]
    for arm in m['models']:
        rows=[]
        for part in range(m['parts']):
            rows += [json.loads(line) for line in (output/f"{arm['id']}-part-{part}.jsonl").read_text().splitlines()]
        if len(rows)!=252 or len({row['matrix'] for row in rows})!=252:raise ValueError('Incomplete coverage')
        for row in rows:
            catalog.append({key:row[key] for key in ['model','matrix','shape','spectrum_slots','spectra_file','spectra_sha256']})
            ref=old_rows[(arm['id'],row['matrix'])]
            for key in ['base_sha256','target_sha256','shape']:
                if row[key]!=ref[key]:raise ValueError('Input identity mismatch')
            for index,probe in enumerate(row['probes']):
                prior=ref['probes'][index]
                error=abs(probe['A64']-prior['A'])
                if probe['r']!=prior['r'] or error>max(1e-12,prior['A']*1e-6):raise ValueError('Top64 cross-check failed')
                checks.append(error)
                matrices.append(dict(model=arm['id'],label=arm['label'],math_step=arm['math_step'],science_step=arm['science_step'],
                                     matrix=row['matrix'],r=probe['r'],full_nss=probe['full_nss'],A64=probe['A64'],D64=prior['D'],
                                     spectral_change_sq=probe['spectral_change_sq'],base_energy=row['base_energy']))
        for index,r in enumerate(m['lengths']):
            probes=[row['probes'][index] for row in rows]
            prior=next(t for t in old['results'] if t['model']==arm['id'] and t['r']==r)
            actual=next(t for t in old['actual'] if t['model']==arm['id'])
            summaries.append(dict(model=arm['id'],label=arm['label'],math_step=arm['math_step'],science_step=arm['science_step'],r=r,matrix_count=252,
                                  full_nss_mean=math.fsum(p['full_nss'] for p in probes)/252,
                                  full_nss_pooled=math.sqrt(math.fsum(p['spectral_change_sq'] for p in probes)/math.fsum(row['base_energy'] for row in rows)),
                                  D64_mean=prior['D_mean'],A64_mean=prior['A_mean'],actual_nss_pooled=actual['pooled_nss']))
    result=dict(manifest=m,method='FP64 full eigvalsh of smaller Gram; per-matrix equal-length probes',
                max_A64_crosscheck_absolute_error=max(checks),results=summaries,matrices=matrices,spectra_index=catalog)
    (output/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    write_csv(output/'summary.csv',summaries);write_csv(output/'per_matrix.csv',matrices);write_csv(output/'spectra_index.csv',catalog)
    print(json.dumps(summaries,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--task',type=int);p.add_argument('--previous',type=Path)
    args=p.parse_args();m=json.loads(args.manifest.read_text());args.output.mkdir(parents=True,exist_ok=True)
    if args.task is None:
        if args.previous is None:p.error('--previous required for collection')
        collect(m,args.output,args.previous);return
    import numpy as np
    from measure_equal_step_geometry import NumpySource
    arm_index,part=divmod(args.task,m['parts']);arm=m['models'][arm_index]
    identities=json.loads((args.manifest.parent/'identities.json').read_text())[arm['id']]
    base,target=(NumpySource(Path(arm[key])) for key in ['base','target'])
    names=sorted(identities)
    if len(names)!=252:raise ValueError('Expected 252 matrices')
    out=args.output/f"{arm['id']}-part-{part}.jsonl"
    old=[json.loads(line) for line in out.read_text().splitlines()] if out.exists() else []
    done={row['matrix'] for row in old}
    if len(done)!=len(old) or not done.issubset(names[part::m['parts']]):raise ValueError('Invalid resume state')
    storage=args.output/'spectra'/arm['id'];storage.mkdir(parents=True,exist_ok=True)
    with out.open('a') as stream:
        for name in names[part::m['parts']]:
            if name in done:continue
            w,dtype0=base.get(name);t,dtype1=target.get(name)
            hashes=dict(base_sha256=hashlib.sha256(w.tobytes()).hexdigest(),target_sha256=hashlib.sha256(t.tobytes()).hexdigest())
            if any(hashes[key]!=identities[name][key] for key in hashes):raise ValueError('Weights differ from previous probes')
            row,spectra=analyze(w,t,m['lengths'])
            path=storage/f'{name}.npz';tmp=path.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,**spectra);tmp.replace(path)
            row.update(model=arm['id'],matrix=name,base_dtype=dtype0,target_dtype=dtype1,**hashes,
                       spectra_file=str(path.relative_to(args.output)),spectra_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush()
            print(f"DONE {arm['id']} {name}",flush=True)


if __name__=='__main__':main()
