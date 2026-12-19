"""Full-thin left-subspace D, with structural zeros reported explicitly.

For tall full-column-rank W and H=||W||*delta/||delta||, let H_perp
be H outside col(W). Then D(r)^2 = r^2/n * tr(K G(r)^-1), where
K=H_perp.T@H_perp and G(r)=(W+rH).T@(W+rH). A QR residual builds K
without subtracting nearly equal energies. Full thin left spaces of
wide/square matrices equal the ambient row-coordinate space: D=0.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


def prepare(w,target):
    import numpy as np
    from scipy.linalg import qr
    if w.shape!=target.shape:raise ValueError('Weight shape mismatch')
    delta=target-w;base=float(np.einsum('ij,ij->',w,w));change=float(np.einsum('ij,ij->',delta,delta))
    if not base or not change:raise ValueError('Nonzero weights/update required')
    h=delta*math.sqrt(base/change);m,n=w.shape
    if m<=n:return dict(structural_zero=True,actual_r=math.sqrt(change/base),shape=[m,n],rank_slots=m)
    q,_=qr(w,mode='economic',check_finite=False)
    residual=h-q@(q.T@h)
    K=residual.T@residual
    g0=w.T@w;gh=h.T@h;cross=w.T@h;cross=cross+cross.T
    return dict(structural_zero=False,actual_r=math.sqrt(change/base),shape=[m,n],rank_slots=n,
                K=K,g0=g0,gh=gh,cross=cross,w=w,h=h,residual=residual,force_QR=False)


def value(prepared,r,force_qr=False):
    if prepared['structural_zero']:return 0.
    import numpy as np
    from scipy.linalg import cho_factor,cho_solve,qr,solve_triangular
    use_qr=force_qr or prepared['force_QR']
    if not use_qr:
        gram=prepared['g0']+r*prepared['cross']+r*r*prepared['gh']
        try:
            solution=cho_solve(cho_factor(gram,check_finite=False),prepared['K'],check_finite=False)
            squared=r*r*float(np.trace(solution))/prepared['rank_slots']
        except np.linalg.LinAlgError:
            use_qr=True
    if use_qr:
        upper=qr(prepared['w']+r*prepared['h'],mode='economic',check_finite=False)[1]
        reduced=solve_triangular(upper.T,prepared['residual'].T,lower=True,check_finite=False)
        squared=r*r*float(np.einsum('ij,ij->',reduced,reduced))/prepared['rank_slots']
    if squared < -1e-12 or squared > 1+1e-7:raise ValueError('Invalid full-left distance')
    return math.sqrt(max(squared,0.))


def write_csv(path,rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def collect(m,output):
    import numpy as np
    matrices=[];summaries=[];actual=[];raw=[]
    for arm in m['models']:
        rows=[]
        for part in range(m['parts']):
            rows += [json.loads(line) for line in (output/f"{arm['id']}-part-{part}.jsonl").read_text().splitlines()]
        if len(rows)!=252 or len({row['matrix'] for row in rows})!=252:raise ValueError('Incomplete coverage')
        raw.extend(rows)
        zeros=[row for row in rows if row['structural_zero']]
        tall=[row for row in rows if not row['structural_zero']]
        if len(zeros)!=144 or len(tall)!=108:raise ValueError('Unexpected projection shapes')
        for index,r in enumerate(m['lengths']):
            valid=[row for row in tall if row['probes'][index]['D'] is not None]
            values=[row['probes'][index]['D'] for row in valid]
            summaries.append(dict(model=arm['id'],label=arm['label'],math_step=arm['math_step'],science_step=arm['science_step'],r=r,
                                  structural_zero_matrices=len(zeros),informative_matrices=len(tall),valid_informative_matrices=len(valid),
                                  mean_D_full_left_informative=math.fsum(values)/len(values) if values else None,
                                  rms_D_full_left_informative=math.sqrt(math.fsum(v*v for v in values)/len(values)) if values else None,
                                  mean_D_full_left_all=math.fsum(values)/(len(zeros)+len(values)) if values else None))
            for row in rows:
                p=row['probes'][index]
                matrices.append(dict(model=arm['id'],label=arm['label'],math_step=arm['math_step'],science_step=arm['science_step'],
                                     matrix=row['matrix'],projection=row['matrix'].split('.')[-2],r=r,D_full_left=p['D'],
                                     structural_zero=row['structural_zero'],numerically_rank_deficient=p['rank_deficient']))
        valid=[row for row in tall if row['actual_D'] is not None]
        actual.append(dict(model=arm['id'],label=arm['label'],math_step=arm['math_step'],science_step=arm['science_step'],
                           structural_zero_matrices=144,valid_informative_matrices=len(valid),
                           actual_mean_D_full_left_informative=math.fsum(row['actual_D'] for row in valid)/len(valid) if valid else None))
    grouped=[]
    for arm in m['models']:
        for r in m['lengths']:
            for projection in ('q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'):
                selected=[row for row in matrices if row['model']==arm['id'] and row['r']==r and row['projection']==projection]
                values=[row['D_full_left'] for row in selected if row['D_full_left'] is not None]
                grouped.append(dict(model=arm['id'],label=arm['label'],science_step=arm['science_step'],r=r,projection=projection,
                                    matrix_count=36,valid_matrix_count=len(values),structural_zero=all(row['structural_zero'] for row in selected),
                                    mean_D_full_left=math.fsum(values)/len(values) if values else None))
    result=dict(manifest=m,definition='All min(m,n) thin-SVD left directions; wide/square left spaces structurally fixed. Tall-only and all-matrix means separate.',results=summaries,actual=actual,matrices=raw)
    (output/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    write_csv(output/'summary.csv',summaries);write_csv(output/'actual.csv',actual)
    write_csv(output/'per_matrix.csv',matrices);write_csv(output/'by_projection.csv',grouped)
    print(json.dumps(summaries,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--spectra-root',type=Path);p.add_argument('--task',type=int)
    args=p.parse_args();m=json.loads(args.manifest.read_text());args.output.mkdir(parents=True,exist_ok=True)
    if args.task is None:collect(m,args.output);return
    if args.spectra_root is None:p.error('--spectra-root required for computation')
    import numpy as np
    from measure_equal_step_geometry import NumpySource
    arm_index,part=divmod(args.task,m['parts']);arm=m['models'][arm_index]
    identities=json.loads((args.manifest.parent/'identities.json').read_text())[arm['id']]
    names=sorted(identities)
    path=args.output/f"{arm['id']}-part-{part}.jsonl"
    previous=[json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    done={row['matrix'] for row in previous}
    if len(done)!=len(previous) or not done.issubset(names[part::m['parts']]):raise ValueError('Invalid resume records')
    base,target=(NumpySource(Path(arm[key])) for key in ['base','target'])
    with path.open('a') as f:
        for name in names[part::m['parts']]:
            if name in done:continue
            ref=identities[name];rows,cols=ref['shape']
            if rows<=cols:
                row=dict(model=arm['id'],matrix=name,shape=ref['shape'],structural_zero=True,rank_slots=rows,
                         base_sha256=ref['base_sha256'],target_sha256=ref['target_sha256'],actual_D=0.,
                         probes=[dict(r=r,D=0.,rank_deficient=False) for r in m['lengths']])
            else:
                w,_=base.get(name);t,_=target.get(name)
                hashes=dict(base_sha256=hashlib.sha256(w.tobytes()).hexdigest(),target_sha256=hashlib.sha256(t.tobytes()).hexdigest())
                if any(hashes[key]!=ref[key] for key in hashes):raise ValueError('Input identity mismatch')
                with np.load(args.spectra_root/'spectra'/arm['id']/f'{name}.npz') as spectra:
                    baseline=spectra['base'];probe_s=[spectra[f'probe_{index}'] for index in range(len(m['lengths']))]
                if baseline[-1]<=baseline[0]*1e-7:
                    from scipy.linalg import svdvals
                    baseline=svdvals(w,check_finite=False)
                base_deficient=bool(baseline[-1]<=baseline[0]*1e-12)
                setup=None if base_deficient else prepare(w,t)
                if setup is not None:setup['force_QR']=bool(baseline[-1]<baseline[0]*1e-5)
                probes=[]
                for r,s in zip(m['lengths'],probe_s):
                    if not base_deficient and s[-1]<=s[0]*1e-7:
                        from scipy.linalg import svdvals
                        s=svdvals(w+r*setup['h'],check_finite=False)
                    deficient=bool(base_deficient or s[-1]<=s[0]*1e-12)
                    probes.append(dict(r=r,D=None if deficient else value(setup,r,force_qr=bool(s[-1]<s[0]*1e-5)),rank_deficient=deficient))
                row=dict(model=arm['id'],matrix=name,shape=ref['shape'],structural_zero=False,rank_slots=cols,
                         base_condition=float(baseline[0]/baseline[-1]) if baseline[-1] else None,
                         base_numerically_rank_deficient=base_deficient,**hashes,
                         actual_D=None if base_deficient else value(setup,setup['actual_r']),probes=probes)
            f.write(json.dumps(row,allow_nan=False)+'\n');f.flush()
            print(f"DONE {arm['id']} {name}",flush=True)


if __name__=='__main__':main()
