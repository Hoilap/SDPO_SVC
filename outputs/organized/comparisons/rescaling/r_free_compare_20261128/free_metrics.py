"""Free-block entropy rank; denominator is available rank slots, not measured rank."""
import math

def measure(delta,basis):
 import numpy as np
 from scipy.linalg import cho_solve,svdvals
 tall,w,tail,long_tail,factor,k,error=basis
 d=np.ascontiguousarray(delta if tall else delta.T,dtype=np.float64)
 reduced=d@tail
 if w.shape[0]==w.shape[1]:
  block=long_tail.T@reduced
 else:
  block=reduced-w@cho_solve(factor,w.T@reduced)
  block+=long_tail@(long_tail.T@reduced)
 s=svdvals(block,check_finite=False);capacity=min(delta.shape)-k
 assert len(s)==capacity
 energy=float(s@s);total=float(np.einsum('ij,ij->',d,d))
 if not total or energy<=total*1e-20:
  return dict(k=k,free_rank_slots=capacity,R_free=None,R_free_energy=None,free_energy=energy,delta_energy=total,status='zero_or_unresolved_free_update')
 def entropy(a):
  p=a/a.sum();return float(np.exp(-np.sum(p[p>0]*np.log(p[p>0]))))
 effective=entropy(s);effective_energy=entropy(s*s)
 assert 1-1e-8<=effective<=capacity+1e-7
 return dict(k=k,free_rank_slots=capacity,effective_rank_sigma=effective,effective_rank_energy=effective_energy,
             R_free=effective/capacity,R_free_energy=effective_energy/capacity,free_energy=energy,delta_energy=total,
             tail_energy_fraction=energy/total,free_singular_values=s.tolist(),status='computed')
