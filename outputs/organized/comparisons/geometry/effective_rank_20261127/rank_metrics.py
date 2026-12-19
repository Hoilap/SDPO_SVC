import math

def rank_metrics(values, shape):
 s=list(map(float,values));assert s and all(math.isfinite(v) and v>=0 for v in s)
 assert all(a>=b for a,b in zip(s,s[1:]))
 n=len(s);scale=s[0]
 assert n==min(shape)
 if not scale:return dict(rank_slots=n,numerical_rank=0,rank_threshold=0.,entropy_rank_sigma=0.,entropy_rank_energy=0.,stable_rank=0.,participation_rank=0.,rank90=0,rank99=0,normalized_entropy_rank_energy=0.,effective_over_rank_sigma=None,effective_over_rank_energy=None,entropy_rank_sigma_full=0.,entropy_rank_energy_full=0.)
 t=[v/scale for v in s];e=[v*v for v in t];z=math.fsum(t);energy=math.fsum(e)
 def erank(a,total):return math.exp(-math.fsum((v/total)*math.log(v/total) for v in a if v))
 def coverage(f):
  running=0.
  for i,v in enumerate(e,1):
   running+=v
   if running>=f*energy:return i
  return n
 a_full=erank(t,z);b_full=erank(e,energy)
 threshold=max(shape)*2**-23
 keep=[v for v in t if v>threshold];ke=[v*v for v in keep];nr=len(keep)
 a=erank(keep,math.fsum(keep));b=erank(ke,math.fsum(ke))
 assert 1-1e-10<=b<=a+1e-8 and a<=nr+1e-7
 return dict(rank_slots=n,numerical_rank=nr,rank_threshold=scale*threshold,entropy_rank_sigma=a,entropy_rank_energy=b,stable_rank=energy,participation_rank=energy**2/math.fsum(v*v for v in e),rank90=coverage(.9),rank99=coverage(.99),normalized_entropy_rank_energy=b/n,effective_over_rank_sigma=a/nr,effective_over_rank_energy=b/nr,entropy_rank_sigma_full=a_full,entropy_rank_energy_full=b_full)
