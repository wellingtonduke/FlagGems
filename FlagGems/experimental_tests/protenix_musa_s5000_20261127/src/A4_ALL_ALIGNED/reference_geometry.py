import numpy as np
def align(a,b):
 a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64)
 assert a.shape==b.shape and a.ndim==2 and a.shape[1]==3
 assert np.isfinite(a).all() and np.isfinite(b).all()
 ac=a-a.mean(0);bc=b-b.mean(0)
 u,_,vt=np.linalg.svd(ac.T@bc);d=np.eye(3);d[-1,-1]=np.linalg.det(u@vt)
 delta=ac@(u@d@vt)-bc;dist=np.linalg.norm(delta,axis=1);rmsd=float(np.sqrt(np.mean(dist**2)))
 return {'kabsch_rmsd_angstrom':rmsd,'max_atom_distance_angstrom':float(dist.max()),'coordinate_gate':'BELOW_0.1A' if rmsd<.1 else 'ABOVE_0.1A'}
