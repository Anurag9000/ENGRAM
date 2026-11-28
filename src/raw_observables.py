"""Fixed pointwise image signatures, no learned preprocessing."""
import numpy as np
from scipy import ndimage

def raw_image(image,source,**p):
    a=np.asarray(image,float)
    if a.ndim!=3 or a.shape[2]!=3 or not np.isfinite(a).all():raise ValueError("RGB image required")
    a=a/255.
    if source=="raw_histogram":
        bins=p.get("bins",16)
        if bins<2:raise ValueError("At least two bins")
        return np.concatenate([np.histogram(a[:,:,j],bins=bins,range=(0,1))[0]/a.shape[0]/a.shape[1] for j in range(3)])
    g=a@np.array([.299,.587,.114])
    if source=="raw_edge":
        dx=ndimage.sobel(g,axis=1,mode="reflect")/8;dy=ndimage.sobel(g,axis=0,mode="reflect")/8
        return np.stack([dx.ravel(),dy.ravel(),np.hypot(dx,dy).ravel()],1)
    if source=="raw_texture":
        # Eight-neighbor LBP, fixed comparison convention, interior pixels.
        c=g[1:-1,1:-1];code=np.zeros_like(c,dtype=int)
        for j,(r,s) in enumerate(((0,0),(0,1),(0,2),(1,2),(2,2),(2,1),(2,0),(1,0))):
            code|=(g[r:r+c.shape[0],s:s+c.shape[1]]>=c).astype(int)<<j
        return np.bincount(code.ravel(),minlength=256)/code.size
    if source=="raw_wavelet":
        # Orthogonal 2D Haar, per-level subband energy and absolute mean.
        z=g;out=[]
        for _ in range(p.get("levels",3)):
            if min(z.shape)<2 or any(n%2 for n in z.shape):raise ValueError("Haar requires even spatial dimensions")
            a,b,c,d=z[::2,::2],z[::2,1::2],z[1::2,::2],z[1::2,1::2]
            bands=((a+b+c+d)/2,(a-b+c-d)/2,(a+b-c-d)/2,(a-b-c+d)/2)
            for v in bands:out.extend([np.mean(v*v),np.mean(abs(v))])
            z=bands[0]
        return np.array(out)
    raise ValueError("Unknown raw observable")
