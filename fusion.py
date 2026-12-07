"""Межкамерная проверка восстановленных точек, без изменения доноров."""
from dataclasses import dataclass
import numpy as np
import cv2
from geometry import project, unproject

UNKNOWN, SUPPORT, DEPTH_CONFLICT, OCCLUDED, SILHOUETTE = range(5)
ORIGINAL, CONFIRMED, UNVERIFIED, REJECTED = range(1,5)

@dataclass(frozen=True)
class FusionConfig:
    abs_mm: float = 50.
    relative: float = .02
    radius_px: int = 1
    min_samples: int = 5
    silhouette_margin_px: int = 5
    min_depth_conflicts: int = 1
    min_silhouette_conflicts: int = 2

    def __post_init__(self):
        if (not np.isfinite([self.abs_mm,self.relative]).all() or self.abs_mm<=0 or self.relative<0
            or not 0<=self.radius_px<=5 or not 1<=self.min_samples<=(2*self.radius_px+1)**2
            or self.silhouette_margin_px<0 or min(self.min_depth_conflicts,self.min_silhouette_conflicts)<1):
            raise ValueError('Некорректные пороги')


def valid_depth(d):
    return np.isfinite(d)&(d>=300)&(d<=4500)


def observe(xyz,target,calibration,config=FusionConfig()):
    """Один голос на точку. Проверяем только исходную глубину.
    Для глубинного голоса центр должен быть донором, окрестность согласована.
    """
    depth=target['depth_original']
    donor=target['donor_mask'] & valid_depth(depth)
    h,w=depth.shape
    result=np.zeros(len(xyz),np.uint8)
    uv,z=project(xyz,calibration)
    inside=(np.isfinite(uv).all(axis=1)&np.isfinite(z)&(z>0)&
            (uv[:,0]>=0)&(uv[:,0]<=w-1)&(uv[:,1]>=0)&(uv[:,1]<=h-1))
    idx=np.flatnonzero(inside)
    if not len(idx): return result
    u,v=np.rint(uv[idx]).astype(int).T
    zz=z[idx]
    r=config.radius_px
    yy,xx=np.mgrid[-r:r+1,-r:r+1]
    pu,pv=u[:,None]+xx.ravel(),v[:,None]+yy.ravel()
    valid=(pu>=0)&(pu<w)&(pv>=0)&(pv<h)
    pu,pv=pu.clip(0,w-1),pv.clip(0,h-1)
    dd=depth[pv,pu].astype(float)
    good=valid&donor[pv,pu]
    lo=np.where(good,dd,np.inf).min(axis=1)
    hi=np.where(good,dd,-np.inf).max(axis=1)
    center=depth[v,u]
    tau=np.maximum(config.abs_mm,config.relative*np.maximum(zz,np.where(valid_depth(center),center,0)))
    coherent=donor[v,u]&(good.sum(axis=1)>=config.min_samples)&((hi-lo)<=2*tau)
    code=np.zeros(len(idx),np.uint8)
    code[coherent&(zz<lo-tau)]=DEPTH_CONFLICT
    code[coherent&(zz>hi+tau)]=OCCLUDED
    code[coherent&(np.abs(zz-center)<=tau)]=SUPPORT
    # Силуэт с запасом. Возможный передний объект блокирует голос силуэта.
    m=config.silhouette_margin_px
    mask=target['sam_mask'].astype(np.uint8)
    if m: mask=cv2.dilate(mask,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*m+1,2*m+1)))
    possible_occluder=np.any(valid&valid_depth(dd)&(dd<zz[:,None]-tau[:,None]),axis=1)
    if target['sam_mask'].any():
        code[(code==UNKNOWN)&~mask[v,u].astype(bool)&~possible_occluder]=SILHOUETTE
    result[idx]=code
    return result


def classify_votes(votes,config=FusionConfig()):
    counts={name:(votes==code).sum(axis=0).astype(np.uint16) for name,code in
            [('support',SUPPORT),('depth_conflicts',DEPTH_CONFLICT),('occluded',OCCLUDED),
             ('silhouette_conflicts',SILHOUETTE),('unknown',UNKNOWN)]}
    rejected=(counts['depth_conflicts']>=config.min_depth_conflicts)|(counts['silhouette_conflicts']>=config.min_silhouette_conflicts)
    confirmed=(~rejected&(counts['support']>0)&(counts['depth_conflicts']==0)&(counts['silhouette_conflicts']==0))
    labels=np.full(votes.shape[1],UNVERIFIED,np.uint8)
    labels[confirmed]=CONFIRMED
    labels[rejected]=REJECTED
    return labels,counts


def validate_view(name, data, calibrations, config=FusionConfig()):
    """Статусы новых точек. Не меняет ни исходные измерения, ни карту глубины."""
    src = data[name]
    filled = src['filled_mask']
    v, u = np.where(filled)
    xyz = unproject(np.column_stack((u, v)), src['depth_completed'][v, u], calibrations[name])
    targets = sorted(set(data) - {name})
    votes = np.array([observe(xyz, data[j], calibrations[j], config) for j in targets],
                     dtype=np.uint8).reshape(len(targets), len(u))
    labels, _ = classify_votes(votes, config)
    status = np.zeros(filled.shape, np.uint8)
    status[src['donor_mask']] = ORIGINAL
    status[v, u] = labels
    return status
