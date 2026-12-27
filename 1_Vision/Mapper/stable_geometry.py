"""Coherent planar calibration for the Studio camera pipeline.

No synthetic marker positions or new timestamps are generated. Every fit uses
one complete observation (or measured multi-corner correspondences from it).
"""
from collections import deque
import math
import cv2
import numpy as np


def valid_quad(q, minimum=2500):
    q=np.asarray(q,dtype=np.float32)
    return (q.shape==(4,2) and np.isfinite(q).all() and
            cv2.isContourConvex(q) and cv2.contourArea(q,oriented=True)>=minimum and
            np.min(np.linalg.norm(np.roll(q,-1,axis=0)-q,axis=1))>=15)


def checked_geometry(H, width, height, minimum):
    if H is None or np.shape(H)!=(3,3) or not np.isfinite(H).all():
        raise ValueError('invalid_matrix')
    try: inv=np.linalg.inv(H)
    except np.linalg.LinAlgError as exc: raise ValueError('singular_matrix') from exc
    dst=np.array([[0,0],[width-1,0],[width-1,height-1],[0,height-1]],np.float64)
    # All board points must be on the same side of the projective horizon.
    scale=np.c_[dst,np.ones(4)]@inv[2]
    if not np.isfinite(scale).all() or min(abs(scale))<1e-9*max(abs(scale)) or not (np.all(scale>0) or np.all(scale<0)):
        raise ValueError('projective_horizon')
    poly=cv2.perspectiveTransform(dst.reshape(-1,1,2),inv).reshape(4,2)
    if not valid_quad(poly,minimum):raise ValueError('invalid_board_polygon')
    return poly.astype(np.float32)


def fit_measured_corners(markers, ids, layout, board_cm, size, threshold=2.5, minimum=2500):
    """Layout is *measured* cm, ArUco decoded corner order, not screen order.

    RANSAC in rectified image pixels. Require all four marker groups to agree.
    Refit to accepted points and reject inconsistent layouts rather than guess.
    """
    if len(ids)!=4 or len(set(ids))!=4 or any(i not in markers for i in ids):raise ValueError('four_markers_required')
    width,height=size; dims=np.asarray(board_cm,dtype=float)
    if dims.shape!=(2,) or not np.isfinite(dims).all() or np.any(dims<=0):raise ValueError('invalid_board_size')
    try:
        src=np.asarray([markers[i] for i in ids],dtype=np.float64)
        cm=np.asarray([layout[str(i)] for i in ids],dtype=np.float64)
    except (KeyError,TypeError,ValueError) as exc:raise ValueError('missing_measured_corners') from exc
    if src.shape!=(4,4,2) or cm.shape!=src.shape or not np.isfinite(src).all() or not np.isfinite(cm).all():raise ValueError('invalid_correspondences')
    if any(not cv2.isContourConvex(q.astype(np.float32)) or cv2.contourArea(q.astype(np.float32),oriented=True)<=0 for q in cm):raise ValueError('invalid_measured_corner_order')
    dst=cm.reshape(16,2)/dims*np.array([width-1,height-1]); src=src.reshape(16,2)
    H,mask=cv2.findHomography(src,dst,cv2.RANSAC,float(threshold))
    if H is None or mask is None:raise ValueError('fit_failed')
    inliers=mask.reshape(-1).astype(bool)
    if np.any(inliers.reshape(4,4).sum(axis=1)<3):raise ValueError('marker_layout_disagreement')
    H,_=cv2.findHomography(src[inliers],dst[inliers],0)
    polygon=checked_geometry(H,width,height,minimum)
    errors=np.linalg.norm(cv2.perspectiveTransform(src.reshape(-1,1,2),H).reshape(-1,2)-dst,axis=1)
    # Recheck consensus after final refit.
    ok=errors<=float(threshold)
    if np.any(ok.reshape(4,4).sum(axis=1)<3):raise ValueError('marker_layout_disagreement')
    return H,polygon,{'fit':'16_corner_ransac','inliers':int(ok.sum()),'rms_px':float(np.sqrt(np.mean(errors[ok]**2))), 'max_residual_px':float(errors.max())}


class CoherentGeometry:
    def __init__(self, config):
        self.config=config; self.anchor=None; self.bootstrap=max(1,min(60,int(config.get('homography_bootstrap_frames',12))))
        self.samples=deque(maxlen=max(self.bootstrap,min(60,int(config.get('homography_refine_frames',48)))))
        self.H=None; self.polygon=None; self.invalid=False; self.last_visible=None; self.last_full=None
        self.last_seen={}; self.quality={}; self.manual_ref=None; self.needs_full_check=False

    def _aggregate(self):
        # Symmetric trimmed mean of complete observations. With a few frames use
        # the median; after refinement average central samples to reduce jitter.
        stack=np.stack(self.samples)
        trim=int(len(stack)*.1)
        if trim==0:return np.median(stack,axis=0).astype(np.float32)
        ordered=np.sort(stack,axis=0)
        return ordered[trim:-trim].mean(axis=0,dtype=np.float64).astype(np.float32)

    def reset(self):
        self.__init__(self.config)

    def update(self, markers, frame_idx, now, locked, fit):
        ids=[int(i) for i in self.config['board_marker_ids']]
        visible={}
        for i in ids:
            if i in markers:
                a=np.asarray(markers[i],dtype=np.float32)
                if a.shape==(4,2) and np.isfinite(a).all() and cv2.isContourConvex(a) and cv2.contourArea(a,oriented=True)>4:visible[i]=a
        info={'visible_ids':sorted(visible),'cached_ids':sorted(set(ids)-set(visible)),
              'valid':False,'assumption':'fixed_camera_and_board','fit':self.quality.get('fit','four_point'),
              'bootstrap_count':len(self.samples),'bootstrap_required':self.bootstrap,
              'geometry_locked':bool(locked),'reason':'waiting_for_four_markers'}
        if self.invalid:
            info['reason']='camera_or_board_moved';return None,info
        jump=float(self.config.get('fixed_marker_jump_px',8.))
        if self.anchor is not None and any(np.max(np.linalg.norm(a-self.anchor[i],axis=1))>jump for i,a in visible.items()):
            self.invalid=True; info['reason']='camera_or_board_moved';return None,info
        if visible:
            self.last_visible=now
            self.last_seen.update({i:frame_idx for i in visible})
        if self.needs_full_check and len(visible)!=4:
            info['reason']='reconnect_waiting_full_markers';return None,info
        if len(visible)==4:
            self.needs_full_check=False
            self.last_full=now
            if self.H is None:
                candidate=np.stack([visible[i] for i in ids])
                if self.samples and np.max(np.linalg.norm(candidate-self.samples[0],axis=2))>jump:
                    self.samples.clear()
                self.samples.append(candidate.copy())
                info['bootstrap_count']=len(self.samples)
                if len(self.samples)<self.bootstrap:
                    info['reason']='collecting_stable_frames';return None,info
                averaged=self._aggregate()
                coherent={i:a for i,a in zip(ids,averaged)}
                try: H,poly,quality=fit(coherent)
                except (ValueError,cv2.error,np.linalg.LinAlgError) as exc:
                    self.samples.clear();info['reason']=str(exc);return None,info
                self.H,self.polygon,self.quality=H,poly,quality
                self.anchor={i:a.copy() for i,a in coherent.items()}
            elif not locked:
                candidate=np.stack([visible[i] for i in ids])
                self.samples.append(candidate.copy())
                averaged=self._aggregate()
                coherent={i:a for i,a in zip(ids,averaged)}
                try: H,poly,quality=fit(coherent)
                except (ValueError,cv2.error,np.linalg.LinAlgError) as exc:
                    info['reason']=str(exc);return None,info
                self.H,self.polygon,self.quality=H,poly,quality
            # After the color map is locked, the calibrated geometry is frozen.
        elif self.H is None:
            self.samples.clear();return None,info
        info.update(self.quality)
        info['age_frames']={str(i):frame_idx-self.last_seen.get(i,frame_idx) for i in ids}
        info['no_marker_seconds']=round(max(0.,now-self.last_visible),3) if self.last_visible is not None else None
        maximum=float(self.config.get('homography_all_hidden_limit_s',2.0))
        if not visible and maximum>0 and (self.last_visible is None or now-self.last_visible>maximum):
            info['reason']='all_markers_hidden_timeout';return None,info
        info.update(valid=True,reason='complete' if len(visible)==4 else 'fixed_geometry_partial_visibility')
        return (self.H,self.polygon),info
