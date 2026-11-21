"""Reconstruct the multidimensional hybrid face gate from radiative HDF5 data."""
import numpy as np


POLICY = "local_tangent_flux_and_cell_heating_v1"
WEAK_FLUX_FRACTION = 1e-3
WEAK_JUMP_FRACTION = 1e-4
WEAK_HEATING_FLOOR_FRACTION = 1e-3
WEAK_HEATING_FRACTION = .01


def verify_flux_admission(replayed, reported):
    if not isinstance(reported,dict):
        raise ValueError("missing reported overlap flux admission metrics")
    for key,expected in replayed.items():
        actual = reported.get(key)
        if key == "weak_overlap_faces":
            matches = type(actual) is int and actual == expected
        else:
            array = np.asarray(actual)
            matches = (array.shape == np.shape(expected) and array.dtype.kind in "fiu" and
                       np.allclose(array,expected,rtol=1e-9,atol=1e-12))
        if not matches:
            raise ValueError("raw overlap flux admission mismatch "+key)


def replay_flux_admission(fields, meta):
    config = meta["config"]
    hybrid = config["radiation"].get("hybrid", {})
    policy = hybrid.get("overlap_flux_admission")
    if policy is None:
        return None
    if policy != POLICY or not 2 <= config["ndim"] <= 3:
        raise ValueError("unsupported raw overlap flux admission identity")

    shape = np.asarray(meta["augmented_shape"])
    dim = config["ndim"]
    strides = np.r_[1,np.cumprod(shape[:-1])]
    nodes = np.arange(np.prod(shape))
    strides = strides[:dim]
    number = len(nodes)
    physical = fields["material_center_valid"].astype(bool)
    periodic = meta["periodic_axes"]
    coords = (nodes[None,:]//strides[:,None]) % shape[:dim,None]
    steps = np.asarray(meta["upper_cm"][:dim])-np.asarray(meta["lower_cm"][:dim])
    steps /= np.asarray(config["global_shape"][:dim])

    prev, nxt = [], []
    for a, length in enumerate(shape[:dim]):
        lo, hi = coords[a]==0, coords[a]==length-1
        before, after = nodes-strides[a], nodes+strides[a]
        before[lo] = nodes[lo]+(length-1)*strides[a] if periodic[a] else number
        after[hi] = nodes[hi]-(length-1)*strides[a] if periodic[a] else number
        prev.append(before)
        nxt.append(after)
    prev, nxt = np.array(prev), np.array(nxt)

    f = fields["faces"]
    axis = f["face_normal"]
    anchor = f["face_anchor_global_id"]
    plus = np.full((dim,number+1),np.nan)
    plus[axis,anchor] = f["Fface"]
    minus = np.take_along_axis(plus,prev,axis=1)
    plus = plus[:,:number]
    complete = np.all(np.isfinite(minus)&np.isfinite(plus),axis=0)&physical
    axis_scale = np.maximum(abs(plus),abs(minus))
    tangent = np.zeros((dim,number+1))
    for a in range(dim):
        tangent[a,:number][complete] = np.max(np.delete(axis_scale,a,axis=0)[:,complete],axis=0)
    right = nxt[axis,anchor]
    reference = np.minimum(tangent[axis,anchor],tangent[axis,right])

    layer = coords[-1,anchor]
    cut = hybrid["cut_cells"]
    overlap = (f["Fface_weight_SC"]<1.) & ((layer>cut) | ((layer==cut)&(axis==dim-1)))
    if np.any(overlap & (right==number)):
        raise ValueError("matched raw overlap has no neighboring node")
    sc, diffusion = f["Fface_native_SC"], f["Fface_native_diffusion"]
    scale = np.maximum(abs(sc),abs(diffusion))
    jump = abs(sc-diffusion)
    planck = np.r_[fields["B"],0.]
    floor = 1e-10*np.pi*np.maximum(planck[anchor],planck[right])
    native = np.divide(jump,scale,out=np.zeros_like(scale),where=overlap & (scale>floor))
    weak = overlap&(reference>0)&(scale <= WEAK_FLUX_FRACTION*reference)
    strong = np.where(weak,0,native)
    weak_by_face = np.divide(jump,reference,out=np.zeros_like(scale),where=weak)

    weak_delta = np.zeros((dim,number+1))
    weak_delta[axis[weak],anchor[weak]] = jump[weak]
    heat = np.sum((weak_delta[:,:number]+np.take_along_axis(weak_delta,prev,axis=1))/steps[:,None],axis=0)
    heating_scale = np.maximum(abs(np.sum((minus-plus)/steps[:,None],axis=0)),
                               WEAK_HEATING_FLOOR_FRACTION*np.sum(axis_scale/steps[:,None],axis=0))
    heat_ratio = np.divide(heat,heating_scale,out=np.zeros_like(heat),where=heat>0)
    def per_axis(values):
        return [float(np.max(values[axis==a],initial=0.)) for a in range(3)]
    result = {
        "max_overlap_native_flux_error": float(np.max(native,initial=0.)),
        "max_overlap_native_flux_error_axis": per_axis(native),
        "max_overlap_strong_flux_error": float(np.max(strong,initial=0.)),
        "max_overlap_strong_flux_error_axis": per_axis(strong),
        "max_overlap_weak_flux_jump_ratio": float(np.max(weak_by_face,initial=0.)),
        "max_overlap_weak_heating_ratio": float(np.max(heat_ratio,initial=0.)),
        "weak_overlap_faces": int(np.sum(weak)),
    }
    if not np.isfinite(heat_ratio).all() or \
       result["max_overlap_strong_flux_error"]>hybrid["flux_match_tolerance"]+1e-12 or \
       result["max_overlap_weak_flux_jump_ratio"]>WEAK_JUMP_FRACTION+1e-12 or \
       result["max_overlap_weak_heating_ratio"]>WEAK_HEATING_FRACTION+1e-12:
        raise ValueError("raw overlap fails strong-face, weak-face, or adjacent heating requirement")
    return result
