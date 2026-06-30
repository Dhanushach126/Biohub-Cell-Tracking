from __future__ import annotations
import os
import sys
import json
import time
import gc
from dataclasses import dataclass, field
from copy import deepcopy
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.optimize import linear_sum_assignment
from scipy.spatial import KDTree as cKDTree
try:
    from skimage.feature import peak_local_max
    # pyrefly: ignore [missing-import]
    from skimage.filters import threshold_otsu
    _SK = True
except Exception:
    _SK = False

try:
    # pyrefly: ignore [missing-import]
    import zarr
except ImportError:
    zarr = None

try:
    # pyrefly: ignore [missing-import]
    import blosc2
except ImportError:
    blosc2 = None

SCALE_ZYX = np.array([1.625, 0.40625, 0.40625])      # (Z,Y,X) µm/voxel — physical scale

# resolve competition root: Kaggle first, then local ./data
CANDIDATES = [
    "/kaggle/input/biohub-cell-tracking-during-development",
    "/kaggle/input/competitions/biohub-cell-tracking-during-development",
    "data",
]
ROOT = next((p for p in CANDIDATES if Path(p, "test").exists()), "data")
TEST_DIR  = Path(ROOT) / "test"
TRAIN_DIR = Path(ROOT) / "train"
OUT = "submission.csv"
print("data root:", ROOT, "| test movies:", len(list(TEST_DIR.glob('*.zarr'))))

@dataclass
class Config:
    scale: np.ndarray = field(default_factory=lambda: SCALE_ZYX.copy())
    # detection
    xy_ds: int = 4
    smooth_sigma: float = 1.0
    min_peak_dist: int = 2
    thresh_rel: float = 0.31
    use_otsu: bool = True
    nms_radius_um: float = 3.85
    border_z: int = 0                # keep z-edge peaks
    max_nodes_per_frame: int = 0     # 0 = uncapped
    refine_rz: int = 2
    refine_ryx: int = 5
    
    # adaptive thresholding
    adaptive_threshold_z: bool = True
    adaptive_min_variance_ratio: float = 0.25
    adaptive_min_thr_ratio: float = 0.5
    
    # linking
    max_link_dist_um: float = 11.25
    use_motion: bool = True
    relaxed_link_gate_um: float = 2.0  # extra distance allowed under motion prediction
    
    # division
    detect_divisions: bool = True
    div_parent_dist_um: float = 9.0
    div_sister_dist_um: float = 9.0
    div_min_angle_cos: float = -0.4    # cos angle limit (obtuse, <= -0.4 corresponds to >= 113 degrees)
    div_persistence_frames: int = 1   # daughters must exist for at least this many frames
    
    # pruning
    prune_isolated: bool = True
    keep_strong_isolated_q: float = 0.0


STRATEGY = "A_072_PLUS_EDGE_RECALL"

STRATEGY_PARAMS = {
    "CHAMPION_LOCK_072": dict(
        adaptive_threshold_z=False,
        detect_divisions=False,
    ),
    "A_072_PLUS_EDGE_RECALL": dict(
        thresh_rel=0.31,
        nms_radius_um=3.85,
        max_link_dist_um=11.25,
        adaptive_threshold_z=True,
        detect_divisions=True,
        div_parent_dist_um=9.0,
        div_sister_dist_um=9.0,
        div_min_angle_cos=-0.4,
        div_persistence_frames=1,
        prune_isolated=True,
        keep_strong_isolated_q=0.0,
    ),
}


def make_cfg(strategy=STRATEGY):
    if strategy not in STRATEGY_PARAMS:
        raise ValueError(f"Unknown STRATEGY={strategy}. Valid: {list(STRATEGY_PARAMS)}")
    cfg = Config()
    for key, value in STRATEGY_PARAMS[strategy].items():
        setattr(cfg, key, value)
    return cfg


def cfg_for_dataset(base_cfg, dataset):
    """Very small embryo-aware nudges."""
    cfg = deepcopy(base_cfg)
    if STRATEGY == "A_072_PLUS_EDGE_RECALL":
        if dataset.startswith("6bba"):
            cfg.max_link_dist_um = 11.50
            cfg.nms_radius_um = 3.75
            cfg.div_parent_dist_um = 8.5
            cfg.div_sister_dist_um = 8.5
        elif dataset.startswith("44b6"):
            cfg.max_link_dist_um = 10.75
            cfg.nms_radius_um = 3.95
            cfg.div_parent_dist_um = 9.5
            cfg.div_sister_dist_um = 9.5
    return cfg

CFG = make_cfg(STRATEGY)
print("strategy:", STRATEGY)
print(CFG)


# ------------------------------------------------------------------
# Readers — Zarr image (stream one frame) + GEFF ground-truth
# ------------------------------------------------------------------
def read_array_meta(zarr_path):
    with open(Path(zarr_path) / "0" / "zarr.json") as f:
        m = json.load(f)
    return dict(shape=tuple(m["shape"]), dtype=np.dtype(m["data_type"]),
                chunks=tuple(m["chunk_grid"]["configuration"]["chunk_shape"]))

_ZC = {}
def load_volume(zarr_path, t, meta=None):
    "One timepoint (Z,Y,X). Prefer the zarr lib; fall back to raw blosc2 chunk."
    if zarr is not None:
        try:
            key = str(zarr_path)
            # pyrefly: ignore [bad-index]
            if key not in _ZC: _ZC[key] = zarr.open(key, mode="r")["0"]
            # pyrefly: ignore [bad-index]
            return np.asarray(_ZC[key][t])
        except Exception:
            pass

    if blosc2 is not None:
        if meta is None: meta = read_array_meta(zarr_path)
        chunk = Path(zarr_path) / "0" / "c" / str(t) / "0" / "0" / "0"
        with open(chunk, "rb") as f:
            buf = blosc2.decompress(f.read())
        shape = meta["shape"]
        assert isinstance(shape, tuple)
        # pyrefly: ignore [no-matching-overload]
        return np.frombuffer(buf, dtype=meta["dtype"]).reshape(shape[1:])

    raise RuntimeError("Neither zarr nor blosc2 could be imported to load volume.")

def read_geff(geff_path):
    "GT graph -> nodes_df[node_id,t,z,y,x] + edges_df[source_id,target_id]; local validation only."
    import networkx as nx
    from geff import read as geff_read
    obj = geff_read(str(geff_path), backend="networkx")
    g = obj[0] if isinstance(obj, tuple) else obj
    nodes = pd.DataFrame([{"node_id": int(i), "t": int(round(float(d["t"]))),
                           "z": float(d["z"]), "y": float(d["y"]), "x": float(d["x"])}
                          for i, d in g.nodes(data=True)]).sort_values(["t","node_id"]).reset_index(drop=True)
    edges = pd.DataFrame([{"source_id": int(u), "target_id": int(v)} for u, v in g.edges()],
                         columns=["source_id","target_id"])
    return nodes, edges


# ------------------------------------------------------------------
# Detection — find calibrated cell centroids in one 3D frame
# ------------------------------------------------------------------
def _block_mean_xy(vol, f):
    Z, Y, X = vol.shape; Y2, X2 = (Y//f)*f, (X//f)*f
    v = vol[:, :Y2, :X2].astype(np.float32, copy=False)
    return v.reshape(Z, Y2//f, f, X2//f, f).mean(axis=(2, 4))

def _robust_threshold_global(sm, cfg):
    bg = float(np.median(sm))
    hi = float(np.percentile(sm, 99.9))
    rel = bg + cfg.thresh_rel * max(hi - bg, 1e-6)
    if cfg.use_otsu and _SK:
        try: return max(float(threshold_otsu(sm)), rel)
        except Exception: pass
    return max(float(np.percentile(sm, 96.0)), rel)

def _robust_thresholds_adaptive(sm, cfg):
    # Calculate global statistics as reference
    global_bg = float(np.median(sm))
    global_hi = float(np.percentile(sm, 99.9))
    global_diff = max(global_hi - global_bg, 1e-6)
    
    global_thr = global_bg + cfg.thresh_rel * global_diff
    if cfg.use_otsu and _SK:
        try:
            global_thr = max(float(threshold_otsu(sm)), global_thr)
        except Exception:
            pass
            
    Z = sm.shape[0]
    thresholds = []
    
    for z in range(Z):
        slice_sm = sm[z]
        slice_bg = float(np.median(slice_sm))
        slice_hi = float(np.percentile(slice_sm, 99.9))
        slice_diff = max(slice_hi - slice_bg, 1e-6)
        
        # Guard: if the slice has very low signal variance compared to global variance,
        # it is likely an empty outer slice. Fallback to global threshold.
        if slice_diff < cfg.adaptive_min_variance_ratio * global_diff:
            thresholds.append(global_thr)
        else:
            # Calculate local adaptive threshold
            rel_thr = slice_bg + cfg.thresh_rel * slice_diff
            if cfg.use_otsu and _SK:
                try:
                    rel_thr = max(float(threshold_otsu(slice_sm)), rel_thr)
                except Exception:
                    pass
            else:
                rel_thr = max(float(np.percentile(slice_sm, 96.0)), rel_thr)
                
            # Regularize: don't let it fall too low below global threshold
            min_allowed_thr = global_bg + cfg.adaptive_min_thr_ratio * cfg.thresh_rel * global_diff
            thresholds.append(max(rel_thr, min_allowed_thr))
            
    return np.array(thresholds)

def _peaks(sm, thr, d):
    # thr can be a single float (global threshold) or an array of shape (Z,)
    if isinstance(thr, np.ndarray):
        # Broadcast thresholds along Y and X
        thr_3d = thr[:, None, None]
        size = 2*int(d)+1
        mx = maximum_filter(sm, size=size, mode="nearest")
        return np.argwhere((sm >= mx) & (sm > thr_3d)).astype(np.int32)
    else:
        if _SK:
            return peak_local_max(sm, min_distance=int(d), threshold_abs=thr, exclude_border=False).astype(np.int32)
        size = 2*int(d)+1; mx = maximum_filter(sm, size=size, mode="nearest")
        return np.argwhere((sm >= mx) & (sm > thr)).astype(np.int32)

def _refine(vol, zyx, cfg):
    Z, Y, X = vol.shape; z, y, x = (int(round(v)) for v in zyx)
    z0,z1 = max(0,z-cfg.refine_rz), min(Z,z+cfg.refine_rz+1)
    y0,y1 = max(0,y-cfg.refine_ryx), min(Y,y+cfg.refine_ryx+1)
    x0,x1 = max(0,x-cfg.refine_ryx), min(X,x+cfg.refine_ryx+1)
    crop = vol[z0:z1, y0:y1, x0:x1].astype(np.float32); bg = float(crop.min())
    w = np.clip(crop-bg, 0, None); s = float(w.sum())
    if s <= 0: return np.array([z,y,x], float), 0.0
    zz,yy,xx = np.mgrid[z0:z1, y0:y1, x0:x1]
    return np.array([(zz*w).sum(),(yy*w).sum(),(xx*w).sum()])/s, float(crop.max()-bg)

def _physical_nms(coords, scores, radius_um, scale):
    if len(coords) <= 1: return coords, scores
    pts = coords*scale[None,:]; order = np.argsort(-scores)
    tree = cKDTree(pts); killed = np.zeros(len(coords), bool); keep = []
    for i in order:
        if killed[i]: continue
        keep.append(int(i)); killed[tree.query_ball_point(pts[i], r=radius_um)] = True
    keep = np.array(keep); return coords[keep], scores[keep]

def detect(vol, cfg):
    f = cfg.xy_ds
    pooled = _block_mean_xy(vol, f) if f > 1 else vol.astype(np.float32)
    sm = gaussian_filter(pooled, cfg.smooth_sigma) if cfg.smooth_sigma > 0 else pooled
    
    if cfg.adaptive_threshold_z:
        thr = _robust_thresholds_adaptive(sm, cfg)
    else:
        thr = _robust_threshold_global(sm, cfg)
        
    pk = _peaks(sm, thr, cfg.min_peak_dist)
    if len(pk) == 0: return np.zeros((0,3)), np.zeros(0)
    full = pk.astype(float)
    full[:,1] = full[:,1]*f + (f-1)/2; full[:,2] = full[:,2]*f + (f-1)/2
    Z = vol.shape[0]; coords, scores = [], []
    for p in full:
        if p[0] < cfg.border_z or p[0] > Z-1-cfg.border_z: continue
        c, s = _refine(vol, p, cfg); coords.append(c); scores.append(s)
    if not coords: return np.zeros((0,3)), np.zeros(0)
    coords = np.array(coords); scores = np.array(scores)
    coords, scores = _physical_nms(coords, scores, cfg.nms_radius_um, cfg.scale)
    if cfg.max_nodes_per_frame and len(coords) > cfg.max_nodes_per_frame:
        k = np.argsort(-scores)[:cfg.max_nodes_per_frame]; coords, scores = coords[k], scores[k]
    return coords, scores


# ------------------------------------------------------------------
# Linking (Hungarian, µm-gated, motion-aware)
# ------------------------------------------------------------------
def _link(prev_xyz, curr_xyz, cfg, prev_vel=None):
    if len(prev_xyz)==0 or len(curr_xyz)==0: return []
    P = prev_xyz*cfg.scale[None,:]; C = curr_xyz*cfg.scale[None,:]
    
    # Calculate predicted positions using motion vectors
    has_motion = cfg.use_motion and prev_vel is not None
    pred = P + (prev_vel if has_motion else 0.0)
    
    # D is the motion-corrected distance
    D = np.sqrt(((pred[:,None,:]-C[None,:,:])**2).sum(2))
    # Draw is the raw Euclidean distance
    Draw = np.sqrt(((P[:,None,:]-C[None,:,:])**2).sum(2))
    
    # Gating: we allow a link if:
    # 1. Without motion: Draw <= max_link_dist_um
    # 2. With motion: Draw <= max_link_dist_um + relaxed_link_gate_um AND D <= max_link_dist_um
    if has_motion:
        allowed = (Draw <= cfg.max_link_dist_um + cfg.relaxed_link_gate_um) & (D <= cfg.max_link_dist_um)
    else:
        allowed = (Draw <= cfg.max_link_dist_um)
        
    BIG = 1e6
    cost = np.where(allowed, D, BIG)
    
    if len(prev_xyz)*len(curr_xyz) > 4_000_000:
        # Fallback to KDTree for large graphs
        tree = cKDTree(C); cand = []
        r_search = cfg.max_link_dist_um + (cfg.relaxed_link_gate_um if has_motion else 0.0)
        for i,p in enumerate(P):
            for j in tree.query_ball_point(p, r=r_search):
                dist_raw = Draw[i, j]
                dist_pred = D[i, j]
                is_ok = (dist_raw <= cfg.max_link_dist_um + cfg.relaxed_link_gate_um) & (dist_pred <= cfg.max_link_dist_um) if has_motion else (dist_raw <= cfg.max_link_dist_um)
                if is_ok:
                    cand.append((float(dist_pred), i, int(j)))
        cand.sort(); up,uc,out = set(),set(),[]
        for d,i,j in cand:
            if i in up or j in uc: continue
            up.add(i); uc.add(j); out.append((i,j))
        return out
        
    ri, ci = linear_sum_assignment(cost)
    return [(int(r),int(c)) for r,c in zip(ri,ci) if cost[r,c] < BIG]


# ------------------------------------------------------------------
# High-Precision Division Detection (Post-processing Pass)
# ------------------------------------------------------------------
def apply_division_detection(nodes_df, edges_df, cfg, T_max):
    """
    Identifies cell divisions using a strict geometric and lineage filter:
    1. Distance: Parent-to-daughter and sister-sister distances <= parameters.
    2. Symmetry: The parent must lie roughly in the middle of both daughters (obtuse angle).
    3. Persistence: Both daughter tracks must survive for at least K frames to suppress transient noise.
    """
    if len(nodes_df) == 0:
        return edges_df

    # Map node_id to its properties
    id_to_coords = {row.node_id: np.array([row.z, row.y, row.x]) for row in nodes_df.itertuples()}
    id_to_t = {row.node_id: row.t for row in nodes_df.itertuples()}
    dataset = nodes_df.iloc[0]["dataset"]
    
    # Group nodes by t
    nodes_by_t = defaultdict(list)
    for row in nodes_df.itertuples():
        nodes_by_t[row.t].append(row.node_id)
        
    # Build adjacency lists
    out_edges = defaultdict(list)
    in_edges = defaultdict(list)
    for row in edges_df.itertuples():
        out_edges[row.source_id].append(row.target_id)
        in_edges[row.target_id].append(row.source_id)
        
    # Helper to check track length (persistence) starting from a node
    def get_track_length(node_id):
        length = 1
        curr = node_id
        while out_edges[curr]:
            curr = out_edges[curr][0]
            length += 1
            if length >= 10:  # Cap search depth
                break
        return length

    new_edges = []
    
    # Loop through time points
    for t in sorted(nodes_by_t.keys()):
        if t >= T_max - 1:
            continue
        
        # Parent candidates: nodes at t
        parents = nodes_by_t[t]
        # Daughter candidates: nodes at t+1
        daughters = nodes_by_t[t+1]
        if not parents or not daughters:
            continue
            
        parent_coords = np.array([id_to_coords[p] for p in parents]) * cfg.scale
        daughter_coords = np.array([id_to_coords[d] for d in daughters]) * cfg.scale
        
        tree_d = cKDTree(daughter_coords)
        
        for i_p, p in enumerate(parents):
            # A dividing cell has at most 1 outgoing edge currently (since linear matched)
            p_out = out_edges[p]
            if len(p_out) >= 2:
                continue
                
            p_coord = parent_coords[i_p]
            
            # Query daughter candidates near parent
            idx_d = tree_d.query_ball_point(p_coord, r=cfg.div_parent_dist_um)
            if len(idx_d) < 2:
                continue
                
            # Filter daughters to those close to the parent and having correct tracking state
            candidates = []
            for idx in idx_d:
                d_id = daughters[idx]
                d_coord = daughter_coords[idx]
                
                is_already_linked = (d_id in p_out)
                is_track_start = (len(in_edges[d_id]) == 0)
                
                if is_already_linked or is_track_start:
                    candidates.append((d_id, d_coord))
                    
            if len(candidates) < 2:
                continue
                
            # Look at all pairs of candidates (d1, d2)
            best_pair = None
            best_score = 1e6
            
            for i_d1 in range(len(candidates)):
                d1_id, d1_coord = candidates[i_d1]
                for i_d2 in range(i_d1 + 1, len(candidates)):
                    d2_id, d2_coord = candidates[i_d2]
                    
                    if d1_id == d2_id:
                        continue
                        
                    # If parent already has a link, one of them MUST be that link
                    if len(p_out) == 1:
                        if d1_id not in p_out and d2_id not in p_out:
                            continue
                            
                    # Sister-sister distance check
                    sis_dist = np.linalg.norm(d1_coord - d2_coord)
                    if sis_dist > cfg.div_sister_dist_um:
                        continue
                        
                    # Symmetry check (angle)
                    v1 = d1_coord - p_coord
                    v2 = d2_coord - p_coord
                    norm1 = np.linalg.norm(v1)
                    norm2 = np.linalg.norm(v2)
                    if norm1 < 1e-5 or norm2 < 1e-5:
                        continue
                    cos_theta = np.dot(v1, v2) / (norm1 * norm2)
                    
                    if cos_theta > cfg.div_min_angle_cos:
                        continue
                        
                    # Persistence check (bypass near movie end)
                    len1 = get_track_length(d1_id)
                    len2 = get_track_length(d2_id)
                    is_near_end = (t >= T_max - 1 - cfg.div_persistence_frames)
                    
                    if not is_near_end:
                        if len1 < cfg.div_persistence_frames + 1 or len2 < cfg.div_persistence_frames + 1:
                            continue
                            
                    score = norm1 + norm2 + sis_dist + 5.0 * (cos_theta + 1.0)
                    if score < best_score:
                        best_score = score
                        best_pair = (d1_id, d2_id)
                        
            if best_pair is not None:
                d1_id, d2_id = best_pair
                if d1_id not in p_out:
                    new_edges.append((p, d1_id))
                    out_edges[p].append(d1_id)
                    in_edges[d1_id].append(p)
                if d2_id not in p_out:
                    new_edges.append((p, d2_id))
                    out_edges[p].append(d2_id)
                    in_edges[d2_id].append(p)
                    
    # Create new edge rows
    new_edge_rows = []
    for src, tgt in new_edges:
        new_edge_rows.append({
            "dataset": dataset,
            "row_type": "edge",
            "node_id": -1,
            "t": -1,
            "z": -1,
            "y": -1,
            "x": -1,
            "source_id": src,
            "target_id": tgt
        })
        
    if new_edge_rows:
        new_edges_df = pd.DataFrame(new_edge_rows)
        edges_df = pd.concat([edges_df, new_edges_df], ignore_index=True)
        
    return edges_df


# ------------------------------------------------------------------
# Track a whole movie → node/edge rows
# ------------------------------------------------------------------
COLS = ["dataset","row_type","node_id","t","z","y","x","source_id","target_id"]

def track_movie(load_vol, T, dataset, cfg, t_max=0, verbose=False):
    node_rows, edge_rows, node_score = [], [], {}
    prev_ids, prev_xyz, prev_vel = [], np.zeros((0,3)), None
    nid, counts_list = 1, []
    if t_max: T = min(T, t_max)
    
    for t in range(T):
        vol = load_vol(t); coords, scores = detect(vol, cfg); del vol; gc.collect()
        ids = list(range(nid, nid+len(coords))); nid += len(coords)
        for i,c,s in zip(ids, coords, scores):
            node_rows.append((dataset,"node",i,t,float(c[0]),float(c[1]),float(c[2]),-1,-1)); node_score[i]=float(s)
            
        if t>0 and len(prev_ids):
            # Frame-to-frame tracking
            links = _link(prev_xyz, coords, cfg, prev_vel)
            
            # Calculate motion vectors from linear links
            vel = np.zeros((len(prev_xyz),3))
            for p,c in links:
                edge_rows.append((dataset,"edge",-1,-1,-1,-1,-1,prev_ids[p],ids[c]))
                vel[p] = (coords[c]-prev_xyz[p])*cfg.scale
                
            nv = np.zeros((len(coords),3))
            for p,c in links: nv[c] = vel[p]
            prev_vel = nv
        else:
            prev_vel = None
            
        prev_ids, prev_xyz = ids, coords; counts_list.append(len(coords))
        if verbose and ((t+1)%20==0 or t==T-1): print(f"  [{dataset}] t={t+1}/{T} cells={len(coords)}")
        
    nodes = pd.DataFrame(node_rows, columns=COLS); edges = pd.DataFrame(edge_rows, columns=COLS)
    
    # Division detection (post-processing pass)
    if cfg.detect_divisions:
        edges = apply_division_detection(nodes, edges, cfg, T)
        
    # Prune isolated nodes
    if cfg.prune_isolated and len(edges):
        used = set(edges.source_id) | set(edges.target_id)
        if cfg.keep_strong_isolated_q > 0 and node_score:
            fl = np.quantile(list(node_score.values()), cfg.keep_strong_isolated_q)
            used |= {i for i,s in node_score.items() if s >= fl}
        nodes = nodes[nodes.node_id.isin(used)].reset_index(drop=True)
        
    # Calculate statistics
    ndiv = 0
    if len(edges) > 0:
        div_counts = edges.groupby("source_id").size()
        ndiv = int((div_counts >= 2).sum())
        
    return nodes, edges, dict(dataset=dataset, n_nodes=len(nodes), n_edges=len(edges),
                              cells_per_frame=float(np.mean(counts_list)) if counts_list else 0, n_div=ndiv, T=T)


# ------------------------------------------------------------------
# Local validation (grouped by embryo)
# ------------------------------------------------------------------
def _split(df):
    n = df[df.row_type=="node"][["node_id","t","z","y","x"]].copy()
    e = df[df.row_type=="edge"][["source_id","target_id"]].astype(int).copy()
    return n, e

def match_nodes(pn, gn, r=7.0, scale=SCALE_ZYX):
    p2g, BIG = {}, 1e6
    for t in sorted(set(pn.t) & set(gn.t)):
        p = pn[pn.t==t].reset_index(drop=True); g = gn[gn.t==t].reset_index(drop=True)
        if len(p)==0 or len(g)==0: continue
        P = p[["z","y","x"]].values*scale; G = g[["z","y","x"]].values*scale
        D = np.sqrt(((P[:,None]-G[None])**2).sum(2)); cost = np.where(D<=r, D, BIG)
        ri, ci = linear_sum_assignment(cost)
        for a,b in zip(ri,ci):
            if cost[a,b] < BIG: p2g[int(p.loc[a,"node_id"])] = int(g.loc[b,"node_id"])
    return p2g

def _divset(e):
    if len(e)==0: return set()
    o = e.groupby("source_id").size(); return set(o[o>=2].index)

def proxy_score(pred_df, gn, ge, r=7.0, w=(0.5,0.4,0.1)):
    pn, pe = _split(pred_df); p2g = match_nodes(pn, gn, r)
    tp = len(p2g); fp = len(pn)-tp; fn = len(gn)-tp
    dp = tp/max(tp+fp,1); dr = tp/max(tp+fn,1); df1 = 2*dp*dr/max(dp+dr,1e-9)
    gset = set(map(tuple, ge[["source_id","target_id"]].astype(int).values))
    pm = {(p2g[s],p2g[t]) for s,t in pe.values if s in p2g and t in p2g}
    etp = len(pm & gset); ep = etp/max(len(pm),1); er = etp/max(len(gset),1)
    ef1 = 2*ep*er/max(ep+er,1e-9)
    gd = _divset(ge); pd_ = {p2g[s] for s in _divset(pe) if s in p2g}
    dtp = len(pd_ & gd); dpp = dtp/max(len(pd_),1); dpr = dtp/max(len(gd),1)
    divf1 = 2*dpp*dpr/max(dpp+dpr,1e-9) if (gd or pd_) else 1.0
    score = w[0]*df1 + w[1]*ef1 + w[2]*divf1
    return round(score,4), dict(det_recall=round(dr,3), det_precision=round(dp,3), det_f1=round(df1,3),
                                link_recall=round(er,3), link_precision=round(ep,3), link_f1=round(ef1,3),
                                div_f1=round(divf1,3), pred_nodes=len(pn), gt_nodes=len(gn),
                                node_tp=tp, node_fp=fp, node_fn=fn, edge_tp=etp, pred_edges=len(pe), gt_edges=len(gset))

def traccuracy_eval(pred_df, gn, ge, r=7.0, scale=SCALE_ZYX):
    # pyrefly: ignore [untyped-import]
    import networkx as nx
    from traccuracy import TrackingGraph, run_metrics
    from traccuracy.matchers import PointMatcher
    from traccuracy.metrics import BasicMetrics, TrackOverlapMetrics, DivisionMetrics, CHOTAMetric
    def tg(n,e):
        g = nx.DiGraph()
        for r_ in n.itertuples(index=False): g.add_node(int(r_.node_id), t=int(r_.t), z=float(r_.z), y=float(r_.y), x=float(r_.x))
        for s,t in e[["source_id","target_id"]].astype(int).values:
            if g.has_node(s) and g.has_node(t): g.add_edge(int(s),int(t))
        # pyrefly: ignore [bad-argument-type]
        return TrackingGraph(g, frame_key="t", location_keys=("z","y","x"))
    pn, pe = _split(pred_df)
    res,_ = run_metrics(tg(gn,ge), tg(pn,pe), PointMatcher(threshold=r, scale_factor=tuple(scale)),
                        [BasicMetrics(), TrackOverlapMetrics(), DivisionMetrics(), CHOTAMetric()])
    flat={}
    def walk(o,p=""):
        if isinstance(o,dict):
            for k,v in o.items(): walk(v,f"{p}{k}.")
        elif isinstance(o,(list,tuple)):
            for v in o: walk(v,p)
        else: flat[p.rstrip(".")]=o
    walk(res); return flat

def avail_T(zp):
    "Frames actually present on disk (full on Kaggle; possibly partial locally)."
    meta = read_array_meta(zp); T = meta["shape"][0]
    present = [t for t in range(T) if (Path(zp)/"0"/"c"/str(t)/"0"/"0"/"0").exists()]
    return (max(present)+1 if present else 0), meta

def safe_display(df):
    try:
        from IPython.display import display
        display(df)
    except Exception:
        print(df)


# ------------------------------------------------------------------
# Local Validation Run
# ------------------------------------------------------------------
val = None
try:
    import geff
    def pick(emb):
        for g in sorted(TRAIN_DIR.glob(f"{emb}_*.geff")):
            ds = g.name.replace(".geff","")
            for base in (TEST_DIR, TRAIN_DIR):
                zp = base/f"{ds}.zarr"
                if (zp/"0"/"zarr.json").exists():
                    T, _ = avail_T(zp)
                    if T > 1: return ds, zp, T
        return None
    val_targets = [p for p in (pick("6bba"), pick("44b6")) if p]
    rows = []
    for ds, zp, T in val_targets:
        meta = read_array_meta(zp)
        nodes, edges, st = track_movie(lambda t: load_volume(zp,t,meta), T, ds, CFG, verbose=True)
        gn, ge = read_geff(TRAIN_DIR/f"{ds}.geff")
        gn = gn[gn.t < T]; ge = ge[ge.source_id.isin(gn.node_id) & ge.target_id.isin(gn.node_id)]
        sub = pd.concat([nodes,edges], ignore_index=True)
        sc, br = proxy_score(sub, gn, ge)
        chota = nf1 = ef1 = np.nan
        try:
            fl = traccuracy_eval(sub, gn, ge)
            chota = round(float(fl.get("results.CHOTA", np.nan)),3)
            nf1 = round(float(fl.get("results.Node F1", np.nan)),3); ef1 = round(float(fl.get("results.Edge F1", np.nan)),3)
        except Exception as ex:
            print("  traccuracy panel skipped for", ds, "->", str(ex)[:60])
        rows.append(dict(dataset=ds, embryo=ds[:4], frames=T,
                         node_recall=br["det_recall"], link_recall=br["link_recall"], link_f1=br["link_f1"],
                         CHOTA=chota, NodeF1=nf1, EdgeF1=ef1, pred_nodes=br["pred_nodes"], gt_nodes=br["gt_nodes"], divisions=st["n_div"]))
        print(f"  {ds}: node_recall={br['det_recall']:.3f}  link_recall={br['link_recall']:.3f}  divisions={st['n_div']} CHOTA={chota}")
    val = pd.DataFrame(rows); safe_display(val)
except Exception as _e:
    print(f"Local validation skipped ({type(_e).__name__}: {str(_e)[:90]}).")


# ------------------------------------------------------------------
# Generate submission.csv for all test movies
# ------------------------------------------------------------------
def run_submission(cfg=CFG):
    parts, stats = [], []
    for zp in sorted(TEST_DIR.glob("*.zarr")):
        ds = zp.name.replace(".zarr","")
        if not (zp/"0"/"zarr.json").exists():
            print("  (skip, no metadata)", ds); continue
        T, meta = avail_T(zp)
        if T == 0:
            print("  (skip, no frames present)", ds); continue
        t0 = time.time()
        local_cfg = cfg_for_dataset(cfg, ds)
        nodes, edges, st = track_movie(lambda t: load_volume(zp,t,meta), T, ds, local_cfg)
        st["strategy"] = STRATEGY
        st["thresh_rel"] = local_cfg.thresh_rel
        st["nms_um"] = local_cfg.nms_radius_um
        st["link_um"] = local_cfg.max_link_dist_um
        st["sec"] = round(time.time()-t0,1); stats.append(st); parts += [nodes, edges]
        print(f"  {ds}: T={T} nodes={st['n_nodes']} edges={st['n_edges']} "
              f"cells/frame={st['cells_per_frame']:.1f} div={st['n_div']} ({st['sec']}s)")
    sub = pd.concat(parts, ignore_index=True); sub.index.name = "id"
    return sub, pd.DataFrame(stats)

if __name__ == "__main__":
    submission, run_stats = run_submission(CFG)
    submission.to_csv(OUT)
    print("\nwrote", OUT, "rows:", len(submission))
    safe_display(run_stats)
    
    # Schema check
    exp = ["dataset","row_type","node_id","t","z","y","x","source_id","target_id"]
    assert list(submission.columns) == exp, submission.columns
    nodes = submission[submission.row_type=="node"]; edges = submission[submission.row_type=="edge"]
    assert (nodes[["source_id","target_id"]]==-1).all().all()
    assert (edges[["node_id","t","z","y","x"]]==-1).all().all()
    
    # Check dangling edges
    ok = True
    for ds, g in submission.groupby("dataset"):
        ids = set(g[g.row_type=="node"].node_id); e = g[g.row_type=="edge"]
        if not (set(e.source_id) | set(e.target_id)).issubset(ids):
            ok = False
            print("DANGLING EDGE in", ds)
    print("schema OK:", ok, "| node rows:", len(nodes), "| edge rows:", len(edges), "| datasets:", submission.dataset.nunique())
    safe_display(submission.head(6))
    safe_display(submission.tail(4))
