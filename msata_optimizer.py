"""Experimental geometry-only NIRSpec MSATA reference candidate optimizer.

Not the APT selection algorithm, a calibrated shutter transform, or a flight
acquisition simulator. Science pointings, shutters and allocations are read-only.
"""
from __future__ import annotations

import csv
import itertools
import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, QhullError, cKDTree

import msaplanner as m


@dataclass(frozen=True)
class Settings:
    maximum: int = 8
    dropouts: int = 2
    sigma_mas: float = 20.
    guard: int = 1
    edge_margin: float = .5
    magnitude_margin: float = .2
    strict_operability: bool = True
    check_neighbors: bool = True

    def __post_init__(self):
        if not 5 <= self.maximum <= 20:
            raise ValueError("Maximum reference objects must be 5–20")
        if not 0 <= self.dropouts <= 3:
            raise ValueError("Dropouts must be 0–3")
        if not 0 <= self.guard <= 10:
            raise ValueError("Failed-shutter guard must be 0–10 cells")
        if not math.isfinite(self.sigma_mas) or self.sigma_mas <= 0:
            raise ValueError("Centroid scatter must be positive and finite")
        if not math.isfinite(self.edge_margin) or self.edge_margin < 0:
            raise ValueError("Edge margin must be nonnegative and finite")
        if not math.isfinite(self.magnitude_margin) or self.magnitude_margin < 0:
            raise ValueError("Magnitude margin must be nonnegative and finite")


@dataclass(frozen=True)
class Candidate:
    id: str
    ra: float
    dec: float
    sky: tuple[float, float]       # east/north arcsec about selected pointing
    mask: tuple[float, float]      # approximate MSA display arcsec
    shutter: tuple[int, int, int] | None
    mag: float
    eligible: bool
    reasons: tuple[str, ...]
    warnings: tuple[str, ...]
    reference: bool
    overridden: bool = False  # explicit, geometry-only screening override


@dataclass(frozen=True)
class Metrics:
    count: int
    quadrants: int
    rms_radius: float
    roll_arcsec: float
    max_error_mas: float
    worst_by_dropout: tuple[float, ...]
    worst_lost: tuple[str, ...]
    worst_roll_arcsec: float
    worst_quadrants: int

    @property
    def score(self):
        return self.worst_by_dropout[-1]


@dataclass
class Result:
    bin_name: str
    candidates: list[Candidate]
    selected: tuple[Candidate, ...]
    baseline: tuple[Candidate, ...]
    optimized: Metrics | None
    brightness: Metrics | None
    method: str
    settings: Settings
    obs_number: str
    config: str
    point_index: int
    point: tuple[float, float]
    pa: float
    science_sky: np.ndarray
    science_mask: np.ndarray
    geometry_note: str
    map_note: str
    pool_note: str

    @property
    def eligible(self):
        return sum(c.eligible for c in self.candidates)


def shutter_at(x, y, margin=0.):
    """Invert the NOMINAL display grid, not an optical-model projection."""
    if not np.isfinite([x, y]).all():
        return None, "invalid coordinates"
    q = (1 if x >= 0 else 3) + (y < 0)
    cx, cy = m.mask_xy(q, 183, 86)
    edge = min(m.WIDTH/2-abs(x-cx), m.HEIGHT/2-abs(y-cy))
    if edge <= 0:
        return None, "outside nominal quadrant / mounting gap"
    d = int(np.floor(183+(cx-x)/m.PITCH_D+.5))
    s = int(np.floor(86+(cy-y)/m.PITCH_S+.5))
    if not (1 <= d <= 365 and 1 <= s <= 171):
        return None, "outside nominal shutter grid"
    return (int(q), d, s), ("near quadrant edge" if edge < margin else "")


def _valid_mag(value):
    v = m.finite(value)
    # Missing-value conventions (0, 99 etc.) must not masquerade as a source.
    return v if 0 < v < 90 else float("nan")


def _context(o, c, point_index):
    if not np.isfinite(o.pa):
        raise ValueError("Observation has no finite aperture PA")
    if not 1 <= point_index <= len(c.points):
        raise ValueError("Choose a saved pointing index (1-based)")
    point = c.points[point_index-1]
    if point_index == 1:
        g = m.geometry_for(o, c)
        note = g.report()
        def project(ra, dec):
            return g.sky_to_mask(ra, dec)
    else:
        note = "Additional saved pointing: nominal projection only; no exposure-level fit."
        def project(ra, dec):
            return np.stack(m.offset(ra, dec, point), axis=-1) @ m.sky_rotation(o.pa)
    # Optimize the whole observation's assigned sky footprint, not just the
    # selected mask. No association of these sources with TA shutters is made.
    keys = sorted(o.target_union() & o.cat.rows.keys())
    coords = np.array([[m.finite(o.cat.rows[k].get("RA")),
                        m.finite(o.cat.rows[k].get("DEC"))] for k in keys]).reshape(-1,2)
    coords = coords[np.isfinite(coords).all(axis=1)]
    if not len(coords):
        raise ValueError("No finite assigned science positions; cannot evaluate science-target error")
    science = np.stack(m.offset(*coords.T, point), axis=-1)
    return point, project, science, project(*coords.T), note


def screen(o, c, bin_name, settings, operability, point_index=1,
           candidate_ids=None, exclude_ids=(), context=None):
    """Only vetted Reference=true (or an explicit user-approved ID list).
    The photometric/neighbor/shutter screen is a planning approximation.
    """
    point, project, _, _, _ = context or _context(o,c,point_index)
    band, lo, hi = m.BINS[bin_name]
    key = o.cat.mag_key(band)
    if candidate_ids is None:
        pool = {k for k,r in o.cat.rows.items() if o.cat.ref(r)}
    else:
        pool = set(map(str,candidate_ids))
    excluded = set(map(str,exclude_ids))
    if (pool|excluded) - o.cat.rows.keys():
        raise ValueError("Unknown catalog IDs: "+", ".join(sorted((pool|excluded)-o.cat.rows.keys())))
    pool -= excluded
    if not pool:
        raise ValueError("No approved reference candidates; flag vetted sources or supply approved IDs")
    ids = np.array(list(o.cat.rows))
    rows = [o.cat.rows[k] for k in ids]
    ra = np.array([m.finite(r.get("RA")) for r in rows])
    dec = np.array([m.finite(r.get("DEC")) for r in rows])
    good = np.isfinite(ra)&np.isfinite(dec)&(abs(dec)<=90)&(ra>=0)&(ra<360)
    sky = np.full((len(ids),2),np.nan)
    mask = sky.copy()
    sky[good] = np.stack(m.offset(ra[good],dec[good],point),axis=-1)
    mask[good] = project(ra[good],dec[good])
    mags = np.array([_valid_mag(r.get(key)) for r in rows])
    valid_indices = np.flatnonzero(good)
    # Use a catalog-only isolation check in the rotated sky axes. The
    # 3.6" box is a conservative guide; morphology/flux in the TA image
    # must be inspected separately. Unknown neighbor brightness is flagged.
    xy = sky @ m.sky_rotation(o.pa)
    tree = cKDTree(xy[good]) if np.any(good) else None
    inferred = m.inferred_open(c)
    candidates = []
    for i, sid in enumerate(ids):
        if sid not in pool:
            continue
        reasons, warnings = [], []
        mag = mags[i]
        if not np.isfinite(mag):
            reasons.append("missing valid TA-band magnitude")
        elif not lo+settings.magnitude_margin <= mag <= hi-settings.magnitude_margin:
            reasons.append("outside magnitude range with margin")
        sh, edge = shutter_at(*mask[i], settings.edge_margin)
        if edge:
            reasons.append(edge)
        if sh:
            q,d,s = sh
            k = settings.guard
            d0,d1=max(1,d-k),min(365,d+k)
            s0,s1=max(1,s-k),min(171,s+k)
            risk = []
            if operability is None:
                warnings.append("no operability reference")
            else:
                a = operability.reason[q-1,s0-1:s1,d0-1:d1]
                if np.any(a==1):risk.append("failed closed/unavailable within guard")
                if np.any(a==2):risk.append("failed-open shutter within guard")
            if any((q,dd,ss) in inferred for dd in range(d0,d1+1)
                   for ss in range(s0,s1+1)):
                risk.append("APTX-only failed-open candidate within guard")
            (reasons if settings.strict_operability else warnings).extend(risk)
        if settings.check_neighbors and good[i] and tree is not None:
            for j in valid_indices[tree.query_ball_point(xy[i],np.sqrt(2)*1.8)]:
                if j == i:
                    continue
                dr = np.abs(xy[j]-xy[i])
                if np.hypot(*dr) < .3:
                    reasons.append("catalog companion within 0.3 arcsec")
                elif np.max(dr) <= 1.8:
                    if np.isfinite(mags[j]) and np.isfinite(mag) and mags[j]<=mag:
                        reasons.append("brighter/equal catalog neighbor in TA box")
                    elif not np.isfinite(mags[j]):
                        warnings.append("catalog neighbor with unknown TA magnitude")
        candidates.append(Candidate(str(sid),float(ra[i]),float(dec[i]),
                           tuple(sky[i]),tuple(mask[i]),sh,float(mag),not reasons,
                           tuple(dict.fromkeys(reasons)),tuple(dict.fromkeys(warnings)),
                           o.cat.ref(rows[i])))
    return candidates


def allow_screened(candidates, ids):
    """Re-admit reviewed failures for geometry trials, preserving all reasons.
    Missing magnitudes and invalid/off-grid positions remain in the pool but
    cannot participate in geometry or be presented as a viable TA selection.
    """
    ids=set(map(str,ids))
    known={c.id for c in candidates}
    if ids-known:
        raise ValueError("Override IDs not in approved pool: "+", ".join(sorted(ids-known)))
    return [replace(c,eligible=True,overridden=True) if c.id in ids and not c.eligible
            and c.shutter is not None and np.isfinite(c.mag) and np.isfinite(c.sky).all()
            else c for c in candidates]


def _hull(xy):
    xy=np.unique(np.asarray(xy,float),axis=0)
    if len(xy) < 3:
        return xy
    try:
        return xy[ConvexHull(xy).vertices]
    except QhullError:
        # Collinear targets: all are cheap enough, and endpoints are included.
        return xy


def _survivors(n, loss):
    """Enumerate all exactly-k removals, including the no-loss case."""
    if not loss:
        return np.arange(n)[None,:], [()]
    lost=list(itertools.combinations(range(n),loss))
    survive=np.ones((len(lost),n),dtype=bool)
    survive[np.arange(len(lost))[:,None],np.asarray(lost)]=False
    return np.nonzero(survive)[1].reshape(len(lost),n-loss),lost


def _evaluate(xy, science_hull, sigma, survivors):
    # Equal independent per-coordinate errors, translations at reference
    # centroid + small-angle rotation estimated from the spatial baseline.
    # For a science target r, E[|error|^2] = 2 sigma^2/n + sigma^2 |r-rbar|^2/S.
    p=xy[survivors]
    n=p.shape[1]
    center=p.mean(axis=1)
    scatter=np.sum((p-center[:,None,:])**2,axis=(1,2))
    # max distance across all assigned science positions (convex hull vertices)
    radius2=np.max(np.sum((science_hull[None,:,:]-center[:,None,:])**2,axis=2),axis=1)
    with np.errstate(divide="ignore",invalid="ignore"):
        error=sigma*np.sqrt(2/n+radius2/scatter)
        roll=(sigma/1000)*206264.80624709636/np.sqrt(scatter)
    error=np.where(scatter>1e-10,error,np.inf)
    roll=np.where(scatter>1e-10,roll,np.inf)
    return error,roll,scatter


def metrics(selected, science_sky, settings):
    """Exact worst case over every subset losing 0..k objects."""
    if len(selected)<2:
        raise ValueError("At least two distinct positions are needed for a rotation estimate")
    xy=np.asarray([c.sky for c in selected])
    q=np.array([c.shutter[0] for c in selected])
    hull=_hull(science_sky)
    errors=[]; roll_max=0.; q_min=len(set(q)); worst=(); rms=0.; roll0=0.
    for k in range(min(settings.dropouts,len(selected)-2)+1):
        surv,lost=_survivors(len(selected),k)
        error,roll,scatter=_evaluate(xy,hull,settings.sigma_mas,surv)
        i=int(np.argmax(error))
        if not k:
            rms=float(np.sqrt(scatter[0]/len(selected)));roll0=float(roll[0])
        if not errors or error[i]>=max(errors):
            worst=tuple(selected[j].id for j in lost[i])
        errors.append(float(error[i]))
        roll_max=max(roll_max,float(roll.max()))
        q_min=min(q_min,min(len(np.unique(q[s])) for s in surv))
    return Metrics(len(selected),len(set(q)),rms,roll0,errors[0],tuple(errors),
                   worst,roll_max,q_min)


def choose_subset(candidates, science_sky, settings):
    """Exact search for small combinations, deterministic multistart/swap
    search for larger ones. No guarantee of global optimality in the latter.
    """
    pool=sorted((c for c in candidates if c.eligible),key=lambda c:(c.mag,c.id))
    n=min(len(pool),settings.maximum)
    if n<5:
        return (),(),None,None,"Fewer than five screened candidates"
    xy=np.asarray([c.sky for c in pool])
    q=np.asarray([c.shutter[0] for c in pool])
    hull=_hull(science_sky)
    cache={}
    survivors={}
    def score(indices, loss):
        indices=tuple(sorted(indices))
        k=min(loss,len(indices)-2)
        if len(indices)<2:return (np.inf,0)
        key=(indices,k)
        if key not in cache:
            sk=(len(indices),k)
            if sk not in survivors:survivors[sk]=_survivors(*sk)[0]
            errs,_,_=_evaluate(xy[list(indices)],hull,settings.sigma_mas,survivors[sk])
            cache[key]=(float(errs.max()),-len(set(q[list(indices)])))
        return cache[key]
    brightness=tuple(range(n))
    combinations=math.comb(len(pool),n)
    k=min(settings.dropouts,n-2)
    # Bound the total scenario evaluations before using exhaustive search.
    if combinations*math.comb(n,k)<=150_000 and combinations<=15_000:
        best=min(itertools.combinations(range(len(pool)),n),key=lambda s:score(s,k))
        method="exhaustive subset search"
    else:
        # Farthest-from-science-centroid seeds + greedy nominal/one-loss
        # construction, then exact worst-k single-swap refinement.
        # Keep runtime bounded by pre-ranking swaps using a one-loss proxy.
        centroid=np.mean(hull,axis=0)
        seeds=list(np.argsort(-np.sum((xy-centroid)**2,axis=1),kind="stable")[:3])
        starts=[brightness]
        for seed in seeds:
            chosen=[int(seed)]
            while len(chosen)<n:
                i=min((j for j in range(len(pool)) if j not in chosen),
                      key=lambda j:score(chosen+[j],min(k,1)))
                chosen.append(i)
            starts.append(tuple(sorted(chosen)))
        best=min(starts,key=lambda s:score(s,k))
        for _ in range(6):
            outside=set(range(len(pool)))-set(best)
            swaps=[tuple(sorted((set(best)-{i})|{j})) for i in best for j in sorted(outside)]
            if not swaps:break
            # Prioritize geometric/one-loss proposals; the accepted swap
            # must improve the exact requested worst-dropout objective.
            shortlisted=sorted(swaps,key=lambda s:score(s,min(k,1)))[:48]
            trial=min(shortlisted,key=lambda s:score(s,k))
            if score(trial,k)>=score(best,k):break
            best=trial
        method="bounded deterministic greedy + exchange (not globally guaranteed)"
    selected=tuple(pool[i] for i in best)
    baseline=tuple(pool[i] for i in brightness)
    opt=metrics(selected,science_sky,settings)
    if not np.isfinite(opt.score):
        return (),baseline,None,metrics(baseline,science_sky,settings),"Degenerate geometry after requested dropouts"
    return selected,baseline,opt,metrics(baseline,science_sky,settings),method


def optimize(o,c,operability,bin_name="all",settings=None,point_index=1,
             candidate_ids=None,exclude_ids=(),overrides=None):
    settings=settings or Settings()
    context=_context(o,c,point_index)
    point,_,science,science_mask,note=context
    bins=list(m.BINS) if bin_name=="all" else [bin_name]
    if any(b not in m.BINS for b in bins):
        raise ValueError("Unknown TA filter/readout bin")
    results=[]
    for b in bins:
        candidates=screen(o,c,b,settings,operability,point_index,candidate_ids,exclude_ids,context)
        if overrides and b in overrides:
            candidates=allow_screened(candidates,overrides[b])
        selected,baseline,opt,bright,method=choose_subset(candidates,science,settings)
        results.append(Result(b,candidates,selected,baseline,opt,bright,method,settings,
            o.number,c.name,point_index,point,o.pa,science,science_mask,note,
            operability.source if operability is not None else "No operability reference",
            "explicit approved ID pool" if candidate_ids is not None else "Catalog Reference=true pool"))
    # Comparison assumes equal centroid scatter in every filter; geometry-only
    # ranking is not a photometric S/N or acquisition overhead calculation.
    return sorted(results,key=lambda r:(r.optimized is None,
        r.optimized.score if r.optimized else np.inf,-r.eligible,r.bin_name))


def summary(r):
    lines=[f"Obs {r.obs_number} / {r.config}, saved pointing {r.point_index}: {r.point[0]:.8f}, {r.point[1]:.8f}; PA {r.pa:.4f}°",
           f"{r.bin_name}: {r.eligible}/{len(r.candidates)} screened candidates ({r.pool_note}).",
           f"{r.geometry_note}. Operability: {r.map_note}.",
           f"Screen: {r.settings.guard}-cell guard; edge margin {r.settings.edge_margin:g} arcsec; "
           f"magnitude margin {r.settings.magnitude_margin:g}; "
           f"operability {'strict' if r.settings.strict_operability else 'warn-only'}.",
           "Not an APT bin; confirm actual first pointing of each visit, astrometry, isolation and operability in APT."]
    manual=[c.id for c in r.candidates if c.overridden]
    if manual:lines.append("Manual screen overrides (geometry only, NOT TA validated): "+", ".join(manual)+". Original rejection reasons retained in diagnostics.")
    if r.optimized:
        lines += [f"Selected IDs: {', '.join(c.id for c in r.selected)}",
                  f"Brightness baseline IDs: {', '.join(c.id for c in r.baseline)}",
                  f"Selected: {r.optimized.count} references, {r.optimized.quadrants} quadrants, RMS baseline {r.optimized.rms_radius:.1f} arcsec.",
                  f"Nominal roll uncertainty: {r.optimized.roll_arcsec:.1f} arcsec of angle; worst: {r.optimized.worst_roll_arcsec:.1f} arcsec.",
                  f"Max modeled 2D RMS science-position error (mas), equal {r.settings.sigma_mas:g} mas per-coordinate centroid scatter:"]
        lines += [f"  Lose {k}: brightness {b:.1f} → optimized {a:.1f}"
                  for k,(a,b) in enumerate(zip(r.optimized.worst_by_dropout,r.brightness.worst_by_dropout))]
        lines += [f"Worst lost IDs: {', '.join(r.optimized.worst_lost) or 'none'}; minimum surviving quadrants {r.optimized.worst_quadrants}.",
                  f"Search: {r.method}."]
    else:lines.append(r.method+". No recommended subset.")
    if r.settings.maximum>8:
        lines.append("More than eight references: confirm MAXIMUM REFERENCE STARS with the PC and check overheads.")
    if r.optimized and r.optimized.count-r.settings.dropouts<5:
        lines.append("The dropout scenario may leave fewer than five references; geometric solvability does not imply operational success.")
    lines.append("Errors are idealized geometric RMS values, not flight TA accuracy or failure probabilities. Systematics/morphology/proper motion are not modeled.")
    return "\n".join(lines)


def candidate_csv(path,r):
    selected={c.id for c in r.selected};baseline={c.id for c in r.baseline}
    with Path(path).open("x",newline="",encoding="utf-8") as f:
        w=csv.writer(f)
        w.writerow(["ID","RA","Dec","TA_bin","TA_ABmag","MSA_x_arcsec","MSA_y_arcsec",
                    "Q_approx","d_approx","s_approx","previous_reference","screen_pass",
                    "geometry_eligible","optimized","brightness_baseline","manual_override","exclusion_reasons","warnings"])
        for c in r.candidates:
            w.writerow([c.id,c.ra,c.dec,r.bin_name,c.mag,*c.mask,*(c.shutter or ("","","")),
                        c.reference,not c.reasons,c.eligible,c.id in selected,c.id in baseline,c.overridden,
                        "; ".join(c.reasons),"; ".join(c.warnings)])


def bin_csv(path,results):
    with Path(path).open("x",newline="",encoding="utf-8") as f:
        w=csv.writer(f)
        w.writerow(["TA_bin","screened","pool","selected","quadrants","baseline_RMS_arcsec",
                    "nominal_error_mas","worst_error_mas","brightness_worst_error_mas",
                    "max_lost","method"])
        for r in results:
            a,b=r.optimized,r.brightness
            w.writerow([r.bin_name,r.eligible,len(r.candidates),a.count if a else 0,
                        a.quadrants if a else "",a.rms_radius if a else "",
                        a.max_error_mas if a else "",a.score if a else "",b.score if b else "",
                        len(a.worst_by_dropout)-1 if a else "",r.method])


def pool_updates(cat, ids, replace=False):
    """Compute flag-only updates for a vetted pool, independent of screen pass.
    Default is additive; replacement is an explicit operation.
    """
    if "Reference" not in cat.header:
        raise ValueError("Catalog lacks the Reference column")
    ids=set(map(str,ids))
    if not ids:raise ValueError("No reference IDs to save")
    if ids-cat.rows.keys():
        raise ValueError("Unknown reference ID(s): "+", ".join(sorted(ids-cat.rows.keys())))
    return {k:k in ids for k,r in cat.rows.items()
            if (replace or k in ids) and cat.ref(r)!=(k in ids)}


def save_reference_aptx(project,cat,dest,ids,replace=False):
    """Stage and export atomically; restore prior in-memory edits on failure.
    Save a new copy even if every requested flag is already set.
    """
    if not any(cat is c for c in project.catalogs.values()):
        raise ValueError("Catalog is not part of this project")
    updates=pool_updates(cat,ids,replace)
    old={k:cat.rows[k]["Reference"] for k in updates}
    dirty=set(cat.changed)
    try:
        for k,value in updates.items():
            cat.rows[k]["Reference"]="true" if value else "false"
            cat.changed.add(k)
        out=project.export_aptx(dest,allow_unchanged=True)
    except Exception:
        for k,value in old.items():cat.rows[k]["Reference"]=value
        cat.changed.clear();cat.changed.update(dirty)
        raise
    return out,len(updates)


def reference_updates(cat,result):
    if not result.optimized:
        raise ValueError("No viable optimized subset to export")
    if "Reference" not in cat.header:
        raise ValueError("Catalog lacks the Reference column")
    chosen={c.id for c in result.selected}
    if not chosen<=cat.rows.keys():
        raise ValueError("Selected IDs do not belong to this catalog")
    return {k:k in chosen for k,r in cat.rows.items() if cat.ref(r)!=(k in chosen)}


def export_catalog(path,cat,result):
    """Write a full catalog copy with only changed Reference flags, no mutation."""
    updates=reference_updates(cat,result)
    # Include any existing staged edits, but never modify the source catalog.
    lines=cat.csv_text().splitlines()
    for k,value in updates.items():
        row=dict(cat.rows[k]);row["Reference"]="true" if value else "false"
        import io
        b=io.StringIO();csv.writer(b,lineterminator="").writerow([row[h] for h in cat.header])
        lines[cat.index[k]]=b.getvalue()
    with Path(path).open("x",encoding="utf-8",newline="") as f:f.write("\n".join(lines)+"\n")


def stage_reference_flags(cat,result):
    """Explicit user action only. No weights, magnitudes, or science edits."""
    updates=reference_updates(cat,result)
    for k,value in updates.items():
        cat.rows[k]["Reference"]="true" if value else "false"
        cat.changed.add(k)
    return len(updates)


def plot(fig,r):
    fig.clear()
    ax,err=fig.subplots(1,2,gridspec_kw={"width_ratios":[1.25,1]})
    for q in m.QUADRANT_ORDER:
        poly=m.mask_polygon(q)
        ax.fill(*poly.T,facecolor="#eff3f7",edgecolor="#7990a6",lw=1)
        ax.text(poly[0,0]+3,poly[2,1]-5,f"Q{q}",color="#48647d",fontsize=9)
    ax.scatter(*r.science_mask.T,s=5,c="#a2abb5",alpha=.36,label="Assigned science footprint")
    selected={c.id for c in r.selected};baseline={c.id for c in r.baseline}
    def dots(candidates,**kwargs):
        if candidates:ax.scatter(*np.asarray([c.mask for c in candidates]).T,**kwargs)
    dots([c for c in r.candidates if not c.eligible and c.shutter],marker="x",c="#c56a6a",s=18,label="Screened out")
    dots([c for c in r.candidates if c.eligible and not c.overridden and c.id not in selected|baseline],
         marker="o",c="#8999aa",s=19,label="Other eligible")
    dots([c for c in r.baseline if c.id not in selected],marker="o",facecolor="none",edgecolor="#df9c33",s=60,lw=1.4,label="Brightness only")
    dots([c for c in r.candidates if c.overridden and c.id not in selected],
         marker="^",c="#a56bc3",edgecolor="white",s=45,lw=.6,zorder=4,label="Manual override")
    dots([c for c in r.selected if not c.overridden],marker="o",c="#008578",edgecolor="white",s=61,lw=.6,zorder=5,label="Optimized")
    dots([c for c in r.selected if c.overridden],marker="^",c="#a56bc3",edgecolor="#008578",s=75,lw=1.4,zorder=6,label="Optimized (override)")
    for c in r.selected:
        ax.annotate(c.id,c.mask,xytext=(4,4),textcoords="offset points",fontsize=6.5,color="#195d59",clip_on=True)
    ax.set(xlim=(-123,123),ylim=(-120,120),aspect="equal",
           xlabel="MSA dispersion [nominal arcsec]",ylabel="MSA spatial [nominal arcsec]",
           title=f"Obs {r.obs_number} · {r.config} · pointing {r.point_index}")
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.12),ncol=2,fontsize=7,frameon=False)
    if r.optimized:
        ticks=np.arange(len(r.optimized.worst_by_dropout))
        for a,label,color in ((r.brightness,"Brightness baseline","#df9c33"),(r.optimized,"Optimized","#008578")):
            vals=np.array(a.worst_by_dropout)
            err.plot(ticks,np.where(np.isfinite(vals),vals,np.nan),"o-",label=label,color=color,lw=2)
            for j,v in enumerate(vals):
                if not np.isfinite(v):err.annotate("∞",(j,.97),xycoords=("data","axes fraction"),color=color)
        err.set(xticks=ticks,xlabel="References lost (worst subset)",ylabel="Max 2D RMS science error [mas]",
                title="Geometric dropout sensitivity")
        err.grid(alpha=.22);err.legend(loc="best",fontsize=8,frameon=False)
    else:
        err.axis("off");err.text(.5,.5,r.method,ha="center",va="center",wrap=True,transform=err.transAxes)
    fig.suptitle(r.bin_name+" · MSATA candidate optimization (experimental)",fontsize=12)
    fig.text(.025,.025,"Approximate shutter projection; equal centroid scatter; not APT flight validation. "
             "Brightness baseline is a screened proxy.",fontsize=7,color="#526171")
    fig.subplots_adjust(left=.09,right=.96,bottom=.25,top=.86,wspace=.35)
    return ax


def save_results(directory,results):
    """Create a fresh output directory to avoid overwriting existing diagnostics."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    out=Path(directory);out.mkdir(parents=True,exist_ok=False)
    bin_csv(out/"bins.csv",results)
    for i,r in enumerate(results):
        name=f"{i+1:02d}_{r.bin_name.replace(' / ','_')}"
        candidate_csv(out/f"{name}_candidates.csv",r)
        (out/f"{name}_summary.txt").write_text(summary(r)+"\n",encoding="utf-8")
        fig=Figure(figsize=(11,5.8));FigureCanvasAgg(fig);plot(fig,r)
        fig.savefig(out/f"{name}.png",dpi=150,facecolor="white")
    return out


def build_tab(parent, root, current, operability, project, after_stage, open_finder=None, save_pool=None):
    """Tk notebook pane. The optimizer itself is backend-independent."""
    import tkinter as tk
    from tkinter import ttk, messagebox
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

    state={"results":[],"context":None,"changing":False,"view_context":None,"overrides":{}, "ax":None,"clicked":None}
    binvar=tk.StringVar(value="all")
    pointvar=tk.StringVar(value="1")
    maxvar=tk.StringVar(value="8")
    dropvar=tk.StringVar(value="2")
    sigvar=tk.StringVar(value="20")
    guardvar=tk.StringVar(value="1")
    edgevar=tk.StringVar(value=".5")
    magvar=tk.StringVar(value=".2")
    strictvar=tk.BooleanVar(value=True)
    neighbors=tk.BooleanVar(value=True)
    poolvar=tk.StringVar()
    status=tk.StringVar(value="Select the visit's first science pointing and optimize.")
    def action(fn):
        try:fn()
        except Exception as exc:messagebox.showerror("MSATA optimizer",str(exc),parent=root)
    bar=ttk.Frame(parent,padding=5);bar.pack(fill="x")
    ttk.Label(bar,text="TA bin").pack(side="left")
    ttk.Combobox(bar,textvariable=binvar,values=["all",*m.BINS],state="readonly",width=23).pack(side="left",padx=4)
    ttk.Label(bar,text="Pointing").pack(side="left",padx=(7,2))
    pointbox=ttk.Combobox(bar,textvariable=pointvar,state="readonly",width=4);pointbox.pack(side="left")
    def spin(row,label,var,lo,hi,w=4,inc=1):
        ttk.Label(row,text=label).pack(side="left",padx=(8,2))
        ttk.Spinbox(row,textvariable=var,from_=lo,to=hi,increment=inc,width=w).pack(side="left")
    spin(bar,"Max refs",maxvar,5,20)
    spin(bar,"Dropouts",dropvar,0,3)
    spin(bar,"σ (mas)",sigvar,1,100,5)
    bar2=ttk.Frame(parent,padding=(5,0,5,3));bar2.pack(fill="x")
    spin(bar2,"Guard cells",guardvar,0,10)
    spin(bar2,"Edge (arcsec)",edgevar,0,5,5,.1)
    spin(bar2,"Mag margin",magvar,0,1,5,.1)
    ttk.Checkbutton(bar2,text="Reject operability risks",variable=strictvar).pack(side="left",padx=4)
    ttk.Checkbutton(bar2,text="Check neighbors",variable=neighbors).pack(side="left",padx=4)
    bar3=ttk.Frame(parent,padding=(5,0,5,3));bar3.pack(fill="x")
    ttk.Label(bar3,text="Approved IDs (optional override; blank = Reference=true)").pack(side="left")
    ttk.Entry(bar3,textvariable=poolvar,width=30).pack(side="left",padx=5,fill="x",expand=True)
    ttk.Button(bar3,text="Optimize",command=lambda:action(run)).pack(side="left")
    buttons=ttk.Frame(parent,padding=(5,0,5,3));buttons.pack(fill="x")
    ttk.Button(buttons,text="Export diagnostics…",command=lambda:action(export_diagnostics)).pack(side="left",padx=2)
    ttk.Button(buttons,text="Export catalog CSV…",command=lambda:action(export_csv)).pack(side="left",padx=2)
    ttk.Button(buttons,text="Stage reference flags…",command=lambda:action(stage)).pack(side="left",padx=2)
    controls=ttk.Frame(parent,padding=(5,0,5,3));controls.pack(fill="x")
    ttk.Button(controls,text="Review / include screened-out…",command=lambda:action(review_screen)).pack(side="left",padx=2)
    if save_pool is not None:
        ttk.Button(controls,text="Save references APTX…",command=lambda:action(save_direct)).pack(side="left",padx=2)
    if open_finder is not None:
        ttk.Button(buttons,text="Find candidates…",command=open_finder).pack(side="left",padx=2)
    ttk.Label(parent,textvariable=status,wraplength=1000,padding=(5,0)).pack(fill="x")
    # Compact multi-bin comparison; select a row to see that bin's full plot.
    cols=("bin","pass","refs","q","nominal","worst","baseline")
    tableframe=ttk.Frame(parent);tableframe.pack(fill="x",padx=5,pady=3)
    table=ttk.Treeview(tableframe,columns=cols,show="headings",height=4,selectmode="browse")
    scroll=ttk.Scrollbar(tableframe,orient="vertical",command=table.yview)
    table.configure(yscrollcommand=scroll.set)
    scroll.pack(side="right",fill="y")
    for col,label,width in zip(cols,("TA bin","Eligible","Selected","Quads","Nom. mas","Worst mas","Bright mas"),(210,65,65,50,80,80,80)):
        table.heading(col,text=label);table.column(col,width=width,minwidth=40,anchor="w" if col=="bin" else "center")
    table.pack(fill="x",expand=True,side="left")
    info=tk.Text(parent,height=6,wrap="word",font=("",9),state="disabled")
    info.pack(side="bottom",fill="x",padx=5,pady=4)
    fig=Figure(figsize=(9,4.2));canvas=FigureCanvasTkAgg(fig,master=parent)
    nav=NavigationToolbar2Tk(canvas,parent,pack_toolbar=False);nav.update();nav.pack(side="bottom",fill="x")
    canvas.get_tk_widget().pack(fill="both",expand=True)
    def detail(text):
        info.configure(state="normal");info.delete("1.0","end");info.insert("1.0",text);info.configure(state="disabled")
    def placeholder():
        state["ax"]=None;state["clicked"]=None
        fig.clear();ax=fig.add_subplot();ax.axis("off")
        ax.text(.5,.5,"Optimize vetted reference candidates at a saved pointing.\n"
                "The science mask will not be changed.",ha="center",va="center",wrap=True,transform=ax.transAxes)
        canvas.draw_idle()
    def invalidate(*_):
        if state["changing"]:return
        if _:state["overrides"].clear()  # changed inputs require a fresh manual review
        state["results"]=[];state["context"]=None
        table.delete(*table.get_children())
        detail("Choose a TA bin or test all bins. Confirm the actual visit-first pointing in APT.")
        status.set("Inputs changed. Run Optimize before exporting or staging.")
        placeholder()
    def refresh():
        # Parent calls this on its redraw: stale results are never exportable.
        o,c=current()
        state["changing"]=True
        pointbox["values"]=list(map(str,range(1,len(c.points)+1)))
        context=(o.number,c.name)
        if state["view_context"]!=context:
            poolvar.set("");pointvar.set("1");state["overrides"].clear()
        elif pointvar.get() not in pointbox["values"]:pointvar.set("1")
        state["view_context"]=context
        state["changing"]=False
        invalidate()
    def chosen():
        o,c=current()
        if not state["results"] or state["context"]!=(o.number,c.name):
            raise ValueError("Run Optimize for the current configuration first")
        sel=table.selection()
        i=int(sel[0]) if sel else 0
        return state["results"][i]
    def display(*_):
        if not state["results"]:return
        r=chosen()
        detail(summary(r))
        state["ax"]=plot(fig,r);state["clicked"]=None;canvas.draw_idle()
    def run(prefer_bin=None):
        import re
        o,c=current()
        settings=Settings(int(maxvar.get()),int(dropvar.get()),float(sigvar.get()),int(guardvar.get()),
                          float(edgevar.get()),float(magvar.get()),strictvar.get(),neighbors.get())
        ids=[s for s in re.split(r"[\s,]+",poolvar.get().strip()) if s] or None
        pool=set(ids) if ids is not None else {k for k,row in o.cat.rows.items() if o.cat.ref(row)}
        state["overrides"]={b:set(v)&pool for b,v in state["overrides"].items()}
        invalidate()
        status.set("Evaluating screened candidates and dropout scenarios…");root.update_idletasks()
        try:
            rs=optimize(o,c,operability(),binvar.get(),settings,int(pointvar.get()),ids,overrides=state["overrides"])
        except Exception:
            status.set("Optimization failed. Check inputs and try again.");raise
        state["results"]=rs;state["context"]=(o.number,c.name)
        for i,r in enumerate(rs):
            a,b=r.optimized,r.brightness
            table.insert("","end",iid=str(i),values=(r.bin_name,r.eligible,
                a.count if a else 0,a.quadrants if a else "—",
                f"{a.max_error_mas:.1f}" if a else "—",f"{a.score:.1f}" if a else "—",
                f"{b.score:.1f}" if b else "—"))
        ix=str(next((i for i,r in enumerate(rs) if r.bin_name==prefer_bin),0))
        table.selection_set(ix);table.focus(ix);table.see(ix);display()
        status.set("Select a bin to inspect the proposed subset. Geometry-only ranking; confirm all objects and visit pointing in APT.")
    def click_candidate(event):
        if nav.mode or event.inaxes is not state["ax"] or event.xdata is None:return
        r=chosen()
        visible=[c for c in r.candidates if c.shutter]
        if not visible:return
        # Pick in display pixels, consistent at any zoom.
        pixels=event.inaxes.transData.transform([c.mask for c in visible])
        ds=np.linalg.norm(pixels-[event.x,event.y],axis=1);i=int(np.argmin(ds))
        if ds[i]>12:return
        x=visible[i];state["clicked"]=x.id
        detail(f"ID {x.id} · {r.bin_name} · Q{x.shutter[0]} · mag {x.mag:.2f}\n"
               f"{'Manual override' if x.overridden else 'Eligible' if x.eligible else 'Screened out'}: "
               + ("; ".join(x.reasons) or "no rejection reasons")
               + "\nWarnings: "+("; ".join(x.warnings) or "none")
               +"\nUse Review / include screened-out to change geometry eligibility, or Save references APTX to retain the full pool.")
    def review_screen():
        r=chosen()
        failures=[x for x in r.candidates if x.reasons]
        if not failures:
            messagebox.showinfo("Screen review","No rejected candidates in this bin.",parent=root);return
        win=tk.Toplevel(root);win.title(f"Review screening · {r.bin_name}");win.geometry("850x440")
        win.transient(root)
        ttk.Label(win,text="Select rows to allow them in the geometry optimizer despite the listed reasons. "
            "This does not make them valid TA objects in APT. Missing magnitudes or off-grid positions cannot be overridden for geometry.",
            wraplength=810,padding=8).pack(fill="x")
        frame=ttk.Frame(win,padding=5);frame.pack(fill="both",expand=True)
        cols=("id","q","mag","state","why")
        tree=ttk.Treeview(frame,columns=cols,show="headings",selectmode="extended")
        for col,title,width in zip(cols,("ID","Q","Mag","Geometry","Screen failure"),(90,35,60,110,510)):
            tree.heading(col,text=title);tree.column(col,width=width,minwidth=30,anchor="w")
        sy=ttk.Scrollbar(frame,orient="vertical",command=tree.yview);tree.configure(yscrollcommand=sy.set)
        sy.pack(side="right",fill="y");tree.pack(side="left",fill="both",expand=True)
        eligible_override={x.id for x in failures if x.shutter and np.isfinite(x.mag) and np.isfinite(x.sky).all()}
        for x in failures:
            tree.insert("","end",iid=x.id,values=(x.id,x.shutter[0] if x.shutter else "—",
                f"{x.mag:.2f}" if np.isfinite(x.mag) else "—",
                "Allowed manually" if x.overridden else "Screened out" if x.id in eligible_override else "Not overrideable",
                "; ".join(x.reasons)))
        if state["clicked"] in tree.get_children():tree.selection_set(state["clicked"]);tree.see(state["clicked"])
        def change(allow):
            chosen_ids=set(tree.selection())
            if not chosen_ids:return
            if allow:
                if chosen_ids-eligible_override:
                    messagebox.showerror("Cannot override", "Some selected rows lack valid magnitudes or projected shutters. Save the approved pool to keep their Reference flags instead.",parent=win);return
                if not messagebox.askyesno("Manual geometry override",
                    f"Allow {len(chosen_ids)} screened object(s) in this TA bin? They will be considered by the optimizer, "
                    "not necessarily selected. Original rejection reasons remain visible. APT can still reject them.",parent=win):return
            overrides=state["overrides"].setdefault(r.bin_name,set())
            if allow:overrides.update(chosen_ids)
            else:overrides.difference_update(chosen_ids)
            win.destroy();run(r.bin_name)
        footer=ttk.Frame(win,padding=8);footer.pack(fill="x")
        ttk.Button(footer,text="Select all reviewable failures",command=lambda:tree.selection_set(*[x.id for x in failures if x.id in eligible_override])).pack(side="left",padx=3)
        ttk.Button(footer,text="Allow selected in optimizer",command=lambda:action(lambda:change(True))).pack(side="left",padx=3)
        ttk.Button(footer,text="Restore screen for selected",command=lambda:action(lambda:change(False))).pack(side="left",padx=3)
        ttk.Button(footer,text="Close",command=win.destroy).pack(side="right")
        win.grab_set()
    def save_direct():
        r=chosen();o,_=current()
        if save_pool is None:return
        win=tk.Toplevel(root);win.title("Choose Reference flags");win.transient(root)
        var=tk.StringVar(value="pool")
        ttk.Label(win,text="Choose which IDs to mark Reference=true. "
            "The approved pool includes the red crosses; this does not bypass APT's acquisition selection.",
            padding=10,wraplength=580).pack(fill="x")
        ttk.Radiobutton(win,text=f"Approved pool ({len(r.candidates)} IDs), retain existing flags",variable=var,value="pool").pack(anchor="w",padx=10,pady=4)
        ttk.Radiobutton(win,text=f"Only approved pool ({len(r.candidates)} IDs), clear other flags",variable=var,value="pool_replace").pack(anchor="w",padx=10,pady=4)
        for mode,label in (("selected",f"Optimized subset ({len(r.selected)} IDs), retain existing flags"),
                           ("replace",f"Only optimized subset ({len(r.selected)} IDs), clear other flags")):
            ttk.Radiobutton(win,text=label,variable=var,value=mode,
                state="normal" if r.selected else "disabled").pack(anchor="w",padx=10,pady=4)
        def proceed():
            mode=var.get();is_pool=mode in ("pool","pool_replace");obj=[x.id for x in (r.candidates if is_pool else r.selected)]
            win.destroy()
            save_pool(o.cat,obj,mode in ("replace","pool_replace"),"approved reference pool (including screened-out IDs)" if is_pool else "optimized subset")
        ttk.Button(win,text="Choose destination and save…",command=lambda:action(proceed)).pack(pady=10)
        win.grab_set()
    def export_diagnostics():
        chosen()
        base=m.file_dialog("askdirectory",parent=root,title="Choose parent directory for a new MSATA results folder")
        if not base:return
        from datetime import datetime
        out=Path(base)/("msata_diagnostics_"+datetime.now().strftime("%Y%m%d_%H%M%S"))
        save_results(out,state["results"]);status.set(f"Saved results: {out}")
    def export_csv():
        r=chosen();o,_=current()
        if not r.optimized:raise ValueError("No viable subset in selected bin")
        if not messagebox.askyesno("Export reference flags","Write a NEW full catalog CSV with only the optimized reference IDs marked true? "
            "This pool is for the selected pointing; it may not suit other visits or observations.",parent=root):return
        p=m.file_dialog("asksaveasfilename",parent=root,defaultextension=".csv",
             initialfile=f"obs{o.number}_{r.config}_msata_catalog.csv",filetypes=[("CSV","*.csv")])
        if p:export_catalog(p,o.cat,r);status.set(f"Exported reference-only catalog copy: {p}")
    def stage():
        o,c=current();r=chosen();changes=reference_updates(o.cat,r)
        shared=[x.number for x in project.obs.values() if x.cat is o.cat]
        if not messagebox.askyesno("Stage reference flags only",
            f"Change {len(changes)} Reference flags in the parent catalog? "
            f"Catalog used by observations {', '.join(shared)}. "
            "Every visit using it may be affected; this result is for just the selected pointing. "
            "Science positions, weights, magnitudes and saved masks remain unchanged. "
            "Save a NEW APTX separately and revalidate in APT; no TA metadata is regenerated.",parent=root):return
        n=stage_reference_flags(o.cat,r)
        after_stage(n)
    table.bind("<<TreeviewSelect>>",display)
    canvas.mpl_connect("button_press_event",lambda event:action(lambda:click_candidate(event)))
    for var in (binvar,pointvar,maxvar,dropvar,sigvar,guardvar,edgevar,magvar,strictvar,neighbors,poolvar):
        var.trace_add("write",invalidate)
    def load_pool(ids,point,bin_name,screen):
        # Match the finder screening settings so approval is not silently
        # evaluated at a different pointing or with different risk criteria.
        state["changing"]=True
        state["overrides"].clear()
        try:
            poolvar.set(", ".join(ids));pointvar.set(str(point));binvar.set(bin_name)
            guardvar.set(str(screen.guard));edgevar.set(str(screen.edge_margin))
            magvar.set(str(screen.magnitude_margin));strictvar.set(screen.strict_operability)
            neighbors.set(screen.check_neighbors)
        finally:state["changing"]=False
        run()
    placeholder()
    return refresh,load_pool
