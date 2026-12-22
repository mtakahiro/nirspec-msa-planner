"""Human-reviewed MSATA candidate discovery in an existing APT catalog.

A photometric/geometry shortlist, not source detection or flight certification.
All screening reuses the optimizer's planning approximation. Review/approval
is local until the user explicitly stages optimized reference flags.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import msaplanner as m
import msata_optimizer as a


@dataclass(frozen=True)
class FinderSettings:
    fwhm_max: float = .20
    fwhm_unit: str = "arcsec"
    pixel_scale: float = .03
    include_unknown: bool = True
    fwhm_column: str = "FWHM"

    def __post_init__(self):
        if not math.isfinite(self.fwhm_max) or self.fwhm_max <= 0:
            raise ValueError("Maximum FWHM must be positive and finite")
        if self.fwhm_unit not in ("arcsec", "pixels"):
            raise ValueError("FWHM unit must be arcsec or pixels")
        if self.fwhm_unit=="pixels" and (not math.isfinite(self.pixel_scale) or self.pixel_scale<=0):
            raise ValueError("FWHM pixel scale must be positive arcsec/pixel")


@dataclass(frozen=True)
class Entry:
    id: str
    ra: float
    dec: float
    mask: tuple[float,float]
    shutter: tuple[int,int,int] | None
    reference: bool
    science: bool
    fwhm: float
    stellarity: float
    morphology: str
    bins: tuple[str,...]
    screening: dict[str,a.Candidate]
    reviewable: bool
    size_reason: str

    @property
    def quadrant(self):
        return self.shutter[0] if self.shutter else None


@dataclass
class Discovery:
    obs_number: str
    config: str
    pointing_index: int
    point: tuple[float,float]
    pa: float
    entries: list[Entry]
    settings: FinderSettings
    screening_settings: a.Settings
    bin_name: str
    geometry_note: str
    map_note: str
    geometry: object

    @property
    def by_id(self):
        return {x.id:x for x in self.entries}


def measured_fwhm(row,settings):
    """Zero, nonfinite and common sentinel sizes are missing, NOT pointlike."""
    v=m.finite(row.get(settings.fwhm_column))
    if not np.isfinite(v) or v<=0 or any(np.isclose(v,z,rtol=0,atol=1e-6) for z in (99,99.9,999,9999)):
        return float("nan")
    if settings.fwhm_unit=="pixels":
        v*=settings.pixel_scale
    return float(v)


def discover(o,c,operability,bin_name="all",point_index=1,
             settings=None,screening_settings=None):
    settings=settings or FinderSettings()
    screening_settings=screening_settings or a.Settings()
    context=a._context(o,c,point_index)
    point,project,_,_,note=context
    requested=list(m.BINS) if bin_name=="all" else [bin_name]
    if any(b not in m.BINS for b in requested):
        raise ValueError("Unknown TA bin")
    # Missing TA filters cannot yield candidates; don't manufacture magnitudes.
    bins=[b for b in requested if o.cat.mag_key(m.BINS[b][0])]
    if not bins:
        raise ValueError("No NIRSpec TA magnitude column for the selected bin")
    ids=list(o.cat.rows)
    if not ids:raise ValueError("Catalog is empty")
    per_bin={b:{x.id:x for x in a.screen(o,c,b,screening_settings,operability,
                point_index,candidate_ids=ids,context=context)} for b in bins}
    science=o.target_union()
    entries=[]
    for sid in ids:
        row=o.cat.rows[sid]
        checked={b:per_bin[b][sid] for b in bins}
        first=checked[bins[0]]
        fwhm=measured_fwhm(row,settings)
        morphology=("unknown" if not np.isfinite(fwhm)
                    else "compact" if fwhm<=settings.fwhm_max else "extended")
        valid_bins=tuple(b for b,x in checked.items() if x.eligible)
        size_reason=(
            "FWHM missing/zero; inspect imaging" if morphology=="unknown" else
            f"FWHM {fwhm:.3f} arcsec exceeds {settings.fwhm_max:g}" if morphology=="extended" else "")
        reviewable=bool(valid_bins) and (morphology=="compact" or
                    (morphology=="unknown" and settings.include_unknown))
        entries.append(Entry(sid,first.ra,first.dec,first.mask,first.shutter,
                       first.reference,sid in science,fwhm,m.finite(row.get("Stellarity")),
                       morphology,valid_bins,checked,reviewable,size_reason))
    # Rank candidates first in quadrants with few usable EXISTING references.
    coverage={q:sum(x.reference and bool(x.bins) and x.quadrant==q
                    for x in entries) for q in range(1,5)}
    def rank(x):
        # Use magnitude margin / relative position as screening only; never
        # turn an unknown FWHM into a morphology measurement or an approval.
        return (not x.reviewable, x.reference,
                coverage.get(x.quadrant,10**6),x.morphology!="compact",
                -len(x.bins),x.id)
    entries.sort(key=rank)
    g=m.geometry_for(o,c) if point_index==1 else None
    return Discovery(o.number,c.name,point_index,point,o.pa,entries,settings,
          screening_settings,bin_name,note,
          operability.source if operability is not None else "No operability map",g)


def initial_approved(result):
    """Preserve the existing user-vetted pool, including currently screened out refs."""
    return {x.id for x in result.entries if x.reference}


def approval_pool(result,approved):
    """An explicit override for one pointing; never modifies the APT catalog."""
    approved=set(map(str,approved))
    by_id=result.by_id
    if approved-by_id.keys():
        raise ValueError("Unknown approved ID(s)")
    # Existing flags are user-vetted; new objects must pass the current
    # shortlist (unknown size may be explicitly approved after inspection).
    invalid=[k for k in approved if not by_id[k].reference and not by_id[k].reviewable]
    if invalid:
        raise ValueError("New object(s) fail the current shortlist: "+", ".join(sorted(invalid)))
    if not approved:
        raise ValueError("No approved reference IDs; inspect and approve candidates first")
    if not any(by_id[k].bins for k in approved):
        raise ValueError("No approved object passes a TA bin in the current screen")
    return sorted(approved)


def quadrant_counts(result,approved=()):
    approved=set(approved)
    out={}
    for q in range(1,5):
        rows=[x for x in result.entries if x.quadrant==q]
        out[q]={"catalog":len(rows),
                "existing_eligible":sum(x.reference and bool(x.bins) for x in rows),
                "new_compact":sum(not x.reference and x.reviewable and x.morphology=="compact" for x in rows),
                "new_unknown":sum(not x.reference and x.reviewable and x.morphology=="unknown" for x in rows),
                "approved_eligible":sum(x.id in approved and bool(x.bins) for x in rows)}
    return out


def describe(x,approved=()):
    fwhm=f"{x.fwhm:.4f} arcsec" if np.isfinite(x.fwhm) else "unknown"
    lines=[f"ID {x.id} | RA={x.ra:.8f}, Dec={x.dec:.8f}",
           f"Quadrant/shutter (approx.): {x.shutter or 'outside'}; FWHM: {fwhm}; "
           f"stellarity: {x.stellarity:g}",
           f"Existing reference: {x.reference}; assigned science: {x.science}; "
           f"approved in this finder: {x.id in approved}",
           f"Morphology: {x.morphology}. {x.size_reason}"]
    for b,v in x.screening.items():
        lines.append(f"{b}: mag {v.mag:g}; "+("passes approximate screen" if v.eligible
                else "; ".join(v.reasons))+(("; warnings: "+"; ".join(v.warnings)) if v.warnings else ""))
    lines.append("Check image morphology, centroid, isolation and astrometry before approval; APT is authoritative.")
    return "\n".join(lines)


def export_review(path,result,approved):
    """Export all catalog entries and decisions, including rejected/missing data."""
    approved=set(approved)
    with Path(path).open("x",newline="",encoding="utf-8") as f:
        w=csv.writer(f)
        w.writerow(["ID","RA","Dec","Q_approx","d_approx","s_approx","MSA_x","MSA_y",
                    "FWHM_arcsec","Stellarity","size_status","existing_reference","science",
                    "reviewable","approved","eligible_TA_bins","size_reason",
                    "bin_magnitudes","bin_exclusions","bin_warnings"])
        for x in result.entries:
            w.writerow([x.id,x.ra,x.dec,*(x.shutter or ("","","")),*x.mask,
                x.fwhm,x.stellarity,x.morphology,x.reference,x.science,x.reviewable,
                x.id in approved,"; ".join(x.bins),x.size_reason,
                " | ".join(f"{b}: {v.mag:g}" for b,v in x.screening.items()),
                " | ".join(f"{b}: {'; '.join(v.reasons)}" for b,v in x.screening.items() if v.reasons),
                " | ".join(f"{b}: {'; '.join(v.warnings)}" for b,v in x.screening.items() if v.warnings)])


class FITSImage:
    """Optional WCS FITS mosaic reader: read only the required image sections."""
    def __init__(self,path):
        self.path=Path(path).expanduser()
        if not self.path.is_file():raise ValueError(f"FITS file not found: {self.path}")
        try:
            from astropy.io import fits
            from astropy.wcs import WCS
            from astropy.wcs.utils import proj_plane_pixel_scales
        except ImportError as exc:
            raise ValueError("FITS inspection requires astropy: python -m pip install '.[imaging]'") from exc
        with fits.open(self.path,memmap=False,lazy_load_hdus=True) as hdus:
            indices=list(range(len(hdus)))
            indices.sort(key=lambda i:hdus[i].name.upper() not in ("SCI","SCIENCE"))
            for i in indices:
                h=hdus[i].header
                if h.get("NAXIS")!=2 or not h.get("NAXIS1") or not h.get("NAXIS2"):continue
                try:w=WCS(h,fobj=hdus)
                except Exception:continue
                if not w.has_celestial:continue
                self.wcs=w.celestial
                self.index=i;self.shape=(int(h["NAXIS2"]),int(h["NAXIS1"]))
                self.scale=np.asarray(proj_plane_pixel_scales(self.wcs),float)*3600.
                if np.isfinite(self.scale).all() and (self.scale>0).all():break
            else:raise ValueError("No 2D celestial-WCS image HDU found in FITS")
        # Reopened on demand; no private image bytes are stored in the project.
    def _section(self,y0,y1,x0,x1,stride=1):
        from astropy.io import fits
        with fits.open(self.path,memmap=False,lazy_load_hdus=True) as hdus:
            return np.asarray(hdus[self.index].section[y0:y1:stride,x0:x1:stride],float)
    def _pixel(self,ra,dec):
        from astropy.coordinates import SkyCoord
        import astropy.units as u
        return self.wcs.world_to_pixel(SkyCoord(ra=ra*u.deg,dec=dec*u.deg,frame="icrs"))
    def cutout(self,ra,dec,size=4.0):
        if not math.isfinite(size) or not .3<=size<=30:
            raise ValueError("Cutout size must be between 0.3 and 30 arcsec")
        x,y=map(float,self._pixel(ra,dec))
        if not np.isfinite([x,y]).all() or not (0<=x<self.shape[1] and 0<=y<self.shape[0]):
            raise ValueError("Source outside the selected FITS image")
        rx,ry=np.ceil(size/(2*self.scale)).astype(int)
        stride=max(1,int(np.ceil(max(rx,ry)/300)))
        x0=max(0,int(np.floor(x))-rx);x1=min(self.shape[1],int(np.ceil(x))+rx+1)
        y0=max(0,int(np.floor(y))-ry);y1=min(self.shape[0],int(np.ceil(y))+ry+1)
        data=self._section(y0,y1,x0,x1,stride)
        extent=((x0-x-.5*stride)*self.scale[0],(x0-x+(data.shape[1]-.5)*stride)*self.scale[0],
                (y0-y-.5*stride)*self.scale[1],(y0-y+(data.shape[0]-.5)*stride)*self.scale[1])
        return data,extent
    def backdrop(self,result,extent=(-120,120,-120,120),resolution=480):
        """Subsample via nominal MSA-to-sky projection, preserving image WCS."""
        xmin,xmax,ymin,ymax=extent
        xx,yy=np.meshgrid(np.linspace(xmin,xmax,resolution),np.linspace(ymin,ymax,resolution))
        p=np.stack([xx,yy],axis=-1)
        if result.geometry is not None:
            east,north=np.moveaxis(result.geometry.mask_to_sky_offsets(p,result.point),-1,0)
        else:east,north=np.moveaxis(p @ m.sky_rotation(result.pa).T,-1,0)
        ra=(result.point[0]+east/(3600*np.cos(np.deg2rad(result.point[1]))))%360
        dec=result.point[1]+north/3600
        x,y=self._pixel(ra,dec)
        ok=np.isfinite(x)&np.isfinite(y)&(x>=0)&(y>=0)&(x<self.shape[1])&(y<self.shape[0])
        if not ok.any():raise ValueError("FITS mosaic does not cover the selected MSA field")
        stride=max(1,int((xmax-xmin)/resolution/max(self.scale)))
        x0=int(np.floor(x[ok].min()));y0=int(np.floor(y[ok].min()))
        x1=min(self.shape[1],int(np.ceil(x[ok].max()))+stride+1)
        y1=min(self.shape[0],int(np.ceil(y[ok].max()))+stride+1)
        # Cap memory even if an image has unusual projection/scale.
        stride=max(stride,int(np.ceil(max(x1-x0,y1-y0)/1500)))
        data=self._section(y0,y1,x0,x1,stride)
        ix=np.clip(np.rint((x[ok]-x0)/stride).astype(int),0,data.shape[1]-1)
        iy=np.clip(np.rint((y[ok]-y0)/stride).astype(int),0,data.shape[0]-1)
        out=np.full(x.shape,np.nan);out[ok]=data[iy,ix]
        if not np.isfinite(out).any():raise ValueError("FITS mosaic contains no finite data in the selected MSA field")
        return out,extent


def _scale_image(data):
    valid=data[np.isfinite(data)]
    if not len(valid):raise ValueError("Image region contains no finite data")
    vmin,vmax=np.percentile(valid,[5,99.5])
    if vmax<=vmin:vmax=vmin+max(abs(vmin)*.01,1e-8)
    return float(vmin),float(vmax)


def plot_map(ax,result,approved=(),selected=None,visible=None,backdrop=None):
    ax.clear();approved=set(approved)
    shown=set(visible) if visible is not None else {x.id for x in result.entries}
    if backdrop is not None:
        data,extent=backdrop
        vmin,vmax=_scale_image(data)
        ax.imshow(data,extent=extent,origin="lower",cmap="gray",vmin=vmin,vmax=vmax,alpha=.6,zorder=0)
    for q in m.QUADRANT_ORDER:
        poly=m.mask_polygon(q)
        ax.fill(*poly.T,facecolor="#e9eff4" if backdrop is None else "none",
                edgecolor="#688198",alpha=.7,lw=1,zorder=1)
        ax.text(poly[0,0]+3,poly[2,1]-5,f"Q{q}",color="#334e68",fontsize=9,zorder=6)
    rows=[x for x in result.entries if x.shutter]
    if rows:ax.scatter(*np.asarray([x.mask for x in rows]).T,s=4,c="#96a2ad",alpha=.36,zorder=2)
    styles=[
        ("Screened out",lambda x:not x.reviewable and not x.reference and x.id not in approved,"#b7bfc8","x",14),
        ("New, size unknown",lambda x:x.reviewable and x.morphology=="unknown" and x.id not in approved and not x.reference,"#d98a22","o",38),
        ("New, compact",lambda x:x.reviewable and x.morphology=="compact" and x.id not in approved and not x.reference,"#3479c6","o",42),
        ("Existing, not approved",lambda x:x.reference and x.id not in approved,"#a260bd","o",40),
        ("Approved; screen pass",lambda x:x.id in approved and bool(x.bins),"#078579","o",54),
        ("Approved; screen fail",lambda x:x.id in approved and not x.bins,"#bb4d51","x",48),
    ]
    for label,fn,color,marker,size in styles:
        rr=[x for x in rows if x.id in shown and fn(x)]
        if rr:ax.scatter(*np.asarray([x.mask for x in rr]).T,c=color,marker=marker,s=size,
                         label=label,zorder=4,alpha=.95)
    if selected in result.by_id:
        x=result.by_id[selected]
        if x.shutter:
            ax.scatter(*x.mask,facecolor="none",edgecolor="#172b4d",linewidth=1.6,s=130,zorder=8)
            ax.annotate(x.id,x.mask,xytext=(5,5),textcoords="offset points",fontsize=9,
                        color="#172b4d",zorder=9)
    ax.set(xlim=(-120,120),ylim=(-120,120),aspect="equal",
           xlabel="MSA dispersion [nominal arcsec]",ylabel="MSA spatial [nominal arcsec]",
           title=f"Obs {result.obs_number} · {result.config} · pointing {result.pointing_index}")
    handles,labels=ax.get_legend_handles_labels()
    if handles:ax.legend(loc="upper center",bbox_to_anchor=(.5,-.12),ncol=2,fontsize=7,frameon=False)



def source_metadata(o,c,sid):
    """Snapshot all embedded catalog fields, without interpreting their units.

    Assignment roles come from the saved configurations, not TA screening.
    IDs are scoped to the observation's parent catalog.
    """
    if sid not in o.cat.rows:
        raise ValueError(f"Source ID {sid} is not in catalog {o.cat.name}")
    row=o.cat.rows[sid]
    assignments=[]
    for name,cfg in o.configs.items():
        roles=[]
        if sid in cfg.primary:roles.append("primary")
        if sid in cfg.filler:roles.append("filler")
        if roles:assignments.append(f"{name} ({', '.join(roles)})")
    context=[("Observation",o.number),("Active configuration",c.name),
             ("Catalog",o.cat.name),("Assigned configurations",", ".join(assignments) or "Not assigned"),
             ("Catalog state","Staged edits in memory" if sid in o.cat.changed else "As loaded from APTX")]
    return context,[(h,row.get(h,"")) for h in o.cat.header]


def plot_cutout(ax,data,extent,sid,ta_guides=False):
    """Image-native axes with catalog location and optional illustrative TA guides."""
    from matplotlib.patches import Rectangle,Circle
    vmin,vmax=_scale_image(data)
    ax.clear()
    ax.imshow(data,extent=extent,origin="lower",cmap="gray",vmin=vmin,vmax=vmax)
    if ta_guides:
        ax.add_patch(Rectangle((-1.6,-1.6),3.2,3.2,fill=False,edgecolor="#31c9d2",lw=1.1))
        ax.add_patch(Circle((0,0),.15,fill=False,edgecolor="#ffd166",lw=1.1))
    else:
        # An open crosshair keeps the catalog centroid visible on compact galaxies.
        ax.scatter([0],[0],marker="+",s=90,c="#ffd166",linewidths=1.1)
    ax.set(xlabel="Image x offset (arcsec)",ylabel="Image y offset (arcsec)",
           title=f"Source {sid} · catalog position at (0, 0)")


def show_source_cutout(root,image,o,c,sid,ta_guides=False):
    """Read-only shared science / reference inspector; no scan or approval needed."""
    import tkinter as tk
    from tkinter import ttk,messagebox
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg,NavigationToolbar2Tk

    context,fields=source_metadata(o,c,sid)
    row=dict(fields)
    ra,dec=m.finite(row.get("RA")),m.finite(row.get("DEC"))
    if not np.isfinite([ra,dec]).all():
        raise ValueError(f"Source {sid} has invalid catalog RA/Dec")
    # Read the initial image before creating the window. If outside the
    # footprint (or no valid pixels), report the error without an empty window.
    cut=image.cutout(ra,dec)
    _scale_image(cut[0])
    win=tk.Toplevel(root);win.title(f"Source {sid} — Obs {o.number} / {c.name}")
    win.geometry("1000x620")
    bar=ttk.Frame(win,padding=6);bar.pack(fill="x")
    size=tk.StringVar(win,value="4")
    guide=tk.BooleanVar(win,value=ta_guides)
    ttk.Label(bar,text="Cutout width (arcsec)").pack(side="left")
    width=ttk.Combobox(bar,textvariable=size,values=["2","4","6","8","12","20","30"],width=5)
    width.pack(side="left",padx=4)
    label=tk.StringVar(win,value=f"{image.path.name} (HDU {image.index})")
    ttk.Label(win,textvariable=label,padding=(6,0,6,3),wraplength=900).pack(fill="x")
    pane=ttk.Panedwindow(win,orient="horizontal");pane.pack(fill="both",expand=True,padx=6,pady=4)
    left=ttk.Frame(pane);right=ttk.Frame(pane)
    pane.add(left,weight=3);pane.add(right,weight=2)
    fig=Figure(figsize=(5.5,5));ax=fig.add_subplot()
    canvas=FigureCanvasTkAgg(fig,master=left)
    nav=NavigationToolbar2Tk(canvas,left,pack_toolbar=False);nav.update();nav.pack(side="bottom",fill="x")
    canvas.get_tk_widget().pack(fill="both",expand=True)
    def draw():
        plot_cutout(ax,*cut,sid,guide.get())
        fig.tight_layout();canvas.draw_idle()
    def resize(*_):
        nonlocal cut
        try:
            new=image.cutout(ra,dec,float(size.get()))
            _scale_image(new[0]);cut=new;draw()
        except Exception as exc:messagebox.showerror("Source cutout",str(exc),parent=win)
    ttk.Button(bar,text="Apply",command=resize).pack(side="left",padx=2)
    width.bind("<Return>",resize);width.bind("<<ComboboxSelected>>",resize)
    ttk.Checkbutton(bar,text="TA guides",variable=guide,command=draw).pack(side="left",padx=6)
    ttk.Label(right,text="Catalog parameters",font=("",12,"bold")).pack(anchor="w",pady=(0,4))
    ttk.Label(right,text="Read-only snapshot of the selected source.",wraplength=350).pack(anchor="w")
    tableframe=ttk.Frame(right);tableframe.pack(fill="both",expand=True,pady=4)
    table=ttk.Treeview(tableframe,columns=("parameter","value"),show="headings",selectmode="browse")
    table.heading("parameter",text="Parameter");table.heading("value",text="Value")
    table.column("parameter",width=160,minwidth=120,stretch=False)
    table.column("value",width=260,minwidth=180)
    vs=ttk.Scrollbar(tableframe,orient="vertical",command=table.yview)
    hs=ttk.Scrollbar(tableframe,orient="horizontal",command=table.xview)
    table.configure(yscrollcommand=vs.set,xscrollcommand=hs.set)
    table.grid(row=0,column=0,sticky="nsew");vs.grid(row=0,column=1,sticky="ns")
    hs.grid(row=1,column=0,sticky="ew");tableframe.rowconfigure(0,weight=1);tableframe.columnconfigure(0,weight=1)
    for k,v in [*context,*fields]:table.insert("","end",values=(k,v if v!="" else "(blank)"))
    def copy_fields():
        win.clipboard_clear()
        win.clipboard_append("\n".join(f"{k}\t{v}" for k,v in [*context,*fields]))
    ttk.Button(right,text="Copy parameters",command=copy_fields).pack(anchor="w")
    ttk.Label(win,text="Yellow marker = catalog RA/Dec. TA guides: illustrative 3.2 arcsec box / "
              "0.3 arcsec diameter in image-native axes, not flight stamps. Catalog values are shown "
              "as stored, with no unit conversion.",wraplength=920,padding=5).pack(fill="x")
    draw()
    return win

def build_tab(parent,root,current,operability,send_to_optimizer,save_pool=None):
    import tkinter as tk
    from tkinter import ttk,messagebox,simpledialog
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg,NavigationToolbar2Tk

    state={"result":None,"context":None,"approval_context":None,"approved":None,
           "selected":None,"image":None,"background":None,"busy":False}
    binvar=tk.StringVar(value="all");pointvar=tk.StringVar(value="1")
    fwhmvar=tk.StringVar(value=".20");unitvar=tk.StringVar(value="arcsec")
    scalevar=tk.StringVar(value=".03");unknownvar=tk.BooleanVar(value=True)
    strictvar=tk.BooleanVar(value=True)
    guardvar=tk.StringVar(value="1");edgevar=tk.StringVar(value=".5");magvar=tk.StringVar(value=".2")
    nearvar=tk.BooleanVar(value=True)
    quadrantvar=tk.StringVar(value="all");viewvar=tk.StringVar(value="New + approved")
    searchvar=tk.StringVar();backgroundvar=tk.BooleanVar(value=True)
    status=tk.StringVar(value="Scan the selected pointing to find potential reference objects.")
    counts=tk.StringVar(value="")
    image_label=tk.StringVar(value="No FITS image loaded")
    def action(fn):
        try:fn()
        except Exception as exc:messagebox.showerror("Reference Candidate Finder",str(exc),parent=root)

    top=ttk.Frame(parent,padding=5);top.pack(fill="x")
    ttk.Label(top,text="TA bin").pack(side="left")
    ttk.Combobox(top,textvariable=binvar,values=["all",*m.BINS],state="readonly",width=23).pack(side="left",padx=3)
    ttk.Label(top,text="Point").pack(side="left",padx=(6,2))
    pointbox=ttk.Combobox(top,textvariable=pointvar,width=4,state="readonly");pointbox.pack(side="left")
    ttk.Label(top,text="Max FWHM (arcsec)").pack(side="left",padx=(6,2))
    ttk.Entry(top,textvariable=fwhmvar,width=5).pack(side="left")
    ttk.Checkbutton(top,text="Include unknown size",variable=unknownvar).pack(side="left",padx=5)
    ttk.Button(top,text="Scan catalog",command=lambda:action(scan)).pack(side="left",padx=4)

    options=ttk.Frame(parent,padding=(5,0,5,2));options.pack(fill="x")
    def entry(row,label,var,w=5):
        ttk.Label(row,text=label).pack(side="left",padx=(5,2))
        ttk.Entry(row,textvariable=var,width=w).pack(side="left")
    ttk.Label(options,text="Catalog FWHM units").pack(side="left")
    ttk.Combobox(options,textvariable=unitvar,values=["arcsec","pixels"],width=7,state="readonly").pack(side="left")
    entry(options,"arcsec/pix",scalevar)
    entry(options,"Guard",guardvar,3)
    entry(options,"Edge ″",edgevar,4)
    entry(options,"Mag margin",magvar,4)
    ttk.Checkbutton(options,text="Reject shutter risks",variable=strictvar).pack(side="left",padx=3)
    ttk.Checkbutton(options,text="Neighbors",variable=nearvar).pack(side="left",padx=3)

    tools=ttk.Frame(parent,padding=(5,2));tools.pack(fill="x")
    ttk.Label(tools,text="Quadrant").pack(side="left")
    ttk.Combobox(tools,textvariable=quadrantvar,values=["all","1","2","3","4"],width=4,state="readonly").pack(side="left",padx=3)
    ttk.Combobox(tools,textvariable=viewvar,values=["New + approved","New candidates","Approved","Existing refs","All in field","Screen failures"],
                width=17,state="readonly").pack(side="left",padx=3)
    entry(tools,"ID",searchvar,10)
    imaging=ttk.Frame(parent,padding=(5,2));imaging.pack(fill="x")
    ttk.Button(imaging,text="Load FITS…",command=lambda:action(load_image)).pack(side="left",padx=3)
    ttk.Button(imaging,text="FITS path…",command=lambda:action(enter_image_path)).pack(side="left",padx=3)
    ttk.Checkbutton(imaging,text="FITS backdrop",variable=backgroundvar,command=lambda:action(refresh_plot)).pack(side="left")
    ttk.Button(imaging,text="Cutout…",command=lambda:action(cutout)).pack(side="left",padx=3)
    ttk.Label(imaging,textvariable=image_label).pack(side="left",padx=5)
    ttk.Label(parent,textvariable=status,wraplength=1000,padding=(5,0)).pack(fill="x")
    ttk.Label(parent,textvariable=counts,wraplength=1000,padding=(5,0)).pack(fill="x")

    split=ttk.Panedwindow(parent,orient="horizontal");split.pack(fill="both",expand=True,padx=4,pady=4)
    left=ttk.Frame(split);right=ttk.Frame(split);split.add(left,weight=3);split.add(right,weight=4)
    fig=Figure(figsize=(5,5));ax=fig.add_subplot()
    canvas=FigureCanvasTkAgg(fig,master=left)
    nav=NavigationToolbar2Tk(canvas,left,pack_toolbar=False);nav.update();nav.pack(side="bottom",fill="x")
    canvas.get_tk_widget().pack(fill="both",expand=True)

    tableframe=ttk.Frame(right);tableframe.pack(fill="both",expand=True)
    cols=("id","q","size","mag","status")
    table=ttk.Treeview(tableframe,columns=cols,show="headings",height=10,selectmode="browse")
    for col,label,w in zip(cols,("ID","Q","FWHM ″","Min mag","Review"),(92,33,65,65,110)):
        table.heading(col,text=label);table.column(col,width=w,minwidth=28,anchor="center")
    scroll=ttk.Scrollbar(tableframe,orient="vertical",command=table.yview)
    table.configure(yscrollcommand=scroll.set)
    scroll.pack(side="right",fill="y");table.pack(side="left",fill="both",expand=True)
    review=ttk.Frame(right,padding=(0,5));review.pack(fill="x")
    ttk.Button(review,text="Approve selected",command=lambda:action(lambda:approve(True))).pack(side="left",padx=2)
    ttk.Button(review,text="Unapprove",command=lambda:action(lambda:approve(False))).pack(side="left",padx=2)
    details=ttk.Frame(right);details.pack(fill="both",expand=True)
    info=tk.Text(details,height=8,wrap="word",font=("",9),state="disabled")
    ds=ttk.Scrollbar(details,orient="vertical",command=info.yview);info.configure(yscrollcommand=ds.set)
    ds.pack(side="right",fill="y");info.pack(side="left",fill="both",expand=True)
    footer=ttk.Frame(parent,padding=(5,2));footer.pack(fill="x")
    ttk.Button(footer,text="Export review CSV…",command=lambda:action(export)).pack(side="left",padx=3)
    ttk.Button(footer,text="Reset approvals",command=lambda:action(reset)).pack(side="left",padx=3)
    if save_pool is not None:
        ttk.Button(footer,text="Save approved APTX…",command=lambda:action(save_direct)).pack(side="left",padx=3)
    ttk.Button(footer,text="Optimize approved pool →",command=lambda:action(transfer)).pack(side="right",padx=3)

    def detail(text):
        info.configure(state="normal");info.delete("1.0","end");info.insert("1.0",text);info.configure(state="disabled")
    def placeholder():
        ax.clear();ax.axis("off")
        ax.text(.5,.5,"Scan all catalog objects at the saved pointing.\n"
                "Review new candidates before adding them to the reference pool.",
                transform=ax.transAxes,ha="center",va="center",wrap=True)
        canvas.draw_idle()
    def invalidate(*_):
        if state["busy"]:return
        state["result"]=None;state["selected"]=None;state["background"]=None
        table.delete(*table.get_children());counts.set("")
        status.set("Inputs changed. Scan catalog before reviewing or exporting.")
        detail("No catalog or science mask changes are made by scanning or approval.")
        placeholder()
    def refresh():
        o,c=current();context=(o.number,c.name)
        state["busy"]=True
        pointbox["values"]=list(map(str,range(1,len(c.points)+1)))
        if context!=state["context"]:
            state["approved"]=None;state["approval_context"]=None
            pointvar.set("1")
        elif pointvar.get() not in pointbox["values"]:pointvar.set("1")
        state["context"]=context;state["busy"]=False;invalidate()
    def visible():
        r=state["result"]
        if r is None:return []
        ids=state["approved"]
        q=quadrantvar.get();mode=viewvar.get();search=searchvar.get().strip().lower()
        def include(x):
            if not x.shutter or (q!="all" and x.quadrant!=int(q)):return False
            if search and search not in x.id.lower():return False
            if mode=="New + approved":return (x.reviewable and not x.reference) or x.id in ids
            if mode=="New candidates":return x.reviewable and not x.reference
            if mode=="Approved":return x.id in ids
            if mode=="Existing refs":return x.reference
            if mode=="Screen failures":return not x.reviewable
            return True
        return [x for x in r.entries if include(x)]
    def redraw_table(*_):
        r=state["result"];table.delete(*table.get_children())
        if r is None:return
        rows=visible();approved=state["approved"]
        for x in rows:
            passed=[v.mag for b,v in x.screening.items() if b in x.bins and np.isfinite(v.mag)]
            if not passed:passed=[v.mag for v in x.screening.values() if np.isfinite(v.mag)]
            size=f"{x.fwhm:.3f}" if np.isfinite(x.fwhm) else "?"
            mark=("Approved" if x.id in approved else "Existing" if x.reference else
                  "Review" if x.reviewable else "Rejected")
            table.insert("","end",iid=x.id,values=(x.id,x.quadrant,size,
                f"{min(passed):.2f}" if passed else "—",mark))
        stats=quadrant_counts(r,approved)
        counts.set(" • ".join(f"Q{q}: {s['existing_eligible']} existing / "
                   f"{s['new_compact']} compact / {s['new_unknown']} unknown / "
                   f"{s['approved_eligible']} approved" for q,s in stats.items()))
        if state["selected"] in table.get_children():
            table.selection_set(state["selected"]);table.see(state["selected"])
        else:state["selected"]=None;detail("Select a row or click a candidate on the map.")
        refresh_plot()
    def refresh_plot():
        r=state["result"]
        if r is None:return
        backdrop=state["background"] if backgroundvar.get() else None
        plot_map(ax,r,state["approved"],state["selected"],[x.id for x in visible()],backdrop)
        fig.subplots_adjust(left=.13,right=.98,bottom=.27,top=.92)
        canvas.draw_idle()
    def scan():
        o,c=current()
        settings=FinderSettings(float(fwhmvar.get()),unitvar.get(),float(scalevar.get()),unknownvar.get())
        screen=a.Settings(guard=int(guardvar.get()),edge_margin=float(edgevar.get()),
                          magnitude_margin=float(magvar.get()),strict_operability=strictvar.get(),
                          check_neighbors=nearvar.get())
        point=int(pointvar.get())
        status.set("Screening the full catalog…");root.update_idletasks()
        r=discover(o,c,operability(),binvar.get(),point,settings,screen)
        ctx=(o.number,c.name,point)
        if state["approval_context"]!=ctx or state["approved"] is None:
            approved=initial_approved(r)
        else:
            approved={k for k in state["approved"] if k in r.by_id and
                      (r.by_id[k].reference or r.by_id[k].reviewable)}
        state.update(result=r,approved=approved,approval_context=ctx,selected=None,background=None)
        image_note=""
        if state["image"] is not None:
            try:state["background"]=state["image"].backdrop(r)
            except Exception as exc:state["background"]=None;image_note=f" FITS backdrop unavailable: {exc}"
        n=sum(x.reviewable and not x.reference for x in r.entries)
        status.set(f"{n} new review candidates. Counts are union across displayed TA bins, "
                   "not a single APT bin. Existing flags unchanged."+image_note)
        redraw_table()
    def select(*_):
        r=state["result"];sel=table.selection()
        if r is None or not sel:return
        state["selected"]=sel[0]
        detail(describe(r.by_id[sel[0]],state["approved"]))
        refresh_plot()
    def click(event):
        if event.inaxes!=ax or event.xdata is None or nav.mode:return
        rows=visible()
        if not rows:return
        xy=np.asarray([x.mask for x in rows])
        dist=np.linalg.norm(xy-[event.xdata,event.ydata],axis=1);i=int(np.argmin(dist))
        if dist[i]<=5:
            table.selection_set(rows[i].id);table.see(rows[i].id);select()
    def approve(flag):
        r=state["result"];sid=state["selected"]
        if r is None or sid is None:raise ValueError("Select a source first")
        x=r.by_id[sid]
        if flag:
            if not x.reference and not x.reviewable:raise ValueError("New source fails the current screen")
            if not x.reference and sid not in state["approved"]:
                if not messagebox.askyesno("Approve reference candidate",
                     f"Approve {sid} for the optimizer pool?\n"
                     f"Size: {x.morphology}. Confirm morphology/centroid, isolation, astrometry "
                     "and realistic TA magnitude from the imaging. This does not write Reference flags.",
                     parent=root):return
            state["approved"].add(sid)
        else:state["approved"].discard(sid)
        redraw_table();select()
    def reset():
        if state["result"] is None:raise ValueError("Scan first")
        state["approved"]=initial_approved(state["result"]);redraw_table()
    def transfer():
        r=state["result"]
        if r is None:raise ValueError("Scan catalog and approve candidates first")
        ids=approval_pool(r,state["approved"])
        # The optimizer gets the exact same pointing, TA bin and screening
        # parameters, plus the entire explicit vetted pool. It still optimizes
        # geometry; approval alone does not select any shutters or flags.
        send_to_optimizer(ids,r.pointing_index,r.bin_name,r.screening_settings)
    def save_direct():
        r=state["result"]
        if r is None:raise ValueError("Scan catalog and approve candidates first")
        o,c=current()
        ids=set(state["approved"])
        if not ids:raise ValueError("No approved references to save")
        # Approval was explicit in the finder. Even when no approved object
        # passes this particular bin, the user may want to save the pool.
        if ids-r.by_id.keys():raise ValueError("Unknown approved reference ID")
        save_pool(o.cat,ids,False,"approved Reference Finder pool")
    def export():
        r=state["result"]
        if r is None:raise ValueError("Scan first")
        p=m.file_dialog("asksaveasfilename",parent=root,defaultextension=".csv",
            initialfile=f"obs{r.obs_number}_{r.config}_reference_review.csv",filetypes=[("CSV","*.csv")])
        if p:export_review(p,r,state["approved"]);status.set(f"Exported candidate review: {p}")
    def load_image():
        from local_file_browser import browse_fits
        p=browse_fits(root,initial=state["image"].path if state["image"] else None)
        if p:return load_image_path(p)
    def enter_image_path():
        p=simpledialog.askstring("FITS image path",
            "Paste the full FITS filename (without surrounding quotes):",
            parent=root,initialvalue=str(state["image"].path) if state["image"] else "")
        if p and p.strip():load_image_path(p.strip())
    def load_image_path(p):
        # Reuse exactly the same loader for chooser, explicit path and CLI.
        # Do not discard the current image if opening the replacement fails.
        status.set("Opening FITS image…");root.update_idletasks()
        try:
            img=FITSImage(p)
        except Exception:
            status.set("FITS image could not be opened; existing image unchanged.")
            raise
        state["image"]=img;state["background"]=None
        image_label.set(f"{img.path.name} (HDU {img.index})")
        if state["result"] is not None:
            try:state["background"]=img.backdrop(state["result"])
            except Exception as exc:status.set(f"FITS loaded for cutouts; backdrop unavailable: {exc}");refresh_plot();return img
        status.set(f"Loaded FITS image HDU {img.index}; select a candidate and Cutout.")
        refresh_plot()
        return img
    def open_source(sid,ta_guides=False):
        o,c=current()
        if sid not in o.cat.rows:raise ValueError("Select a catalog source first")
        if state["image"] is None:
            load_image()
            if state["image"] is None:return
        return show_source_cutout(root,state["image"],o,c,sid,ta_guides)
    def cutout():
        r=state["result"];sid=state["selected"]
        if r is None or sid is None:raise ValueError("Select a candidate first")
        open_source(sid,ta_guides=True)
    table.bind("<<TreeviewSelect>>",select)
    canvas.mpl_connect("button_press_event",click)
    for v in (binvar,pointvar,fwhmvar,unitvar,scalevar,unknownvar,strictvar,guardvar,edgevar,magvar,nearvar):
        v.trace_add("write",invalidate)
    for v in (quadrantvar,viewvar,searchvar):v.trace_add("write",redraw_table)
    placeholder()
    return refresh,load_image_path,load_image,open_source
