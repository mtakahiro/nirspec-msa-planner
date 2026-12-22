"""Create a finder preview using only invented source positions/properties."""
from pathlib import Path
import sys
import tempfile
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from test_msaplanner import synthetic_project
import msaplanner as m
import reference_finder as f

rng=np.random.default_rng(72)
with tempfile.TemporaryDirectory() as tmp:
    path=Path(tmp)/"synthetic.aptx";synthetic_project(path)
    proj=m.Project(path);o=proj.obs["1"];c=o.configs["c1"]
    for k,row in o.cat.rows.items():row.update(NRS_F140X="28",FWHM="0",Reference="false")
    for j in range(100):
        q=j%4+1;d=int(rng.integers(15,350));s=int(rng.integers(8,160))
        x,y=m.mask_xy(q,d,s);sid=str(9000+j)
        # Existing reference objects intentionally concentrated in quadrants 3/4.
        ref=(q>=3 and j<22)
        mag=21.8+rng.uniform(-.6,.6) if ref or j<35 else 27+rng.uniform(-1,1)
        size=0 if j%3==0 else .14 if j%3==1 else .31
        row={"ID":sid,"RA":str(150-x/3600),"DEC":str(y/3600),
             "Weight":"1","Reference":str(ref).lower(),"NRS_F140X":str(mag),
             "FWHM":str(size),"Stellarity":"0.7"}
        o.cat.rows[sid]=row
    op=m.Operability(np.zeros((4,171,365),dtype=np.int8),"synthetic","test")
    result=f.discover(o,c,op,"F140X / NRSRAPID")
    approved=f.initial_approved(result)
    selected=next(x.id for x in result.entries if x.reviewable and not x.reference and x.quadrant==1)
    fig=Figure(figsize=(10.7,5.7),dpi=145,facecolor="white");FigureCanvasAgg(fig)
    ax,details=fig.subplots(1,2,gridspec_kw={"width_ratios":[1.25,1]})
    f.plot_map(ax,result,approved,selected)
    details.axis("off")
    details.text(0,1,"Candidate counts by quadrant",weight="bold",fontsize=13,va="top",transform=details.transAxes)
    stats=f.quadrant_counts(result,approved)
    data=[[f"Q{q}",s["existing_eligible"],s["new_compact"],s["new_unknown"]] for q,s in stats.items()]
    tab=details.table(cellText=data,colLabels=["Quadrant","Existing","Compact","Unknown"],cellLoc="center",bbox=[0,.49,1,.39])
    tab.auto_set_font_size(False);tab.set_fontsize(10)
    for (i,j),cell in tab.get_celld().items():
        cell.set_edgecolor("#d9e2eb");cell.set_facecolor("#eef3f7" if i==0 else "white")
        if i==0:cell.get_text().set_weight("bold")
    e=result.by_id[selected]
    details.text(0,.41,f"Selected source: {e.id}",weight="bold",fontsize=12,transform=details.transAxes)
    details.text(0,.34,f"Quadrant {e.quadrant}  ·  FWHM: "+(f"{e.fwhm:.2f} arcsec" if np.isfinite(e.fwhm) else "unknown")+
        "\nPhotometric / nominal shutter screen: PASS\nHuman review required before approval.",
        fontsize=10,va="top",linespacing=1.7,transform=details.transAxes)
    details.text(0,.09,"Approve inspected candidates, then transfer the\nreviewed pool to the MSATA optimizer.",fontsize=10,
                 color="#37616b",transform=details.transAxes)
    fig.suptitle("Reference Candidate Finder · synthetic illustration",fontsize=15)
    fig.subplots_adjust(left=.10,right=.97,bottom=.25,top=.85,wspace=.23)
    fig.text(.04,.025,"Invented catalog; approximate screening, not a validated acquisition plan. Unknown sizes require image inspection.",fontsize=8,color="#536574")
    fig.savefig(ROOT/"examples"/"reference_finder_preview.png",dpi=145,facecolor="white")
