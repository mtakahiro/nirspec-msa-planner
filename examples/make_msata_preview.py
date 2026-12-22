"""Generate the optimizer illustration with invented coordinates only."""
from pathlib import Path
import sys
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import msata_optimizer as a

rng=np.random.default_rng(42)
science=np.vstack([rng.uniform([-105,-107],[-17,-22],(25,2)),
                   rng.uniform([17,-107],[105,-22],(25,2)),
                   rng.uniform([-105,22],[-17,107],(25,2)),
                   rng.uniform([17,22],[105,107],(25,2))])
points=[(-85,53),(-74,64),(-64,47),(-53,67),(-40,50),(-71,85),
        (-49,91),(-90,82),(-97,101),(98,100),(99,-103),(-99,-104),
        (72,-60),(-65,-61),(70,66)]
candidates=[]
for i,(x,y) in enumerate(points):
    sh,_=a.shutter_at(x,y)
    candidates.append(a.Candidate(str(9001+i),150,0,(x,y),(x,y),sh,
        21.0+i*.08,True,(),(),True))
settings=a.Settings(maximum=8,dropouts=2)
sel,baseline,opt,bright,method=a.choose_subset(candidates,science,settings)
result=a.Result("F140X / NRSRAPID",candidates,sel,baseline,opt,bright,method,
    settings,"1","c1",1,(150,0),0,science,science,
    "Synthetic", "No real operability map", "Synthetic pool")
fig=Figure(figsize=(11,5.8),dpi=140,facecolor="white")
FigureCanvasAgg(fig);a.plot(fig,result)
fig.savefig(ROOT/"examples"/"msata_preview.png",dpi=140,facecolor="white")
print(f"Synthetic illustration: {bright.score:.1f} -> {opt.score:.1f} mas; "
      f"{opt.quadrants} quadrants")
