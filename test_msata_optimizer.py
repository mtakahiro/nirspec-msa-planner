"""Regression tests using fabricated coordinates and catalog rows only."""
import csv
import itertools
import math
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import msaplanner as m
import msata_optimizer as a
from test_msaplanner import synthetic_project


def candidate(i,xy,q,mag):
    return a.Candidate(str(i),150.,0.,tuple(xy),tuple(xy),(q,120,70),
                       mag,True,(),(),True)


class TestOptimizer(unittest.TestCase):
    def setUp(self):
        self.science=np.array([[-95,-90],[95,-90],[95,90],[-95,90],[0,0]])
        # The brightest objects are clustered in Q3.
        self.candidates=[candidate(i,(-65+i*2,60+i%2*3),3,21+i*.01) for i in range(8)]
        self.candidates.extend(candidate(i,p,q,22+i*.01) for i,p,q in [
            (8,(-95,95),3),(9,(95,95),1),(10,(95,-95),2),(11,(-95,-95),4),
            (12,(60,-55),2),(13,(-60,-55),4)])

    def test_inverse_nominal_grid(self):
        for q in range(1,5):
            for d,s in ((1,1),(365,171),(183,86),(17,131)):
                sh,note=a.shutter_at(*m.mask_xy(q,d,s))
                self.assertEqual(sh,(q,d,s));self.assertFalse(note)
        self.assertIsNone(a.shutter_at(0,0)[0])
        self.assertEqual(a.shutter_at(*m.mask_xy(1,1,1),.5)[1],"near quadrant edge")

    def test_exact_dropout_against_direct_formula(self):
        selected=self.candidates[8:]+self.candidates[:2]
        cfg=a.Settings(dropouts=3,sigma_mas=18)
        result=a.metrics(selected,self.science,cfg)
        for drop in range(4):
            estimates=[]
            for lost in itertools.combinations(range(len(selected)),drop):
                p=np.array([x.sky for i,x in enumerate(selected) if i not in lost])
                centroid=p.mean(0)
                S=np.sum((p-centroid)**2)
                expected=18*np.sqrt(2/len(p)+np.max(np.sum((self.science-centroid)**2,axis=1))/S)
                estimates.append(expected)
            self.assertAlmostEqual(result.worst_by_dropout[drop],max(estimates),places=10)
        self.assertTrue(np.all(np.diff(result.worst_by_dropout)>=0))
        self.assertTrue(set(result.worst_lost)<=set(x.id for x in selected))

    def test_geometry_beats_brightness(self):
        cfg=a.Settings(maximum=8,dropouts=2)
        selected,bright,opt,baseline,method=a.choose_subset(self.candidates,self.science,cfg)
        self.assertEqual(len(selected),8);self.assertEqual(len(bright),8)
        self.assertEqual(opt.quadrants,4)
        self.assertLess(opt.score,baseline.score*.5)
        self.assertEqual(method,"exhaustive subset search")
        self.assertEqual(a.choose_subset(self.candidates,self.science,cfg)[0],selected)
        self.assertEqual(set(bright),set(self.candidates[:8]))

    def test_heuristic_never_worse_and_max_20(self):
        rng=np.random.default_rng(10)
        c=self.candidates+[candidate(100+i,p,1+(p[0]<0)*2+(p[1]<0),22.3+i*.001)
            for i,p in enumerate(rng.uniform(-100,100,(30,2)))]
        s,b,opt,base,method=a.choose_subset(c,self.science,a.Settings(maximum=20,dropouts=3))
        self.assertEqual(len(s),20)
        self.assertLessEqual(opt.score,base.score)
        self.assertIn("not globally guaranteed",method)

    def test_degenerate_geometry_is_not_finite(self):
        c=[candidate(i,(0,0),1,21+i*.01) for i in range(5)]
        self.assertTrue(math.isinf(a.metrics(c,self.science,a.Settings()).score))

    def test_not_enough_candidates_and_invalid_settings(self):
        self.assertIsNone(a.choose_subset(self.candidates[:4],self.science,a.Settings())[2])
        for kwargs in ({"maximum":4},{"maximum":21},{"dropouts":4},{"sigma_mas":0},
                       {"edge_margin":-1},{"magnitude_margin":float("nan")},{"guard":-1}):
            with self.assertRaises(ValueError):a.Settings(**kwargs)


class TestIntegration(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.base=Path(self.tmp.name)
        self.path=self.base/"fake.aptx";synthetic_project(self.path)
        self.p=m.Project(self.path);self.o=self.p.obs["1"];self.c=self.o.configs["c1"]
        self.map=m.Operability(np.zeros((4,171,365),dtype=np.int8),"synthetic map","test")
        self.ids=list(self.o.cat.rows)
        self.settings=a.Settings(guard=1)
        for k in self.ids:self.o.cat.edit(k,1000,True)

    def test_screen_and_guard(self):
        rows=a.screen(self.o,self.c,m.DEFAULT_BIN,self.settings,self.map)
        self.assertEqual(len(rows),5);self.assertTrue(all(r.eligible for r in rows))
        sh=rows[0].shutter;q,d,s=sh
        self.map.reason[q-1,s-1,d]=1
        rows=a.screen(self.o,self.c,m.DEFAULT_BIN,self.settings,self.map)
        self.assertFalse(rows[0].eligible)
        self.assertIn("failed closed/unavailable within guard",rows[0].reasons)
        rows=a.screen(self.o,self.c,m.DEFAULT_BIN,a.Settings(strict_operability=False),self.map)
        self.assertTrue(rows[0].eligible)
        self.assertIn("failed closed/unavailable within guard",rows[0].warnings)
        rows=a.screen(self.o,self.c,m.DEFAULT_BIN,a.Settings(guard=0),self.map)
        self.assertTrue(rows[0].eligible)

    def test_missing_mag_and_explicit_pool(self):
        self.o.cat.edit(self.ids[0],1000,False,21.5)
        pool=a.screen(self.o,self.c,m.DEFAULT_BIN,self.settings,self.map)
        self.assertNotIn(self.ids[0],[c.id for c in pool])
        pool=a.screen(self.o,self.c,m.DEFAULT_BIN,self.settings,self.map,
                      candidate_ids=self.ids,exclude_ids=[self.ids[1]])
        self.assertIn(self.ids[0],[c.id for c in pool])
        self.assertNotIn(self.ids[1],[c.id for c in pool])
        self.o.cat.edit(self.ids[2],1000,True,23)
        pool=a.screen(self.o,self.c,m.DEFAULT_BIN,self.settings,self.map)
        self.assertFalse(next(c for c in pool if c.id==self.ids[2]).eligible)
        with self.assertRaises(ValueError):
            a.screen(self.o,self.c,m.DEFAULT_BIN,self.settings,self.map,candidate_ids=["invalid"])

    def test_neighbor_screening(self):
        # Inject a brighter, non-reference object near a candidate.
        r=self.o.cat.rows[self.ids[0]]
        row=dict(r);row.update(ID="9999",RA=str(float(r["RA"])+1.0/3600),
                               NRS_F140X="20.9",Reference="false")
        self.o.cat.rows["9999"]=row
        rows=a.screen(self.o,self.c,m.DEFAULT_BIN,self.settings,self.map)
        self.assertFalse(rows[0].eligible)
        self.assertIn("brighter/equal catalog neighbor in TA box",rows[0].reasons)

    def test_manual_override_keeps_failure_reason_and_hard_limits(self):
        r=a.screen(self.o,self.c,m.DEFAULT_BIN,self.settings,self.map)
        q,d,s=r[0].shutter
        self.map.reason[q-1,s-1,d-1]=1
        self.o.cat.edit(self.ids[1],1000,True,99)
        self.o.cat.edit(self.ids[2],1000,True,25)
        rows=a.screen(self.o,self.c,m.DEFAULT_BIN,self.settings,self.map)
        self.assertFalse(rows[0].eligible);self.assertFalse(rows[1].eligible);self.assertFalse(rows[2].eligible)
        result=a.allow_screened(rows,self.ids[:3])
        self.assertTrue(result[0].eligible);self.assertTrue(result[0].overridden)
        self.assertEqual(result[0].reasons,rows[0].reasons)
        self.assertFalse(result[1].eligible);self.assertFalse(result[1].overridden)
        self.assertTrue(result[2].eligible);self.assertTrue(result[2].overridden)
        self.assertIn("outside magnitude",str(result[2].reasons))
        with self.assertRaises(ValueError):a.allow_screened(rows,["missing"])
        result=a.optimize(self.o,self.c,self.map,bin_name=m.DEFAULT_BIN,settings=self.settings,
                          overrides={m.DEFAULT_BIN:{self.ids[0],self.ids[2]}})[0]
        self.assertEqual(result.eligible,4)
        self.assertIn("Manual screen overrides",a.summary(result))

    def test_direct_save_approved_pool_even_without_optimized_subset(self):
        # Fresh project: ensure approvals have never been staged.
        p=m.Project(self.path);o=p.obs["1"];cat=o.cat
        old={k:dict(r) for k,r in cat.rows.items()}
        new_ids={k for k,r in cat.rows.items() if not cat.ref(r)}
        self.assertTrue(new_ids)
        chosen={next(iter(new_ids))}
        self.assertFalse(cat.changed)
        out=self.base/"pool.aptx"
        dest,n=a.save_reference_aptx(p,cat,out,chosen)
        self.assertEqual(dest,out);self.assertEqual(n,1)
        new=m.Project(dest)
        for k,r in old.items():
            actual=new.obs["1"].cat.rows[k]
            self.assertEqual({h:v for h,v in r.items() if h!="Reference"},
                             {h:v for h,v in actual.items() if h!="Reference"})
            self.assertEqual(cat.ref(actual),cat.ref(r) or k in chosen)
        for k,c in o.configs.items():
            post=new.obs["1"].configs[k]
            self.assertEqual((c.original,c.targets,c.points,c.slitlets),(post.original,post.targets,post.points,post.slitlets))
        # Same flags on a reloaded file: new copy rather than a no-edits error.
        cat2=new.obs["1"].cat
        copy_dest=self.base/"unchanged.aptx"
        _,n=a.save_reference_aptx(new,cat2,copy_dest,chosen)
        self.assertEqual(n,0);self.assertFalse(cat2.changed)
        with zipfile.ZipFile(out) as z,zipfile.ZipFile(copy_dest) as zz:
            self.assertEqual(z.namelist(),zz.namelist())
            self.assertTrue(all(z.read(k)==zz.read(k) for k in z.namelist()))
        # Failed save leaves no flag change behind.
        before={k:dict(r) for k,r in cat2.rows.items()}
        with self.assertRaises(ValueError):a.save_reference_aptx(new,cat2,out,new_ids,replace=True)
        self.assertEqual(cat2.rows,before);self.assertFalse(cat2.changed)

    def test_optimization_plot_export_no_science_changes(self):
        # A sixth reference, present in catalog but excluded by explicit pool.
        r=self.o.cat.rows[self.ids[0]]
        copyrow=dict(r);copyrow.update(ID="9999",RA="150.005",DEC="0.02")
        self.o.cat.rows["9999"]=copyrow
        self.o.cat.index["9999"]=len(self.o.cat.lines)
        self.o.cat.lines.append(",".join(copyrow[h] for h in self.o.cat.header))
        # Export helper uses full catalog, including excluded flagged objects.
        orig={k:dict(v) for k,v in self.o.cat.rows.items()}
        masks={k:(set(c.original),set(c.targets),list(c.points)) for k,c in self.o.configs.items()}
        results=a.optimize(self.o,self.c,self.map,settings=self.settings,candidate_ids=self.ids)
        r=results[0]
        self.assertEqual(r.bin_name,m.DEFAULT_BIN)
        self.assertEqual(len(r.selected),5)
        self.assertEqual(len(results),len(m.BINS))
        with np.errstate(all="ignore"):
            fig=Figure(figsize=(10,5));FigureCanvasAgg(fig);a.plot(fig,r);fig.canvas.draw()
        out=self.base/"catalog.csv";a.export_catalog(out,self.o.cat,r)
        with out.open(newline="") as f:csvrows={x["ID"]:x for x in csv.DictReader(f)}
        for k,v in orig.items():
            self.assertEqual({h:x for h,x in csvrows[k].items() if h!="Reference"},
                             {h:x for h,x in v.items() if h!="Reference"})
        self.assertEqual(csvrows["9999"]["Reference"],"false")
        self.assertEqual(self.o.cat.rows,orig)
        self.assertEqual(a.stage_reference_flags(self.o.cat,r),1)
        self.assertFalse(self.o.cat.ref(self.o.cat.rows["9999"]))
        dest=self.base/"staged.aptx";self.p.export_aptx(dest)
        new=m.Project(dest)
        for k,c in new.obs["1"].configs.items():
            self.assertEqual((c.original,c.targets,c.points),masks[k])
        with zipfile.ZipFile(self.path) as z,zipfile.ZipFile(dest) as zz:
            self.assertEqual(z.read("test-payload.txt"),zz.read("test-payload.txt"))
        a.save_results(self.base/"output",[r])
        self.assertTrue((self.base/"output"/"bins.csv").exists())
        self.assertTrue(list((self.base/"output").glob("*.png")))
        with self.assertRaises(FileExistsError):a.save_results(self.base/"output",[r])


if __name__=="__main__":
    unittest.main()
