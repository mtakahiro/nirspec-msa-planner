"""Self-contained regression tests. The fake APTX tests the parser only."""
import copy
import csv
import json
import math
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from lxml import etree as ET
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

import msaplanner as m


def synthetic_project(path):
    """Create a minimal, fabricated APTX-like archive for tests, not for APT."""
    root = ET.Element("Proposal", APTVersion="synthetic", schemaVersion="71")
    def element(parent, name, text=None, **attrib):
        node = ET.SubElement(parent, name, **attrib)
        if text is not None:
            node.text = str(text)
        return node
    cat = element(root, "Catalog")
    element(cat, "Name", "Synthetic catalog")
    # Coordinates are derived from invented shutter indices at arbitrary RA/Dec
    # and PA=0, with no use of actual proposal coordinates or allocations.
    centers = [(1,110,42),(2,250,124),(3,185,65),(4,310,90),(1,220,110)]
    rows = ["ID,RA,DEC,Weight,Reference,NRS_F140X"]
    for i,(q,d,s) in enumerate(centers):
        x,y = m.mask_xy(q,d,s)
        rows.append(f"{1001+i},{150-x/3600:.12f},{y/3600:.12f},1000,false,21.0")
    element(cat,"CatalogAsCsv","\n".join(rows)+"\n")
    obs = element(root,"Observation")
    element(obs,"Number","1")
    element(obs,"Label","Synthetic observation")
    mos = element(obs,"NirspecMOS")
    element(mos,"PrimaryCandidateSet","Synthetic catalog")
    element(mos,"Plans","[]")
    element(mos,"AperturePA","0")
    element(mos,"GratingFilters","G235M_F170LP")
    element(mos,"TaMethod","NONE")
    for ci,shift in ((1,0),(2,-10)):
        name=f"c{ci}"
        c=element(mos,"Configuration",Name=name)
        gs=[[(q,d+shift,s+j) for j in (-1,0,1)] for q,d,s in centers]
        element(c,"shutters",";".join(m.shutter_text(v) for g in gs for v in g))
        element(c,"slitlets","|".join(";".join(m.shutter_text(v) for v in g) for g in gs))
        element(c,"primaries"," ".join(str(i) for i in range(1001,1006)))
        element(c,"fillers","")
        pointing=element(mos,"ConfigurationPointing")
        element(pointing,"Configuration",name)
        element(pointing,"Pointing",f"10 00 {0.18 if ci==2 else 0.0} +00 00 00")
    with zipfile.ZipFile(path,"w") as z:
        z.writestr("manifest","ProposalFilename: proposal.xml\n")
        z.writestr("proposal.xml",ET.tostring(root,encoding="UTF-8"))
        z.writestr("test-payload.txt","Preserve this synthetic archive member.")


class TestPlanner(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base=Path(self.tmp.name)
        self.path=self.base/"synthetic.aptx"
        synthetic_project(self.path)
        self.project=m.Project(self.path)
        self.o=self.project.obs["1"]
        self.c=self.o.configs["c1"]

    def test_parser(self):
        self.assertEqual(len(self.project.catalogs),1)
        self.assertEqual(len(self.o.configs),2)
        self.assertEqual(len(self.c.original),15)
        self.assertEqual(len(self.c.targets),5)

    def alias_fixture(self, *, broken=False, with_plan=True):
        dest=self.base/"alias.aptx"
        with zipfile.ZipFile(self.path) as z:
            root=ET.fromstring(z.read("proposal.xml"))
            first=m.descendants(root,"Catalog")[0]
            other=copy.deepcopy(first)
            m.child(other,"Name").text="Other field with same IDs"
            root.insert(0,other)
            mos=m.descendants(root,"NirspecMOS")[0]
            m.child(mos,"PrimaryCandidateSet").text="primary (5 sources)"
            filler=ET.SubElement(mos,"FillerCandidateSet")
            filler.text="filler (1,000 sources)"
            m.child(mos,"Plans").text=json.dumps(["synthetic plan"])
            if broken:
                m.child(m.descendants(mos,"Configuration")[0],"primaries").text="1001 9999"
            with zipfile.ZipFile(dest,"w") as out:
                for item in z.infolist():
                    out.writestr(item,ET.tostring(root,encoding="UTF-8") if item.filename=="proposal.xml" else z.read(item.filename))
                if with_plan:
                    out.writestr("plan.json",json.dumps({"instrument":"JWST/NIRSpec","name":"synthetic plan",
                        "catalog":{"name":"Synthetic catalog","primariesName":"primary","fillersName":"filler"},
                        "configs":[]}))
        return dest

    def test_candidate_set_alias_parent_not_guessed_by_ids(self):
        p=m.Project(self.alias_fixture())
        self.assertEqual(p.obs["1"].cat.name,"Synthetic catalog")
        self.assertEqual(len(p.catalogs),2)
        self.assertIn("resolved to embedded parent",p.obs["1"].catalog_binding)
        self.assertEqual(p.obs["1"].configs["c1"].original,self.c.original)
        self.assertEqual(p.obs["1"].configs["c1"].targets,self.c.targets)
        # Catalog changes still round-trip without rewriting candidate labels.
        p.obs["1"].cat.edit("1001",99,True)
        dst=self.base/"alias_edit.aptx"
        p.export_aptx(dst)
        loaded=m.Project(dst)
        self.assertEqual(loaded.obs["1"].cat.rows["1001"]["Weight"],"99")
        self.assertEqual(loaded.catalogs["Other field with same IDs"].rows["1001"]["Weight"],"1000")
        self.assertEqual(m.val(m.descendants(loaded.root,"NirspecMOS")[0],"PrimaryCandidateSet"),"primary (5 sources)")

    def test_alias_missing_assigned_id_refused(self):
        with self.assertRaisesRegex(ValueError,"lacks 1 active assigned IDs"):
            m.Project(self.alias_fixture(broken=True))

    def test_unresolved_alias_can_be_explicitly_mapped(self):
        path=self.alias_fixture(with_plan=False)
        with self.assertRaisesRegex(ValueError,"Cannot resolve a parent catalog safely"):
            m.Project(path)
        p=m.Project(path,{"1":"Synthetic catalog"})
        self.assertEqual(p.obs["1"].cat.name,"Synthetic catalog")
        self.assertIn("Explicit catalog mapping",p.obs["1"].catalog_binding)
        p.obs["1"].cat.edit("1001",42,False)
        p.export_aptx(self.base/"mapped.aptx")
        with self.assertRaisesRegex(ValueError,"not embedded"):
            m.Project(path,{"1":"not a catalog"})

    def test_separate_filler_catalog_refused(self):
        with self.assertRaisesRegex(ValueError,"Separate primary/filler"):
            m.resolve_observation_catalog({"a":self.o.cat,"b":self.o.cat},"1","a","b",{},self.c.targets)

    def test_msa_orientation(self):
        self.assertLess(m.mask_xy(3,183,86)[0],m.mask_xy(1,183,86)[0])
        self.assertGreater(m.mask_xy(1,183,86)[1],m.mask_xy(2,183,86)[1])
        self.assertGreater(m.mask_xy(1,1,86)[0],m.mask_xy(1,365,86)[0])
        self.assertGreater(m.mask_xy(1,183,1)[1],m.mask_xy(1,183,171)[1])

    def test_geometry(self):
        for c in self.o.configs.values():
            g=m.geometry_for(self.o,c)
            self.assertEqual(g.close,5)
            self.assertLess(g.median,.001)
            self.assertTrue(np.allclose(g.sky_to_mask(*g.point),[0,0]))

    def test_commanded_changes_undo(self):
        old=set(self.c.current)
        self.c.change(1,12,30,"open",3)
        self.assertTrue({(1,12,s) for s in (29,30,31)}<=self.c.current)
        self.c.undo()
        self.assertEqual(old,self.c.current)
        with self.assertRaises(ValueError):
            self.c.change(1,12,1,"open",3)
        self.assertEqual(old,self.c.current)

    def test_catalog_roundtrip(self):
        dest=self.base/"catalog_edit.aptx"
        self.o.cat.edit("1001",12345,False)
        self.project.export_aptx(dest)
        new=m.Project(dest)
        self.assertEqual(new.obs["1"].cat.rows["1001"]["Weight"],"12345")
        self.assertEqual(new.obs["1"].configs["c1"].original,self.c.original)
        with zipfile.ZipFile(self.path) as a,zipfile.ZipFile(dest) as b:
            self.assertEqual(a.namelist(),b.namelist())
            self.assertEqual(a.read("test-payload.txt"),b.read("test-payload.txt"))
        with self.assertRaises(ValueError):
            self.project.export_aptx(dest)

    def test_csv_template_roundtrip(self):
        tmpl=self.base/"template.csv"
        out=self.base/"edited.csv"
        a=np.full((342,730),"1",dtype="U1")
        layout={1:(1,0,True,False),2:(0,0,False,True),3:(1,1,False,False),4:(0,1,True,True)}
        def ix(sh):
            q,d,s=sh;i,j,fs,fd=layout[q]
            return i*171+(171-s if fs else s-1),j*365+(365-d if fd else d-1)
        for sh in self.c.original:
            a[ix(sh)]="0"
        with tmpl.open("w",newline="") as f:
            w=csv.writer(f);w.writerow(["synthetic template, not APT export"]);w.writerows(a.T.tolist())
        sh=next(iter(self.c.original));new=(1,15,27)
        self.c.change(*sh,"close")
        self.c.change(*new,"open")
        m.export_mask(self.c,tmpl,out)
        with out.open(newline="") as f:
            b=np.asarray(list(csv.reader(f))[1:]).T
        self.assertEqual(b[ix(sh)],"1")
        self.assertEqual(b[ix(new)],"0")

    def test_wavelength_geometry_and_gap(self):
        for c in self.o.configs.values():
            a=m.source_shutter(self.o,c,"1001")
            nominal=m.WavelengthModel().coverage("G235M_F170LP",a.shutter)
            ext=m.WavelengthModel(mode="extended").coverage("G235M_F170LP",a.shutter)
            self.assertEqual(nominal.band,(1.66,3.17))
            self.assertEqual(ext.band,(1.5,5.3))
            self.assertEqual(m.clipped_interval(*ext.gap,nominal.band),nominal.gap)
            self.assertGreater(ext.nrs2[1],3.17)
            self.assertLess(ext.nrs2[1],5.3)
            self.assertTrue(all(ext.band[0]<=a<b<=ext.band[1] for a,b in ext.observed))

    def test_wavelength_sampling(self):
        model=m.WavelengthModel(mode="extended")
        for key in m._EXTENDED_BANDS:
            if key=="PRISM_CLEAR":
                continue
            for q in range(1,5):
                for d,s in ((1,1),(365,171),(183,86),(1,171),(365,1)):
                    p=model.coverage(key,(q,d,s))
                    self.assertTrue(all(p.band[0]<=a<b<=p.band[1] for a,b in p.observed))
        p=model.coverage("G140M_F070LP",(3,183,86))
        self.assertIn("F100LP proxy",p.method)

    def test_source_coverage(self):
        r=m.source_coverage(self.o,"1001",m.WavelengthModel(mode="extended"))
        self.assertEqual([x.shutter for x in r],[(1,110,42),(1,100,42)])
        self.assertEqual([x.status for x in r],["inferred","inferred"])
        self.assertEqual(len(m.source_coverage(self.o,"1001",expand=True)),6)
        self.assertRaises(ValueError,m.source_coverage,self.o,"missing")

    def test_apt_cutoff_and_exact_source(self):
        sid="1001"
        sh=m.source_shutter(self.o,self.c,sid).shutter
        row=self.o.cat.rows[sid]
        headers=["ID","Source RA (Degrees)","Source Dec (Degrees)","Source Type","Quadrant","Column (Disp)","Row (Spat)","Aperture PA (Degrees)","NRS1 Min Wave","NRS1 Max Wave","NRS2 Min Wave","NRS2 Max Wave"]
        values=[sid,row["RA"],row["DEC"],"Primary",*sh,0,-1,2.1,2.26,-2]
        path=self.base/"synthetic-obs1-c1-G235M-F170LP.csv"
        with path.open("w",newline="") as f:
            csv.writer(f).writerows([headers,values])
        a=m.load_apt_target_info(path,self.o,self.c)
        exact=m.source_coverage(self.o,sid,apt_rows={"c1":[a]})
        self.assertEqual(exact[0].status,"apt")
        self.assertEqual(exact[0].prediction.gap,(2.1,2.26))
        ext=m.source_coverage(self.o,sid,m.WavelengthModel(mode="extended"),apt_rows={"c1":[a]})
        self.assertEqual(ext[0].status,"apt_shutter_model")
        self.assertEqual(ext[0].shutter,sh)
        self.assertGreater(ext[0].prediction.nrs2[1],3.17)

    def test_reference_json(self):
        path=self.base/"reference.json"
        path.write_text(json.dumps({"F170LP_G235M":[1.55,4.0]}))
        model=m.WavelengthModel(mode="crds",reference=path)
        self.assertEqual(model.band("G235M_F170LP"),(1.55,4.0))
        with self.assertRaises(ValueError):
            model.band("G140M_F100LP")

    def test_plot_and_export(self):
        model=m.WavelengthModel(mode="extended")
        r=m.source_coverage(self.o,"1001",model)
        fig=Figure(figsize=(10,4.4));FigureCanvasAgg(fig)
        ax=m.coverage_plot(fig,self.o,"1001",r,model);fig.canvas.draw()
        self.assertTrue(np.allclose(ax.get_xlim(),(1.5,5.3)))
        self.assertEqual(len(ax.lines),2)
        dest=self.base/"coverage.csv"
        m.coverage_csv(dest,self.o,"1001",r,model)
        with dest.open() as f:
            self.assertEqual(len(list(csv.DictReader(f))),2)
        f=Figure(figsize=(8,8));FigureCanvasAgg(f)
        g=m.observation_geometry(self.o)
        for coords in ("sky","msa"):
            ax,x,y,keys=m.sky_plot(f,self.o,self.c,m.DEFAULT_BIN,"science",g,coords)
            f.canvas.draw()
            self.assertEqual(len(keys),5)
        m.mask_overview(f,self.o,self.c,m.OverlayOptions(m.load_operability()))
        f.canvas.draw()


if __name__=="__main__":
    unittest.main(verbosity=2)
