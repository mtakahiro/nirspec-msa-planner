"""Synthetic finder tests. No private APT files or imaging fixtures."""
import csv
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

import msaplanner as m
import msata_optimizer as a
import reference_finder as f
from test_msaplanner import synthetic_project


class TestReferenceFinder(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.base=Path(self.tmp.name)
        file=self.base/"synthetic.aptx";synthetic_project(file)
        self.project=m.Project(file);self.o=self.project.obs["1"];self.c=self.o.configs["c1"]
        self.op=m.Operability(np.zeros((4,171,365),dtype=np.int8),"synthetic","test")
        self.ids=list(self.o.cat.rows)
        for k,v in zip(self.ids,[.14,0,.24,.18,.19]):
            self.o.cat.rows[k]["FWHM"]=str(v)
        self.o.cat.edit(self.ids[0],1000,True)
        self.before={k:dict(v) for k,v in self.o.cat.rows.items()}

    def test_missing_size_and_units(self):
        s=f.FinderSettings()
        for value in ("0","-1","",None,"99.9","nan"):
            self.assertTrue(np.isnan(f.measured_fwhm({"FWHM":value},s)))
        self.assertAlmostEqual(f.measured_fwhm({"FWHM":"4"},f.FinderSettings(fwhm_unit="pixels",pixel_scale=.04)),.16)
        with self.assertRaises(ValueError):f.FinderSettings(fwhm_unit="pixels",pixel_scale=0)

    def test_discover_all_objects_and_review(self):
        r=f.discover(self.o,self.c,self.op)
        rows=r.by_id
        self.assertEqual(len(r.entries),len(self.ids))
        self.assertEqual(rows[self.ids[1]].morphology,"unknown")
        self.assertTrue(rows[self.ids[1]].reviewable)
        self.assertEqual(rows[self.ids[2]].morphology,"extended")
        self.assertFalse(rows[self.ids[2]].reviewable)
        self.assertTrue(rows[self.ids[3]].reviewable)
        self.assertEqual(f.initial_approved(r),{self.ids[0]})
        self.assertEqual(sum(x["new_unknown"] for x in f.quadrant_counts(r).values()),1)
        self.assertEqual(sum(x["new_compact"] for x in f.quadrant_counts(r).values()),2)
        self.assertEqual(self.o.cat.rows,self.before)
        self.assertEqual(r.bin_name,"all")
        self.assertEqual(set(rows[self.ids[0]].screening),{"F140X / NRSRAPID","F140X / NRSRAPIDD6"})

    def test_known_only_guard_and_missing_filter(self):
        r=f.discover(self.o,self.c,self.op,settings=f.FinderSettings(include_unknown=False))
        self.assertFalse(r.by_id[self.ids[1]].reviewable)
        x=r.by_id[self.ids[3]];q,d,s=x.shutter
        self.op.reason[q-1,s-1,d-1]=1
        r=f.discover(self.o,self.c,self.op)
        self.assertFalse(r.by_id[self.ids[3]].reviewable)
        r=f.discover(self.o,self.c,self.op,screening_settings=a.Settings(strict_operability=False))
        self.assertTrue(r.by_id[self.ids[3]].reviewable)
        self.assertIn("failed closed",str(r.by_id[self.ids[3]].screening))
        with self.assertRaises(ValueError):f.discover(self.o,self.c,self.op,"CLEAR / NRSRAPID")

    def test_pool_export_and_plot(self):
        r=f.discover(self.o,self.c,self.op)
        approved=f.initial_approved(r)|{self.ids[1],self.ids[3],self.ids[4]}
        self.assertEqual(set(f.approval_pool(r,approved)),approved)
        with self.assertRaises(ValueError):f.approval_pool(r,approved|{self.ids[2]})
        with self.assertRaises(ValueError):f.approval_pool(r,{"no-id"})
        out=self.base/"review.csv";f.export_review(out,r,approved)
        with out.open(newline="") as file:rows={x["ID"]:x for x in csv.DictReader(file)}
        self.assertEqual(len(rows),len(self.ids));self.assertEqual(rows[self.ids[1]]["approved"],"True")
        self.assertEqual(rows[self.ids[2]]["reviewable"],"False")
        with self.assertRaises(FileExistsError):f.export_review(out,r,approved)
        fig=Figure();FigureCanvasAgg(fig);ax=fig.add_subplot()
        f.plot_map(ax,r,approved,self.ids[1]);fig.canvas.draw()
        self.assertIn("FWHM missing",f.describe(r.by_id[self.ids[1]],approved))
        self.assertEqual(self.o.cat.rows,self.before)
        # Pool transfer does not require flags to be staged in the APTX.
        results=a.optimize(self.o,self.c,self.op,candidate_ids=f.approval_pool(r,approved))
        self.assertEqual(len(results[0].candidates),len(approved))
        self.assertEqual(self.o.cat.rows,self.before)

    def test_filetype_filters_not_sent_to_macos_tk(self):
        # Regression: native Cocoa setAllowedFileTypes may abort, not raise.
        from tkinter import filedialog
        filters=[("FITS",("*.fits","*.fit","*.fits.gz","*.fz")),("All","*")]
        for kind,result in (("askopenfilename","/tmp/a.fits"),
                            ("askopenfilenames",("/tmp/a.fits",)),
                            ("asksaveasfilename","/tmp/a.csv")):
            with self.subTest(kind=kind), patch.object(filedialog,kind,return_value=result) as picker:
                with patch.object(m.sys,"platform","darwin"):
                    self.assertEqual(m.file_dialog(kind,title="Choose image",filetypes=filters),result)
                picker.assert_called_once_with(title="Choose image")
                picker.reset_mock()
                with patch.object(m.sys,"platform","linux"):
                    self.assertEqual(m.file_dialog(kind,title="Choose image",filetypes=filters),result)
                picker.assert_called_once_with(title="Choose image",filetypes=filters)

    def test_finder_fits_cli_passes_path_without_native_chooser(self):
        path=str(self.base/"mosaic with spaces.fits.gz")
        args=["msaplanner.py",str(self.project.path),"--coords","msa","--finder-fits",path]
        with patch.object(m.sys,"argv",args), patch.object(m,"run_gui") as gui, patch.object(m,"file_dialog") as picker:
            m.main()
        picker.assert_not_called()
        gui.assert_called_once()
        self.assertEqual(gui.call_args.args[-1],path)

    def test_missing_fits_path_error(self):
        with self.assertRaisesRegex(ValueError,"FITS file not found"):
            f.FITSImage(self.base/"missing.fits")

    def test_local_fits_browser_listing(self):
        from local_file_browser import directory_entries
        for name in ("z_folder", "a_folder", ".hidden_folder"):
            (self.base/name).mkdir()
        for name in ("B.FITS", "a.fits.gz", "mosaic.fit.gz", "compressed.fz", "readme.txt", ".hidden.fits"):
            (self.base/name).touch()
        result=directory_entries(self.base)
        self.assertEqual([p.name for p,is_dir in result if is_dir],["a_folder","z_folder"])
        self.assertEqual([p.name for p,is_dir in result if not is_dir],["a.fits.gz","B.FITS","compressed.fz","mosaic.fit.gz"])
        names={p.name for p,_ in directory_entries(self.base,fits_only=False,show_hidden=True)}
        self.assertTrue({"readme.txt",".hidden.fits",".hidden_folder"}<=names)

    def test_source_inspector_all_fields_and_assignment_is_read_only(self):
        sid=self.ids[2]  # Extended, unapproved science source: no TA restrictions.
        # A user-defined catalog field must be shown verbatim, along with APT ones.
        self.o.cat.header.extend(["FWHM","Redshift","Extra parameter"])
        self.o.cat.rows[sid].update({"Redshift":"5.772616","Extra parameter":"custom text"})
        self.o.configs["c2"].primary.remove(sid)
        self.o.configs["c2"].filler.add(sid)
        before={k:dict(v) for k,v in self.o.cat.rows.items()}
        changes=set(self.o.cat.changed)
        masks={k:set(v.current) for k,v in self.o.configs.items()}
        raw=self.project.path.read_bytes()
        context,fields=f.source_metadata(self.o,self.c,sid)
        self.assertEqual([k for k,v in fields],self.o.cat.header)
        self.assertEqual(dict(fields)["Redshift"],"5.772616")
        self.assertEqual(dict(fields)["Extra parameter"],"custom text")
        self.assertEqual(dict(context)["Assigned configurations"],"c1 (primary), c2 (filler)")
        self.assertEqual(dict(context)["Catalog state"],"As loaded from APTX")
        self.assertEqual(dict(f.source_metadata(self.o,self.c,self.ids[0])[0])["Catalog state"],
                         "Staged edits in memory")
        with self.assertRaises(ValueError):f.source_metadata(self.o,self.c,"absent")
        self.assertEqual(self.o.cat.rows,before)
        self.assertEqual(self.o.cat.changed,changes)
        self.assertEqual({k:set(v.current) for k,v in self.o.configs.items()},masks)
        self.assertEqual(self.project.path.read_bytes(),raw)

    def test_unassigned_source_inspector_and_cutout_plot(self):
        sid=self.ids[1]
        for cfg in self.o.configs.values():cfg.primary.discard(sid)
        context,fields=f.source_metadata(self.o,self.c,sid)
        self.assertEqual(dict(context)["Assigned configurations"],"Not assigned")
        fig=Figure();FigureCanvasAgg(fig);ax=fig.add_subplot()
        data=np.arange(100,dtype=float).reshape(10,10)
        f.plot_cutout(ax,data,(-2,2,-2,2),sid)
        self.assertEqual(len(ax.images),1)
        self.assertEqual(len(ax.patches),0)
        self.assertIn(sid,ax.get_title());fig.canvas.draw()
        f.plot_cutout(ax,data,(-2,2,-2,2),sid,ta_guides=True)
        self.assertEqual(len(ax.patches),2)
        fig.canvas.draw()

    def test_image_scale(self):
        self.assertEqual(f._scale_image(np.ones((3,3)))[0],1)
        with self.assertRaises(ValueError):f._scale_image(np.full((2,2),np.nan))


try:
    import astropy
except ImportError:
    astropy=None


@unittest.skipIf(astropy is None,"optional astropy imaging dependency unavailable")
class TestFITSImage(unittest.TestCase):
    def test_wcs_cutout_and_backdrop(self):
        from astropy.io import fits
        from astropy.wcs import WCS
        with tempfile.TemporaryDirectory() as d:
            w=WCS(naxis=2);w.wcs.crpix=[160.,160.];w.wcs.cdelt=[-1./3600,1./3600]
            w.wcs.crval=[150.,0.];w.wcs.ctype=["RA---TAN","DEC--TAN"]
            data=np.arange(320*320,dtype=float).reshape(320,320)
            file=Path(d)/"image.fits"
            fits.HDUList([fits.PrimaryHDU(),fits.ImageHDU(data,w.to_header(),name="SCI")]).writeto(file)
            img=f.FITSImage(file);arr,extent=img.cutout(150,0,4)
            self.assertEqual(img.index,1);self.assertTrue(arr.size);self.assertLess(extent[0],0);self.assertGreater(extent[1],0)
            fake=Path(d)/"fake.aptx";synthetic_project(fake)
            p=m.Project(fake);o=p.obs["1"]
            result=f.discover(o,o.configs["c1"],None)
            bg,ext=img.backdrop(result,resolution=64)
            self.assertEqual(bg.shape,(64,64));self.assertTrue(np.isfinite(bg).any())


if __name__=="__main__":unittest.main()
