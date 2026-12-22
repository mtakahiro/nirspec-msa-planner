#!/usr/bin/env python3
"""NIRSpec MSA APTX inspector and conservative interactive mask editor.

No APT executable is required. Active XML is authoritative for current masks.
Never overwrites input APTX. Shutter changes are exported via a verified APT CSV
template, not guessed edits to observation metadata.
"""
from __future__ import annotations
import argparse
import base64
import copy
import csv
import io
import itertools
import json
import math
import re
import shutil
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from lxml import etree as ET

BINS = {
    "F110W / NRSRAPID": ("F110W", 19.5, 22.0),
    "F140X / NRSRAPID": ("F140X", 20.6, 23.0),
    "CLEAR / NRSRAPID": ("CLEAR", 21.3, 23.8),
    "CLEAR / NRSRAPIDD1": ("CLEAR", 21.9, 24.5),
    "CLEAR / NRSRAPIDD2": ("CLEAR", 22.2, 24.9),
    "F110W / NRSRAPIDD6": ("F110W", 21.3, 24.0),
    "F140X / NRSRAPIDD6": ("F140X", 22.3, 25.0),
    "CLEAR / NRSRAPIDD6": ("CLEAR", 23.1, 25.7),
}
DEFAULT_BIN = "F140X / NRSRAPID"
# APT schema coordinates: q,d,s. d=dispersion index; s=spatial index.
Shutter = tuple[int, int, int]
def file_dialog(kind, **options):
    """Avoid Cocoa Tk 8.6 native file-type filter crashes on macOS.

    A native Objective-C abort cannot be caught by a Python exception handler.
    Leave file selection unfiltered on macOS; readers still validate content.
    Other platforms retain their filename filters.
    """
    from tkinter import filedialog
    if sys.platform == "darwin":
        options.pop("filetypes", None)
    return getattr(filedialog, kind)(**options)

def local(e):
    return ET.QName(e).localname
def children(e,n):
    return [c for c in e if isinstance(c.tag,str) and local(c)==n]
def child(e,n):
    a=children(e,n)
    return a[0] if a else None
def val(e,n,default=""):
    c=child(e,n)
    return (c.text or default).strip() if c is not None else default
def descendants(e,n):
    return e.xpath(".//*[local-name()=$name]",name=n)
def finite(x,default=float("nan")):
    try:
        v=float(x)
        return v if math.isfinite(v) else default
    except (ValueError,TypeError):
        return default
def ids(s):
    return set(str(i) for i in s.split())
def triple(s):
    q,d,p=map(int,s.split(","))
    if not (1<=q<=4 and 1<=d<=365 and 1<=p<=171):
        raise ValueError(f"Invalid shutter: {s}")
    return q,d,p
def shutter_text(sh):
    return ",".join(map(str,sh))
def parse_shutters(t):
    return {triple(s) for s in re.sub(r"^\[v=[^\]]+\]","",t).split(";") if s}
def parse_slitlets(t):
    return [tuple(triple(s) for s in group.split(";") if s) for group in t.split("|") if group]
def sexagesimal(s):
    a,b,c,d,e,f=s.split()
    return (float(a)+float(b)/60+float(c)/3600)*15, (-1 if d.startswith("-") else 1)*(abs(float(d))+float(e)/60+float(f)/3600)
def offset(ra,dec,center):
    r,d=center
    return ((np.asarray(ra)-r+180)%360-180)*3600*np.cos(np.deg2rad(d)), (np.asarray(dec)-d)*3600

@dataclass
class Catalog:
    name: str
    node: object
    header: list[str]
    lines: list[str]
    index: dict[str,int]
    rows: dict[str,dict[str,str]]
    changed: set[str]=field(default_factory=set)
    @classmethod
    def load(cls,e):
        node=child(e,"CatalogAsCsv")
        raw=node.text.splitlines()
        header=next(csv.reader([raw[0].lstrip("#")]))
        rows={}; index={}
        for i,line in enumerate(raw[1:],1):
            if not line.strip() or line.startswith("#"): continue
            values=next(csv.reader([line]))
            if len(values)!=len(header): raise ValueError(f"Malformed catalog row {i}")
            row=dict(zip(header,values)); key=row["ID"]
            if key in rows: raise ValueError(f"Duplicate catalog ID {key}")
            rows[key]=row; index[key]=i
        return cls(val(e,"Name"),node,header,raw,index,rows)
    def mag_key(self,band):
        return next((h for h in self.header if h.strip().upper() in (f"NRS_{band}",f"[MAGNITUDE] - NRS_{band}")),None)
    def ref(self,r): return r.get("Reference","").lower() in ("true","yes","1")
    def eligible(self,r,bin_name):
        band,lo,hi=BINS[bin_name]
        key=self.mag_key(band)
        return self.ref(r) and key is not None and lo<=finite(r.get(key))<=hi
    def edit(self,key,weight,reference,mag=None,band="F140X"):
        r=self.rows[key]
        w=float(weight)
        if not math.isfinite(w) or w<0: raise ValueError("Weight must be finite and nonnegative")
        if "Weight" not in r or "Reference" not in r: raise ValueError("Catalog has no editable Weight/Reference columns")
        mkey=self.mag_key(band)
        if mag is not None:
            if mkey is None: raise ValueError(f"No {band} magnitude column in this catalog")
            if not math.isfinite(float(mag)): raise ValueError("Magnitude must be finite")
            r[mkey]=str(mag)
        r["Weight"]=str(weight); r["Reference"]="true" if reference else "false"
        self.changed.add(key)
    def csv_text(self):
        lines=self.lines.copy()
        for key in self.changed:
            b=io.StringIO();csv.writer(b,lineterminator="").writerow([self.rows[key][h] for h in self.header])
            lines[self.index[key]]=b.getvalue()
        return "\n".join(lines)+"\n"

@dataclass
class Config:
    name: str
    original: set[Shutter]
    slitlets: list[tuple[Shutter,...]]
    primary: set[str]
    filler: set[str]
    points: list[tuple[float,float]]
    point_text: list[str]
    json_conf: dict|None
    current: set[Shutter]=field(init=False)
    history: list[set[Shutter]]=field(default_factory=list)
    def __post_init__(self): self.current=set(self.original)
    @property
    def targets(self): return self.primary|self.filler
    def change(self,q,d,s,operation,span=1):
        if span not in (1,3,5): raise ValueError("Only 1, 3 or 5 shutter edits supported")
        a={triple(f"{q},{d},{k}") for k in range(s-span//2,s+span//2+1)}
        self.history.append(set(self.current))
        if operation=="open": self.current |= a
        elif operation=="close": self.current -= a
        else: raise ValueError("Unknown operation")
    def undo(self):
        if self.history:self.current=self.history.pop()
    def reset(self):
        self.history.append(set(self.current)); self.current=set(self.original)
    def warnings(self):
        w=[]
        if self.primary & self.filler:w.append(f"{len(self.primary&self.filler)} IDs listed as both primary and filler; union used")
        sl={s for group in self.slitlets for s in group}
        if sl!=self.original:w.append(f"XML shutters vs XML slitlets differ: {len(sl-self.original)} slitlet-only, {len(self.original-sl)} shutter-only entries (may be failed shutters)")
        if self.json_conf is None:
            w.append("No matching saved JSON configuration")
        else:
            j=self.json_conf
            p=set(map(str,j.get("primaryIds",[]))); f=set(map(str,j.get("fillerIds",[])))
            if p!=self.primary or f!=self.filler:
                w.append(f"Active XML vs saved MPT JSON source lists disagree (XML union {len(self.targets)}, JSON union {len(p|f)}); treat JSON as historical")
            js=set()
            for g in j.get("slitlets",[]):
                # h is the consecutive spatial length; absent = a single shutter.
                try:
                    js|={triple(f"{g['q']},{g['d']},{s}") for s in range(g['s'],g['s']+g.get('h',1))}
                except (KeyError,TypeError,ValueError):
                    w.append("Unrecognized JSON slitlet format"); break
            if js!=sl:
                w.append(f"JSON vs XML slitlet membership differs ({len(js-sl)} JSON-only, {len(sl-js)} XML-only)")
        return w

@dataclass
class Obs:
    number: str
    label: str
    plan: str
    cat: Catalog
    pa: float
    ta_method: str
    refs: str
    acq: str
    configs: dict[str,Config]
    grating_filter: str=""
    spectral_offset_map: str=""
    spectral_offset_threshold: str=""
    catalog_binding: str=""
    @property
    def center(self):
        p=[p for c in self.configs.values() for p in c.points]
        if not p: raise ValueError("No valid pointing")
        return p[0]
    def target_union(self):return set().union(*(c.targets for c in self.configs.values()))
    def warnings(self):
        w=[]
        if self.catalog_binding:w.append(self.catalog_binding)
        if self.ta_method=="MSATA" and not self.refs:w.append("MSATA: ReferenceStars is blank in saved observation XML")
        if self.ta_method=="MSATA" and not self.acq:w.append("MSATA: AcqMsaAcquisitionConfigFile is blank in saved observation XML")
        if all(self.cat.mag_key(b) is None for b in ["F110W","F140X","CLEAR"]):w.append("No NIRSpec TA magnitude column in catalog")
        for c in self.configs.values():
            w += [f"{c.name}: {x}" for x in c.warnings()]
            missing=c.targets-self.cat.rows.keys()
            if missing:w.append(f"{c.name}: {len(missing)} assigned IDs absent from catalog")
        return w

def candidate_set_name(value):
    """APT decorates candidate-set labels with a human-readable source count."""
    return re.sub(r"\s+\([\d,]+\s+sources?\)\s*$","",str(value or "").strip(),flags=re.I)


def resolve_observation_catalog(catalogs, number, primary, filler, plan, active_ids, override=None):
    """Resolve a candidate-set alias to a *named* embedded parent catalog.

    Never infer a catalog from ID overlap alone: different sky fields commonly
    reuse source IDs. Saved MPT data may be historical, so require a matching
    alias and current assignment IDs before accepting the parent. The caller
    retains the original observation XML and all original config assignments.
    """
    primary=candidate_set_name(primary)
    filler=candidate_set_name(filler)
    metadata=plan.get("catalog",{}) if isinstance(plan,dict) else {}
    if not isinstance(metadata,dict):metadata={}
    parent=candidate_set_name(metadata.get("name"))
    plan_primary=candidate_set_name(metadata.get("primariesName"))
    plan_filler=candidate_set_name(metadata.get("fillersName"))
    available=", ".join(repr(n) for n in catalogs) or "(none)"
    detail=(f"Observation {number}: primary candidate set {primary!r}, "
            f"filler {filler!r}; saved MPT catalog {parent or '(not found)'!r} "
            f"(primary alias {plan_primary!r}, filler alias {plan_filler!r}). "
            f"Embedded catalogs: {available}.")
    if override is not None:
        if override not in catalogs:
            raise ValueError(f"{detail} Explicit catalog {override!r} is not embedded.")
        if primary in catalogs and primary!=override:
            raise ValueError(f"{detail} Cannot override the directly named primary catalog.")
        name=override
        note=f"Explicit catalog mapping: {primary!r} -> {name!r}; verify the parent catalog in APT."
    elif primary in catalogs:
        name=primary
        note=""
    elif parent in catalogs and primary and primary==plan_primary:
        name=parent
        note=(f"Candidate set {primary!r} resolved to embedded parent catalog {name!r} "
              "using the saved MPT plan; active assignment IDs checked. Verify the parent in APT.")
    else:
        raise ValueError(f"{detail} Cannot resolve a parent catalog safely. "
                         f"Check the active MSA plan in APT or specify --catalog-map {number}=CATALOG.")
    if filler in catalogs and filler!=name:
        raise ValueError(f"{detail} Separate primary/filler catalogs are not supported safely.")
    if note:
        if filler and filler!=name and filler!=plan_filler and override is None:
            raise ValueError(f"{detail} Filler alias does not match the saved parent catalog.")
        missing=active_ids-catalogs[name].rows.keys()
        if missing:
            example=", ".join(sorted(missing)[:5])
            raise ValueError(f"{detail} Parent {name!r} lacks {len(missing)} active assigned IDs "
                             f"(e.g. {example}); not using an unverified mapping.")
    return catalogs[name],note


class Project:
    def __init__(self,path,catalog_map=None):
        self.path=Path(path).resolve()
        self.catalog_map=dict(catalog_map or {})
        with zipfile.ZipFile(self.path) as z:
            if z.testzip(): raise ValueError("Archive CRC failure")
            manifest=z.read("manifest").decode()
            name=re.search(r"^ProposalFilename:\s*(.+?)\s*$",manifest,re.M)
            if name is None:raise ValueError("Cannot identify proposal XML")
            self.xml_name=name.group(1)
            self.original_xml=z.read(self.xml_name)
            self.root=ET.fromstring(self.original_xml,parser=ET.XMLParser(resolve_entities=False,no_network=True,huge_tree=True))
            self.plans={}
            for n in z.namelist():
                if n.endswith(".json"):
                    p=json.loads(z.read(n))
                    if isinstance(p,dict) and p.get("instrument")=="JWST/NIRSpec" and "configs" in p:self.plans[p["name"]]=p
        self.catalogs={c.name:c for c in map(Catalog.load,descendants(self.root,"Catalog"))}
        self.obs={}
        for o in descendants(self.root,"Observation"):
            mos=descendants(o,"NirspecMOS")
            if not mos:continue
            m=mos[0]; number=val(o,"Number")
            candidate=val(m,"PrimaryCandidateSet")
            filler=val(m,"FillerCandidateSet")
            plans=json.loads(val(m,"Plans","[]"))
            plan=plans[0] if len(plans)==1 else ""
            saved_plan=self.plans.get(plan,{})
            jp={c["name"]:c for c in saved_plan.get("configs",[])}
            confs={}
            for e in children(m,"Configuration"):
                name=e.get("Name")
                if not name:continue
                ps=[val(c,"Pointing") for c in descendants(m,"ConfigurationPointing") if val(c,"Configuration")==name]
                confs[name]=Config(name,parse_shutters(val(e,"shutters")),parse_slitlets(val(e,"slitlets")),ids(val(e,"primaries")),ids(val(e,"fillers")),[sexagesimal(p) for p in ps],ps,jp.get(name))
            active_ids=set().union(*(c.targets for c in confs.values()))
            catalog,binding=resolve_observation_catalog(self.catalogs,number,candidate,filler,
                saved_plan,active_ids,self.catalog_map.get(number))
            self.obs[number]=Obs(number,val(o,"Label"),plan,catalog,finite(val(m,"AperturePA").split()[0]),val(m,"TaMethod"),val(m,"ReferenceStars"),val(m,"AcqMsaAcquisitionConfigFile"),confs,val(m,"GratingFilters"),val(m,"SpectralOffsetMap"),val(m,"SpectralOffsetThreshold"),binding)
        if not self.obs: raise ValueError("No MOS observations found")
        unknown=set(self.catalog_map)-self.obs.keys()
        if unknown:raise ValueError(f"Catalog mapping refers to unknown MOS observation(s): {', '.join(sorted(unknown))}")
    def export_aptx(self,dest,allow_unchanged=False):
        """Only catalog edits. Preserve unchanged ZIP member contents byte-for-byte.

        An explicit reference-pool save may write an identical copy when the
        requested flags are already set. Do not mutate the input XML in memory.
        """
        dest=Path(dest).resolve()
        if dest==self.path or dest.exists():raise ValueError("Choose a NEW destination, not the input or an existing file")
        dirty=any(c.changed for c in self.catalogs.values())
        if not dirty and not allow_unchanged:raise ValueError("No catalog edits to save. Approving or optimizing is a preview; use Save references APTX in the MSATA optimizer to write the approved pool.")
        payload=self.original_xml
        if dirty:
            # APT uses many nested namespace declarations. Re-serializing an
            # entire lxml tree can change these and drop leading comments.
            # Replace only verified CatalogAsCsv text spans in the UTF-8
            # original proposal; everything else remains byte-for-byte exact.
            from xml.sax.saxutils import escape
            pattern=rb"<(?P<tag>(?:[\w.-]+:)?CatalogAsCsv)(?:\s[^<>]*?)?>(?P<body>.*?)</(?P=tag)\s*>"
            spans=list(re.finditer(pattern,payload,re.S))
            nodes=descendants(self.root,"Catalog")
            if len(spans)!=len(nodes):
                raise ValueError("Cannot locate all embedded CatalogAsCsv text spans safely")
            edits=[]
            for match,e in zip(spans,nodes):
                c=self.catalogs[val(e,"Name")]
                # Independently decode the raw XML character data, rejecting
                # nested markup or mismatched catalog order.
                raw=ET.fromstring(b"<csv>"+match.group("body")+b"</csv>",
                    parser=ET.XMLParser(resolve_entities=False,no_network=True,huge_tree=True))
                if len(raw) or raw.text!=c.node.text:
                    raise ValueError(f"Cannot verify embedded CSV span for {c.name}")
                if c.changed:
                    edits.append((match.start("body"),match.end("body"),escape(c.csv_text()).encode("utf-8")))
            for start,end,data in reversed(edits):
                payload=payload[:start]+data+payload[end:]
        created=False
        try:
            with zipfile.ZipFile(self.path) as zin,zipfile.ZipFile(dest,"x") as zout:
                created=True
                for item in zin.infolist():zout.writestr(item,payload if item.filename==self.xml_name else zin.read(item.filename))
                zout.comment=zin.comment
            check=Project(dest,self.catalog_map)
            for name,c in self.catalogs.items():
                if c.rows!=check.catalogs[name].rows:raise ValueError(f"Round-trip catalog verification failed for {name}")
            # Verify all non-catalog XML, including TA metadata, is unmodified.
            def without_csv(xml):
                root=ET.fromstring(xml,parser=ET.XMLParser(resolve_entities=False,no_network=True,huge_tree=True))
                for e in descendants(root,"CatalogAsCsv"):e.text=None
                return ET.tostring(root,method="c14n",with_comments=True)
            if without_csv(self.original_xml)!=without_csv(check.original_xml):
                raise ValueError("Unexpected change outside embedded catalog CSV")
            with zipfile.ZipFile(self.path) as a,zipfile.ZipFile(dest) as b:
                if a.namelist()!=b.namelist() or any(a.read(n)!=b.read(n) for n in a.namelist() if n!=self.xml_name):
                    raise ValueError("Unexpected change to a non-proposal archive entry")
            for no,o in self.obs.items():
                for cn,c in o.configs.items():
                    co=check.obs[no].configs[cn]
                    if (c.original!=co.original or c.primary!=co.primary or c.filler!=co.filler
                        or c.slitlets!=co.slitlets or c.point_text!=co.point_text
                        or c.points!=co.points):
                        raise ValueError("Unexpected science mask, slitlet, assignment or pointing change")
        except Exception:
            if created:dest.unlink(missing_ok=True)
            raise
        return dest
    def report(self):
        out=[f"APT file: {self.path.name}",f"APT version: {self.root.get('APTVersion')}; PRD: {self.root.get('PRDVersion')}; schema: {self.root.get('schemaVersion')}",f"{len(self.catalogs)} catalogs, {len(self.plans)} MPT plans, {len(self.obs)} MOS observations","Active XML used for source allocations and shutter masks. Blank fields are serialized values, not a live APT validation.",""]
        for o in self.obs.values():
            out += [f"OBS {o.number} | {o.label} | PA {o.pa} deg",f"  Catalog {o.cat.name}: {len(o.cat.rows)} objects; {sum(o.cat.ref(r) for r in o.cat.rows.values())} Reference=true",f"  TA method {o.ta_method}; ReferenceStars={o.refs or '(blank)'}; Acq config={o.acq or '(blank)'}",f"  Unique assigned IDs: {len(o.target_union())}"]
            for n,(b,_,_) in BINS.items():
                if o.cat.mag_key(b):out.append(f"  Photometric candidates, full catalog, {n}: {sum(o.cat.eligible(r,n) for r in o.cat.rows.values())}")
            for c in o.configs.values():out.append(f"  {c.name}: {len(c.targets)} unique assigned IDs ({len(c.primary)} primary, {len(c.filler)} filler), {len(c.original)} XML commanded shutters, {len(c.slitlets)} slitlet groups")
            out += [f"  WARNING: {x}" for x in o.warnings()]+[""]
        return "\n".join(out)

# Conservative template conversion: identify mapping FROM the exact original mask.
# Preserve noncommandable flags and reject ambiguous or mismatched templates.
def template_map(path,original):
    with open(path,newline="",encoding="utf-8-sig") as f: rows=list(csv.reader(f))
    # APT files documented with one header; accept only rectangular 730x342/342x730.
    if len(rows)<2:raise ValueError("Empty APT CSV")
    body=rows[1:]
    if len(body) not in (342,730) or any(len(r)!= (730 if len(body)==342 else 342) for r in body):
        raise ValueError("Expected one header plus a 342×730 or 730×342 APT shutter matrix")
    a=np.asarray(body,dtype=str)
    a=np.char.lower(np.char.strip(a))
    if not np.isin(a,["0","1","s","x"]).all():raise ValueError("Unexpected shutter codes")
    trans=a.shape==(730,342)
    matrix=a.T if trans else a
    # For each quadrant, test all block assignments and local axis flips.
    blocks=[(i*171,j*365) for i,j in itertools.product(range(2),repeat=2)]
    possibilities={}
    for q in range(1,5):
        expected={(s-1,d-1) for qq,d,s in original if qq==q}
        pt=np.zeros((171,365),bool)
        if expected:
            ss,dd=zip(*expected);pt[ss,dd]=True
        opts=[]
        for block,(r,c) in enumerate(blocks):
            block_a=matrix[r:r+171,c:c+365]
            for fs,fd in itertools.product((False,True),repeat=2):
                b=block_a[::(-1 if fs else 1),::(-1 if fd else 1)]
                # Commanded zero must match original; don't guess meaning of failed cells.
                if np.array_equal(b=="0",pt & ~np.isin(b,["s","x"])):
                    opts.append((block,fs,fd))
        possibilities[q]=opts
    solutions=[]
    for combination in itertools.product(*(possibilities[q] for q in range(1,5))):
        if len({x[0] for x in combination})==4:
            solutions.append(combination)
            if len(solutions)>1:break
    if len(solutions)!=1:raise ValueError("Template does not uniquely match the original XML commanded shutters. Export the exact active configuration (not another plan or nod); no output written.")
    sol=solutions[0]
    def index(sh):
        q,d,s=sh;block,fs,fd=sol[q-1]; br,bc=blocks[block]
        r=br+(171-s if fs else s-1);c=bc+(365-d if fd else d-1)
        return (c,r) if trans else (r,c)
    return rows,a,index

def export_mask(config,template,dest):
    dest=Path(dest)
    if dest.exists() or dest.resolve()==Path(template).resolve():raise ValueError("Choose a new output file")
    rows,a,loc=template_map(template,config.original)
    changed=config.current^config.original
    if not changed:raise ValueError("No shutter edits")
    for sh in sorted(changed):
        r,c=loc(sh)
        if a[r,c] in ("s","x"):raise ValueError(f"Shutter {sh} marked {a[r,c]} in APT; cannot edit failed cells")
        rows[r+1][c]="0" if sh in config.current else "1"
    with dest.open("x",newline="",encoding="utf-8") as f:csv.writer(f).writerows(rows)
    return dest

def export_patch(obs,config,dest):
    data={"observation":obs.number,"plan":obs.plan,"configuration":config.name,
          "pointings":config.point_text,"aperture_pa_deg":obs.pa,
          "open":[list(s) for s in sorted(config.current-config.original)],
          "close":[list(s) for s in sorted(config.original-config.current)],
          "warning":"Draft only; no source assignment, nod, operability, or spectral-conflict validation."}
    with open(dest,"x") as f:json.dump(data,f,indent=2)

# Nominal projected shutter pitch and gaps [arcsec], STScI JDox:
# https://jwst-docs.stsci.edu/jwst-near-infrared-spectrograph/nirspec-instrumentation/nirspec-micro-shutter-assembly
# APT display: Q3 Q1 / Q4 Q2; both local indices increase towards left/bottom.
PITCH_D, PITCH_S = .27, .53
GAP_D, GAP_S = 23., 37.
WIDTH, HEIGHT = 365*PITCH_D, 171*PITCH_S
QUADRANT_ORDER = (3,1,4,2)

def mask_xy(q,d,s):
    """Display-oriented MSA coordinates; +x right, +y up, nominal arcsec."""
    return np.stack(np.broadcast_arrays(
        np.where(np.asarray(q)<=2,1.,-1.)*(WIDTH+GAP_D)/2-(np.asarray(d)-183)*PITCH_D,
        np.where(np.asarray(q)%2==1,1.,-1.)*(HEIGHT+GAP_S)/2-(np.asarray(s)-86)*PITCH_S),axis=-1)

def mask_polygon(q):
    cx,cy=mask_xy(q,183,86)
    return np.array([[cx-WIDTH/2,cy-HEIGHT/2],[cx+WIDTH/2,cy-HEIGHT/2],
                     [cx+WIDTH/2,cy+HEIGHT/2],[cx-WIDTH/2,cy+HEIGHT/2],
                     [cx-WIDTH/2,cy-HEIGHT/2]])

def sky_rotation(pa):
    """Row-vector E,N -> display X,Y. PA is +cross-dispersion east of north.
    The display X axis is west at PA=0. This reflection is intentional:
    east is left in the APT-aligned display.
    """
    a=np.deg2rad(pa)
    return np.array([[-np.cos(a),np.sin(a)],[np.sin(a),np.cos(a)]])

@dataclass
class MaskGeometry:
    point: tuple[float,float]
    pa: float
    matrix: np.ndarray
    shift: np.ndarray
    n: int
    raw_median: float
    raw_close: int
    median: float
    close: int
    refined: bool
    inside: int
    def sky_to_mask(self,ra,dec):
        x,y=offset(ra,dec,self.point)
        return np.stack([x,y],axis=-1)@sky_rotation(self.pa)@self.matrix+self.shift
    def mask_to_sky_offsets(self,xy,center):
        local=(np.asarray(xy)-self.shift)@np.linalg.inv(self.matrix)@sky_rotation(self.pa).T
        origin=np.asarray(offset(*self.point,center))
        # Our tangent-plane offset function uses cos(dec_center).
        local=local.copy()
        local[...,0]*=np.cos(np.deg2rad(center[1]))/np.cos(np.deg2rad(self.point[1]))
        return local+origin
    def report(self):
        if self.n==0:return "Geometry: nominal MSA projection; no matched catalog assignments to check"
        text=f"Geometry: {self.close}/{self.n} assigned sources within 1″ of an original open shutter; median {self.median:.2f}″"
        return text+(" (empirical affine refinement)" if self.refined else " (nominal; no accepted affine refinement)")

def geometry_for(o,c,point=None):
    """Compute a display guide, not a JWST optical distortion solution.

    Start at the APT-saved pointing with known PA, pitch and gaps.
    Validate against already assigned catalog IDs and commanded shutter centers.
    Refine only a small near-identity affine correction if robust support is high.
    No correspondence or target assignment is written back to APT.
    """
    from scipy.spatial import cKDTree
    p=point or c.points[0]
    keys=sorted(c.targets&o.cat.rows.keys())
    sources=np.array([offset(float(o.cat.rows[k]["RA"]),float(o.cat.rows[k]["DEC"]),p) for k in keys]).reshape(-1,2)
    source=sources@sky_rotation(o.pa)
    a=np.column_stack([source,np.ones(len(source))])
    initial=np.array([[1.,0.],[0.,1.],[0.,0.]])
    b=initial.copy()
    shutters=np.array(sorted(c.original))
    refined=False
    if len(source) and len(shutters):
        sh=mask_xy(*shutters.T)
        tree=cKDTree(sh)
        raw,ii=tree.query(source)
        # Prevent overfitting sparse, stale, or unrepresentative configurations.
        if len(source)>=12 and np.mean(raw<2.)>=.80 and np.linalg.matrix_rank(a)==3:
            trial=initial.copy()
            for tol in (2.,1.2,.8,.6,.5):
                dd,ii=tree.query(a@trial)
                m=dd<tol
                if m.sum()<max(12,.65*len(source)):break
                fit=np.linalg.lstsq(a[m],sh[ii[m]],rcond=None)[0]
                if np.linalg.norm(fit[:2]-np.eye(2),ord=2)>.035 or np.linalg.norm(fit[2])>2.:
                    break
                trial=fit
            dd,_=tree.query(a@trial)
            if (np.median(dd)<np.median(raw) and np.mean(dd<1.)>=.85 and
                    np.sum(dd<1.)>=np.sum(raw<1.)):
                b=trial;refined=True
        dd,_=tree.query(a@b)
        rawmed=float(np.median(raw));rawclose=int(np.sum(raw<1.))
        med=float(np.median(dd));close=int(np.sum(dd<1.))
    else:
        rawmed=med=float("nan");rawclose=close=0
    mapped=a@b
    inside=((abs(mapped[:,0])>=GAP_D/2)&(abs(mapped[:,0])<=GAP_D/2+WIDTH)&
            (abs(mapped[:,1])>=GAP_S/2)&(abs(mapped[:,1])<=GAP_S/2+HEIGHT))
    return MaskGeometry(p,o.pa,b[:2],b[2],len(source),rawmed,rawclose,med,close,refined,int(inside.sum()))

def observation_geometry(o):
    # A science pointing may be repeated in the configuration table. Fit only
    # the first unique pointing; additional positions get the nominal projection
    # because an allocation list is configuration-level, not exposure-level.
    result={}
    for c in o.configs.values():
        if not c.points:continue
        first=c.points[0]
        g=geometry_for(o,c,first)
        result[c.name]=g
    return result

def footprints(o,center,geometry=None):
    """Return corrected footprints in the same E,N offset frame as catalog."""
    geometry=geometry if geometry is not None else observation_geometry(o)
    result=[]
    for c in o.configs.values():
        for p in dict.fromkeys(c.points):
            if c.name not in geometry:continue
            g=geometry[c.name]
            # Same aperture and geometry correction, translated to new pointing.
            if p!=g.point:g=copy.copy(g);g.point=p
            for q in QUADRANT_ORDER:
                result.append((c.name,q,g.mask_to_sky_offsets(mask_polygon(q),center)))
    return result


# Public CRDS operability snapshot (jwst_nirspec_msaoper_0017.json), compressed
# integer flags from https://github.com/fengwusun/vMPT/tree/main/vmpt/data
# File blob SHA: 4a44f0cb11b599070c10c6d3b9a4d01dbf888222. Snapshot, not a live APT map.
# 0 = unflagged; 1 = failed closed/unavailable; 2 = failed open.
_OPERABILITY_B64 = """UEsDBC0AAAAIAAAAIQBKNY9s//////////8KABQAcmVhc29uLm5weQEAEAC8zwMAAAAAAA8/AAAA
AAAA7X3Lriw7ch1jD/0Vd3ZtoCcNyTKgD/DMhiYeeCQ0pDZkwJCEbsMTS1+hH/b1qWS8IxhkPipr
nyT67p3JRzC4uLgiMqv26X/7r//tv/zNf4f2f9r//fXv//jnv/vTr3/9y6//8j9//+vvfvn1f/zT
n/73n/7wj3/7T3/6+z/+//r//If/9ec//lb/53/4wz//8bf7f/+Xv/vl9//p97/75S/+6j/+h9/9
8q+/zJd/B095ylOe8pSnPOUpT3nKU57ylKc85SlPeQq0H2X7haU3AKgqGhKM4BVAP9iE27Syu/ED
RJs/p2oGOcYaCmuCfuA1v2q3nyXLuvoMsFvfTX+TX/+NYNx+fTbYg179fhVsGILdWS8XEjkH/o2s
GYMN+SxmSV5zBnatHA12Y2CnWIOzJseZD2F2reihx4DdOppPeXsx1HCZdC9mg2Z2kdwAnkcShJ3M
bgmze3PmMGrsEtiRQqdgcxsHygjBYwE8G+zG5Xrk8qXMFiv2Bi1nIzjBMtggm0XL1t/Js3sjGlAk
ZLdwNtgQ9zszQHoe0HasMjtMR1gvtRwFOzS9GdrXDrari94AHJj24437mR32OhBsR0YG7gnCD5kN
y2AP+x0rI2GvvZoNMdjetvxWvlLnCP+weUVG8m2fZ3atxGAjFY9g9qbXaN9VT7OOMzX7XszeBbZ9
qOGnPnWGLeb7gO0vfK+MtAhsgGYNhFJ7PtiqVuLrgG0eahbKSWC3JBt5ysnF8MXdaxkN82fMtjNA
0sEGXmHsXRMg2dSd2QQcH1GSkabW47sC7JrVBOP2y0iHT7m2B2wLUDg/dt0Jttbrp1xekl12OQCv
uBR1XWa27wmnF2sEOeqGMtJsnp1Pr1Y8nY0YQ8VsxJ3i+ocaNvVENgI+2M6OOIxynMvw3q/ZKiRj
7R0CpG+h9m6k5gLoliqzHQslZvv9Pg9smWdHa/eMMs6fArbZUt3v88CWml2KiMqjh9nWMwdsJ8/2
o9PIuYFgr4INeb9zwQZ1fzizef8Z506TkSLYt85GXv6BZnbJD9PrVM02/GL93iwjMWTVbCT1z4fI
AZsr0izYXy6Gh4JdC0zm9xzY0rtURkI/XCa6YOtmAG9Aptl57buZncqIBJS+GJKA7R5ix5lTZGRU
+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
"""

@dataclass
class Operability:
    reason: np.ndarray
    source: str
    kind: str
    def failed_open(self):
        return {(int(q)+1,int(d)+1,int(s)+1) for q,s,d in zip(*np.where(self.reason==2))}
    def status(self,sh):
        q,d,s=sh
        return int(self.reason[q-1,s-1,d-1])

def load_operability(path=None,project=None):
    """Load a user's APT CSV or CRDS JSON, or labelled offline snapshot."""
    reason=np.zeros((4,171,365),dtype=np.int8)
    if path is None or str(path).lower()=="snapshot":
        with np.load(io.BytesIO(base64.b64decode(_OPERABILITY_B64)),allow_pickle=False) as z:
            reason=z["reason"].copy()
            source=str(z["source"])
        return Operability(reason,source+" (offline snapshot)","snapshot")
    path=Path(path)
    if path.suffix.lower()==".json":
        data=json.loads(path.read_text(encoding="utf-8"))
        entries=data.get("msaoper")
        if not isinstance(entries,list):
            raise ValueError("Expected a CRDS MSAOPER JSON with a msaoper list")
        for e in entries:
            q,d,s=triple(f"{int(e['Q'])},{int(e['x'])},{int(e['y'])}")
            state=str(e.get("state","")).strip().lower()
            vignetted=str(e.get("Vignetted",e.get("vignetted",""))).strip().lower() in ("yes","true","1")
            if state in ("open","stuck open","failed open","stuck_open","failed_open"):
                reason[q-1,s-1,d-1]=2
            elif state in ("closed","stuck closed","failed closed","stuck_closed","failed_closed") or vignetted:
                if reason[q-1,s-1,d-1]!=2:reason[q-1,s-1,d-1]=1
            elif state not in ("","operable","normal","ok","good"):
                raise ValueError(f"Unrecognized MSAOPER state {state!r} at {(q,d,s)}")
        return Operability(reason,path.name+" (user CRDS reference)","crds")
    if path.suffix.lower()==".csv":
        if project is None:raise ValueError("An APTX is required to map APT CSV indices")
        mappings=[]
        for o in project.obs.values():
            for c in o.configs.values():
                try:_,a,loc=template_map(path,c.original)
                except ValueError:continue
                arr=np.zeros_like(reason)
                for q in range(1,5):
                    for ss in range(1,172):
                        for d in range(1,366):
                            rr,cc=loc((q,d,ss))
                            v=a[rr,cc]
                            if v=="x":arr[q-1,ss-1,d-1]=1
                            elif v=="s":arr[q-1,ss-1,d-1]=2
                mappings.append((arr,f"Obs {o.number} {c.name}"))
        if not mappings:raise ValueError("CSV does not uniquely match any active configuration in the APTX; export the exact active mask from APT")
        if any(not np.array_equal(mappings[0][0],a) for a,_ in mappings[1:]):
            raise ValueError("APT CSV has inconsistent coordinate solutions")
        return Operability(mappings[0][0],path.name+" (APT CSV, "+mappings[0][1]+")","apt")
    raise ValueError("Use a CRDS MSAOPER .json file or APT mask .csv")

@dataclass
class OverlayOptions:
    operability: Operability|None=None
    failures: bool=True
    traces: bool=True
    fixed_slits: bool=True
    trace_halfwidth: int|None=None
    dispersion: bool=True
    def halfwidth(self,o):
        if self.trace_halfwidth is not None:return self.trace_halfwidth
        # A visual guide, not a wavelength-to-detector or APT conflict model.
        if o.grating_filter.upper().replace("/","_")=="G235M_F170LP":return 50
        return None

def inferred_open(c):
    # APT saves non-commanded singleton slitlets; flag as candidates, not proof.
    return {g[0] for g in c.slitlets if len(g)==1 and g[0] not in c.original}

def overlay_masks(c,o,options):
    """Return per-quadrant failed-closed, failed-open, inferred and guide masks.
    Array shape (q, spatial, dispersion). A guide is clipped to the source
    quadrant; it is deliberately NOT a calibrated detector-overlap prediction.
    """
    reason=options.operability.reason if options.operability is not None else np.zeros((4,171,365),np.int8)
    failed=reason==2
    inferred=np.zeros_like(failed)
    for q,d,s in inferred_open(c):
        if not failed[q-1,s-1,d-1]:inferred[q-1,s-1,d-1]=True
    sci=np.zeros_like(failed); contam=np.zeros_like(failed)
    hw=options.halfwidth(o)
    if hw is not None and options.traces:
        for q,d,s in c.current:
            sci[q-1,s-1,max(0,d-1-hw):min(365,d+hw)]=True
        for q,s,d in zip(*np.where(failed|inferred)):
            contam[q,s,max(0,d-hw):min(365,d+hw+1)]=True
    return reason==1,failed,inferred,sci,contam

# Aperture polygons derived from public pysiaf JWST PRDOPSSOC-073
# NIRSpec SIAF XML: ideal -> V2,V3, then affine registration to the four
# nominal plotted quadrant centers. Physical positions are approximate
# in this nominal (not fully distorted) display.
FIXED_APERTURES = {
    "S200A1":[[-69.016,8.266],[-69.005,4.982],[-69.199,4.982],[-69.21,8.267]],
    "S200A2":[[-88.761,4.569],[-88.745,1.255],[-88.94,1.256],[-88.956,4.57]],
    "S400A1":[[-75.805,.722],[-75.79,-3.049],[-76.187,-3.048],[-76.202,.724]],
    "S1600A1":[[-72.613,-3.669],[-72.607,-5.277],[-74.216,-5.271],[-74.222,-3.662]],
    "S200B1":[[89.111,-5.861],[89.088,-9.173],[88.886,-9.174],[88.909,-5.862]],
    "IFU":[[-104.085,1.297],[-104.066,-1.906],[-107.182,-1.889],[-107.201,1.314]],
}

def draw_fixed_apertures(ax):
    from matplotlib.patches import Polygon
    # Separate the densely packed labels in the inter-quadrant gap.
    positions={"IFU":(-109,9),"S200A2":(-96,13),"S200A1":(-56,13),
               "S400A1":(-92,-13),"S1600A1":(-57,-13),"S200B1":(88,3)}
    for name,vertices in FIXED_APERTURES.items():
        xy=np.asarray(vertices)
        ax.add_patch(Polygon(xy,closed=True,facecolor="#f4e6ac",edgecolor="#3c4248",
                             linewidth=1.05,zorder=7))
        ax.annotate(name,xy.mean(0),xytext=positions[name],textcoords="data",
                    ha="center",va="center",fontsize=6.2,color="#303940",
                    arrowprops=dict(arrowstyle="-",color="#4f5961",lw=.6),zorder=9,
                    bbox=dict(facecolor="white",edgecolor="none",alpha=.84,pad=.8))

def draw_dispersion(ax,local=False):
    # STScI JDAT MSA metafile notebook §5.3: shutter row (d) decreases
    # in the dispersion direction. The local d index increases left in
    # the APT-aligned display, so physical dispersion points RIGHT.
    # https://spacetelescope.github.io/jdat_notebooks/notebooks/NIRSpec/msa_metafile/NIRSpec_MOS_MSA_metafile.html#shutter-image
    if local:
        ax.annotate("",xy=(.82,1.10),xytext=(.18,1.10),xycoords="axes fraction",
                    textcoords="axes fraction",
                    arrowprops=dict(arrowstyle="-|>",lw=1.3,color="#344451"),annotation_clip=False)
        ax.text(.5,1.13,"Dispersion direction",ha="center",va="bottom",fontsize=8,
                color="#344451",transform=ax.transAxes)
    else:
        ax.annotate("",xy=(35,116),xytext=(-35,116),
                    arrowprops=dict(arrowstyle="-|>",lw=1.5,color="#344451"),zorder=9)
        ax.text(0,119,"Dispersion direction",ha="center",va="bottom",fontsize=8,color="#344451",zorder=9)


def draw_overlay(ax,q,layers,options,local=False):
    """Nearest-neighbor rendering of true shutter cell indices."""
    from matplotlib.colors import to_rgba
    closed,failed,inferred,sci,contam=(a[q-1] for a in layers)
    if local:extent=(.5,365.5,171.5,.5)
    else:
        cx,cy=mask_xy(q,183,86)
        extent=(cx+WIDTH/2,cx-WIDTH/2,cy-HEIGHT/2,cy+HEIGHT/2)
    # RGBA composed once per quadrant for responsive Tk updates.
    rgba=np.zeros((171,365,4),float)
    if options.traces:
        rgba[sci]=to_rgba("#e3a24b",.40)
        rgba[contam]=to_rgba("#d76c71",.62)
    if options.failures:
        rgba[closed]=to_rgba("#50565b",.51)
    ax.imshow(rgba,extent=extent,origin="upper",interpolation="nearest",zorder=.5,aspect="auto")
    if options.failures:
        for flags,marker,color,size in [(failed,"s","#b6243e",12),(inferred,"D","#ad327c",17)]:
            ss,dd=np.where(flags)
            if len(ss):
                xy=np.column_stack([dd+1,ss+1]) if local else mask_xy(q,dd+1,ss+1)
                ax.scatter(*xy.T,marker=marker,s=size,facecolors=color if marker=="s" else "none",
                           edgecolors=color,linewidths=.75,zorder=6)

def overlay_legend(options,o,layers):
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    handles=[]
    if options.failures:
        if options.operability is not None:
            handles += [Patch(facecolor="#8b8e91",label="Failed closed / unavailable"),
                        Line2D([],[],marker="s",color="#b6243e",linestyle="None",markersize=4,label="Failed open (reference)")]
        if np.any(layers[2]):handles.append(Line2D([],[],marker="D",markerfacecolor="none",color="#ad327c",linestyle="None",markersize=5,label="APTX-only singleton (candidate)"))
    hw=options.halfwidth(o)
    if options.traces and hw is not None:
        handles += [Patch(facecolor="#e3a24b",alpha=.48,label=f"Science overlap guide (±{hw} d)"),
                    Patch(facecolor="#d76c71",alpha=.65,label="Failed-open overlap guide")]
    if options.fixed_slits:
        handles.append(Patch(facecolor="#f4e6ac",edgecolor="#3c4248",label="Fixed apertures / IFU"))
    return handles

def overlay_note(options,o):
    src=options.operability.source if options.operability is not None else "No full operability map"
    hw=options.halfwidth(o)
    a=f"Operability: {src}." if options.failures else "Failure symbols hidden."
    if options.traces:
        a+=f"  Guides: ±{hw} shutter columns, schematic only." if hw is not None else "  No default guide for this disperser; set --trace-halfwidth."
    return a

def mask_outlines_and_shutters(ax,c,transform=lambda p:p):
    """Plot exact original/draft shutter indices using nominal display geometry.
    All open apertures use their nominal physical size. Draft changes remain separate.
    """
    from matplotlib.collections import PolyCollection
    for st,color,label in [(c.current&c.original,"#316c91","Original open shutters"),
                           (c.current-c.original,"#f3a331","Draft open shutters"),
                           (c.original-c.current,"#c44360","Draft closed shutters")]:
        if not st:continue
        at=mask_xy(*np.array(sorted(st)).T)
        corners=np.array([[-.10,-.23],[.10,-.23],[.10,.23],[-.10,.23]])
        polys=transform(at[:,None,:]+corners[None,:,:])
        ax.add_collection(PolyCollection(polys,facecolor=color,edgecolor=color,linewidth=.28,alpha=.9,label=label))

def sky_plot(fig,o,c,bin_name=DEFAULT_BIN,mode="science",geometry=None,coords="sky",overlays=None):
    from matplotlib.path import Path as MplPath
    fig.clear(); ax=fig.add_subplot(111)
    center=o.center
    rs=list(o.cat.rows.values()); all_ids=np.array([r["ID"] for r in rs])
    ra=np.array([float(r["RA"]) for r in rs]);dec=np.array([float(r["DEC"]) for r in rs])
    allocated=np.isin(all_ids,list(c.targets))
    other=np.isin(all_ids,list(o.target_union()-c.targets))
    weights=np.array([finite(r.get("Weight"),0) for r in rs])
    refs=np.array([o.cat.ref(r) for r in rs])
    eligible=np.array([o.cat.eligible(r,bin_name) for r in rs])
    hi=weights>=1000
    geometry=geometry if geometry is not None else observation_geometry(o)
    g=geometry.get(c.name)
    if coords=="msa":
        if g is None:raise ValueError("No pointing for the selected configuration")
        x,y=g.sky_to_mask(ra,dec).T
        polys=[(c.name,q,mask_polygon(q)) for q in QUADRANT_ORDER]
        transform=lambda p:p
    elif coords=="sky":
        x,y=offset(ra,dec,center)
        polys=footprints(o,center,geometry)
        transform=lambda p:g.mask_to_sky_offsets(p,center)
    else:raise ValueError(f"Unrecognized coordinate frame {coords}")
    chosen=[(q,poly) for cn,q,poly in polys if cn==c.name]
    quadrant_counts={}
    for q,poly in chosen:
        hit=MplPath(poly).contains_points(np.column_stack([x,y]))
        quadrant_counts[q]=quadrant_counts.get(q,np.zeros(len(rs),bool))|hit
    # Shade only the selected mask's quadrant windows; don't infer operability.
    for q,poly in chosen:ax.fill(*poly.T,color="#eef3f6",alpha=.8,zorder=0)
    layers=None
    if coords=="msa" and overlays is not None:
        layers=overlay_masks(c,o,overlays)
        for q,_ in chosen:draw_overlay(ax,q,layers,overlays)
        if overlays.fixed_slits:draw_fixed_apertures(ax)
        if overlays.dispersion:draw_dispersion(ax)
    ax.scatter(x,y,s=4,c="#a4b1bc",alpha=.43,label="Catalog",rasterized=True,zorder=1)
    if mode=="science":
        if g is not None:mask_outlines_and_shutters(ax,c,transform)
        ax.scatter(x[other],y[other],s=17,facecolors="none",edgecolors="#8293ac",linewidths=.7,label="Assigned in other config",zorder=2)
        ax.scatter(x[allocated],y[allocated],s=22,c="#087d83",label=f"Assigned in {c.name} ({allocated.sum()})",zorder=3)
        missed=hi&~np.isin(all_ids,list(o.target_union()))
        ax.scatter(x[missed],y[missed],s=31,marker="D",facecolors="none",edgecolors="#d47a28",linewidths=.9,label="Unassigned, weight ≥ 1000",zorder=3)
        candidates=sorted(np.where(weights>=5000)[0],key=lambda i:-weights[i])
        minsep=15
    else:
        ax.scatter(x[refs],y[refs],s=13,facecolors="none",edgecolors="#8b729b",alpha=.75,label=f"Reference=true ({refs.sum()}, full catalog)",zorder=2)
        ax.scatter(x[eligible],y[eligible],s=40,marker="*",c="#bc4b68",label=f"Photometric candidates ({eligible.sum()}, full catalog)",zorder=3)
        candidates=np.where(eligible)[0];minsep=12
    accepted=[]
    for i in candidates:
        if abs(x[i])<150 and abs(y[i])<150 and all(np.hypot(x[i]-x[j],y[i]-y[j])>minsep for j in accepted):
            ax.annotate(all_ids[i],(x[i],y[i]),fontsize=7,xytext=(4,4),textcoords="offset points",clip_on=True,zorder=4)
            accepted.append(i)
            if mode=="science" and len(accepted)>=15:break
    for cn,q,poly in polys:
        active=cn==c.name
        ax.plot(*poly.T,color="#305f9b" if active else "#909dad",lw=1.35 if active else .8,ls="-" if active else "--",alpha=.9)
        if active:
            qn=f"Q{q}"
            if mode!="science":qn+=f" ({int((quadrant_counts[q]&eligible).sum())})"
            ax.text(*poly[:-1].mean(0),qn,color="#305f9b",fontsize=9,ha="center",zorder=5,
                    bbox=dict(facecolor="white",edgecolor="none",alpha=.75,pad=1.5))
    if coords=="sky":
        for conf in o.configs.values():
            for p in dict.fromkeys(conf.points):
                xx,yy=offset(*p,center);ax.scatter(xx,yy,c="#262e38",s=35,marker="+")
                ax.annotate(conf.name,(xx,yy),fontsize=8,xytext=(4,4),textcoords="offset points")
        ax.set_xlabel("RA offset × cos(Dec) [arcsec]");ax.set_ylabel("Dec offset [arcsec]")
        ax.set_xlim(155,-155);ax.set_ylim(-155,155)
    else:
        ax.scatter(0,0,c="#262e38",s=35,marker="+")
        ax.set_xlabel("MSA dispersion coordinate [nominal arcsec] (d increases left)")
        ax.set_ylabel("MSA cross-dispersion [nominal arcsec] (s increases down)")
        ax.set_xlim(-125,125);ax.set_ylim(-123,127)
    band=bin_name if mode!="science" else f"PA={o.pa:.4f}°"
    ax.set_title(f"Obs {o.number} · {o.label} · {c.name} · {band}",fontsize=10,pad=9)
    ax.set_aspect("equal");ax.grid(alpha=.13)
    # Keep legend outside the mask footprint; preserve plot area on export.
    handles,labels=ax.get_legend_handles_labels()
    if layers is not None:
        extra=overlay_legend(overlays,o,layers);handles+=extra;labels += [h.get_label() for h in extra]
    ax.legend(handles,labels,loc="upper center",bbox_to_anchor=(.5,-.105),fontsize=7,ncol=2,frameon=False)
    geom_msg=g.report() if g is not None else "No valid saved pointing"
    if mode!="science":footer="MSATA field: "+(o.refs or "blank")+"; science pointing, photometric candidates only.\n"+geom_msg
    else:footer="Active XML allocations and commanded shutters. Nominal geometry, not an optical model.\n"+geom_msg
    if len(set(c.points))>1:footer+=" (multiple pointings: first used for shutter layer)"
    if layers is not None:footer+="\n"+overlay_note(overlays,o)
    fig.text(.025,.012,footer,fontsize=7,color="#4f5b67",wrap=True)
    fig.subplots_adjust(left=.15,right=.96,bottom=.31 if layers is not None else .24,top=.91)
    return ax,x,y,all_ids

def mask_overview(fig,o,c,overlays):
    """Clean, single physical MSA coordinate view (no sky catalog clutter)."""
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    fig.clear();ax=fig.add_subplot(111)
    layers=overlay_masks(c,o,overlays)
    for q in QUADRANT_ORDER:
        poly=mask_polygon(q)
        ax.fill(*poly.T,color="#eef3f6",zorder=0)
        draw_overlay(ax,q,layers,overlays)
        ax.plot(*poly.T,color="#455b6f",lw=1.2,zorder=5)
        ax.text(poly[:,0].min()+3,poly[:,1].max()+1.5,f"Q{q}",fontsize=9,
                color="#455b6f",ha="left",va="bottom")
    mask_outlines_and_shutters(ax,c)
    # Actual commanded slitlet centers, including single-shutter science
    # slitlets where those are explicitly commanded, not inferred failures.
    groups=[g for g in c.slitlets if all(sh in c.original for sh in g)]
    centers=[mask_xy(g[0][0],np.mean([sh[1] for sh in g]),np.mean([sh[2] for sh in g]))
             for g in groups if any(sh in c.current for sh in g)]
    if centers:
        ax.scatter(*np.asarray(centers).T,s=19,color="#087d83",edgecolors="white",linewidths=.25,zorder=4,label="Saved slitlet centre")
    if overlays.fixed_slits:draw_fixed_apertures(ax)
    if overlays.dispersion:draw_dispersion(ax)
    handles,labels=ax.get_legend_handles_labels()
    extra=overlay_legend(overlays,o,layers)
    handles+=extra;labels += [h.get_label() for h in extra]
    if handles:ax.legend(handles,labels,loc="upper center",bbox_to_anchor=(.5,-.105),fontsize=8,ncol=2,frameon=False)
    ax.set(xlim=(-117,117),ylim=(-115,128),
           xlabel="MSA dispersion coordinate [nominal arcsec] (d increases left)",
           ylabel="MSA cross-dispersion [nominal arcsec] (s increases down)")
    ax.set_aspect("equal");ax.grid(alpha=.11)
    ax.set_title(f"Obs {o.number} · {o.label} · {c.name} · {o.grating_filter.replace('_','/')}",fontsize=11,pad=8)
    fig.text(.025,.023,overlay_note(overlays,o),fontsize=7.5,color="#465461")
    fig.text(.025,.009,f"Active XML: {len(c.original)} commanded shutters; {len(centers)} saved slitlet centres.  Apertures: SIAF PRDOPSSOC-073, nominal registration.",fontsize=7.5,color="#465461")
    fig.subplots_adjust(left=.12,right=.95,bottom=.22,top=.93)
    return ax

def mask_plot(fig,c,o=None,overlays=None):
    fig.clear()
    axes={}
    layers=overlay_masks(c,o,overlays) if o is not None and overlays is not None else None
    # Physical aspect and local axis directions match APT; q,d,s are unchanged.
    for q,pos in zip(QUADRANT_ORDER,(1,2,3,4)):
        a=fig.add_subplot(2,2,pos);axes[a]=q
        if layers is not None:draw_overlay(a,q,layers,overlays,local=True)
        from matplotlib.collections import PatchCollection
        from matplotlib.patches import Rectangle
        for st,col,marker,label in [(c.original&c.current,"#316c91","s","Original open"),
                                    (c.current-c.original,"#e99b35","s","Draft open"),
                                    (c.original-c.current,"#c44360","x","Draft close")]:
            local=[(d,s) for qq,d,s in sorted(st) if qq==q]
            if not local:continue
            if marker=="x":a.scatter(*np.asarray(local).T,s=13,c=col,marker=marker,linewidths=.8)
            else:
                patches=[Rectangle((d-.5,s-.5),1,1) for d,s in local]
                a.add_collection(PatchCollection(patches,facecolor=col,edgecolor=col,linewidth=.2))
        # Display slitlet centers separately: these are geometric centers, not source-ID matches.
        centers=[(np.mean([v[1] for v in group]),np.mean([v[2] for v in group]))
                 for group in c.slitlets if len(group)>1 and group[0][0]==q]
        if centers:a.scatter(*np.array(centers).T,s=13,c="#087d83",edgecolors="white",linewidths=.25,zorder=3)
        n=sum(qq==q for qq,d,s in c.original)
        a.set(xlim=(365.5,.5),ylim=(171.5,.5),title=f"Q{q} · {n} open",xlabel="Dispersion index d",ylabel="Spatial index s")
        a.set_aspect(PITCH_S/PITCH_D);a.grid(alpha=.12);a.tick_params(labelsize=8)
        a.title.set_fontsize(10);a.xaxis.label.set_size(8);a.yaxis.label.set_size(8)
    fig.suptitle(f"{c.name} · MSA shutter indices",fontsize=12)
    fig.text(.5,.065 if layers is not None else .04,f"Original {len(c.original)} | Draft {len(c.current)} | +{len(c.current-c.original)} / −{len(c.original-c.current)}",ha="center",fontsize=9)
    fig.text(.5,.038 if layers is not None else .01,"Blue: original open  •  Teal: original slitlet centre  •  Orange: draft open  •  Red ×: draft close",ha="center",fontsize=8)
    if layers is not None:
        fig.text(.5,.012,overlay_note(overlays,o),ha="center",fontsize=7)
        if overlays.dispersion:
            fig.text(.5,.925,"Dispersion direction →",ha="center",fontsize=8,color="#344451")
        hh=overlay_legend(overlays,o,layers)
        hh=[h for h in hh if h.get_label()!="Fixed apertures / IFU"]
        if hh:fig.legend(handles=hh,loc="lower center",bbox_to_anchor=(.5,.088),ncol=3,fontsize=7,frameon=False)
    fig.subplots_adjust(wspace=.27,hspace=.34,bottom=.19 if layers is not None else .13,top=.87 if layers is not None else .9,left=.09,right=.96)
    return axes


# ---------------------------------------------------------------------------
# Per-source wavelength coverage.
# Reference model: STScI MSAViz (https://github.com/spacetelescope/msaviz)
# ground-test calibrated edge polynomials and dispersion FITS files; see
# MSAVIZ_LICENSE.txt and the license in this source. No schematic guide
# length enters the calculation. First spectral order / nominal band only.
# ---------------------------------------------------------------------------
# MSAViz source: https://github.com/spacetelescope/msaviz
# Copyright (C) 2017 Association of Universities for Research in Astronomy (AURA)
# 
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
# 
#     1. Redistributions of source code must retain the above copyright
#       notice, this list of conditions and the following disclaimer.
# 
#     2. Redistributions in binary form must reproduce the above
#       copyright notice, this list of conditions and the following
#       disclaimer in the documentation and/or other materials provided
#       with the distribution.
# 
#     3. The name of AURA and its representatives may not be used to
#       endorse or promote products derived from this software without
#       specific prior written permission.
# 
# THIS SOFTWARE IS PROVIDED BY AURA ``AS IS'' AND ANY EXPRESS OR IMPLIED
# WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF
# MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL AURA BE LIABLE FOR ANY DIRECT, INDIRECT,
# INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
# BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS
# OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
# ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR
# TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE
# USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH
# DAMAGE.
_WAVE_DATA = json.loads(r'''{"edges":{"f290lp/g395h":{"0":["f290lp","g395h",0,"plane",[2.4671097512844864,0.00032465157691505893,-1.4220845698518586e-07,0.0017480589161640626,-1.7302595543930085e-08,7.659480399264952e-08],2047,"plane",[3.918454118611275,0.00036003672266164173,-1.6641596579363427e-07,0.0017458768103537344,-1.357622801121161e-08,7.868369066819488e-08],2047],"1":["f290lp","g395h",1,"plane",[2.5348893323808457,0.000258407031757058,-1.5192507544646086e-07,0.0017657353960686172,-1.6670625795628857e-08,6.187162195187977e-08],2047,"plane",[3.993257019144961,0.0002806302920330513,-1.7252664261677106e-07,0.0017643366079324037,-1.3922584326264501e-08,6.158449162729816e-08],2047],"2":["f290lp","g395h",2,"plane",[3.250847904016632,0.00036044999660462526,-1.5371663919148285e-07,0.0017330540682577794,-2.6392678765150616e-08,7.552617271074521e-08],2047,"plane",[3.35476113429205,0.00036286294556392705,-1.5572443310290882e-07,0.0017330565793800203,-2.6379544905213853e-08,7.550901985273973e-08],0],"3":["f290lp","g395h",3,"plane",[3.328773240847088,0.0002880472910453142,-1.62919510324701e-07,0.0017508857524132998,-2.736299491904115e-08,5.975643658269451e-08],2047,"plane",[3.4331510920539765,0.00028947582869886564,-1.645449361962373e-07,0.0017508867482088487,-2.735576722933367e-08,5.97426488495142e-08],0]},"f290lp/g395m":{"0":["f290lp","g395m",0,"plane",[1.9387063736798844,0.0003468398331580693,-1.6669906741542284e-07,0.004640379021622761,-1.5952541659515228e-08,2.0388430732809332e-07],2047,"plane",[2.216246847955106,0.0003523943099876772,-1.6844113924505375e-07,0.004638913366243856,-1.3500584631310428e-08,2.0459669873984498e-07],0],"1":["f290lp","g395m",1,"plane",[2.0069209271877337,0.0002740209316786465,-1.8060032604114484e-07,0.004687160633588323,-1.4176485208937536e-08,1.6459295919982294e-07],2047,"plane",[2.2856236619789363,0.00027768985401464786,-1.8321453408564564e-07,0.004685927630892885,-1.187441046144661e-08,1.6394204965574802e-07],0],"2":["f290lp","g395m",2,"plane",[4.025292966214123,0.00044155507050276085,-1.9462959110789542e-07,0.004626052545416193,-3.732700875973263e-08,2.040301552936095e-07],2047,"plane",[4.302622897133066,0.0004475603063965847,-1.9761330897524127e-07,0.004625675124152646,-3.515449291748435e-08,2.038546357296486e-07],0],"3":["f290lp","g395m",3,"plane",[4.120538393814992,0.00035130838278050753,-2.0277385412586066e-07,0.0046730671650747025,-3.690451128662519e-08,1.6458971368256362e-07],2047,"plane",[4.3991030310596875,0.00035455090451572575,-2.0422162725152488e-07,0.004672581495271688,-3.4384731237110644e-08,1.6544285470282438e-07],0]},"f100lp/g140h":{"0":["f100lp","g140h",0,"plane",[0.8703825236379696,0.00011439941690714204,-4.963646835963449e-08,0.0006193107241427983,-5.732615023723755e-09,2.7299397299238697e-08],2047,"plane",[1.3847764859765013,0.00012705039534954414,-5.875643978489668e-08,0.0006187692647327361,-4.784614095014027e-09,2.789245548750577e-08],2047],"1":["f100lp","g140h",1,"plane",[0.8942793973204133,9.113731840684645e-05,-5.339935340095559e-08,0.0006256181886219551,-5.533009272038947e-09,2.1856312946549883e-08],2047,"plane",[1.4111679110943058,9.901434522492899e-05,-6.096652450009527e-08,0.0006253106121957511,-4.908663121603258e-09,2.182184449348145e-08],2047],"2":["f100lp","g140h",2,"plane",[1.1481200379822234,0.00012723086823215868,-5.427937100016407e-08,0.0006142478501450429,-9.329108240220585e-09,2.6761995516018388e-08],2047,"plane",[1.184950804622499,0.00012808411629549503,-5.499095796392245e-08,0.0006142488683344603,-9.324470499688797e-09,2.6755632470723377e-08],0],"3":["f100lp","g140h",3,"plane",[1.1756250020706445,0.00010166364845727432,-5.7563904917255454e-08,0.0006205641305761285,-9.668703169746948e-09,2.1183685551184603e-08],2047,"plane",[1.2126199693651492,0.00010216827577500757,-5.814181363651781e-08,0.0006205646540021162,-9.666617698968696e-09,2.1179769681245393e-08],0]},"f170lp/g235m":{"0":["f170lp","g235m",0,"plane",[1.1930172266096226,0.0002109020183073613,-1.0003838374836491e-07,0.0027589327420296577,-8.989248248229925e-09,1.2147546336378226e-07],2047,"plane",[1.3580260476284614,0.00021420174538459573,-1.0099506821119215e-07,0.0027580714201837584,-7.491953959843814e-09,1.2194602781060618e-07],0],"1":["f170lp","g235m",1,"plane",[1.2346260126138906,0.00016687304427063967,-1.0843186468067735e-07,0.0027868248829059365,-7.959736131233963e-09,9.76064088060025e-08],2047,"plane",[1.4003291025188995,0.0001690678071262907,-1.0998256763906899e-07,0.002786112641399176,-6.561991311562497e-09,9.720542905553521e-08],0],"2":["f170lp","g235m",2,"plane",[2.4336758117942403,0.00026748861624909095,-1.1774007829155775e-07,0.002750635459399421,-2.2413679650656423e-08,1.2133063516006942e-07],2047,"plane",[2.5985663733737985,0.00027107858504185124,-1.19511538660888e-07,0.002750411711425183,-2.112288971577039e-08,1.2123112312424558e-07],0],"3":["f170lp","g235m",3,"plane",[2.4913806792228774,0.00021286042215137,-1.2211828343734042e-07,0.002778604269483916,-2.2170754824186925e-08,9.773960158575425e-08],2047,"plane",[2.6570104273934505,0.0002148009298670436,-1.2299060793047307e-07,0.002778315958951164,-2.067339716955316e-08,9.826135264985846e-08],0]},"f070lp/g140m":{"0":["f070lp","g140m",0,"plane",[0.7203617662891739,0.00012558601214655095,-5.526416095621335e-08,0.0016433184535318314,-2.289218038944966e-09,7.378422119310444e-08],2047,"plane",[0.8186795681808937,0.00012759100808896936,-5.579154353443297e-08,0.0016430450334767785,-1.2998383562758735e-09,7.416198260249258e-08],0],"1":["f070lp","g140m",1,"plane",[0.7452998530273968,0.00010009053000797652,-6.298175292492076e-08,0.0016602996089155702,-1.918241564186493e-09,5.747766517530136e-08],2047,"plane",[0.8440440363303207,0.00010135549755991723,-6.389570688047465e-08,0.0016601171976648394,-1.0249957240830626e-09,5.721097056719047e-08],0],"2":["f070lp","g140m",2,"plane",[0.16463842420088812,0.00013025315539619525,-5.380017671855576e-08,0.0016428607597021585,-1.9612331538097225e-08,7.223595523312951e-08],0,"plane",null,null],"3":["f070lp","g140m",3,"plane",[0.19286696191913938,0.00011037852512647139,-6.214161203852778e-08,0.001660595608912655,-2.10358968515878e-08,5.37348926690177e-08],0,"plane",null,null]},"f070lp/g140h":{"0":["f070lp","g140h",0,"plane",[0.8704513635454606,0.00011401618631053966,-4.825305198954856e-08,0.0006188290179110325,-4.854166537141269e-09,2.7844418968570438e-08],2047,"plane",[0.9072830086531138,0.00011486718408400213,-4.8964356925271616e-08,0.000618824708419541,-4.8494488736396755e-09,2.7850724458747013e-08],0],"1":["f070lp","g140h",1,"plane",[0.8943108407461449,9.10780169158456e-05,-5.2943511605391104e-08,0.0006253397832630373,-4.942216881641644e-09,2.1791685876789906e-08],2047,"plane",[0.9313062129629033,9.15814816090077e-05,-5.352227971433415e-08,0.0006253379472595988,-4.9403143228000706e-09,2.1795037836692067e-08],0],"2":["f070lp","g140h",2,"plane",[0.6601825350888966,0.0001157566560659309,-4.6100927876075533e-08,0.0006143572340587655,-9.634832891950315e-09,2.6709829387383597e-08],0,"plane",[1.1849656918335256,0.00012784714130433363,-5.3680113895075823e-08,0.0006140048230393931,-8.180680594366127e-09,2.6988385873691678e-08],0],"3":["f070lp","g140h",3,"plane",[0.6854075216017442,9.438915245644628e-05,-5.028517039206708e-08,0.0006206082533017142,-9.787849944352595e-09,2.1066012954804478e-08],0,"plane",[1.212643178516359,0.0001017896203743286,-5.6235955965585674e-08,0.0006201997656157091,-8.0443962944308e-09,2.2063493431537067e-08],0]},"f100lp/g140m":{"0":["f100lp","g140m",0,"plane",[0.7201806547553266,0.00012662614318625204,-5.965617498505793e-08,0.0016447196380341648,-5.163046617996719e-09,7.24926292156112e-08],2047,"plane",[0.8185534913491898,0.0001285852897719827,-6.020084540098274e-08,0.0016442107046458515,-4.2580685713259325e-09,7.278860867761521e-08],0],"1":["f100lp","g140m",1,"plane",[0.7451925209540343,0.00010025946179078382,-6.49083913722159e-08,0.0016613718728864149,-4.564856837489417e-09,5.8117046765181856e-08],2047,"plane",[0.8439787267511666,0.00010156691335802906,-6.58301536989699e-08,0.0016609546632568666,-3.722589863999527e-09,5.787185219427382e-08],0],"2":["f100lp","g140m",2,"plane",[1.4598242090172069,0.000160435160044042,-7.051260483755856e-08,0.0016398569138824795,-1.3349169287708508e-08,7.23220920871266e-08],2047,"plane",[1.5581289900475943,0.00016257417706778173,-7.156854491131537e-08,0.0016397272035290453,-1.2581844689260358e-08,7.22644239491326e-08],0],"3":["f100lp","g140m",3,"plane",[1.494438926782074,0.00012766594385250527,-7.31531155918175e-08,0.0016565253471707234,-1.3192124343446889e-08,5.829581246986932e-08],2047,"plane",[1.5931839863613328,0.00012882457443928944,-7.368257395256152e-08,0.0016563589402038615,-1.2305259138120749e-08,5.859983557351686e-08],0]},"f170lp/g235h":{"0":["f170lp","g235h",0,"plane",[1.457686600379813,0.00019192943240302647,-8.366827013032015e-08,0.0010398995743257202,-9.909997084262027e-09,4.560089537530807e-08],2047,"plane",[2.321313177996981,0.00021298434730077095,-9.850569001509903e-08,0.0010388268782627768,-8.013051429275017e-09,4.6669530750817267e-08],2047],"1":["f170lp","g235h",1,"plane",[1.4977637748274657,0.00015284395343599883,-8.965273912246623e-08,0.0010504274900218172,-9.5515000267825e-09,3.664793276211475e-08],2047,"plane",[2.3655525237051074,0.00016598216960545545,-1.0217076081070185e-07,0.0010497734748786103,-8.217586431360743e-09,3.6513996463558875e-08],2047],"2":["f170lp","g235h",2,"plane",[1.9239931790442277,0.00021330420618739638,-9.098507043256483e-08,0.0010312330355322391,-1.5639864391744145e-08,4.4832704078550216e-08],2047,"plane",[1.985825478942713,0.00021473235217309502,-9.217775708499895e-08,0.001031235956168613,-1.5632058149499495e-08,4.4819944230374806e-08],0],"3":["f170lp","g235h",3,"plane",[1.970106595056226,0.0001704502886276429,-9.642205925939663e-08,0.0010418145700379217,-1.6209747908694897e-08,3.546529426492036e-08],2047,"plane",[2.0322136291952817,0.00017129342038220706,-9.739437038246571e-08,0.0010418161802118052,-1.6206436351494215e-08,3.545816967033769e-08],0]}},"ranges":{"f170lp/g235m":[1.659999966621399,3.1700000762939453],"f290lp/g395h":[2.869999885559082,5.269999980926514],"f100lp/g140m":[0.9700000286102295,1.8899999856948853],"f290lp/g395m":[2.869999885559082,5.269999980926514],"f070lp/g140h":[0.699999988079071,1.2699999809265137],"f100lp/g140h":[0.9700000286102295,1.8899999856948853],"f170lp/g235h":[1.659999966621399,3.1700000762939453],"clear/prism":[0.6000000238418579,5.300000190734863],"f070lp/g140m":[0.699999988079071,1.2699999809265137]},"polys":{"g140h":[0.00022992087814096247,4.831729462471143e-05,-7.474170123609409e-05,5.6845396481400664e-05,-2.7453340702967994e-05,7.974612240165758e-06,-1.1871400174148348e-06],"g140m":[0.0006368688427772558,5.743718391604887e-06,-6.238897854944688e-06,2.049848608105653e-06,-5.231757106330491e-07,7.085457190976742e-08,-8.299468134076586e-09],"g235h":[0.0005270660569914171,-0.00035047104120475975,0.0004197611321176959,-0.0002649957065090642,9.165167011001871e-05,-1.6567001982874815e-05,1.216823580850287e-06],"g235m":[0.0010682498789808036,5.765667547137288e-06,-3.7380430345811676e-06,7.37809426838539e-07,-1.1354410884594551e-07,9.372185134476645e-09,-6.520982898531964e-10],"g395h":[0.0006472590812501521,5.08480385017259e-05,-2.8280082641649485e-05,7.802544693584461e-06,-1.3573545342595419e-06,1.4028332573189444e-07,-7.272818044195433e-09],"g395m":[0.0017967085349404938,5.4242019036683305e-06,-2.1360118444454315e-06,2.4822552873642857e-07,-2.2710088903958413e-08,1.0873195308934236e-09,-4.6296769769277395e-11]}}''')
_NOMINAL_BANDS = {k.split('/')[1].upper()+'_'+k.split('/')[0].upper():
                  tuple(round(v, 4) for v in a)
                  for k,a in _WAVE_DATA["ranges"].items()}

# Nominal APT range and optional wider extraction windows are distinct.
# Preset values are from msaexp.pipeline_extended.EXTENDED_RANGES (not an
# asserted STScI operations CRDS delivery); see README for provenance.
_EXTENDED_BANDS = {
    "G140M_F070LP":(.60,3.30), "G140H_F070LP":(.60,3.30),
    "G140M_F100LP":(.90,3.30), "G140H_F100LP":(.90,3.30),
    "G235M_F170LP":(1.50,5.30), "G235H_F170LP":(1.50,5.30),
    "G395M_F290LP":(2.60,5.60), "G395H_F290LP":(2.60,5.60),
    "PRISM_CLEAR":_NOMINAL_BANDS["PRISM_CLEAR"],
}
_NOMINAL_BANDS["G140H_F070LP"]=(.81,1.27)  # JDox MOS table
# Actual extraction ranges can be supplied by the user's pipeline reference
# file. The reference's wavelengthrange entries are in meters.
def read_wavelengthrange(path):
    path=Path(path)
    if path.suffix.lower()==".json":
        raw=json.loads(path.read_text())
        if not isinstance(raw,dict):raise ValueError("Expected JSON mapping of grating_filter to [min_um,max_um]")
        items=list(raw.items())
    else:
        try:
            from stdatamodels.jwst.datamodels import WavelengthrangeModel
        except ImportError as e:
            raise ValueError("Reading a CRDS ASDF requires stdatamodels (already installed with jwst); use your pipeline Python environment") from e
        with WavelengthrangeModel(str(path)) as ref:
            if str(ref.meta.instrument.name).upper()!="NIRSPEC":
                raise ValueError("Not a NIRSpec WAVELENGTHRANGE reference file")
            if not (len(ref.waverange_selector)==len(ref.wavelengthrange)==len(ref.order)):
                raise ValueError("Malformed wavelengthrange reference: inconsistent array lengths")
            units=getattr(ref.meta,"wavelength_units",None) or "m"
            if str(units) in ("m","meter","metre"):
                factor=1e6
            else:
                try:
                    from astropy import units as u
                    factor=u.Unit(units).to(u.um)
                except (ImportError,ValueError,TypeError) as e:
                    raise ValueError(f"Unrecognized reference wavelength unit: {units}") from e
            items=[]
            for selector,vals,order in zip(ref.waverange_selector,ref.wavelengthrange,ref.order):
                name=str(selector).upper()
                if not name.endswith("_PRISM") and abs(int(order))!=1:continue
                items.append((name,[float(v)*factor for v in vals]))
    out={}
    for k,v in items:
        k=str(k).upper().replace("/","_").replace("-","_")
        if k not in _NOMINAL_BANDS and "_" in k:k="_".join(reversed(k.split("_")))
        if k not in _NOMINAL_BANDS:continue
        a,b=map(float,v)
        if not (np.isfinite(a) and np.isfinite(b) and 0.25<=a<b<=10):
            raise ValueError(f"Invalid wavelength limits for {k}: {a},{b} μm")
        if k in out and out[k]!=(a,b):raise ValueError(f"Conflicting first-order wavelength ranges for {k}")
        out[k]=(a,b)
    if not out:raise ValueError("No supported first-order NIRSpec grating/filter ranges in reference file")
    return out

def band_key(o):
    return o.grating_filter.strip().upper().replace('/','_').replace('-','_')

def clipped_interval(a,b,band):
    if not np.isfinite(a) or not np.isfinite(b):return None
    a=max(float(a),band[0]); b=min(float(b),band[1])
    return (a,b) if b>a else None

def intervals_union(intervals):
    """Merge touching/overlapping finite non-empty intervals."""
    out=[]
    for a,b in sorted((float(a),float(b)) for a,b in intervals if b>a):
        if out and a<=out[-1][1]+1e-10:
            out[-1]=(out[-1][0],max(out[-1][1],b))
        else:out.append((a,b))
    return out

def intervals_missing(intervals,band):
    x=band[0];out=[]
    for a,b in intervals_union(intervals):
        a=max(a,band[0]);b=min(b,band[1])
        if b<=a:continue
        if a>x:out.append((x,a))
        x=max(x,b)
    if x<band[1]:out.append((x,band[1]))
    return out

def format_interval(a):
    return "—" if a is None else f"{a[0]:.3f}–{a[1]:.3f}"

@dataclass(frozen=True)
class DetectorCoverage:
    band: tuple[float,float]
    nrs1: tuple[float,float]|None
    nrs2: tuple[float,float]|None
    gap: tuple[float,float]|None
    method: str
    @property
    def observed(self):return [a for a in (self.nrs1,self.nrs2) if a is not None]
    @property
    def missing(self):return intervals_missing(self.observed,self.band)

from functools import lru_cache

@lru_cache(maxsize=32768)
def grating_coverage(key,shutter,band=None):
    """Integrate the MSAViz wavelength model along NRS1/NRS2 pixels.

    Uses the 1-based APT q,d,s shutter center. The MSAViz 2-D initial
    wavelength polynomial is evaluated at (s-1,d-1). The derivative
    d(lambda)/d(pixel) is the degree-6 least squares fit to the published
    dispersion FITS reference. We evaluate the first/last detector pixel
    centers and clip to the selected extraction window; no ray-trace extrapolation
    through the mask-plane overlap guides is performed.
    """
    from scipy.integrate import odeint,ODEintWarning
    import warnings
    gr,filt=key.lower().split('_',1); source=f"{filt}/{gr}"
    if source not in _WAVE_DATA["edges"]:
        raise ValueError(f"No bundled grating model for {key}; load APT Target Info or a vMPT cutoff table")
    q,d,s=triple(shutter_text(shutter))
    band=_NOMINAL_BANDS[key] if band is None else band
    v=_WAVE_DATA["edges"][source][str(q-1)]
    proxy=False
    coeffs=_WAVE_DATA["polys"][gr]
    poly=np.polynomial.Polynomial(coeffs)
    det=[]
    for i in (4,7):
        params,pix=v[i:i+2]
        # F070LP ground references omit NRS2 for Q3/4 because the
        # nominal first-order band doesn't reach it. For a wider range,
        # use the same-grating F100LP edge fit as an explicitly labelled
        # approximation (filter-dependent shifts are not exactly zero).
        if pix is None and key=="G140M_F070LP" and band!=_NOMINAL_BANDS[key]:
            params,pix=_WAVE_DATA["edges"]["f100lp/g140m"][str(q-1)][i:i+2]
            proxy=True
        if pix is None:
            det.append(None);continue
        x,y=s-1,d-1
        p=params
        start=p[0]+p[1]*x+p[2]*x*x+p[3]*y+p[4]*y*y+p[5]*x*y
        with warnings.catch_warnings():
            warnings.simplefilter("error",ODEintWarning)
            try:
                end=float(odeint(lambda w,t:poly(w),[start],[pix,2047-pix],
                                 atol=1e-11,rtol=1e-9,mxstep=5000)[-1,0])
            except ODEintWarning as e:
                raise ValueError(f"Dispersion integration did not converge for {key}, shutter {shutter}; use APT Target Info") from e
        if not np.isfinite(end) or (pix==0 and end<=start) or (pix==2047 and end>=start):
            raise ValueError(f"Nonmonotonic dispersion calculation for {key}, shutter {shutter}")
        det.append(tuple(sorted((start,end))))
    # Gap is between the right edge of NRS1 and left edge of NRS2;
    # it may intersect the selected band even if one detector has no coverage.
    gap=clipped_interval(det[0][1],det[1][0],band) if all(v is not None for v in det) else None
    intervals=[clipped_interval(*x,band) if x is not None else None for x in det]
    return DetectorCoverage(band,*intervals,gap,"STScI MSAViz ground-model estimate"+(" (NRS2 F100LP proxy)" if proxy else ""))

class WavelengthModel:
    """Optional vMPT pixel-model NPZ enables PRISM and alternative models."""
    def __init__(self,table=None,mode="nominal",reference=None):
        self.mode=mode
        self.reference=Path(reference) if reference else None
        self.reference_bands=read_wavelengthrange(self.reference) if self.reference else {}
        self.table=Path(table) if table else None
        self._grids={}
        if self.table is not None:
            if not self.table.is_file():raise ValueError(f"Wavelength table not found: {self.table}")
            with np.load(self.table,allow_pickle=False) as z:self.keys=set(z.files)
        else:self.keys=set()
    @property
    def range_label(self):
        return {"nominal":"Nominal APT", "extended":"Extended (msaexp preset)",
                "crds":f"Reference: {self.reference.name}" if self.reference else "Reference file not loaded"}[self.mode]
    def band(self,key):
        if key not in _NOMINAL_BANDS:raise ValueError(f"Unsupported disperser/filter {key}")
        if self.mode=="nominal":return _NOMINAL_BANDS[key]
        if self.mode=="extended":return _EXTENDED_BANDS[key]
        if self.mode=="crds":
            if key not in self.reference_bands:raise ValueError(f"No range for {key} in selected wavelength reference")
            return self.reference_bands[key]
        raise ValueError("Unknown wavelength-range mode")
    def coverage(self,key,shutter):
        if key not in _NOMINAL_BANDS:raise ValueError(f"Unsupported or multiple disperser/filter setting: {key!r}")
        qq,dd,ss=triple(shutter_text(shutter))
        band=self.band(key)
        fields=[f"{key}_{stem}" for stem in ("nrs1_lo","nrs1_hi","nrs2_lo","nrs2_hi")]
        # vMPT cutoffs are nominally clipped: don't treat the absence of
        # an extended interval as physical noncoverage. Use raw grating
        # model instead. PRISM needs an explicitly valid raw model.
        if band==_NOMINAL_BANDS[key] and all(k in self.keys for k in fields):
            if key not in self._grids:
                with np.load(self.table,allow_pickle=False) as z:
                    arr=[np.asarray(z[k]) for k in fields]
                if any(a.shape!=(4,171,365) for a in arr):raise ValueError("Invalid vMPT wavelength array dimensions")
                self._grids[key]=arr
            a,b,c,d=(float(x[qq-1,ss-1,dd-1]) for x in self._grids[key])
            n1=clipped_interval(a,b,band);n2=clipped_interval(c,d,band)
            # Tables are already clipped to the nominal band; a gap cannot
            # be reliably localized if there is no coverage on one detector.
            gap=clipped_interval(b,c,band) if n1 and n2 else None
            return DetectorCoverage(band,n1,n2,gap,f"vMPT table {self.table.name}")
        if key=="PRISM_CLEAR":
            raise ValueError("PRISM requires nominal APT Target Info CSV or a nominal vMPT cutoff table; extended PRISM geometry is not bundled")
        pred=grating_coverage(key,shutter,band)
        return DetectorCoverage(pred.band,pred.nrs1,pred.nrs2,pred.gap,pred.method+"; "+self.range_label)

def apt_detector_bounds(lo,hi,band):
    """Decode JDox APT Target Info wavelength edge sentinel values.
    -1 blue end right of specified edge; -2 red end left of specified edge.
    (-1,-1) or (-2,-2) => spectrum is entirely off that detector.
    (-1,-2) => whole nominal band on that detector.
    """
    if lo not in (-1,-2) and (not np.isfinite(lo) or lo<=0):
        raise ValueError("Invalid APT minimum wavelength")
    if hi not in (-1,-2) and (not np.isfinite(hi) or hi<=0):
        raise ValueError("Invalid APT maximum wavelength")
    if lo==-2 or hi==-1:return None
    return clipped_interval(band[0] if lo==-1 else lo,band[1] if hi==-2 else hi,band)

def apt_cutoff_coverage(key,values):
    band=_NOMINAL_BANDS[key]
    a,b,c,d=map(float,values)
    n1=apt_detector_bounds(a,b,band)
    n2=apt_detector_bounds(c,d,band)
    # Resolve an internal (or band-edge-intersecting) gap from the facing
    # detector edges and sentinel codes, not from all missing wavelengths.
    gap=None
    if b>0 and c>0:gap=clipped_interval(b,c,band)
    elif b==-1 and c>0 and n2:gap=clipped_interval(band[0],c,band)
    elif b>0 and c==-2 and n1:gap=clipped_interval(b,band[1],band)
    return DetectorCoverage(band,n1,n2,gap,"APT Target Info")

@dataclass(frozen=True)
class AptCoverageEntry:
    source_id: str
    shutter: Shutter
    exposure: str
    prediction: DetectorCoverage

def load_apt_target_info(path,o,c):
    """Load science rows from an APT Target Info CSV for the chosen config.
    Reject a mismatched file by IDs, source coordinates, PA and original
    commanded shutters. Ignore contaminants/MSATA. Original plan only.
    """
    path=Path(path)
    key=band_key(o)
    if key not in _NOMINAL_BANDS:raise ValueError(f"Unsupported disperser/filter: {key}")
    match=re.search(r"(?:^|[-_])obs0*(\d+)(?:[-_]|$)",path.name,re.I)
    if match and int(match.group(1))!=int(o.number):
        raise ValueError(f"{path.name}: observation number does not match Obs {o.number}")
    match=re.search(r"(G\d{3}[MH]|PRISM)[-_](F\d{3}LP|CLEAR)",path.name,re.I)
    if match and "_".join(match.groups()).upper()!=key:
        raise ValueError(f"{path.name}: disperser/filter differs from {key}")
    need={"ID","Source RA (Degrees)","Source Dec (Degrees)","Source Type",
          "Quadrant","Column (Disp)","Row (Spat)","NRS1 Min Wave","NRS1 Max Wave","NRS2 Min Wave","NRS2 Max Wave"}
    out={}
    with path.open(newline="",encoding="utf-8-sig") as fp:
        rdr=csv.DictReader(fp,skipinitialspace=True)
        if rdr.fieldnames is None or not need.issubset({n.strip() for n in rdr.fieldnames}):
            raise ValueError(f"{path.name}: not a science APT MSA Target Info CSV (expected Column (Disp) / Row (Spat) and wavelength columns)")
        for row in rdr:
            row={k.strip():str(v).strip() if v is not None else "" for k,v in row.items() if k}
            if row["Source Type"].lower() not in ("primary","filler"):continue
            sid=row["ID"]
            if sid not in c.targets or sid not in o.cat.rows:
                raise ValueError(f"{path.name}: science ID {sid} not allocated in selected {c.name}; wrong/stale export")
            sh=triple(",".join(row[k] for k in ("Quadrant","Column (Disp)","Row (Spat)")))
            if sh not in c.original:
                raise ValueError(f"{path.name}: source {sid} shutter {sh} not commanded in selected {c.name}; wrong/stale export")
            cat=o.cat.rows[sid]
            off=offset(float(row["Source RA (Degrees)"]),float(row["Source Dec (Degrees)"]),
                       (float(cat["RA"]),float(cat["DEC"])))
            dist=float(np.hypot(*off))
            if not np.isfinite(dist) or dist>.10:raise ValueError(f"{path.name}: source {sid} sky position does not match APTX")
            if row.get("Aperture PA (Degrees)"):
                dp=abs((float(row["Aperture PA (Degrees)"])-o.pa+180)%360-180)
                if not np.isfinite(dp) or dp>.05:raise ValueError(f"{path.name}: aperture PA does not match APTX")
            if sid in out:raise ValueError(f"{path.name}: duplicate science source {sid}; select one exposure per file")
            pred=apt_cutoff_coverage(key,[row[k] for k in ("NRS1 Min Wave","NRS1 Max Wave","NRS2 Min Wave","NRS2 Max Wave")])
            out[sid]=AptCoverageEntry(sid,sh,path.name,pred)
    if not out:raise ValueError(f"{path.name}: no matching primary/filler science sources")
    return out

@dataclass(frozen=True)
class ShutterAssociation:
    shutter: Shutter
    group: tuple[Shutter,...]
    residual: float
    margin: float
    note: str

def source_shutter(o,c,sid,geom=None):
    """Infer a source shutter from the saved XML and fitted display geometry.
    No exact ID↔shutter table is stored in the active XML. Reject uncertain
    cross-slitlet/dispersion-column matches; permit nearest spatial row
    within a matched group with a clearly marked approximation.
    """
    if sid not in c.targets or sid not in o.cat.rows:raise ValueError("source is not assigned in this configuration")
    if not c.points or not c.original:raise ValueError("no saved pointing or commanded shutters")
    g=geom or geometry_for(o,c)
    r=o.cat.rows[sid];xy=g.sky_to_mask(float(r["RA"]),float(r["DEC"]))
    groups=[tuple(sorted(set(grp)&c.original)) for grp in c.slitlets if set(grp)&c.original]
    if not groups:raise ValueError("no matched saved slitlet groups")
    distances=[];nearest=[]
    for grp in groups:
        delta=np.linalg.norm(mask_xy(*np.array(grp).T)-xy,axis=1)
        i=int(np.argmin(delta));nearest.append(grp[i]);distances.append(float(delta[i]))
    j=int(np.argmin(distances));sh=nearest[j];res=distances[j]
    # Distinct possible dispersion columns matter more than spatial rows.
    alternatives=[dist for i,dist in enumerate(distances) if i!=j and nearest[i][:2]!=sh[:2]]
    margin=min(alternatives,default=float("inf"))-res
    if res>1.0 or margin<.20:
        raise ValueError(f"uncertain source-to-shutter association (residual {res:.2f}″, competing-column margin {margin:.2f}″); use APT Target Info")
    group=tuple(v for v in groups[j] if v[:2]==sh[:2])
    # Identify merged/shared slitlet candidates rather than pretending rows
    # uniquely represent the source's sequence of nods.
    xy_group=mask_xy(*np.array(group).T)
    matched=sum(1 for k in c.targets if k!=sid and k in o.cat.rows and
                float(np.min(np.linalg.norm(xy_group-g.sky_to_mask(float(o.cat.rows[k]["RA"]),
                  float(o.cat.rows[k]["DEC"])),axis=1)))<.45)
    note=f"inferred shutter, {res:.2f}″ nearest-center residual"
    if matched:note+="; another source near this group"
    return ShutterAssociation(sh,group,res,margin,note)

@dataclass(frozen=True)
class CoverageRow:
    config: str
    label: str
    shutter: Shutter|None
    prediction: DetectorCoverage|None
    status: str
    details: str
    representative: bool=True

def source_coverage(o,sid,model=None,config=None,geometries=None,apt_rows=None,expand=False):
    """Selected source, all or selected active configurations. Exact APT
    imports take precedence over approximate source associations. Results
    always refer to saved plan, not unvalidated draft edits."""
    sid=str(sid)
    if sid not in o.cat.rows:raise ValueError(f"Source ID {sid} is not in the observation catalog")
    model=model or WavelengthModel();apt_rows=apt_rows or {};geometries=geometries or {}
    key=band_key(o)
    if key not in _NOMINAL_BANDS:raise ValueError(f"Unsupported disperser/filter {key}")
    model.band(key)
    if config is not None and config not in o.configs:raise ValueError("unknown configuration")
    results=[]
    for cname,c in o.configs.items():
        if config is not None and cname!=config:continue
        if sid not in c.targets:
            results.append(CoverageRow(cname,cname,None,None,"not_assigned","Source not assigned in saved active XML"));continue
        exact=[e[sid] for e in apt_rows.get(cname,[]) if sid in e]
        draft="; draft mask changed (saved coverage only)" if c.current!=c.original else ""
        if exact:
            for i,e in enumerate(exact,1):
                detail=e.exposure+draft
                if e.shutter not in c.current:detail+="; target shutter closed in draft"
                if model.band(key)==_NOMINAL_BANDS[key]:
                    results.append(CoverageRow(cname,f"{cname} · exposure {i}",e.shutter,e.prediction,"apt",detail))
                else:
                    # APT cutoffs contain nominal-band sentinel values,
                    # not the true detector edges outside that band.
                    # Keep exact APT source/shutter identity but calculate
                    # raw detector bounds afresh for the selected range.
                    try:
                        pred=model.coverage(key,e.shutter)
                        results.append(CoverageRow(cname,f"{cname} · exposure {i}",e.shutter,pred,"apt_shutter_model",detail+"; APT shutter, model wavelength edges"))
                    except (ValueError,KeyError) as err:
                        results.append(CoverageRow(cname,f"{cname} · exposure {i}",e.shutter,None,"unavailable",detail+"; "+str(err)))
            continue
        try:a=source_shutter(o,c,sid,geometries.get(cname))
        except ValueError as e:
            results.append(CoverageRow(cname,cname,None,None,"uncertain",str(e)+draft));continue
        positions=[a.shutter]
        if expand:
            positions.extend(sh for sh in a.group if sh!=a.shutter)
        for sh in positions:
            primary=sh==a.shutter
            label=cname if primary else f"{cname} · other row"
            note=a.note+draft if primary else "Other open row in same saved slitlet; possible position only, not a verified nod"+draft
            if sh not in c.current:note+="; target shutter closed in draft"
            try:pred=model.coverage(key,sh)
            except (ValueError,KeyError) as e:
                results.append(CoverageRow(cname,label,sh,None,"unavailable",str(e)+draft,primary));continue
            results.append(CoverageRow(cname,label,sh,pred,"inferred" if primary else "possible",note,primary))
    return results

def coverage_csv(path,o,sid,rows,model=None):
    with open(path,"w",newline="",encoding="utf-8") as f:
        out=csv.writer(f)
        out.writerow(["observation","source_id","configuration","row","q","d","s","status","model","range_mode","band_min_um","band_max_um","nrs1_min_um","nrs1_max_um","gap_min_um","gap_max_um","nrs2_min_um","nrs2_max_um","details"])
        for r in rows:
            p=r.prediction
            lims=[v for x in (p.nrs1,p.gap,p.nrs2) for v in (x if x is not None else ("",""))] if p else [""]*6
            band=p.band if p else (model.band(band_key(o)) if model else _NOMINAL_BANDS[band_key(o)])
            out.writerow([o.number,sid,r.config,r.label,*(r.shutter or ("","","")),r.status,p.method if p else "",model.range_label if model else ("Nominal APT" if band==_NOMINAL_BANDS[band_key(o)] else "Extended/reference"),*band,*lims,r.details])

def coverage_plot(fig,o,sid,rows,model=None):
    """Per configuration/exposure spectral coverage stripes and union."""
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator
    fig.clear(); ax=fig.add_subplot(111)
    nominal=_NOMINAL_BANDS[band_key(o)]
    band=model.band(band_key(o)) if model else next((r.prediction.band for r in rows if r.prediction),nominal)
    range_label=model.range_label if model else ("Nominal APT" if band==nominal else "Extended/reference")
    # Mark the portion beyond the nominal APT band separately. Solid
    # portions represent nominal-band coverage; faded portions are
    # additional detector coverage, NOT an assurance of calibration.
    extended=band[0]<nominal[0] or band[1]>nominal[1]
    colors={"NRS1":"#386cb0","NRS2":"#079585","Detector gap":"#dc716d","Outside coverage":"#d9dfe4"}
    usable=[r for r in rows if r.prediction is not None]
    reps=[r for r in usable if r.representative]
    union=intervals_union(x for r in reps for x in r.prediction.observed)
    def stripe(y,a,color,height=.50):
        for l,h in ((band[0],nominal[0]),nominal,(nominal[1],band[1])):
            b=clipped_interval(a[0],a[1],(max(l,band[0]),min(h,band[1])))
            if b:
                inside=l==nominal[0] and h==nominal[1]
                ax.barh(y,b[1]-b[0],left=b[0],height=height,color=color,
                        edgecolor="none",alpha=1 if inside else .48)
    yy=np.arange(len(rows),0,-1)+.30
    side=[]
    for y,r in zip(yy,rows):
        lab=r.label
        if r.shutter:lab+=f"  Q{r.shutter[0]} ({r.shutter[1]}, {r.shutter[2]})"
        if r.status=="inferred":lab+="  ≈"
        if r.status=="possible":lab+="  ?"
        if r.status=="apt_shutter_model":lab+="  *"
        side.append(lab)
        if r.prediction is None:
            ax.text(np.mean(band),y,{"not_assigned":"Not assigned","uncertain":"Uncertain association — import APT CSV","unavailable":"Wavelength model unavailable"}.get(r.status,r.status),ha="center",va="center",fontsize=8,color="#63707c")
            continue
        p=r.prediction
        ax.barh(y,band[1]-band[0],left=band[0],height=.50,color=colors["Outside coverage"],edgecolor="none")
        if p.gap:
            ax.barh(y,p.gap[1]-p.gap[0],left=p.gap[0],height=.50,color=colors["Detector gap"],edgecolor="none",linewidth=0)
        for lab,a in (("NRS1",p.nrs1),("NRS2",p.nrs2)):
            if a:
                stripe(y,a,colors[lab])
                inside=clipped_interval(*a,nominal)
                if inside and inside[1]-inside[0]>.085*(band[1]-band[0]):
                    ax.text(np.mean(inside),y,lab,ha="center",va="center",fontsize=8,color="white",weight="bold")
        # Put exact numerical gap limits above the red band, avoiding cramped
        # in-band labels on narrow grating gaps.
        if p.gap and p.gap[1]-p.gap[0]>.015*(band[1]-band[0]):
            ax.text(np.mean(p.gap),y+.32,format_interval(p.gap),ha="center",va="bottom",fontsize=7.8,color="#a74343")
    if reps:
        ax.barh(.15,band[1]-band[0],left=band[0],height=.45,color=colors["Outside coverage"],edgecolor="none")
        for a,b in union:stripe(.15,(a,b),"#44596e",.45)
        yy=np.r_[yy,.15];side.append("Combined (representatives)")
    ax.set_yticks(yy,labels=side,fontsize=8)
    ax.set_ylim(-.35,max(yy,default=1)+.85);ax.set_xlim(band)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=8));ax.grid(axis="x",alpha=.21);ax.set_axisbelow(True)
    ax.set_xlabel("Observed wavelength [μm]")
    ax.set_title(f"Obs {o.number} · Source {sid} · {band_key(o).replace('_','/')}\n{range_label}  ({band[0]:.2f}–{band[1]:.2f} μm)",loc="left",fontsize=11,pad=12)
    if extended:
        for edge in nominal:
            if band[0]<edge<band[1]:
                ax.axvline(edge,color="#536476",ls="--",lw=.8,alpha=.8,zorder=4)
    ax.spines[["right","top","left"]].set_visible(False);ax.tick_params(axis="y",length=0)
    handles=[Patch(facecolor=v,label=k) for k,v in colors.items()]
    if reps:handles.append(Patch(facecolor="#44596e",label="Combined coverage"))
    if extended:handles.append(Patch(facecolor="#079585",alpha=.48,label="Beyond nominal band"))
    ax.legend(handles=handles,loc="upper center",bbox_to_anchor=(.5,-.14),ncol=3,fontsize=8,frameon=False)
    fig.subplots_adjust(left=.29,right=.97,top=.85,bottom=.27)
    kinds=set(r.prediction.method for r in usable)
    note=("; ".join(sorted(kinds)) if kinds else "No available wavelength prediction")
    notes=[]
    if any(r.status=="inferred" for r in rows):notes.append("≈ inferred source-to-shutter assignment; saved first pointing")
    if any(r.status=="apt_shutter_model" for r in rows):notes.append("* APT shutter; modeled edges")
    if any(r.status=="possible" for r in rows):notes.append("? alternative slitlet rows, not verified nods; excluded from combined")
    if any("draft mask changed" in r.details for r in rows):notes.append("Saved plan, not validated draft")
    footer=note+". "+(" | ".join(notes))+("\nGeometric first-order coverage only. Beyond nominal: throughput/calibration may be limited; higher orders may contaminate." if extended else
             "\nNominal first-order filter band; not a throughput, contamination, or exposure-time calculation.")
    fig.text(.015,.012,footer,fontsize=7.0,color="#455361",wrap=True)
    return ax

def coverage_summary(rows):
    lines=[]
    for r in rows:
        sh=f"Q{r.shutter[0]}, d={r.shutter[1]}, s={r.shutter[2]}" if r.shutter else ""
        if r.prediction:
            p=r.prediction
            lines.append(f"{r.label}  {sh}  | NRS1 {format_interval(p.nrs1)}  | gap {format_interval(p.gap)}  | NRS2 {format_interval(p.nrs2)} μm\n  {r.details}")
        else:lines.append(f"{r.label}: {r.details}")
    reps=[r for r in rows if r.prediction and r.representative]
    if reps:
        missing=intervals_missing([x for r in reps for x in r.prediction.observed],reps[0].prediction.band)
        lines.append("Combined missing (shown representative rows): "+(", ".join(format_interval(x) for x in missing)+" μm" if missing else "none within selected wavelength window"))
    return "\n".join(lines)


def diagnostics(project,outdir,only=None,coords="sky",overlays=None):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    out=Path(outdir);out.mkdir(parents=True,exist_ok=True)
    report=project.report()
    if overlays is not None:
        report+="\nOVERLAY PROVENANCE\n"
        for o in project.obs.values():
            if only is not None and o.number!=only:continue
            report+=f"Obs {o.number}: {o.grating_filter} | APT offset map {o.spectral_offset_map}, threshold {o.spectral_offset_threshold}\n"
            report+=overlay_note(overlays,o)+"\n"
            for c in o.configs.values():
                a=inferred_open(c); b=overlays.operability.failed_open() if overlays.operability else set()
                report+=f"  {c.name}: {len(a)} APTX-only singletons, {len(a&b)} agree with failed-open reference, {sorted(a-b)} unmatched candidates\n"
    (out/"validation_report.txt").write_text(report,encoding="utf-8")
    with (out/"program_summary.csv").open("w",newline="") as f, (out/"geometry_validation.csv").open("w",newline="") as gf:
        gw=csv.writer(gf);gw.writerow(["observation","configuration","assigned_catalog_ids","nominal_median_arcsec","nominal_within_1arcsec","refined_median_arcsec","refined_within_1arcsec","inside_nominal_quadrants","refinement_accepted"])
        w=csv.writer(f);w.writerow(["observation","label","catalog","configuration","primary_count","filler_count","unique_assigned","open_shutters","slitlet_groups","MSATA_reference_field","plan"])
        for o in project.obs.values():
            if only is not None and o.number!=only:continue
            d=out/f"obs{int(o.number):03d}";d.mkdir(exist_ok=True)
            geom=observation_geometry(o)
            for c in o.configs.values():
                w.writerow([o.number,o.label,o.cat.name,c.name,len(c.primary),len(c.filler),len(c.targets),len(c.original),len(c.slitlets),o.refs,o.plan])
                if c.name in geom:
                    g=geom[c.name]
                    gw.writerow([o.number,c.name,g.n,g.raw_median,g.raw_close,g.median,g.close,g.inside,g.refined])
                for frame in (("sky","msa") if coords=="both" else (coords,)):
                    for mode in ("science","references"):
                        fig=Figure(figsize=(9,9),dpi=130);FigureCanvasAgg(fig)
                        sky_plot(fig,o,c,DEFAULT_BIN,mode,geom,frame,overlays)
                        suffix="_msa" if frame=="msa" else ""
                        fig.savefig(d/f"{c.name}_{mode}{suffix}.png",dpi=150,facecolor="white")
                fig=Figure(figsize=(8,8),dpi=130);FigureCanvasAgg(fig)
                mask_plot(fig,c,o,overlays);fig.savefig(d/f"{c.name}_shutters.png",dpi=150,facecolor="white")
                if overlays is not None and coords in ("msa","both"):
                    fig=Figure(figsize=(9,9),dpi=130);FigureCanvasAgg(fig)
                    mask_overview(fig,o,c,overlays);fig.savefig(d/f"{c.name}_mask_overview.png",dpi=150,facecolor="white")
                with (d/f"{c.name}_targets.csv").open("w",newline="") as f2:
                    cols=o.cat.header
                    w2=csv.writer(f2);w2.writerow(cols+["Assigned_XML","Primary_XML","Filler_XML","F140X_RAPID_photometric_candidate"])
                    for key,r in o.cat.rows.items():w2.writerow([r[h] for h in cols]+[key in c.targets,key in c.primary,key in c.filler,o.cat.eligible(r,DEFAULT_BIN)])
    print(f"Diagnostics saved to {out.resolve()}")

def run_gui(project,coords="sky",overlays=None,only=None,wave_model=None,target_info=None,initial_config=None,finder_fits=None):
    import tkinter as tk
    from tkinter import ttk,messagebox
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg,NavigationToolbar2Tk

    overlays=overlays or OverlayOptions(load_operability())
    wave_model=wave_model or WavelengthModel(mode="extended")
    root=tk.Tk();root.title("MSA Planner · APTX diagnostics and draft editor");root.geometry("1300x850")
    style=ttk.Style(root)
    if "clam" in style.theme_names():style.theme_use("clam")
    style.configure("TButton",padding=5);style.configure("Title.TLabel",font=("",13,"bold"))
    state={"sky":None,"axes":{},"geom":{},"selected":None,"target_info":target_info or {},"coverage_rows":[]}
    obsvar=tk.StringVar(value=only or next(iter(project.obs)));cfgvar=tk.StringVar();binvar=tk.StringVar(value=DEFAULT_BIN)
    op=tk.StringVar(value="open");span=tk.StringVar(value="3");mode=tk.StringVar(value="science")
    coordvar=tk.StringVar(value="msa" if coords=="msa" else "sky")
    sid=tk.StringVar();weight=tk.StringVar();ref=tk.BooleanVar();mag=tk.StringVar();message=tk.StringVar(value="Ready")
    qv=tk.StringVar(value="1");dv=tk.StringVar(value="1");sv=tk.StringVar(value="2")
    info=tk.StringVar()
    def current():
        o=project.obs[obsvar.get()];return o,o.configs[cfgvar.get()]
    def action(fn):
        try:fn()
        except Exception as e:messagebox.showerror("MSA Planner",str(e),parent=root)
    toolbar=ttk.Frame(root,padding=(10,8));toolbar.pack(fill="x")
    ttk.Label(toolbar,text=project.path.name,style="Title.TLabel").pack(side="left",padx=(0,20))
    ttk.Label(toolbar,text="Observation").pack(side="left")
    ob=ttk.Combobox(toolbar,textvariable=obsvar,values=list(project.obs),state="readonly",width=5);ob.pack(side="left",padx=5)
    ttk.Label(toolbar,text="Configuration").pack(side="left")
    cb=ttk.Combobox(toolbar,textvariable=cfgvar,state="readonly",width=6);cb.pack(side="left",padx=5)
    ttk.Label(toolbar,text="TA bin").pack(side="left",padx=(12,3))
    bb=ttk.Combobox(toolbar,textvariable=binvar,values=list(BINS),state="readonly",width=24);bb.pack(side="left")
    ttk.Label(toolbar,text="Coordinates").pack(side="left",padx=(12,3))
    coordbox=ttk.Combobox(toolbar,textvariable=coordvar,values=["sky","msa"],state="readonly",width=6);coordbox.pack(side="left")
    overlaybar=ttk.Frame(root,padding=(10,0,10,5));overlaybar.pack(fill="x")
    failedvar=tk.BooleanVar(value=overlays.failures);tracevar=tk.BooleanVar(value=overlays.traces)
    fixedvar=tk.BooleanVar(value=overlays.fixed_slits);dispvar=tk.BooleanVar(value=overlays.dispersion)
    def refresh_layers():
        overlays.failures=failedvar.get();overlays.traces=tracevar.get()
        overlays.fixed_slits=fixedvar.get();overlays.dispersion=dispvar.get();redraw()
    def choose_operability():
        path=file_dialog("askopenfilename",parent=root,title="Load operability map",filetypes=[("APT CSV or CRDS JSON","*.csv *.json"),("All","*")])
        if path:
            overlays.operability=load_operability(path,project);redraw()
            message.set(overlays.operability.source)
    for label,v in [("Failed shutters",failedvar),("Overlap guides",tracevar),("Fixed slits / IFU",fixedvar),("Dispersion arrow",dispvar)]:
        ttk.Checkbutton(overlaybar,text=label,variable=v,command=refresh_layers).pack(side="left",padx=5)
    ttk.Button(overlaybar,text="Load operability…",command=lambda:action(choose_operability)).pack(side="left",padx=5)
    pane=ttk.Panedwindow(root,orient="horizontal");pane.pack(fill="both",expand=True,padx=10,pady=(0,5))
    left=ttk.Frame(pane);right=ttk.Frame(pane,padding=8);pane.add(left,weight=4);pane.add(right,weight=1)
    nb=ttk.Notebook(left);nb.pack(fill="both",expand=True)
    skyframe=ttk.Frame(nb);maskframe=ttk.Frame(nb);overviewframe=ttk.Frame(nb);coverageframe=ttk.Frame(nb)
    msataframe=ttk.Frame(nb);finderframe=ttk.Frame(nb)
    nb.add(skyframe,text="Targets");nb.add(overviewframe,text="Mask overview");nb.add(maskframe,text="Shutter editor");nb.add(coverageframe,text="Wavelength coverage");nb.add(msataframe,text="MSATA optimizer");nb.add(finderframe,text="Reference finder")
    target_image_bar=ttk.Frame(skyframe,padding=5);target_image_bar.pack(fill="x")
    ttk.Button(target_image_bar,text="Load FITS…",command=lambda:action(choose_shared_image)).pack(side="left")
    ttk.Button(target_image_bar,text="Source cutout…",command=lambda:action(show_selected_cutout)).pack(side="left",padx=5)
    ttk.Label(target_image_bar,text="Select any source on the map or enter its catalog ID.").pack(side="left",padx=5)
    sf=Figure(figsize=(7,6));sc=FigureCanvasTkAgg(sf,master=skyframe);st=NavigationToolbar2Tk(sc,skyframe,pack_toolbar=False);st.update();st.pack(side="bottom",fill="x");sc.get_tk_widget().pack(fill="both",expand=True)
    mf=Figure(figsize=(8,6));mc=FigureCanvasTkAgg(mf,master=maskframe);mt=NavigationToolbar2Tk(mc,maskframe,pack_toolbar=False);mt.update();mt.pack(side="bottom",fill="x");mc.get_tk_widget().pack(fill="both",expand=True)
    of=Figure(figsize=(8,7));oc=FigureCanvasTkAgg(of,master=overviewframe);ot=NavigationToolbar2Tk(oc,overviewframe,pack_toolbar=False);ot.update();ot.pack(side="bottom",fill="x");oc.get_tk_widget().pack(fill="both",expand=True)
    covbar=ttk.Frame(coverageframe,padding=5);covbar.pack(fill="x")
    allcfg=tk.BooleanVar(value=True);expandvar=tk.BooleanVar(value=False)
    ttk.Label(covbar,text="Source ID").pack(side="left")
    coventry=ttk.Entry(covbar,textvariable=sid,width=14);coventry.pack(side="left",padx=5)
    def show_coverage():
        select_id()
        nb.select(coverageframe)
    def choose_target_info():
        o,c=current()
        paths=file_dialog("askopenfilenames",parent=root,title=f"APT MSA Target Info — Obs {o.number}, {c.name}",
                                          filetypes=[("Target Info CSV","*.csv"),("All","*")])
        if not paths:return
        parsed=[load_apt_target_info(path,o,c) for path in paths]
        # Replace the chosen configuration's imports as a set, preventing
        # accidental duplicates when the same files are loaded again.
        state["target_info"].setdefault(o.number,{})[c.name]=parsed
        message.set(f"Loaded {len(paths)} validated Target Info exposure file(s) for {c.name}.")
        redraw_coverage()
    def save_coverage():
        o,c=current()
        if not state["coverage_rows"]:raise ValueError("Select a source and plot coverage first")
        path=file_dialog("asksaveasfilename",parent=root,defaultextension=".csv",
               initialfile=f"obs{o.number}_source_{state['selected']}_coverage.csv",filetypes=[("CSV","*.csv")])
        if path:
            coverage_csv(path,o,state["selected"],state["coverage_rows"],wave_model)
            message.set(f"Saved coverage table: {path}")
    ttk.Button(covbar,text="Plot",command=lambda:action(show_coverage)).pack(side="left")
    ttk.Checkbutton(covbar,text="All configurations",variable=allcfg,command=lambda:action(redraw_coverage)).pack(side="left",padx=5)
    ttk.Checkbutton(covbar,text="Other slitlet rows",variable=expandvar,command=lambda:action(redraw_coverage)).pack(side="left",padx=5)
    covbar2=ttk.Frame(coverageframe,padding=(5,0,5,3));covbar2.pack(fill="x")
    ttk.Button(covbar2,text="Load APT Target Info CSV(s)…",command=lambda:action(choose_target_info)).pack(side="left",padx=5)
    ttk.Button(covbar2,text="Export wavelength CSV…",command=lambda:action(save_coverage)).pack(side="left",padx=5)
    rangebar=ttk.Frame(coverageframe,padding=(5,0,5,3));rangebar.pack(fill="x")
    rangevar=tk.StringVar(value=wave_model.mode)
    ttk.Label(rangebar,text="Wavelength range").pack(side="left",padx=(0,5))
    rangebox=ttk.Combobox(rangebar,textvariable=rangevar,values=["nominal","extended","crds"],state="readonly",width=12)
    rangebox.pack(side="left")
    def select_range(*_):
        wave_model.mode=rangevar.get()
        redraw_coverage()
    rangebox.bind("<<ComboboxSelected>>",lambda e:action(select_range))
    def choose_wavelengthrange():
        path=file_dialog("askopenfilename",parent=root,title="Load NIRSpec WAVELENGTHRANGE reference",
                 filetypes=[("CRDS ASDF or range JSON","*.asdf *.json"),("All","*")])
        if path:
            bands=read_wavelengthrange(path)
            wave_model.reference=Path(path);wave_model.reference_bands=bands
            rangevar.set("crds");select_range()
    ttk.Button(rangebar,text="Load CRDS wavelengthrange…",command=lambda:action(choose_wavelengthrange)).pack(side="left",padx=5)
    range_note=tk.StringVar(value=wave_model.range_label)
    ttk.Label(rangebar,textvariable=range_note,wraplength=350).pack(side="left",padx=5)
    covstatus=tk.StringVar(value="Select a catalog source")
    ttk.Label(covbar2,textvariable=covstatus,wraplength=430).pack(side="left",padx=8)
    wf=Figure(figsize=(9,5));wc=FigureCanvasTkAgg(wf,master=coverageframe)
    wt=NavigationToolbar2Tk(wc,coverageframe,pack_toolbar=False);wt.update()
    wt.pack(side="bottom",fill="x")
    covsummary=tk.Text(coverageframe,height=7,wrap="word",font=("",10),state="disabled")
    covsummary.pack(side="bottom",fill="x",padx=6,pady=4)
    wc.get_tk_widget().pack(fill="both",expand=True)
    def redraw_coverage(*_):
        o,c=current();key=state["selected"]
        state["coverage_rows"]=[]
        imported=state["target_info"].get(o.number,{})
        covstatus.set(f"APT exports loaded: {sum(len(v) for v in imported.values())}")
        range_note.set(wave_model.range_label)
        desc=""
        if key is None or key not in o.cat.rows:
            wf.clear();ax=wf.add_subplot();ax.axis("off")
            ax.text(.5,.5,"Select a catalog source in Targets, or enter its ID above.",ha="center",va="center",fontsize=12,color="#455361")
        else:
            try:
                rows=source_coverage(o,key,wave_model,None if allcfg.get() else c.name,
                                     state["geom"].get(o.number),imported,expandvar.get())
                state["coverage_rows"]=rows
                coverage_plot(wf,o,key,rows,wave_model)
                desc=wave_model.range_label+": "+format_interval(wave_model.band(band_key(o)))+" μm\n"+coverage_summary(rows)
            except (ValueError,KeyError) as e:
                wf.clear();ax=wf.add_subplot();ax.axis("off");desc=str(e)
                ax.text(.5,.5,desc,ha="center",va="center",wrap=True,fontsize=11)
        covsummary.configure(state="normal");covsummary.delete("1.0","end")
        covsummary.insert("1.0",desc);covsummary.configure(state="disabled");wc.draw_idle()
    coventry.bind("<Return>",lambda event:action(show_coverage))
    from msata_optimizer import build_tab
    def after_msata_stage(n):
        message.set(f"Staged {n} reference-only flag changes. Save a new catalog APTX and validate in APT.")
        redraw()
    def save_reference_pool(cat, ids, replace=False, label="approved reference pool"):
        from msata_optimizer import pool_updates, save_reference_aptx
        updates=pool_updates(cat,ids,replace)
        shared=[o.number for o in project.obs.values() if o.cat is cat]
        n_add=sum(updates.values());n_remove=len(updates)-n_add
        if not messagebox.askyesno("Save references to new APTX",
            f"Save {label} to catalog {cat.name}?\n"
            f"Reference flags: {n_add} become true; {n_remove} become false.\n"
            f"Used by observations {', '.join(shared)}. "
            "Other staged catalog edits are also saved. Existing science masks, weights (unless already edited), "
            "and pointing/TA metadata are unchanged. APT must still validate/select acquisition objects."
            + ("\nNo new flag changes are needed; a new copy will still be saved." if not updates else ""),parent=root):return None
        dest=file_dialog("asksaveasfilename",parent=root,defaultextension=".aptx",
            initialdir=str(project.path.parent),initialfile=project.path.stem+"_msata_refs.aptx",
            filetypes=[("APTX","*.aptx")])
        if not dest:return None
        if not Path(dest).suffix:dest+=".aptx"
        out,n=save_reference_aptx(project,cat,dest,ids,replace)
        redraw()
        message.set(f"Saved {out} — {n} new Reference flag changes; science masks verified.")
        messagebox.showinfo("Reference APTX saved",f"Saved: {out}\n{n} new Reference flag changes. "
            "Reopen this copy in APT and verify MSATA selection. Acquisition metadata has not been regenerated.",parent=root)
        return out
    refresh_msata,load_msata_pool=build_tab(msataframe,root,current,lambda:overlays.operability,
        project,after_msata_stage,lambda:nb.select(finderframe),save_reference_pool)
    from reference_finder import build_tab as build_finder
    def send_to_optimizer(ids,point,bin_name,settings):
        nb.select(msataframe)
        load_msata_pool(ids,point,bin_name,settings)
    refresh_finder,load_finder_image,load_shared_image,open_source_cutout=build_finder(finderframe,root,current,lambda:overlays.operability,send_to_optimizer,save_reference_pool)
    def redraw(*_):
        o,c=current()
        if o.number not in state["geom"]:state["geom"][o.number]=observation_geometry(o)
        state["sky"]=sky_plot(sf,o,c,binvar.get(),mode.get(),state["geom"][o.number],coordvar.get(),overlays)
        if state["selected"] in o.cat.rows:
            ax,xs,ys,keys=state["sky"];i=int(np.flatnonzero(keys==state["selected"])[0]);x,y=xs[i],ys[i]
            ax.scatter(x,y,s=100,facecolors="none",edgecolors="#111111",linewidths=1.5,zorder=10)
        sc.draw_idle();state["axes"]=mask_plot(mf,c,o,overlays);mc.draw_idle()
        mask_overview(of,o,c,overlays);oc.draw_idle()
        redraw_coverage()
        refresh_msata()
        refresh_finder()
        eligible=sum(o.cat.eligible(r,binvar.get()) for r in o.cat.rows.values())
        pending=sum(len(cat.changed) for cat in project.catalogs.values())
        hi={key for key,r in o.cat.rows.items() if finite(r.get("Weight"),0)>=1000}
        info.set(f"{o.label}\n{len(o.cat.rows)} catalog objects\n{len(c.targets)} assigned IDs in {c.name}\n{len(o.target_union())} assigned across observation\n{len(hi-o.target_union())} high-weight IDs unassigned (full catalog)\n{eligible} photometric candidates (full catalog)\nMSATA selection: {o.refs or 'blank'}\nStaged catalog rows: {pending}\nDraft shutters +{len(c.current-c.original)} / −{len(c.original-c.current)}")
        warnings.configure(state="normal");warnings.delete("1.0","end");warnings.insert("1.0","\n\n".join(o.warnings()) or "No parser-level warnings.");warnings.configure(state="disabled")
    def change_obs(*_):
        o=project.obs[obsvar.get()];cb["values"]=list(o.configs);cfgvar.set(next(iter(o.configs)));state["selected"]=None;sid.set("");weight.set("");mag.set("");ref.set(False)
        redraw()
    def change_cfg(*_):redraw()
    def select_id():
        o,c=current();key=sid.get().strip()
        if key not in o.cat.rows:raise ValueError(f"ID {key} not found")
        r=o.cat.rows[key];state["selected"]=key;weight.set(r.get("Weight",""));ref.set(o.cat.ref(r));k=o.cat.mag_key(BINS[binvar.get()][0]);mag.set(r.get(k,"") if k else "")
        message.set(f"ID {key}: RA {r['RA']}, Dec {r['DEC']}; "+("assigned in active config" if key in c.targets else "not assigned in active config"));redraw()
    def choose_shared_image():
        img=load_shared_image()
        if img is not None:message.set(f"Loaded {img.path.name} (HDU {img.index}) for science and reference cutouts.")
    def show_selected_cutout():
        # Resolve the ID in the CURRENT observation, independently of MSATA
        # scans, morphology, magnitude or reference flags.
        o,c=current();key=sid.get().strip()
        if key not in o.cat.rows:raise ValueError(f"Source ID {key!r} not found; select a catalog source")
        if state["selected"]!=key:select_id()
        open_source_cutout(key)
    def click_sky(event):
        if st.mode or event.inaxes is None or state["sky"] is None or event.xdata is None:return
        ax,x,y,keys=state["sky"]
        if event.inaxes!=ax:return
        distances=np.hypot(x-event.xdata,y-event.ydata);i=int(np.argmin(distances))
        if distances[i]>5:return
        sid.set(keys[i]);action(select_id)
        if event.dblclick:action(show_selected_cutout)
    def save_source():
        o,_=current()
        if state["selected"]!=sid.get().strip():raise ValueError("First select the source using Find")
        o.cat.edit(state["selected"],weight.get(),ref.get(),mag.get().strip() or None,BINS[binvar.get()][0])
        message.set("Catalog edit staged. Regenerate affected plans and MSATA selection in APT after saving.")
        redraw()
    def change_shutter():
        _,c=current()
        q,d,s=int(qv.get()),int(dv.get()),int(sv.get());n=int(span.get())
        proposed={triple(f"{q},{d},{k}") for k in range(s-n//2,s+n//2+1)}
        if overlays.operability is not None and any(overlays.operability.status(sh) for sh in proposed):
            raise ValueError("Selected edit includes a shutter unavailable in the loaded reference; verify against current APT CSV.")
        if proposed & inferred_open(c):raise ValueError("Selected edit includes an APTX-only failed-open candidate; verify in APT.")
        c.change(q,d,s,op.get(),n)
        message.set("Draft mask changed; no source assignments or validation recomputed.");redraw()
    def click_mask(event):
        if mt.mode or event.inaxes not in state["axes"] or event.xdata is None:return
        qv.set(str(state["axes"][event.inaxes]));dv.set(str(int(round(event.xdata))));sv.set(str(int(round(event.ydata))))
        message.set("Shutter selected; inspect indices and click Apply draft edit.")
    def undo():
        _,c=current();c.undo();redraw()
    def reset():
        _,c=current();c.reset();redraw()
    def save_apt():
        if not any(cat.changed for cat in project.catalogs.values()):
            messagebox.showinfo("No staged catalog edits", "Finder approvals and optimizer results are previews, not catalog edits. Use Save references APTX in either tab, or stage a source edit first.",parent=root)
            return
        if not messagebox.askyesno("Catalog-only APTX","Save catalog weight/reference/magnitude edits to a NEW APTX? Draft shutters are NOT included. Replan and validate the modified catalog in APT.",parent=root):return
        p=file_dialog("asksaveasfilename",parent=root,defaultextension=".aptx",initialfile=project.path.stem+"_catalog_edit.aptx",filetypes=[("APTX","*.aptx")])
        if p:project.export_aptx(p);message.set(f"Saved catalog-only APTX: {p}")
    def save_mask():
        o,c=current()
        if not messagebox.askyesno("Draft mask export","Choose the APT Export to CSV file for this exact original active configuration. The draft mask will not contain updated source assignments or validated nod/spectral constraints. Import into APT as a NEW custom configuration and validate.",parent=root):return
        template=file_dialog("askopenfilename",parent=root,title="Original APT mask CSV",filetypes=[("CSV","*.csv"),("All","*")])
        if not template:return
        p=file_dialog("asksaveasfilename",parent=root,defaultextension=".csv",initialfile=f"obs{o.number}_{c.name}_draft.csv")
        if p:export_mask(c,template,p);message.set(f"Saved APT-importable draft CSV: {p}")
    def save_patch():
        o,c=current();p=file_dialog("asksaveasfilename",parent=root,defaultextension=".json",initialfile=f"obs{o.number}_{c.name}_patch.json")
        if p:export_patch(o,c,p);message.set(f"Saved draft edit list: {p}")
    def save_diag():
        p=file_dialog("askdirectory",parent=root,title="Select diagnostics directory")
        if p:diagnostics(project,p,coords=coordvar.get(),overlays=overlays);message.set(f"Diagnostics saved to {p}")
    ttk.Label(right,text="Observation status",style="Title.TLabel").pack(anchor="w")
    ttk.Label(right,textvariable=info,justify="left",wraplength=340).pack(anchor="w",pady=5)
    ttk.Separator(right).pack(fill="x",pady=7)
    ttk.Label(right,text="Catalog source",style="Title.TLabel").pack(anchor="w")
    row=ttk.Frame(right);row.pack(fill="x",pady=3)
    source_entry=ttk.Entry(row,textvariable=sid,width=13);source_entry.pack(side="left")
    source_entry.bind("<Return>",lambda event:action(select_id))
    ttk.Button(row,text="Find",command=lambda:action(select_id)).pack(side="left",padx=4)
    row=ttk.Frame(right);row.pack(fill="x");ttk.Label(row,text="Weight").pack(side="left");ttk.Entry(row,textvariable=weight,width=10).pack(side="left",padx=5)
    ttk.Checkbutton(right,text="Reference candidate",variable=ref).pack(anchor="w")
    row=ttk.Frame(right);row.pack(fill="x");ttk.Label(row,text="Selected TA-band mag").pack(side="left");ttk.Entry(row,textvariable=mag,width=8).pack(side="left",padx=4)
    sourcebuttons=ttk.Frame(right);sourcebuttons.pack(fill="x",pady=3)
    ttk.Button(sourcebuttons,text="Stage source edit",command=lambda:action(save_source)).pack(side="left",expand=True,fill="x")
    ttk.Button(sourcebuttons,text="Wavelength coverage",command=lambda:action(show_coverage)).pack(side="left",expand=True,fill="x",padx=(4,0))
    ttk.Button(right,text="Source cutout…",command=lambda:action(show_selected_cutout)).pack(fill="x",pady=(0,3))
    row=ttk.Frame(right);row.pack(fill="x");ttk.Radiobutton(row,text="Science",variable=mode,value="science",command=redraw).pack(side="left");ttk.Radiobutton(row,text="MSATA",variable=mode,value="reference",command=redraw).pack(side="left")
    ttk.Separator(right).pack(fill="x",pady=7)
    ttk.Label(right,text="Draft shutter edit",style="Title.TLabel").pack(anchor="w")
    row=ttk.Frame(right);row.pack(fill="x",pady=3)
    for lab,v in [("Q",qv),("d",dv),("s",sv)]:
        ttk.Label(row,text=lab).pack(side="left");ttk.Entry(row,textvariable=v,width=5).pack(side="left",padx=(2,6))
    row=ttk.Frame(right);row.pack(anchor="w")
    ttk.Combobox(row,textvariable=op,values=["open","close"],width=7,state="readonly").pack(side="left")
    ttk.Combobox(row,textvariable=span,values=["1","3","5"],width=4,state="readonly").pack(side="left",padx=5)
    ttk.Label(row,text="shutters, centered").pack(side="left")
    ttk.Button(right,text="Apply draft edit",command=lambda:action(change_shutter)).pack(fill="x",pady=3)
    row=ttk.Frame(right);row.pack(fill="x");ttk.Button(row,text="Undo",command=undo).pack(side="left",expand=True,fill="x");ttk.Button(row,text="Reset",command=reset).pack(side="left",expand=True,fill="x")
    ttk.Separator(right).pack(fill="x",pady=7)
    ttk.Label(right,text="Warnings",style="Title.TLabel").pack(anchor="w")
    warnings=tk.Text(right,height=7,width=38,wrap="word",font=("",9));warnings.pack(fill="both",expand=True)
    bottom=ttk.Frame(root,padding=(10,5));bottom.pack(fill="x")
    for txt,fn in [("Save catalog APTX…",save_apt),("Export mask CSV…",save_mask),("Save draft patch…",save_patch),("Export diagnostics…",save_diag)]:
        ttk.Button(bottom,text=txt,command=lambda fn=fn:action(fn)).pack(side="left",padx=3)
    ttk.Label(root,textvariable=message,wraplength=1200,padding=(10,6)).pack(fill="x")
    def close():
        dirty=any(c.current!=c.original for o in project.obs.values() for c in o.configs.values()) or any(c.changed for c in project.catalogs.values())
        if not dirty or messagebox.askyesno("Close","Staged edits are still in memory. Close the editor?",parent=root):root.destroy()
    root.protocol("WM_DELETE_WINDOW",close)
    ob.bind("<<ComboboxSelected>>",change_obs);cb.bind("<<ComboboxSelected>>",change_cfg)
    def change_bin(*_):
        if state["selected"]:action(select_id)
        else:redraw()
    bb.bind("<<ComboboxSelected>>",change_bin);coordbox.bind("<<ComboboxSelected>>",redraw)
    sc.mpl_connect("button_press_event",click_sky);mc.mpl_connect("button_press_event",click_mask)
    change_obs()
    if initial_config and initial_config in current()[0].configs:cfgvar.set(initial_config);redraw()
    if finder_fits:
        nb.select(finderframe)
        action(lambda:load_finder_image(finder_fits))
    root.mainloop()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aptx",nargs="?",help="APT project")
    parser.add_argument("--report",action="store_true",help="Print parser-level diagnostic report")
    parser.add_argument("--diagnostics",metavar="DIRECTORY",help="Export PNG/CSV/text diagnostics (no GUI)")
    parser.add_argument("--obs",help="Limit diagnostic figures to observation number")
    parser.add_argument("--catalog-map",action="append",default=[],metavar="OBS=CATALOG",
                        help="Explicitly map an unresolved candidate-set alias to an embedded parent catalog (repeat per observation)")
    parser.add_argument("--coords",choices=["sky","msa","both"],default="sky",help="Plot in sky offsets, APT-aligned nominal MSA coordinates, or both (batch export)")
    parser.add_argument("--msa-coords",dest="coords",action="store_const",const="msa",help="Alias for --coords msa")
    parser.add_argument("--operability",metavar="CSV_OR_JSON",help="APT exported shutter CSV or CRDS MSAOPER JSON (default: bundled, labelled snapshot)")
    parser.add_argument("--trace-halfwidth",type=int,metavar="COLUMNS",help="Half width of schematic overlap guides in shutter columns; default 50 for G235M/F170LP")
    parser.add_argument("--no-traces",action="store_true",help="Hide schematic overlap guides")
    parser.add_argument("--no-failures",action="store_true",help="Hide failed-shutter markers")
    parser.add_argument("--no-fixed-slits",action="store_true",help="Hide fixed apertures / IFU")
    parser.add_argument("--no-dispersion",action="store_true",help="Hide dispersion-axis arrow")
    parser.add_argument("--find-reference-candidates",action="store_true",help="Scan the full APT catalog and export a reference review CSV (no automatic approval)")
    parser.add_argument("--finder-fwhm-max",type=float,default=.20,help="Maximum candidate FWHM in arcsec")
    parser.add_argument("--finder-fwhm-unit",choices=["arcsec","pixels"],default="arcsec",help="Units of catalog FWHM; confirm the source catalog")
    parser.add_argument("--finder-pixel-scale",type=float,default=.03,help="Arcsec per pixel if FWHM is in pixels")
    parser.add_argument("--finder-known-size-only",action="store_true",help="Exclude objects with missing/zero FWHM from new review shortlist")
    parser.add_argument("--finder-fits",metavar="FITS",help="Preload a finder FITS mosaic and open the Reference finder tab (GUI; bypasses file chooser)")
    parser.add_argument("--finder-out",default="reference_review.csv",help="New candidate review CSV (never overwritten)")
    parser.add_argument("--msata-optimize",action="store_true",help="Optimize vetted acquisition references and export diagnostics (no GUI)")
    parser.add_argument("--msata-bin",choices=["all",*BINS],default="all",help="TA filter/readout bin; default compare all")
    parser.add_argument("--msata-max-references",type=int,default=8,help="Maximum proposed references (5–20; >8 requires PC confirmation)")
    parser.add_argument("--msata-dropouts",type=int,default=2,help="Worst-case lost references to optimize (0–3)")
    parser.add_argument("--msata-sigma-mas",type=float,default=20.,help="Assumed equal per-coordinate centroid scatter in mas")
    parser.add_argument("--msata-point",type=int,default=1,help="1-based saved pointing index; verify visit first pointing")
    parser.add_argument("--msata-guard",type=int,default=1,help="Failed-shutter neighborhood guard in cells")
    parser.add_argument("--msata-edge-margin",type=float,default=.5,help="Nominal quadrant edge margin in arcsec")
    parser.add_argument("--msata-mag-margin",type=float,default=.2,help="Safety margin inside each photometric bin")
    parser.add_argument("--msata-warn-operability",action="store_true",help="Warn rather than exclude approximate shutter risks")
    parser.add_argument("--msata-no-neighbor-check",action="store_true",help="Skip catalog-only neighbor screening (inspect images independently)")
    parser.add_argument("--msata-candidate-id",action="append",help="Explicit vetted candidate ID (repeat); overrides Reference=true pool")
    parser.add_argument("--msata-exclude-id",action="append",default=[],help="Exclude a vetted ID (repeat)")
    parser.add_argument("--msata-out",default="msata_diagnostics",help="New directory for optimizer PNG, CSV and text outputs")
    parser.add_argument("--msata-export-catalog",metavar="NEW_CSV",help="Explicitly write a new full catalog with optimized reference flags only")
    parser.add_argument("--coverage",metavar="SOURCE_ID",help="Export wavelength-coverage PNG and CSV for this catalog source (no GUI)")
    parser.add_argument("--coverage-out",default="coverage",metavar="DIR",help="Wavelength-coverage export directory")
    parser.add_argument("--config",help="Limit wavelength plot to one configuration (or select initial GUI configuration)")
    parser.add_argument("--expand-slitlet",action="store_true",help="Show other open slitlet rows as possible positions, not verified nods")
    parser.add_argument("--target-info",action="append",default=[],metavar="CSV",help="Load an APT Target Info exposure CSV; repeat for multiple files, requires --obs and --config")
    parser.add_argument("--wave-range",choices=["nominal","extended","crds"],default=None,
                        help="Coverage limits (default: extended msaexp preset; nominal reproduces APT band)")
    parser.add_argument("--wavelengthrange",metavar="ASDF_OR_JSON",
                        help="Load actual CRDS NIRSpec WAVELENGTHRANGE ASDF (or JSON ranges in µm); selects crds mode by default")
    parser.add_argument("--wavelength-table",metavar="NPZ",help="Optional vMPT dispersion_cutoffs.npz containing per-detector limits, enables PRISM")
    args=parser.parse_args()
    if args.finder_fits and (args.report or args.diagnostics or args.coverage or args.msata_optimize or args.find_reference_candidates):
        parser.error("--finder-fits is a GUI option")
    if args.trace_halfwidth is not None and not 0<=args.trace_halfwidth<=364:parser.error("--trace-halfwidth must be between 0 and 364")
    if not args.aptx:
        if args.report or args.diagnostics or args.coverage or args.msata_optimize or args.find_reference_candidates:parser.error("APTX path required")
        import tkinter as tk
        r=tk.Tk();r.withdraw()
        args.aptx=file_dialog("askopenfilename",title="Open APTX",filetypes=[("JWST APTX","*.aptx")]);r.destroy()
        if not args.aptx:return
    catalog_map={}
    for mapping in args.catalog_map:
        number,sep,name=mapping.partition("=")
        number,name=number.strip(),name.strip()
        if not sep or not number or not name or number in catalog_map:
            parser.error("--catalog-map must be OBS=CATALOG (at most once per observation)")
        catalog_map[number]=name
    try:project=Project(args.aptx,catalog_map)
    except (ValueError,OSError,KeyError,zipfile.BadZipFile) as e:parser.error(str(e))
    for o in project.obs.values():
        if o.catalog_binding:print(f"Observation {o.number}: {o.catalog_binding}",file=sys.stderr)
    if args.obs and args.obs not in project.obs:parser.error("Observation does not exist")
    if args.config and not args.obs:parser.error("--config requires --obs")
    if args.config and args.config not in project.obs[args.obs].configs:parser.error("Configuration does not exist")
    if args.coverage and not args.obs:parser.error("--coverage requires --obs")
    if (args.msata_optimize or args.find_reference_candidates) and not (args.obs and args.config):parser.error("MSATA optimization/finder requires --obs and --config")
    if args.msata_export_catalog and not args.msata_optimize:parser.error("--msata-export-catalog requires --msata-optimize")
    if args.target_info and not (args.obs and args.config):parser.error("--target-info requires --obs and --config")
    try:
        wave_model=WavelengthModel(args.wavelength_table,args.wave_range or ("crds" if args.wavelengthrange else "extended"),args.wavelengthrange)
        if wave_model.mode=="crds" and not wave_model.reference:raise ValueError("crds mode requires --wavelengthrange")
        target_info={}
        if args.target_info:
            o=project.obs[args.obs];c=o.configs[args.config]
            target_info[o.number]={c.name:[load_apt_target_info(path,o,c) for path in args.target_info]}
    except (ValueError,OSError,KeyError) as e:parser.error(str(e))
    if args.report:print(project.report())
    try:overlays=OverlayOptions(load_operability(args.operability,project),not args.no_failures,not args.no_traces,not args.no_fixed_slits,args.trace_halfwidth,not args.no_dispersion)
    except (ValueError,OSError,KeyError) as e:parser.error(str(e))
    print("Operability:",overlays.operability.source)
    if overlays.traces:print("Overlap guides are schematic, not a calibrated APT conflict prediction.")
    if args.diagnostics:diagnostics(project,args.diagnostics,args.obs,args.coords,overlays)
    if args.coverage:
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        o=project.obs[args.obs]
        try:rows=source_coverage(o,args.coverage,wave_model,args.config,apt_rows=target_info.get(o.number),expand=args.expand_slitlet)
        except (ValueError,KeyError) as e:parser.error(str(e))
        out=Path(args.coverage_out);out.mkdir(parents=True,exist_ok=True)
        sid=re.sub(r"[^A-Za-z0-9_.-]+","_",args.coverage)
        name=f"obs{o.number}_source_{sid}_coverage"
        if args.config:name+=f"_{re.sub(r'[^A-Za-z0-9_.-]+','_',args.config)}"
        fig=Figure(figsize=(10,max(4.4,2.9+.52*len(rows))),dpi=140);FigureCanvasAgg(fig)
        try:coverage_plot(fig,o,args.coverage,rows,wave_model)
        except ValueError as e:parser.error(str(e))
        fig.savefig(out/f"{name}.png",dpi=160,facecolor="white")
        coverage_csv(out/f"{name}.csv",o,args.coverage,rows,wave_model)
        print(wave_model.range_label,format_interval(wave_model.band(band_key(o))),"μm")
        print(coverage_summary(rows));print(f"Wavelength coverage saved to {out.resolve()}")
    if args.find_reference_candidates:
        from reference_finder import FinderSettings,discover,initial_approved,quadrant_counts,export_review
        from msata_optimizer import Settings
        o=project.obs[args.obs];c=o.configs[args.config]
        try:
            fset=FinderSettings(args.finder_fwhm_max,args.finder_fwhm_unit,
                args.finder_pixel_scale,not args.finder_known_size_only)
            screening=Settings(guard=args.msata_guard,edge_margin=args.msata_edge_margin,
                magnitude_margin=args.msata_mag_margin,strict_operability=not args.msata_warn_operability,
                check_neighbors=not args.msata_no_neighbor_check)
            result=discover(o,c,overlays.operability,args.msata_bin,args.msata_point,fset,screening)
            approved=initial_approved(result)
            export_review(args.finder_out,result,approved)
            for q,count in quadrant_counts(result,approved).items():print(f"Q{q}: {count}")
            print("Candidate review:",Path(args.finder_out).resolve(),
                  "(union of tested bins; no new objects automatically approved)")
        except (ValueError,OSError,KeyError) as e:parser.error(str(e))
    if args.msata_optimize:
        from msata_optimizer import Settings,optimize,summary,save_results,export_catalog
        o=project.obs[args.obs];c=o.configs[args.config]
        try:
            settings=Settings(args.msata_max_references,args.msata_dropouts,args.msata_sigma_mas,
                args.msata_guard,args.msata_edge_margin,args.msata_mag_margin,
                not args.msata_warn_operability,not args.msata_no_neighbor_check)
            results=optimize(o,c,overlays.operability,args.msata_bin,settings,args.msata_point,
                args.msata_candidate_id,args.msata_exclude_id)
            dest=save_results(args.msata_out,results)
            print(summary(results[0]));print("MSATA diagnostics:",dest.resolve())
            if args.msata_export_catalog:
                export_catalog(args.msata_export_catalog,o.cat,results[0])
                print("Catalog copy exported: confirm other visits sharing this catalog before import.")
        except (ValueError,OSError,KeyError) as e:parser.error(str(e))
    if not args.report and not args.diagnostics and not args.coverage and not args.msata_optimize and not args.find_reference_candidates:
        run_gui(project,args.coords,overlays,args.obs,wave_model,target_info,args.config,args.finder_fits)
if __name__=="__main__":main()
