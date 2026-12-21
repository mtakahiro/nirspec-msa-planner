# MSA Planner — v0.4.1
Python desktop diagnostic and draft-mask editor for JWST NIRSpec MOS projects.
Developed against a NIRSpec MOS APTX (APT 2026.5.1, XML schema 71,
PRD PRDAPTSOC-074-002). This is not an STScI-supported validation tool.

## Run on macOS

Clone or extract this repository and open Terminal in the resulting folder. Use a Python
environment with Tkinter (the python.org macOS installer includes Tk support;
with other distributions you may need to install the matching Tk package).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
nirspec-msa-planner /path/to/program.aptx --coords msa
```

Omit the path to choose an APTX from a file dialog. The planner does not
depend on pysiaf or astropy for the footprint plot: it uses the APT aperture
PA, documented nominal MSA pitch/gaps, and a small affine correction validated
against the assigned sources and original open shutters. This is **not** the
full calibrated JWST optical model or an exact fractional-shutter solution.
The original APTX is NOT bundled, and is never overwritten.

To generate a report or figures without launching the GUI:

```bash
python msaplanner.py /path/to/program.aptx --report
python msaplanner.py /path/to/program.aptx --diagnostics ./diagnostics --obs 1 --coords msa
python msaplanner.py /path/to/program.aptx --diagnostics ./diagnostics --obs 1 --coords both
python msaplanner.py /path/to/program.aptx --diagnostics ./diagnostics
```

## Source wavelength coverage (v0.4.1)

Select an observation and configuration, enter the source ID in the **Targets**
tab and click Find, or click a source on that plot. Open **Wavelength coverage**
(or type the source ID directly there and press Plot). All configurations are
shown by default. Blue is NRS1, teal is NRS2, red is the inter-detector gap,
and gray is outside coverage. The combined row is the union of the predicted
intervals, not the exposure time or sensitivity. The text panel gives exact
numeric output and provenance for each row. Export CSV saves these values.

### Select the wavelength range

Version 0.4.1 defaults to **extended**, with three settings in the GUI:

- **nominal**: the original APT/JDox nominal band. (G140H/F070LP nominal
  minimum is updated to 0.81 µm, matching the current MOS table.)
- **extended**: wider extraction windows matching the public
  [msaexp pipeline_extended.EXTENDED_RANGES](https://github.com/gbrammer/msaexp/blob/main/msaexp/pipeline_extended.py)
  for the eight grating/filter pairs. PRISM keeps the nominal band because
  this package does not include an extended PRISM optical model.
- **crds**: uses the actual ranges in the chosen **Load CRDS wavelengthrange**
  ASDF file. Use your JWST pipeline environment (stdatamodels is optional,
  required for ASDF only). The script reads the first-order
  `waverange_selector`, `wavelengthrange`, and `order` arrays and converts
  meters to µm. Alternatively, import a JSON mapping with µm bounds, e.g.
  `{"G235M_F170LP":[1.5,5.3]}`.

| Grating/filter (M or H) | Extended preset, µm |
|---|---|
| G140M/H F070LP | 0.60–3.30 |
| G140M/H F100LP | 0.90–3.30 |
| G235M/H F170LP | 1.50–5.30 |
| G395M/H F290LP | 2.60–5.60 |

The preset is an extended reduction/planning window, **not a verified official
JWST pipeline calibration update**. STScI's build 13.0 release notes
(jwst 3.0.0, CRDS context jwst_1584.pmap) do not explicitly document a NIRSpec
wavelengthrange extension; the May 2026 JWST Users Committee presentation
describes the ongoing calibration work, including higher-order contamination.
Select an actual reference file from the particular pipeline/CRDS context
you intend to use, rather than assuming the preset equals the official ranges.
A calibrated FITS file's `R_WAVRAN` primary-header keyword records the
wavelengthrange reference filename. Choose the corresponding local ASDF
from your CRDS cache in the GUI, or pass it on the command line:

```bash
python msaplanner.py /path/to/program.aptx --wave-range nominal
python msaplanner.py /path/to/program.aptx --wave-range extended
python msaplanner.py /path/to/program.aptx --wavelengthrange /path/to/jwst_nirspec_wavelengthrange_XXXX.asdf
python msaplanner.py /path/to/program.aptx --obs 1 --coverage 1001 --wave-range extended --coverage-out ./extended_coverage
```

Dashed boundaries and faded detector bars denote coverage outside the nominal
APT band. Detector edges are calculated before clipping to the chosen range;
unobserved wavelengths remain gray and inter-detector gaps red. Extended
wavelengths may have reduced or uncalibrated throughput and second-order
contamination. The selected CRDS file only determines extraction bounds;
the geometric model remains the approximate MSAViz ground optical model.
For G140M/F070LP Q3/Q4, the nominal model lacks an NRS2 edge fit, so the
extended mode substitutes the same-grating F100LP edge model and labels that
approximation. Nominally clipped vMPT cutoff tables are not assumed to extend
outside their valid interval.

For the most reliable result, export **MSA Target Info** from APT (File →
Export → MSA Target Info) for the actual science exposures. Choose the correct
observation and configuration in the GUI and click **Load APT Target Info**.
You may select several per-exposure CSVs at once. For matching source IDs, the
imported shutter positions and, in nominal mode, wavelength limits replace
the estimate. For extended or different CRDS windows, the imported source
identity/shutter is retained, but raw detector-edge limits are recalculated with
MSAViz because APT's cutoffs/sentinels are nominal-band-specific. Other
configurations still use the model. Repeat for other configurations. The
loader checks the science IDs, saved shutter indices, catalog coordinates and
aperture PA (when supplied), plus observation and disperser in standard export
filenames. Always select the actual current plan/exposures in APT.

Offline, the tool estimates first-order detector cutoffs using the STScI
[MSAViz](https://github.com/spacetelescope/msaviz) ground-test dispersion
reference files (see MSAVIZ_LICENSE.txt). For each shutter the 2-D polynomial
gives wavelength at a detector edge, and a degree-six fit to the FITS dλ/dpixel
reference is integrated across the detector. The plotted intervals are clipped
to the selected extraction window. All eight published M/H grating-filter
combinations are supported. The exact source-to-shutter mapping and fractional
centering are not in the authoritative active XML, so the standalone estimate
uses the fitted display geometry to select the nearest plausible saved
slitlet/row. It rejects uncertain cross-column associations and marks every
inferred result with ≈. **Other slitlet rows** optionally examines candidate
open spatial rows, not confirmed nod positions; these candidates are excluded
from the combined coverage. The first saved pointing is used for the
representative estimate.

PRISM/CLEAR requires an APT Target Info CSV or a compatible vMPT per-shutter
cutoff NPZ (option `--wavelength-table`). The optional table must have four
arrays named e.g. `PRISM_CLEAR_nrs1_lo`, `PRISM_CLEAR_nrs1_hi`,
`PRISM_CLEAR_nrs2_lo`, `PRISM_CLEAR_nrs2_hi` in µm, shape (4,171,365),
with NaN for unavailable bounds. No PRISM ground-model extrapolation is used.
When just one detector has coverage in a pre-clipped NPZ, the missing band
cannot be unequivocally attributed to the gap and is gray.

Batch use:

```bash
bash run_msa.sh /path/to/program.aptx
python msaplanner.py /path/to/program.aptx --obs 1 --coverage 1001
python msaplanner.py /path/to/program.aptx --obs 1 --coverage 1001 --coverage-out ./coverage
python msaplanner.py /path/to/program.aptx --obs 1 --config c1 --coverage 1001 --target-info /path/to/c1-exposure.csv
```

The batch command writes a PNG and CSV and prints numeric intervals. Include
`--expand-slitlet` to show other candidate rows. In a separate public G395M APT
export ([msaexp test data](https://github.com/gbrammer/msaexp/blob/main/msaexp/tests/data/4233-obs2-exp2-c1_uds_obs2az_g395me2n1-G395M-F290LP.csv)),
the model was compared against 187 positive cutoff edges from primary
sources: median absolute discrepancy about 0.0015 µm, 90th percentile 0.0033
µm, maximum 0.0033 µm. This is a check of the model for that particular
G395M example, not an accuracy guarantee for other proposals or gratings.

Coverage is geometric and approximate; even with exact APT shutter assignments
the extended detector cutoffs are model estimates. It does not
calculate throughput, line detectability, contamination, detector defects,
second orders, or the effect of unvalidated mask edits. Exact per-exposure APT
files remain the authority.

## Coordinate modes

- `--coords sky` (default): east-left RA/Dec offsets; corrected quadrant outlines
  and commanded shutters.
- `--coords msa` or `--msa-coords`: MSA-aligned dispersion/cross-dispersion
  coordinates in nominal projected arcseconds. Q3 Q1 / Q4 Q2, +X right,
  +Y up, while local shutter indices d and s increase left and down.
- `--coords both`: batch export both sky and MSA images. The `*_msa.png`
  files are the MSA-frame science and acquisition-candidate plots.
- GUI: use the Coordinates dropdown. The Shutter editor remains in exact
  local (q,d,s) indices, with corrected display direction and physical aspect.

Geometry check: project each assigned catalog source onto the nominal MSA
plane, compare with the nearest original commanded shutter center, then try
a constrained near-identity affine fit. Reject the fit for low support or
implausibly large corrections. Export `geometry_validation.csv` for the
nominal and refined nearest-center measures. This is a **consistency check**,
not independent calibration or confirmation of intended shutter/target
identity. The match tolerance (1 arcsec) is larger than a single shutter.
The MSA mask display itself comes directly from the XML shutter indices.
Reference-star footprints represent the selected science pointing, not an
independently established acquisition pointing.

## Instrument overlays (v0.3)

Open **Mask overview** for a clean physical MSA-coordinate diagram with all five
fixed slits (S200A1, S200A2, S400A1, S1600A1, S200B1), IFU field, and a horizontal
dispersion-axis arrow. The arrow points RIGHT, along the documented NIRSpec
dispersion direction, opposite the increasing shutter index d. This corrects
v0.3.1, which marked increasing d instead of physical dispersion. See JDox
[NIRSpec Micro-Shutter Assembly, Figs. 1 and 4](https://jwst-docs.stsci.edu/jwst-near-infrared-spectrograph/nirspec-instrumentation/nirspec-micro-shutter-assembly)
and the STScI
[MSA metafile notebook, §5.3](https://spacetelescope.github.io/jdat_notebooks/notebooks/NIRSpec/msa_metafile/NIRSpec_MOS_MSA_metafile.html#shutter-image),
where shutter row numbering decreases along dispersion. The aperture polygons
are derived from the public NIRSpec SIAF PRDOPSSOC-073 and registered to
the four nominal quadrant centers, rather than placed by eye.

The **Targets** MSA view and **Shutter editor** also show the failure and
spectral-overlap-guide overlays. The GUI toolbar toggles failed shutters,
overlap guides, fixed apertures and dispersion arrow independently. The
fixed apertures appear in the unified MSA plots, not the separate local
index panels. Overlap guides follow edits in the draft mask.

By default, the program embeds a compressed offline snapshot of public CRDS
reference `jwst_nirspec_msaoper_0017.json`, from
[vMPT's bundled data](https://github.com/fengwusun/vMPT/blob/main/vmpt/data/msaoper_fallback.npz)
(blob SHA 4a44f0cb11b599070c10c6d3b9a4d01dbf888222).
Grey cells are failed-closed / unavailable; red squares are known failed-open.
In Obs 1 c1 and c2, all 22 failed-open locations in the snapshot match XML
singleton slitlets; the additional XML-only candidate (Q2,d=88,s=116) is
drawn as a magenta hollow diamond. It is NOT silently classified as confirmed
failed-open. The snapshot is not guaranteed to match the latest APT shutter
reference. Load an APT-exported CSV (exact active mask; coordinate orientation
verified against active XML) or a newer CRDS MSAOPER JSON:

```bash
python msaplanner.py program.aptx --coords msa --operability c1_apt_export.csv
python msaplanner.py program.aptx --coords msa --operability jwst_nirspec_msaoper_0017.json
```

APT's orange/red bars mark **spectral-overlap exclusion regions**. The saved
APTX supplies an offset-map identifier and threshold but not the numerical
map. In v0.3, the gold and pink bars are **schematic overlap guides**, not
calibrated spectral traces or validated conflicts. The G235M/F170LP guide
has ±50 dispersion columns by default (approximate visual span in the
provided APT screenshot). It spans each commanded shutter's spatial row,
clipped to its quadrant. Failed-open and APTX-only singleton candidates
have red/pink guides. Cross-quadrant conflicts, wavelength-dependent
trace curvature, detector gaps, nods and margins are **not** modelled.
No default guide is assumed for other dispersers. Change the heuristic
width with `--trace-halfwidth N`, or hide it with `--no-traces`.
Other flags: `--no-failures`, `--no-fixed-slits`, `--no-dispersion`.
The plotted overlays must not replace APT/MPT validation.

```bash
# Launch with MSA coordinates (GUI)
bash run_msa.sh /path/to/program.aptx

# Export overview, target plots in both coordinate frames, index view, reports
bash run_msa.sh /path/to/program.aptx --coords both --obs 1 --diagnostics ./diagnostics

# Adjust approximate overlap-guide extent
bash run_msa.sh /path/to/program.aptx --trace-halfwidth 60
```

The launcher uses the local .venv if present, otherwise python3. Install
dependencies first via the setup commands above. If you prefer a single
Python file, the snapshot is embedded; no extra calibration file is required
for the default overlay.

## Workflow

1. Select observation and configuration at the top. Science sky view uses
   catalog positions and the **active observation XML** primary/filler ID sets.
   Other-configuration assignments and unassigned high-weight catalog IDs are
   highlighted. Some high-priority labels are suppressed to reduce crowding.
   There is no inference of target acquisition or science success from these.
2. Switch to MSATA view and choose a filter/readout mode. The tool plots all
   catalog Reference=true entries and the subset falling inside the published
   nominal magnitude window. Counts refer to the full catalog unless explicitly
   shown inside a nominal MSA guide quadrant. They are NOT the number of usable
   acquisition stars. No proper-motion, isolation, centroid, saturation margin,
   acquisition pointing, astrometry or detector operability validation.
3. Click near a source, or type its exact ID and press Find. Edit its weight,
   reference-candidate flag, or magnitude in the selected TA band and Stage
   source edit. A missing magnitude column is not fabricated. Edits are shared
   by all observations using that catalog. Save catalog APTX writes a **new**
   archive with catalog changes only. Other members (including plan JSON)
   are byte-preserved; observations and existing masks are not recomputed.
   Open the copy in APT and regenerate affected plans and reference-star bins.
   Do not interpret the edited copy as an updated executable observing plan.
4. Switch to Shutter editor. Click to select a shutter index or type Q, d, s;
   choose open/close and 1, 3 or 5 consecutive spatial shutters, then Apply draft
   edit. The exact active XML commanded-shutter list is the baseline. Blue
   represents original open shutters; teal marks original slitlet centers,
   orange additions and red removals.
   Undo/Reset are per configuration. The wavelength tab describes the saved plan; edits do not recalculate source allocations or validated spectral coverage. This is an index view,
   with each quadrant drawn on corrected local index axes; not a sky projection.
5. For the **mask**, export the corresponding *original active mask* from
   APT's MSA Configuration Editor (Export to CSV). In this tool select Export
   mask CSV and supply that original CSV. The exporter identifies a unique
   coordinate mapping by matching the original XML commanded shutters against
   the template; it refuses ambiguous/mismatching masks and changes to s/x
   failed cells. It preserves the original header and all unchanged cells.
   Import the new CSV into APT as a custom configuration and inspect the
   resulting source/pointing relationships, operability, spectral conflicts,
   acquisition and nod strategy. Then save the final APTX in APT.
   The exporter was tested using a synthetic APT-style matrix, not a real APT
   export; an exact CSV from your installation is needed for end-to-end testing.
6. Save draft patch writes a simple JSON list of open/close changes, not a
   file that APT imports. It is useful for reproducibility and review.

## Tests and repository contents

- `msaplanner.py`: application and command-line interface.
- `pyproject.toml`: installable package and command-line entry point.
- `requirements.txt`: core dependencies for direct script execution.
- `test_msaplanner.py`: regression tests using a wholly synthetic APTX
  fixture generated in a temporary directory. No proprietary proposal or
  private catalog files are needed.
- `MSAVIZ_LICENSE.txt`: upstream license for MSAViz reference data.
- `run_msa.sh`: optional shell launcher.

Run the self-contained tests with:

```bash
python -m unittest -v test_msaplanner
```

The synthetic fixture exercises the parser, plot rendering, conservative
catalog/CSV writeback, source targeting, and wavelength limits. It is **not**
a valid observing plan and must not be imported into APT. All science catalogs,
APTX files, and real target-specific diagnostics are excluded from this
repository. On-machine interactive GUI and actual CRDS ASDF validation remain
to be done. Use APT for final operational validation.

## Key limits and follow-up

- MPT JSON is auxiliary, sometimes stale; the active XML is used instead.
- No direct active-mask XML rewriting: APT stores redundant configuration,
  candidate/source and exposure/nod metadata. Saved MPT plan JSON can disagree with active XML.
- No automatic source allocation, shutter-level sky transform, MSATA selection,
  calibrated spectral overlap or nod-throughput validation yet. APT remains the authority.
- The optional **MSA Target Info** import supplies authoritative saved source
  IDs and cutoff wavelengths, but does not enable validated sky-click editing.
  The original active mask CSV is still needed for mask export.
- Catalog reference flags are candidates and not the actual reference bin.
- APTX parser targets the specific APT schema structure observed during development; other
  APT releases or multi-catalog options should be tested before use.

## Technical references

- STScI: [Custom MOS Observations using the MSA Configuration Editor](https://jwst-docs.stsci.edu/jwst-near-infrared-spectrograph/nirspec-apt-templates/nirspec-multi-object-spectroscopy-apt-template/custom-mos-observations-using-the-msa-configuration-editor)
- STScI: [MSA Target Info File](https://jwst-docs.stsci.edu/jwst-near-infrared-spectrograph/nirspec-apt-templates/nirspec-multi-object-spectroscopy-apt-template/msa-target-info-file)
- STScI: [Predicting MSATA Reference Star Magnitudes](https://jwst-docs.stsci.edu/jwst-near-infrared-spectrograph/nirspec-observing-strategies/nirspec-msata-reference-star-selection-recommended-strategies/predicting-msata-reference-star-magnitudes)
- STScI: [MSA program updates](https://jwst-docs.stsci.edu/jwst-near-infrared-spectrograph/nirspec-apt-templates/nirspec-multi-object-spectroscopy-apt-template/nirspec-mpt-mos-and-msata-program-updates)
- STScI: [MSA metafile notebook](https://spacetelescope.github.io/jdat_notebooks/notebooks/NIRSpec/msa_metafile/NIRSpec_MOS_MSA_metafile.html)
- STScI: [MSA instrument geometry](https://jwst-docs.stsci.edu/jwst-near-infrared-spectrograph/nirspec-instrumentation/nirspec-micro-shutter-assembly) and [MPT Planner aperture PA convention](https://jwst-docs.stsci.edu/jwst-near-infrared-spectrograph/nirspec-apt-templates/nirspec-multi-object-spectroscopy-apt-template/nirspec-mpt-planner).

- [JWST NIRSpec SIAF PRDOPSSOC-073](https://github.com/spacetelescope/pysiaf/tree/master/pysiaf/prd_data/JWST/PRDOPSSOC-073/SIAFXML/SIAFXML).
