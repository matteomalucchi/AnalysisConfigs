# Trigger scale factors

The efficiency of the HH4b jet triggers is measured **filter by filter**: each filter of the HLT
path (plus the OR of the L1 seeds) has its own efficiency, measured in data and in simulation as a
function of a different observable. The total trigger scale factor applied to the simulated events
is the product of the per-filter data/MC ratios:

$$ SF = \prod_i \frac{\epsilon^{data}_i(x_i)}{\epsilon^{MC}_i(x_i)} $$

with $x_i$ the observable of the $i$-th filter. The `up`/`down` variations shift all the filters
coherently by the error of the efficiencies:

$$ SF^{up/down} = \prod_i \frac{\epsilon^{data}_i(x_i) \pm \sigma^{data}_i}{\epsilon^{MC}_i(x_i) \pm \sigma^{MC}_i} $$

Since the error is added to both the numerator and the denominator, $SF^{up}$ is not necessarily
larger than $SF^{down}$.

Using them takes two steps:

1. [Convert the ROOT files with the efficiency curves to a correctionlib file](#1-convert-the-root-files-to-correctionlib)
   (once per era).
2. [Apply the scale factors](#2-apply-the-scale-factors) by turning on the options of the
   configuration.

The code involved:

| File | Role |
| --- | --- |
| `scripts/convert_trigger_sf_to_correctionlib.py` | ROOT → correctionlib conversion |
| `configs/HH4b_common/params/trigger_object_filters.yaml` | filters of each trigger, per NanoAOD version (read by the conversion) |
| `configs/HH4b_common/params/trigger_scale_factors.yaml` | correctionlib file and per-filter observables of each era (read by the weight) |
| `configs/HH4b_common/trigger_sf.py` | observables and `SF_trigger` weight (`sf_trigger`) |
| PocketCoffea `get_trigger_object_matching` | trigger object matching cut |

## 1. Convert the ROOT files to correctionlib

> [!TIP]
> Run on the Tier-3, from the root of AnalysisConfigs.

### Input files

For each filter, the ROOT files contain the efficiency curve and the 68% confidence interval of its
fit, for data and for simulation:

```
<Data/Simulation>__Efficiency_<filter>              # efficiency curve (TGraphAsymmErrors)
<Data/Simulation>__ConfidenceIntervals_<filter>     # error of the efficiency (TGraphErrors)
<Data/Simulation>__Efficiency_<filter>_FitFunction  # not used
<Data/Simulation>__Efficiency_<filter>_FitResult    # not used
```

- The HLT objects are inside a `TDirectory` named after the trigger, which is used automatically
  (`--directory` selects one explicitly).
- The L1 objects are at the top level of the file, with the era appended to the name (e.g.
  `Data__Efficiency_L1All_preEE`), selected with `--era`.

The files of 2022–2025 are on the Tier-3 under
`/pnfs/psi.ch/cms/trivcat/store/user/mmalucch/HH4b/trgSFs_2022_to_2025/<era>/`.

### Running the conversion

First list the content of the files, to check the names of the objects and the era:

```bash
python scripts/convert_trigger_sf_to_correctionlib.py \
    -i /pnfs/psi.ch/cms/trivcat/store/user/mmalucch/HH4b/trgSFs_2022_to_2025/2022_postEE \
    --inspect
```

Then convert, **one call per era**:

```bash
python scripts/convert_trigger_sf_to_correctionlib.py \
    -i /pnfs/psi.ch/cms/trivcat/store/user/mmalucch/HH4b/trgSFs_2022_to_2025/2022_postEE \
    -y 2022_postEE --era postEE \
    --triggers HLT_QuadPFJet70_50_40_35_PFBTagParticleNet_2BTagSum0p65 \
    -o /pnfs/psi.ch/cms/trivcat/store/user/mmalucch/HH4b/trgSFs_2022_to_2025/2022_postEE/trigger_sf_2022_postEE.json.gz \
    --dump-params configs/HH4b_common/params/trigger_sf_2022_postEE.yaml
```

> [!WARNING]
> `-i` must point to the files of **a single era**, never to the top-level `trgSFs_2022_to_2025`
> folder. The HLT efficiencies are measured separately per era, but the era does not appear in the
> path of the HLT objects: if `-i` contains the files of more than one era for the same trigger, the
> script stops with an error instead of silently keeping only one of them.

The main options:

| Option | Description |
| --- | --- |
| `-i` | ROOT files, folders or globs with the efficiency curves |
| `-y` | data-taking period; it selects the NanoAOD version of the filters to read |
| `--era` | era suffix of the L1 objects (e.g. `preEE`, `postEE`) |
| `--triggers` | triggers of `trigger_object_filters.yaml` to convert (default: all the triggers of the NanoAOD version) |
| `--filters` | explicit list of HLT filters, instead of `trigger_object_filters.yaml` |
| `--no-l1` | do not convert the L1 efficiency |
| `-o` | output correctionlib file (`.json` or `.json.gz`) |
| `--dump-params` | write the corresponding `trigger_scale_factors` parameters to this yaml file |
| `--central` | central value of the data and MC efficiencies: the measured points (`efficiency`, default) or the fit (`fit`, the central values of the confidence intervals). The bins are always the measurement bins of the efficiency curve, the error always the one of the confidence intervals; the choice is written in the descriptions and in the `--dump-params` yaml |
| `--central-data`, `--central-mc` | override `--central` for the data / MC efficiency |
| `--nano-version` | override the NanoAOD version looked up from `-y` |
| `--inspect` | print the content of the input files and exit |
| `--selftest` | run the self-test of the conversion (no input file needed) and exit |

### Filters of each trigger

The list of filters of each trigger is read from `configs/HH4b_common/params/trigger_object_filters.yaml`.
This file is keyed by **NanoAOD version** (`12` for 2022–2023, `15` for 2024–2025), so one block can
contain the triggers of several years: 2022 and 2023 share v12 but ran different triggers. Always
pass `--triggers` with the trigger(s) whose efficiencies are in the input files, otherwise the
conversion fails on the filters that are missing.

### What the conversion does

For each filter:

1. The observable is assigned from the name of the filter and cross-checked against the title of
   the x axis of the efficiency curve; both are printed, and a mismatch is reported:

   ```
     L1All_preEE -> calojet_ht  [x axis: Offline PF H_{T} [GeV]]
     4PFCentralJetTightIDPt35  [HLT_QuadPFJet70_...] -> jet_pt (index 4)  [x axis: Offline p_{T}^{4th jet} [GeV]]
   ```

   | Filter | Observable |
   | --- | --- |
   | L1 seeds (`L1All`) | `calojet_ht`: HT of the jets not identified as muons |
   | `NPFCentralJet...PtX` | `jet_pt` of the N-th leading jet |
   | `PFHT...` | `alljet_ht`: HT of all the jets |
   | b-tagging filters | `atanh_btag_mean`: atanh of the mean b-tagging score of the 2 most b-tagged jets |

2. The curves are converted to binned histograms, with the binning taken from the x errors of the
   efficiency graph.
3. The scale factor and its variations are computed bin by bin as above, with the efficiencies
   clipped in `[1e-6, 1]`. Where the data or the MC efficiency is 0 (below the turn-on) the scale
   factor is set to 1.
4. One correction `sf_<filter>` is written, with inputs `systematic` (`nominal`, `up`, `down`) and
   the observable, and `flow="clamp"`: events outside the measured range get the scale factor of
   the first/last bin. The efficiencies are also stored (`eff_data_<filter>`, `eff_mc_<filter>`)
   for checks.

### Updating the parameters

The correctionlib file (potentially large) is written to the Tier-3 storage and is **not**
committed. `--dump-params` writes the small parameters snippet of the era, with the correction
names, their observables and the `file:` path. Merge it into the block of that era in
`configs/HH4b_common/params/trigger_scale_factors.yaml`:

```yaml
trigger_scale_factors:
  "2022_postEE":
    file: "/pnfs/psi.ch/cms/trivcat/store/user/mmalucch/HH4b/trgSFs_2022_to_2025/2022_postEE/trigger_sf_2022_postEE.json.gz"
    corrections:
      - name: sf_L1All
        variable:
          name: calojet_ht
          collection: Jet
      - name: sf_4PFCentralJetTightIDPt35
        variable:
          name: jet_pt
          collection: JetGood
          index: 4
      - name: sf_BTagCentralJetPt35PFParticleNet2BTagSum0p65
        variable:
          name: atanh_btag_mean
          collection: JetGood
          field: btagPNetB
          n: 2
      # ...
```

## 2. Apply the scale factors

Turn on the options in the configuration:

```python
config_options_dict |= {
    "trigger_sf": True,
    "trigger_sf_variations": True,      # optional, stores the up/down variations
    "trigger_object_matching": True,    # phase space in which the scale factors are derived
}
```

| Option | Default | Description |
| --- | --- | --- |
| `trigger_sf` | `False` | Apply the `sf_trigger` weight. Needs the `trigger_scale_factors.yaml` parameters and the correctionlib file of the era. |
| `trigger_sf_variations` | `False` | Store the `sf_triggerUp`/`sf_triggerDown` variations. |
| `trigger_object_matching` | `False` | Require all the selected jets (`JetGood`) to be matched to a jet trigger object within $\Delta R <$ `trigger_matching_dr` (default 0.4). |
| `trigger_matching_dr` | `0.4` | Maximum $\Delta R$ of the trigger object matching. |
| `trigger_matching_mode` | `"filters"` | Matching of the synchronization approach preselection: `"filters"` (per-filter, see below) or `"leading_jets"`. |

These options are wired in `VBF_HH4b_config.py`, where `TRIGGER_SF = True` (top of the file)
turns on the `sf_trigger` weight for every option set (it overrides `trigger_sf`;
`TRIGGER_SF_VARIATIONS`, if not `None`, overrides `trigger_sf_variations`). The config stops with
an error if a year in `year` has no `trigger_scale_factors` block or its correctionlib file does
not exist. The 2024 block of `trigger_scale_factors.yaml` uses
`trigger_sf_2024_datafit.json.gz` (filters `L1All`, `PFHT250`, `QuadPFJet25`,
`PNet2BTagMean0p55`): data efficiency from the fit, MC efficiency from the measured points, the
same file as the synchronization with Marina's tree
(`configs/HH4b_synchronization/params/trigger_scale_factors_2024_datafit.yaml`).

To use them in another configuration, merge the
parameters, add the weight and the preselection, and register the module for the workers:

```python
import cloudpickle
import configs.HH4b_common.trigger_sf as trigger_sf
from configs.HH4b_common.trigger_sf import SF_trigger

parameters = defaults.merge_parameters_from_files(
    default_parameters,
    ...,
    f"{localdir}/../HH4b_common/params/trigger_scale_factors.yaml",
    update=True,
)

preselection = define_preselection(config_options_dict)   # adds the trigger object matching

cfg = Configurator(
    ...
    weights_classes=common_weights + [SF_trigger],
    weights={"common": {"inclusive": ["genWeight", "lumi", "XS", "sf_trigger"], "bycategory": {}}},
    variations={"weights": {"common": {"inclusive": ["sf_trigger"], "bycategory": {}}}},
)

cloudpickle.register_pickle_by_value(trigger_sf)
```

### The weight

`SF_trigger` (`configs/HH4b_common/trigger_sf.py`) is applied to the simulated events only. For
each correction of the era in `trigger_scale_factors.yaml`, it computes the observable of the event,
evaluates `sf_<filter>` for `nominal`, `up` and `down`, and multiplies the results. The
correctionlib file is loaded once, when the weight is first computed.

The observables (`jet_pt`, `alljet_ht`, `calojet_ht`, `atanh_btag_mean`) are defined in the same
file and registered with `register_trigger_sf_variable`. Their options (e.g. `collection`, `index`,
`field`, `n`) are set in the `variable` block of each correction. The jets are always re-sorted by
the relevant quantity, so the observables are correct even if `JetGood` is sorted by b-tagging
score. A new observable is added with:

```python
from configs.HH4b_common.trigger_sf import register_trigger_sf_variable

@register_trigger_sf_variable("my_variable")
def my_variable(events, cfg):
    # cfg is the `variable` block of the correction
    return events[cfg.get("collection", "JetGood")].pt[:, 0]
```

### Trigger object matching

The efficiencies are measured on events whose selected jets are matched to the trigger objects, so
the scale factors are valid only in this phase space. `trigger_object_matching` adds to the
preselection PocketCoffea's `get_trigger_object_matching` cut:

```python
get_trigger_object_matching(collection="JetGood", trigger_object_id="Jet", dr_max=0.4)
```

Every selected jet must have a jet trigger object (`TrigObj.id == 1`) within $\Delta R <$
`trigger_matching_dr` (default 0.4). The matching does not use the filter bits.

The matching of the efficiency measurement is instead done **per filter**: an HLT path is matched
if it fired and, for each of its filters (`type:bit:n_objects:threshold:name` in
`params/trigger_object_filters.yaml`, keyed by NanoAOD version), at least `n_objects` trigger
objects of that type with the filter bit set in `TrigObj_filterBits` have a selected jet
(`JetGood`) within $\Delta R <$ `trigger_matching_dr`; for the HT filters at least one trigger
object with the bit set is required, without matching. In 2024-2025
(`HLT_PFHT250_QuadPFJet25_PNet2BTagMean0p55`): ≥ 4 objects of `4PFCentralJetTightIDPt25` (bit 34)
and ≥ 2 of `PFCentralJetPt25PNet2BTagMean0p55` (bit 35). It is `trigger_filter_matching` in
`custom_cut_functions_common.py`, the cut of the synchronization approach preselection
(`trigger_matching_mode: "filters"`, needs the yaml merged in the parameters). The
synchronization workflows save it as `pass_trigger_filter_matching`. To require only a minimum number of matched jets, pass
`min_matched=N`; to flag the matched jets instead of cutting on the event, use
`pocket_coffea.lib.triggers.trigger_object_matching_mask` in the workflow (see the "Trigger object
matching" recipe of the PocketCoffea documentation).

## Open points

- Some confidence intervals are essentially zero (e.g. the MC one of `L1All`), so those filters
  have a one-sided uncertainty; this looks like a degenerate fit in the measurement.
- By default the central value is taken from the measured points and the error from the fit;
  `--central-data fit` / `--central-mc fit` take the central value from the fit, which may be
  preferable in the noisy turn-on (Marina's 2024 tree uses the fit for data and the measured
  points for MC). Several 2024 fits have a non-zero status or a large chi2/ndf.
- To check: that the L1 efficiency measured in $t\bar{t}$ 1-lepton events applies to the HH4b
  selection, and that the matching of *all* the selected jets (rather than at least four) is the
  one used in the efficiency measurement.
