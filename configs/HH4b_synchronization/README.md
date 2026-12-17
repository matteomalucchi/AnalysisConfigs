# HH4b synchronization

Configuration of the synchronization of the resolved HH4b analysis (second
approach of HIG-24-010, D_HH pairing, no models).

| File | Content |
| --- | --- |
| `HH4b_synchronization.py` | Configuration: parameters, preselection, columns of the synchronization tree. |
| `config_options.py` | Workflow options (`approach: "second"`, `run2`, `vbf_analysis`, ...), on top of `configs/HH4b_common/config_files/default_config.py`. |
| `workflow.py` | `SyncHH4bProcessor`: the VBF HH4b workflow, which also builds the `JetCuts` collection used by the preselection and computes the variables of the synchronization tree (`*_default` fields, `passes_jetvetomap`, `used_in_dHH` (jet among the 4 `JetGoodFromHiggsOrdered` jets of the D_HH pairing), `passJetVetoMap`, `ak4_h{1,2}b{1,2}_index`). The saved jet collections `JetSync`, `JetSyncNoPt` (as `JetSync` without pt threshold) and `JetCuts` (the jets of the preselection, without pt threshold) are ordered by pt and have the same columns (`SYNC_JET_COLUMNS` in `HH4b_synchronization.py`, including the MC truth `hadronFlavour`, `partonFlavour`, `provenance_higgs` and the JER gen matching: `jer_pt_gen`, the GenJet pt used by the JER scaling method (GenJet with dR < 0.2 and \|pt - pt_gen\| < 3 sigma_JER pt, -1 for the stochastic smearing; set by the `jer_override` smearing, taken from the standard jets with `regressed_jets_default_jer`), and `jer_gen_matched` = `jer_pt_gen >= 0`). |
| `custom_cuts.py`, `custom_cut_functions.py` | Preselection: `hh4b_4jets_presel` (>= 4 `JetCuts` jets with \|η\| < 2.5) and `hh4b_4jetgood_presel` (>= 4 `JetGood` jets). |
| `params/object_preselection_synchronization.yaml` | Object preselection: `Jet` (`JetGood`, pt > 15 GeV), `JetVBF` (no pt threshold), `JetCuts` (preselection jets), `JetSync` and `JetSyncNoPt` (saved jets, with and without pt > 15 GeV). |
| `params/jets_calibration_regression_json_synchronization.yaml` | Jet calibration. |
| `datasets/signal_ggF_HH4b_synchronization.json` | Synchronization sample. |
| `HH4b_trigger_synchronization.py` | Configuration of the trigger synchronization (see below). |
| `workflow_trigger.py` | `TriggerSyncHH4bProcessor`: `SyncHH4bProcessor` plus the trigger scale factor, the trigger object matching and the preselection flags. |
| `params/object_preselection_trigger_sync.yaml` | `JetCuts`, `JetSync` and `JetSyncNoPt` of the trigger synchronization, on top of the object preselection of `approach: "synchronization"`. |
| `params/trigger_scale_factors_2024.yaml` | 2024 trigger scale factor: correctionlib file and observable of each filter. |
| `datasets/signal_ggF_HH4b_trigger_synchronization.json` | Sample of the trigger synchronization. |
| `HH4b_synchronization_marina.py` | Configuration of the synchronization with Marina's tree of 15/12/2026, with the synchronization approach cuts (see below). |
| `workflow_marina.py` | `MarinaSyncHH4bProcessor`: `SyncHH4bProcessor` plus the trigger object matching, the trigger scale factor, the single weights and the per-jet fixed-WP b-tag scale factors of the BTV json. |

**JER of 2023 postBPix for 2024.** `jets_calibration.jer_override` in
`params/jets_calibration_regression_json_synchronization.yaml` gives, per year and
jet type, the JER to use instead of the one of the year: for 2024 the 2023
postBPix JER for the standard jets (`AK4PFPuppi`, `JetDefault`) and for the
UParT regressed jets (`AK4PFPuppiUParTRegression` and `...PlusNeutrino`, with
their own JER from the 2023 postBPix regression file), all with the
`Summer23BPixPrompt23_RunD_JRV3_MC` JER. The synchronization workflow
(`SyncHH4bProcessor.apply_jer_override`, MC only) smears again these collections
from their JEC-corrected pt (`pt_raw * jec_factor`, the 2024 JEC), with the same
gen matching and `jer_genmatched_only` mitigation as the jet calibration, before
they are merged into `Jet`. Only the nominal JER is replaced; the normal workflow
is unchanged.

The jet veto map variables use the standard JEC pt (`pt_default`), or the pt of
the `Jet` collection (the regressed pt where the regression is applied) with
`jet_veto_map_regressed_pt: True` in `config_options.py`.

## Run

The configuration does not use the `__config_file__` placeholder, so it can be
run directly:

```bash
pocket-coffea run --cfg configs/HH4b_synchronization/HH4b_synchronization.py \
    --custom-run-options params/t3_run_options_xxsmall.yaml \
    -o <output_dir> --test
```

## Trigger scale factor and trigger object matching

`HH4b_trigger_synchronization.py` uses the object selections of
`approach: "synchronization"` and only requires >= 4 `JetCuts` jets. Everything else
is saved, not cut on:

- `pass_*`: decision of each preselection (lepton veto, `hh4b_presel_second_approach`
  with and without the b-tag requirement, jet veto map, trigger object matching);
- `trgSF_{central,up,down}`: trigger scale factor; `trgSF_<filter>` and
  `trgVar_<filter>`: scale factor and observable of each filter;
- `trig_matched` (`JetGood`, `JetSync`, `JetSyncNoPt`): jet within DeltaR <
  `trigger_matching_dr` (default 0.4) of a jet trigger object; `trig_matched_<filter>`:
  of one passing that filter (`TRIGGER_FILTER_BITS` in `workflow_trigger.py`);
- `pass_trigger_filter_matching`: per-filter trigger object matching of the trigger
  efficiency measurement (`trigger_filter_matching`, filters of
  `HH4b_common/params/trigger_object_filters.yaml`; 2024: >= 4 trigger objects with
  bit 34 and >= 2 with bit 35, each with a `JetGood` jet within DeltaR < 0.4);
- `TrigObjJet`: the jet trigger objects; `weight_single_*`: the single weights.

```bash
# 1. convert the 2024 efficiencies (only once; measured points for data and MC, see
#    --central-data/--central-mc for the fit)
python scripts/convert_trigger_sf_to_correctionlib.py \
    -i /pnfs/psi.ch/cms/trivcat/store/user/mmalucch/HH4b/trgSFs_2022_to_2025/2024 \
    -y 2024 --era inclusive --filters PFHT250 QuadPFJet25 PNet2BTagMean0p55 \
    -o /work/mmalucch/HH4b/synchronization/ggF/trigger_sf_2024/trigger_sf_2024.json.gz \
    --dump-params configs/HH4b_synchronization/params/trigger_scale_factors_2024.yaml
# 2. run (about 1 minute)
pocket-coffea run --cfg configs/HH4b_synchronization/HH4b_trigger_synchronization.py \
    -o /work/mmalucch/HH4b/synchronization/ggF/<output_dir> --test
```

## Synchronization with Marina's tree (15/12/2026)

`HH4b_synchronization_marina.py` produces the columns to compare with
`/work/mmalucch/HH4b/synchronization/ggF/marina_file_15Dic2026/GluGluHHto4B_Par-c2-0p00-kl-1p00-kt-1p00_TuneCP5_13p6TeV_powheg-pythia8_2_tree.root`
(same NanoAOD file as `datasets/signal_ggF_HH4b_synchronization.json`). It uses the
objects of `approach: "synchronization"` and the cuts of Marina's cutflow
(`h_cutflow_resolved` of her tree):

- skim: HLT `PFHT250_QuadPFJet25_PNet2BTagMean0p55` only (no noise filters or primary
  vertex requirement);
- `hh4b_presel_synchronization(..., ht_cut=False, trigger_matching=False)`: no
  leptons, >= 4 `JetGood` jets (|η| < 2.5, tight ID) with pt > 30 GeV, >= 2 medium
  UParT jets with pt > 25 GeV;
- `jet_veto_map_mode: "none"`: the jets in the vetoed regions are kept and counted,
  as in her tree (per-jet `passes_jetvetomap` and event `passJetVetoMap` flags saved).

Her tree does not apply three cuts of the Sync-2024 document, so neither does this
config: the removal of the jets in the vetoed regions, HT > 250 GeV and the trigger
object matching. The per-filter trigger object matching (ΔR < 0.4) is saved as
`pass_trigger_filter_matching`.

The trigger scale factor uses `params/trigger_scale_factors_2024_datafit.yaml`
(`TRIGGER_SF_PARAMS` in the config): data efficiency from the fit, MC efficiency from
the measured points, as in Marina's tree (same bins and errors as
`trigger_scale_factors_2024.yaml`, which takes the measured points for both):

```bash
python scripts/convert_trigger_sf_to_correctionlib.py \
    -i /pnfs/psi.ch/cms/trivcat/store/user/mmalucch/HH4b/trgSFs_2022_to_2025/2024 \
    -y 2024 --era inclusive --filters PFHT250 QuadPFJet25 PNet2BTagMean0p55 \
    --central-data fit --central-mc efficiency \
    -o /work/mmalucch/HH4b/synchronization/ggF/trigger_sf_2024/trigger_sf_2024_datafit.json.gz \
    --dump-params configs/HH4b_synchronization/params/trigger_scale_factors_2024_datafit.yaml
```

**JER.** The config uses the 2024 JER of the jet calibration
(`Summer24Prompt24_JRV2_MC`), as Marina's tree of 15/12/2026: the `jer_override`
(see above) of 2024 is set back to the JER of the year of each jet type (same json and
tag as the jet calibration, so the same smearing, and the JER gen matching
`jer_pt_gen`/`jer_gen_matched` is still saved). `JER_OVERRIDE = True` in the config
keeps the 2023 postBPix JER.

**MET.** `PuppiMET` is recomputed by PocketCoffea's `METCalibrator` (Type-1 from
`RawPuppiMET`, after the `JetsCalibrator`): jets of the standard 2024 JEC (`JetDefault`, no
pt regression) and `CorrT1METJet`, muon-subtracted raw pt, corrected pt > 15 GeV, EM
fraction < 0.9. `MET_PROPAGATE_JER` in the config: propagate the JER of the jets (`True`,
PocketCoffea default) or only the JEC (`False`, as Marina's tree), also set with the
environment variable `SYNC_MET_PROPAGATE_JER=0/1`. `RawPuppiMET` is saved too.

The HLT bits, noise filters and leptons (`ElectronGood`, `MuonGood`) are saved.

Saved columns: `JetSync` (pt > 15 GeV, |η| < 4.7, tight ID, as Marina's `ak4_*`
jets) and `JetSyncNoPt` (no pt threshold) with the variables of the tree, the
trigger object matching (`trig_matched*`) and the b-tag scale factors; `JetGood`;
HH pairing (`ak4_h{1,2}b{1,2}_index`, `index` field of the jets); HLT/L1 bits, MET
filters, PuppiMET, `Rho`, `Pileup_nTrueInt`, `passJetVetoMap`; trigger scale factor
(`trgSF_*`, `trgVar_*`) and the single weights (`weight_single_*`: genWeight, lumi,
XS, pileup, trigger SF).

**b-tag scale factors.** `btagSF_<WP>`, `btagSF_<WP>_up`, `btagSF_<WP>_down`
(WP = L, M, T, XT, XXT) of each jet, read directly from the BTV json
(`jet_scale_factors.btagSF.<year>.file`, `UParTAK4_comb` for hadronFlavour 4, 5 and
`UParTAK4_light` for 0) at the jet pt (regressed where the regression is applied)
and |η|, whatever its b-tag score: no MC b-tag efficiencies, so they are not the
event weight of the fixed-WP method (Marina's `btagSF_central`). -1 for |η| >= 2.5;
outside 20 < pt < 1000 GeV the value of the json is kept. WPs and systematics:
`BTAG_SF_WPS`, `BTAG_SF_SYSTEMATICS` in `workflow_marina.py`.

```bash
pocket-coffea run --cfg configs/HH4b_synchronization/HH4b_synchronization_marina.py \
    -o /work/mmalucch/HH4b/synchronization/ggF/<output_dir> --test
# comparison with Marina's tree
cd /work/mmalucch/HH4b/synchronization/ggF
python compare_sync.py \
    -r marina_file_15Dic2026/GluGluHHto4B_Par-c2-0p00-kl-1p00-kt-1p00_TuneCP5_13p6TeV_powheg-pythia8_2_tree.root \
    -c <output_dir>/output_all.coffea -o <comparison_dir>
```
