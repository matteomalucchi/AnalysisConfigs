"""Synchronization with Marina's tree (15/12/2026,
/work/mmalucch/HH4b/synchronization/ggF/marina_file_15Dic2026/).

Objects of the synchronization approach (`approach: "synchronization"`), with the
cuts of Marina's cutflow (`h_cutflow_resolved` of her tree):
  - skim: HLT_PFHT250_QuadPFJet25_PNet2BTagMean0p55 only (no noise filters or
    primary vertex requirement);
  - no leptons (lepton veto of the synchronization approach);
  - >= 4 JetGood jets (|eta| < 2.5, tight ID) with pt > 30 GeV;
  - >= 2 medium UParT JetGood jets with pt > 25 GeV;
  - no jet veto map (`jet_veto_map_mode: "none"`: the jets in the vetoed regions
    are kept and counted, the per-jet and event flags are saved), no HT cut and
    no trigger object matching (saved as `pass_trigger_filter_matching`).
Trigger scale factor: data efficiency from the fit, MC efficiency from the measured
points (`TRIGGER_SF_PARAMS`), as in Marina's tree.
MET: Type-1 PuppiMET recomputed by PocketCoffea's METCalibrator with the standard 2024
JEC jets (`MET_PROPAGATE_JER`).
JER: the 2024 JER of the jet calibration (Summer24Prompt24_JRV2_MC), as in Marina's
tree: the `jer_override` of the synchronization parameters (2023 postBPix) is set
back to the JER of the year (`JER_OVERRIDE`).
These differ from the Sync-2024 document (jets in the vetoed regions removed,
HT > 250 GeV, trigger object matching), which Marina's tree does not apply. Saves the variables of Marina's tree:
jets, HH pairing, MET, trigger and L1 bits, MET filters, jet veto map, trigger
scale factor, pileup weight and the per-jet fixed-WP b-tag scale factors from
the BTV json (no MC b-tag efficiencies). See README.md.
"""

import os

import cloudpickle
from pocket_coffea.lib.cut_functions import get_HLTsel
from pocket_coffea.lib.calibrators.common.common import JetsCalibrator, METCalibrator
from pocket_coffea.lib.weights.common.common import common_weights
from pocket_coffea.parameters import defaults
from pocket_coffea.parameters.cuts import passthrough
from pocket_coffea.utils.configurator import Configurator

import configs.HH4b_common.trigger_sf as trigger_sf
from configs.HH4b_common.approaches import resolve_approach_options
from configs.HH4b_common.config_files.configurator_tools import get_columns_list
from configs.HH4b_common.config_files.default_config import (
    default_config_options_dict,
)
from configs.HH4b_common.custom_cuts_common import hh4b_presel_synchronization
from configs.HH4b_common.trigger_sf import SF_trigger
from configs.HH4b_synchronization.workflow_marina import (
    BTAG_SF_COLUMNS,
    MarinaSyncHH4bProcessor,
)
from configs.HH4b_synchronization.workflow_trigger import TRIGGER_FILTER_BITS

localdir = os.path.dirname(os.path.abspath(__file__))
year = ["2024"]

config_options_dict = default_config_options_dict | {
    "approach": "synchronization",
    # D_HH pairing (minimum distance to the diagonal)
    "run2": True,
    "vbf_analysis": True,
    "max_num_jets_higgs_pairing": 4,
    "trigger_sf": True,
    # as in Marina's tree: the jets in the vetoed regions are kept (flags saved)
    "jet_veto_map_mode": "none",
}

# Trigger scale factors: correctionlib file and observables of each filter.
# - params/trigger_scale_factors_2024.yaml: measured efficiency points for data and MC
# - params/trigger_scale_factors_2024_datafit.yaml: fit for data, measured points for
#   MC, as in Marina's tree (same bins and errors)
# Produced by scripts/convert_trigger_sf_to_correctionlib.py (--central-data,
# --central-mc), see README.md.
TRIGGER_SF_PARAMS = f"{localdir}/params/trigger_scale_factors_2024_datafit.yaml"

default_parameters = defaults.get_default_parameters()
defaults.register_configuration_dir("config_dir", localdir)
common_params = f"{localdir}/../HH4b_common/params"
parameters = defaults.merge_parameters_from_files(
    default_parameters,
    f"{common_params}/object_preselection_synchronization_approach.yaml",
    # saved jet collections (JetSync, JetSyncNoPt) and JetCuts
    f"{localdir}/params/object_preselection_trigger_sync.yaml",
    f"{common_params}/triggers.yaml",
    # filters of the HLT paths: per-filter trigger object matching
    f"{common_params}/trigger_object_filters.yaml",
    f"{common_params}/variations.yaml",
    f"{common_params}/btagging_multipleWP.yaml",
    f"{common_params}/btagging_sampleGroups.yaml",
    f"{localdir}/params/jets_calibration_regression_json_synchronization.yaml",
    # 2024 trigger scale factors, converted from the ROOT efficiencies (README.md)
    TRIGGER_SF_PARAMS,
    update=True,
)

# JER: Marina's tree of 15/12/2026 uses the 2024 JER (Summer24Prompt24_JRV2_MC) of the
# jet calibration. The `jets_calibration.jer_override` of
# jets_calibration_regression_json_synchronization.yaml (2023 postBPix JER for 2024,
# used for her earlier trees) is pointed back to the JER of the year of each jet type
# (same json and tag as the jet calibration): the smearing is the one of the jet
# calibration (same inputs and random seed), and the override smearing still saves the
# JER gen matching (`jer_pt_gen`, `jer_gen_matched`). Set JER_OVERRIDE = True to keep
# the 2023 postBPix JER.
JER_OVERRIDE = False
if not JER_OVERRIDE:
    for y in year:
        overrides = parameters.jets_calibration.get("jer_override", {}).get(y, {})
        for jet_type in list(overrides):
            calib = parameters.jets_calibration.jet_types[jet_type][y]
            overrides[jet_type] = {
                "json_path": calib.json_path,
                "jer": calib.jer,
                "jer_jet_type": jet_type,
            }

# MET: Type-1 PuppiMET recomputed by PocketCoffea's METCalibrator (after the
# JetsCalibrator) from RawPuppiMET, with the jets of the standard 2024 JEC (`JetDefault`,
# no pt regression) and the low-pt jets (`CorrT1METJet`): muon-subtracted raw pt,
# corrected pt > 15 GeV, EM fraction < 0.9. The saved `PuppiMET` is the recomputed one
# (`RawPuppiMET` is saved too). MET_PROPAGATE_JER: propagate the JER smearing of the jets
# to the MET (True, PocketCoffea default) or only the JEC (False, as Marina's tree); the
# environment variable SYNC_MET_PROPAGATE_JER=0/1 overrides it.
MET_PROPAGATE_JER = os.environ.get("SYNC_MET_PROPAGATE_JER", "1") != "0"
for y in year:
    parameters.met_calibration[y].Jet_collection = "JetDefault"
    parameters.met_calibration[y].propagate_jer = MET_PROPAGATE_JER

sync_triggers = sorted(
    {t for y in year for trgs in parameters.HLT_triggers[y].values() for t in trgs}
)
sync_l1 = [
    "HTT280er",
    "HTT280er_QuadJet_70_55_40_35_er2p5",
    "HTT320er",
    "HTT320er_QuadJet_70_55_40_40_er2p5",
    "HTT320er_QuadJet_80_60_er2p1_45_40_er2p3",
    "HTT320er_QuadJet_80_60_er2p1_50_45_er2p3",
    "HTT360er",
    "Mu6_HTT240er",
]
sync_flags = sorted(
    {
        f
        for y in year
        for f in list(parameters.event_flags[y]) + list(parameters.event_flags_data[y])
    }
)
trigger_filters = [
    c["name"].removeprefix("sf_")
    for c in parameters.trigger_scale_factors[year[0]]["corrections"]
]
common_weights_list = ["genWeight", "lumi", "XS", "pileup", SF_trigger.name]

TRIGGER_MATCHING_COLUMNS = ["trig_matched"] + [
    f"trig_matched_{name}" for name in TRIGGER_FILTER_BITS
]
# jet variables of Marina's tree (ak4_*); the regression branches are the
# UParT ones (2024-2025)
JET_COLUMNS = (
    [
        "index",
        "pt",
        "pt_default",
        "pt_regressed",
        "pt_raw_default",
        "mass",
        "mass_raw_default",
        "eta",
        "phi",
        "btagB",
        "btagPNetB",
        # number of WPs passed (0-5: L, M, T, XT, XXT of UParT)
        "btagB_5wp",
        "btagQvG",
        "jec_factor",
        "jer_factor",
        "jec_factor_default",
        "jer_factor_default",
        "UParTAK4RegPtRawCorr",
        "UParTAK4RegPtRawCorrNeutrino",
        "pt_raw_res",
        # jet ID inputs and other NanoAOD variables
        "area",
        "nConstituents",
        "nSVs",
        "chHEF",
        "neHEF",
        "chEmEF",
        "neEmEF",
        "muEF",
        "hfEmEF",
        "hfHEF",
        "chMultiplicity",
        "neMultiplicity",
        "passes_jetvetomap",
        "used_in_dHH",
        # MC truth and JER gen matching
        "hadronFlavour",
        "partonFlavour",
        "provenance_higgs",
        "jer_pt_gen",
        "jer_gen_matched",
    ]
    + TRIGGER_MATCHING_COLUMNS
    # fixed-WP b-tag SFs of the BTV json: btagSF_<WP>[_up|_down]
    + BTAG_SF_COLUMNS
)

column_list = get_columns_list(
    {
        "HLT": sync_triggers,
        "L1": sync_l1,
        "Flag": sync_flags,
        # recomputed by the METCalibrator (MET_PROPAGATE_JER)
        "PuppiMET": ["pt", "phi"],
        "RawPuppiMET": ["pt", "phi"],
        "Pileup": ["nTrueInt"],
        "Rho": ["fixedGridRhoFastjetAll"],
        "events": [
            "run",
            "luminosityBlock",
            "genWeight",
            "nJetGood",
            "nElectronGood",
            "nMuonGood",
            "passJetVetoMap",
            # per-filter trigger object matching (trigger efficiency measurement)
            "pass_trigger_filter_matching",
            "ak4_h1b1_index",
            "ak4_h1b2_index",
            "ak4_h2b1_index",
            "ak4_h2b2_index",
            # trigger scale factor: total, per filter and its observables
            "trgSF_central",
            "trgSF_up",
            "trgSF_down",
        ]
        + [f"trgSF_{f}" for f in trigger_filters]
        + [f"trgVar_{f}" for f in trigger_filters]
        + [f"weight_single_{w}" for w in common_weights_list],
        # JetGood: the selected jets; JetSync: pt > 15 GeV, |eta| < 4.7, tight
        # ID (as Marina's ak4 jets); JetSyncNoPt: as JetSync without pt threshold
        "JetGood": ["index", "pt", "eta", "phi", "btagB", "btagPNetB"]
        + TRIGGER_MATCHING_COLUMNS,
        "JetSync": JET_COLUMNS,
        "JetSyncNoPt": JET_COLUMNS,
        "ElectronGood": ["pt", "eta", "phi"],
        "MuonGood": ["pt", "eta", "phi"],
    }
)

# Marina's cuts: `hh4b_presel_synchronization` (lepton veto, >= 4 jets with
# pt > 30 GeV, >= 2 medium b-tagged jets with pt > 25 GeV) without the HT cut and
# the trigger object matching, with the pt field of the approach
resolved_options = resolve_approach_options(config_options_dict)
preselection = hh4b_presel_synchronization(
    resolved_options["preselection_pt_field"],
    lepton_veto=True,
    ht_cut=False,
    trigger_matching=False,
)

cfg = Configurator(
    parameters=parameters,
    datasets={
        "jsons": [
            f"{localdir}/datasets/signal_ggF_HH4b_synchronization.json",
        ],
        "filter": {
            "samples": ["GluGlutoHHto4B_kl-1p00_kt-1p00_c2-0p00_synchronization"],
            "samples_exclude": [],
            "year": year,
        },
        "subsamples": {},
    },
    workflow=MarinaSyncHH4bProcessor,
    workflow_options=config_options_dict,
    # Marina's cutflow: HLT only
    skim=[get_HLTsel()],
    preselections=[preselection],
    categories={"baseline": [passthrough]},
    weights_classes=common_weights + [SF_trigger],
    calibrators=[JetsCalibrator, METCalibrator],
    weights={"common": {"inclusive": common_weights_list, "bycategory": {}}},
    variations={
        "weights": {"common": {"inclusive": [], "bycategory": {}}, "bysample": {}},
        "shape": {"common": {"inclusive": []}},
    },
    variables={},
    columns={"common": {"inclusive": column_list, "bycategory": {}}},
)
cloudpickle.register_pickle_by_value(trigger_sf)
