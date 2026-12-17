"""Synchronization of the trigger scale factor and of the trigger object matching.

Same events and jets as HH4b_synchronization.py, but with the object selections of
`approach: "synchronization"`. Only >= 4 JetCuts jets are required: every other
preselection (including the trigger object matching) is saved as a `pass_*` flag.
See README.md.
"""

import os

import cloudpickle
from pocket_coffea.lib.calibrators.common.common import JetsCalibrator
from pocket_coffea.lib.weights.common.common import common_weights
from pocket_coffea.parameters import defaults
from pocket_coffea.parameters.cuts import passthrough
from pocket_coffea.utils.configurator import Configurator

import configs.HH4b_common.trigger_sf as trigger_sf
import configs.HH4b_synchronization.custom_cuts as sync_cuts
from configs.HH4b_common.config_files.configurator_tools import get_columns_list
from configs.HH4b_common.config_files.default_config import (
    default_config_options_dict,
)
from configs.HH4b_common.trigger_sf import SF_trigger
from configs.HH4b_synchronization.workflow_trigger import (
    TRIGGER_FILTER_BITS,
    TriggerSyncHH4bProcessor,
)

localdir = os.path.dirname(os.path.abspath(__file__))
year = ["2024"]

config_options_dict = default_config_options_dict | {
    "approach": "synchronization",
    # D_HH pairing (minimum distance to the diagonal)
    "run2": True,
    "vbf_analysis": True,
    "max_num_jets_higgs_pairing": 4,
    "trigger_sf": True,
}

default_parameters = defaults.get_default_parameters()
defaults.register_configuration_dir("config_dir", localdir)
common_params = f"{localdir}/../HH4b_common/params"
parameters = defaults.merge_parameters_from_files(
    default_parameters,
    f"{common_params}/object_preselection_synchronization_approach.yaml",
    f"{localdir}/params/object_preselection_trigger_sync.yaml",
    f"{common_params}/triggers.yaml",
    # filters of the HLT paths: per-filter trigger object matching
    f"{common_params}/trigger_object_filters.yaml",
    f"{common_params}/variations.yaml",
    f"{common_params}/btagging_multipleWP.yaml",
    f"{common_params}/btagging_sampleGroups.yaml",
    f"{localdir}/params/jets_calibration_regression_json_synchronization.yaml",
    # 2024 trigger scale factors, converted from the ROOT efficiencies (README.md)
    f"{localdir}/params/trigger_scale_factors_2024.yaml",
    update=True,
)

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
JET_COLUMNS = [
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
    "btagB_5wp",
    "btagQvG",
    "jec_factor",
    "jer_factor",
    "UParTAK4RegPtRawCorr",
    "UParTAK4RegPtRawCorrNeutrino",
    "pt_raw_res",
    # the energy fractions enter the calo-HT of the L1 scale factor
    "muEF",
    "chEmEF",
    "neEmEF",
    "chHEF",
    "neHEF",
    "passes_jetvetomap",
    "used_in_dHH",
    "hadronFlavour",
    "partonFlavour",
    "provenance_higgs",
] + TRIGGER_MATCHING_COLUMNS

column_list = get_columns_list(
    {
        "HLT": sync_triggers,
        "L1": sync_l1,
        "Flag": sync_flags,
        "PuppiMET": ["pt", "phi"],
        "Pileup": ["nTrueInt"],
        "events": [
            "run",
            "luminosityBlock",
            "genWeight",
            "nJetGood",
            "nElectronGood",
            "nMuonGood",
            "passJetVetoMap",
            "ak4_h1b1_index",
            "ak4_h1b2_index",
            "ak4_h2b1_index",
            "ak4_h2b2_index",
            # decision of each preselection of the approach
            "pass_lepton_veto",
            "pass_hh4b_presel_second_approach_nobtag",
            # preselection of the synchronization approach (with the jet-level
            # veto map, `jet_veto_map_mode: "jet"`, there is no jet veto map cut:
            # see passJetVetoMap)
            "pass_hh4b_presel_synchronization",
            "pass_trigger_object_matching",
            # per-filter trigger object matching (trigger efficiency measurement)
            "pass_trigger_filter_matching",
            # trigger scale factor: total, per filter and its observables
            "trgSF_central",
            "trgSF_up",
            "trgSF_down",
        ]
        + [f"trgSF_{f}" for f in trigger_filters]
        + [f"trgVar_{f}" for f in trigger_filters]
        + [f"weight_single_{w}" for w in common_weights_list],
        # JetGood: the selected jets; JetSync: pt > 15 GeV, |eta| < 4.7;
        # JetSyncNoPt: as JetSync without pt threshold
        "JetGood": ["index", "pt", "eta", "phi", "btagB", "btagPNetB"]
        + TRIGGER_MATCHING_COLUMNS,
        "JetSync": JET_COLUMNS,
        "JetSyncNoPt": JET_COLUMNS,
        "TrigObjJet": ["pt", "eta", "phi", "filterBits"],
        "ElectronGood": ["pt", "eta", "phi"],
        "MuonGood": ["pt", "eta", "phi"],
    }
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
    workflow=TriggerSyncHH4bProcessor,
    workflow_options=config_options_dict,
    skim=[],
    preselections=[sync_cuts.hh4b_4jets_presel],
    categories={"baseline": [passthrough]},
    weights_classes=common_weights + [SF_trigger],
    calibrators=[JetsCalibrator],
    weights={"common": {"inclusive": common_weights_list, "bycategory": {}}},
    variations={
        "weights": {"common": {"inclusive": [], "bycategory": {}}, "bysample": {}},
        "shape": {"common": {"inclusive": []}},
    },
    variables={},
    columns={"common": {"inclusive": column_list, "bycategory": {}}},
)
cloudpickle.register_pickle_by_value(trigger_sf)
