import dataclasses
import os

import cloudpickle
from configs.HH4b_common.config_files.__config_file__ import (
    config_options_dict,
)
from pocket_coffea.lib.weights.common.common import common_weights
from pocket_coffea.parameters import defaults
from pocket_coffea.parameters.cuts import passthrough
from pocket_coffea.parameters.histograms import *
from pocket_coffea.utils.configurator import Configurator
from pocket_coffea.lib.calibrators.common import JetsCalibrator,METCalibrator

import configs.HH4b_common.custom_cuts_common as cuts
import configs.HH4b_common.trigger_sf as trigger_sf
from configs.HH4b_common.trigger_sf import SF_trigger
import utils_configs.quantile_transformer as quantile_transformer
from configs.HH4b_common.config_files.configurator_tools import (
    DEFAULT_JET_COLUMNS_DICT,
    SPANET_VBF_TRAINING_DEFAULT_COLUMNS_BTWP,
    SPANET_VBF_TRAINING_JET_TOTAL_COLUMNS,
    SPANET_TRAINING_DEFAULT_COLUMNS_BTWP,
    create_DNN_columns_list,
    define_categories,
    define_single_category,
    define_preselection,
    VBF_SELECTED_PAIR_COLUMNS,
    get_columns_list,
    get_variables_dict,
    with_fw_momenta_columns,
)
from configs.HH4b_common.custom_weights import (
    bkg_morphing_dnn_weight,
)
from configs.HH4b_common.vbf_jet_collections import (
    applies_pairing,
    get_vbf_jet_collection,
)
from configs.VBF_HH4b.workflow import VBFHH4bProcessor


##########################################################################

# regions
BASELINE = False
VBF_REGIONS = False
SIGNAL_REGION = False
# Extend the signal region to the ZZ, ZH and HZ mass windows (the control region is
# the rest of the mass plane) instead of using the circular HH regions, for the
# categories of the modes below (e.g. 4b_ZZ_ZH_HZ_signal_region)
ZZ_ZH_HZ_REGIONS = False

# modes
SPANET_TRAINING = False
DATA_SCULPTING = False
TRAIN_BKG_MORPHING = True
APPLY_BKG_MORPHING = False
# Inputs for the signal/background classifier: same categories and columns as
# TRAIN_BKG_MORPHING, but for the MC samples (official ggF and VBF), not data.
# The ZZ and ZH samples are added only with ZZ_ZH_HZ_REGIONS = True
TRAIN_SB_CLASSIFIER = True


# year = ["2022_postEE", "2022_preEE", "2023_preBPix", "2023_postBPix", "2024", "2025"]
year = ["2024"]
# year = ["2025"]
# year = ["2022_postEE"]

# Trigger scale factor: `sf_trigger` weight (simulated events only), with the
# `trigger_scale_factors` parameters of HH4b_common/params/trigger_scale_factors.yaml
# (2024: data efficiency from the fit, MC efficiency from the measured points, as in
# configs/HH4b_synchronization/HH4b_synchronization_marina.py). Overrides the
# `trigger_sf` option of the config options; the correctionlib file of every year in
# `year` must exist. TRIGGER_SF_VARIATIONS: also store the up/down variations
# (None: keep the `trigger_sf_variations` option).
TRIGGER_SF = True
TRIGGER_SF_VARIATIONS = None

# Parameter files of configs/HH4b_common/params merged after the default ones,
# e.g. ["object_preselection_JetVBF_no_btag_cut.yaml"]
EXTRA_PARAMETER_FILES = []

# Optional overrides of the settings above from the config options file, so that
# an options file fixes its own year and running mode and the template does not
# have to be edited by hand, e.g.
#   "vbf_config_overrides": {"year": ["2025"], "SPANET_TRAINING": True,
#                            "TRAIN_BKG_MORPHING": False, "TRAIN_SB_CLASSIFIER": False,
#                            "TRIGGER_SF": False}
# The key is removed from the options passed to the workflow.
VBF_CONFIG_OVERRIDABLE = (
    "BASELINE",
    "VBF_REGIONS",
    "SIGNAL_REGION",
    "ZZ_ZH_HZ_REGIONS",
    "SPANET_TRAINING",
    "DATA_SCULPTING",
    "TRAIN_BKG_MORPHING",
    "APPLY_BKG_MORPHING",
    "TRAIN_SB_CLASSIFIER",
    "year",
    "TRIGGER_SF",
    "TRIGGER_SF_VARIATIONS",
    "EXTRA_PARAMETER_FILES",
)
for _name, _value in (config_options_dict.pop("vbf_config_overrides", None) or {}).items():
    if _name not in VBF_CONFIG_OVERRIDABLE:
        raise ValueError(
            f"vbf_config_overrides: {_name} cannot be overridden "
            f"(allowed: {', '.join(VBF_CONFIG_OVERRIDABLE)})"
        )
    globals()[_name] = _value

##########################################################################


localdir = os.path.dirname(os.path.abspath(__file__))

# Loading default parameters
default_parameters = defaults.get_default_parameters()
defaults.register_configuration_dir("config_dir", localdir)

# adding object preselection
parameters = defaults.merge_parameters_from_files(
    default_parameters,
    f"{localdir}/../HH4b_common/params/object_preselection_{config_options_dict['approach']}_approach.yaml",
    f"{localdir}/../HH4b_common/params/triggers.yaml",
    # filters of the HLT paths: per-filter trigger object matching of the
    # synchronization approach preselection (`trigger_matching_mode: "filters"`)
    f"{localdir}/../HH4b_common/params/trigger_object_filters.yaml",
    f"{localdir}/../HH4b_common/params/trigger_scale_factors.yaml",
    f"{localdir}/../HH4b_common/params/variations.yaml",
    f"{localdir}/../HH4b_common/params/btagging_multipleWP.yaml",
    f"{localdir}/../HH4b_common/params/btagging_sampleGroups.yaml",
    f"{localdir}/../HH4b_common/params/jets_calibration_regression_json.yaml",
    *[f"{localdir}/../HH4b_common/params/{f}" for f in EXTRA_PARAMETER_FILES],
    update=True,
)

config_options_dict["trigger_sf"] = TRIGGER_SF
if TRIGGER_SF_VARIATIONS is not None:
    config_options_dict["trigger_sf_variations"] = TRIGGER_SF_VARIATIONS
if config_options_dict["trigger_sf"]:
    for y in year:
        if y not in parameters.trigger_scale_factors:
            raise ValueError(
                f"trigger_sf: no trigger scale factors for {y} in "
                "HH4b_common/params/trigger_scale_factors.yaml (set TRIGGER_SF = False)"
            )
        if not os.path.exists(parameters.trigger_scale_factors[y].file):
            raise FileNotFoundError(
                f"trigger_sf: correctionlib file of {y} not found: "
                f"{parameters.trigger_scale_factors[y].file} (produce it with "
                "scripts/convert_trigger_sf_to_correctionlib.py or set TRIGGER_SF = False)"
            )

if config_options_dict["save_chunk"]:
    config_options_dict["dump_columns_as_arrays_per_chunk"] = config_options_dict[
        "save_chunk"
    ]

# Define the variables to save
variables_dict = get_variables_dict(
    year,
    config_options_dict,
    CLASSIFICATION=False,
    VBF_VARIABLES=False,
    BKG_MORPHING=False,  # bool(onnx_model_dict["bkg_morphing_dnn"]),
    SCORE=bool(config_options_dict["sig_bkg_dnn"]),
    RUN2=config_options_dict["run2"],
    SPANET=bool(config_options_dict["spanet"]),
)

# Define the preselection to apply
preselection = define_preselection(config_options_dict)


# Define the samples to process
sample_spanet_ggF_list = [
    "GluGlutoHHto4B_spanet_kl-1p00_kt-1p00_c2-0p00_skimmed",
    "GluGlutoHHto4B_spanet_kl-m2p00_kt-1p00_c2-0p00_skimmed",
    "GluGlutoHHto4B_spanet_kl-m1p00_kt-1p00_c2-0p00_skimmed",
    "GluGlutoHHto4B_spanet_kl-5p00_kt-1p00_c2-0p00_skimmed",
    "GluGlutoHHto4B_spanet_kl-2p45_kt-1p00_c2-0p00_skimmed",
    "GluGlutoHHto4B_spanet_kl-0p00_kt-0p00_c2-0p00_skimmed",
    "GluGlutoHHto4B_spanet_kl-3p50_kt-1p00_c2-0p00_skimmed",
    "GluGlutoHHto4B_spanet_kl-4p00_kt-1p00_c2-0p00_skimmed",
    "GluGlutoHHto4B_spanet_kl-3p00_kt-1p00_c2-0p00_skimmed",
    "GluGlutoHHto4B_spanet_kl-2p00_kt-1p00_c2-0p00_skimmed",
    "GluGlutoHHto4B_spanet_kl-1p50_kt-1p00_c2-0p00_skimmed",
    "GluGlutoHHto4B_spanet_kl-0p50_kt-1p00_c2-0p00_skimmed",
]

sample_VBF_list = [
    "VBFHHto4B_CV_1p74_C2V_1p37_C3_14p4",
    "VBFHHto4B_CV_m0p012_C2V_0p030_C3_10p2",
    "VBFHHto4B_CV_m0p758_C2V_1p44_C3_m19p3",
    "VBFHHto4B_CV_m0p962_C2V_0p959_C3_m1p43",
    "VBFHHto4B_CV_m1p21_C2V_1p94_C3_m0p94",
    "VBFHHto4B_CV_m1p60_C2V_2p72_C3_m1p36",
    "VBFHHto4B_CV_m1p83_C2V_3p57_C3_m3p39",
    # ###################################################################### #
    # !!!!!!!!!!!!!!!!!!!!!!!!!! HUGE WARNING !!!!!!!!!!!!!!!!!!!!!!!!!!!!!! #
    # The `pm` in `pm2p12` stands for plus/minus and is NOT a typo: the      #
    # official production names this SAME physics point CV-m2p12 (MINUS) in  #
    # 2022/2023 and CV-2p12 (PLUS) in 2024. To have a single sample across   #
    # all the years, both are renamed to `pm2p12` in                         #
    # configs/HH4b_common/datasets/signal_VBF_HH4b_skimmed_pnfs_redirector.  #
    # json (dataset key + `sample` field only: `das_names` and the file      #
    # paths keep the original per-year names).                               #
    # ###################################################################### #
    "VBFHHto4B_CV_pm2p12_C2V_3p87_C3_m5p96",
    "VBFHHto4B_CV_1_C2V_0_C3_1",
    "VBFHHto4B_CV_1_C2V_1_C3_1",
]

sample_official_ggF_list = [
    "GluGlutoHHto4B_kl-0p00_kt-1p00_c2-0p00",
    "GluGlutoHHto4B_kl-1p00_kt-1p00_c2-0p00",
    "GluGlutoHHto4B_kl-2p45_kt-1p00_c2-0p00",
    "GluGlutoHHto4B_kl-5p00_kt-1p00_c2-0p00",
    # new samples for 2024
    #     "GluGlutoHHto4B_kl-1p00_kt-1p00_c2-0p10",
    #     "GluGlutoHHto4B_kl-1p00_kt-1p00_c2-0p35",
    #     "GluGlutoHHto4B_kl-0p00_kt-1p00_c2-1p00",
    #     "GluGlutoHHto4B_kl-m20p00_kt-1p00_c2-2p24",
    #     "GluGlutoHHto4B_kl-1p00_kt-1p00_c2-3p00",
    #     "GluGlutoHHto4B_kl-1p00_kt-1p00_c2-m2p00",
]

sample_ZZ_ZH_list = ["ZZTo4B01j", "ggZH_HToBB_ZToBB", "ZH_ZToBB_HToBB"]

sample_data_jme_list = ["DATA_JetMET_HH4bResolved"]

sample_data_parkinghh_list = ["DATA_ParkingHH"]

# 2024 data of the mass sculpting studies (DATA_SCULPTING): a few files of every
# 2024 ParkingHH era (5.5% of the files of each era, evenly spaced), about the
# events of era I alone (~29M skimmed events, estimated from the metadata of
# DATA_ParkingHH_HH4bResolved_skimmed_pnfs_redirector.json), one dataset per era
sample_data_mass_sculpting_list = ["DATA_ParkingHH_MassSculpting"]

# Years in which each group of samples exists in the skimmed dataset JSONs
# (JetMET and ParkingHH cover complementary eras of 2023_preBPix: Cv1-2 / Cv3-4)
ALL_RUN3_YEARS = [
    "2022_preEE",
    "2022_postEE",
    "2023_preBPix",
    "2023_postBPix",
    "2024",
    "2025",
]
sample_groups_years = {
    "spanet_ggF": (sample_spanet_ggF_list, ["2022_postEE"]),
    "official_ggF": (sample_official_ggF_list, ALL_RUN3_YEARS),
    "VBF": (sample_VBF_list, ALL_RUN3_YEARS),
    "ZZ_ZH": (
        sample_ZZ_ZH_list,
        ["2022_postEE", "2023_preBPix", "2023_postBPix", "2024", "2025"],
    ),
    "data_jme": (sample_data_jme_list, ["2022_preEE", "2022_postEE", "2023_preBPix"]),
    "data_parkinghh": (
        sample_data_parkinghh_list,
        ["2023_preBPix", "2023_postBPix", "2024"],
    ),
    "data_mass_sculpting": (sample_data_mass_sculpting_list, ["2024"]),
}

# Groups of samples to process depending on the running mode
sample_groups = []
if APPLY_BKG_MORPHING or TRAIN_BKG_MORPHING:
    sample_groups += ["data_jme", "data_parkinghh"]
elif DATA_SCULPTING:
    # mass sculpting: in 2024 the reduced sample of all the eras, not the whole
    # ParkingHH data (the samples are selected for all the years at once)
    if "2024" in year and any(y.startswith("2023") for y in year):
        raise ValueError(
            "DATA_SCULPTING: run 2024 (DATA_ParkingHH_MassSculpting) separately "
            "from 2023 (DATA_ParkingHH)"
        )
    sample_groups += ["data_jme"] + (
        ["data_mass_sculpting"] if "2024" in year else ["data_parkinghh"]
    )
if TRAIN_SB_CLASSIFIER:
    sample_groups += ["official_ggF", "VBF"] + (
        ["ZZ_ZH"] if ZZ_ZH_HZ_REGIONS else []
    )
if SPANET_TRAINING:
    sample_groups += ["spanet_ggF", "official_ggF", "VBF", "ZZ_ZH"]
if not sample_groups:
    sample_groups += ["official_ggF", "VBF", "ZZ_ZH", "data_jme", "data_parkinghh"]

# Keep only the groups available in at least one of the requested years
sample_list = [
    sample
    for group in sample_groups
    if any(y in sample_groups_years[group][1] for y in year)
    for sample in sample_groups_years[group][0]
]
if not sample_list:
    raise ValueError(f"No samples available for years {year} and groups {sample_groups}")


# Define the categories to save
categories_dict = define_categories(
    bkg_morphing_dnn=config_options_dict["bkg_morphing_dnn"],
    blind=config_options_dict["blind"],
    spanet=config_options_dict["spanet"],
    run2=config_options_dict["run2"],
    vr1=config_options_dict["vr1"],
    vbf_analysis=config_options_dict["vbf_analysis"],
    vbf_discriminator=config_options_dict["vbf_discriminator"],
    ggf_vbf_threshold=config_options_dict["ggf_vbf_threshold"],
    approach=config_options_dict["approach"],
)
categories_dict.pop("4b_region", None)

if BASELINE:
    categories_dict = {"baseline": [passthrough]}

# String in the category names selecting the extended regions
ext = "ZZ_ZH_HZ_" if ZZ_ZH_HZ_REGIONS else ""

if SPANET_TRAINING or DATA_SCULPTING:
    categories_dict = {}
    categories_dict = define_single_category("4b_region")
    if SIGNAL_REGION:
        categories_dict |= define_single_category(f"4b_{ext}signal_region")
    if VBF_REGIONS:
        # VBF jets of the SPANet inputs (or the selected pair with a pairing)
        vbf_jet_coll = get_vbf_jet_collection(
            config_options_dict["spanet"], config_options_dict["run2"]
        )
        categories_dict |= define_single_category(
            "vbf_best_candidates_6_jets_nokincut_4b_region",
            vbf_jet_coll=vbf_jet_coll,
        )
        # categories_dict |= define_single_category(
        #     "vbf_best_candidates_6_jets_4b_region", vbf_jet_coll=vbf_jet_coll
        # )
        if SIGNAL_REGION:
            categories_dict |= define_single_category(
                f"vbf_best_candidates_6_jets_nokincut_4b_{ext}signal_region",
                vbf_jet_coll=vbf_jet_coll,
            )
            categories_dict |= define_single_category(
                f"vbf_best_candidates_6_jets_4b_{ext}signal_region",
                vbf_jet_coll=vbf_jet_coll,
            )

if TRAIN_BKG_MORPHING or TRAIN_SB_CLASSIFIER:
    categories_dict = define_single_category(f"4b_{ext}control_region")
    categories_dict |= define_single_category(f"2b_{ext}control_region_preW")
    categories_dict |= define_single_category(f"4b_{ext}signal_region")
    categories_dict |= define_single_category(f"2b_{ext}signal_region_preW")

if APPLY_BKG_MORPHING:
    categories_dict = {}
    categories_dict |= define_single_category(f"2b_{ext}control_region_postW")
    categories_dict |= define_single_category(f"4b_{ext}signal_region")
    categories_dict |= define_single_category(f"2b_{ext}signal_region_postW")

column_list = []

# Add SPANet training inputs
if not config_options_dict["spanet"] and not config_options_dict["run2"]:
    # JetGood inputs (Higgs/Z pairing): also with the VBF analysis when
    # `spanet_inputs_jet_good` is set, to produce both kinds of inputs at once
    if not config_options_dict["vbf_analysis"] or config_options_dict.get(
        "spanet_inputs_jet_good", False
    ):
        column_list += get_columns_list(
            SPANET_TRAINING_DEFAULT_COLUMNS_BTWP, not config_options_dict["save_chunk"]
        )
    if config_options_dict["vbf_analysis"]:
        column_list += get_columns_list(
            with_fw_momenta_columns(
                SPANET_VBF_TRAINING_DEFAULT_COLUMNS_BTWP, # SPANET_VBF_TRAINING_JET_TOTAL_COLUMNS
                config_options_dict["max_order_FW"],
                config_options_dict["FW_momenta_norms"],
            ),
            not config_options_dict["save_chunk"],
        )
elif (
    config_options_dict["vbf_matching_after_higgs_pairing"]
    and not config_options_dict["run2"]
):
    column_list += get_columns_list(
        with_fw_momenta_columns(
            SPANET_VBF_TRAINING_DEFAULT_COLUMNS_BTWP, # SPANET_VBF_TRAINING_JET_TOTAL_COLUMNS
            config_options_dict["max_order_FW"],
            config_options_dict["FW_momenta_norms"],
        ),
        not config_options_dict["save_chunk"],
    )
    column_list += get_columns_list(
        SPANET_TRAINING_DEFAULT_COLUMNS_BTWP, not config_options_dict["save_chunk"]
    )
    if config_options_dict["dnn_variables"]:
        total_input_columns = (
            config_options_dict["sig_bkg_dnn_input_variables"]
            | config_options_dict["bkg_morphing_dnn_input_variables"]
            | config_options_dict["vbf_discriminator_input_variables"]
            | {"year": ["events", "year"]}
        )
        column_list += create_DNN_columns_list(
            False,
            not config_options_dict["save_chunk"],
            total_input_columns,
            btag=False,
        )

else:
    # Define the other columns to save
    total_input_columns = {}

    if config_options_dict["spanet"]:
        total_input_columns |= {
            "Delta_pairing_probabilities": ["events", "Delta_pairing_probabilities"],
            "Arctanh_Delta_pairing_probabilities": [
                "events",
                "Arctanh_Delta_pairing_probabilities",
            ],
            "Binned_Arctanh_Delta_pairing_probabilities": [
                "events",
                "Binned_Arctanh_Delta_pairing_probabilities",
            ],
            "Padded_Arctanh_Delta_pairing_probabilities": [
                "events",
                "Padded_Arctanh_Delta_pairing_probabilities",
            ],
        }

    if config_options_dict["dnn_variables"]:
        total_input_columns |= (
            config_options_dict["sig_bkg_dnn_input_variables"]
            | config_options_dict["bkg_morphing_dnn_input_variables"]
            | config_options_dict["vbf_discriminator_input_variables"]
            | {"year": ["events", "year"]}
        )
    else:
        total_input_columns |= DEFAULT_JET_COLUMNS_DICT
    if BASELINE:
        total_input_columns |= DEFAULT_JET_COLUMNS_DICT

    column_list += create_DNN_columns_list(
        False, not config_options_dict["save_chunk"], total_input_columns, btag=False
    )
    # Add special columns
    if config_options_dict["sig_bkg_dnn"]:
        column_list += get_columns_list({"events": ["sig_bkg_dnn_score"]})
    if config_options_dict["vbf_discriminator"]:
        column_list += get_columns_list({"events": ["VBF_ggF_score"]})

# Save the VBF pair assigned after the pairing (SPANet or Run 2), ordered by pt,
# with its mjj, deta and centrality: the one used by the VBF categories. When
# creating the SPANet training inputs the VBF jets are instead the first two of
# `JetGoodVBFMergedProvVBFPadded`, saved with the training columns above
if config_options_dict["vbf_analysis"] and applies_pairing(
    config_options_dict["spanet"], config_options_dict["run2"]
):
    column_list += get_columns_list(
        VBF_SELECTED_PAIR_COLUMNS, not config_options_dict["save_chunk"]
    )

# Columns that only exist for MC (pt-flattening weights and pt-flattened
# collections), removed for data samples to avoid crashing
MC_ONLY_COLUMN_PATTERNS = ["PtFlatten", "random_pt_weights"]


def remove_mc_only_columns(columns):
    filtered_columns = []
    for col in columns:
        if any(pattern in col.collection for pattern in MC_ONLY_COLUMN_PATTERNS):
            continue
        kept = [
            c
            for c in col.columns
            if not any(pattern in c for pattern in MC_ONLY_COLUMN_PATTERNS)
        ]
        if kept:
            filtered_columns.append(dataclasses.replace(col, columns=kept))
    return filtered_columns


bysample_bycategory_column_dict = {}
for sample in sample_list:
    bysample_bycategory_column_dict[sample] = {
        "inclusive": [],
        "bycategory": {},
    }
    for category in categories_dict.keys():
        bysample_bycategory_column_dict[sample]["bycategory"][category] = (
            (remove_mc_only_columns(column_list) if "DATA" in sample else column_list)
            + (
                get_columns_list({"events": ["bkg_morphing_spread_dnn_weights"]})
                if "DATA" in sample
                and config_options_dict["bkg_morphing_spread_dnn"]
                and "postW" in category
                else []
            )
        )


# Define the weights to apply
# The trigger scale factor is applied only if requested: it needs the correctionlib
# file with the per-filter efficiencies referenced in
# `HH4b_common/params/trigger_scale_factors.yaml` (see
# `HH4b_common/docs/trigger_scale_factors.md`). The weight is
# implemented by `SF_trigger` in `configs.HH4b_common.trigger_sf` (name
# "sf_trigger"), self-contained in this repository.
common_weights_list = ["genWeight", "lumi", "XS"] + (
    [SF_trigger.name] if config_options_dict.get("trigger_sf", False) else []
)
common_weights_variations = (
    [SF_trigger.name]
    if config_options_dict.get("trigger_sf", False)
    and config_options_dict.get("trigger_sf_variations", False)
    else []
)

bysample_bycategory_weight_dict = {}
for sample in sample_list:
    if "DATA" in sample:
        bysample_bycategory_weight_dict[sample] = {"inclusive": [], "bycategory": {}}
        for category in categories_dict.keys():
            if "postW" in category:
                bysample_bycategory_weight_dict[sample]["bycategory"][category] = [
                    "bkg_morphing_dnn_weight"
                ]

cfg = Configurator(
    parameters=parameters,
    datasets={
        "jsons": [
            f"{localdir}/../HH4b_common/datasets/signal_VBF_HH4b_skimmed_pnfs_redirector.json",
            f"{localdir}/../HH4b_common/datasets/signal_ggF_HH4b_spanet_skimmed_pnfs_redirector.json",
            f"{localdir}/../HH4b_common/datasets/signal_ggF_HH4b_official_skimmed_pnfs_redirector.json",
            f"{localdir}/../HH4b_common/datasets/background_ZZ_ZH_private_skimmed_22EE_23_24_hadd.json",
            f"{localdir}/../HH4b_common/datasets/DATA_JetMET_HH4bResolved_skimmed_pnfs_redirector.json",
            f"{localdir}/../HH4b_common/datasets/DATA_ParkingHH_HH4bResolved_skimmed_pnfs_redirector.json",
            f"{localdir}/../HH4b_common/datasets/DATA_ParkingHH_2024_MassSculpting_skimmed_pnfs_redirector.json",
        ],
        "filter": {
            "samples": sample_list,
            "samples_exclude": [],
            "year": year,
        },
        "subsamples": {},
    },
    workflow=VBFHH4bProcessor,
    workflow_options=config_options_dict,
    skim=cuts.skimming_cut_list(config_options_dict),
    preselections=preselection,
    categories=categories_dict,
    weights_classes=common_weights
    + [SF_trigger]
    + ([bkg_morphing_dnn_weight] if not BASELINE else []),
    weights={
        "common": {
            "inclusive": common_weights_list,
            "bycategory": {},
        },
        "bysample": bysample_bycategory_weight_dict,
    },
    calibrators=[JetsCalibrator, METCalibrator],
    variations={
        "weights": {
            "common": {
                "inclusive": common_weights_variations,
                "bycategory": {},
            },
            "bysample": {},
        },
        # "shape": {
        #     "common": {
        #         # "inclusive": ["jet_calibration"]
        #         },
        #     }
    },
    variables=variables_dict,
    columns={
        "common": {
            "inclusive": [],
            "bycategory": {},
        },
        "bysample": bysample_bycategory_column_dict,
    },
)
cloudpickle.register_pickle_by_value(quantile_transformer)
# Makes the `SF_trigger` weight and the `jet_pt`/`alljet_ht`/`calojet_ht`/
# `atanh_btag_mean` observables of `trigger_scale_factors.yaml` (see `trigger_sf.py`)
# available to the workers.
cloudpickle.register_pickle_by_value(trigger_sf)
