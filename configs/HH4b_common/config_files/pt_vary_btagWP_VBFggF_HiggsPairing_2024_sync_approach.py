import configs.HH4b_common.dnn_input_variables as dnn_vars


from configs.HH4b_common.config_files.default_config import default_onnx_model_dict as onnx_model_dict

from configs.HH4b_common.config_files.default_config import default_config_options_dict as config_options_dict

# 15_01_01: SPANet inputs, Higgs/Z pairing, 5 jets, ggF + VBF + ZZ + ZH, 2024 (as 11_05_01 / 14_01_01, synchronization approach)
# Synchronization approach (configs/HH4b_common/docs/approaches.md): lepton veto,
# JetGood, pT regression, JER, jet veto map (jet level) and the Sync-2024 event
# preselection (>= 4 jets pt > 30 GeV, >= 2 medium b-tag jets pt > 25 GeV,
# HT > 250 GeV, per-filter trigger object matching) all follow from
# "approach": "synchronization" (the preselection pt is the regressed pt).
# Run with configs/VBF_HH4b/VBF_HH4b_config.py: year and running mode are set by
# `vbf_config_overrides`, the template does not need to be edited.
# The DATA inputs (2024 ParkingHH) use pt_vary_btagWP_VBFggF_HiggsPairing_2024_sync_approach_DATA.py.

config_options_dict |= {
    "approach": "synchronization",
    "dnn_variables": False,
    "run2": False,
    "sig_bkg_dnn_input_variables": None,
    "bkg_morphing_dnn_input_variables": None,
    "max_num_jets_good": 5,
    "which_bquark": "last",
    "fifth_jet": "pt",
    "pad_value": -999.0,
    "add_jet_spanet": True,
    "qt_postEE": None,
    "random_pt": True,
    "rand_type": 0.3,
    "vbf_analysis": False,
    "save_chunk": "root://t3dcachedb03.psi.ch:1094//pnfs/psi.ch/cms/trivcat/store/user/mmalucch/out_hh4b/VBF/15_01_01_out_ggf_vbf_zz_zh_spanet_input_AllKlambda_HiggsPairing_2024_sync_approach/parquet_files/",
    "vbf_config_overrides": {
        "year": ["2024"],
        "SPANET_TRAINING": True,
        "DATA_SCULPTING": False,
        "TRAIN_BKG_MORPHING": False,
        "TRAIN_SB_CLASSIFIER": False,
        "APPLY_BKG_MORPHING": False,
        "TRIGGER_SF": True,
    },
} | onnx_model_dict
