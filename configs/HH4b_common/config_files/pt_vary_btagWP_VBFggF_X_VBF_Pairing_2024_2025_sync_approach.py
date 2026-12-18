import configs.HH4b_common.dnn_input_variables as dnn_vars


from configs.HH4b_common.config_files.default_config import default_onnx_model_dict as onnx_model_dict

from configs.HH4b_common.config_files.default_config import default_config_options_dict as config_options_dict

# 11_10_01 (2024) and 14_02_01 (2025): SPANet inputs of the synchronization approach,
# MC (ggF, VBF, ZZ, ZH) and 2024 DATA (DATA_ParkingHH_MassSculpting: a few files of
# every 2024 era, about the events of era I), both years in one production.
# Saved: JetGood/JetGoodPtFlatten (Higgs/Z pairing, 5 jets in the h5) and the
# 4 Higgs candidates + the VBF candidates built from the jets after the first 4
# (Higgs/Z + VBF pairing), as 11_05_01 and 11_08_01.
# The objects and the event preselection (trigger object matching included) follow
# from "approach": "synchronization" (configs/HH4b_common/docs/approaches.md).
# Run with configs/VBF_HH4b/VBF_HH4b_config.py (no need to edit it).

config_options_dict |= {
    "approach": "synchronization",
    "dnn_variables": False,
    "run2": False,
    "sig_bkg_dnn_input_variables": None,
    "bkg_morphing_dnn_input_variables": None,
    # Higgs candidates of the VBF inputs: the 4 jets leading in b-tag; the VBF
    # candidates are the other jets. JetGood is saved whole (5 jets in the h5)
    "max_num_jets_good": 4,
    "spanet_inputs_jet_good": True,
    "which_bquark": "last",
    "fifth_jet": "pt",
    "pad_value": -999.0,
    "add_jet_spanet": True,
    "qt_postEE": None,
    "random_pt": True,
    "rand_type": 0.3,
    "vbf_analysis": True,
    "vbf_parton_matching": True,
    "vbf_presel": False,
    "which_vbf_quark": "with_mothers_children",
    "max_num_jets_add_vbf": 3,
    # additional VBF candidates ordered by pt, as the pair and the candidates
    "jets_add_vbf_order": "pt",
    "save_chunk": "root://t3dcachedb03.psi.ch:1094//pnfs/psi.ch/cms/trivcat/store/user/mmalucch/out_hh4b/VBF/11_10_01_14_02_01_out_ggf_vbf_zz_zh_DATA_spanet_input_AllKlambda_X_VBF_Pairing_2024_2025_sync_approach/parquet_files/",
    "vbf_config_overrides": {
        "year": ["2024", "2025"],
        # MC (SPANET_TRAINING) and DATA (DATA_SCULPTING): same 4b_region category
        "SPANET_TRAINING": True,
        "DATA_SCULPTING": True,
        "TRAIN_BKG_MORPHING": False,
        "TRAIN_SB_CLASSIFIER": False,
        "APPLY_BKG_MORPHING": False,
        "TRIGGER_SF": False,
        # no b-tag veto on the VBF candidates (the other JetVBF cuts stay)
        "EXTRA_PARAMETER_FILES": ["object_preselection_JetVBF_no_btag_cut.yaml"],
    },
} | onnx_model_dict
