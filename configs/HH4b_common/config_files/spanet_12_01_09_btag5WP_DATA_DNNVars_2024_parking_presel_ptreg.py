import configs.HH4b_common.dnn_input_variables as dnn_vars

from configs.HH4b_common.config_files.default_config import default_onnx_model_dict as onnx_model_dict

from configs.HH4b_common.config_files.default_config import default_config_options_dict as config_options_dict


onnx_model_dict  |= {
    "spanet": "/pnfs/psi.ch/cms/trivcat/store/user/mmalucch/spanet_vbf_models/hh4b_pairing_vbf_ggf_all_Klambda_HiggsPairing_2024_Zsamples_5jets_parking_presel.onnx",
    "vbf_discriminator": "/pnfs/psi.ch/cms/trivcat/store/user/mmalucch/spanet_vbf_models/11_07_06_hh4b_pairing_vbf_ggf_all_Klambda_VBFPairingAfterHiggsPairingWithZSamples_JetHiggsSeparate_DNNVars_VBFNoKinCut_ClassLoss7_2024_NormWeightsPerSample_NoBtag_MaskGlobal_JetMass.onnx",
    # "sig_bkg_dnn": "",
}

config_options_dict |= {
    "dnn_variables": True,
    "run2": False,
    "sig_bkg_dnn_input_variables": dnn_vars.sig_bkg_dnn_input_variables,
    "bkg_morphing_dnn_input_variables": dnn_vars.bkg_morphing_dnn_input_variables,
    "max_num_jets_good": 4,
    "max_num_jets_higgs_pairing": 5,
    "which_bquark": "last",
    "fifth_jet": "pt",
    "pad_value": -999.0,
    "add_jet_spanet": True,
    "save_chunk":"root://t3dcachedb03.psi.ch:1094//pnfs/psi.ch/cms/trivcat/store/user/mmalucch/out_hh4b/VBF/12_01_09_out_ggf_vbf_spanet_input_AllKlambda_DetaMjjCentrality_ApplyGGFvsVBF_DNNVars_vbfregions_2024SPANetHiggsTraining_parking_presel_ptreg/parquet_files_MC/",
    # "save_chunk":"root://t3dcachedb03.psi.ch:1094//pnfs/psi.ch/cms/trivcat/store/user/mmalucch/out_hh4b/VBF/12_01_09_out_ggf_vbf_spanet_input_AllKlambda_DetaMjjCentrality_ApplyGGFvsVBF_DNNVars_vbfregions_2024SPANetHiggsTraining_parking_presel_ptreg/morphing_12_01_09_log_median_average/",
    "spanet_input_name": dnn_vars.pairing_spanet_btagWP5,
    # VBF
    "vbf_discriminator_input_variables": dnn_vars.ggf_vbf_input_variables_spanet_nobtag_jetmass,
    "max_num_jets_vbf_discriminator": None,
    # threshold on VBF_ggF_score optimized for this vbf_discriminator model
    "ggf_vbf_threshold": 0.63,
    "vbf_parton_matching": False,
    "vbf_presel": False,
    "vbf_analysis": True,
    "which_vbf_quark":"with_mothers_children",
    "max_num_jets_add_vbf": 3,
    "jets_add_vbf_order": "pt",
    "vbf_matching_after_higgs_pairing": False,
    # Presel
    "era_dependent_presel": True,
    "preselection_pt_field": "pt",
}| onnx_model_dict
