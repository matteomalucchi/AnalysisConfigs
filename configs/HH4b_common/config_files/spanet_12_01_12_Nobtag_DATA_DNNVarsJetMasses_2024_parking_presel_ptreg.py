import configs.HH4b_common.dnn_input_variables as dnn_vars

from configs.HH4b_common.config_files.default_config import default_onnx_model_dict as onnx_model_dict

from configs.HH4b_common.config_files.default_config import default_config_options_dict as config_options_dict


# SPANet doing both the Higgs and the VBF pairing (no classification), with
# separate JetHiggs / JetVBF inputs (pt, eta, phi; no b-tag, no jet mass).
# No standalone ggF/VBF discriminator: the VBF pair is the one of this model.
onnx_model_dict  |= {
    "spanet": "/pnfs/psi.ch/cms/trivcat/store/user/mmalucch/spanet_vbf_models/11_08_05_hh4b_pairing_vbf_ggf_all_Klambda_HiggsVBFPairing_WithZSamples_JetHiggsSeparate_2024_parking_presel_PtFlatten_NoJetMass_NoClass_NoBtag.onnx",
}

config_options_dict |= {
    "dnn_variables": True,
    "run2": False,
    # SvB and morphing inputs: Higgs/HH kinematics + the VBF pair predicted by
    # SPANet (`JetGoodVBFSelectedPair`) with its mjj, deta and centrality
    "sig_bkg_dnn_input_variables": dnn_vars.dnn_VBFvarsJetMasses_input_variables,
    "bkg_morphing_dnn_input_variables": dnn_vars.dnn_VBFvarsJetMasses_input_variables,
    # 4 Higgs candidates (JetHiggs input of SPANet)
    "max_num_jets_good": 4,
    # None: each SPANet input keeps its own size (4 JetHiggs + 5 JetVBF), as
    # in the training
    "max_num_jets_higgs_pairing": None,
    "which_bquark": "last",
    "fifth_jet": "pt",
    "pad_value": -999.0,
    "add_jet_spanet": True,
    "save_chunk":"root://t3dcachedb03.psi.ch:1094//pnfs/psi.ch/cms/trivcat/store/user/mmalucch/out_hh4b/VBF/spanet_12_01_12_Nobtag_DATA_DNNVarsJetMasses_2024_parking_presel_ptreg/parquet_files_new/",
    "spanet_input_name": dnn_vars.pairing_spanet_vbf_JetHiggsSeparate_nobtag,
    # VBF
    # no vbf_discriminator model: only used to define the saved columns
    "vbf_discriminator_input_variables": dnn_vars.dnn_VBFvarsJetMasses_input_variables,
    "max_num_jets_vbf_discriminator": None,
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
