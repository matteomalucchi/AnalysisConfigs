# 15_02_01 DATA inputs (2024 ParkingHH)
# Same options as
# pt_vary_btagWP_VBFggF_X_VBF_Pairing_ggFvsVBF_2024_sync_approach.py, DATA only (2024 ParkingHH, DATA_SCULPTING mode:
# same 4b_region category and columns as the SPANet inputs of the MC).

from configs.HH4b_common.config_files.pt_vary_btagWP_VBFggF_X_VBF_Pairing_ggFvsVBF_2024_sync_approach import (
    config_options_dict as _mc_options,
    onnx_model_dict,
)

config_options_dict = dict(_mc_options)
config_options_dict["save_chunk"] = (
    "root://t3dcachedb03.psi.ch:1094//pnfs/psi.ch/cms/trivcat/store/user/mmalucch/out_hh4b/VBF/15_02_01_out_DATA_spanet_input_AllKlambda_X_VBF_Pairing_ggFvsVBF_2024_sync_approach/parquet_files/"
)
config_options_dict["vbf_config_overrides"] = dict(
    _mc_options["vbf_config_overrides"],
    SPANET_TRAINING=False,
    DATA_SCULPTING=True,
)
