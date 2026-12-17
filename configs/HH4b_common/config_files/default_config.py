"""Default options for the HH4b configuration files.

Every config in ``configs/HH4b_common/config_files/`` starts from the two
dictionaries defined here and overrides only the entries it needs, e.g.

    from configs.HH4b_common.config_files.default_config import (
        default_onnx_model_dict as onnx_model_dict,
        default_config_options_dict as config_options_dict,
    )

    onnx_model_dict |= {"spanet": "/path/to/model.onnx"}
    config_options_dict |= {"run2": False, ...} | onnx_model_dict

``config_options_dict`` is passed to the PocketCoffea ``Configurator`` as
``workflow_options``; the processor (``HH4bCommonProcessor.__init__``) turns
every key into an attribute of ``self``, so an option ``"foo"`` is read inside
the workflows as ``self.foo``. The same dictionary is also read directly by the
config templates (``configs/HH4b/*.py``, ``configs/VBF_HH4b*/*.py``) to build
the categories, the columns and the preselections.

See ``configs/HH4b_common/README.md`` ("Configuration options") for a longer
description of each option.
"""

import configs.HH4b_common.dnn_input_variables as dnn_vars


# ----------------------------------------------------------------------------
# ONNX MODELS
# ----------------------------------------------------------------------------
# Paths to the ONNX models applied on the fly during the processing.
# An empty string means "do not run this model": every model is optional and
# the presence/absence of a model also drives which categories and columns are
# created (e.g. no model at all => only the `4b_region` used for SPANet
# training is defined).
default_onnx_model_dict = {
    # Jet-to-Higgs pairing model. If set, the pairing is taken from SPANet
    # instead of the Run-2 D_HH algorithm or the gen-level truth matching.
    "spanet": "",
    # ggF vs VBF classifier. It can either be the same file as `spanet` (the
    # class-probability output of the pairing model is used) or a standalone
    # model, in which case `vbf_discriminator_input_variables` and
    # `max_num_jets_vbf_discriminator` must be set accordingly.
    "vbf_discriminator": "",
    # DNN reweighting 2b (or mixed) data to 4b data; produces the per-event
    # `bkg_morphing_dnn_weight` applied in the `*_postW` categories.
    "bkg_morphing_dnn": "",
    # Signal vs background classifier; produces `sig_bkg_dnn_score`.
    "sig_bkg_dnn": "",
    # Ensemble of morphing models used to estimate the spread (systematic
    # uncertainty) of the background morphing weights.
    "bkg_morphing_spread_dnn": "",
}

default_config_options_dict = {
    # ------------------------------------------------------------------
    # ANALYSIS FLAVOUR
    # ------------------------------------------------------------------
    # Jet pt definition / object preselection to use. It selects the
    # `params/object_preselection_<approach>_approach.yaml` file and the way
    # the `Jet` collection is built in `apply_object_preselection`:
    #   "first"   : use the PNet+Neutrino regressed pt when it is available
    #               (HIG-24-010 first approach)
    #   "second"  : second approach (HIG-24-010): the +neutrino regressed pt
    #               for the jets passing the loose b-tag WP. It also selects the second approach event
    #               preselection (`hh4b_presel_second_approach`), drops the
    #               L1 seeds from the skim, and, without SPANet, takes the D_HH pairing (`run2`)
    #               with the HH-frame pt tie-break and the leading-pt /
    #               opposite-eta VBF pair
    #   "synchronization" : the "second" approach with the selections agreed in
    #               the synchronization between the first and the second
    #               approach (HH(4b) Run 3 WG live document, mostly 2024): the
    #               lepton veto of the first approach
    #               (`params/object_preselection_synchronization_approach.yaml`)
    #               and the options of `SYNCHRONIZATION_APPROACH_OPTIONS` in
    #               `configs/HH4b_common/approaches.py`, which are forced (they
    #               override the values given here or in the config file):
    #               pt regression only for central (|eta| < 2.5) jets with raw
    #               pt > 15 GeV, +neutrino regression above the loose b-tag WP
    #               and regression without neutrinos below it, JER factor
    #               derived after the regression (own JER of the regressed jets),
    #               preselection pt cuts and jet veto map on the regressed pt
    #   "boosted" : skip the resolved jet-pt handling and the b-tag WP
    #               definition (used for the boosted analysis)
    "approach": "first",
    # Run the boosted (AK8 / FatJet) analysis: builds the `FatJetGood`
    # collection, the boosted categories and the boosted DNN variables.
    "boosted": False,
    # Use the Run-2 D_HH pairing algorithm instead of SPANet.
    # Mutually exclusive with `random_pt`.
    "run2": False,
    # Run the VBF part of the analysis: builds the VBF jet collections, the
    # VBF variables and the VBF categories.
    "vbf_analysis": False,
    # Run on the mixed-data samples (data-driven background model) instead of
    # the 2b data: the 2b/4b `preW`/`postW` categories are replaced by 4b ones,
    # the HLT/L1 skim cuts and the jet calibration are switched off.
    "mixeddata": False,

    # ------------------------------------------------------------------
    # SKIM AND PRESELECTION
    # ------------------------------------------------------------------
    # Apply the tight jet pt cuts (`pt_tight` in the object preselection) and
    # require the pt preselection on the 4 b-tagged Higgs candidate jets only.
    "tight_cuts": False,
    # Use the VBF preselection. NOTE: not supported anymore, `define_preselection`
    # raises a ValueError if this is True (the cut acts on the wrong jet
    # collection).
    "vbf_presel": False,
    # Use the boosted preselection (>= 2 FatJets) instead of the resolved one.
    # It also disables the jet veto map cut.
    "boosted_presel": False,
    # Jet pt field used by the jet object preselection (`select_jets`) and by
    # the pt cuts of the resolved event preselection:
    #   "pt"         : the pt of the `Jet` collection, i.e. the regressed pt
    #                  when the pt regression is applied (see `approach`)
    #   "pt_default" : the standard JEC pt, without regression
    # The config files written before this option existed set it to
    # "pt_default" to keep their old selection. The jet veto map always uses
    # "pt_default", as in the JME recommendation.
    "preselection_pt_field": "pt",
    # Choose the resolved preselection per chunk from its year and primary
    # dataset (`hh4b_presel_era_dependent`) instead of using `hh4b_presel`
    # for all of them, so that several years can be processed in one go:
    #   A (2022, 2023 preBPix JetMET data): jet pt > 80,60,45,35, mean PNet of
    #     the 2 highest-score jets > 0.65
    #   B (2023 preBPix ParkingHH data and MC, 2023 postBPix): jet pt >
    #     35,35,35,30, mean PNet of the 2 highest-score jets > 0.55
    #   C (2024, 2025): jet pt > 30,30,30,30, >= 2 jets passing the UParT M WP
    # The config files written before this option existed set it to False to
    # keep their old preselection (`hh4b_presel`, i.e. A for all the years).
    "era_dependent_presel": True,
    # Drop the b-tag requirement from the preselection (`hh4b_presel_nobtag`).
    # Needed by the b-tag WP efficiency measurement, which has to be performed in
    # a region where no cut on the b-tag score is applied. The configs in
    # `configs/HH4b_btagging` turn it on with
    # `define_preselection(config_options_dict | {"no_btag": True})`.
    "no_btag": False,
    # Legacy flag for the semi-tight VBF jet selection; currently only accepted
    # as an argument of `jet_selection_nopu` and not used by any workflow.
    "semi_tight_vbf": True,
    # Drop the L1 seed requirement from the skim (`get_L1sel`). Needed for the
    # samples/eras for which the L1 emulation is not available.
    "noL1": False,
    # Require, at gen level, two X -> bb decays (X = H or Z) with `XX4b_presel`.
    # Needed only by the private ZZ/ZH samples, which are inclusive in the decay
    # channel. Off by default because the cut acts on every dataset whose name
    # contains "HH", "ZH" or "ZZ", so turning it on changes the yields of the
    # ggF/VBF signal too and breaks the comparison with older results.
    "xx4b_presel": False,
    # Apply the jet veto map on the pt of the `Jet` collection, i.e. the regressed
    # pt where the pt regression is applied (see `approach`), instead of the
    # standard JEC pt (`pt_default`, default).
    "jet_veto_map_regressed_pt": False,
    # How the jet veto maps are applied:
    #   None    : as before, the event veto `hh4b_JetVetoMap` in the preselection
    #   "event" : the same event veto; the per-jet flag `Jet.passes_jetvetomap`
    #             and the event flag `passJetVetoMap` are also stored
    #   "jet"   : no event veto: the jets in the vetoed regions (per-jet flag
    #             False) are rejected by every jet selection (`select_jets`), so
    #             they enter no jet collection (JetGood, VBF candidates, HT,
    #             b-tag requirements, Higgs pairing, ...); they stay in Jet with
    #             their index and the flags are stored
    #   "none"  : no veto, the flags are stored
    # The "synchronization" approach sets it to "jet" if not given.
    "jet_veto_map_mode": None,
    # Synchronization approach (2024-2025): trigger object matching of the
    # preselection (`hh4b_presel_synchronization`):
    #   "filters"      : per filter of the fired HLT path, >= `n_objects` trigger
    #                    objects with the filter bit set matched to a JetGood jet
    #                    (HT: >= 1 object, no matching). Needs
    #                    params/trigger_object_filters.yaml merged in the parameters
    #   "leading_jets" : the 4 leading-pt jets matched to a jet trigger object
    #                    (with `trigger_matching_filter_bits`)
    "trigger_matching_mode": "filters",
    # Maximum DeltaR of the trigger object matching (synchronization approach
    # and `trigger_object_matching`)
    "trigger_matching_dr": 0.4,
    # `trigger_matching_mode: "leading_jets"`: TrigObj filter bits (list of bit
    # numbers) the matched trigger object must have in `filterBits`. None: any jet
    # trigger object (TrigObj.id == 1).
    "trigger_matching_filter_bits": None,

    # ------------------------------------------------------------------
    # TRIGGER SCALE FACTORS (see configs/HH4b_common/docs/trigger_scale_factors.md)
    # ------------------------------------------------------------------
    # Apply the `sf_trigger` weight (`SF_trigger` in `trigger_sf.py`): the product
    # of the data/MC efficiency ratios of the single filters of the trigger path
    # (plus the OR of the L1 seeds). It requires the parameters of
    # `params/trigger_scale_factors.yaml` and the correctionlib file referenced
    # there.
    "trigger_sf": False,
    # Add the trigger scale factor's up/down variations to the output.
    "trigger_sf_variations": False,
    # Require all the selected jets (`JetGood`) to be matched to a jet trigger
    # object within DeltaR < `trigger_matching_dr` (PocketCoffea's
    # `get_trigger_object_matching`, no filter bits).
    "trigger_object_matching": False,

    # ------------------------------------------------------------------
    # TRUTH MATCHING (MC only)
    # ------------------------------------------------------------------
    # Which copy of the b-quarks from H->bb is matched to the jets:
    #   "first"                  : the direct children of the Higgs
    #   "last"                   : the last copy, found by walking the decay chain
    #   "last_numba"             : the last copy, found with the numba helper
    #   "last_numba_with_status" : same, but the b-quarks are selected with status==23
    "which_bquark": "last",
    # Maximum deltaR between a parton and a jet for the matching to succeed
    # (both for the Higgs b-quarks and for the VBF quarks).
    "parton_jet_min_dR": 0.4,

    # ------------------------------------------------------------------
    # VBF
    # ------------------------------------------------------------------
    # Run the gen-level matching of the VBF quarks to the jets (VBF MC only);
    # fills the `provenance_vbf` field.
    "vbf_parton_matching": False,
    # How the VBF quarks are identified at gen level:
    #   "with_mothers_children" : quarks whose mother also has two Higgs children
    #   "with_status"           : outgoing (status==23) non-b partons
    "which_vbf_quark": "with_mothers_children",
    # Number of additional VBF jet candidates (on top of the VBF pair chosen with
    # `spanet_vbf_candidates`) kept in `JetAdditionalGoodVBF` and merged into the
    # SPANet input collections.
    "max_num_jets_add_vbf": 2,
    # SPANet inputs with the VBF analysis (no model): also save the JetGood
    # collections (JetGood, JetGoodPtFlatten) of the Higgs/Z pairing inputs, next to
    # the Higgs candidates (the max_num_jets_good leading in b-tag) and the VBF ones
    "spanet_inputs_jet_good": False,
    # Field used to order the additional VBF jets, e.g. "energy" or "pt".
    "jets_add_vbf_order": "energy",
    # VBF pair fed to SPANet (`JetTotalSPANetPadded`) and to the ggF/VBF
    # discriminator (`JetGoodVBFMergedProvVBFPadded`) before the additional VBF
    # jets, also used as the VBF pair of the categories when no model predicts it:
    #   None                      : automatic, "leading_pt_opposite_eta" in the
    #                               second approach, "leading_mjj" otherwise
    #   "leading_mjj"             : the pair leading in mjj
    #   "leading_pt_opposite_eta" : the leading-pt jet and the leading-pt jet with
    #                               eta1 * eta2 < 0
    # Set it explicitly only to apply a model trained with the other definition.
    "spanet_vbf_candidates": None,
    # Run the SPANet Higgs pairing first and define the VBF candidates from the
    # jets left over by the pairing, instead of using the b-tag ordered
    # `JetGoodClip` collection. Requires `spanet`.
    "vbf_matching_after_higgs_pairing": False,
    # Take the VBF pair from the SPANet model given in `vbf_discriminator`,
    # when it predicts the VBF jet assignment (2 jets) on top of the ggF/VBF
    # classification, instead of the pair of the Higgs pairing model or the
    # leading-mjj pair. It requires a standalone model (i.e. different from
    # `spanet`). The same model is run only once and also provides
    # `VBF_ggF_score`; a model without assignment outputs falls back to the
    # other pairs.
    "vbf_pairing_from_vbf_discriminator": True,
    # Threshold on the ggF-vs-VBF discriminator score (`VBF_ggF_score`) used to
    # split the pass/fail VBF categories, also combined with the VBF
    # preselection (deta and mjj) in the resolved VBF regions. It depends on
    # the `vbf_discriminator` model, so set it in the config file of the model.
    "ggf_vbf_threshold": 0.95,
    # Boosted VBF only: overrides `vbf_analysis` when defining the categories in
    # `VBF_HH4b_boosted_config.py`, so that the VBF regions can be built without
    # switching on the full VBF jet reconstruction of the workflow.
    # `None` means "not set": `vbf_analysis` is used instead.
    "vbf_selection": None,

    # ------------------------------------------------------------------
    # FOX-WOLFRAM MOMENTA
    # ------------------------------------------------------------------
    # Maximum order l of the Fox-Wolfram moments computed on `JetGood`.
    # 0 disables the computation; otherwise the columns `FW_H{i}_{norm}` and
    # `FW_R{i}_{norm}` are added to `events` for i in range(max_order_FW).
    "max_order_FW": 0,
    # Normalisation schemes used for the Fox-Wolfram moments, e.g. ["W_T"].
    "FW_momenta_norms": ["W_T"],

    # ------------------------------------------------------------------
    # JET COLLECTIONS AND PAIRING
    # ------------------------------------------------------------------
    # Number of `JetGood` jets kept for the VBF analysis (`JetGoodClip`) and
    # used as the offset of the VBF pair inside the merged SPANet collections.
    "max_num_jets_good": 5,
    # Number of jets given to the SPANet pairing model; the true pairing is
    # also truncated to this number when computing the pairing efficiency.
    # None keeps all the jets of each sequential input (inputs of different
    # sizes, e.g. 4 Higgs + 5 VBF jets); the true pairing is then truncated to
    # the size of the first input.
    "max_num_jets_higgs_pairing": 5,
    # Number of jets given to a standalone ggF/VBF discriminator model.
    # None means "use all the jets of the input collection".
    "max_num_jets_vbf_discriminator": None,
    # Number of jets given to a SPANet-like signal-vs-background classifier
    # (only used when `sig_bkg_dnn` is a SPANet-format model).
    "max_num_jets_spanet_class": 4,
    # Ordering of the jets beyond the 4 Higgs candidates: "pt" re-sorts the
    # 5th+ jets by pt (the first 4 stay b-tag ordered); anything else keeps
    # the pure b-tag ordering.
    "fifth_jet": "pt",
    # Sort the `Jet` collection by regressed pt before the good-jet selection
    # and order the additional jet (`JetNotFromHiggs`) by b-tag score or pt
    # depending on whether the Higgs pairing (and the VBF pairing, when the VBF
    # analysis is run) took all the 4 jets leading in b-tag score.
    "add_jet_spanet": False,
    # Use the old b-tag working-point convention, where the WP index starts at
    # -1 (no WP passed) instead of 0. Must match the convention of the trained
    # SPANet/DNN models.
    "old_wp_def": False,
    # Boosted only: order the FatJets by `btagBBTXbb` instead of `btagBB`.
    "TXbb_order": False,
    # b-tag SF studies only: compute the b-tag scale factors using only the
    # 5 leading jets instead of all the `JetGood`.
    "only5jetsbSF": False,
    # Separate the pt regression by b-tag (first/boosted approaches): +neutrino
    # regression for high-b-tag jets (above the loose WP), plain regression for
    # the rest. Set to False for the old behaviour (no split: +neutrino
    # regression wherever valid, else the standard JEC jets).
    "separate_regression_by_btag": True,
    # MC only: smear the pT-regressed jets with the JER factor of the standard
    # JEC jets (`JetDefault`) instead of their own one. The scaling method of
    # the JER compares the jet pt with the GenJet pt, which does not include
    # the neutrinos, so on the +neutrino regressed pt it smears the jets
    # upwards. False keeps the old behaviour (own JER of the regressed jets).
    "regressed_jets_default_jer": False,
    # Apply the pT regression only to the jets with a raw pt (`pt_raw` of
    # `JetDefault`, the pt before any correction) above this value in GeV, e.g.
    # 15, for every `approach`. The regressed pt (`JetPtRegressed` and
    # `JetPtRegressedPlusNeutrino`) of the other jets is set to -1 (failed
    # regression, pt <= 0), so `merge_regressed_jets` takes the standard JEC
    # jets for them. None applies the regression to every jet.
    "regression_min_pt_raw": None,
    # Apply the pT regression only to the jets with |eta| (of `JetDefault`)
    # below this value, e.g. 2.5; the others take the standard JEC jets, as for
    # `regression_min_pt_raw`. None applies the regression at any |eta|.
    "regression_max_abs_eta": None,
    # Second/synchronization approach: the jets failing the loose b-tag WP take
    # the pT regression without neutrinos (`JetPtRegressed`, falling back to the
    # standard JEC jets) instead of the standard JEC jets.
    "regression_low_btag_no_neutrino": False,
    # pt threshold of the jets entering HT in the second/synchronization
    # approach, as a number or per year as {"default": ..., <year>: ...}.
    # None: 30 GeV (`SECOND_APPROACH_HT_MIN_PT`).
    "ht_jet_min_pt": None,
  
    # ------------------------------------------------------------------
    # MODEL INPUTS AND PADDING
    # ------------------------------------------------------------------
    # Input features of the SPANet pairing model, as an OrderedDict with a
    # "sequential" (per-jet) and a "global" (per-event) block. Must match the
    # event file used for the SPANet training; see `dnn_input_variables.py`.
    "spanet_input_name": dnn_vars.pairing_spanet_btag,
    # Flat list of the SPANet sequential input names. Only its last entry is
    # inspected by the config templates, to decide whether the b-tag
    # working-point columns have to be saved for the SPANet training.
    # `None` means "derive it from `spanet_input_name`", which is what the
    # templates do; set it explicitly only to override that.
    "spanet_input_name_list": None,
    # Input features of the signal-vs-background DNN. Also used to build the
    # list of columns saved when `dnn_variables` is True.
    "sig_bkg_dnn_input_variables": dnn_vars.sig_bkg_dnn_input_variables,
    # Input features of the background morphing DNN (and of the spread model).
    "bkg_morphing_dnn_input_variables": dnn_vars.bkg_morphing_dnn_input_variables,
    # Input features of a standalone ggF/VBF discriminator model.
    "vbf_discriminator_input_variables": dnn_vars.ggf_vbf_input_variables_spanet_nobtag,
    # Value used to fill missing entries (padding, unmatched jets, ...) for the
    # DNN inputs and for the padded pairing-probability variable.
    "pad_value": -999.0,
    # Value used to pad the jet arrays fed to the SPANet models. It is kept
    # separate from `pad_value` because SPANet was trained with a different
    # padding convention.
    "pad_value_spanet": 9999.0,
    # Mask of the SPANet global inputs: "ones" keeps the mask always True,
    # "padded" masks away the global inputs whose features are all equal to
    # `pad_value_spanet` (e.g. a missing VBF jet).
    "spanet_global_mask": "ones",

    # ------------------------------------------------------------------
    # PAIRING PROBABILITY VARIABLES (SPANet only)
    # ------------------------------------------------------------------
    # Bin edge used to build `Binned_Arctanh_Delta_pairing_probabilities`, the
    # binned version of arctanh(p_best - p_second_best).
    "arctanh_delta_prob_bin_edge": 2.44,
    # Upper limit above which `Arctanh_Delta_pairing_probabilities` is replaced
    # by `pad_value` in `Padded_Arctanh_Delta_pairing_probabilities`.
    "arctanh_delta_prob_pad_limit": 2.0,

    # ------------------------------------------------------------------
    # CATEGORIES AND REGIONS
    # ------------------------------------------------------------------
    # Use the VR1 validation regions (Higgs mass planes centred at
    # (185, 180) GeV) instead of the nominal signal/control regions.
    "vr1": False,
    # Use the wide control region (30 < Rhh < 80 instead of 30 < Rhh < 55)
    # for the morphing `preW`/`postW` categories.
    "expandCR": False,
    # Add the blinded copies of the signal regions, keeping only the events
    # with `sig_bkg_dnn_score` below the blinding threshold.
    "blind": False,
    # Boosted only: split the QCD control region into the `qcd_A`/`qcd_B`/`qcd_C`
    # sub-regions instead of defining a single `qcd` region.
    "split_qcd": True,
    # Path to the pickled quantile transformer used to define variable-width
    # bins of `sig_bkg_dnn_score` (constant SM signal per bin) for the
    # datacards. One file per era; None disables the transformed histogram.
    "qt_postEE": None,
    "qt_preEE": None,

    # ------------------------------------------------------------------
    # SPANET TRAINING SAMPLE PRODUCTION
    # ------------------------------------------------------------------
    # Randomly scale the jet pt (and mass) to flatten the pt spectrum of the
    # SPANet training sample; saves the `*PtFlatten*` collections and the
    # `random_pt_weights` column. Cannot be used together with `run2`.
    "random_pt": False,
    # Range of the random pt scale factor used by `random_pt`:
    #   0.5 -> [0.5, 1.5], 0.3 -> [0.3, 1.7], 0.1 -> [0.1, 10.0]
    "rand_type": 0.3,

    # ------------------------------------------------------------------
    # OUTPUT
    # ------------------------------------------------------------------
    # Compute and save the DNN input variables (Higgs/HH kinematics, additional
    # jet, sigma_mbb, ...). If False, only the SPANet training columns (or the
    # default jet columns) are saved.
    "dnn_variables": True,
    # Dump the columns as parquet files per chunk instead of accumulating them
    # in the coffea output (sets `dump_columns_as_arrays_per_chunk`). The
    # output path ends up in the `config.json` of the run.
    "save_chunk": False,
    # Do not normalise the MC by the sum of the generator weights. Kept for
    # backward compatibility with the PocketCoffea `Configurator` option; it is
    # currently not forwarded by any of the config templates.
    "donotscale_sumgenweights": False,

    # ------------------------------------------------------------------
    # BOOSTED BDT
    # ------------------------------------------------------------------
    # Path to the XGBoost model of the other-group boosted analysis; produces
    # `boosted_bdt_score` and `boosted_bdt_vbf_score`. Empty string disables it.
    "bdt_model": "",
} | default_onnx_model_dict
