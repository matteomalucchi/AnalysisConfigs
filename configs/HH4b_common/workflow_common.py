import copy
import hashlib
import logging

import awkward as ak
import numpy as np
import vector
from pocket_coffea.lib.deltaR_matching import object_matching
from pocket_coffea.lib.jets import jet_veto_map_mask, merge_regressed_jets
from pocket_coffea.workflows.base import BaseProcessorABC

from utils_configs.basic_functions import add_fields, compute_fw_momenta
from utils_configs.custom_cut_functions import custom_jet_selection, get_cut_value
from utils_configs.dnn_evaluation_functions import (
    get_dnn_prediction,
    get_onnx_prediction,
    get_sequential_collection_sizes,
)

# from utils_configs.inference_session_onnx_slurm import get_model_session
from utils_configs.inference_session_onnx import get_model_session
from utils_configs.jet_algorithms import (
    add_btag_generic_fields,
    get_btag_algorithm,
    get_btag_working_points,
    get_pt_regression_resolution_branch,
)
from utils_configs.parton_matching_function import get_parton_last_copy
from utils_configs.reconstruct_resonances import (
    get_jets_idx_not_from_idx,
    get_lead_mjj_jet_pair,
    get_lead_pt_opposite_eta_jet_pair,
    order_jet_pair_by_energy,
    order_jet_pair_by_pt,
    reconstruct_higgs_from_provenance,
    reconstruct_resonances_from_idx,
    reconstruct_vbf_jets_from_idx,
    run2_matching_algorithm,
)
from utils_configs.spanet_evaluation_functions import (
    clean_assignment_prob,
    get_best_pairings,
)

from .approaches import is_second_like, resolve_approach_options
from .custom_object_preselection_common import lepton_selection
from .vbf_jet_collections import (
    VBF_SELECTED_PAIR_COLL,
    VBF_TRAINING_JET_COLL,
    applies_pairing,
)

vector.register_awkward()

# fix random seed
# master seed of the jet pt smearing: change it to regenerate a training sample
# with completely different random weights
RANDOM_PT_SEED = 42

logging.basicConfig(
    format="%(asctime)s,%(msecs)03d %(name)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger()

# second approach: HT is the sum of the pt of the jets with pt > 30 GeV, |eta| < 2.5
SECOND_APPROACH_HT_MIN_PT = 30

# VBF jet pair definitions: option value -> (collection name, function building it)
VBF_PAIR_DEFINITIONS = {
    "leading_mjj": ("JetGoodVBFLeadingMjj", get_lead_mjj_jet_pair),
    "leading_pt_opposite_eta": (
        "JetGoodVBFLeadingPtOppositeEta",
        get_lead_pt_opposite_eta_jet_pair,
    ),
}

era_dict = {
    "2022_preEE_C": 0,
    "2022_preEE_D": 1,
    "2022_postEE_E": 2,
    "2022_postEE_F": 3,
    "2022_postEE_G": 4,
    "2023_preBPix_Cv1": 5,
    "2023_preBPix_Cv2": 6,
    "2023_preBPix_Cv3": 7,
    "2023_preBPix_Cv4": 8,
    "2023_postBPix_Dv1": 9,
    "2023_postBPix_Dv2": 10,
    "2024_A": 11,
    "2024_B": 12,
    "2024_C": 13,
    "2024_D": 14,
    "2024_E": 15,
    "2024_F": 16,
    "2024_G": 17,
    "2024_H": 18,
    "2024_I": 19,
    "2025_B": 20,
    "2025_C": 21,
    "2025_D": 22,
    "2025_E": 23,
    "2025_F": 24,
    "2025_G": 25,
    "2022_preEE_MC": -1,
    "2022_postEE_MC": -2,
    "2023_preBPix_MC": -3,
    "2023_postBPix_MC": -4,
    "2022_preEE_MIX": -5,
    "2022_postEE_MIX": -6,
    "2023_preBPix_MIX": -7,
    "2023_postBPix_MIX": -8,
    "2024_MC": -9,
    "2024_MIX": -10,
    "2025_MC": -11,
    "2025_MIX": -12,
}

year_dict = {
    "2022_preEE": 0,
    "2022_postEE": 1,
    "2023_preBPix": 2,
    "2023_postBPix": 3,
    "2024": 4,
    "2025": 5,
}


class HH4bCommonProcessor(BaseProcessorABC):
    def __init__(self, cfg) -> None:
        super().__init__(cfg=cfg)

        # options implied by the approach (e.g. "synchronization")
        for key, value in resolve_approach_options(self.workflow_options).items():
            setattr(self, key, value)

        # cached model outputs, so that a model is evaluated only once per chunk
        # even when several parts of the workflow read it
        self._spanet_output = None
        self._vbf_discriminator_output = None

    def process_extra_after_skim(self):
        # copy the discriminants of the b-tagging algorithm chosen for the year
        # onto algorithm-independent fields, so that everything downstream (and
        # the saved columns) is written once for every year
        self.events["Jet"] = add_btag_generic_fields(
            self.events["Jet"], get_btag_algorithm(self.params, self._year)
        )

        if self._isMC and "TTto" not in self.events.metadata["dataset"]:
            # do truth matching to get b-jet from Higgs
            self.get_jet_higgs_provenance(
                which_bquark=self.which_bquark, jet_collection="Jet"
            )
        else:
            self.dummy_provenance(name="provenance_higgs")
            self.dummy_provenance(name="provenance_z")
            self.dummy_provenance(name="provenance_X")

        # Add btag WP
        if self.approach != "boosted":
            self.events["Jet"] = self.generate_btag_workingpoints(self.events["Jet"], 5)
            self.events["Jet"] = self.generate_btag_workingpoints(self.events["Jet"], 3)

    def def_provenance_field(self, jet_collection="Jet"):
        provenance_X = self.events[jet_collection].provenance_X
        provenance_z = self.events[jet_collection].provenance_z
        provenance_higgs = self.events[jet_collection].provenance_higgs

        if "provenance_vbf" in self.events[jet_collection].fields:
            provenance_vbf = self.events[jet_collection].provenance_vbf
            # if a Jet is matched to both Higgs or Z and VBF, give priority to the Higgs
            provenance = ak.where(
                ak.is_none(provenance_X, axis=1),
                provenance_vbf,
                provenance_X,
            )

            if self._isMC and "TTto" not in self.events.metadata["dataset"]:
                # check that provenance fields are orthogonal
                mask_both_not_none = ~ak.is_none(
                    provenance_X, axis=1
                ) & ~ak.is_none(provenance_vbf, axis=1)
                n_jets_both_not_none = ak.sum(mask_both_not_none, axis=1)
                n_events_with_jets_both_not_none = ak.sum(n_jets_both_not_none > 0)

                if n_events_with_jets_both_not_none > 0:
                    # raise ValueError(
                    #     f"Some jets are matched to both Higgs and VBF quarks in {n_events_with_jets_both_not_none} events!"
                    # )
                    print(
                        f"WARNING: Some jets are matched to both Higgs and VBF quarks in {n_events_with_jets_both_not_none} events!",
                        f"This happens {(n_events_with_jets_both_not_none / len(self.events)):.2f} % of the times",
                    )
        else:
            self.dummy_provenance(jet_collection, name="provenance_vbf")
            provenance = provenance_X

        self.events[jet_collection] = ak.with_field(
            self.events[jet_collection],
            provenance,
            "provenance",
        )

    def define_jet_collections(self):
        """Define new jet collections to allow for different pT estimates.

        This function is not called in the common workflow currently. This is to be executed in the specific workflows of the configurations.
        Create copies of the different pt definitions.
        """
        self.events["JetDefault"] = copy.copy(self.events["Jet"])
        self.events["JetPtRegressed"] = copy.copy(self.events["Jet"])
        self.events["JetPtRegressedPlusNeutrino"] = copy.copy(self.events["Jet"])

    def regressed_jets_for_merging(self, coll):
        """Regressed jet collection `coll` as passed to merge_regressed_jets.

        With `regression_min_pt_raw` set, the regressed pt of the jets with a raw
        pt (`JetDefault.pt_raw`) below it is set to -1: merge_regressed_jets
        treats a pt <= 0 as a failed regression and takes the next collection of
        the chain (the standard jets) for them. In the same way, with
        `regression_max_abs_eta` set, the jets with |eta| above it (forward
        jets) take the standard jets. Both boundaries are inclusive (raw pt >=
        `regression_min_pt_raw`, |eta| <= `regression_max_abs_eta`), as in the
        Sync-2024 agreement. `self.events[coll]` itself is left
        unchanged (e.g. for `pt_regressed`).
        """
        jets = self.events[coll]
        min_pt_raw = getattr(self, "regression_min_pt_raw", None)
        max_abs_eta = getattr(self, "regression_max_abs_eta", None)
        if min_pt_raw is None and max_abs_eta is None:
            return jets
        valid = ak.ones_like(jets.pt, dtype=bool)
        if min_pt_raw is not None:
            valid = valid & (self.events["JetDefault"].pt_raw >= min_pt_raw)
        if max_abs_eta is not None:
            valid = valid & (abs(self.events["JetDefault"].eta) <= max_abs_eta)
        return ak.with_field(jets, ak.where(valid, jets.pt, -1.0), "pt")

    def apply_default_jer_to_regressed_jets(self, jets, variation):
        """Replace the JER smearing of the regressed `jets` with the one of the
        standard jets (`JetDefault`, same jet order).

        The scaling method of the JER compares the jet pt with the GenJet pt,
        which does not include the neutrinos: on the +neutrino regressed pt it
        smears the jets upwards. The JEC (and the JES variations) of the
        regressed jets are kept, only the JER factor (`jer_factor`, or the
        up/down one for the JER variations) is swapped.
        """
        default = self.events.JetDefault
        jer_reg, jer_default = jets.jer_factor, default.jer_factor
        for direction in ("up", "down"):
            pt_jer = f"pt_JER_{direction}"
            if variation.endswith(f"JER{direction.capitalize()}") and pt_jer in jets.fields:
                jer_reg = jets[pt_jer] / (jets.pt_raw * jets.jec_factor)
                jer_default = default[pt_jer] / (default.pt_raw * default.jec_factor)
        # jets without a valid regression (pt = 0) are left unchanged
        ratio = ak.where(jer_reg > 0, jer_default / jer_reg, 1.0)
        jets = ak.with_field(jets, jets.pt * ratio, "pt")
        jets = ak.with_field(jets, jets.mass * ratio, "mass")
        return ak.with_field(jets, jer_default, "jer_factor")

    def apply_object_preselection(self, variation):
        # new events: the cached model outputs do not apply to them any more.
        # This runs before `process_extra_after_presel` of every workflow, so a
        # subclass which evaluates a model early still gets a fresh output.
        self._spanet_output = None
        self._vbf_discriminator_output = None

        if self._isMC and self.regressed_jets_default_jer:
            # smear the regressed jets with the JER factor of the standard jets
            for coll in ("JetPtRegressed", "JetPtRegressedPlusNeutrino"):
                if coll in self.events.fields:
                    self.events[coll] = self.apply_default_jer_to_regressed_jets(
                        self.events[coll], variation
                    )

        # Build "Jet" from the regressed/standard collections. Taking a whole
        # collection (not just pt) keeps every pt-dependent field consistent.
        if self.approach in ("first", "boosted"):
            for coll in ("JetDefault", "JetPtRegressed", "JetPtRegressedPlusNeutrino"):
                if coll not in self.events.fields:
                    raise ValueError(
                        f"Collection '{coll}' is required to build the regressed jets "
                        "but was not found. Make sure define_jet_collections() "
                        "is called and that the jet calibration of the year "
                        "regresses the pt into 'JetPtRegressed' and "
                        "'JetPtRegressedPlusNeutrino'."
                    )
            jets_reg = self.regressed_jets_for_merging("JetPtRegressed")
            jets_reg_nu = self.regressed_jets_for_merging("JetPtRegressedPlusNeutrino")
            if self.separate_regression_by_btag:
                # Default: split the pt regression by b-tag: +neutrino regression
                # for high-b-tag jets (above the loose WP), plain regression for
                # the rest, each falling back to the standard JEC jets.
                self.events["Jet"] = merge_regressed_jets(
                    jets_high_btag=[
                        jets_reg_nu,
                        self.events["JetDefault"],
                    ],
                    jets_low_btag=[
                        jets_reg,
                        self.events["JetDefault"],
                    ],
                    params=self.params,
                    year=self._year,
                )
            else:
                # Old behaviour (no b-tag split): +neutrino regression wherever
                # valid, else the standard JEC jets.
                self.events["Jet"] = merge_regressed_jets(
                    [
                        jets_reg_nu,
                        self.events["JetDefault"],
                    ],
                )
        elif is_second_like(self.approach):
            # high b-tag jets (loose WP): +neutrino regression; the others the
            # standard JEC, or, with `regression_low_btag_no_neutrino`
            # ("synchronization" approach), the regression without neutrinos.
            # Jets without a valid regression take the standard JEC.
            jets_low_btag = [self.events["JetDefault"]]
            if getattr(self, "regression_low_btag_no_neutrino", False):
                if "JetPtRegressed" not in self.events.fields:
                    raise ValueError(
                        "regression_low_btag_no_neutrino needs the 'JetPtRegressed' "
                        "collection: make sure the jet calibration of the year "
                        "regresses the pt into it."
                    )
                jets_low_btag = [
                    self.regressed_jets_for_merging("JetPtRegressed")
                ] + jets_low_btag
            self.events["Jet"] = merge_regressed_jets(
                jets_high_btag=[
                    self.regressed_jets_for_merging("JetPtRegressedPlusNeutrino"),
                    self.events["JetDefault"],
                ],
                jets_low_btag=jets_low_btag,
                params=self.params,
                year=self._year,
            )
        else:
            raise ValueError(
                f"Approach {self.approach} not known. Choose 'first', 'second', "
                "'synchronization' or 'boosted'."
            )

        # save also the different pt definitions for bookkeeping
        # we anyway miss the different mass definitions and the various variations
        self.events["Jet"] = ak.with_field(
            self.events.Jet,
            self.events.JetDefault.pt,
            "pt_default",
        )
        self.events["Jet"] = ak.with_field(
            self.events.Jet,
            self.events.JetPtRegressedPlusNeutrino.pt,
            "pt_regressed",
        )

        # resolution of the regressed pt, under an algorithm-independent name
        self.events["Jet"] = ak.with_field(
            self.events.Jet,
            self.events.Jet[
                get_pt_regression_resolution_branch(self.params, self._year)
            ],
            "pt_raw_res",
        )

        # jet veto maps: per-jet and event flags (see `jet_veto_map_mode`)
        if self.store_jet_veto_map_flags:
            passes = self.jets_pass_jet_veto_map(self.events.Jet)
            self.events["Jet"] = ak.with_field(
                self.events.Jet, passes, "passes_jetvetomap"
            )
            self.events["passJetVetoMap"] = ak.all(passes, axis=1)
            # with `jet_veto_map_mode: "jet"` the vetoed jets stay in Jet (with
            # their NanoAOD index and passes_jetvetomap = False) and are removed
            # by every jet selection (`select_jets`)

        if self.add_jet_spanet:
            # reorder the jets by pt regressed
            self.events["Jet"] = self.events["Jet"][
                ak.argsort(self.events["Jet"].pt, axis=1, ascending=False)
            ]

        # get index after reordering in pt
        self.events["Jet"] = ak.with_field(
            self.events.Jet, ak.local_index(self.events.Jet, axis=1), "index"
        )

        if (
            self.tight_cuts
            and "pt_tight" in self.params.object_preselection["Jet"].keys()
        ):
            self.pt_cut_name = "pt_tight"
        else:
            self.pt_cut_name = "pt"

        # leptons first, so that the jet selection can be cleaned against them
        # (`dr_lep` with `clean_ele_coll: ElectronGood`, `clean_mu_coll: MuonGood`
        # in the object preselection)
        self.events["Electron"] = ak.with_field(
            self.events.Electron,
            self.events.Electron.eta + self.events.Electron.deltaEtaSC,
            "etaSC",
        )

        self.events["ElectronGood"] = lepton_selection(
            self.events, "Electron", self.params
        )
        self.events["MuonGood"] = lepton_selection(self.events, "Muon", self.params)

        self.select_jets("JetGood", "Jet")

        # order jet by btag score
        self.events["JetGood"] = self.events.JetGood[
            ak.argsort(self.events.JetGood.btagB, axis=1, ascending=False)
        ]
        # keep only the first 4 jets for the Higgs candidates reconstruction
        self.events["JetGoodHiggs"] = self.events.JetGood[:, :4]

        # Trying to reshuffle jets 4 and above by pt instead of b-tag score
        if self.fifth_jet == "pt":
            jets5plus = self.events["JetGood"][:, 4:]
            jets5plus_pt = jets5plus[ak.argsort(jets5plus.pt, axis=1, ascending=False)]
            self.events["JetGood"] = ak.concatenate(
                (self.events["JetGoodHiggs"], jets5plus_pt), axis=1
            )

        # Define the Matched collections
        self.events["JetGoodMatched"] = ak.mask(
            self.events["JetGood"],
            ~ak.is_none(self.events["JetGood"].provenance_X, axis=1),
        )
        self.events["JetGoodHiggsMatched"] = ak.mask(
            self.events["JetGoodHiggs"],
            ~ak.is_none(self.events["JetGoodHiggs"].provenance_X, axis=1),
        )

    # def apply_preselection(self, variation):
    #     """
    #     Workaround to have the possibility for preselections depending on samples
    #     Needs correct implementation in the config file to create a dict of all required samples.
    #     The keys can then be set as samples and the values are the cuts for the respective sample
    #     """
    #     self._preselections_temp = self._preselections
    #     if isinstance(self._preselections, dict):
    #         self._preselections = self._preselections_temp[self._sample]
    #     super().apply_preselection(self, variation)
    #     self._preselections = self._preselections_temp

    def get_random_pt_weights(self, rand_type):
        """
        Draw one pt smearing factor per event for the current chunk.

        The generator is seeded from the dataset name and from the first event of
        the chunk, so the weights are reproducible from one run to the next,
        differ between chunks and between datasets, and do not depend on which
        worker picks the chunk up.
        """
        if rand_type == 0.5:
            low, width = 0.5, 1.0  # [0.5,1.5]
        elif rand_type == 0.3:
            low, width = 0.3, 1.4  # [0.3,1.7]
        elif rand_type == 0.1:
            low, width = 0.1, 9.9  # [0.1,10.0]
        else:
            raise ValueError(f"Invalid input. rand_type {rand_type} not known.")

        if len(self.events) > 0:
            chunk_tag = f"{self.events.luminosityBlock[0]}|{self.events.event[0]}"
        else:
            chunk_tag = "empty"
        # hashlib instead of hash(): the built-in string hash is salted per
        # process, so it would not be reproducible across runs
        chunk_id = f"{RANDOM_PT_SEED}|{self.events.metadata['dataset']}|{chunk_tag}"
        seed = int.from_bytes(hashlib.sha256(chunk_id.encode()).digest()[:8], "little")

        rng = np.random.default_rng(seed)
        random_weights = ak.Array(rng.random(len(self.events)) * width + low)
        return ak.to_regular(random_weights[:, np.newaxis], axis=1)

    def flatten_pt(self, rand_type, jet_collection):
        # The smearing factor is a property of the event, not of the jet
        # collection: several collections of the same chunk are flattened one
        # after the other and then fed together to SPANet (e.g.
        # JetGoodProvHiggsPtFlattenPadded and
        # JetGoodVBFMergedProvVBFPtFlattenPadded), and the factor is
        # stored only once per event as `random_pt_weights`. So it is drawn once
        # per chunk and reused by every following call, otherwise the two halves
        # of an event would be scaled differently and the stored column would
        # only match the collection flattened last.
        if "random_pt_weights" in self.events.fields:
            random_weights = self.events.random_pt_weights
        else:
            random_weights = self.get_random_pt_weights(rand_type)
            self.events = ak.with_field(
                self.events,
                random_weights,
                "random_pt_weights",
            )

        self.events[jet_collection] = ak.with_field(
            self.events[jet_collection],
            self.events[jet_collection].pt,
            "pt_orig",
        )
        self.events[jet_collection] = ak.with_field(
            self.events[jet_collection],
            self.events[jet_collection].pt * random_weights,
            "pt",
        )
        self.events[jet_collection] = ak.with_field(
            self.events[jet_collection],
            self.events[jet_collection].mass,
            "mass_orig",
        )
        self.events[jet_collection] = ak.with_field(
            self.events[jet_collection],
            self.events[jet_collection].mass * random_weights,
            "mass",
        )

    def generate_btag_workingpoints(self, jets, num_wp):
        if hasattr(jets, "btagBB"):
            btag = "btagBB"
            wps = {"M": 0.95, "T": 0.975, "XT": 0.99}
        else:
            btag = "btagB"
            # L, M, T, XT, XXT of the algorithm chosen for the year
            wps = get_btag_working_points(self.params, self._year)
        btag_wp = ak.zeros_like(jets[btag], dtype=np.int32) - (
            1 if self.old_wp_def else 0
        )
        for i, thr in enumerate(sorted(wps.values())):
            if i >= num_wp:
                break
            btag_wp = ak.where(
                jets[btag] > thr, i + 1 - (1 if self.old_wp_def else 0), btag_wp
            )  # NOTE: the -1 is to use the old configuration

        # raise ValueError("WARNING: change the definition")
        return ak.with_field(jets, btag_wp, f"{btag}_{num_wp}wp")

    def generate_btag_delta_workingpoints(self, jets, num_wp):
        wp_array = jets[f"btagB_{num_wp}wp"]
        num_jets = ak.num(wp_array)
        # pad to 4 jets so that the events with less than 4 jets do not crash;
        # the padded entries are removed at the end
        wp_array = ak.pad_none(wp_array, 4, axis=1)
        deltaWP = ak.where(
            # if 4 jets
            num_jets == 4,
            ak.concatenate(
                [
                    (wp_array[:, 0] - wp_array[:, 1])[..., None],
                    (wp_array[:, 1] - wp_array[:, 0])[..., None],
                    (wp_array[:, 2] - wp_array[:, 3])[..., None],
                    (wp_array[:, 3] - wp_array[:, 2])[..., None],
                    wp_array[:, 4:],
                ],
                axis=1,
            ),
            # if more than 4 jets
            ak.concatenate(
                [
                    (wp_array[:, 0] - wp_array[:, 1])[..., None],
                    (wp_array[:, 1] - wp_array[:, 0])[..., None],
                    (wp_array[:, 2] - wp_array[:, 3])[..., None],
                    (wp_array[:, 3] - wp_array[:, 2])[..., None],
                    (ak.pad_none(wp_array, 5)[:, 4] - wp_array[:, 3])[..., None],
                    # (wp_array[:, 4] - wp_array[:, 3])[..., None],
                    wp_array[:, 5:],
                ],
                axis=1,
            ),
        )
        # back to the number of jets of the collection
        deltaWP = deltaWP[ak.local_index(deltaWP, axis=1) < num_jets]
        return ak.with_field(jets, deltaWP, f"btagB_delta{num_wp}wp")

    def define_quark_provenance(self, bquarks_first, genpart, higgs, z_boson, X_resonance):
        mother_bquarks = genpart[bquarks_first.genPartIdxMother]
        # restrict to b-quarks actually descended from a Higgs or Z boson,
        # dropping any unrelated b-quarks (e.g. from top decays) before
        # computing per-quark provenance labels
        bquarks_from_X = bquarks_first[
            (mother_bquarks.pdgId == 25) | (mother_bquarks.pdgId == 23)
        ]

        # sentinel for "this resonance does not exist in the event"; it must not
        # collide with genPartIdxMother == -1, which NanoAOD uses for "no mother"
        NO_RESONANCE = -999

        def resonance_index(resonance, i):
            # NO_RESONANCE dummy when the event has fewer than i+1 of this resonance
            return ak.fill_none(
                ak.pad_none(resonance.index, i + 1, axis=1)[:, i], NO_RESONANCE
            )

        def provenance_for(resonance):
            leading = resonance_index(resonance, 0)
            subleading = resonance_index(resonance, 1)
            mother_idx = bquarks_from_X.genPartIdxMother
            return ak.where(
                mother_idx == leading, 1,
                ak.where(mother_idx == subleading, 2, -1),
            )

        # one label per entry in bquarks_from_X, for every resonance type: 1 =
        # from the leading (pT-sorted) resonance of that type, 2 = from the
        # subleading one, -1 = not from a resonance of that type at all (e.g. a
        # Z-daughter quark gets -1 in provenance_higgs) or an anomalous mismatch
        provenance_higgs = provenance_for(higgs)
        provenance_z = provenance_for(z_boson)
        provenance_X = provenance_for(X_resonance)

        return provenance_higgs, provenance_z, provenance_X, bquarks_from_X

    def get_jet_higgs_provenance(self, which_bquark, jet_collection):  # -> ak.Array:
        # Select b-quarks at Gen level, coming from H->bb decay
        self.events["GenPart"] = ak.with_field(
            self.events.GenPart, ak.local_index(self.events.GenPart, axis=1), "index"
        )
        genpart = self.events.GenPart

        isHiggs = genpart.pdgId == 25
        isZ = genpart.pdgId == 23
        
        isB = abs(genpart.pdgId) == 5
        isLast = genpart.hasFlags(["isLastCopy"])
        isFirst = genpart.hasFlags(["isFirstCopy"])
        isHard = genpart.hasFlags(["fromHardProcess"])

        higgs = genpart[isHiggs & isLast & isHard]
        higgs = higgs[ak.num(higgs.childrenIdxG, axis=2) == 2]
        higgs = higgs[ak.argsort(higgs.pt, ascending=False)]

        z_boson = genpart[isZ & isLast & isHard]
        z_boson = z_boson[ak.num(z_boson.childrenIdxG, axis=2) == 2]
        z_boson = z_boson[ak.argsort(z_boson.pt, ascending=False)]

        X_resonance = genpart[(isHiggs | isZ) & isLast & isHard]
        X_resonance = X_resonance[ak.num(X_resonance.childrenIdxG, axis=2) == 2]
        X_resonance = X_resonance[ak.argsort(X_resonance.pt, ascending=False)]

        if which_bquark == "last_numba" or which_bquark == "last_numba_with_status":
            if which_bquark == "last_numba":
                bquarks_first = genpart[isB & isHard & isFirst]
            else:
                outgoing_part = genpart[genpart.status == 23]
                bquarks_first = outgoing_part[abs(outgoing_part.pdgId) == 5]

            # define provenance for different kind of resonances
            provenance_higgs, provenance_z, provenance_X, bquarks_from_X = self.define_quark_provenance(
                bquarks_first, genpart, higgs, z_boson, X_resonance
            )

            # define variables to get the last copy
            children_idxG = ak.without_parameters(genpart.childrenIdxG, behavior={})
            children_idxG_flat = ak.flatten(children_idxG, axis=1)
            genpart_pdgId_flat = ak.flatten(
                ak.without_parameters(genpart.pdgId, behavior={}), axis=1
            )
            genpart_LastCopy_flat = ak.flatten(
                ak.without_parameters(genpart.hasFlags(["isLastCopy"]), behavior={}),
                axis=1,
            )
            genpart_pt_flat = ak.flatten(
                ak.without_parameters(genpart.pt, behavior={}), axis=1
            )
            genparts_flat = ak.flatten(genpart)
            genpart_offsets = np.concatenate(
                [
                    [0],
                    np.cumsum(ak.to_numpy(ak.num(genpart, axis=1), allow_missing=True)),
                ]
            )
            # General case for both Higgs and Z boson
            b_quark_idx = ak.to_numpy(
                bquarks_from_X.index + genpart_offsets[:-1], allow_missing=False
            )
            b_quarks_pdgId = ak.to_numpy(bquarks_from_X.pdgId, allow_missing=False)
            nevents = b_quark_idx.shape[0]
            firstgenpart_idxG = ak.firsts(genpart[:, 0].children).genPartIdxMotherG
            firstgenpart_idxG_numpy = ak.to_numpy(
                firstgenpart_idxG, allow_missing=False
            )

            b_quark_last_idx = get_parton_last_copy(
                b_quark_idx,
                b_quarks_pdgId,
                children_idxG_flat,
                genpart_pdgId_flat,
                genpart_offsets,
                genpart_LastCopy_flat,
                genpart_pt_flat,
                nevents,
                firstgenpart_idxG_numpy,
            )
            bquarks = genparts_flat[b_quark_last_idx]

        elif which_bquark == "last":
            bquarks = genpart[isB & isLast & isHard]
            bquarks_first = bquarks
            while True:
                b_mother = genpart[bquarks_first.genPartIdxMother]
                mask_mother = (abs(b_mother.pdgId) == 5) | (
                    (b_mother.pdgId == 25) | (b_mother.pdgId == 23)
                )
                bquarks = bquarks[mask_mother]
                bquarks_first = bquarks_first[mask_mother]
                b_mother = b_mother[mask_mother]
                stop = ak.all((b_mother.pdgId == 25) | (b_mother.pdgId == 23))
                if stop:
                    break
                bquarks_first = ak.where(
                    abs(b_mother.pdgId) == 5, b_mother, bquarks_first
                )
            # define provenance for different kind of resonances
            provenance_higgs, provenance_z, provenance_X, bquarks_from_X = self.define_quark_provenance(
                bquarks_first, genpart, higgs, z_boson, X_resonance
            )
        elif which_bquark == "first":
            bquarks_first = ak.flatten(X_resonance.children, axis=2)
            # define provenance for different kind of resonances
            provenance_higgs, provenance_z, provenance_X, bquarks_from_X = self.define_quark_provenance(
                bquarks_first, genpart, higgs, z_boson, X_resonance
            )
            bquarks = bquarks_first
        else:
            raise ValueError(
                "which_bquark for the parton matching must be 'first', 'last', 'last_numba' or 'last_numba_with_status'"
            )

        bquarks = ak.with_field(bquarks, provenance_X, "provenance_X")
        bquarks = ak.with_field(bquarks, provenance_higgs, "provenance_higgs")
        bquarks = ak.with_field(bquarks, provenance_z, "provenance_z")
        
        # Adding the provenance_higgs to the quark object
        self.events["bQuark"] = bquarks
        self.events["bQuarkFirst"] = bquarks_first

        # Calling our general object_matching function.
        # The output is an awkward array with the shape of the second argument and None where there is no matching.
        # So, calling like this, we will get out an array of matched_quarks with the dimension of the jet_collection.
        matched_bquarks, matched_jets, deltaR_matched = object_matching(
            bquarks,
            self.events[jet_collection],
            dr_min=self.parton_jet_min_dR,
        )

        # add provenance_higgs
        self.events[jet_collection] = ak.with_field(
            self.events[jet_collection],
            matched_bquarks.provenance_higgs,
            "provenance_higgs",
        )
        self.events[jet_collection] = ak.with_field(
            self.events[jet_collection],
            matched_bquarks.provenance_z,
            "provenance_z",
        )
        self.events[jet_collection] = ak.with_field(
            self.events[jet_collection],
            matched_bquarks.provenance_X,
            "provenance_X",
        )

        # add deltaR information
        self.events[jet_collection] = ak.with_field(
            self.events[jet_collection], deltaR_matched, "dRMatchedJet"
        )

        # add pdgId information
        self.events[jet_collection] = ak.with_field(
            self.events[jet_collection],
            matched_bquarks.pdgId,
            "pdgId",
        )

        self.events["bQuarkMatched"] = matched_bquarks
        self.events["nbQuarkMatched"] = ak.num(self.events.bQuarkMatched, axis=1)

    def do_vbf_parton_matching(self, which_vbf_quark, jet_collection):  # -> ak.Array:
        # Select vbf quarks
        self.events.GenPart = ak.with_field(
            self.events.GenPart, ak.local_index(self.events.GenPart, axis=1), "index"
        )
        genpart = self.events.GenPart

        if which_vbf_quark == "with_status":
            # find the vbf looking at the status
            outgoing_part = genpart[genpart.status == 23]
            # WARNING: can it be that the VBF jets have pdgId ==5? I didn't see any
            vbf_quarks = outgoing_part[abs(outgoing_part.pdgId) != 5]

        elif which_vbf_quark == "with_mothers_children":
            # find the vbf looking if the children of the mother are Higgs
            # for samples which are not vbf this one creates issues
            isQuark = abs(genpart.pdgId) < 7
            isHard = genpart.hasFlags(["fromHardProcess"])

            quarks = genpart[isQuark & isHard]
            quarks = quarks[quarks.genPartIdxMother != -1]

            quarks_mother = genpart[quarks.genPartIdxMother]
            quarks_mother_children = quarks_mother.children
            quarks_mother_children_isH = (
                ak.sum((quarks_mother_children.pdgId == 25), axis=-1) == 2
            )
            vbf_quarks = quarks[quarks_mother_children_isH]
        else:
            raise ValueError(
                "which_vbf_quark for the parton matching must be 'with_status' or 'with_mothers_children'"
            )

        # define variables to get the last copy
        children_idxG = ak.without_parameters(genpart.childrenIdxG, behavior={})
        children_idxG_flat = ak.flatten(children_idxG, axis=1)
        genpart_pdgId_flat = ak.flatten(
            ak.without_parameters(genpart.pdgId, behavior={}), axis=1
        )
        genpart_LastCopy_flat = ak.flatten(
            ak.without_parameters(genpart.hasFlags(["isLastCopy"]), behavior={}), axis=1
        )
        genpart_pt_flat = ak.flatten(
            ak.without_parameters(genpart.pt, behavior={}), axis=1
        )
        genparts_flat = ak.flatten(genpart)
        genpart_offsets = np.concatenate(
            [[0], np.cumsum(ak.to_numpy(ak.num(genpart, axis=1), allow_missing=True))]
        )
        vbf_quark_idx = ak.to_numpy(
            vbf_quarks.index + genpart_offsets[:-1], allow_missing=False
        )
        vbf_quarks_pdgId = ak.to_numpy(vbf_quarks.pdgId, allow_missing=False)
        nevents = vbf_quark_idx.shape[0]
        firstgenpart_idxG = ak.firsts(genpart[:, 0].children).genPartIdxMotherG
        firstgenpart_idxG_numpy = ak.to_numpy(firstgenpart_idxG, allow_missing=False)

        # find the quark last copy
        vbf_quark_last_idx = get_parton_last_copy(
            vbf_quark_idx,
            vbf_quarks_pdgId,
            children_idxG_flat,
            genpart_pdgId_flat,
            genpart_offsets,
            genpart_LastCopy_flat,
            genpart_pt_flat,
            nevents,
            firstgenpart_idxG_numpy,
        )
        vbf_quarks_last = genparts_flat[vbf_quark_last_idx]

        # match quarks with the VBF jet candidates
        matched_vbf_quarks, matched_vbf_jets, deltaR_matched_vbf = object_matching(
            vbf_quarks_last,
            self.events[jet_collection],
            dr_min=self.parton_jet_min_dR,
        )

        provenance_vbf = ak.values_astype(
            ak.mask(
                ak.ones_like(self.events[jet_collection].pt) * 3,
                ~ak.is_none(matched_vbf_jets.pt, axis=1),
            ),
            np.int64,
        )

        self.events[jet_collection] = ak.with_field(
            self.events[jet_collection],
            provenance_vbf,
            "provenance_vbf",
        )

        self.events["quarkVBFMatched"] = ak.with_field(
            matched_vbf_quarks,
            provenance_vbf,
            "provenance_vbf",
        )

        self.events["quarkVBF"] = vbf_quarks_last
        self.events["quarkVBFFirst"] = vbf_quarks

        # matched_vbf_jets = ak.with_field(
        #     matched_vbf_jets, ak.ones_like(matched_vbf_jets.pt) * 3, "provenance_vbf"
        # )
        # matched_vbf_quarks = ak.with_field(
        #     matched_vbf_quarks, matched_vbf_jets.provenance_vbf, "provenance_vbf"
        # )

        # self.events[f"{jet_collection}Matched"] = matched_vbf_jets

    def dummy_provenance(self, jet_collection="Jet", name="provenance"):
        self.events[jet_collection] = ak.with_field(
            self.events[jet_collection],
            ak.mask(
                ak.ones_like(self.events[jet_collection].pt),
                ak.zeros_like(self.events[jet_collection].pt, dtype=bool),
            ),
            # ak.values_astype(
            #     ak.ones_like(self.events[jet_collection].pt) * -1, np.int64
            # ),
            name,
        )

    def count_objects(self, variation):
        # NOTE:  ak.num counts even the None values, while ak.count counts only the non-None values
        self.events["nElectronGood"] = ak.num(self.events.ElectronGood, axis=1)
        self.events["nMuonGood"] = ak.num(self.events.MuonGood, axis=1)
        self.events["nJetGood"] = ak.num(self.events.JetGood, axis=1)
        self.events["nJetGoodHiggs"] = ak.num(self.events.JetGoodHiggs, axis=1)
        self.events["nJetGoodHiggsMatched"] = ak.num(
            self.events.JetGoodHiggsMatched, axis=1
        )
        self.events["nJetGoodMatched"] = ak.num(self.events.JetGoodMatched, axis=1)
        if self.vbf_analysis:
            self.events["nJetGoodVBFCandidates"] = ak.num(
                self.events.JetGoodVBFCandidates, axis=1
            )
        if self.boosted:
            self.events["nFatJetGood"] = ak.num(self.events.FatJetGood, axis=1)

    def HelicityCosTheta(self, higgs, jet):
        higgs = add_fields(higgs, four_vec="Momentum4D")
        higgs_velocity = higgs.to_beta3()
        jet = add_fields(jet, four_vec="Momentum4D")
        jet = jet.boost_beta3(-higgs_velocity)
        return np.cos(jet.theta)

    def Costhetastar_CS(self, higgs1_vec, hh_vec):
        hh_vec = add_fields(hh_vec, four_vec="Momentum4D")
        hh_velocity = hh_vec.to_beta3()
        higgs1_vec = add_fields(higgs1_vec, four_vec="Momentum4D")
        higgs1_vec = higgs1_vec.boost_beta3(-hh_velocity)
        return abs(np.cos(higgs1_vec.theta))

    def get_sigma_mbb(self, jet1, jet2):
        jet1 = add_fields(jet1)
        jet2 = add_fields(jet2)

        # pt_raw_res is the resolution of the jet pt estimated by the regression
        jet1_up = jet1 * (1 + jet1.pt_raw_res)
        jet2_up = jet2 * (1 + jet2.pt_raw_res)

        jet1_down = jet1 * (1 - jet1.pt_raw_res)
        jet2_down = jet2 * (1 - jet2.pt_raw_res)

        jet1_up_sigma = ak.singletons(abs((jet1 + jet2).mass - (jet1_up + jet2).mass))
        jet1_down_sigma = ak.singletons(
            abs((jet1 + jet2).mass - (jet1_down + jet2).mass)
        )
        jet1_sigma_conc = ak.concatenate((jet1_up_sigma, jet1_down_sigma), axis=1)
        sigma_hbbCand_A = ak.max(jet1_sigma_conc, axis=1)

        jet2_up_sigma = ak.singletons(abs((jet1 + jet2).mass - (jet1 + jet2_up).mass))
        jet2_down_sigma = ak.singletons(
            abs((jet1 + jet2).mass - (jet1 + jet2_down).mass)
        )
        jet2_sigma_conc = ak.concatenate((jet2_up_sigma, jet2_down_sigma), axis=1)
        sigma_hbbCand_B = ak.max(jet2_sigma_conc, axis=1)

        # one value per event (None when a jet is missing)
        return np.sqrt(sigma_hbbCand_A**2 + sigma_hbbCand_B**2)

    def get_jets_for_ht(self):
        """Jets entering HT: the JetGood jets (|eta| < 2.5), in the second
        (and synchronization) approach only the ones with pt (on
        `preselection_pt_field`) above `ht_jet_min_pt` (30 GeV,
        `SECOND_APPROACH_HT_MIN_PT`, if not given)."""
        jets = self.events.JetGood
        if is_second_like(self.approach):
            min_pt = getattr(self, "ht_jet_min_pt", None)
            min_pt = (
                SECOND_APPROACH_HT_MIN_PT
                if min_pt is None
                else get_cut_value(min_pt, self._year)
            )
            jets = jets[jets[self.preselection_pt_field] > min_pt]
        return jets

    @property
    def store_jet_veto_map_flags(self):
        """Compute the per-jet and event jet veto map flags (any
        `jet_veto_map_mode`, not with the mixed data)."""
        return getattr(self, "jet_veto_map_mode", None) is not None and not getattr(
            self, "mixeddata", False
        )

    @property
    def jet_veto_map_pt(self):
        """Jet pt field on which the jet veto map is evaluated."""
        return "pt" if getattr(self, "jet_veto_map_regressed_pt", False) else "pt_default"

    def jets_pass_jet_veto_map(self, jets):
        """Per-jet jet veto map flag (PocketCoffea `jet_veto_map_mask`, on the
        `jet_veto_map_pt` pt): False for the jets that make the event fail the
        veto, i.e. the jets with tight lepton veto ID, pt > 15 GeV, |eta| < 5.19,
        EM fraction < 0.9 inside a vetoed region (JME recommendation). `jets`
        must be the `Jet` collection of the events.

        PocketCoffea computes the jet ID of the jets with the `Jet` jet type,
        i.e. with the jet algorithm calibrated into the `Jet` collection
        (`jets_calibration.collection[year]`). Here the standard AK4PFPuppi
        jets are calibrated into `JetDefault` and no algorithm maps to `Jet`, so
        the jet ID is computed with a copy of the parameters where AK4PFPuppi
        maps to `Jet` (as in `get_custom_JetVetoMap_Mask`)."""
        params = copy.copy(self.params)
        params.jets_calibration.collection[self._year] = {"AK4PFPuppi": "Jet"}
        return jet_veto_map_mask(
            self.events,
            self._year,
            params,
            jet_collection="Jet",
            pt_field=self.jet_veto_map_pt,
        )

    def get_jets_not_from_idx(self, jet_idx_to_remove_per_event):
        jet_offsets = np.concatenate(
            [
                [0],
                np.cumsum(
                    ak.to_numpy(ak.num(self.events.Jet, axis=1), allow_missing=True)
                ),
            ]
        )
        local_index_all = ak.local_index(self.events.Jet, axis=1)
        jets_index_all = ak.to_numpy(
            ak.flatten(local_index_all + jet_offsets[:-1]), allow_missing=True
        )
        # Some events may have None entries in the indices to remove (e.g. padded
        # Higgs-jet indices when fewer jets than expected are available). A None
        # index simply means there is no jet to remove for that slot, so drop it
        # before converting to numpy to avoid the ak.to_numpy masked-array error.
        jets_to_remove_flat = ak.flatten(jet_idx_to_remove_per_event + jet_offsets[:-1])
        jets_to_remove_flat = jets_to_remove_flat[~ak.is_none(jets_to_remove_flat)]

        jets_to_remove_idx = ak.to_numpy(
            jets_to_remove_flat,
            allow_missing=False,
        )
        jets_idx_not_from_idx = get_jets_idx_not_from_idx(
            jets_index_all, jets_to_remove_idx
        )
        jets_idx_not_from_idx_unflat = (
            ak.unflatten(jets_idx_not_from_idx, ak.num(self.events.Jet, axis=1))
            - jet_offsets[:-1]
        )
        jets_not_from_idx = self.events.Jet[jets_idx_not_from_idx_unflat >= 0]

        return jets_not_from_idx

    def select_jets(
        self,
        name,
        jet_type_obj_presel,
        from_collection="Jet",
        order_by=None,
        add_all_fields=False,
        apply_max_btag_wp=True,
    ):
        """
        Define `self.events[name]` as `from_collection` with the
        `jet_type_obj_presel` object selection applied (without its
        `max_btag_wp` b-tag veto when `apply_max_btag_wp` is False).

        `order_by` sorts the jets by that field in decreasing order and
        `add_all_fields` turns them into a four-vector keeping every field.

        With `jet_veto_map_mode: "jet"` the jets in the jet veto map regions
        (`passes_jetvetomap` False, computed once per event on Jet) are rejected
        too, so they enter no selected jet collection (JetGood, VBF candidates,
        JetNotFromHiggs, ...).
        """
        # Cut on the pt field chosen with `preselection_pt_field`
        self.events[name], _ = custom_jet_selection(
            self.events,
            from_collection,
            jet_type_obj_presel,
            self.params,
            year=self._year,
            pt_type=self.preselection_pt_field,
            pt_cut_name=self.pt_cut_name,
            apply_max_btag_wp=apply_max_btag_wp,
        )

        if getattr(self, "jet_veto_map_mode", None) == "jet" and self.store_jet_veto_map_flags:
            if "passes_jetvetomap" not in self.events[name].fields:
                raise ValueError(
                    f"jet_veto_map_mode 'jet': the jets of '{from_collection}' have no "
                    "passes_jetvetomap field (computed on Jet in "
                    "apply_object_preselection)."
                )
            self.events[name] = self.events[name][self.events[name].passes_jetvetomap]

        if add_all_fields:
            self.events[name] = add_fields(self.events[name], "all")

        if order_by is not None:
            self.events[name] = self.events[name][
                ak.argsort(
                    getattr(self.events[name], order_by), axis=1, ascending=False
                )
            ]

        return self.events[name]

    def select_jets_not_from_idx(
        self,
        name,
        jet_idx_to_remove,
        jet_type_obj_presel="JetVBF",
        order_by=None,
        add_all_fields=True,
        apply_max_btag_wp=True,
    ):
        """
        Same as `select_jets`, on the jets that `jet_idx_to_remove` leaves over.

        The jets before the selection are stored under the same name, so that
        each collection needs a single `self.events` key.
        """
        self.events[name] = self.get_jets_not_from_idx(jet_idx_to_remove)

        return self.select_jets(
            name,
            jet_type_obj_presel,
            from_collection=name,
            order_by=order_by,
            add_all_fields=add_all_fields,
            apply_max_btag_wp=apply_max_btag_wp,
        )

    def define_higgs_dnn_variables(
        self,
        higgs1,
        higgs2,
        jets_from_higgs,
        sb_variables,
    ):
        """
        DNN variables which depend only on the Higgs pairing.

        They are defined before the VBF pairing, so that the VBF discriminator
        model, which takes them as inputs, can be evaluated only once to get
        both the VBF pairing and the ggF/VBF score.
        """
        ########################
        # ADDITIONAL VARIABLES #
        ########################

        # HT : scalar sum of the pt of the JetGood jets (|eta| < 2.5), above
        # 30 GeV in the second approach
        self.events["HT"] = ak.sum(self.get_jets_for_ht().pt, axis=1)

        self.events["era"] = ak.full_like(
            self.events.HT, era_dict[f"{self._year}_{self._era}"]
        )
        self.events["year"] = ak.full_like(self.events.HT, year_dict[f"{self._year}"])

        # Minimum ∆R ( jj ) among all possible pairings of the leading b-tagged jets
        # Maximum ∆R( jj ) among all possible pairings of the leading b-tagged jets
        _, JetGood2 = ak.unzip(
            ak.cartesian(
                [
                    self.events.JetGood[:, :4],
                    self.events.JetGood[:, :4],
                ],
                nested=True,
            )
        )
        dR = self.events.JetGood[:, :4].delta_r(JetGood2)
        # remove dR between the same jets
        dR = ak.mask(dR, dR > 0)
        # flatten the last 2 dimension of the dR array  to get an array for each event
        dR = ak.flatten(dR, axis=2)
        self.events["dR_min"] = ak.min(dR, axis=1)
        self.events["dR_max"] = ak.max(dR, axis=1)

        sigma_over_higgs1_reco_mass = (
            self.get_sigma_mbb(
                jets_from_higgs[:, 0],
                jets_from_higgs[:, 1],
            )
            / higgs1.mass
        )
        sigma_over_higgs2_reco_mass = (
            self.get_sigma_mbb(
                jets_from_higgs[:, 2],
                jets_from_higgs[:, 3],
            )
            / higgs2.mass
        )

        # Leading-pT H candidate pT , η, φ, and mass
        # Subleading-pT H candidate pT , η, φ, and mass
        # Angular separation (∆R) between b jets for each H candidate
        higgs1 = ak.with_field(
            higgs1,
            jets_from_higgs[:, 0].delta_r(jets_from_higgs[:, 1]),
            "dR",
        )
        higgs2 = ak.with_field(
            higgs2,
            jets_from_higgs[:, 2].delta_r(jets_from_higgs[:, 3]),
            "dR",
        )

        # helicity | cos θ | for each H candidate
        higgs1 = ak.with_field(
            higgs1,
            abs(self.HelicityCosTheta(higgs1, jets_from_higgs[:, 0])),
            "helicityCosTheta",
        )
        higgs2 = ak.with_field(
            higgs2,
            abs(
                self.HelicityCosTheta(
                    higgs2,
                    jets_from_higgs[:, 2],
                )
            ),
            "helicityCosTheta",
        )

        # di-Higgs system
        # pT , η, and mass of HH system
        hh = add_fields(higgs1 + higgs2)

        # | cos θ ∗ | of HH system
        hh = ak.with_field(
            hh,
            self.Costhetastar_CS(higgs1, hh),
            "Costhetastar_CS",
        )

        # Angular separation (∆R, ∆η, ∆φ) between H candidates
        hh = ak.with_field(
            hh,
            higgs1.delta_r(higgs2),
            "dR",
        )
        hh = ak.with_field(
            hh,
            abs(higgs1.eta - higgs2.eta),
            "dEta",
        )
        hh = ak.with_field(
            hh,
            higgs1.delta_phi(higgs2),
            "dPhi",
        )

        if sb_variables:
            # dPhi
            higgs1 = ak.with_field(
                higgs1,
                jets_from_higgs[:, 0].delta_phi(jets_from_higgs[:, 1]),
                "dPhi",
            )
            higgs2 = ak.with_field(
                higgs2,
                jets_from_higgs[:, 2].delta_phi(jets_from_higgs[:, 3]),
                "dPhi",
            )

            # dEta
            higgs1 = ak.with_field(
                higgs1,
                abs(jets_from_higgs[:, 0].eta - jets_from_higgs[:, 1].eta),
                "dEta",
            )
            higgs2 = ak.with_field(
                higgs2,
                abs(jets_from_higgs[:, 2].eta - jets_from_higgs[:, 3].eta),
                "dEta",
            )

        return (
            higgs1,
            higgs2,
            hh,
            sigma_over_higgs1_reco_mass,
            sigma_over_higgs2_reco_mass,
        )

    def define_add_jet_dnn_variables(
        self,
        higgs1,
        higgs2,
        jet_higgs_idx_per_event,
        sb_variables,
        jet_vbf_idx_per_event=None,
    ):
        """
        DNN variables of the additional jet, which depend on both the Higgs and
        the VBF pairing.
        """
        # the additional jet is searched among the jets which are not used by the
        # Higgs pairing and, when the VBF pairing is available, not used by it
        # either
        jet_idx_from_pairings = jet_higgs_idx_per_event
        if jet_vbf_idx_per_event is not None:
            jet_idx_from_pairings = ak.concatenate(
                [jet_higgs_idx_per_event, jet_vbf_idx_per_event], axis=1
            )

        self.select_jets_not_from_idx(
            "JetNotFromHiggs",
            jet_idx_from_pairings,
            jet_type_obj_presel="Jet",
            add_all_fields=False,
        )

        if self.add_jet_spanet:
            if self.fifth_jet == "pt":
                # order the self.events["JetNotFromHiggs"] according to btag or to pt
                # depending on wether the pairing chose the 5th jet or not
                self.events["JetNotFromHiggs"] = ak.where(
                    self.events["btag_order_add_jet"],
                    self.events["JetNotFromHiggs"][
                        ak.argsort(
                            self.events["JetNotFromHiggs"].btagB,
                            axis=1,
                            ascending=False,
                        )
                    ],
                    self.events["JetNotFromHiggs"][
                        ak.argsort(
                            self.events["JetNotFromHiggs"].pt, axis=1, ascending=False
                        )
                    ],
                )
            else:
                self.events["JetNotFromHiggs"] = self.events["JetNotFromHiggs"][
                    ak.argsort(
                        self.events["JetNotFromHiggs"].btagB,
                        axis=1,
                        ascending=False,
                    )
                ]

        add_jet1pt = ak.pad_none(self.events.JetNotFromHiggs, 1, clip=True)[:, 0]

        if sb_variables:
            # add jet and higgs1
            add_jet1pt = ak.with_field(
                add_jet1pt,
                abs(add_jet1pt.eta - higgs1.eta),
                "LeadingHiggs_dEta",
            )
            add_jet1pt = ak.with_field(
                add_jet1pt,
                add_jet1pt.delta_phi(higgs1),
                "LeadingHiggs_dPhi",
            )
            add_jet1pt = ak.with_field(
                add_jet1pt,
                (add_jet1pt + higgs1).mass,
                "LeadingHiggs_mass",
            )

            # add jet and higgs2
            add_jet1pt = ak.with_field(
                add_jet1pt,
                abs(add_jet1pt.eta - higgs2.eta),
                "SubLeadingHiggs_dEta",
            )
            add_jet1pt = ak.with_field(
                add_jet1pt,
                add_jet1pt.delta_phi(higgs2),
                "SubLeadingHiggs_dPhi",
            )
            add_jet1pt = ak.with_field(
                add_jet1pt,
                (add_jet1pt + higgs2).mass,
                "SubLeadingHiggs_mass",
            )

        return add_jet1pt

    def define_boosted_dnn_variables(self, higgs1, higgs2, cleaned_jets, vbf_variables):
        # HT : scalar sum of the pt of the JetGood jets (|eta| < 2.5), above
        # 30 GeV in the second approach
        self.events["HT"] = ak.sum(self.get_jets_for_ht().pt, axis=1)

        self.events["era"] = ak.full_like(
            self.events.HT, era_dict[f"{self._year}_{self._era}"]
        )
        self.events["year"] = ak.full_like(self.events.HT, year_dict[f"{self._year}"])

        # Angular separation (∆R) between jets and H candidate
        dR = higgs1[:, None].delta_r(
            cleaned_jets
        )  # dr: shape [nEvents, nJets] (jagged in nJets)

        # index of the closest jet per event (None for events with no jets)
        min_idx = ak.argmin(dR, axis=1)  # shape [nEvents]
        # take the jet at min_idx within each event
        idx = ak.local_index(cleaned_jets, axis=1)  # [nEvents, nJets]
        mask = idx == min_idx[:, None]  # [nEvents, nJets]
        closest_jet = ak.firsts(cleaned_jets[mask])  # [nEvents]

        # sum higgs1 and closest_jet four vectors
        h_plus_j = higgs1 + closest_jet

        m_hj = h_plus_j.mass
        dR_min = ak.min(dR, axis=1)

        higgs1 = ak.with_field(
            higgs1,
            ak.fill_none(dR_min, self.pad_value),
            "dR_Hjet_min",
        )
        higgs1 = ak.with_field(
            higgs1,
            ak.fill_none(m_hj, self.pad_value),
            "m_Hjet_min_dR",
        )

        # second higgs candidate
        dR = higgs2[:, None].delta_r(cleaned_jets[:])

        idx = ak.local_index(cleaned_jets, axis=1)  # [nEvents, nJets]
        mask = idx == min_idx[:, None]  # [nEvents, nJets]
        closest_jet = ak.firsts(cleaned_jets[mask])  # [nEvents]

        # sum higgs1 and closest_jet four vectors
        h_plus_j = higgs2 + closest_jet

        m_hj = h_plus_j.mass
        dR_min = ak.min(dR, axis=1)

        higgs2 = ak.with_field(
            higgs2,
            ak.fill_none(dR_min, self.pad_value),
            "dR_Hjet_min",
        )
        higgs2 = ak.with_field(
            higgs2,
            ak.fill_none(m_hj, self.pad_value),
            "m_Hjet_min_dR",
        )

        # di-Higgs system
        # pT, η, and mass of HH system
        hh = add_fields(higgs1 + higgs2)

        # | cos θ ∗ | of HH system
        hh = ak.with_field(
            hh,
            self.Costhetastar_CS(higgs1, hh),
            "Costhetastar_CS",
        )

        # Angular separation (∆R, ∆η, ∆φ) between H candidates
        hh = ak.with_field(
            hh,
            higgs1.delta_r(higgs2),
            "dR",
        )
        hh = ak.with_field(
            hh,
            abs(higgs1.eta - higgs2.eta),
            "dEta",
        )
        hh = ak.with_field(
            hh,
            higgs1.delta_phi(higgs2),
            "dPhi",
        )

        if vbf_variables:
            # the ak.firsts is needed because vbf_candidate.j_lead and j_sublead are jagged arrays with one or zero entries per event
            cleaned_jets_padded = ak.pad_none(cleaned_jets, 2, axis=1)
            LeadingVBFJet = ak.firsts(cleaned_jets_padded[:, 0:1])
            SubLeadingVBFJet = ak.firsts(cleaned_jets_padded[:, 1:2])

            # centrality of the Higgs candidates w.r.t. the VBF jets
            C_1 = np.exp(
                -4
                / (LeadingVBFJet.eta - SubLeadingVBFJet.eta) ** 2
                * (higgs1.eta - (LeadingVBFJet.eta + SubLeadingVBFJet.eta) / 2) ** 2
            )
            C_2 = np.exp(
                -4
                / (LeadingVBFJet.eta - SubLeadingVBFJet.eta) ** 2
                * (higgs2.eta - (LeadingVBFJet.eta + SubLeadingVBFJet.eta) / 2) ** 2
            )

            higgs1 = ak.with_field(
                higgs1,
                ak.fill_none(C_1, self.pad_value),
                "centrality",
            )
            higgs2 = ak.with_field(
                higgs2,
                ak.fill_none(C_2, self.pad_value),
                "centrality",
            )

            self.events = ak.with_field(
                self.events, np.abs(LeadingVBFJet.eta - SubLeadingVBFJet.eta), "dEta"
            )

            return (
                higgs1,
                higgs2,
                hh,
                LeadingVBFJet,
                SubLeadingVBFJet,
            )

        return (
            higgs1,
            higgs2,
            hh,
        )

    def get_true_pairing_and_compare(self, suffix="", pairing_predictions=None):
        # reconstruct the higgs candidates
        (
            self.events[f"HiggsLeading{suffix}"],
            self.events[f"HiggsSubLeading{suffix}"],
            self.events[f"JetGoodFromHiggsOrdered{suffix}"],
            pairing_true,
        ) = reconstruct_higgs_from_provenance(self.events.JetGoodMatched)

        matched_jet_higgs_idx_not_none = self.events.JetGoodMatched.index[
            ~ak.is_none(self.events.JetGoodMatched.index, axis=1)
        ]

        # Define distance parameter for selection:
        self.events[f"Rhh{suffix}"] = np.sqrt(
            (self.events[f"HiggsLeading{suffix}"].mass - 125) ** 2
            + (self.events[f"HiggsSubLeading{suffix}"].mass - 120) ** 2
        )

        if pairing_predictions is not None:
            # Masking and calculating efficiency
            # Need to sort the double pairs in innermost dimension for easier evaluation
            pairing_predictions = ak.sort(ak.Array(pairing_predictions), axis=-1)
            # keep only the jets given to the pairing model. With
            # `max_num_jets_higgs_pairing` = None, these are all the jets of the
            # first sequential input (the Higgs jets for a model with separate
            # Higgs and VBF inputs)
            max_num_jets_pairing = self.max_num_jets_higgs_pairing
            if max_num_jets_pairing is None:
                max_num_jets_pairing = get_sequential_collection_sizes(
                    self.events, self.spanet_input_name, None
                )[0][1]
            pairing_true = ak.where(
                pairing_true < max_num_jets_pairing,
                pairing_true,
                -1,
            )

            mask_fully_matched = ak.all(ak.flatten(pairing_true, axis=2) >= 0, axis=1)
            pairing_true = ak.sort(pairing_true, axis=-1)

            match_0 = ak.all(
                pairing_true[:, 0] == pairing_predictions[:, 0], axis=-1
            )  # shape: (N_events, 2)
            match_1 = ak.all(
                pairing_true[:, 0] == pairing_predictions[:, 1], axis=-1
            )  # shape: (N_events, 2)
            match_2 = ak.all(
                pairing_true[:, 1] == pairing_predictions[:, 0], axis=-1
            )  # shape: (N_events, 2)
            match_3 = ak.all(
                pairing_true[:, 1] == pairing_predictions[:, 1], axis=-1
            )  # shape: (N_events, 2)
            correct_prediction = (match_0 | match_1) & (match_2 | match_3)

            self.events["correct_prediction"] = correct_prediction
            self.events["correct_prediction_fully_matched"] = ak.mask(
                correct_prediction, mask_fully_matched
            )
        else:
            mask_fully_matched = ak.all(ak.flatten(pairing_true, axis=2) >= 0, axis=1)

        self.events["mask_fully_matched"] = mask_fully_matched

        return matched_jet_higgs_idx_not_none

    def eval_spanet(self):
        """
        Run the SPANet pairing model and extract the best jet assignment.

        The output is cached for the chunk. The VBF workflow needs the Higgs
        pairing before `process_extra_after_presel` runs, to build the VBF
        candidates from the jets the pairing leaves over; without the cache the
        same model would then be run a second time on the same events.
        """
        if self._spanet_output is not None:
            return self._spanet_output

        model_session_spanet, input_name_spanet, output_name_spanet = get_model_session(
            self.spanet, "spanet"
        )

        spanet_output, _ = get_onnx_prediction(
            model_session_spanet,
            input_name_spanet,
            output_name_spanet,
            self.events,
            self.spanet_input_name,
            self.pad_value,
            self.pad_value_spanet,
            self.max_num_jets_higgs_pairing,
            spanet_global_mask=self.spanet_global_mask,
        )
        # Not needed anymore
        del model_session_spanet, input_name_spanet, output_name_spanet

        sequential_collections = get_sequential_collection_sizes(
            self.events, self.spanet_input_name, self.max_num_jets_higgs_pairing
        )
        if len(sequential_collections) == 1:
            jet_coll_pairing = sequential_collections[0][0]
        else:
            # Model with several sequential inputs (e.g. the Higgs jets
            # `JetGoodProvHiggsPadded` and the VBF candidates
            # `JetGoodVBFMergedProvVBFPadded`): the assignment indices run over
            # the concatenation of the inputs, so the resonances are built out
            # of the same concatenation (Higgs jets first, VBF jets after)
            jet_coll_pairing = "JetSPANetSequentialPadded"
            self.events[jet_coll_pairing] = self.concatenate_sequential_collections(
                sequential_collections
            )

        # if an event has less than 6 jets, than remove the vbf prob matrix
        cleaned_assignment_prob = clean_assignment_prob(
            spanet_output["assignment_prob"], self.events[jet_coll_pairing]
        )

        (
            pairing_predictions,
            best_pairing_probability,
            second_best_pairing_probability,
            worst_pairing_probability,
        ) = get_best_pairings(cleaned_assignment_prob)

        self._spanet_output = (
            pairing_predictions,
            jet_coll_pairing,
            spanet_output,
            best_pairing_probability,
            second_best_pairing_probability,
            worst_pairing_probability,
        )

        return self._spanet_output

    def eval_vbf_discriminator(self):
        """
        Run the standalone ggF/VBF discriminator model and cache its output.

        The same model can provide both the ggF/VBF score and the VBF pairing,
        so the ONNX session is created (and run) only the first time it is
        needed in a chunk.
        """
        if self._vbf_discriminator_output is None:
            (
                model_session_vbf_discriminator,
                input_name_vbf_discriminator,
                output_name_vbf_discriminator,
            ) = get_model_session(self.vbf_discriminator, "vbf_discriminator")

            self._vbf_discriminator_output, _ = get_onnx_prediction(
                model_session_vbf_discriminator,
                input_name_vbf_discriminator,
                output_name_vbf_discriminator,
                self.events,
                self.vbf_discriminator_input_variables,
                self.pad_value,
                self.pad_value_spanet,
                self.max_num_jets_vbf_discriminator,
                spanet_global_mask=self.spanet_global_mask,
            )

            del (
                model_session_vbf_discriminator,
                input_name_vbf_discriminator,
                output_name_vbf_discriminator,
            )

        return self._vbf_discriminator_output

    def concatenate_sequential_collections(self, collection_sizes):
        """
        Concatenate the sequential input collections of a SPANet model, each
        padded (with None) to the size it is fed with, in the order of
        `collection_sizes` (as given by `get_sequential_collection_sizes`).

        The assignment indices predicted by SPANet run over this
        concatenation. Only the fields common to all the collections are kept,
        since concatenating records with different fields gives a UnionArray.
        """
        padded_collections = [
            add_fields(
                ak.pad_none(self.events[collection], size, axis=1, clip=True), "all"
            )
            for collection, size in collection_sizes
        ]
        common_fields = [
            field
            for field in padded_collections[0].fields
            if all(field in coll.fields for coll in padded_collections)
        ]
        return ak.zip(
            {
                field: ak.concatenate(
                    [coll[field] for coll in padded_collections], axis=1
                )
                for field in common_fields
            },
            with_name="PtEtaPhiMLorentzVector",
        )

    def eval_vbf_pairing(self):
        """
        Get the VBF jet pair from the SPANet model saved in `vbf_discriminator`,
        when this model also predicts the VBF assignment (2 jets) on top of the
        ggF/VBF classification.

        Returns None when no such model is configured, so that the caller can
        fall back to the pair of the Higgs pairing model or to the leading-mjj
        pair.
        """
        if not (
            self.vbf_pairing_from_vbf_discriminator
            and self.vbf_discriminator
            and self.vbf_discriminator != self.spanet
            and self.vbf_discriminator_input_variables
            and "sequential" in self.vbf_discriminator_input_variables
        ):
            return None

        assignment_prob = self.eval_vbf_discriminator()["assignment_prob"]
        if len(assignment_prob) == 0:
            # the model only does the ggF/VBF classification
            logger.debug(
                "The model %s does not provide any jet assignment",
                self.vbf_discriminator,
            )
            return None

        # the assignment indices run over the concatenation of all the
        # sequential inputs of the model, in the order and with the padding
        # they are fed with (e.g. 4 Higgs jets followed by 5 VBF candidates)
        jet_collection = self.concatenate_sequential_collections(
            get_sequential_collection_sizes(
                self.events,
                self.vbf_discriminator_input_variables,
                self.max_num_jets_vbf_discriminator,
            )
        )

        # the prediction is kept also for the events with less than two VBF
        # candidates: a jet predicted on a padded position is dropped, so that
        # the VBF pair can have a single jet
        # only the best assignment is needed: skip the loop over all of them
        pairing_predictions, *_ = get_best_pairings(
            [np.copy(prob) for prob in assignment_prob], best_only=True
        )

        # the VBF pair is the last resonance predicted by the model
        return reconstruct_vbf_jets_from_idx(
            jet_collection, pairing_predictions[:, -1, :]
        )

    def define_vbf_jet_collections(self):
        """
        VBF jet collections built right after the object preselection, shared by
        the resolved and the boosted VBF workflows.

        `JetGoodVBFCandidates` are the jets passing the `JetVBF` selection which
        are not among the `max_num_jets_good` jets leading in b-tag score
        (`JetGoodClip`), ordered by pt: the VBF pair is chosen among them.
        `JetGoodVBFCandidatesNoBtagVeto` are the same without the b-tag veto of
        `JetVBF` (`max_btag_wp`): the VBF jets fed to SPANet.
        """
        # get idx of good jets after preselection
        self.events["JetGoodClip"] = copy.copy(
            self.events.JetGood[:, : self.max_num_jets_good]
        )

        # VBF candidates: the jets the b-tag ordered clip leaves over, in pt order
        self.select_jets_not_from_idx(
            "JetGoodVBFCandidates", self.events.JetGoodClip.index, order_by="pt"
        )
        self.select_vbf_candidates_no_btag_veto()

        # provenance of the Higgs candidates
        self.events["JetGoodHiggs"] = ak.with_field(
            self.events["JetGoodHiggs"],
            self.events["JetGoodHiggs"].provenance_X,
            "provenance",
        )

    def select_vbf_candidates_no_btag_veto(self):
        """`JetGoodVBFCandidatesNoBtagVeto`: the jets passing the `JetVBF`
        selection without its b-tag veto (eta, pt, jet ID, jet veto map and the
        HE mitigation only) which are not in `JetGoodClip`, ordered by pt."""
        self.select_jets_not_from_idx(
            "JetGoodVBFCandidatesNoBtagVeto",
            self.events.JetGoodClip.index,
            order_by="pt",
            apply_max_btag_wp=False,
        )

    def define_vbf_pair_collections(self):
        """
        VBF collections out of the VBF candidates, shared by the resolved and the
        boosted VBF workflows:

        - the pair fed to SPANet, `spanet_vbf_pair`, of `vbf_pair_definition`,
          i.e. only one of `JetGoodVBFLeadingMjj` (the pair leading in mjj,
          ordered by energy) or `JetGoodVBFLeadingPtOppositeEta` (the leading-pt
          jet and the leading-pt jet in the opposite eta hemisphere,
          eta1 * eta2 < 0, ordered by pt), among `JetGoodVBFCandidatesNoBtagVeto`
        - `JetAdditionalGoodVBF`: the candidates without b-tag veto left over by
          that pair, ordered by `jets_add_vbf_order` and padded to
          `max_num_jets_add_vbf`
        - `JetGoodVBFMergedProvVBFPadded`: that pair followed by the additional
          jets, with `provenance` = `provenance_vbf`, i.e. the VBF jets fed to
          SPANet (as in the older trainings, without the b-tag veto of `JetVBF`)
        - `JetGoodVBFPair`: the VBF pair of the approach among
          `JetGoodVBFCandidates` (with the b-tag veto of `JetVBF`), ordered by
          pt: the VBF jets of the categories when no pairing model is applied
        """
        # only the pair of `vbf_pair_definition` is used: build only that one
        name, pair_function = VBF_PAIR_DEFINITIONS[self.vbf_pair_definition()]

        # VBF pair of the approach, with the b-tag veto
        self.events[VBF_TRAINING_JET_COLL] = order_jet_pair_by_pt(
            pair_function(self.events, "JetGoodVBFCandidates")
        )

        # pair fed to SPANet, without the b-tag veto
        self.events[name] = pair_function(
            self.events, "JetGoodVBFCandidatesNoBtagVeto"
        )
        spanet_vbf_pair = self.spanet_vbf_pair()
        pair_idx = spanet_vbf_pair.index[~ak.is_none(spanet_vbf_pair.pt, axis=1)]

        # get additional good VBF jets, ordered and padded
        self.select_jets_not_from_idx(
            "JetAdditionalGoodVBF",
            ak.concatenate([self.events.JetGoodClip.index, pair_idx], axis=1),
            order_by=self.jets_add_vbf_order,
            apply_max_btag_wp=False,
        )
        self.events["JetAdditionalGoodVBF"] = ak.pad_none(
            self.events["JetAdditionalGoodVBF"],
            self.max_num_jets_add_vbf,
            axis=1,
            clip=True,
        )

        padded = add_fields(
            ak.concatenate(
                [spanet_vbf_pair, self.events["JetAdditionalGoodVBF"]], axis=1
            ),
            "all",
        )
        self.events["JetGoodVBFMergedProvVBFPadded"] = ak.zip(
            {field: padded[field] for field in padded.fields}
            | {"provenance": padded.provenance_vbf},
            with_name="PtEtaPhiMLorentzVector",
        )
        # count only the non-None (non-padded) jets
        self.events["nJetGoodVBFMergedProvVBFPadded"] = ak.count(
            self.events.JetGoodVBFMergedProvVBFPadded.pt, axis=1
        )

    def vbf_pair_definition(self):
        """Definition of the VBF pair among the VBF candidates, used both for the
        pair fed to the models (SPANet and ggF/VBF discriminator inputs) and for
        the fallback VBF pair of the categories, so that the two always agree.

        With `spanet_vbf_candidates` = None (default) it follows the approach:
        "leading_pt_opposite_eta" in the second approach, "leading_mjj"
        otherwise. An explicit value overrides it (e.g. to apply a model trained
        with the other definition)."""
        definition = self.spanet_vbf_candidates
        if definition is None:
            definition = (
                "leading_pt_opposite_eta"
                if is_second_like(self.approach)
                else "leading_mjj"
            )
        if definition not in VBF_PAIR_DEFINITIONS:
            raise ValueError(
                f"Unknown spanet_vbf_candidates '{definition}'. "
                f"Choose one of {list(VBF_PAIR_DEFINITIONS)} or None (automatic)."
            )
        return definition

    def spanet_vbf_pair(self):
        """VBF pair fed to SPANet together with the additional VBF jets, with the
        definition of `vbf_pair_definition`."""
        return self.events[VBF_PAIR_DEFINITIONS[self.vbf_pair_definition()][0]]

    def define_vbf_kinematics(self, jet_colls, jet_idxs, centrality=True):
        """
        mjj, delta eta and centrality of the VBF pair sitting at `jet_idx` of
        each collection in `jet_colls`.

        `centrality` needs the Higgs candidates, so it is skipped when they are
        not reconstructed yet.
        """
        for jet_coll, jet_idx in zip(jet_colls, jet_idxs):
            
            jets=self.events[jet_coll]
            
            # the 2 leading jets in mjj are the ones right after the JetGood
            vbf_mjj = (jets[:, jet_idx] + jets[:, jet_idx + 1]).mass
            vbf_deta = abs(jets[:, jet_idx].eta - jets[:, jet_idx + 1].eta)

            self.events[f"mjj{jet_coll}"] = vbf_mjj
            self.events[f"deta{jet_coll}"] = vbf_deta

            if not centrality:
                continue

            # Define centrality
            for higgs_coll in ["HiggsLeading", "HiggsSubLeading"]:
                centrality_value = np.exp(
                    -4
                    / (jets[:, jet_idx].eta - jets[:, jet_idx + 1].eta) ** 2
                    * (
                        self.events[higgs_coll].eta
                        - (jets[:, jet_idx].eta + jets[:, jet_idx + 1].eta) / 2
                    )
                    ** 2
                )
                self.events[f"centrality{higgs_coll}{jet_coll}"] = ak.Array(centrality_value)

    def define_vbf_collections_after_pairing(self):
        """
        Inputs of the ggF/VBF discriminator built out of the Higgs pairing, as
        in the training.

        `JetGoodProvHiggsPadded` holds the jets of the Higgs pairing (SPANet,
        when available). `JetGoodVBFMergedProvVBFPadded` holds, as in the SPANet
        inputs, the pair of `vbf_pair_definition` among the jets left over by the
        Higgs pairing that pass `JetVBF` without its b-tag veto, followed by the
        additional ones, ordered according to `jets_add_vbf_order` and padded to
        `max_num_jets_add_vbf`, together with the mjj, deta and centrality of the
        pair.
        """
        jet_higgs = self.events.JetGoodFromHiggsOrdered

        # VBF pair out of the jets left over by the Higgs pairing that pass
        # JetVBF without its b-tag veto (as in the SPANet inputs), with the
        # definition of `vbf_pair_definition` (the only one used)
        self.select_jets_not_from_idx(
            "JetGoodVBFCandidatesNoBtagVeto",
            jet_higgs.index,
            order_by="pt",
            apply_max_btag_wp=False,
        )
        name, pair_function = VBF_PAIR_DEFINITIONS[self.vbf_pair_definition()]
        self.events[name] = pair_function(
            self.events, "JetGoodVBFCandidatesNoBtagVeto"
        )
        jet_vbf_pair = self.spanet_vbf_pair()

        # Higgs jets with the provenance of the Higgs
        padded_higgs = add_fields(
            ak.pad_none(jet_higgs, self.max_num_jets_good, clip=True), "all"
        )
        self.events["JetGoodProvHiggsPadded"] = ak.zip(
            {field: padded_higgs[field] for field in padded_higgs.fields}
            | {"provenance": padded_higgs.provenance_X},
            with_name="PtEtaPhiMLorentzVector",
        )

        # additional VBF jets: the ones not taken by the Higgs and VBF pairs
        jet_vbf_idx_not_none = jet_vbf_pair.index[
            ak.values_astype(~ak.is_none(jet_vbf_pair.pt, axis=1), "bool")
        ]
        self.select_jets_not_from_idx(
            "JetAdditionalGoodVBF",
            ak.concatenate([jet_higgs.index, jet_vbf_idx_not_none], axis=1),
            order_by=self.jets_add_vbf_order,
            apply_max_btag_wp=False,
        )
        self.events["JetAdditionalGoodVBF"] = ak.pad_none(
            self.events["JetAdditionalGoodVBF"],
            self.max_num_jets_add_vbf,
            axis=1,
            clip=True,
        )

        # the concatenation is done field by field, since concatenating
        # records with different fields gives a UnionArray
        jet_colls = [
            add_fields(jet_vbf_pair, "all"),
            add_fields(self.events["JetAdditionalGoodVBF"], "all"),
        ]
        padded = add_fields(
            ak.zip(
                {
                    field: ak.concatenate([coll[field] for coll in jet_colls], axis=1)
                    for field in jet_colls[0].fields
                    if field in jet_colls[1].fields
                },
                with_name="PtEtaPhiMLorentzVector",
            ),
            "all",
        )
        self.events["JetGoodVBFMergedProvVBFPadded"] = ak.zip(
            {field: padded[field] for field in padded.fields}
            | {
                "provenance": (
                    padded.provenance_vbf
                    if "provenance_vbf" in padded.fields
                    else padded.provenance
                )
            },
            with_name="PtEtaPhiMLorentzVector",
        )
        # count only the non-None (non-padded) jets
        self.events["nJetGoodVBFMergedProvVBFPadded"] = ak.count(
            self.events.JetGoodVBFMergedProvVBFPadded.pt, axis=1
        )

        # mjj, deta and centrality of the pair, with the Higgs candidates of the
        # pairing
        self.define_vbf_kinematics(["JetGoodVBFMergedProvVBFPadded"], [0])

    def define_vbf_jet_pair(self, jet_vbf_higgs_model):
        """
        VBF jet pair used by the VBF categories, ordered by energy (the caller
        stores it, ordered by pt, in `JetGoodVBFSelectedPair`). Only called
        when a pairing (SPANet or Run 2) is applied.

        The VBF candidates are the jets left over by the Higgs pairing. The
        inputs of the ggF/VBF discriminator are built out of them (the pair
        leading in mjj followed by the additional jets) before the model is
        run. The VBF pair is then, in order of preference:
        - the pair predicted by the ggF/VBF discriminator, when it predicts one
        - `jet_vbf_higgs_model`, the pair given by the Higgs pairing model, when
          it predicts the VBF jets as well
        - among the VBF candidates, the leading-pt jet and the leading-pt jet in
          the opposite eta hemisphere in the second approach, the pair leading
          in mjj otherwise (ordered by energy)
        """
        # NOTE: the VBF workflows already built `JetGoodVBFCandidates` out of the
        # jets leading in b-tag score; rebuild it here out of the jets the
        # pairing actually took, which is what the VBF pair has to avoid
        self.select_jets_not_from_idx(
            "JetGoodVBFCandidates",
            self.events.JetGoodFromHiggsOrdered.index,
            order_by="pt",
        )

        # the VBF discriminator inputs (Higgs jets, VBF candidates and their
        # kinematics) are built out of the Higgs pairing, as in the training
        self.define_vbf_collections_after_pairing()

        jet_vbf = self.eval_vbf_pairing()
        if jet_vbf is not None:
            return jet_vbf

        if jet_vbf_higgs_model is not None:
            return jet_vbf_higgs_model

        # same definition as the pair fed to the models (`vbf_pair_definition`):
        # leading-pt / opposite-eta pair in the second approach, leading mjj
        # otherwise
        return order_jet_pair_by_energy(
            VBF_PAIR_DEFINITIONS[self.vbf_pair_definition()][1](
                self.events, "JetGoodVBFCandidates"
            )
        )

    def get_btag_order_add_jet(self, jet_idx_from_pairings):
        """
        Decide how the additional jet has to be chosen among the jets left over
        by the pairing(s).

        If one of the 4 jets leading in b-tag score was not taken by the Higgs
        pairing (nor by the VBF pairing, when it is available), the additional
        jet is the remaining b-tagged one, so the leftover jets are ordered by
        b-tag score. If instead all the 4 leading in b-tag jets are taken, the
        additional jet is the leading in pt among the remaining ones.
        """
        # `JetGood` is ordered by b-tag score for the first 4 jets
        btag_lead_idx = self.events.JetGood[:, :4].index
        # a None index means that no jet was assigned, -1 never matches a jet
        jet_idx_from_pairings = ak.fill_none(jet_idx_from_pairings, -1)

        idx_lead, idx_used = ak.unzip(
            ak.cartesian([btag_lead_idx, jet_idx_from_pairings], axis=1, nested=True)
        )
        # for each of the 4 leading in b-tag jets, check if a pairing took it
        btag_lead_used = ak.any(idx_lead == idx_used, axis=-1)

        return ~ak.all(btag_lead_used, axis=-1)

    def process_extra_after_presel(self, variation):  # -> ak.Array:
        if not self.boosted:
            # Define the Delta WP
            self.events["JetGood"] = self.generate_btag_delta_workingpoints(
                self.events["JetGood"], 5
            )

            if self.max_order_FW > 0:
                for norm in self.FW_momenta_norms:
                    H_out, R_out = compute_fw_momenta(
                        self,
                        jet_collection="JetGood",
                        l_max=self.max_order_FW,
                        scheme=norm,
                    )
                    for i in range(self.max_order_FW):
                        self.events[f"FW_H{i}_{norm}"] = ak.Array(H_out[:, i])
                        self.events[f"FW_R{i}_{norm}"] = ak.Array(R_out[:, i])

            if (
                self._isMC
                and not self.spanet
                and not self.run2
                and "TTto" not in self.events.metadata["dataset"]
            ):
                matched_jet_higgs_idx_not_none = self.get_true_pairing_and_compare()

                jet_vbf = None

            # ===== RUNNING SPANET PAIRING ======
            elif self.spanet:
                # apply spanet model to get the pairing prediction for the b-jets from Higgs
                (
                    pairing_predictions,
                    jet_coll_pairing,
                    spanet_output,
                    self.events["best_pairing_probability"],
                    self.events["second_best_pairing_probability"],
                    self.events["worst_pairing_probability"],
                ) = self.eval_spanet()

                # get the probabilities difference between the best and second best jet assignment
                self.events["Delta_pairing_probabilities"] = (
                    self.events.best_pairing_probability
                    - self.events.second_best_pairing_probability
                )

                self.events["Delta_pairing_probabilities_best_worst"] = (
                    self.events.best_pairing_probability
                    - self.events.worst_pairing_probability
                )
                # apply arctanh transformation
                self.events["Arctanh_Delta_pairing_probabilities"] = np.arctanh(
                    self.events["Delta_pairing_probabilities"]
                )
                self.events["Arctanh_Delta_pairing_probabilities_best_worst"] = (
                    np.arctanh(self.events["Delta_pairing_probabilities_best_worst"])
                )
                arctanh_delta_prob_bin_edges = [
                    np.min(self.events.Arctanh_Delta_pairing_probabilities) - 1,
                    self.arctanh_delta_prob_bin_edge,
                    np.max(
                        [
                            np.max(self.events.Arctanh_Delta_pairing_probabilities) + 1,
                            self.arctanh_delta_prob_bin_edge + 1,
                        ]
                    ),
                ]
                self.events["Binned_Arctanh_Delta_pairing_probabilities"] = (
                    np.digitize(
                        ak.to_numpy(self.events.Arctanh_Delta_pairing_probabilities),
                        arctanh_delta_prob_bin_edges,
                    )
                    - 1
                )
                self.events["Padded_Arctanh_Delta_pairing_probabilities"] = np.where(
                    self.events.Arctanh_Delta_pairing_probabilities
                    > self.arctanh_delta_prob_pad_limit,
                    self.pad_value,
                    self.events.Arctanh_Delta_pairing_probabilities,
                )

                (
                    self.events["HiggsLeading"],
                    self.events["HiggsSubLeading"],
                    self.events["JetGoodFromHiggsOrdered"],
                    jet_vbf,
                ) = reconstruct_resonances_from_idx(
                    self.events[jet_coll_pairing], pairing_predictions
                )
            # ====== Calculating Run2 Algorithm ============
            elif self.run2:
                (
                    pairing_predictions,
                    self.events["delta_dhh"],
                    self.events["HiggsLeading"],
                    self.events["HiggsSubLeading"],
                    self.events["JetGoodFromHiggsOrdered"],
                ) = run2_matching_algorithm(
                    self.events["JetGoodHiggs"],
                    pt_in_hh_frame=is_second_like(self.approach),
                )

                jet_vbf = None

            # the DNN variables of the Higgs candidates are defined before the
            # VBF pairing, because the VBF discriminator model takes them as
            # inputs and it is evaluated only once for the pairing and the score
            if (self.spanet or self.run2) and self.dnn_variables:
                (
                    self.events["HiggsLeading"],
                    self.events["HiggsSubLeading"],
                    self.events["HH"],
                    self.events["sigma_over_higgs1_reco_mass"],
                    self.events["sigma_over_higgs2_reco_mass"],
                ) = self.define_higgs_dnn_variables(
                    self.events.HiggsLeading,
                    self.events.HiggsSubLeading,
                    self.events.JetGoodFromHiggsOrdered,
                    sb_variables=True,  # if self.SIG_BKG_DNN else False,
                )

            # ======= VBF PARAMETERS ============
            # the VBF pair is assigned only when a pairing is applied: when the
            # SPANet training inputs are created the VBF jets are the ones of
            # `VBF_TRAINING_JET_COLL` (see `get_vbf_jet_collection`)
            if self.vbf_analysis and applies_pairing(self.spanet, self.run2):
                # the selected VBF pair (VBF pairing model, Higgs pairing model
                # or definition of the approach) ordered by pt: the only VBF
                # pair used by the categories and saved in the output
                self.events[VBF_SELECTED_PAIR_COLL] = order_jet_pair_by_pt(
                    self.define_vbf_jet_pair(jet_vbf)
                )
                # mjj, deta and centrality of the VBF pair actually assigned,
                # which are saved and propagated forward
                self.define_vbf_kinematics([VBF_SELECTED_PAIR_COLL], [0])

            if (
                self._isMC
                and "TTto" not in self.events.metadata["dataset"]
                and (self.spanet or self.run2)
            ):
                # HERE add also the vbf idx
                matched_jet_higgs_idx_not_noneTrue = self.get_true_pairing_and_compare(
                    suffix="True",
                    pairing_predictions=pairing_predictions,
                )

            if self.spanet or self.run2:
                matched_jet_higgs_idx_not_none = (
                    self.events.JetGoodFromHiggsOrdered.index
                )
                # Define distance parameter for selection:
                self.events["Rhh"] = np.sqrt(
                    (self.events.HiggsLeading.mass - 125) ** 2
                    + (self.events.HiggsSubLeading.mass - 120) ** 2
                )
                # the jets taken by the Higgs pairing and, when the VBF analysis
                # is run, by the VBF pairing
                jet_idx_from_pairings = matched_jet_higgs_idx_not_none
                jet_vbf_idx_not_none = None
                if self.vbf_analysis:
                    jet_vbf_idx_not_none = self.events[VBF_SELECTED_PAIR_COLL].index
                    jet_idx_from_pairings = ak.concatenate(
                        [jet_idx_from_pairings, jet_vbf_idx_not_none], axis=1
                    )

                # if one of the 4 leading in btag jets was discarded by the pairings,
                # then the add jet should be ordered by btag because we want to
                # consider the leading in btag which the pairings discarded
                self.events["btag_order_add_jet"] = self.get_btag_order_add_jet(
                    jet_idx_from_pairings
                )

                if self.dnn_variables:
                    self.events["add_jet1pt"] = self.define_add_jet_dnn_variables(
                        self.events.HiggsLeading,
                        self.events.HiggsSubLeading,
                        matched_jet_higgs_idx_not_none,
                        sb_variables=True,  # if self.SIG_BKG_DNN else False,
                        jet_vbf_idx_per_event=jet_vbf_idx_not_none,
                    )
                    # Create collection with 5 jets, where the first 4 are the Higgs candidates and the 5th one is the remaining jet from the original collection fed into SPANet
                    add_jet1pt_list = ak.pad_none(
                        ak.singletons(self.events.add_jet1pt), 1, clip=True
                    )
                    self.events["JetGoodFromHiggsOrdered5Jets"] = ak.pad_none(
                        ak.concatenate(
                            [self.events.JetGoodFromHiggsOrdered, add_jet1pt_list],
                            axis=1,
                        ),
                        1,
                    )
                    self.events["JetGoodFromHiggsOrderedLeading"] = self.events[
                        "JetGoodFromHiggsOrdered"
                    ][:, :2]
                    self.events["JetGoodFromHiggsOrderedSubLeading"] = self.events[
                        "JetGoodFromHiggsOrdered"
                    ][:, 2:]
                    self.events["JetGoodFromHiggsOrderedLeading"] = ak.with_field(
                        self.events["JetGoodFromHiggsOrderedLeading"],
                        ak.ones_like(self.events["JetGoodFromHiggsOrderedLeading"].pt),
                        "reco_provenance",
                    )
                    self.events["JetGoodFromHiggsOrderedSubLeading"] = ak.with_field(
                        self.events["JetGoodFromHiggsOrderedSubLeading"],
                        2
                        * ak.ones_like(
                            self.events["JetGoodFromHiggsOrderedSubLeading"].pt
                        ),
                        "reco_provenance",
                    )
                    self.events["add_jet1pt"] = ak.with_field(
                        self.events["add_jet1pt"],
                        -1 * ak.ones_like(self.events["add_jet1pt"].pt),
                        "reco_provenance",
                    )

        # =========== BOOSTED ==============
        elif self.dnn_variables and self.boosted:
            self.events["FatJetGoodSelected"] = ak.pad_none(
                self.events["FatJetGoodSelected"], target=2, axis=1
            )
            (
                self.events["HiggsLeading"],
                self.events["HiggsSubLeading"],
                self.events["HH"],
                self.events["LeadingVBFJet"],
                self.events["SubLeadingVBFJet"],
            ) = self.define_boosted_dnn_variables(
                self.events["FatJetGoodSelected"][:, 0],
                self.events["FatJetGoodSelected"][:, 1],
                self.events.JetGoodVBFEnergyOrdered,
                vbf_variables=True,
            )
        # ======= VBF GGF DISCRIMINATOR ===========
        if (
            self.spanet
            and len(spanet_output["class_prob"]) > 0
            and self.vbf_discriminator == self.spanet
        ):
            if self.vbf_analysis:
                self.events["VBF_ggF_score"] = spanet_output["class_prob"][0][:, -1]
            else:
                raise ValueError("This case was not implemented")

        elif self.vbf_discriminator and self.vbf_discriminator != self.spanet:
            # the model may have already been run to get the VBF pairing
            vbf_discriminator_output = self.eval_vbf_discriminator()
            if self.vbf_analysis:
                self.events["VBF_ggF_score"] = vbf_discriminator_output["class_prob"][
                    0
                ][:, -1]
            else:
                raise ValueError("This case was not implemented")

        # ============== BKG MORPHING =============
        if self.bkg_morphing_dnn and not (
            self._isMC and "TTto" not in self.events.metadata["dataset"]
        ):
            (
                model_session_bkg_morphing_dnn,
                input_name_bkg_morphing_dnn,
                output_name_bkg_morphing_dnn,
            ) = get_model_session(self.bkg_morphing_dnn, "bkg_morphing_dnn")

            if self.spanet or self.boosted or self.run2:
                self.events["bkg_morphing_dnn_weight"] = ak.flatten(
                    get_dnn_prediction(
                        model_session_bkg_morphing_dnn,
                        input_name_bkg_morphing_dnn,
                        output_name_bkg_morphing_dnn,
                        self.events,
                        self.bkg_morphing_dnn_input_variables,
                        pad_value=self.pad_value,
                    )[0],
                    axis=None,
                )
            del (
                model_session_bkg_morphing_dnn,
                input_name_bkg_morphing_dnn,
                output_name_bkg_morphing_dnn,
            )

        if self.bkg_morphing_spread_dnn and not (
            self._isMC and "TTto" not in self.events.metadata["dataset"]
        ):
            (
                model_session_bkg_morphing_spread_dnn,
                input_name_bkg_morphing_spread_dnn,
                output_name_bkg_morphing_spread_dnn,
            ) = get_model_session(
                self.bkg_morphing_spread_dnn, "bkg_morphing_spread_dnn"
            )

            if not self.boosted:
                self.events["bkg_morphing_spread_dnn_weights"] = np.transpose(
                    get_dnn_prediction(
                        model_session_bkg_morphing_spread_dnn,
                        input_name_bkg_morphing_spread_dnn,
                        output_name_bkg_morphing_spread_dnn,
                        self.events,
                        self.bkg_morphing_dnn_input_variables,
                        pad_value=self.pad_value,
                    )
                )
            else:
                print(
                    "Warning: bkg_morphing_spread_dnn is not implemented for boosted category"
                )

            del (
                model_session_bkg_morphing_spread_dnn,
                input_name_bkg_morphing_spread_dnn,
                output_name_bkg_morphing_spread_dnn,
            )

        if self.sig_bkg_dnn:
            (
                model_session_SIG_BKG_DNN,
                input_name_SIG_BKG_DNN,
                output_name_SIG_BKG_DNN,
            ) = get_model_session(self.sig_bkg_dnn, "sig_bkg_dnn")

            onnx_output, out_type = get_onnx_prediction(
                model_session_SIG_BKG_DNN,
                input_name_SIG_BKG_DNN,
                output_name_SIG_BKG_DNN,
                self.events,
                self.sig_bkg_dnn_input_variables,
                pad_value=self.pad_value,
                pad_value_spanet=self.pad_value_spanet,
                max_num_jets_spanet=self.max_num_jets_spanet_class,
                spanet_global_mask=self.spanet_global_mask,
            )
            if out_type == "spanet":
                class_prob = onnx_output["class_prob"][0]
                if class_prob.shape[1] > 2:
                    print(
                        "Warning: multi-class DNN detected. Number of classes: ",
                        class_prob.shape[1],
                    )
                    onnx_output = class_prob
                else:
                    onnx_output = class_prob[:, 1]

            if isinstance(onnx_output, list):
                raise NotImplementedError(
                    "multi-output DNN is not supported for sig_bkg_dnn: "
                    f"get_onnx_prediction returned {len(onnx_output)} arrays"
                )
            # if array is 1 dim just take it
            if onnx_output.ndim == 1:
                self.events["sig_bkg_dnn_score"] = onnx_output
            elif onnx_output.shape[1] <= 2:
                # single-output or binary classifier: the signal probability is the
                # last column, which for 2 classes is the same convention as the
                # spanet branch above (`class_prob[:, 1]`)
                self.events["sig_bkg_dnn_score"] = onnx_output[:, -1]
            else:
                # multi-class classifier: save one column per class and build the
                # signal-vs-background discriminant out of the first two.
                # NOTE: this assumes classes 0 and 1 are the ones to discriminate;
                # adapt it if the model orders its classes differently.
                for i in range(onnx_output.shape[1]):
                    self.events[f"sig_bkg_dnn_score_{i}"] = onnx_output[:, i]
                self.events["sig_bkg_dnn_score"] = self.events[
                    "sig_bkg_dnn_score_0"
                ] / (
                    self.events["sig_bkg_dnn_score_0"]
                    + self.events["sig_bkg_dnn_score_1"]
                )

            del (
                model_session_SIG_BKG_DNN,
                input_name_SIG_BKG_DNN,
                output_name_SIG_BKG_DNN,
            )

        # Extract the single weight values for each event. Done at the end, since
        # some weights read fields defined above (e.g. `bkg_morphing_dnn_weight`)
        extract_single_weights = False
        if extract_single_weights:
            for name, weight in self.weights_manager._weightsObj.items():
                weight_vals = weight.compute(
                    self.events, self.nEvents_after_presel, "nominal"
                ).nominal
                logger.debug(f"Loading weight {name}")
                logger.debug(weight_vals)
                self.events = ak.with_field(
                    self.events,
                    weight_vals,
                    f"weight_single_{name}",
                )
                logger.debug(f"Saving weight component: weight_single_{name}")
