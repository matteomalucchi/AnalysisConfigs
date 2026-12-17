"""Workflow of the synchronization with Marina's tree
(HH4b_synchronization_marina.py)."""

import awkward as ak
import correctionlib
import numpy as np

from configs.HH4b_synchronization.workflow import SyncHH4bProcessor
from configs.HH4b_synchronization.workflow_trigger import TriggerSyncHH4bProcessor
from utils_configs.jet_algorithms import get_btag_algorithm

# working points of the fixed-WP b-tag scale factors
BTAG_SF_WPS = ["L", "M", "T", "XT", "XXT"]
# systematics of the BTV json saved for every working point
BTAG_SF_SYSTEMATICS = ["central", "up", "down"]
# validity of the fixed-WP SFs in the BTV json (|eta| outside: error)
BTAG_SF_MAX_ABS_ETA = 2.5


def btag_sf_field(wp, systematic):
    """Name of the per-jet b-tag SF field: `btagSF_<wp>` (central),
    `btagSF_<wp>_<up|down>`."""
    return f"btagSF_{wp}" if systematic == "central" else f"btagSF_{wp}_{systematic}"


BTAG_SF_COLUMNS = [
    btag_sf_field(wp, syst) for wp in BTAG_SF_WPS for syst in BTAG_SF_SYSTEMATICS
]


class MarinaSyncHH4bProcessor(TriggerSyncHH4bProcessor):
    """Synchronization workflow with the events of the synchronization approach
    preselection. On top of `SyncHH4bProcessor` it saves the trigger object
    matching, the trigger scale factor, the single weights and the fixed-WP
    b-tag scale factors of each jet, read directly from the BTV json (no MC
    b-tag efficiencies)."""

    def define_synchronization_variables(self):
        self.define_trigger_object_matching()
        if self._isMC:
            # on Jet, before JetSync, JetSyncNoPt and JetCuts are selected from it
            self.define_btag_sf_variables()
        SyncHH4bProcessor.define_synchronization_variables(self)
        if self._isMC:
            self.define_trigger_sf_variables()
            self.define_single_weights()

    def define_btag_sf_variables(self):
        """Per-jet fixed-WP b-tag SF of the BTV json
        (`jet_scale_factors.btagSF.<year>.file`) for every WP and systematic of
        `BTAG_SF_WPS`/`BTAG_SF_SYSTEMATICS` (fields `btagSF_<wp>[_<syst>]`),
        whatever the b-tag score of the jet: `<tagger>_comb` for the b and c jets
        (hadronFlavour 5, 4), `<tagger>_light` for the light ones, evaluated at
        the jet pt (the regressed pt where the regression is applied) and |eta|.
        -1 for the jets with |eta| >= 2.5, where the SFs are not defined. Outside
        the pt range of the json (20-1000 GeV) the value of the json is kept."""
        jets = self.events.Jet
        counts = ak.num(jets)
        flat = ak.flatten(jets)
        pt = ak.to_numpy(flat.pt).astype(np.float64)
        abseta = np.abs(ak.to_numpy(flat.eta)).astype(np.float64)
        flav = ak.to_numpy(flat.hadronFlavour).astype(np.int64)

        btag_algo = get_btag_algorithm(self.params, self._year)
        # BTV name of the tagger, e.g. "UParTAK4" from "UParTAK4_wp_values"
        tagger = self.params.btagging.btag_wp_values_map[btag_algo].removesuffix(
            "_wp_values"
        )
        cset = correctionlib.CorrectionSet.from_file(
            self.params.jet_scale_factors.btagSF[self._year].file
        )
        in_range = abseta < BTAG_SF_MAX_ABS_ETA
        heavy = flav >= 4
        # the json fails on the jets outside its range: evaluate them in range
        # (with a flavour accepted by the correction) and overwrite them
        abseta_eval = np.where(in_range, abseta, 0.0)
        flav_heavy = np.where(heavy, flav, 5)
        flav_light = np.zeros_like(flav)
        for wp in BTAG_SF_WPS:
            for syst in BTAG_SF_SYSTEMATICS:
                sf_heavy = cset[f"{tagger}_comb"].evaluate(
                    syst, wp, flav_heavy, abseta_eval, pt
                )
                sf_light = cset[f"{tagger}_light"].evaluate(
                    syst, wp, flav_light, abseta_eval, pt
                )
                sf = np.where(in_range, np.where(heavy, sf_heavy, sf_light), -1.0)
                self.events["Jet"] = ak.with_field(
                    self.events.Jet,
                    ak.unflatten(sf, counts),
                    btag_sf_field(wp, syst),
                )
