"""Workflow of the trigger synchronization (HH4b_trigger_synchronization.py)."""

import awkward as ak
import numpy as np
from pocket_coffea.lib.triggers import trigger_object_matching_mask

from configs.HH4b_common.config_files.configurator_tools import define_preselection
from configs.HH4b_common.custom_cut_functions_common import (
    get_trigger_filters,
    trigger_filter_matching,
)
from configs.HH4b_common.custom_cuts_common import hh4b_presel_second_approach
from configs.HH4b_common.trigger_sf import (
    get_trigger_sf_config,
    get_trigger_sf_variable,
    load_trigger_sf_correctionset,
    sf_trigger,
)
from configs.HH4b_synchronization.workflow import SyncHH4bProcessor

# `TrigObj.filterBits` of the jets (id 1) in NanoAOD v15 for the filters of
# HLT_PFHT250_QuadPFJet25_PNet2BTagMean0p55
TRIGGER_FILTER_BITS = {
    "QuadPFJet25": 34,  # hlt4PFCentralJetTightIDPt25
    "PNet2BTagMean0p55": 35,  # hltPFCentralJetPt25PNet2BTagMean0p55
}
# default maximum DeltaR of the trigger object matching (`trigger_matching_dr`)
TRIGGER_MATCHING_DR = 0.4


class TriggerSyncHH4bProcessor(SyncHH4bProcessor):
    """Synchronization workflow which also saves, without cutting on them, the
    trigger scale factor (total, per filter and the observables entering it), the
    trigger object matching and the decision of each analysis preselection."""

    def define_synchronization_variables(self):
        self.define_trigger_object_matching()
        super().define_synchronization_variables()
        self.define_preselection_flags()
        if self._isMC:
            self.define_trigger_sf_variables()
            self.define_single_weights()

    @property
    def matching_dr(self):
        """Maximum DeltaR of the trigger object matching (option
        `trigger_matching_dr`, set as attribute by the common workflow)."""
        return getattr(self, "trigger_matching_dr", TRIGGER_MATCHING_DR)

    def define_trigger_object_matching(self):
        """Per-jet matching to the jet trigger objects: any of them
        (`trig_matched`, what `trigger_object_matching` cuts on) and only the ones
        passing each filter of the trigger (`trig_matched_<filter>`). Event flag
        `pass_trigger_filter_matching`: per-filter matching of the trigger
        efficiency measurement (`trigger_filter_matching`, the cut of the
        synchronization approach with `trigger_matching_mode: "filters"`)."""
        self.events["pass_trigger_filter_matching"] = trigger_filter_matching(
            self.events,
            self.events.JetGood,
            get_trigger_filters(self.params, self._year),
            dr_max=self.matching_dr,
        )
        trigobj = self.events.TrigObj[self.events.TrigObj.id == 1]
        self.events["TrigObjJet"] = trigobj
        collections = {"trig_matched": trigobj}
        for name, bit in TRIGGER_FILTER_BITS.items():
            passes = (ak.values_astype(trigobj.filterBits, np.int64) >> bit) & 1 == 1
            collections[f"trig_matched_{name}"] = trigobj[passes]
        for coll in ("Jet", "JetGood"):
            for field, objs in collections.items():
                self.events[coll] = ak.with_field(
                    self.events[coll],
                    trigger_object_matching_mask(
                        self.events[coll], objs, self.matching_dr
                    ),
                    field,
                )

    def define_preselection_flags(self):
        """`pass_<cut>`: decision of each preselection of the approach, including
        the trigger object matching, and the breakdown of the main one."""
        cuts = define_preselection(
            dict(self.workflow_options) | {"trigger_object_matching": True}
        )
        # main preselection without the b-tag requirement
        nobtag = hh4b_presel_second_approach(self.preselection_pt_field, no_btag=True)
        for name, cut in [(c.name, c) for c in cuts] + [(f"{nobtag.name}_nobtag", nobtag)]:
            # the matching cut has a long name built from its options
            if name.startswith("trigger_object_matching"):
                name = "trigger_object_matching"
            mask = cut.get_mask(
                self.events,
                processor_params=self.params,
                year=self._year,
                sample=self._sample,
                isMC=self._isMC,
            )
            # some cuts return an option type, which would be saved as float
            self.events[f"pass_{name}"] = np.asarray(
                ak.to_numpy(ak.fill_none(mask, False)), dtype=bool
            )
        self.events["pass_lepton_veto"] = (self.events.nElectronGood == 0) & (
            self.events.nMuonGood == 0
        )

    def define_trigger_sf_variables(self):
        """Total trigger SF and, for each filter, the SF (`trgSF_<filter>`) and the
        observable it is evaluated at (`trgVar_<filter>`)."""
        cset = load_trigger_sf_correctionset(self.params, self._year)
        (
            self.events["trgSF_central"],
            self.events["trgSF_up"],
            self.events["trgSF_down"],
        ) = sf_trigger(self.params, self.events, self._year, correction_set=cset)
        for corr in get_trigger_sf_config(self.params, self._year)["corrections"]:
            label = corr["name"].removeprefix("sf_")
            x = get_trigger_sf_variable(self.events, corr["variable"])
            self.events[f"trgVar_{label}"] = x
            self.events[f"trgSF_{label}"] = cset[corr["name"]].evaluate("nominal", x)

    def define_single_weights(self):
        """Nominal value of each weight of the configuration (`weight_single_*`)."""
        for name, weight in self.weights_manager._weightsObj.items():
            self.events[f"weight_single_{name}"] = weight.compute(
                self.events, self.nEvents_after_presel, "nominal"
            ).nominal
