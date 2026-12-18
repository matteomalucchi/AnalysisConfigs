from . import custom_cut_functions_common as cuts_f
from pocket_coffea.lib.cut_definition import Cut
from pocket_coffea.lib.cut_functions import (
    get_HLTsel,
    get_L1sel,
    goldenJson,
    eventFlags,
    get_nPVgood,
)
from utils_configs.custom_cut_functions import get_custom_JetVetoMap_Mask

from .approaches import is_second_like
from .vbf_jet_collections import VBF_BOOSTED_PAIR_COLL

def hh4b_presel(pt_type):
    return Cut(
        name="hh4b_presel",
        params={
            "njet": 4,
            "pt_jet0": 80,
            "pt_jet1": 60,
            "pt_jet2": 45,
            "pt_jet3": 35,
            "mean_pnet_jet": 0.65,
            "tight_cuts": False,
            "pt_type": pt_type,
        },
        function=cuts_f.hh4b_presel_cuts,
    )

hh4b_boosted_presel = Cut(
    name="hh4b_boosted_presel",
    params={
        "nfatjet": 2,
    },
    function=cuts_f.hh4b_boosted_presel_cuts,
)

hh4b_boosted_2fatjets = Cut(
    name="hh4b_boosted_2fatjets",
    params={
        "nfatjet": 2,
    },
    function=cuts_f.hh4b_boosted_2fatjets,
)

hh4b_boosted_lepton_veto = Cut(
    name="hh4b_boosted_lepton_veto",
    params={
    },
    function=cuts_f.hh4b_boosted_lepton_veto,
)

def hh4b_presel_tight(pt_type):
    return Cut(
        name="hh4b_presel_tight",
        params={
            "njet": 4,
            "pt_jet0": 80,
            "pt_jet1": 60,
            "pt_jet2": 45,
            "pt_jet3": 35,
            "mean_pnet_jet": 0.65,
            "tight_cuts": True,
            "pt_type": pt_type,
        },
        function=cuts_f.hh4b_presel_cuts,
    )

def hh4b_presel_nobtag(pt_type):
    return Cut(
        name="hh4b_presel_nobtag",
        params={
            "njet": 4,
            "pt_jet0": 80,
            "pt_jet1": 60,
            "pt_jet2": 45,
            "pt_jet3": 35,
            "mean_pnet_jet": -999,
            "tight_cuts": False,
            "pt_type": pt_type,
        },
        function=cuts_f.hh4b_presel_cuts,
    )

def hh4b_presel_parking(pt_type):
    return Cut(
        name="hh4b_presel_parking",
        params={
            "njet": 4,
            "pt_jet0": 35,
            "pt_jet1": 35,
            "pt_jet2": 35,
            "pt_jet3": 30,
            "mean_pnet_jet": 0.55,
            "tight_cuts": False,
            "pt_type": pt_type,
        },
        function=cuts_f.hh4b_presel_cuts,
    )


# Resolved preselection chosen per chunk from its year and primary dataset
# (see `get_hh4b_presel_era`), so that several years can run in one go.
# The |eta| < 2.5 requirement on the jets is in the object preselection.
def hh4b_presel_era_dependent(pt_type, tight_cuts):
    return Cut(
        name="hh4b_presel_era_dependent",
        params={
            "njet": 4,
            "tight_cuts": tight_cuts,
            "pt_type": pt_type,
            "presel_by_era": {
                "A": {
                    "pt_jets": [80, 60, 45, 35],
                    "btag_type": "mean_btag",
                    "btag_tagger": "btagPNetB",
                    "mean_btag_jet": 0.65,
                },
                "B": {
                    "pt_jets": [35, 35, 35, 30],
                    "btag_type": "mean_btag",
                    "btag_tagger": "btagPNetB",
                    "mean_btag_jet": 0.55,
                },
                "C": {
                    "pt_jets": [30, 30, 30, 30],
                    "btag_type": "nbtag_wp",
                    "btag_tagger": "btagUParTAK4B",
                    "btag_wp": "M",
                    "nbtag": 2,
                },
            },
        },
        function=cuts_f.hh4b_presel_era_dependent_cuts,
    )


# Resolved preselection of the second approach, chosen per chunk from its year.
# Jets: JetGood (|eta| < 2.5, tight ID, pt > 30 GeV, 25 GeV in 2023).
# The two_leading_btag requirement mirrors the HLT b-tag cut of 2022-2023
# (mean of the 2 highest PNet scores); set `op: sum` to cut on the sum instead.
def hh4b_presel_second_approach(pt_type, no_btag=False):
    medium_btag = {"nbtag": 2, "btag_wp": "M", "btag_min_pt": 30}
    return Cut(
        name="hh4b_presel_second_approach",
        params={
            "njet": 4,
            "pt_type": pt_type,
            "no_btag": no_btag,
            "presel_by_year": {
                "2022": {
                    "pt_jets": [70, 50, 40, 35],
                    "two_leading_btag": {"op": "mean", "threshold": 0.65},
                    **medium_btag,
                },
                "2023": {
                    "pt_jets": [30, 30, 30, 30],
                    "two_leading_btag": {"op": "mean", "threshold": 0.55},
                    **medium_btag,
                },
                # no cut on the 2 leading b-tag scores: online PNet, offline UParT
                "2024": {"pt_jets": [30, 30, 30, 30], **medium_btag},
                "2025": {"pt_jets": [30, 30, 30, 30], **medium_btag},
            },
        },
        function=cuts_f.hh4b_presel_second_approach_cuts,
    )


# Resolved preselection of the synchronization approach (`approach:
# "synchronization"`), chosen per chunk from its year. 2022-2023: the second
# approach one. 2024-2025 (Sync-2024 agreement), on the JetGood jets (|eta| < 2.5,
# tight ID, pt > 25 GeV, outside the jet veto map regions with
# `jet_veto_map_mode: "jet"`):
#   - no leptons, >= 4 jets with pt > 30 GeV
#   - trigger object matching within dR < `dr_max`, `matching_mode`:
#       - "filters": per-filter matching of the trigger efficiency measurement
#         (`trigger_filter_matching`, params/trigger_object_filters.yaml) on all
#         the JetGood jets
#       - "leading_jets": the 4 leading-pt jets matched to a jet trigger object
#         with the `filter_bits` TrigObj bits (list of bit numbers, None: no bits)
#   - >= 2 jets with pt > 25 GeV passing the medium WP of UParT
#   - HT > 250 GeV, from the jets with pt > 25 GeV
# `lepton_veto=False` drops the lepton veto (all the years), `ht_cut=False` the HT
# cut and `trigger_matching=False` the trigger object matching (2024-2025).
def hh4b_presel_synchronization(
    pt_type,
    no_btag=False,
    filter_bits=None,
    dr_max=0.4,
    matching_mode="filters",
    lepton_veto=True,
    ht_cut=True,
    trigger_matching=True,
):
    if matching_mode not in ("filters", "leading_jets"):
        raise ValueError(f"Unknown trigger matching mode `{matching_mode}`")
    second = hh4b_presel_second_approach(pt_type, no_btag=no_btag).params
    sync_2024 = {
        "pt_jets": [30, 30, 30, 30],
        "nbtag": 2,
        "btag_wp": "M",
        "btag_min_pt": 25,
        "ht": {"min": 250, "jet_min_pt": 25},
        "trigger_matching": {
            "mode": matching_mode,
            "n_jets": 4,
            "dr_max": dr_max,
            "trigobj_id": 1,
            "filter_bits": list(filter_bits) if filter_bits is not None else None,
        },
    }
    if not ht_cut:
        del sync_2024["ht"]
    if not trigger_matching:
        del sync_2024["trigger_matching"]
    return Cut(
        name="hh4b_presel_synchronization"
        + ("" if lepton_veto else "_nolepveto")
        + ("" if ht_cut else "_noht")
        + ("" if trigger_matching else "_notrigmatch"),
        params={
            **second,
            "lepton_veto": lepton_veto,
            "presel_by_year": {
                "2022": second["presel_by_year"]["2022"],
                "2023": second["presel_by_year"]["2023"],
                "2024": sync_2024,
                "2025": sync_2024,
            },
        },
        function=cuts_f.hh4b_presel_second_approach_cuts,
    )


# Second approach regions in the (M_H1, M_H2) plane: the SR is the union of the
# HH, ZZ, ZH and HZ regions, the CR is the rest of the square
SECOND_APPROACH_MASS_PLANE = {
    "sr_max": {"HH": 30, "ZZ": 2.6, "ZH": 1.9, "HZ": 1.9},
    "cr_m1": [52, 180],
    "cr_m2": [50, 173],
}


def hh4b_mass_plane_region(region):
    return Cut(
        name=f"hh4b_mass_plane_{region}_region",
        params={"region": region, **SECOND_APPROACH_MASS_PLANE},
        function=cuts_f.hh4b_mass_plane_cuts,
    )


def hh4b_btag_category(category, years=None):
    return Cut(
        name=f"hh4b_btag_{category}"
        + (f"_{'_'.join(years)}" if years else ""),
        params={"category": category, "years": years},
        function=cuts_f.hh4b_btag_category_cuts,
    )


hh4b_2b_region = Cut(
    name="hh4b_2b_region",
    params={
        "third_pnet_jet": 0.2605,
        "fourth_pnet_jet": 0.2605,
    },
    function=cuts_f.hh4b_2b_cuts,
)
hh4b_4b_region = Cut(
    name="hh4b_4b_region",
    params={
        "third_pnet_jet": 0.2605,
        "fourth_pnet_jet": 0.2605,
    },
    function=cuts_f.hh4b_4b_cuts,
)

hh4b_signal_region = Cut(
    name="hh4b_signal_region",
    params={
        "radius_min": 0,
        "radius_max": 30,
        "higgs_lead_center": 125,
        "higgs_sublead_center": 120,
    },
    function=cuts_f.hh4b_Rhh_cuts,
)

hh4b_control_region = Cut(
    name="hh4b_control_region",
    params={
        "radius_min": 30,
        "radius_max": 55,
        "higgs_lead_center": 125,
        "higgs_sublead_center": 120,
    },
    function=cuts_f.hh4b_Rhh_cuts,
)
hh4b_control_region_wide = Cut(
    name="hh4b_control_region",
    params={
        "Run2": False,
        "radius_min": 30,
        "radius_max": 80,
        "higgs_lead_center": 125,
        "higgs_sublead_center": 120,
    },
    function=cuts_f.hh4b_Rhh_cuts,
)

hh4b_boosted_signal_region_other_group = Cut(
    name="hh4b_boosted_signal_region",
    params={
        # "pnet_cut": 0.65,
        "bbtagTXbb": 0.30,
        # "mass_min": 100,
        # "mass_max": 150,
    },
    function=cuts_f.hh4b_boosted_SR_cuts,
)

hh4b_boosted_signal_region = Cut(
    name="hh4b_boosted_signal_region",
    params={
        # "pnet_cut": 0.65,
        "pnet_cut": 0.60,
        "mass_min": 100,
        "mass_max": 150,
    },
    function=cuts_f.hh4b_boosted_SR_cuts,
)

hh4b_boosted_ttbar_control_region = Cut(
    name="hh4b_boosted_ttbar_control_region",
    params={
        "mass_min": 150,
        "mass_max": 200,
    },
    function=cuts_f.hh4b_boosted_ttbar_CR_cuts,
)
hh4b_control_region_wide_run2 = Cut(
    name="hh4b_control_region",
    params={
        "Run2": True,
        "radius_min": 30,
        "radius_max": 80,
        "higgs_lead_center": 125,
        "higgs_sublead_center": 120,
    },
    function=cuts_f.hh4b_Rhh_cuts,
)

hh4b_boosted_qcd_control_region_tot = Cut(
    name="hh4b_boosted_qcd_control_region_tot",
    params={
        "pnet_cut": 0.0,
        "mass_min": 100,
        "mass_max": 150,
        "mass_max_sublead": 200,
    },
    function=cuts_f.hh4b_boosted_qcd_CR_cuts,
)

hh4b_boosted_qcd_control_region_A = Cut(
    name="hh4b_boosted_qcd_control_region_A",
    params={
        "pnet_cut_min": 0.00,
        # "pnet_cut_max": 0.65,
        "pnet_cut_max": 0.60,
        "mass_min_lead": 40,
        "mass_max_lead": 100,
        "mass_min_sublead": 40,
        "mass_max_sublead": 200,
    },
    function=cuts_f.hh4b_boosted_qcd_CR_cuts_X,
)

hh4b_boosted_qcd_control_region_B = Cut(
    name="hh4b_boosted_qcd_control_region_B",
    params={
        # "pnet_cut_min": 0.65,
        "pnet_cut_min": 0.60,
        "pnet_cut_max": 1.0,
        "mass_min_lead": 40,
        "mass_max_lead": 100,
        "mass_min_sublead": 40,
        "mass_max_sublead": 200,
    },
    function=cuts_f.hh4b_boosted_qcd_CR_cuts_X,
)

hh4b_boosted_qcd_control_region_C = Cut(
    name="hh4b_boosted_qcd_control_region_C",
    params={
        "pnet_cut_min": 0.00,
        # "pnet_cut_max": 0.65,
        "pnet_cut_max": 0.60,
        "mass_min_lead": 100,
        "mass_max_lead": 150,
        "mass_min_sublead": 40,
        "mass_max_sublead": 200,
    },
    function=cuts_f.hh4b_boosted_qcd_CR_cuts_X,
)


hh4b_VR1_signal_region = Cut(
    name="hh4b_VR1_signal_region",
    params={
        "radius_min": 0,
        "radius_max": 30,
        "higgs_lead_center": 185,
        "higgs_sublead_center": 180,
    },
    function=cuts_f.hh4b_Rhh_cuts,
)

hh4b_VR1_control_region = Cut(
    name="hh4b_VR1_control_region",
    params={
        "radius_min": 30,
        "radius_max": 55,
        "higgs_lead_center": 185,
        "higgs_sublead_center": 180,
    },
    function=cuts_f.hh4b_Rhh_cuts,
)

blinded = Cut(
    name="blinded",
    params={
        "score": 0.9,
        "score_variable": "sig_bkg_dnn_score",
    },
    function=cuts_f.blinding_cuts,
)

# Jet veto map on the standard JEC pt (`pt_default`)
hh4b_JetVetoMap = Cut(
    name="hh4b_JetVetoMap",
    params={
        "jet_type": "Jet",
        "pt_type": "pt_default",
    },
    function=get_custom_JetVetoMap_Mask,
)

# Jet veto map on the pt of the Jet collection, i.e. the regressed pt where the pt
# regression is applied (`jet_veto_map_regressed_pt`)
hh4b_JetVetoMap_regressed = Cut(
    name="hh4b_JetVetoMap_regressed",
    params={
        "jet_type": "Jet",
        "pt_type": "pt",
    },
    function=get_custom_JetVetoMap_Mask,
)

# The VBF cuts take the VBF jet collection (`jet_vbf_coll`), chosen with
# `get_vbf_jet_collection` (see configs/HH4b_common/vbf_jet_collections.py):
# `JetGoodVBFMergedProvVBFPadded` when creating the SPANet training inputs,
# `JetGoodVBFSelectedPair` when a pairing is applied, `JetGoodVBFEnergyOrdered`
# in the boosted analysis. Only the first two jets of the collection (the VBF
# pair) are used.


def hh4b_vbf_best_candidates_6_jets_region(jet_vbf_coll):
    return Cut(
        name="hh4b_vbf_best_candidates_6_jets_region",
        params={
            "min_mjj": 400,
            "min_deta": 3.5,
            "jet_vbf_coll": jet_vbf_coll,
        },
        function=cuts_f.hh4b_vbf_eta_mjj_cuts,
    )


def hh4b_vbf_best_candidates_6_jets_nokincut_region(jet_vbf_coll):
    return Cut(
        name="hh4b_vbf_best_candidates_6_jets_nokincut_region",
        params={
            "min_mjj": 0,
            "min_deta": 0,
            "jet_vbf_coll": jet_vbf_coll,
        },
        function=cuts_f.hh4b_vbf_eta_mjj_cuts,
    )
def hh4b_sig_bkg_score_cut(thresh):
    return Cut(
    name="hh4b_sig_bkg_score_cut",
    params={
        "discriminator": "sig_bkg_dnn_score",
        "pass": True,
        "threshold": thresh,
    },
    function=cuts_f.sig_bkg_score_cut,
)

def hh4b_vbf_pass_discriminator_region(thresh):
    return Cut(
    name="hh4b_vbf_pass_discriminator_region",
    params={
        "discriminator": "VBF_ggF_score",
        "pass": True,
        "threshold": thresh,
    },
    function=cuts_f.hh4b_vbf_discriminator_cuts,
)

def hh4b_vbf_fail_discriminator_region(thresh):
    return Cut(
        name="hh4b_vbf_fail_discriminator_region",
        params={
            "discriminator": "VBF_ggF_score",
            "pass": False,
            "threshold": thresh,
        },
        function=cuts_f.hh4b_vbf_discriminator_cuts,
    )

def hh4b_vbf_selection_region(jet_vbf_coll, thresh=None, pass_vbf=True, kin_cuts=True):
    """Full VBF selection (>= 2 VBF jets, mjj > 400 GeV and deta > 3.5 if
    `kin_cuts`, and VBF_ggF_score >= `thresh` if `thresh` is not None).
    With `pass_vbf=False` the events failing any of these cuts (ggF events)."""
    return Cut(
        name=f"hh4b_vbf_selection{'' if kin_cuts else '_nokincut'}"
        f"_{'pass' if pass_vbf else 'fail'}_region",
        params={
            # mjj and deta are >= 0: -1 means no cut
            "min_mjj": 400 if kin_cuts else -1,
            "min_deta": 3.5 if kin_cuts else -1,
            "jet_vbf_coll": jet_vbf_coll,
            "discriminator": "VBF_ggF_score",
            "threshold": thresh,
            "pass": pass_vbf,
        },
        function=cuts_f.hh4b_vbf_selection_cuts,
    )

def hh4b_vbf_2_jets(jet_vbf_coll):
    return Cut(
        name="hh4b_vbf_2_jets",
        params={
            "jet_vbf_coll": jet_vbf_coll,
        },
        function=cuts_f.hh4b_vbf_2_jets,
    )

hh4b_boosted_vbf_region = Cut(
    name="hh4b_boosted_vbf_region",
    params={
        "min_mjj": 300,
        "min_deta": 3.5,
        "jet_vbf_coll": VBF_BOOSTED_PAIR_COLL,
    },
    function=cuts_f.hh4b_vbf_eta_mjj_cuts,
)

# some of the private sample don't ensure the correct decay, only the final state, so we need to apply a presel cut to select the correct decay
XX4b_presel = Cut(
    name="xx4b_presel",
    params={},
    function=cuts_f.xx4b_cuts,
)


def skimming_cut_list(configs):
    skimlist = [
        eventFlags,
        goldenJson,
        get_nPVgood(1),
    ]
    if not configs["mixeddata"] and not configs["approach"] == "boosted":
        skimlist.append(get_HLTsel())
    # no L1 seed requirement in the second (and synchronization) approach (HLT only)
    if (
        not configs["noL1"]
        and not configs["mixeddata"]
        and not configs["boosted"]
        and not is_second_like(configs["approach"])
    ):
        skimlist.append(get_L1sel())
    return skimlist
