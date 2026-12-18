import awkward as ak
import numpy as np
import copy

from utils_configs.basic_functions import add_fields
from utils_configs.jet_algorithms import get_btag_working_points


def mask_num_jets(events, params, **kwargs):
    jet_collection = "JetGood"
    mask = events[f"n{jet_collection}"] >= params["njet"]
    return ak.where(ak.is_none(mask), False, mask)


def two_fat_jets(events, params, **kwargs):
    jet_collection = "FatJetGood"
    mask = events[f"n{jet_collection}"] >= params["nfatjet"]
    return ak.where(ak.is_none(mask), False, mask)


def lepton_veto(events, params, **kwargs):
    no_electron = events.nElectronGood == 0
    no_muon = events.nMuonGood == 0

    mask = no_electron & no_muon

    # Pad None values with False
    return ak.where(ak.is_none(mask), False, mask)


def hh4b_presel_cuts(events, params, **kwargs):
    at_least_four_jets = mask_num_jets(events, params, **kwargs)
    pt_type = params["pt_type"]
    lepton_veto_mask = lepton_veto(events, params, **kwargs)

    mask_4jet_nolep = at_least_four_jets & lepton_veto_mask
    # convert false to None
    mask_4jet_nolep_none = ak.mask(mask_4jet_nolep, mask_4jet_nolep)

    jets_btag_order = (
        copy.copy(events[mask_4jet_nolep_none].JetGood)
        if not params["tight_cuts"]
        else copy.copy(events[mask_4jet_nolep_none].JetGoodHiggs)
    )

    jets_pt_order = jets_btag_order[
        ak.argsort(jets_btag_order[pt_type], axis=1, ascending=False)
    ]

    mask_pt_none = (
        (jets_pt_order[pt_type][:, 0] > params["pt_jet0"])
        & (jets_pt_order[pt_type][:, 1] > params["pt_jet1"])
        & (jets_pt_order[pt_type][:, 2] > params["pt_jet2"])
        & (jets_pt_order[pt_type][:, 3] > params["pt_jet3"])
    )
    # convert none to false
    mask_pt = ak.where(ak.is_none(mask_pt_none), False, mask_pt_none)

    mask_btag = (
        jets_btag_order.btagB[:, 0] + jets_btag_order.btagB[:, 1]
    ) / 2 > params["mean_pnet_jet"]

    mask_btag = ak.where(ak.is_none(mask_btag), False, mask_btag)

    mask = mask_pt & mask_btag

    # Pad None values with False
    return ak.where(ak.is_none(mask), False, mask)


def get_hh4b_presel_era(year, sample, isMC):
    """Return the name of the resolved preselection to apply to a chunk.

    The preselection depends on the data-taking period and, for the 2023
    preBPix data, on the primary dataset (JetMET or ParkingHH):

    |      | 2022 | 2023 preBPix JetMET | 2023 preBPix ParkingHH | 2023 postBPix | 2024, 2025 |
    | ---- | ---- | ------------------- | ---------------------- | ------------- | ---------- |
    | MC   | A    | /                   | B                      | B             | C          |
    | DATA | A    | A                   | B                      | B             | C          |

    The primary dataset is read from the sample name: data samples whose name
    contains "ParkingHH" are ParkingHH, all the other data samples are JetMET.
    """
    if year in ["2022_preEE", "2022_postEE"]:
        return "A"
    if year == "2023_preBPix":
        if not isMC and "ParkingHH" not in sample:
            return "A"
        return "B"
    if year == "2023_postBPix":
        return "B"
    if year in ["2024", "2025"]:
        return "C"
    raise ValueError(f"No resolved preselection is defined for year {year}.")


def hh4b_presel_era_dependent_cuts(
    events, params, year, sample, isMC, processor_params, **kwargs
):
    """Resolved preselection chosen per chunk from its year and primary dataset.

    `params["presel_by_era"]` holds the cuts of each preselection (see
    `get_hh4b_presel_era`). Each one requires >= 4 jets, no leptons, a
    minimum pt on the 4 leading jets and one of the two b-tag requirements:
      - "mean_btag": the mean score of the 2 highest-score jets is above
        `mean_btag_jet`
      - "nbtag_wp": at least `nbtag` jets pass the `btag_wp` working point
    computed with the b-tag discriminant `btag_tagger`.
    """
    presel = params["presel_by_era"][get_hh4b_presel_era(year, sample, isMC)]
    pt_type = params["pt_type"]
    tagger = presel["btag_tagger"]

    at_least_four_jets = mask_num_jets(events, params, **kwargs)
    lepton_veto_mask = lepton_veto(events, params, **kwargs)

    mask_4jet_nolep = at_least_four_jets & lepton_veto_mask
    # convert false to None
    mask_4jet_nolep_none = ak.mask(mask_4jet_nolep, mask_4jet_nolep)

    jets = (
        copy.copy(events[mask_4jet_nolep_none].JetGood)
        if not params["tight_cuts"]
        else copy.copy(events[mask_4jet_nolep_none].JetGoodHiggs)
    )
    if tagger not in jets.fields:
        raise ValueError(
            f"The b-tag discriminant '{tagger}' of the preselection for year "
            f"{year} is not available in the jets. Available fields: {jets.fields}."
        )

    jets_pt_order = jets[ak.argsort(jets[pt_type], axis=1, ascending=False)]

    mask_pt_none = ak.ones_like(mask_4jet_nolep_none)
    for i, pt_cut in enumerate(presel["pt_jets"]):
        mask_pt_none = mask_pt_none & (jets_pt_order[pt_type][:, i] > pt_cut)
    # convert none to false
    mask_pt = ak.where(ak.is_none(mask_pt_none), False, mask_pt_none)

    if presel["btag_type"] == "mean_btag":
        btag_scores = ak.sort(jets[tagger], axis=1, ascending=False)
        mask_btag = (btag_scores[:, 0] + btag_scores[:, 1]) / 2 > presel[
            "mean_btag_jet"
        ]
    elif presel["btag_type"] == "nbtag_wp":
        threshold = get_btag_working_points(processor_params, year, tagger)[
            presel["btag_wp"]
        ]
        mask_btag = ak.sum(jets[tagger] > threshold, axis=1) >= presel["nbtag"]
    else:
        raise ValueError(f"Unknown preselection b-tag type {presel['btag_type']}.")

    mask_btag = ak.where(ak.is_none(mask_btag), False, mask_btag)

    mask = mask_pt & mask_btag

    # Pad None values with False
    return ak.where(ak.is_none(mask), False, mask)


def any_within_dr(objects, others, dr_max):
    """Per-object mask: True if at least one object of `others` is within
    dR < `dr_max` of the object of `objects` (same event)."""
    pairs = ak.cartesian({"a": objects, "b": others}, axis=1, nested=True)
    deta = pairs["a"].eta - pairs["b"].eta
    dphi = (pairs["a"].phi - pairs["b"].phi + np.pi) % (2 * np.pi) - np.pi
    dr2 = deta**2 + dphi**2
    return ak.fill_none(ak.any(dr2 < dr_max**2, axis=2), False)


def matched_trigger_objects(
    jets, trigobjs, dr_max=0.4, trigobj_id=1, filter_bits=None
):
    """Per-jet mask: True if a trigger object with `id == trigobj_id` (1: jet)
    and, if `filter_bits` (list of bit numbers) is given, all these bits set in
    `filterBits`, is within dR < `dr_max` of the jet."""
    trigobjs = trigobjs[trigobjs.id == trigobj_id]
    if filter_bits:
        bits = 0
        for bit in filter_bits:
            bits |= 1 << int(bit)
        trigobjs = trigobjs[(trigobjs.filterBits & bits) == bits]
    return any_within_dr(jets, trigobjs, dr_max)


# event-level trigger object types: >= 1 object passing the filter, no matching
EVENT_LEVEL_TRIGGER_OBJECTS = ("HT", "MHT", "MET")


def get_trigger_filters(processor_params, year):
    """{HLT path of `year` without `HLT_`: [(type, bit, n_objects)]}, from the filters
    `type:bit:n_objects:threshold:name` of the `trigger_object_filters` parameters
    (params/trigger_object_filters.yaml) of the NanoAOD version of the year."""
    nano_version = processor_params.default_nano_version[year]
    filters = processor_params.get("trigger_object_filters", {}).get(nano_version)
    if filters is None:
        raise ValueError(
            f"No trigger_object_filters for {nano_version} ({year}): merge "
            "configs/HH4b_common/params/trigger_object_filters.yaml in the parameters."
        )
    out = {}
    paths = {t for trgs in processor_params.HLT_triggers[year].values() for t in trgs}
    for path in sorted(paths):
        if f"HLT_{path}" not in filters:
            raise ValueError(f"No filters of HLT_{path} for {nano_version} ({year}).")
        out[path] = []
        for f in filters[f"HLT_{path}"]:
            obj_type, bit, n_objects, _, _ = str(f).split(":", 4)
            out[path].append((obj_type, int(bit), int(n_objects)))
    return out


def trigger_filter_matching(events, jets, filters_by_path, dr_max=0.4):
    """Per-filter trigger object matching of the trigger efficiency measurement: a
    path of `filters_by_path` (`get_trigger_filters`) is matched if it fired and, for
    each filter, >= `n_objects` trigger objects of its type with its bit set in
    `filterBits` have a jet of `jets` within dR < `dr_max` (HT/MHT/MET: >= 1 trigger
    object with the bit set). Returns a numpy bool array: any path matched."""
    from pocket_coffea.lib.triggers import TRIGGER_OBJECT_IDS

    trigobjs = events.TrigObj
    bits = ak.values_astype(trigobjs.filterBits, np.int64)
    out = np.zeros(len(events), dtype=bool)
    for path, filters in filters_by_path.items():
        if path not in events.HLT.fields:
            continue
        matched = events.HLT[path]
        for obj_type, bit, n_objects in filters:
            is_type = trigobjs.id == TRIGGER_OBJECT_IDS[obj_type]
            passing = trigobjs[((bits >> bit) & 1 == 1) & is_type]
            if obj_type in EVENT_LEVEL_TRIGGER_OBJECTS:
                n_found, n_objects = ak.num(passing, axis=1), 1
            else:
                n_found = ak.sum(any_within_dr(passing, jets, dr_max), axis=1)
            matched = matched & (n_found >= n_objects)
        out |= ak.to_numpy(ak.fill_none(matched, False))
    return out


def hh4b_presel_second_approach_cuts(
    events, params, year, processor_params, **kwargs
):
    """Resolved preselection of the second approach, chosen from the year.

    `params["presel_by_year"]` holds the cuts of each year ("2022", "2023",
    "2024", "2025"). Each one requires, on the `JetGood` jets (|eta| < 2.5,
    tight ID, see the object preselection):
      - no leptons (unless `params["lepton_veto"]` is False) and >= 4 jets with
        pt above `pt_jets` (pt ordered)
      - >= `nbtag` jets with pt > `btag_min_pt` passing the `btag_wp` working point
        of the year's b-tag algorithm (generic `btagB` field: PNet in 2022-2023,
        UParT in 2024-2025)
      - if `two_leading_btag` is given, the mean (`op: mean`) or the sum
        (`op: sum`) of the scores of the 2 jets leading in b-tag score above
        `threshold`
      - if `ht` is given, HT (sum of the pt of the jets with pt > `jet_min_pt`)
        above `min`
      - if `trigger_matching` is given, the trigger object matching within
        dR < `dr_max`: with `mode: "filters"` the per-filter matching of all the
        JetGood jets (`trigger_filter_matching`), otherwise each of the `n_jets`
        leading-pt jets matched to a trigger object (`matched_trigger_objects`)
    With `params["no_btag"]` the b-tag requirements are dropped.
    """
    presel = params["presel_by_year"][year.split("_")[0]]
    pt_type = params["pt_type"]

    mask_4jet_nolep = mask_num_jets(events, params, **kwargs)
    if params.get("lepton_veto", True):
        mask_4jet_nolep = mask_4jet_nolep & lepton_veto(events, params, **kwargs)
    # convert false to None
    mask_4jet_nolep_none = ak.mask(mask_4jet_nolep, mask_4jet_nolep)

    jets = copy.copy(events[mask_4jet_nolep_none].JetGood)
    jets_pt_order = jets[ak.argsort(jets[pt_type], axis=1, ascending=False)]

    mask = ak.ones_like(mask_4jet_nolep_none)
    for i, pt_cut in enumerate(presel["pt_jets"]):
        mask = mask & (jets_pt_order[pt_type][:, i] > pt_cut)

    ht_cut = presel.get("ht")
    if ht_cut:
        ht = ak.sum(
            jets[pt_type][jets[pt_type] > ht_cut["jet_min_pt"]], axis=1
        )
        mask = mask & (ht > ht_cut["min"])

    trigger_matching = presel.get("trigger_matching")
    if trigger_matching and trigger_matching.get("mode") == "filters":
        # all the JetGood jets (the b-tag filter ones are not always the leading ones)
        mask = mask & trigger_filter_matching(
            events,
            events.JetGood,
            get_trigger_filters(processor_params, year),
            dr_max=trigger_matching["dr_max"],
        )
    elif trigger_matching:
        leading = jets_pt_order[:, : trigger_matching["n_jets"]]
        matched = matched_trigger_objects(
            leading,
            events[mask_4jet_nolep_none].TrigObj,
            dr_max=trigger_matching["dr_max"],
            trigobj_id=trigger_matching["trigobj_id"],
            filter_bits=trigger_matching.get("filter_bits"),
        )
        mask = mask & ak.all(matched, axis=1)

    if not params["no_btag"]:
        threshold = get_btag_working_points(processor_params, year)[presel["btag_wp"]]
        n_tagged = ak.sum(
            (jets.btagB > threshold) & (jets[pt_type] > presel["btag_min_pt"]), axis=1
        )
        mask = mask & (n_tagged >= presel["nbtag"])

        two_leading = presel.get("two_leading_btag")
        if two_leading:
            btag_scores = ak.sort(jets.btagB, axis=1, ascending=False)
            score = btag_scores[:, 0] + btag_scores[:, 1]
            if two_leading["op"] == "mean":
                score = score / 2
            elif two_leading["op"] != "sum":
                raise ValueError(f"Unknown two_leading_btag op {two_leading['op']}.")
            mask = mask & (score > two_leading["threshold"])

    # Pad None values with False
    return ak.where(ak.is_none(mask), False, mask)


def hh4b_boosted_presel_cuts(events, params, **kwargs):
    # selection is already performed in the object preselection, 
    # here I just need to count the fat jets
    mask_fatjet = events["nFatJetGoodSelected"] >= params["nfatjet"]
    # Following the cuts of the other group:
    # lepton_veto_mask = lepton_veto(events, params, **kwargs)

    mask = mask_fatjet # & lepton_veto_mask

    # Pad None values with False
    return ak.where(ak.is_none(mask), False, mask)

def hh4b_boosted_2fatjets(events, params, **kwargs):
    # selection is already performed in the object preselection, 
    # here I just need to count the fat jets
    # mask_fatjet = ak.num(events["FatJetGood"]) >= params["nfatjet"]
    mask_fatjet = events["nFatJetGoodSelected"] >= params["nfatjet"]
    # Following the cuts of the other group:
    # lepton_veto_mask = lepton_veto(events, params, **kwargs)

    mask = mask_fatjet # & lepton_veto_mask

    # Pad None values with False
    return ak.where(ak.is_none(mask), False, mask)

def hh4b_boosted_lepton_veto(events, params, **kwargs):
    mask = lepton_veto(events, params, **kwargs)
    return ak.where(ak.is_none(mask), False, mask)

def hh4b_boosted_SR_cuts(events, params, **kwargs):
    # further splits after passing the boosted preselection, here I assume that the two candidate jets are present
    lead_jet, sublead_jet = events["FatJetGoodSelected"][:, 0], events["FatJetGoodSelected"][:, 1]

    # also the second jet has to pass the btag cut to end in the SR
    if "pnet_cut" in params:
        mask_btag = (
            sublead_jet["btagBB"] > params["pnet_cut"]
        )
    elif "bbtagTXbb" in params:
        mask_btag = (
            (lead_jet["btagBBTXbb"] >= params["bbtagTXbb"]) # | (lead_jet["btagBBPNetLegacy"] >= params["bbtagTXbb"])
        )
    mask_btag = ak.where(ak.is_none(mask_btag), False, mask_btag)

    # this should be done with the regressed mass, GloParT or PNet? at the moment is PNet
    if "mass_min" in params and "mass_max" in params:
        mask_mass = (
            (lead_jet.mass_regr > params["mass_min"]) 
            & (lead_jet.mass_regr < params["mass_max"])
        )
        mask_mass = ak.where(ak.is_none(mask_mass), False, mask_mass)
    else:
        mask_mass = ak.full_like(mask_btag, True)

    mask = mask_btag  # & mask_mass

    # Pad None values with False
    return ak.where(ak.is_none(mask), False, mask)


def hh4b_boosted_ttbar_CR_cuts(events, params, **kwargs):
    # further splits after passing the boosted preselection, here I assume that the two candidate jets are present  
    lead_jet, sublead_jet = events["FatJetGoodSelected"][:, 0], events["FatJetGoodSelected"][:, 1]

    # both jets has to be in the 150 < mass < 200 GeV window to be in the ttbar CR 
    mask_mass = (
        (lead_jet.mass_regr > params["mass_min"]) 
        & (lead_jet.mass_regr < params["mass_max"])
        & (sublead_jet.mass_regr > params["mass_min"])
        & (sublead_jet.mass_regr < params["mass_max"])
    )
    mask_mass = ak.where(ak.is_none(mask_mass), False, mask_mass)

    # Pad None values with False
    return ak.where(ak.is_none(mask_mass), False, mask_mass)


def hh4b_boosted_qcd_CR_cuts(events, params, **kwargs):
    # further splits after passing the boosted preselection, here I assume that the two candidate jets are present
    lead_jet, sublead_jet = events["FatJetGoodSelected"][:, 0], events["FatJetGoodSelected"][:, 1]

    # the leading jet has to be in the range 50 < m < 100 GeV or the subleading jet has to fail the btag cut
    mask_mass_lead = (
        (lead_jet.mass_regr > params["mass_min"]) 
        & (lead_jet.mass_regr < params["mass_max"])
    )
    mask_mass_lead = ak.where(ak.is_none(mask_mass_lead), False, mask_mass_lead)

    mask_mass_qcd = (
        (lead_jet.mass_regr < params["mass_max"])
        & (sublead_jet.mass_regr < params["mass_max_sublead"])
    )
    mask_mass_qcd = ak.where(ak.is_none(mask_mass_qcd), False, mask_mass_qcd)

    mask_btag_sublead = (sublead_jet["btagBB"] > params["pnet_cut"])
    mask_btag_sublead = ak.where(ak.is_none(mask_btag_sublead), False, mask_btag_sublead)

    mask = (~(mask_mass_lead) | ~(mask_btag_sublead)) & mask_mass_qcd

    # Pad None values with False
    return ak.where(ak.is_none(mask), False, mask)


def hh4b_boosted_qcd_CR_cuts_X(events, params, **kwargs):
    # further splits after passing the boosted preselection, here I assume that the two candidate jets are present
    lead_jet, sublead_jet = events["FatJetGoodSelected"][:, 0], events["FatJetGoodSelected"][:, 1]

    # the leading jet has to be in the range 50 < m < 100 GeV or the subleading jet has to fail the btag cut
    mask_mass_lead = (
        (lead_jet.mass_regr > params["mass_min_lead"]) 
        & (lead_jet.mass_regr < params["mass_max_lead"])
    )
    mask_mass_lead = ak.where(ak.is_none(mask_mass_lead), False, mask_mass_lead)

    mask_mass_sublead = (
        (sublead_jet.mass_regr > params["mass_min_sublead"])
        & (sublead_jet.mass_regr < params["mass_max_sublead"])
    )
    mask_mass_sublead = ak.where(ak.is_none(mask_mass_sublead), False, mask_mass_sublead)

    mask_btag_sublead = (
        (sublead_jet["btagBB"] >= params["pnet_cut_min"])
        & (sublead_jet["btagBB"] < params["pnet_cut_max"])
    )
    mask_btag_sublead = ak.where(ak.is_none(mask_btag_sublead), False, mask_btag_sublead)

    mask = (mask_mass_lead) & (mask_btag_sublead) & (mask_mass_sublead)

    # Pad None values with False
    return ak.where(ak.is_none(mask), False, mask)

def hh4b_boosted_vbf_cuts(events, params, **kwargs):
    # candidate VBF jets are already selected in the object preselection and stored in the nDiJetVBFCandidates
    mask_vbf = (events.nDiJetVBFCandidates > 0)

    # Pad None values with False
    return ak.where(ak.is_none(mask_vbf), False, mask_vbf)


def hh4b_2b_cuts(events, params, **kwargs):
    at_least_four_jets = mask_num_jets(events, {"njet": 4}, **kwargs)
    # convert false to None
    at_least_four_jets_none = ak.mask(at_least_four_jets, at_least_four_jets)

    jets_btag_order = events.JetGoodHiggs[at_least_four_jets_none]

    mask = (jets_btag_order.btagB[:, 2] < params["third_pnet_jet"]) & (
        jets_btag_order.btagB[:, 3] < params["fourth_pnet_jet"]
    )

    # Pad None values with False
    return ak.where(ak.is_none(mask), False, mask)


def hh4b_4b_cuts(events, params, **kwargs):
    at_least_four_jets = mask_num_jets(events, {"njet": 4}, **kwargs)
    # convert false to None
    at_least_four_jets_none = ak.mask(at_least_four_jets, at_least_four_jets)

    jets_btag_order = events.JetGoodHiggs[at_least_four_jets_none]

    mask = (jets_btag_order.btagB[:, 2] > params["third_pnet_jet"]) & (
        jets_btag_order.btagB[:, 3] > params["fourth_pnet_jet"]
    )

    # Pad None values with False
    return ak.where(ak.is_none(mask), False, mask)


def hh4b_Rhh_cuts(events, params, **kwargs):
    Rhh = None
    if "Rhh" in events.fields:
        Rhh = events.Rhh
    else:
        higgs_lead_mass = events.HiggsLeading.mass
        higgs_sublead_mass = events.HiggsSubLeading.mass

    if Rhh is None:
        Rhh = np.sqrt(
            (higgs_lead_mass - params["higgs_lead_center"]) ** 2
            + (higgs_sublead_mass - params["higgs_sublead_center"]) ** 2
        )

    mask = (Rhh >= params["radius_min"]) & (Rhh < params["radius_max"])

    # Pad None values with False
    return ak.where(ak.is_none(mask), False, mask)


def mass_plane_distances(higgs_lead_mass, higgs_sublead_mass):
    """Distances of (M_H1, M_H2) from the HH, HZ, ZH and ZZ hypotheses
    (second approach, HH/ZZ/ZH signal region)."""
    m1, m2 = higgs_lead_mass, higgs_sublead_mass

    def relative(center1, center2):
        return np.sqrt(
            ((m1 - center1) / (0.1 * m1)) ** 2 + ((m2 - center2) / (0.1 * m2)) ** 2
        )

    return {
        "HH": np.sqrt((m1 - 125) ** 2 + (m2 - 120) ** 2),
        "HZ": relative(125, 89),
        "ZH": relative(91, 120),
        "ZZ": relative(91, 89),
    }


def hh4b_mass_plane_cuts(events, params, **kwargs):
    """Signal or control region in the (M_H1, M_H2) plane of the second approach.

    SR: X_HH < sr_max["HH"] or X_ZZ < sr_max["ZZ"] or X_ZH < sr_max["ZH"] or
    X_HZ < sr_max["HZ"] (see `mass_plane_distances`).
    CR: inside the square cr_m1 x cr_m2 and outside the SR.
    """
    m1 = events.HiggsLeading.mass
    m2 = events.HiggsSubLeading.mass
    distances = mass_plane_distances(m1, m2)
    mask_sr = ak.zeros_like(m1, dtype=bool)
    for hypothesis, max_distance in params["sr_max"].items():
        mask_sr = mask_sr | (distances[hypothesis] < max_distance)

    if params["region"] == "signal":
        mask = mask_sr
    elif params["region"] == "control":
        mask = (
            (m1 > params["cr_m1"][0])
            & (m1 < params["cr_m1"][1])
            & (m2 > params["cr_m2"][0])
            & (m2 < params["cr_m2"][1])
            & ~mask_sr
        )
    else:
        raise ValueError(f"Unknown mass plane region {params['region']}.")

    # Pad None values with False
    return ak.where(ak.is_none(mask), False, mask)


def hh4b_btag_category_cuts(events, params, year, processor_params, **kwargs):
    """b-tag category of the 4 jets of the HH reconstruction (JetGoodFromHiggsOrdered),
    with the working points of the year's tagger (generic `btagB` field).

    With s0 >= s1 >= s2 >= s3 the b-tag scores of the 4 jets:
      - "3T1M": >= 3 T and the 4th jet at least M (s2 >= T, s3 >= M)
      - "3T1L": exactly 3 T and the 4th jet L but not M (s2 >= T, L <= s3 < M)
      - "3MnT": the 3 jets leading in b-tag score pass M but fail T (M <= s2, s0 < T)
      - "2M": exactly 2 M (s1 >= M, s2 < M)
      - "3M": exactly 3 M (s2 >= M, s3 < M)
      - "4M": 4 M (s3 >= M)
    If `years` is given (full year names or just the year, e.g. "2022"), the
    events of the other years fail the cut.
    """
    if (
        params.get("years")
        and year not in params["years"]
        and year.split("_")[0] not in params["years"]
    ):
        return ak.zeros_like(events.event, dtype=bool)

    wps = get_btag_working_points(processor_params, year)
    scores = ak.sort(
        ak.fill_none(ak.pad_none(events.JetGoodFromHiggsOrdered.btagB, 4), -np.inf),
        axis=1,
        ascending=False,
    )
    s0, s1, s2, s3 = scores[:, 0], scores[:, 1], scores[:, 2], scores[:, 3]
    loose, medium, tight = wps["L"], wps["M"], wps["T"]

    category = params["category"]
    if category == "3T1M":
        mask = (s2 >= tight) & (s3 >= medium)
    elif category == "3T1L":
        mask = (s2 >= tight) & (s3 >= loose) & (s3 < medium)
    elif category == "3MnT":
        mask = (s2 >= medium) & (s0 < tight)
    elif category == "2M":
        mask = (s1 >= medium) & (s2 < medium)
    elif category == "3M":
        mask = (s2 >= medium) & (s3 < medium)
    elif category == "4M":
        mask = s3 >= medium
    else:
        raise ValueError(f"Unknown b-tag category {category}.")

    # Pad None values with False
    return ak.where(ak.is_none(mask), False, mask)


def blinding_cuts(events, params, **kwargs):
    """
    Function to apply a cut based on the dnn score.
    The idea is, to look at the data in the low score sideband to compare performance.
    """
    mask = events[params["score_variable"]] < params["score"]

    # Pad None values with False
    return ak.where(ak.is_none(mask), False, mask)


def hh4b_vbf_eta_mjj_cuts(events, params, **kwargs):
    # the VBF pair is made of the first two jets of the collection, which can
    # also hold the additional VBF jets (`JetGoodVBFMergedProvVBFPadded`)
    jet_vbf = copy.copy(events[params["jet_vbf_coll"]][:, :2])
    # do not count the None values
    mask_num_vbf_jets = ak.count(jet_vbf.pt, axis=1) >= 2
    mask_num_vbf_jets_none = ak.mask(mask_num_vbf_jets, mask_num_vbf_jets)

    jet_vbf = add_fields(
        jet_vbf[mask_num_vbf_jets_none], "all"
    )

    vbf_mjj = (jet_vbf[:, 0] + jet_vbf[:, 1]).mass
    vbf_deta = abs(jet_vbf[:, 0].eta - jet_vbf[:, 1].eta)

    mask = (vbf_mjj > params["min_mjj"]) & (vbf_deta > params["min_deta"])

    # Pad None values with False
    return ak.where(ak.is_none(mask), False, mask)

def sig_bkg_score_cut(events, params, **kwargs):
    mask = events[params["discriminator"]] >= params["threshold"]

    return ak.where(ak.is_none(mask), False, mask)

def hh4b_vbf_discriminator_cuts(events, params, **kwargs):
    if params["pass"]:
        mask_discriminator = events[params["discriminator"]] >= params["threshold"]
    else:
        mask_discriminator = events[params["discriminator"]] < params["threshold"]

    mask = mask_discriminator

    # Pad None values with False
    return ak.where(ak.is_none(mask), False, mask)

def hh4b_vbf_2_jets(events, params, **kwargs):
    # the VBF pair is made of the first two jets of the collection
    jet_vbf = copy.copy(events[params["jet_vbf_coll"]][:, :2])
    # do not count the None values
    mask_num_vbf_jets = ak.count(jet_vbf.pt, axis=1) >= 2
    mask = mask_num_vbf_jets

    # Pad None values with False
    return ak.where(ak.is_none(mask), False, mask)

def hh4b_vbf_selection_cuts(events, params, **kwargs):
    """Full VBF selection: >= 2 VBF jets, mjj and deta cuts and, if
    `threshold` is not None, the ggF/VBF discriminator above `threshold`.
    With `pass` False, return the complement (events failing any of the cuts),
    i.e. the ggF events."""
    mask = hh4b_vbf_eta_mjj_cuts(events, params)
    if params["threshold"] is not None:
        mask = mask & hh4b_vbf_discriminator_cuts(
            events, {**params, "pass": True}
        )
    return mask if params["pass"] else ~mask

def dhh_cuts(events, params, **kwargs):

    mask = events.delta_dhh > params["delta_dhh_cut"]

    # Pad None values with False
    return ak.where(ak.is_none(mask), False, mask)

def zz4b_cuts(events, params, **kwargs):
    '''
    Check wether the event from the inclusive ZZ sample has two Z boson decaying to 2 b quarks. This is done by checking the GenPart collection for a Z bosons (pdgId == 23) and then checking if there are 4 b quarks (pdgId == 5) as daughters.
    '''
    # check that the sample is a ZZ sample, which is inclusive
    if not "ZZ" in events.metadata["dataset"]:
        return ak.ones_like(events.event, dtype=bool)
    else:
        genpart = copy.copy(events["GenPart"])
        mother_pdg = genpart.pdgId[genpart.genPartIdxMother]

        is_b_from_Z = (abs(genpart.pdgId) == 5) & (mother_pdg == 23)
        has_4_bs = ak.sum(is_b_from_Z, axis=1) >= 4

        # Pad None values with False
        return ak.where(ak.is_none(has_4_bs), False, has_4_bs)

def xx4b_cuts(events, params, **kwargs):
    '''
    Check wether the event from the inclusive XX sample has two X boson decaying to 2 b quarks. This is done by checking the GenPart collection for a X bosons (pdgId == 23 or 25) and then checking if there are 4 b quarks (pdgId == 5) as daughters.
    '''
    # check that the sample is a XX sample,
    if (("ZZ" not in events.metadata["dataset"]) and ("ZH" not in events.metadata["dataset"]) and ("HH" not in events.metadata["dataset"])) or (events.metadata["isMC"] == "False"):
        return ak.ones_like(events.event, dtype=bool)
    else:
        genpart = copy.copy(events["GenPart"])
        # genPartIdxMother is -1 for the particles without a stored mother:
        # awkward reads it as a negative index and silently wraps around to the
        # last GenPart of the event, so those particles are masked out
        has_mother = genpart.genPartIdxMother >= 0
        mother_pdg = genpart.pdgId[ak.where(has_mother, genpart.genPartIdxMother, 0)]

        is_b_from_X = (
            has_mother
            & (abs(genpart.pdgId) == 5)
            & ((mother_pdg == 23) | (mother_pdg == 25))
        )
        has_4_bs = ak.sum(is_b_from_X, axis=1) >= 4

        # Pad None values with False
        return ak.where(ak.is_none(has_4_bs), False, has_4_bs)
