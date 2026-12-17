"""Analysis approaches of the resolved HH4b analysis and the options they imply.

`approach` (see `config_files/default_config.py`) can be:
  - "first"           : HIG-24-010 first approach
  - "second"          : HIG-24-010 second approach
  - "synchronization" : the second approach with the selections agreed in the
                        synchronization between the first and the second
                        approach (HH(4b) Run 3 WG live document, mostly 2024)
  - "boosted"         : boosted analysis

The "synchronization" approach behaves as "second" (categories, D_HH tie-break
in the HH frame, VBF pair, no L1 seeds) and on top of it:
  - uses its own object preselection,
    `params/object_preselection_synchronization_approach.yaml` (lepton veto of
    the first approach, as agreed on 12/11);
  - forces the options of `SYNCHRONIZATION_APPROACH_OPTIONS` and sets the ones
    of `SYNCHRONIZATION_APPROACH_DEFAULT_OPTIONS` when the config does not, so
    that setting `"approach": "synchronization"` in a config is enough;
  - uses its own event preselection (`hh4b_presel_synchronization`): in 2024-2025
    the selection of the Sync-2024 agreement (>= 4 jets with pt > 30 GeV, >= 2
    medium b-tagged jets with pt > 25 GeV, HT > 250 GeV, trigger object
    matching within dR < `trigger_matching_dr`, by default per filter of the HLT
    path, `trigger_matching_mode: "filters"`, with the filters of
    `params/trigger_object_filters.yaml`), in 2022-2023 the second approach one.
"""

# Options forced by the "synchronization" approach. They override the values
# given in the config file (`resolve_approach_options`).
SYNCHRONIZATION_APPROACH_OPTIONS = {
    # pt regression only for the central jets (|eta| <= 2.5) with a raw pt
    # >= 15 GeV; the other jets take the standard JEC
    "regression_min_pt_raw": 15,
    "regression_max_abs_eta": 2.5,
    # central jets failing the loose b-tag WP take the regression without
    # neutrinos (the ones passing it the +neutrino regression)
    "regression_low_btag_no_neutrino": True,
    # JER: each regressed jet collection is smeared with its own JER factor,
    # derived on the regressed pt, i.e. after the regression (Sync-2024 agreement)
    "regressed_jets_default_jer": False,
    # pt cuts of the preselection (JetGood, 4 jets, b-jets, HT) on the regressed pt
    "preselection_pt_field": "pt",
    # jet veto map on the regressed pt ("corrected pt")
    "jet_veto_map_regressed_pt": True,
    # pt threshold of the jets entering HT (Sync-2024: 25 GeV in 2024-2025, as
    # in the second approach, 30 GeV, in 2022-2023)
    "ht_jet_min_pt": {"default": 30, "2024": 25, "2025": 25},
}

# Options set by the "synchronization" approach only when the config does not
# set them (missing or None), so that they can still be changed in the config.
SYNCHRONIZATION_APPROACH_DEFAULT_OPTIONS = {
    # jet veto maps (WG 03/12: jet-level veto by default, the other options
    # stored too): "jet" rejects the jets in the vetoed regions in every jet
    # selection, so they enter no jet collection (no event veto), "event" rejects the events with a vetoed jet, "none" applies
    # no veto. In every mode the per-jet (`Jet.passes_jetvetomap`) and event
    # (`passJetVetoMap`) flags are computed.
    "jet_veto_map_mode": "jet",
}

# approaches that follow the second approach selections
SECOND_LIKE_APPROACHES = ("second", "synchronization")


def is_second_like(approach):
    """True for the approaches with the second approach selections."""
    return approach in SECOND_LIKE_APPROACHES


def resolve_approach_options(options):
    """Return a copy of the `options` dict with the options implied by its
    `approach` (`SYNCHRONIZATION_APPROACH_OPTIONS` for "synchronization")."""
    options = dict(options)
    if options.get("approach") == "synchronization":
        options |= SYNCHRONIZATION_APPROACH_OPTIONS
        for key, value in SYNCHRONIZATION_APPROACH_DEFAULT_OPTIONS.items():
            if options.get(key) is None:
                options[key] = value
    return options
