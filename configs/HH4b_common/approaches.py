"""Analysis approaches of the resolved HH4b analysis and the options they imply.

`approach` (see `config_files/default_config.py`) can be:
  - "first"           : HIG-24-010 first approach
  - "second"          : HIG-24-010 second approach
  - "synchronization" : the second approach with the selections agreed in the
                        synchronization between the first and the second
                        approach (HH(4b) Run 3 WG live document, mostly 2024)
  - "boosted"         : boosted analysis

The "synchronization" approach behaves as "second" everywhere (event
preselection, categories, D_HH tie-break in the HH frame, VBF pair, no L1 seeds,
HT) and on top of it:
  - uses its own object preselection,
    `params/object_preselection_synchronization_approach.yaml` (lepton veto of
    the first approach, as agreed on 12/11);
  - forces the options of `SYNCHRONIZATION_APPROACH_OPTIONS`, so that setting
    `"approach": "synchronization"` in a config is enough.
"""

# Options forced by the "synchronization" approach. They override the values
# given in the config file (`resolve_approach_options`).
SYNCHRONIZATION_APPROACH_OPTIONS = {
    # pt regression only for the central jets (|eta| < 2.5) with a raw pt above
    # 15 GeV; the other jets take the standard JEC
    "regression_min_pt_raw": 15,
    "regression_max_abs_eta": 2.5,
    # central jets failing the loose b-tag WP take the regression without
    # neutrinos (the ones passing it the +neutrino regression)
    "regression_low_btag_no_neutrino": True,
    # JER: the factor of the standard JEC jet, applied on top of the regressed jet
    "regressed_jets_default_jer": True,
    # pt cuts of the preselection (JetGood, 4 jets, b-jets, HT) on the regressed pt
    "preselection_pt_field": "pt",
    # jet veto map on the regressed pt
    "jet_veto_map_regressed_pt": True,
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
    return options
