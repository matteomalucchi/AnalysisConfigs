import os

import numpy as np


def plot_regions_names(cat_plot_name, namesuffix=""):
    cat_plot_name = cat_plot_name.replace("MC", "")
    cat_plot_name = cat_plot_name.replace("_transform", "")
    if "SPREAD" in cat_plot_name:
        cat_plot_name = cat_plot_name.split("_SPREAD")[0]
    cat_plot_name = cat_plot_name.replace("control_region", "CR")
    cat_plot_name = cat_plot_name.replace("signal_region", "SR")
    cat_plot_name = cat_plot_name.replace("_", " ")

    if "Run2" in cat_plot_name:
        cat_plot_name = cat_plot_name.replace("Run2", "")
        namesuffix += r" $D_{HH}$"
    
    cat_plot_name += namesuffix
    return cat_plot_name


def print_event_counts(cat_col_dict, sample_label, outputdir, weight_column="weight"):
    """Print a table with the number of events and the sum of the weights
    (weight_column) in each region, and save it to <outputdir>/event_counts_<sample_label>.txt"""
    rows = []
    for category in sorted(cat_col_dict.keys()):
        columns = cat_col_dict[category]
        if weight_column in columns:
            n_events = len(columns[weight_column])
            weights = np.asarray(columns[weight_column], dtype=np.float64)
            sum_w = weights[np.isfinite(weights)].sum()
        else:
            n_events = len(next(iter(columns.values()))) if columns else 0
            sum_w = float(n_events)
        rows.append((category, n_events, sum_w))

    width = max([len("Region")] + [len(r[0]) for r in rows])
    header = f"{'Region':<{width}} | {'N events':>12} | {'Sum of weights':>16}"
    lines = [header, "-" * len(header)]
    lines += [f"{c:<{width}} | {n:>12d} | {w:>16.3f}" for c, n, w in rows]
    table = "\n".join(lines)

    print(f"\nNumber of events per region ({sample_label}, weight: {weight_column}):")
    print(table + "\n")
    os.makedirs(outputdir, exist_ok=True)
    out_file = os.path.join(outputdir, f"event_counts_{sample_label}.txt")
    with open(out_file, "w") as f:
        f.write(f"# weight column: {weight_column}\n")
        f.write(table + "\n")
    print(f"Event counts saved in {out_file}")


def get_morphing_closure_categories(args, merge_sep="+"):
    """Categories plotted by scripts/plot_morphing_closure.py.

    Returns {region name: [4b category, 2b postW category, 2b preW category]}.
    The first category is the 4b data, used as reference in the ratio
    (and as category of the MC samples). Merged categories are named
    "<cat_1><merge_sep><cat_2>" and are the sum of the sub-categories.
    Only one of --run2, --boosted, --vbf, --mixed is used, in this order.
    With --ext-mass-regions the ZZ/ZH/HZ regions are added (if the postW
    categories are missing, they are built from the preW ones).
    """
    r = args.region_suffix
    cat_dict = {}
    if args.run2:
        for region, name in [("CR", "control_region"), ("SR", "signal_region")]:
            cat_dict[f"{region}{r}Run2"] = [
                f"4b{r}_{name}Run2",
                f"2b{r}_{name}_postWRun2",
                f"2b{r}_{name}_preWRun2",
            ]
    elif args.boosted:
        cat_dict = {
            f"CR{r}": [
                "boosted_vbf_incl_qcd_B_region",
                "boosted_vbf_incl_qcd_A_region_postW",
                "boosted_vbf_incl_qcd_A_region",
            ],
            f"SR{r}": [
                "boosted_vbf_incl_signal_region",
                "boosted_vbf_incl_qcd_C_region_postW",
                "boosted_vbf_incl_qcd_C_region",
            ],
        }
    elif args.vbf:
        # vbf_ and ggf_ regions, plus their sum ("MERGED")
        for prefix in ["vbf", "ggf"]:
            for region, name in [("CR", "control_region"), ("SR", "signal_region")]:
                cat_dict[f"{prefix}_{region}{r}"] = [
                    f"{prefix}_4b{r}_{name}",
                    f"{prefix}_2b{r}_{name}_postW",
                    f"{prefix}_2b{r}_{name}_preW",
                ]
        for region in ["CR", "SR"]:
            cat_dict[f"{region}{r}_MERGED"] = [
                merge_sep.join(cats)
                for cats in zip(
                    cat_dict[f"vbf_{region}{r}"], cat_dict[f"ggf_{region}{r}"]
                )
            ]
    elif args.mixed:
        for region, name in [("CR", "control_region"), ("SR", "signal_region")]:
            cat_dict[f"{region}{r}"] = [
                f"4b{r}_{name}",
                f"4b{r}_{name}_postW",
                f"4b{r}_{name}_preW",
            ]
    else:
        for region, name in [("CR", "control_region"), ("SR", "signal_region")]:
            cat_dict[f"{region}{r}"] = [
                f"4b{r}_{name}",
                f"2b{r}_{name}_postW",
                f"2b{r}_{name}_preW",
            ]
    if args.ext_mass_regions:
        # extended mass regions (ZZ, ZH and HZ windows), added to the ones above
        for region, name in [("CR", "control_region"), ("SR", "signal_region")]:
            cat_dict[f"{region}_ZZ_ZH_HZ{r}"] = [
                f"4b{r}_ZZ_ZH_HZ_{name}",
                f"2b{r}_ZZ_ZH_HZ_{name}_postW",
                f"2b{r}_ZZ_ZH_HZ_{name}_preW",
            ]
    return cat_dict


# TODO: add a function to plot the columns names
def plot_columns_names():
    return
