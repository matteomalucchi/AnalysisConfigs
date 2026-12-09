import os
import re
import sys
import json
import numpy as np
import awkward as ak
from multiprocessing import Pool
from hist import Hist


import configs.HH4b_common.dnn_input_variables as dnn_input_variables
from utils_configs.inference_session_onnx import get_model_session
from utils_configs.get_DNN_input_list import get_DNN_input_list

from utils_configs.plot.get_era_lumi import get_era_lumi
from utils_configs.plot.get_columns_from_files import get_columns_from_files
from utils_configs.plot.weighted_quantile import weighted_quantile
from utils_configs.plot.plot_utils import plot_regions_names, print_event_counts
from utils_configs.plot.args_plot import args

from utils_configs.plot.HEPPlotter import HEPPlotter

if not args.output:
    if not args.test:
        args.output = "plots_2bVS4b"
    else:
        args.output = "test_2bVS4b"

NUMBER_OF_BINS = 20
# integer variables with a range smaller than this get one bin per value,
# otherwise they are binned like floats (avoids e.g. one bin per event number)
MAX_INTEGER_BINS = 200
PAD_VALUE = -999
BLIND_VALUE = 0.9
# chi2 p-value summary plot: threshold line (labels green above, black below)
# and minimum p-value drawn (smaller values are shown as "<PVALUE_FLOOR")
PVALUE_THRESHOLD = 0.05
PVALUE_FLOOR = 1e-10
ARCTANH_BINS = False
# Column used as weight to fill the histograms (set with --weight-column)
WEIGHT_COLUMN = args.weight_column
# key in col_dict (variable names are stored without the "Run2" suffix)
WEIGHT_KEY = WEIGHT_COLUMN.replace("Run2", "")
VARIABLES_TEST = ["score", "HH_mass", "HiggsLeading", WEIGHT_COLUMN]
DEBUG = args.test
# In test mode (--test) only the first TEST_MAX_EVENTS events of each category are kept,
# and only the first TEST_MAX_PARQUET_FILES parquet files per category are read
TEST_MAX_EVENTS = 10_000
TEST_MAX_PARQUET_FILES = 1

input_dir = os.path.dirname(args.input_data[0])
log_scale = not args.linear
outputdir = args.output
# outputdir = os.path.join(input_dir, args.output) + f"_{args.normalisation}"


# To mix categories with Run2 and SPANet, put first the Run2 category
# because first the name of the variables is try with the Run2 string
# and after without it
cat_dict = {}

# Separator of the categories merged in a "MERGED" entry
MERGE_SEP = "+"

# The first category is the one that will be used as the reference in the ratio
if args.run2:
    cat_dict |= {
        f"CR{args.region_suffix}Run2": [
            [
                f"4b{args.region_suffix}_control_regionRun2",
                f"2b{args.region_suffix}_control_region_postWRun2",
                f"2b{args.region_suffix}_control_region_preWRun2",
            ]
        ],
        # f"SR{args.region_suffix}_blindRun2": [
        #     f"4b{args.region_suffix}_signal_region_blindRun2",
        #     f"2b{args.region_suffix}_signal_region_postW_blindRun2",
        #     f"2b{args.region_suffix}_signal_region_preW_blindRun2",
        # ],
        f"SR{args.region_suffix}Run2": [
            [
                f"4b{args.region_suffix}_signal_regionRun2",
                f"2b{args.region_suffix}_signal_region_postWRun2",
                f"2b{args.region_suffix}_signal_region_preWRun2",
            ]
        ],
        f"SR{args.region_suffix}Run2_SPREAD": [
            [
                f"2b{args.region_suffix}_signal_region_postWRun2",
                f"2b{args.region_suffix}_signal_region_postWRun2_SPREAD",
            ]
        ],
    }
elif args.boosted:
    cat_dict |= {
        f"CR{args.region_suffix}": [
            [
                "boosted_vbf_incl_qcd_B_region",
                "boosted_vbf_incl_qcd_A_region_postW",
                "boosted_vbf_incl_qcd_A_region",
            ]
        ],
        f"SR{args.region_suffix}": [
            [
                "boosted_vbf_incl_signal_region",
                "boosted_vbf_incl_qcd_C_region_postW",
                "boosted_vbf_incl_qcd_C_region",
            ]
        ],
    }
elif args.vbf:
    # VBF analysis: vbf_ and ggf_ regions (if preW regions are missing they are built from postW with weight=1)
    for prefix in ["vbf", "ggf"]:
        cat_dict |= {
            f"{prefix}_CR{args.region_suffix}": [
                [
                    f"{prefix}_4b{args.region_suffix}_control_region",
                    f"{prefix}_2b{args.region_suffix}_control_region_postW",
                    f"{prefix}_2b{args.region_suffix}_control_region_preW",
                ]
            ],
            f"{prefix}_SR{args.region_suffix}": [
                [
                    f"{prefix}_4b{args.region_suffix}_signal_region",
                    f"{prefix}_2b{args.region_suffix}_signal_region_postW",
                    f"{prefix}_2b{args.region_suffix}_signal_region_preW",
                ]
            ],
        }
    # Special case to merge regions together
    # Keyword: "MERGED" (the merged categories are named internally "<cat_1>+<cat_2>"
    # and in the plots by the dict key)
    cat_dict |= {
        f"{region}{args.region_suffix}_MERGED": [
            [
                MERGE_SEP.join(cats)
                for cats in zip(
                    cat_dict[f"vbf_{region}{args.region_suffix}"][0],
                    cat_dict[f"ggf_{region}{args.region_suffix}"][0],
                )
            ]
        ]
        for region in ["CR", "SR"]
    }
elif args.mixed:
    cat_dict |= {
        f"CR{args.region_suffix}": [
            [
                f"4b{args.region_suffix}_control_region",
                f"4b{args.region_suffix}_control_region_postW",
                f"4b{args.region_suffix}_control_region_preW",
            ]
        ],
        f"SR{args.region_suffix}": [
            [
                f"4b{args.region_suffix}_signal_region",
                f"4b{args.region_suffix}_signal_region_postW",
                f"4b{args.region_suffix}_signal_region_preW",
            ]
        ],
        # f"SR{args.region_suffix}_blind": [
        #     f"4b{args.region_suffix}_signal_region_blind",
        #     f"2b{args.region_suffix}_signal_region_postW_blind",
        #     f"2b{args.region_suffix}_signal_region_preW_blind",
        # ],
        #
        # Special case for the 2b morphed with the spread of the morphing weights
        # Keyword: "SPREAD"
        #
        # f"SR{args.region_suffix}_SPREAD": [
        #     [
        #         f"4b{args.region_suffix}_signal_region_postW",
        #         f"4b{args.region_suffix}_signal_region_postW_SPREAD",
        #     ]
        # ],
        # f"CR{args.region_suffix}_2b_Run2SPANet": [f"2b{args.region_suffix}_control_region_preWRun2", f"2b{args.region_suffix}_control_region_preW"],
        # f"CR{args.region_suffix}_4b_Run2SPANet": [f"4b{args.region_suffix}_control_regionRun2", f"4b{args.region_suffix}_control_region"],
    }
else:
    cat_dict |= {
        f"CR{args.region_suffix}": [
            [
                f"4b{args.region_suffix}_control_region",
                f"2b{args.region_suffix}_control_region_postW",
                f"2b{args.region_suffix}_control_region_preW",
            ]
        ],
        f"SR{args.region_suffix}": [
            [
                f"4b{args.region_suffix}_signal_region",
                f"2b{args.region_suffix}_signal_region_postW",
                f"2b{args.region_suffix}_signal_region_preW",
            ]
        ],
        # f"SR{args.region_suffix}_blind": [
        #     f"4b{args.region_suffix}_signal_region_blind",
        #     f"2b{args.region_suffix}_signal_region_postW_blind",
        #     f"2b{args.region_suffix}_signal_region_preW_blind",
        # ],
        #
        # Special case for the 2b morphed with the spread of the morphing weights
        # Keyword: "SPREAD"
        #
        f"SR{args.region_suffix}_SPREAD": [
            [
                f"2b{args.region_suffix}_signal_region_postW",
                f"2b{args.region_suffix}_signal_region_postW_SPREAD",
            ]
        ],
        # f"CR{args.region_suffix}_2b_Run2SPANet": [f"2b{args.region_suffix}_control_region_preWRun2", f"2b{args.region_suffix}_control_region_preW"],
        # f"CR{args.region_suffix}_4b_Run2SPANet": [f"4b{args.region_suffix}_control_regionRun2", f"4b{args.region_suffix}_control_region"],
    }

if args.ext_mass_regions:
    # extended mass regions (ZZ, ZH and HZ windows), added to the ones above
    # (if the postW categories are missing, they are built from the preW ones)
    for region, name in [("CR", "control_region"), ("SR", "signal_region")]:
        cat_dict[f"{region}_ZZ_ZH_HZ{args.region_suffix}"] = [
            [
                f"4b{args.region_suffix}_ZZ_ZH_HZ_{name}",
                f"2b{args.region_suffix}_ZZ_ZH_HZ_{name}_postW",
                f"2b{args.region_suffix}_ZZ_ZH_HZ_{name}_preW",
            ]
        ]

if args.comparison:
    # Compare distributions for DATA and MC
    # Keyword: "DATAMC"
    cat_dict |= {
        f"SR{args.region_suffix}_4b_Run2SPANet_DATAMC": [
            [
                f"2b{args.region_suffix}_signal_region_postWRun2",
                f"4b{args.region_suffix}_signal_regionRun2_MC",
            ],
            [
                f"2b{args.region_suffix}_signal_region_postW",
                f"4b{args.region_suffix}_signal_region_MC",
            ],
        ],
        f"SR{args.region_suffix}_4b_DATAMC": [
            [
                f"4b{args.region_suffix}_signal_region",
                f"2b{args.region_suffix}_signal_region_postW",
                f"4b{args.region_suffix}_signal_region_MC",
            ],
        ],
    }

# if args.test:
#     cat_dict = {
#         f"CR": [
#             [
#                 f"4b_control_region",
#                 f"2b_control_region_postW",
#                 f"2b_control_region_preW",
#             ]
#         ],
#         f"SR{args.region_suffix}_SPREAD": [
#             [
#                 f"2b{args.region_suffix}_signal_region_postW",
#                 f"2b{args.region_suffix}_signal_region_postW_SPREAD",
#             ]
#         ],
#     }


color_list_orig = [[("black",), ("blue", "dodgerblue"), ("red",)]]
color_list_spread = [[("red", "red")] + [("green",)] * 20 + [("orange",)] + [("blue",)]]
color_list_alt = [[("purple",), ("darkorange", "orange"), ("green",)]]
color_list_DATAMC = [
    [("red",), ("darkorange",), ("purple",)],
    [("blue",), ("dodgerblue",)],
    [("green",), ("limegreen",)],
]

## Load the onnx model
if args.onnx_model:
    (
        model_session_SIG_BKG_DNN,
        input_name_SIG_BKG_DNN,
        output_name_SIG_BKG_DNN,
    ) = get_model_session(args.onnx_model, "SIG_BKG_DNN")
    # load the variables for the DNN
    dnn_variables = getattr(dnn_input_variables, args.input_variables)
    dnn_input_list = get_DNN_input_list(args.run2, dnn_variables)
    print(f"Input list for DNN: {dnn_input_list}")


if not os.path.exists(outputdir):
    os.makedirs(outputdir)

# load the data
if args.input_data[0].endswith(".coffea"):
    inputfiles = args.input_data
else:
    # get list of coffea files
    inputfiles = [
        os.path.join(input_dir, file)
        for file in os.listdir(input_dir)
        if file.endswith(".coffea") and ("DATA" in file or "Mixed" in file)
    ]

# only read from parquet the categories used in cat_dict (saves memory);
# float64 columns (except weights) are stored as float32
needed_categories = {
    sub_cat.replace("_MC", "").replace("_SPREAD", "")
    for cat_lists in cat_dict.values()
    for cat_list in cat_lists
    for cat in cat_list
    for sub_cat in cat.split(MERGE_SEP)
}
filter_lambda = (
    (lambda x: ("score" in x or x == WEIGHT_COLUMN))
    if args.spread
    else (lambda x: "prov" not in x and "events_sigma" not in x and "era" not in x)
)
max_num_parquet_files = TEST_MAX_PARQUET_FILES if args.test else None

max_events = TEST_MAX_EVENTS if args.test else None

cat_col_data, total_datasets_list = get_columns_from_files(
    inputfiles,
    "nominal",
    filter_lambda,
    debug=False,
    novars=args.novars,
    max_num_parquet_files=max_num_parquet_files,
    max_events=max_events,
    filter_mixed=args.mixed,
    categories=needed_categories,
    float32=True,
)

# Build the preW/postW categories (no event duplication, arrays are shared):
# - missing postW: point to the preW category if it has the WEIGHT_COLUMN
# - preW: always WEIGHT_COLUMN=1 (no morphing), even if the column is present.
#   If missing, it is built from the postW category.
# postW is done first, since it needs the original weights of preW.
for cat in needed_categories:
    if "postW" not in cat or cat in cat_col_data:
        continue
    cat_preW = cat.replace("postW", "preW")
    cols_preW = cat_col_data.get(cat_preW)
    if cols_preW is not None and WEIGHT_COLUMN in cols_preW:
        print(
            f"WARNING: {cat} not found in the files, using {cat_preW} (has {WEIGHT_COLUMN})"
        )
        cat_col_data[cat] = cols_preW
for cat in needed_categories:
    if "preW" not in cat:
        continue
    cols = cat_col_data.get(cat)
    if cols is None:
        cat_postW = cat.replace("preW", "postW")
        cols = cat_col_data.get(cat_postW)
        if cols is None:
            continue
        print(
            f"WARNING: {cat} not found in the files, using {cat_postW} with {WEIGHT_COLUMN}=1"
        )
    # shallow copy, so that a postW pointing to the same columns keeps its
    # weights. The weight column may be missing: use the length of any column
    cat_col_data[cat] = dict(cols)
    cat_col_data[cat][WEIGHT_COLUMN] = np.ones(len(next(iter(cols.values()))))

cat_col_mc = None
if args.input_mc:
    if args.input_mc[0].endswith(".coffea"):
        inputfiles_mc = args.input_mc
    else:
        # get list of coffea files
        inputfiles_mc = [
            os.path.join(input_dir, file)
            for file in os.listdir(input_dir)
            if file.endswith(".coffea") and "DATA" not in file
        ]

    sig_mc_category = (
        f"4b{args.region_suffix}_signal_regionRun2"
        if args.run2
        else (
            f"boosted_signal_{args.region_suffix}_region"
            if args.boosted
            else (
                f"vbf_4b{args.region_suffix}_signal_region"
                if args.vbf
                else f"4b{args.region_suffix}_signal_region"
            )
        )
    )
    cat_col_mc, _ = get_columns_from_files(
        inputfiles_mc,
        "nominal",
        lambda x: "prov" not in x and "era" not in x,
        debug=False,
        novars=args.novars,
        max_num_parquet_files=max_num_parquet_files,
        max_events=max_events,
        filter_mixed=args.mixed,
        categories=needed_categories | {sig_mc_category},
        float32=True,
    )

    if args.run2:
        cols_sig_mc = cat_col_mc[f"4b{args.region_suffix}_signal_regionRun2"]
    elif args.boosted:
        cols_sig_mc = cat_col_mc[f"boosted_signal_{args.region_suffix}_region"]
    elif args.vbf:
        cols_sig_mc = cat_col_mc[f"vbf_4b{args.region_suffix}_signal_region"]
    else:
        cols_sig_mc = cat_col_mc[f"4b{args.region_suffix}_signal_region"]

    if args.input_mc[0].endswith(".coffea") and any(
        ["score" in col for col in cols_sig_mc]
    ):
        CONST_SIG_BINNING = True if len(inputfiles_mc) == 1 else False
    else:
        CONST_SIG_BINNING = False

    for col in cols_sig_mc:
        print(col)
        if "score" in col:
            print("\n WEIGHTED")
            CONSTANT_SIGNAL_BINS = weighted_quantile(
                cols_sig_mc[col],
                np.linspace(0, 1, NUMBER_OF_BINS + 1),
                weights=cols_sig_mc[WEIGHT_COLUMN],
            )
            CONSTANT_SIGNAL_BLIND_BINS = CONSTANT_SIGNAL_BINS[
                CONSTANT_SIGNAL_BINS < BLIND_VALUE
            ]
            print(f"Constant signal bins: {CONSTANT_SIGNAL_BINS}")
            score_hist = np.histogram(
                cols_sig_mc[col],
                bins=CONSTANT_SIGNAL_BINS,
                weights=cols_sig_mc[WEIGHT_COLUMN],
            )
            print(f"Constant signal bins histogram: {score_hist}")
else:
    CONST_SIG_BINNING = False


def plot_weights(weights_list, suffix, lumi, era_string):

    hist_1d_dict = {}
    mean_std_list = []
    for i, weights in enumerate(weights_list):
        if any(weights == np.inf):
            print(
                f"There are infinite values in the weights at {ak.local_index(weights[weights == np.inf])}"
            )
            print(f"We remove them")
        weights = weights[weights < np.inf]
        var_name = f"Morphing weights" + (f" {i}" if len(weights_list) > 1 else "")
        # Remove corrupted weights
        nan_events = np.isnan(weights)
        if nan_events.any():
            print(f"Found invalid weights in position: {np.where(nan_events)}")
            print("These weights are removed for plotting")
            weights = weights[~nan_events]
        # Calculating limits of the weights:
        print(
            f"minimal weight in the collection is: {np.min(weights)} at index {np.where(weights == np.min(weights))}"
        )
        print(
            f"maximal weight in the collection is: {np.max(weights)} at index {np.where(weights == np.max(weights))}"
        )
        log_min = np.floor(
            np.log10(np.min(weights[weights > 0]))
        )  # negative weights not possible to show in logspace
        log_max = np.ceil(
            np.log10(np.max(weights))
        )  # negative weights not possible to show in logspace
        hist_w = Hist.new.Var(
            np.logspace(log_min, log_max, 100),
            name=var_name,
            flow=False,
        ).Double()
        hist_w.fill(weights)
        hist_1d_dict[var_name] = {
            "data": hist_w,
        }
        # exclude weights above the --mask-large-weights cut from mean/std
        weights_stats = (
            weights[weights <= args.mask_large_weights]
            if args.mask_large_weights is not None
            else weights
        )
        mean_std_list.append(
            f"mean: {np.mean(weights_stats):.2f}, std: {np.std(weights_stats):.2f}"
        )

    output_base = os.path.join(outputdir, f"weights_{suffix}")

    p = (
        HEPPlotter()
        .set_plot_config(
            lumitext=f"{era_string}, {lumi}" + r" $fb^{-1}$, (13.6 TeV)",
            cmstext=args.cmstext,
            figsize=[13, 13],
        )
        .set_output(output_base)
        .set_labels(
            "Morphing weights",
            "Events",
        )
        .set_options(y_log=True, x_log=True, set_ylim=False, legend=False)
        .set_data(hist_1d_dict, plot_type="1d")
        .add_annotation(
            x=0.05, y=0.95, s="\n".join(mean_std_list), fontsize=20, ha="left", va="top"
        )
    )
    # show where the --mask-large-weights cut is applied in the other plots
    if args.mask_large_weights is not None:
        p = p.add_line(
            orientation="v",
            x=args.mask_large_weights,
            color="red",
            linestyle="--",
            linewidth=2,
        ).add_annotation(
            x=0.95,
            y=0.95,
            s=f"masked: w > {args.mask_large_weights:g}",
            fontsize=20,
            ha="right",
            va="top",
            color="red",
        )
    p.run()


def get_median_hist(
    hist_1d_dict, histos_spread, bins, var, k, color_list, cat_plot_name_alt
):

    h_median_spread = np.median([h.values() for h in histos_spread], axis=0)

    histo_median_spread = Hist.new.Var(
        bins,
        name=var,
        flow=False,
    ).Double()
    histo_median_spread.fill(bins[:-1], weight=h_median_spread)

    hist_1d_dict[cat_plot_name_alt] = {
        "data": histo_median_spread,
        "style": {
            "histtype_ratio": "step",
            "color": color_list[k][-2][0],
            "linewidth": 2,
            "label": cat_plot_name_alt,
            "appear_in_legend_ratio": False,
            "edges_ratio": False,
            "plot_errors": False,
        },
    }
    return hist_1d_dict


def get_median_quantiles(hist_1d_dict, histos_spread, bins, var, k, color_list):
    # plot the 16th and 84th percentiles of the spread
    for h in hist_1d_dict.values():
        is_ref = h.get("style", {}).get("is_reference", False)
        if is_ref:
            hist_ref = h["data"]
            break

    ratios_spread = []
    for h in histos_spread:
        ratios_spread.append(h.values() / hist_ref.values())

    hist_1d_ratio_dict = {}
    for idx, quantile in enumerate([16, 84]):
        ratio_quantile = np.percentile(ratios_spread, quantile, axis=0)
        ratio_quantile_histo = Hist.new.Var(
            bins,
            name=var,
            flow=False,
        ).Double()
        ratio_quantile_histo.fill(bins[:-1], weight=ratio_quantile)

        hist_1d_ratio_dict[f"ratio_{quantile}"] = {
            "data": ratio_quantile_histo,
            "style": {
                "histtype_ratio": "step",
                "color": color_list[k][-1][0],
                "linewidth": 2,
                "legend_name_ratio": (r"$\pm \sigma_{k-folds}$" if idx == 0 else None),
                "appear_in_legend_ratio": True if quantile == 16 else False,
                "edges_ratio": False,
                "plot_errors": False,
            },
        }
    return hist_1d_ratio_dict


def get_cat_plot_name(cat, cats_name, namesuffix=""):
    # Legend name of a category (e.g. "2b CR preW"), used in the single histogram
    # plots and in the chi2 p-value summary plot
    if MERGE_SEP in cat:
        # merged categories: dict key + the part common to all the sub-categories
        # (e.g. "CR_MERGED 4b CR"), to distinguish the 4b and 2b ones
        sub_cats = [c.split("_") for c in cat.split(MERGE_SEP)]
        common = [t for t in sub_cats[0] if all(t in c for c in sub_cats)]
        return f"{cats_name} " + plot_regions_names("_".join(common), namesuffix)
    return plot_regions_names(cat, namesuffix)


def get_merged(col_dict, cat):
    # Return the column of a category; for merged categories ("MERGED")
    # the columns of the sub-categories are concatenated only for the
    # variable being plotted, so the memory requirements do not increase
    sub_cats = cat.split(MERGE_SEP)
    if len(sub_cats) == 1:
        return col_dict[cat]
    return np.concatenate([col_dict[sub_cat] for sub_cat in sub_cats])


def find_jagged_collections(columns):
    # Find the jagged collections (usually the jet collections) among the columns
    # of a category. Two formats are supported:
    # - flattened (coffea columns): <coll>_<var> of length n_events*N plus <coll>_N
    # - split (parquet): <coll>_<var>_<idx>, one column per object index
    # Returns {collection: ("flat", var_column) or ("split", [var_column_0, ...])}
    collections = {}
    split_cols = {}
    for c in columns:
        m = re.match(r"^(.+)_(\d+)$", c)
        if m and "_" in m.group(1):
            split_cols.setdefault(m.group(1), []).append((int(m.group(2)), c))
    for base, items in split_cols.items():
        coll = base.split("_")[0]
        # skip the event-level multi-dimensional columns (e.g. the spread weights)
        if (
            coll in collections
            or coll == "events"
            or WEIGHT_COLUMN in base
            or "score" in base
        ):
            continue
        collections[coll] = ("split", [c for _, c in sorted(items)])

    for c in columns:
        if not c.endswith("_N") or c[:-2] in collections:
            continue
        coll = c[:-2]
        var = next((v for v in columns if v.startswith(f"{coll}_") and v != c), None)
        if var is not None:
            collections[coll] = ("flat", var)
    return collections


def count_objects(cat_columns, coll, kind, cols):
    # Number of non-None (i.e. not NaN and not PAD_VALUE) objects per event
    def is_valid(x):
        return (x == x) & (x != PAD_VALUE)

    if kind == "flat":
        n_stored = cat_columns[f"{coll}_N"]
        col = cat_columns[cols]
        N = n_stored[0] if len(n_stored) else 0
        if len(col) == len(n_stored) * N and (n_stored == N).all():
            # padded collection: count the valid objects in each event
            return is_valid(col.reshape(-1, N)).sum(axis=1).astype(np.int64)
        # not padded: the stored size is already the number of objects
        return np.asarray(n_stored, dtype=np.int64)

    n_obj = np.zeros(len(cat_columns[cols[0]]), dtype=np.int64)
    for c in cols:
        n_obj += is_valid(cat_columns[c])
    return n_obj


def plot_single_var_from_columns(
    var,
    col_dict,
    weight_dict,
    cats_name,
    cat_lists,
    dir_cat,
    chi_squared,
    color_list,
    lumi,
    era_string,
):
    # Returns (var, {category: chi2 results}) with the chi2 of each histogram
    # w.r.t. the reference one (empty if the chi2 is not computed)
    histos_spread = []
    # plot name -> category name (to map the chi2 results back to the categories)
    plot_name_to_cat = {}

    for k, cat_list in enumerate(cat_lists):
        hist_1d_dict = {}
        for i, cat in enumerate(cat_list):

            if "SPREAD" in cats_name:
                if "SPREAD" in cat and i == 1:
                    cat_plot_name = plot_regions_names(cat, " (k-folds)")
                elif "SPREAD" in cat:
                    cat_plot_name = cat
                else:
                    cat_plot_name = plot_regions_names(cat, " (mean weight per event)")
                cat_plot_name_alt = plot_regions_names(cat, " (median per bin)")
            else:
                if "MC" in cat:
                    kl = (
                        os.path.basename(inputfiles_mc[0])
                        .split("kl-")[-1]
                        .split("_")[0]
                        .replace("p", ".")
                    )
                    namesuffix = r" ($\kappa_\lambda$=" + kl + ")"
                else:
                    namesuffix = ""
                cat_plot_name = get_cat_plot_name(cat, cats_name, namesuffix)

            weights_den = get_merged(weight_dict, cat)
            weights_num = get_merged(weight_dict, cat_list[0])

            col_den = get_merged(col_dict, cat)
            col_num = get_merged(col_dict, cat_list[0])

            # remove padded values
            noninf_den = np.abs(weights_den) < np.inf
            noninf_num = np.abs(weights_num) < np.inf
            mask_den = (col_den != PAD_VALUE) & noninf_den & np.isfinite(col_den)
            mask_num = (col_num != PAD_VALUE) & noninf_num & np.isfinite(col_num)
            weights_den = weights_den[mask_den]
            weights_num = weights_num[mask_num]
            col_den = col_den[mask_den]
            col_num = col_num[mask_num]

            ### This is a bad workaround for the case where a few weights are Nan or very high.
            if args.mask_large_weights is not None:
                bad_weights = np.isnan(weights_den) | (
                    weights_den > args.mask_large_weights
                )
                weights_den = weights_den[~bad_weights]
                col_den = col_den[~bad_weights]

            # fix the bins and range
            if "score" in var and CONST_SIG_BINNING:
                bins = (
                    CONSTANT_SIGNAL_BINS
                    if "blind" not in cat
                    else CONSTANT_SIGNAL_BLIND_BINS
                )
            elif (
                np.issubdtype(col_num.dtype, np.integer)
                and len(col_num)
                and int(col_num.max()) - int(col_num.min()) < MAX_INTEGER_BINS
            ):
                # this is a categorical variable, use the number of bins
                # (integers with a large range, e.g. the event number, use the float binning)
                bins = np.arange(
                    col_num.min() - 0.5,
                    col_num.max() + 1.5,
                    1,
                )
            else:
                # compute the range of the 4b category considering the 0.1% and 99.9% quantile
                if i == 0:
                    range_4b = tuple(np.quantile(col_den, [0.001, 0.999]))
                    # degenerate range (e.g. constant column): widen it to get valid bins
                    if not range_4b[1] > range_4b[0]:
                        print(
                            f"WARNING: degenerate range {range_4b} for {var} in {cat}, widening it"
                        )
                        range_4b = (range_4b[0] - 0.5, range_4b[0] + 0.5)

                mask_num_range4b = (col_num >= range_4b[0]) & (col_num <= range_4b[1])
                weights_num = weights_num[mask_num_range4b]
                col_num = col_num[mask_num_range4b]

                mask_den_range4b = (col_den >= range_4b[0]) & (col_den <= range_4b[1])
                weights_den = weights_den[mask_den_range4b]
                col_den = col_den[mask_den_range4b]

                bins = np.linspace(range_4b[0], range_4b[1], NUMBER_OF_BINS + 1)

                if ARCTANH_BINS:
                    # transform the bins to arctanh space
                    bins = np.arctanh(np.linspace(-0.1, 0.999, NUMBER_OF_BINS + 1))

            if "TRANSFORM" in var:
                bins = np.linspace(bins[0], bins[-1], NUMBER_OF_BINS + 1)

            # normalisation, computed with the events inside the histogram bins
            # (the ones that are plotted and compared)
            # WARNING: the weights are different for the additional jets because
            # the number of events is different since it's computed after the masking of the PAD_VALUE
            in_bins_den = (col_den >= bins[0]) & (col_den < bins[-1])
            in_bins_num = (col_num >= bins[0]) & (col_num < bins[-1])
            if args.normalisation == "num_events":
                norm_factor_den = in_bins_num.sum() / in_bins_den.sum()
            elif args.normalisation == "sum_weights":
                norm_factor_den = (
                    weights_num[in_bins_num].sum() / weights_den[in_bins_den].sum()
                )
            elif args.normalisation == "density":
                norm_factor_den = 1 / weights_den[in_bins_den].sum()
            else:
                raise ValueError(
                    f"Unknown normalisation type {args.normalisation}. Use num_events or sum_weights"
                )

            print(
                f"Plotting from columns {var} for {cat} with norm {norm_factor_den} and weights sum {weights_den.sum()}"
            )

            # normalize the weights
            weights_den = weights_den * norm_factor_den

            histo = Hist.new.Var(bins, name=var, flow=False).Weight()
            histo.fill(col_den, weight=weights_den)

            # Store into dict expected by cms_plotter
            if "SPREAD" in cats_name:
                # spread histograms
                if i == 0:
                    legend_name_ratio = r"$\pm \sigma_{stat}$"
                else:
                    legend_name_ratio = None
                histos_spread.append(histo)
                style_dict = {
                    "is_reference": (i == 0),
                    "histtype": "errorbar" if i == 0 else "step",
                    "histtype_ratio": "step",
                    "color": color_list[k][i][0],
                    "appear_in_legend": True if i < 2 else False,
                    "appear_in_legend_ratio": True if i < 1 else False,
                    "legend_name_ratio": legend_name_ratio,
                    "edges_ratio": False,
                    "plot_errors": True if i == 0 else False,
                    "linewidth": 1,
                }
            else:
                if len(color_list[k][i]) > 1:
                    style_dict = {
                        "is_reference": (i == 0),
                        "histtype": "fill",
                        "edgecolor": color_list[k][i][0],
                        "facecolor": color_list[k][i][1],
                    }
                else:
                    style_dict = {
                        "is_reference": (i == 0),
                        "histtype": "errorbar" if i == 0 else "step",
                        "color": color_list[k][i][0],
                    }
                # pull only for the postW (morphed) histograms, not for the preW ones
                style_dict["plot_pull"] = "preW" not in cat

            hist_1d_dict[cat_plot_name] = {
                "data": histo,
                "style": style_dict,
            }
            plot_name_to_cat[cat_plot_name] = cat

            del col_den, col_num

    if "SPREAD" in cats_name:
        # plot the median of the spread
        hist_1d_dict = get_median_hist(
            hist_1d_dict.copy(),
            histos_spread,
            bins,
            var,
            k,
            color_list,
            cat_plot_name_alt,
        )

        # plot the 16th and 84th percentiles of the spread
        hist_1d_ratio_dict = get_median_quantiles(
            hist_1d_dict, histos_spread, bins, var, k, color_list
        )

        p = (
            HEPPlotter(debug=DEBUG)
            .set_plot_config(
                lumitext=f"{era_string}, {lumi}" + r" $fb^{-1}$, (13.6 TeV)",
                cmstext=args.cmstext,
                figsize=[13, 13],
            )
            .set_output(os.path.join(dir_cat, f"{var}"))
            .set_labels(
                var.replace("Run2", ""),
                "Events",
            )
            .set_options(
                y_log=log_scale,
                reference_to_den=False,
                legend_ratio=True,
                set_ylim=False,
                set_ylim_ratio=0.5,
            )
            .set_data(hist_1d_dict, plot_type="1d")
            .add_ratio_hists(hist_1d_ratio_dict)
        )

    else:
        p = (
            HEPPlotter(debug=DEBUG)
            .set_plot_config(
                lumitext=f"{era_string}, {lumi}" + r" $fb^{-1}$, (13.6 TeV)",
                cmstext=args.cmstext,
                figsize=[13, 13],
            )
            .set_output(os.path.join(dir_cat, f"{var}"))
            .set_labels(
                var.replace("Run2", ""),
                "Events",
                ratio_label="Data/Pred." if not "DATAMC" in cats_name else "Bkg/Sig",
            )
            .set_options(
                y_log=log_scale, reference_to_den=False, set_ylim_ratio=0.5, pull=True
            )
            .set_data(hist_1d_dict, plot_type="1d")
        )
        if chi_squared:
            p = p.add_chi_square()

    p.run()

    chi2_results = {
        plot_name_to_cat.get(name, name): res
        for name, res in p.chi_square_results.items()
    }
    return var, chi2_results


def plot_chi2_summary(chi2_cat, cats_name, lumi, era_string):
    # Bar plot of the p-value of the chi2 (w.r.t. the reference 4b histogram) of the
    # preW (red) and postW (blue) histograms for all the variables of a category.
    # The values printed on the bars are green if p-value >= PVALUE_THRESHOLD, black otherwise.
    # p-values below PVALUE_FLOOR are drawn at PVALUE_FLOOR (exact values in the json).
    # chi2_cat: {var: {category: {"chi2", "ndof", "chi2_ndof", "pvalue"}}}
    series = {
        "preW": {"key": "preW", "style": {"color": color_list_orig[0][2][0]}},
        "postW": {
            "key": "postW",
            "style": {
                "edgecolor": color_list_orig[0][1][0],
                "color": color_list_orig[0][1][1],
            },
        },
    }
    variables, values = [], {s: [] for s in series}
    # legend labels: same region names as in the single histogram plots (e.g. "2b CR preW")
    labels = {}
    for var, res in chi2_cat.items():
        cats = {
            s: next((cat for cat in res if props["key"] in cat), None)
            for s, props in series.items()
        }
        vals = {s: res[cat]["pvalue"] if cat else None for s, cat in cats.items()}
        for s, cat in cats.items():
            if cat and s not in labels:
                labels[s] = get_cat_plot_name(cat, cats_name)
        if any(v is None or not np.isfinite(v) for v in vals.values()):
            print(f"WARNING: chi2 of preW/postW missing for {var} in {cats_name}")
            continue
        variables.append(var)
        for s in series:
            values[s].append(max(vals[s], PVALUE_FLOOR))
    if not variables:
        return

    series_dict = {
        s: {
            "data": {"categories": variables, "values": values[s]},
            "style": {**props["style"], "label": labels.get(s, s)},
        }
        for s, props in series.items()
    }
    all_values = np.array(values["preW"] + values["postW"])
    ymin = all_values.min() / 10

    def label_fmt(v):
        return f"<{PVALUE_FLOOR:.0e}" if v <= PVALUE_FLOOR else f"{v:.2g}"

    def label_color(v):
        return "green" if v >= PVALUE_THRESHOLD else "black"

    (
        HEPPlotter(debug=DEBUG)
        .set_plot_config(
            lumitext=f"{era_string}, {lumi}" + r" $fb^{-1}$, (13.6 TeV)",
            cmstext=args.cmstext,
            # very wide figure: usually there are ~50 variables
            figsize=[max(20, 0.8 * len(variables)), 20],
        )
        .set_output(os.path.join(outputdir, f"chi2_pvalue_{cats_name}"))
        .set_labels(
            "",
            r"p-value of $\chi^2$ (vs reference)",
            rotate_xticks=True,
            xtick_fontsize=18,
        )
        .set_options(
            y_log=True,
            # room above p=1 for the rotated labels and the legend
            ylim_top_value=100,
            ylim_bottom_value=ymin,
            legend_loc="upper right",
            categorical_label_scale=1,
            categorical_label_fmt=label_fmt,
            categorical_label_color=label_color,
            categorical_label_fontsize=12,
            categorical_label_rotation=90,
        )
        .set_data(series_dict, plot_type="categorical")
        .add_line(
            orientation="h",
            y=PVALUE_THRESHOLD,
            color="green",
            linestyle="--",
            linewidth=2,
            label=f"p-value = {PVALUE_THRESHOLD:g}",
        )
        .run()
    )


def main(cat_cols, lumi, era_string):

    print(f"CATEGORIES ARE:")
    print(cat_dict)
    cat_col_DATA = cat_cols[0]
    cat_col_MC = cat_cols[1]

    col_dict = {}
    chi2_dict = {}
    for cats_name, cat_lists in cat_dict.items():
        plot_categories = False
        cat_lists_final = []
        # variables not found in at least one region: they are skipped
        missing_vars = set()
        for cat_list in cat_lists:
            print(f"categories being analysed {cats_name}", cat_list)
            if args.spread:
                if "SPREAD" not in cats_name:
                    continue

            chi_squared = True
            color_list = color_list_orig
            if "Run2SPANet" in cats_name:
                chi_squared = False
                color_list = color_list_alt
            if "DATAMC" in cats_name:
                chi_squared = False
                color_list = color_list_DATAMC
            if "SPREAD" in cats_name:
                chi_squared = False
                color_list = color_list_spread

            # check if the categories are in the accumulator
            # merged categories ("MERGED") are split in their sub-categories
            sub_cat_list = [
                sub_cat for cat in cat_list for sub_cat in cat.split(MERGE_SEP)
            ]
            try:
                for cat in sub_cat_list:
                    cat_col_DATA[cat.replace("_MC", "").replace("_SPREAD", "")]
            except KeyError:
                print(
                    f"KeyError: {cat} not in {cat_col_DATA.keys()}, skipping {cats_name}"
                )
                continue

            if "SPREAD" in cats_name:
                vars_tot = list(cat_col_DATA[cat_list[0]].keys())
                vars_tot = [v for v in vars_tot if "score" in v or v == WEIGHT_COLUMN]
            else:
                vars_tot = list(cat_col_DATA[cat_list[1].split(MERGE_SEP)[0]].keys())
                vars_tot = [v for v in vars_tot if "year" not in v]

            if args.test:
                # vars_tot = vars_tot[:3]
                # vars_tot=[v for v in vars_tot if "prob" in v or "weight" in v]
                vars_tot = [
                    v
                    for v in vars_tot
                    if any(test_var in v for test_var in VARIABLES_TEST)
                ]

            print("vars_tot", vars_tot)

            vars_to_plot = []

            for v in vars_tot:
                var_name = v.replace("Run2", "")
                if "_N" in v:
                    continue
                v_pref = v.split("_")[0]
                if v_pref + "_N" in vars_tot:
                    N = cat_col_DATA[sub_cat_list[0]][v_pref + "_N"][0]
                    try:
                        assert (cat_col_DATA[sub_cat_list[0]][v_pref + "_N"] == N).all()
                    except AssertionError:
                        print(
                            f"WARNING: Variables {v_pref} have different N values: {cat_col_DATA[sub_cat_list[0]][v_pref + '_N']}. Skipping..."
                        )
                        # skip the variable
                        continue

                    for idx in range(N):
                        if f"{var_name}_{idx}" not in col_dict:
                            col_dict[f"{var_name}_{idx}"] = {}
                        vars_to_plot.append(f"{var_name}_{idx}")
                        for cat in sub_cat_list:
                            if "SPREAD" in cat:
                                continue
                            if cat in col_dict[f"{var_name}_{idx}"]:
                                continue
                            if "MC" in cat:
                                cat_col = cat_col_MC
                            else:
                                cat_col = cat_col_DATA

                            print(v, cat)
                            try:
                                col_dict[f"{var_name}_{idx}"][cat] = cat_col[
                                    cat.replace("_MC", "")
                                ][v][
                                    np.arange(len(cat_col[cat.replace("_MC", "")][v]))
                                    % N
                                    == idx
                                ]
                            except KeyError:
                                try:
                                    col_dict[f"{var_name}_{idx}"][cat] = cat_col[
                                        cat.replace("_MC", "")
                                    ][var_name][
                                        np.arange(
                                            len(
                                                cat_col[cat.replace("_MC", "")][
                                                    var_name
                                                ]
                                            )
                                        )
                                        % N
                                        == idx
                                    ]
                                except KeyError:
                                    print(
                                        f"WARNING: variable {v} not found in region {cat}. Skipping..."
                                    )
                                    missing_vars.add(f"{var_name}_{idx}")
                                    break
                else:
                    if var_name not in col_dict:
                        col_dict[var_name] = {}
                    if v != WEIGHT_COLUMN:
                        vars_to_plot.append(var_name)
                    for cat in sub_cat_list:
                        if "SPREAD" in cat:
                            continue
                        if cat in col_dict[var_name]:
                            continue
                        if "MC" in cat:
                            if "morph" in v:
                                continue
                            cat_col = cat_col_MC
                        else:
                            cat_col = cat_col_DATA

                        # swap the dict keys
                        print(v, cat)
                        try:
                            col_dict[var_name][cat] = cat_col[cat.replace("_MC", "")][v]
                        except KeyError:
                            try:
                                col_dict[var_name][cat] = cat_col[
                                    cat.replace("_MC", "")
                                ][var_name]
                            except KeyError:
                                print(
                                    f"WARNING: variable {v} not found in region {cat}. Skipping..."
                                )
                                missing_vars.add(var_name)
                                break

            # number of objects of each jagged collection (e.g. jets), computed
            # by counting the non-None objects in each event (also if <coll>_N is stored)
            if "SPREAD" not in cats_name:
                for cat in sub_cat_list:
                    cat_col = cat_col_MC if "MC" in cat else cat_col_DATA
                    cat_columns = cat_col[cat.replace("_MC", "")]
                    for coll, (kind, cols) in find_jagged_collections(
                        list(cat_columns.keys())
                    ).items():
                        var_n = f"N_{coll.replace('Run2', '')}"
                        if args.test and not any(t in var_n for t in VARIABLES_TEST):
                            continue
                        if var_n not in col_dict:
                            col_dict[var_n] = {}
                        if var_n not in vars_to_plot:
                            vars_to_plot.append(var_n)
                        if cat not in col_dict[var_n]:
                            col_dict[var_n][cat] = count_objects(
                                cat_columns, coll, kind, cols
                            )
                # collections not present in all the regions are skipped
                for var_n in [v for v in vars_to_plot if v.startswith("N_")]:
                    if any(cat not in col_dict[var_n] for cat in sub_cat_list):
                        print(
                            f"WARNING: variable {var_n} not found in all regions {sub_cat_list}. Skipping..."
                        )
                        missing_vars.add(var_n)

            cat_list_final = cat_list.copy()

            # compute the DNN score if onnx model is given
            if args.onnx_model:
                v = f"events_sig_bkg_dnn_score"  # {'Run2' if args.run2 else ''}"
                if not v in col_dict.keys():
                    col_dict[v] = {}
                if not v in vars_to_plot:
                    vars_to_plot.append(v)

                for cat in sub_cat_list:
                    if "SPREAD" in cat:
                        continue
                    if not cat in col_dict[v].keys():
                        col_dict[v][cat] = {}
                    else:
                        continue
                    input_variables_array = []
                    for input_var in dnn_input_list:
                        input_variables_array.append(
                            np.array(
                                col_dict[input_var.replace("Run2", "")][cat],
                                dtype=np.float32,
                            )
                        )
                    input_variables_array = np.stack(input_variables_array, axis=-1)
                    inputs_complete = {input_name_SIG_BKG_DNN[0]: input_variables_array}
                    print("inputs_complete", inputs_complete)
                    outputs = model_session_SIG_BKG_DNN.run(
                        output_name_SIG_BKG_DNN, inputs_complete
                    )
                    # print("events_sig_bkg_dnn_score", col_dict["events_sig_bkg_dnn_score"][cat])
                    col_dict[v][cat] = outputs[0][:, -1]
                    print("outputs", cat, outputs[0].shape, outputs[0])
                    del input_variables_array, inputs_complete, outputs

            # if args.run2:
            #     var_SPREAD = "events_bkg_morphing_spread_dnn_weightsRun2"
            # else:
            var_SPREAD = "events_bkg_morphing_spread_dnn_weights"

            try:
                for cat in cat_list:
                    if "SPREAD" in cat:
                        for i in range(len(col_dict[var_SPREAD][cat_list_final[0]][0])):
                            for v in vars_tot:
                                if "score" in v:
                                    col_dict[v.replace("Run2", "")][f"{cat}_{i}"] = (
                                        col_dict[v][cat_list_final[0]]
                                    )

                            col_dict[WEIGHT_KEY][f"{cat}_{i}"] = col_dict[var_SPREAD][
                                cat_list_final[0]
                            ][:, i]

                            cat_list_final.append(f"{cat}_{i}")

                            if cat in cat_list_final:
                                # remove the original cat
                                cat_list_final.remove(cat)
                # col_dict[var_SPREAD]
            except KeyError:
                print(f"{var_SPREAD} not in {col_dict.keys()}, skipping")
                continue

            dir_cat = f"{outputdir}/{cats_name}_columns"
            if not os.path.exists(dir_cat):
                os.makedirs(dir_cat)

            vars_to_plot += [f"{v}_TRANSFORM" for v in vars_to_plot if "score" in v]

            cat_lists_final.append(cat_list_final)

            plot_categories = True

        if plot_categories:
            if missing_vars:
                print(f"WARNING: skipping variables missing in some region: {missing_vars}")
            vars_to_plot = [
                v
                for v in vars_to_plot
                if v.replace("_TRANSFORM", "") not in missing_vars
            ]
            if args.workers > 1:
                with Pool(args.workers) as p:
                    results = p.starmap(
                        plot_single_var_from_columns,
                        [
                            (
                                var,
                                col_dict[var.replace("_TRANSFORM", "")],
                                col_dict[WEIGHT_KEY],
                                cats_name,
                                cat_lists_final,
                                dir_cat,
                                chi_squared,
                                color_list,
                                lumi,
                                era_string,
                            )
                            for var in vars_to_plot
                        ],
                    )
            else:
                results = [
                    plot_single_var_from_columns(
                        var,
                        col_dict[var.replace("_TRANSFORM", "")],
                        col_dict[WEIGHT_KEY],
                        cats_name,
                        cat_lists_final,
                        dir_cat,
                        chi_squared,
                        color_list,
                        lumi,
                        era_string,
                    )
                    for var in vars_to_plot
                ]

            # chi2 of the distributions: summary plot of preW vs postW for each category
            chi2_cat = {var: res for var, res in results if res}
            if chi2_cat:
                chi2_dict[cats_name] = chi2_cat
                plot_chi2_summary(chi2_cat, cats_name, lumi, era_string)

    # save the chi2 values of all the distributions:
    # {category group: {variable: {region: {chi2, ndof, chi2_ndof, pvalue}}}}
    if chi2_dict:
        chi2_file = os.path.join(outputdir, "chi2_values.json")
        with open(chi2_file, "w") as f:
            json.dump(chi2_dict, f, indent=2)
        print(f"Chi2 values saved in {chi2_file}")


if __name__ == "__main__":

    lumi, era_string = get_era_lumi(total_datasets_list)

    # plot the weights
    for category in cat_col_data.keys():
        if WEIGHT_COLUMN not in cat_col_data[category]:
            print(
                f"WARNING: weight column {WEIGHT_COLUMN} not found in category {category}, using weight 1"
            )
            n_events = len(next(iter(cat_col_data[category].values())))
            # store it so that the histograms of this category are also filled with weight 1
            cat_col_data[category][WEIGHT_COLUMN] = np.ones(n_events)
        weights = cat_col_data[category][WEIGHT_COLUMN]
        if np.any(weights >= np.inf):
            print("Found infinite values in weights")
        weights = weights[weights < np.inf]
        if "postW" in category:
            plot_weights([weights], category, lumi, era_string)

    # plot the weights of the merged postW categories
    merged_cats = {
        cat
        for cat_lists in cat_dict.values()
        for cat_list in cat_lists
        for cat in cat_list
        if MERGE_SEP in cat
        and "postW" in cat
        and all(c in cat_col_data for c in cat.split(MERGE_SEP))
    }
    for cat in merged_cats:
        weights = get_merged(
            {c: cat_col_data[c][WEIGHT_COLUMN] for c in cat.split(MERGE_SEP)}, cat
        )
        plot_weights([weights[weights < np.inf]], cat, lumi, era_string)

    # table with the number of events in each region
    print_event_counts(cat_col_data, "DATA", outputdir, WEIGHT_COLUMN)
    if cat_col_mc is not None:
        print_event_counts(cat_col_mc, "MC", outputdir, WEIGHT_COLUMN)

    main([cat_col_data, cat_col_mc], lumi, era_string)

    print(f"\nPlots saved in {outputdir}")
