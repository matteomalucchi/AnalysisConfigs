import os
import re
import sys
import json
import importlib.util
import fnmatch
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
from utils_configs.plot.plot_utils import (
    plot_regions_names,
    print_event_counts,
    get_morphing_closure_categories,
)
from utils_configs.plot.args_plot import args

from utils_configs.plot.HEPPlotter import HEPPlotter

if not args.output:
    if not args.test:
        args.output = "plots_morphing_closure"
    else:
        args.output = "test_morphing_closure"

if args.mc_mode != "data" and not args.input_mc:
    sys.exit(f"--mc-mode {args.mc_mode} needs the MC samples (-im)")

NUMBER_OF_BINS = 20
# integer variables with a range smaller than this get one bin per value,
# otherwise they are binned like floats (avoids e.g. one bin per event number)
MAX_INTEGER_BINS = 200
PAD_VALUE = -999
# Variables containing this string are treated as scores: constant signal binning
# (with MC), blinding in the SR and s/sqrt(b)
SCORE_STRING = "score"
# fraction of the bins of the score (highest values) blinded in the SR (unless --unblind)
BLINDED_SIGNAL_FRACTION = 0.2
# chi2 p-value summary plot: threshold line (labels green above, black below)
# and minimum p-value drawn (smaller values are shown as "<PVALUE_FLOOR")
PVALUE_THRESHOLD = 0.05
PVALUE_FLOOR = 1e-10
# Column used as weight to fill the data histograms (set with --weight-column)
WEIGHT_COLUMN = args.weight_column
# key in col_dict (variable names are stored without the "Run2" suffix)
WEIGHT_KEY = WEIGHT_COLUMN.replace("Run2", "")
# Column used as weight of the MC samples
MC_WEIGHT_COLUMN = "weight"
# Full luminosity (fb^-1) of the data-taking periods of the MC samples, identified
# from the dataset names. The MC weights are normalised to the luminosity of their
# period, so they are rescaled by (data lumi) / (lumi of the MC periods): e.g. if only
# some eras of a period are used in data
MC_PERIOD_LUMI = {
    "2022_preEE": 4.95 + 2.92,
    "2022_postEE": 5.79 + 17.6 + 2.88,
    "2023_preBPix": 4.43 + 1.28 + 1.57 + 10.68,
    "2023_postBPix": 7.83 + 1.67,
    "2024": 7.26 + 7.98 + 11.42 + 28.04 + 38.07 + 5.49 + 11.56,
}
VARIABLES_TEST = ["score", "HH_mass", "HiggsLeading", WEIGHT_COLUMN]
DEBUG = args.test
# In test mode (--test) only the first TEST_MAX_EVENTS events of each category are kept,
# and only the first TEST_MAX_PARQUET_FILES parquet files per category are read
TEST_MAX_EVENTS = 10_000
TEST_MAX_PARQUET_FILES = 1

input_dir = os.path.dirname(args.input_data[0])
log_scale = not args.linear
outputdir = args.output

# Separator of the categories merged in a "MERGED" entry
MERGE_SEP = "+"
# Separator between the category and the index of the MC sample in the keys of
# the MC categories (e.g. "4b_signal_region@MC0")
MC_SEP = "@MC"

# {region name: [4b category, 2b postW category, 2b preW category]}
# The first category is the reference in the ratio
cat_dict = get_morphing_closure_categories(args, MERGE_SEP)

COLOR_DATA = "black"
COLOR_POSTW = ("blue", "dodgerblue")
COLOR_PREW = "red"
COLOR_MC = ["green", "darkorange", "purple", "magenta", "cyan", "brown", "olive"]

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
ONNX_SCORE = "events_sig_bkg_dnn_score"

## Variables to plot (--plot-variables), two formats:
## - <python_file>:<dict_name>: dictionary in the format of dnn_input_variables.py,
##   column names as in get_DNN_input_list (e.g. "HiggsLeading_pt",
##   "JetGoodFromHiggsOrdered_pt_0"). A collection without index selects all its objects
## - comma separated patterns (e.g. "*pt*,HH_mass,N_*"): a variable is plotted if its
##   name (without "Run2", e.g. "JetGood_pt_0", "N_JetGood") fully matches one of them,
##   either as a regex or as a shell-like wildcard (fnmatch)
# max number of objects of a collection checked when selecting the columns to read
# with the patterns (the flattened columns "<coll>_<var>" give "<coll>_<var>_<idx>")
MAX_COLLECTION_SIZE = 20
selected_vars = None
selected_patterns = None
# columns needed for the DNN score (read, but plotted only if selected)
dnn_vars = (
    set(v.replace("Run2", "") for v in dnn_input_list) if args.onnx_model else set()
)
if args.plot_variables:
    vars_file, _, vars_dict = args.plot_variables.rpartition(":")
    if vars_file.endswith(".py"):
        spec = importlib.util.spec_from_file_location("variables_module", vars_file)
        variables_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(variables_module)
        selected_vars = set(
            get_DNN_input_list(args.run2, getattr(variables_module, vars_dict))
        )
        print(f"Variables to plot: {selected_vars}")
        # collections without index (e.g. "JetGood_pt") or with index (e.g. "JetGood_pt_0")
        selected_vars_base = {re.sub(r"_\d+$", "", v) for v in selected_vars}
    else:
        selected_patterns = []
        for pattern in args.plot_variables.split(","):
            pattern = pattern.strip()
            if not pattern:
                continue
            try:
                regex = re.compile(pattern)
            except re.error:
                regex = None  # e.g. "*pt*": only used as a wildcard
            selected_patterns.append((pattern, regex))
        print(f"Patterns of the variables to plot: {[p for p, _ in selected_patterns]}")


def match_patterns(var_name):
    # True if var_name fully matches one of the --plot-variables patterns
    # (as a regex or as a shell-like wildcard)
    return any(
        (regex is not None and regex.fullmatch(var_name))
        or fnmatch.fnmatchcase(var_name, pattern)
        for pattern, regex in selected_patterns
    )


def is_selected(var_name):
    # True if the variable is in --plot-variables (or no selection is given).
    # With a dictionary, a collection without index (e.g. "JetGood_pt") selects all its objects
    if selected_patterns is not None:
        return match_patterns(var_name)
    if selected_vars is None:
        return True
    return var_name in selected_vars or re.sub(r"_\d+$", "", var_name) in selected_vars


def keep_column(column):
    # columns to read from the files: the selected ones, the inputs of the DNN,
    # the weights and the sizes of the collections (<coll>_N)
    if selected_vars is None and selected_patterns is None:
        return True
    name = column.replace("Run2", "")
    if (
        name in dnn_vars
        or re.sub(r"_\d+$", "", name) in dnn_vars
        or name.endswith("_N")
        or column in [WEIGHT_COLUMN, MC_WEIGHT_COLUMN]
    ):
        return True
    if selected_patterns is not None:
        # flattened collections ("<coll>_<var>") are plotted as "<coll>_<var>_<idx>";
        # a selected N_<coll> needs the columns of the collection
        return (
            match_patterns(name)
            or any(match_patterns(f"{name}_{i}") for i in range(MAX_COLLECTION_SIZE))
            or match_patterns(f"N_{name.split('_')[0]}")
        )
    return (
        is_selected(name)
        or name in selected_vars_base
        or re.sub(r"_\d+$", "", name) in selected_vars_base
    )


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
    sub_cat
    for cat_list in cat_dict.values()
    for cat in cat_list
    for sub_cat in cat.split(MERGE_SEP)
}
max_num_parquet_files = TEST_MAX_PARQUET_FILES if args.test else None
max_events = TEST_MAX_EVENTS if args.test else None

cat_col_data, total_datasets_list = get_columns_from_files(
    inputfiles,
    "nominal",
    lambda x: "prov" not in x
    and "events_sigma" not in x
    and "era" not in x
    and keep_column(x),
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

## Load the MC samples: one sample per -im file, read in the 4b categories
cat_col_mc_list = []
mc_labels = []
# lumi of the periods of each MC sample (see MC_PERIOD_LUMI)
mc_period_lumis = []
if args.mc_mode != "data":
    if args.mc_labels and len(args.mc_labels) != len(args.input_mc):
        sys.exit("--mc-labels must have one label per -im file")
    mc_categories = {
        sub_cat for cat_list in cat_dict.values() for sub_cat in cat_list[0].split(MERGE_SEP)
    }
    for j, inputfile_mc in enumerate(args.input_mc):
        cat_col_mc, datasets_mc = get_columns_from_files(
            [inputfile_mc],
            "nominal",
            lambda x: "prov" not in x and "era" not in x and keep_column(x),
            debug=False,
            novars=args.novars,
            max_num_parquet_files=max_num_parquet_files,
            max_events=max_events,
            filter_mixed=args.mixed,
            categories=mc_categories,
            float32=True,
        )
        cat_col_mc_list.append(cat_col_mc)
        mc_periods = {
            period
            for dataset in datasets_mc
            for period in MC_PERIOD_LUMI
            if period in dataset
        }
        if mc_periods:
            mc_period_lumis.append(sum(MC_PERIOD_LUMI[period] for period in mc_periods))
        else:
            print(
                f"WARNING: period of the MC datasets {datasets_mc} not identified, the MC weights are not rescaled"
            )
            mc_period_lumis.append(None)
        print(f"MC {inputfile_mc}: periods {mc_periods}, lumi {mc_period_lumis[-1]}")
        if args.mc_labels:
            mc_labels.append(args.mc_labels[j])
        elif "kl-" in os.path.basename(inputfile_mc):
            kl = (
                os.path.basename(inputfile_mc)
                .split("kl-")[-1]
                .split("_")[0]
                .replace("p", ".")
            )
            mc_labels.append(r"HH ($\kappa_\lambda$=" + kl + ")")
        else:
            mc_labels.append(os.path.basename(inputfile_mc).replace(".coffea", ""))
    print(f"MC samples: {mc_labels}")


def mc_key(cat, j):
    # key of the category cat of the MC sample j (works also for merged categories)
    return MERGE_SEP.join(f"{c}{MC_SEP}{j}" for c in cat.split(MERGE_SEP))


def get_cat_columns(sub_key):
    # columns of a (not merged) data or MC category
    if MC_SEP in sub_key:
        cat, j = sub_key.split(MC_SEP)
        return cat_col_mc_list[int(j)][cat]
    return cat_col_data[sub_key]


def is_score(var):
    # True if the variable is a score (see SCORE_STRING)
    return SCORE_STRING in var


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


def format_yield(n_events):
    # weighted number of events shown in the legend
    return f"{n_events:,.0f}" if abs(n_events) >= 100 else f"{n_events:.3g}"


def get_cat_plot_name(cat, cats_name, namesuffix=""):
    # Legend name of a category (e.g. "2b CR preW"), used in the single histogram
    # plots and in the chi2 p-value summary plot
    if MC_SEP in cat:
        return mc_labels[int(cat.split(MERGE_SEP)[0].split(MC_SEP)[1])]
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


def clean_weights(weights):
    # weights used for the normalisation: finite and below --mask-large-weights
    weights = weights[np.isfinite(weights)]
    if args.mask_large_weights is not None:
        weights = weights[weights <= args.mask_large_weights]
    return weights


def get_cr_norm_factors(cats_name, cat_list):
    # --norm-mode cr: factors to scale the 2b (postW and preW) data to the 4b data,
    # computed inclusively on the whole categories of the CR (all the events, no
    # binning) and used also in the SR. Returns {category: factor}
    cr_name = cats_name.replace("SR", "CR")
    if cr_name not in cat_dict:
        print(f"WARNING: no CR found for {cats_name}, using its own categories")
        cr_name = cats_name
    cr_cat_list = cat_dict[cr_name]
    weights = [
        clean_weights(
            np.concatenate([cat_col_data[c][WEIGHT_COLUMN] for c in cat.split(MERGE_SEP)])
        )
        for cat in cr_cat_list
    ]
    if args.normalisation == "num_events":
        factors = [len(weights[0]) / len(w) for w in weights[1:]]
    else:
        factors = [weights[0].sum() / w.sum() for w in weights[1:]]
    # the categories of this region get the factors of the CR (same position)
    norm_factors = dict(zip(cat_list[1:], factors))
    print(f"Normalisation factors of {cats_name} from {cr_name}: {norm_factors}")
    return norm_factors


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


def compute_sob(s_hist, b_hist):
    # Binwise s/sqrt(b), with s the MC (signal) and b the 2b morphed data
    s = s_hist.values()
    b = b_hist.values()
    s_err = np.sqrt(s_hist.variances())
    b_err = np.sqrt(b_hist.variances())

    # bins without background are skipped (s/sqrt(b) = 0)
    b_pos = np.where(b > 0, b, np.inf)
    sob_list = s / np.sqrt(b_pos)
    sob = np.sqrt(np.sum(sob_list**2))

    dds = 1 / np.sqrt(b_pos)  # derivative d(sob)/ds
    ddb = -(s / 2) * (b_pos) ** (-3 / 2)  # derivative d(sob)/db
    sob_err_list = np.sqrt((dds * s_err) ** 2 + (ddb * b_err) ** 2)
    sob_err_sq = np.sum((sob_list * sob_err_list / sob) ** 2)
    sob_err = np.sqrt(sob_err_sq)

    return sob, sob_err, sob_list, sob_err_list, s, s_err, b, b_err


def plot_sob(var, dir_cat, bins, s_hist, b_hist, lumi, era_string):
    # Plot the bin-by-bin s/sqrt(b), signal and background. Returns the s/sqrt(b) text
    sob, sob_err, sob_list, sob_err_list, s, s_err, b, b_err = compute_sob(
        s_hist, b_hist
    )
    sob_string = r"$s/\sqrt{{{{b}}}}$ = {:.3f} $\pm$ {:.3f}".format(sob, sob_err)
    bins_center = (bins[1:] + bins[:-1]) / 2

    # Save s/sqrt(b), sig and bkg plots in a dedicated subdirectory of the region
    dir_sob = os.path.join(dir_cat, "sob_sig_bkg")
    os.makedirs(dir_sob, exist_ok=True)

    for plot_var, plot_var_err, axis_name, plot_name in zip(
        [sob_list, s, b],
        [sob_err_list, s_err, b_err],
        [r"$s/\sqrt{{{{b}}}}$", "sig", "bkg"],
        ["sob", "sig", "bkg"],
    ):
        graph_dict = {
            f"{plot_name}": {
                "data": {
                    "x": [bins_center, (bins[1:] - bins[:-1]) / 2],
                    "y": [plot_var, plot_var_err],
                },
                "style": {
                    "appear_in_legend": False,
                },
            }
        }
        (
            HEPPlotter(debug=DEBUG)
            .set_plot_config(
                lumitext=f"{era_string}, {lumi}" + r" $fb^{-1}$, (13.6 TeV)",
                cmstext=args.cmstext,
                figsize=[13, 13],
            )
            .set_output(os.path.join(dir_sob, f"{var}_{plot_name}"))
            .set_options(set_ylim=False)
            .set_labels(var.replace("Run2", ""), axis_name)
            .set_data(graph_dict, plot_type="graph")
            .add_annotation(x=0.05, y=0.95 - 0.15, s=sob_string, fontsize=20)
            .run()
        )
    return sob_string


def plot_single_var_from_columns(
    var,
    col_dict,
    weight_dict,
    cats_name,
    cat_list,
    cr_norm_factors,
    sr_mc_cat,
    cr_cat_list,
    dir_cat,
    lumi,
    era_string,
):
    # cat_list: [4b, 2b postW, 2b preW, MC samples...] (keys of col_dict)
    # cr_norm_factors: {category: factor} with --norm-mode cr, else None
    # sr_mc_cat: key of the first MC sample in the SR corresponding to this region,
    #   used to compute the bins of the score variables also in the CR (or None)
    # cr_cat_list: [4b, 2b postW, 2b preW] of the CR corresponding to this region,
    #   used with --norm-mode cr --remove-first-bins (or None)
    # Returns (var, {category: chi2 results}) with the chi2 of each histogram
    # w.r.t. the reference one
    # skip the MC samples where the variable is missing
    cat_list = [
        cat for cat in cat_list if all(c in col_dict for c in cat.split(MERGE_SEP))
    ]
    mc_cats = [cat for cat in cat_list if MC_SEP in cat]
    postW_cat = next((cat for cat in cat_list if "postW" in cat), None)

    def get_col_weights(cat):
        # column and weights of a category without padded, infinite and large weights
        col = get_merged(col_dict, cat)
        weights = get_merged(weight_dict, cat)
        mask = (col != PAD_VALUE) & np.isfinite(col) & np.isfinite(weights)
        if args.mask_large_weights is not None and MC_SEP not in cat:
            mask &= weights <= args.mask_large_weights
        return col[mask], weights[mask]

    def has_cat(cat):
        return cat is not None and all(c in col_dict for c in cat.split(MERGE_SEP))

    # fix the bins: the score uses bins with constant signal yield (from the
    # first MC sample in the SR, the same bins are used in the CR) if MC is given;
    # UNIFORM uses 20 bins between 0 and 1
    col_ref, _ = get_col_weights(cat_list[0])
    if "UNIFORM" in var:
        bins = np.linspace(0, 1, NUMBER_OF_BINS + 1)
    elif is_score(var) and mc_cats:
        col_mc, weights_mc = get_col_weights(
            sr_mc_cat if has_cat(sr_mc_cat) else mc_cats[0]
        )
        bins = weighted_quantile(
            col_mc, np.linspace(0, 1, NUMBER_OF_BINS + 1), weights=weights_mc
        )
        # extend the first and last bin to 0 and 1 (or keep the range if wider)
        bins[0] = min(bins[0], 0.0)
        bins[-1] = max(bins[-1], 1.0)
    elif is_score(var):
        # score without MC: uniform bins between 0 and 1 (or wider if needed),
        # so that all the events are included (no quantile range)
        bins = np.linspace(
            min(0.0, col_ref.min(initial=0.0)),
            max(1.0, col_ref.max(initial=1.0)),
            NUMBER_OF_BINS + 1,
        )
    elif (
        np.issubdtype(col_ref.dtype, np.integer)
        and len(col_ref)
        and int(col_ref.max()) - int(col_ref.min()) < MAX_INTEGER_BINS
    ):
        # this is a categorical variable, use the number of bins
        # (integers with a large range, e.g. the event number, use the float binning)
        bins = np.arange(col_ref.min() - 0.5, col_ref.max() + 1.5, 1)
    else:
        # range of the 4b category considering the 0.1% and 99.9% quantile
        range_4b = tuple(np.quantile(col_ref, [0.001, 0.999]))
        # degenerate range (e.g. constant column): widen it to get valid bins
        if not range_4b[1] > range_4b[0]:
            print(f"WARNING: degenerate range {range_4b} for {var} in {cats_name}, widening it")
            range_4b = (range_4b[0] - 0.5, range_4b[0] + 0.5)
        bins = np.linspace(range_4b[0], range_4b[1], NUMBER_OF_BINS + 1)

    if is_score(var):
        # include the events exactly on the upper edge (e.g. score = 1),
        # which would otherwise be out of the histogram
        bins[-1] = np.nextafter(bins[-1], np.inf)

    # blind the highest score bins of the 4b data in the SR
    # (the blinded bins are ignored in the normalisation, ratio, chi2 and pull)
    blind_value = None
    idx_blind = None
    if not args.unblind and is_score(var) and "signal" in cat_list[0]:
        np.testing.assert_almost_equal(
            (len(bins) - 1) * BLINDED_SIGNAL_FRACTION % 1,
            0,
            decimal=3,
            err_msg=f"BLINDED_SIGNAL_FRACTION {BLINDED_SIGNAL_FRACTION} cannot divide the bin edges of length {len(bins)-1}",
        )
        idx_blind = int((len(bins) - 1) * (1 - BLINDED_SIGNAL_FRACTION))
        blind_value = bins[idx_blind]

    # remove the first N bins of the score variables (--remove-first-bins N): the
    # events in them are outside the histograms, so they are ignored everywhere
    n_remove = args.remove_first_bins if is_score(var) else 0
    if n_remove > 0:
        n_keep = (idx_blind if idx_blind is not None else len(bins) - 1) - n_remove
        if n_keep < 1:
            raise ValueError(
                f"--remove-first-bins {n_remove} leaves no (not blinded) bins for {var}"
            )
        bins = bins[n_remove:]
        if idx_blind is not None:
            idx_blind -= n_remove

    # bins used in the normalisation, ratio, chi2 and pull (the not blinded ones)
    blinded_bins = (
        np.arange(len(bins) - 1) >= idx_blind if idx_blind is not None else None
    )
    visible = ~blinded_bins if blinded_bins is not None else np.ones(len(bins) - 1, bool)

    # TRANSFORM: same bins, drawn with equal width
    bin_edges_plotting = (
        np.linspace(bins[0], bins[-1], len(bins)) if "TRANSFORM" in var else None
    )

    # columns and weights of each category
    cols_weights = {}
    for i, cat in enumerate(cat_list):
        col, weights = get_col_weights(cat)
        if i == 0:
            # 4b data before the blinding (only for --norm-mode region_with_blinded)
            col_weights_ref_unblinded = (col, weights)
        if i == 0 and blind_value is not None:
            mask_blind = col <= blind_value
            col, weights = col[mask_blind], weights[mask_blind]
        cols_weights[cat] = (col, weights)

    # bins used in the normalisation: with --norm-mode region only the not
    # blinded ones, with region_with_blinded all of them (4b data before the blinding)
    with_blinded = args.norm_mode == "region_with_blinded"
    norm_bins = np.ones(len(bins) - 1, bool) if with_blinded else visible

    def norm_sum(cat, weighted=True):
        # (weighted) number of events of a category in the bins of the normalisation
        col, weights = cols_weights[cat]
        if cat == ref_cat and with_blinded:
            col, weights = col_weights_ref_unblinded
        counts = np.histogram(col, bins, weights=weights if weighted else None)[0]
        return counts[norm_bins].sum()

    # normalisation:
    # - sum_weights/num_events: the 2b data is scaled to the 4b data, the MC is not scaled.
    #   With --norm-mode region(_with_blinded) the factors are computed in each plot,
    #   with --norm-mode cr they are computed inclusively in the CR
    # - density: every histogram is normalised to unit area (in the not blinded bins)
    ref_cat = cat_list[0]

    # --norm-mode cr --remove-first-bins: for the score variables the CR factors are
    # computed with the events above the removed bins (score >= bins[0], the bins are
    # the same in the CR and in the SR), and used also in the SR
    cr_cut_factors = None
    if (
        args.norm_mode == "cr"
        and n_remove > 0
        and is_score(var)
        and cr_cat_list is not None
        and all(has_cat(cat) for cat in cr_cat_list)
    ):
        cr_sums = []
        for cat in cr_cat_list:
            col, weights = get_col_weights(cat)
            above_cut = col >= bins[0]
            cr_sums.append(
                above_cut.sum()
                if args.normalisation == "num_events"
                else weights[above_cut].sum()
            )
        data_cats = [cat for cat in cat_list if MC_SEP not in cat]
        cr_cut_factors = dict(zip(data_cats[1:], [cr_sums[0] / s for s in cr_sums[1:]]))
        print(
            f"Normalisation factors of {var} in {cats_name} from the CR with score >= {bins[0]}: {cr_cut_factors}"
        )

    norm_factors = {}
    for cat in cat_list:
        if args.normalisation == "density":
            col, weights = cols_weights[cat]
            norm_factors[cat] = 1 / np.histogram(col, bins, weights=weights)[0][visible].sum()
        elif cat == ref_cat or MC_SEP in cat:
            norm_factors[cat] = 1.0
        elif args.norm_mode == "cr":
            norm_factors[cat] = (
                cr_cut_factors[cat] if cr_cut_factors is not None else cr_norm_factors[cat]
            )
        elif args.normalisation == "sum_weights":
            norm_factors[cat] = norm_sum(ref_cat) / norm_sum(cat)
        elif args.normalisation == "num_events":
            norm_factors[cat] = norm_sum(ref_cat, False) / norm_sum(cat, False)
        else:
            raise ValueError(
                f"Unknown normalisation type {args.normalisation}. Use num_events, sum_weights or density"
            )
    del col_weights_ref_unblinded

    # fill the histograms; the legend shows the weighted number of events of each
    # histogram (after the normalisation). For the blinded 4b data, only the
    # not blinded events
    histos = {}
    plot_names = {}
    for cat in cat_list:
        col, weights = cols_weights[cat]
        weights = weights * norm_factors[cat]
        histo = Hist.new.Var(bins, name=var, flow=False).Weight()
        histo.fill(col, weight=weights)
        histos[cat] = histo
        n_events = histo.values().sum()
        print(
            f"Plotting from columns {var} for {cat} with norm {norm_factors[cat]} and weighted events {n_events}"
        )
        # blinded 4b data: only the not blinded events are counted
        yield_text = format_yield(n_events) + (
            " not blinded" if cat == ref_cat and blinded_bins is not None else ""
        )
        plot_names[cat] = f"{get_cat_plot_name(cat, cats_name)} ({yield_text})"
    del cols_weights

    # Store into dict expected by HEPPlotter
    hist_1d_dict = {}
    # plot name -> category name (to map the chi2 results back to the categories)
    plot_name_to_cat = {}
    stack = args.mc_mode == "stack" and mc_cats and postW_cat is not None
    for i, cat in enumerate(cat_list):
        if i == 0:
            style_dict = {
                "is_reference": True,
                "histtype": "errorbar",
                "color": COLOR_DATA,
            }
        elif MC_SEP in cat:
            if stack:
                continue  # already in the stack
            # overlay: only in the main panel
            style_dict = {
                "histtype": "step",
                "color": COLOR_MC[mc_cats.index(cat) % len(COLOR_MC)],
                "plot_ratio": False,
            }
        elif cat == postW_cat and stack:
            # stack of the 2b morphed data and the MC samples
            stack_cats = [postW_cat] + mc_cats
            name = f"{get_cat_plot_name(postW_cat, cats_name)} + MC"
            hist_1d_dict[name] = {
                "data": [histos[c] for c in stack_cats],
                "style": {
                    "histtype": "fill",
                    "stack": True,
                    "edgecolor": [COLOR_POSTW[0]]
                    + [COLOR_MC[j % len(COLOR_MC)] for j in range(len(mc_cats))],
                    "facecolor": [COLOR_POSTW[1]]
                    + [COLOR_MC[j % len(COLOR_MC)] for j in range(len(mc_cats))],
                    "alpha": [0.5] + [1] * len(mc_cats),
                    "legend_name": [plot_names[c] for c in stack_cats],
                    "bin_edges_plotting": (
                        [bin_edges_plotting] * len(stack_cats)
                        if bin_edges_plotting is not None
                        else None
                    ),
                },
            }
            plot_name_to_cat[name] = postW_cat
            continue
        elif "postW" in cat:
            style_dict = {
                "histtype": "fill",
                "edgecolor": COLOR_POSTW[0],
                "facecolor": COLOR_POSTW[1],
            }
        else:
            # pull only for the postW (morphed) histograms, not for the preW ones
            style_dict = {"histtype": "step", "color": COLOR_PREW, "plot_pull": False}
        style_dict["bin_edges_plotting"] = bin_edges_plotting

        hist_1d_dict[plot_names[cat]] = {"data": histos[cat], "style": style_dict}
        plot_name_to_cat[plot_names[cat]] = cat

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
            ratio_label="Data/Pred.",
        )
        .set_options(
            y_log=log_scale,
            reference_to_den=False,
            set_ylim_ratio=0.5,
            pull=True,
            blinded_bins=blinded_bins,
        )
        .set_data(hist_1d_dict, plot_type="1d")
        .add_chi_square()
    )

    # s/sqrt(b) of the score: s is the sum of the MC samples, b the 2b morphed data
    if is_score(var) and mc_cats and postW_cat is not None:
        sob_string = plot_sob(
            var,
            dir_cat,
            bins,
            sum(histos[c] for c in mc_cats),
            histos[postW_cat],
            lumi,
            era_string,
        )
        p = p.add_annotation(x=0.05, y=0.95 - 0.2, s=sob_string, fontsize=20)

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
        "preW": {"key": "preW", "style": {"color": COLOR_PREW}},
        "postW": {
            "key": "postW",
            "style": {"edgecolor": COLOR_POSTW[0], "color": COLOR_POSTW[1]},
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
                if s == "postW" and args.mc_mode == "stack" and cat_col_mc_list:
                    labels[s] += " + MC"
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


def main(lumi, era_string):

    print(f"CATEGORIES ARE:")
    print(cat_dict)

    col_dict = {}
    chi2_dict = {}
    # first all the regions are read, then they are plotted: the CR needs the
    # SR (bins of the score) and the SR needs the CR (--norm-mode cr)
    # {region name: (cat_list, vars_to_plot, dir_cat, cr_norm_factors)}
    plot_jobs = {}
    for cats_name, cat_list in cat_dict.items():
        print(f"categories being analysed {cats_name}", cat_list)

        # check if the categories are in the accumulator
        # merged categories ("MERGED") are split in their sub-categories
        sub_cat_list = [sub_cat for cat in cat_list for sub_cat in cat.split(MERGE_SEP)]
        try:
            for cat in sub_cat_list:
                cat_col_data[cat]
        except KeyError:
            print(f"KeyError: {cat} not in {cat_col_data.keys()}, skipping {cats_name}")
            continue

        # add the MC samples (category of the 4b data)
        cat_list = cat_list.copy()
        for j, cat_col_mc in enumerate(cat_col_mc_list):
            if all(c in cat_col_mc for c in cat_list[0].split(MERGE_SEP)):
                cat_list.append(mc_key(cat_list[0], j))
            else:
                print(f"WARNING: {cat_list[0]} not found in MC {mc_labels[j]}, skipping it")
        sub_key_list = [sub_key for cat in cat_list for sub_key in cat.split(MERGE_SEP)]

        # variables not found in at least one data region: they are skipped
        missing_vars = set()

        vars_tot = list(cat_col_data[cat_list[1].split(MERGE_SEP)[0]].keys())
        vars_tot = [v for v in vars_tot if "year" not in v]

        if args.test:
            vars_tot = [
                v for v in vars_tot if any(test_var in v for test_var in VARIABLES_TEST)
            ]

        print("vars_tot", vars_tot)

        vars_to_plot = []

        for v in vars_tot:
            var_name = v.replace("Run2", "")
            if "_N" in v:
                continue
            v_pref = v.split("_")[0]
            if v_pref + "_N" in vars_tot:
                N = cat_col_data[sub_cat_list[0]][v_pref + "_N"][0]
                try:
                    assert (cat_col_data[sub_cat_list[0]][v_pref + "_N"] == N).all()
                except AssertionError:
                    print(
                        f"WARNING: Variables {v_pref} have different N values: {cat_col_data[sub_cat_list[0]][v_pref + '_N']}. Skipping..."
                    )
                    # skip the variable
                    continue

                for idx in range(N):
                    var_idx = f"{var_name}_{idx}"
                    if var_idx not in col_dict:
                        col_dict[var_idx] = {}
                    vars_to_plot.append(var_idx)
                    for key in sub_key_list:
                        if key in col_dict[var_idx]:
                            continue
                        cat_columns = get_cat_columns(key)
                        try:
                            col = cat_columns[v if v in cat_columns else var_name]
                        except KeyError:
                            print(
                                f"WARNING: variable {v} not found in region {key}. Skipping..."
                            )
                            if MC_SEP not in key:
                                missing_vars.add(var_idx)
                                break
                            continue
                        col_dict[var_idx][key] = col[np.arange(len(col)) % N == idx]
            else:
                if var_name not in col_dict:
                    col_dict[var_name] = {}
                if v != WEIGHT_COLUMN:
                    vars_to_plot.append(var_name)
                for key in sub_key_list:
                    if key in col_dict[var_name]:
                        continue
                    if MC_SEP in key and v == WEIGHT_COLUMN:
                        continue  # MC weights are added below
                    cat_columns = get_cat_columns(key)
                    try:
                        col_dict[var_name][key] = cat_columns[
                            v if v in cat_columns else var_name
                        ]
                    except KeyError:
                        print(
                            f"WARNING: variable {v} not found in region {key}. Skipping..."
                        )
                        if MC_SEP not in key:
                            missing_vars.add(var_name)
                            break

        # weights of the MC samples, rescaled by (data lumi) / (lumi of the MC periods)
        col_dict.setdefault(WEIGHT_KEY, {})
        for key in sub_key_list:
            if MC_SEP in key and key not in col_dict[WEIGHT_KEY]:
                mc_lumi = mc_period_lumis[int(key.split(MC_SEP)[1])]
                col_dict[WEIGHT_KEY][key] = get_cat_columns(key)[MC_WEIGHT_COLUMN] * (
                    float(lumi) / mc_lumi if mc_lumi else 1.0
                )

        # number of objects of each jagged collection (e.g. jets), computed
        # by counting the non-None objects in each event (also if <coll>_N is stored)
        for key in sub_key_list:
            cat_columns = get_cat_columns(key)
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
                if key not in col_dict[var_n]:
                    col_dict[var_n][key] = count_objects(cat_columns, coll, kind, cols)
        # collections not present in all the data regions are skipped
        for var_n in [v for v in vars_to_plot if v.startswith("N_")]:
            if any(cat not in col_dict[var_n] for cat in sub_cat_list):
                print(
                    f"WARNING: variable {var_n} not found in all regions {sub_cat_list}. Skipping..."
                )
                missing_vars.add(var_n)

        # compute the DNN score if onnx model is given
        if args.onnx_model:
            v = ONNX_SCORE
            if not v in col_dict.keys():
                col_dict[v] = {}
            if not v in vars_to_plot:
                vars_to_plot.append(v)

            for key in sub_key_list:
                if key in col_dict[v]:
                    continue
                input_variables_array = []
                for input_var in dnn_input_list:
                    input_variables_array.append(
                        np.array(
                            col_dict[input_var.replace("Run2", "")][key],
                            dtype=np.float32,
                        )
                    )
                input_variables_array = np.stack(input_variables_array, axis=-1)
                inputs_complete = {input_name_SIG_BKG_DNN[0]: input_variables_array}
                outputs = model_session_SIG_BKG_DNN.run(
                    output_name_SIG_BKG_DNN, inputs_complete
                )
                col_dict[v][key] = outputs[0][:, -1]
                print("outputs", key, outputs[0].shape, outputs[0])
                del input_variables_array, inputs_complete, outputs

        # only the variables in --plot-variables (and the score of the onnx model)
        vars_to_plot = [v for v in vars_to_plot if is_selected(v) or v == ONNX_SCORE]
        if missing_vars:
            print(f"WARNING: skipping variables missing in some region: {missing_vars}")
        vars_to_plot = [v for v in vars_to_plot if v not in missing_vars]
        # with MC the score is also plotted with the bins of constant signal yield
        # drawn with equal width (TRANSFORM) and with uniform bins (UNIFORM)
        if cat_col_mc_list:
            vars_to_plot += [f"{v}_TRANSFORM" for v in vars_to_plot if is_score(v)]
            vars_to_plot += [
                f"{v}_UNIFORM"
                for v in vars_to_plot
                if is_score(v) and not v.endswith("_TRANSFORM")
            ]

        dir_cat = f"{outputdir}/{cats_name}_columns"
        if not os.path.exists(dir_cat):
            os.makedirs(dir_cat)

        # --norm-mode cr: normalisation factors computed inclusively in the CR
        cr_norm_factors = (
            get_cr_norm_factors(cats_name, cat_list) if args.norm_mode == "cr" else None
        )
        plot_jobs[cats_name] = (cat_list, vars_to_plot, dir_cat, cr_norm_factors)

    for cats_name, (cat_list, vars_to_plot, dir_cat, cr_norm_factors) in plot_jobs.items():
        # SR and CR corresponding to this region (the region itself if not found)
        sr_name = cats_name.replace("CR", "SR")
        sr_name = sr_name if sr_name in plot_jobs else cats_name
        cr_name = cats_name.replace("SR", "CR")
        cr_name = cr_name if cr_name in plot_jobs else cats_name
        # first MC sample in the SR: its score defines the bins also in the CR
        sr_mc_cat = mc_key(cat_dict[sr_name][0], 0) if cat_col_mc_list else None
        cr_cat_list = cat_dict[cr_name]

        args_list = [
            (
                var,
                col_dict[var.replace("_TRANSFORM", "").replace("_UNIFORM", "")],
                col_dict[WEIGHT_KEY],
                cats_name,
                cat_list,
                cr_norm_factors,
                sr_mc_cat,
                cr_cat_list,
                dir_cat,
                lumi,
                era_string,
            )
            for var in vars_to_plot
        ]
        if args.workers > 1:
            with Pool(args.workers) as p:
                results = p.starmap(plot_single_var_from_columns, args_list)
        else:
            results = [plot_single_var_from_columns(*a) for a in args_list]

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
        for cat_list in cat_dict.values()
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
    for j, cat_col_mc in enumerate(cat_col_mc_list):
        print(f"MC{j}: {mc_labels[j]}")
        print_event_counts(cat_col_mc, f"MC{j}", outputdir, MC_WEIGHT_COLUMN)

    main(lumi, era_string)

    print(f"\nPlots saved in {outputdir}")
