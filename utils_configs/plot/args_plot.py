import argparse


parser = argparse.ArgumentParser(description="Plot 2b morphed vs 4b data")
parser.add_argument(
    "-i",
    "--input-data",
    type=str,
    nargs="+",
    required=True,
    help="Input directory for data with coffea files or coffea files themselves",
)
parser.add_argument(
    "-im",
    "--input-mc",
    type=str,
    nargs="+",
    help="Input coffea files monte carlo",
    default=None,
)
parser.add_argument(
    "--input-ttbar",
    action="store_true",
    help="Input ttbar files for reweighting plots",
    default=None,
)
parser.add_argument(
    "-ir",
    "--input-rew",
    type=str,
    nargs="+",
    help="Input coffea files reweighted",
    default=None,
)
parser.add_argument("-o", "--output", type=str, help="Output directory", default="")
parser.add_argument(
    "-n",
    "--normalisation",
    type=str,
    help="Type of normalisation (num_events, sum_weights, density)",
    default="sum_weights",
)
parser.add_argument(
    "-sn",
    "--separate-normalisation",
    action="store_true",
    help="If true, normalise signal region and control region separately. Otherwise, normalise everything to control region.",
    default=False,
)
parser.add_argument(
    "-om",
    "--onnx-model",
    type=str,
    help="Path to the onnx containing the DNN model for SvB",
    default="",
)
parser.add_argument(
    "-r",
    "--region-suffix",
    type=str,
    help="Suffix for the region",
    default="",
)
parser.add_argument("-w", "--workers", type=int, default=8, help="Number of workers")
parser.add_argument(
    "-l", "--linear", action="store_true", help="Linear scale", default=False
)
parser.add_argument(
    "-t", "--test", action="store_true", help="Test on one variable", default=False
)
parser.add_argument(
    "-r2",
    "--run2",
    action="store_true",
    help="If running with Run2 method",
    default=False,
)
parser.add_argument(
    "-s",
    "--spread",
    action="store_true",
    help="Perform the spread morphing plot of the DNN score",
    default=False,
)
parser.add_argument(
    "-c",
    "--comparison",
    action="store_true",
    help="Compare distributions for DATA and MC and for Run2 and SPANet",
    default=False,
)
parser.add_argument(
    "-v",
    "--input-variables",
    type=str,
    help="Input variables to the onnx model",
    default="sig_bkg_dnn_input_variables",
)
parser.add_argument(
    "--novars",
    action="store_true",
    help="If true, old save format without saved variations is expected",
    default=False,
)
parser.add_argument(
    "--boosted",
    action="store_true",
    help="If true, boosted regions format is expected",
    default=False,
)
parser.add_argument(
    "--vbf",
    action="store_true",
    help="If true, VBF analysis regions are plotted (vbf_/ggf_ 4b vs 2b postW in CR and SR)",
    default=False,
)
parser.add_argument(
    "--mixed",
    action="store_true",
    help="mixed datasets",
    default=False,
)
parser.add_argument(
    "-cms",
    "--cmstext",
    type=str,
    help="Text shown on CMS plot",
    default="Private",
)
parser.add_argument(
    "-mw",
    "--mask-large-weights",
    type=float,
    help="If set, remove from the plots the events with weight above this value "
    "(the weight distribution is still plotted entirely, with a line at the threshold, "
    "but the quoted mean/std exclude the weights above it). "
    "Default: None (no masking)",
    default=None,
)
parser.add_argument(
    "-wc",
    "--weight-column",
    type=str,
    help="Name of the column used as weight when filling the histograms (default: weight)",
    default="weight",
)
parser.add_argument(
    "-mm",
    "--mc-mode",
    type=str,
    choices=["data", "overlay", "stack"],
    help="Only for plot_morphing_closure.py. data: plot only data. "
    "overlay: overlay the MC samples (-im) as lines. "
    "stack: stack the MC samples on top of the 2b morphed data",
    default="data",
)
parser.add_argument(
    "-ml",
    "--mc-labels",
    type=str,
    nargs="+",
    help="Only for plot_morphing_closure.py. Legend labels of the MC samples (one per -im file)",
    default=None,
)
parser.add_argument(
    "-pv",
    "--plot-variables",
    type=str,
    help="Only for plot_morphing_closure.py. Variables to plot (default: None, plot all the variables). "
    "Either <python_file>:<dict_name> (dictionary in the format of dnn_input_variables.py, "
    "e.g. configs/HH4b_common/dnn_input_variables.py:sig_bkg_dnn_input_variables), "
    "or comma separated patterns matched to the names of the plotted variables "
    "(regex or shell-like wildcards, e.g. '*pt*,HH_mass,N_*')",
    default=None,
)
parser.add_argument(
    "--ext-mass-regions",
    action="store_true",
    help="Also plot the extended mass regions (ZZ, ZH and HZ windows): "
    "4b_ZZ_ZH_HZ_control/signal_region vs 2b_ZZ_ZH_HZ_control/signal_region_postW/preW",
    default=False,
)
parser.add_argument(
    "-nm",
    "--norm-mode",
    type=str,
    choices=["region", "region_with_blinded", "cr"],
    help="Only for plot_morphing_closure.py. How the 2b data is normalised to the 4b data. "
    "region: in each plot, using only the not blinded bins. "
    "region_with_blinded: in each plot, using all the bins (also the blinded 4b events). "
    "cr: inclusively in the CR, and the CR factors are also used in the SR",
    default="cr",
)
parser.add_argument(
    "--remove-first-bins",
    type=int,
    help="Only for plot_morphing_closure.py. Number of first bins of the score variables "
    "to remove (from the plots, the normalisation, the chi2, ...). 0 keeps all the bins",
    default=0,
)
parser.add_argument(
    "--unblind",
    action="store_true",
    help="Only for plot_morphing_closure.py. Do not blind the highest score bins of the 4b data in the SR",
    default=False,
)

args = parser.parse_args()

print("Arguments:")
for arg in vars(args):
    print(f"{arg}: {getattr(args, arg)}")
