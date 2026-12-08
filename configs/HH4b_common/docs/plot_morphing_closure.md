# Morphing closure plots: `plot_morphing_closure.py`

[`AnalysisConfigs/scripts/plot_morphing_closure.py`](../../../scripts/plot_morphing_closure.py)
combines [`plot_2bMorphedvs4b.py`](../../../scripts/plot_2bMorphedvs4b.py) and
[`plot_DNN_score.py`](../../../scripts/plot_DNN_score.py) (see [plotting.md](plotting.md)). It
compares, in each region (CR, SR), the 4b data with the 2b data before and after the background
morphing. Three MC modes are available:

- `--mc-mode data` (default): only the data;
- `--mc-mode overlay`: the MC samples are drawn as lines on top of the data. They only appear in
  the main panel: they are not used in the ratio, pull or $\chi^2$;
- `--mc-mode stack`: the MC samples are stacked on top of the 2b morphed data. The ratio, pull and
  $\chi^2$ compare the 4b data with the whole stack.

Several MC samples can be given: one sample per `-im` file.

The regions are defined in `get_morphing_closure_categories` in
[`utils_configs/plot/plot_utils.py`](../../../utils_configs/plot/plot_utils.py) (see also
[categories.md](categories.md)). Each region is a list
`[4b data, 2b postW, 2b preW]`: the 4b data is the reference of the ratio, and the MC samples
are read from the same category as the 4b data.

The script uses the same argument parser as the other plotting scripts
([`utils_configs/plot/args_plot.py`](../../../utils_configs/plot/args_plot.py)). The table below
lists only the arguments it uses.

## Running

Run it from the Tier-3 home directory (where `AnalysisConfigs` is cloned) in the
`pocket-coffea-env` environment, and submit it to Slurm like the other plotting scripts:

```bash
sbatch -p short --account=t3 --time=00:05:00 --mem 25gb --cpus-per-task=8 \
  --wrap="python AnalysisConfigs/scripts/plot_morphing_closure.py <arguments>"
```

Match `--cpus-per-task` with `-w/--workers`. The plots are written to `<output>/<region>_columns/`.

> [!NOTE]
> When `-i` is a directory, pass it **with a trailing slash** (`-i /path/to/output/`): the input
> directory is taken as `os.path.dirname` of the argument.

## What is plotted

For each region and each variable:

- the 4b data (black points, reference of the ratio);
- the 2b data after the morphing, `postW` (blue filled histogram). In `stack` mode the MC samples
  are stacked on top of it;
- the 2b data before the morphing, `preW` (red line, not in the pull). If a `preW` category is
  missing in the files, it is built from the `postW` one with weight 1;
- the MC samples, in `overlay` and `stack` mode.

Normalisation (`-n`):

- `sum_weights`/`num_events`: the 2b `postW` and `preW` data are scaled by the ratio of the 4b
  data to the 2b data. The ratio uses the sum of weights or the number of events of the whole
  category. By default the CR factors are also used in the SR. With `-sn` each region uses its own
  factors;
- `density`: every histogram is normalised to unit area.

The MC weights are not normalised to the data. They are rescaled by `lumi / 26.27`: the 2022 postEE
luminosity is hardcoded, and `lumi` is taken from the data files. The MC always uses the `weight`
column, even if `-wc` is set.

Binning:

- 20 bins between the 0.1% and 99.9% quantiles of the 4b data;
- integer variables get one bin per value if their range is smaller than 200;
- with MC, the score variables use 20 bins with constant signal yield. These bins are computed on the first MC sample, in the same region. The score is then
  also plotted as `<score>_TRANSFORM` (the same bins drawn with equal width) and
  `<score>_UNIFORM` (20 uniform bins between 0 and 1).

Score variables are the variables whose name contains `SCORE_STRING`, a global variable at the top
of the script (default `_score_`). The check is done on `<variable>_`, so names ending in `_score`
also match (e.g. `events_sig_bkg_dnn_score`). Only the score variables get:

- the constant signal binning, plus the `_TRANSFORM` and `_UNIFORM` versions (only with MC);
- the blinding in the SR;
- the $s/\sqrt{b}$ plots (only in `stack` mode).

Blinding is on by default, as in `plot_DNN_score.py`. In the signal regions, the 4b data in the
highest 20% of the bins (`BLINDED_SIGNAL_FRACTION`) of the score variables is removed. The blinded
bins are excluded from the $\chi^2$ (and from its ndof) and are not drawn in the pull. Use
`--unblind` to disable the blinding.

Additional outputs:

- `weights_<category>`: the distribution of the morphing weights of each `postW` category;
- `chi2_values.json` and `chi2_pvalue_<region>`: the $\chi^2$ and p-value of the `postW`
  (or `postW + MC` in `stack` mode) and `preW` histograms with respect to the 4b data, for every
  variable (as in `plot_2bMorphedvs4b.py`);
- `N_<collection>`: the multiplicity of each jagged collection;
- in `stack` mode, only for the score variables: `<score>_sob`, `<score>_sig` and `<score>_bkg`, with
  the bin-by-bin $s/\sqrt{b}$, signal (sum of the MC samples) and background (2b morphed data).
  The combined $s/\sqrt{b}$ is shown on the score plot;
- `event_counts_DATA.txt` and `event_counts_MC<j>.txt`: the number of events and the sum of
  weights in each category.

### Selecting the variables

By default every column in the files is plotted. To plot only some variables, pass a Python file
containing a dictionary in the same format as
[`dnn_input_variables.py`](../dnn_input_variables.py). The format is
`{name: [collection, feature, ...]}`, optionally split into `"sequential"` and `"global"`:

```python
# my_variables.py
from collections import OrderedDict

closure_variables = OrderedDict(
    {
        "HT": ["events", "HT"],
        "hh_vec_mass": ["HH", "mass"],
        "higgs1_reco_pt": ["HiggsLeading", "pt"],
        "higgs1_reco_jet1_pt": ["JetGoodFromHiggsOrdered:0", "pt"],  # only the first jet
        "vbf_jets_eta": ["JetGoodVBFCandidates", "eta"],  # all the jets of the collection
        "score": ["events", "sig_bkg_dnn_score"],
    }
)
```

then run with `-vf my_variables.py -vd closure_variables`. The column names are built as in
`get_DNN_input_list` (`<collection>_<feature>`, or `<collection>_<feature>_<index>` for
`collection:index`). A collection without an index selects all of its objects. Only the selected
columns are read from the files, which saves memory. `-vf` defaults to
`configs/HH4b_common/dnn_input_variables.py`, so a dictionary from that file can be selected with
`-vd` alone (e.g. `-vd sig_bkg_dnn_input_variables`). The multiplicities `N_<collection>` are
plotted only if they are in the dictionary. With `-om`, the score of the ONNX model is always
plotted.

## Arguments

| Argument | Default | Description |
| --- | --- | --- |
| `-i`, `--input-data` | *required* | Coffea files of the data, or a directory: in this case all the `.coffea` files in it whose name contains `DATA` or `Mixed` are used. |
| `-im`, `--input-mc` | `None` | MC coffea files, one per MC sample. Needed with `--mc-mode overlay/stack`. |
| `-mm`, `--mc-mode` | `data` | `data`: only data. `overlay`: MC samples drawn as lines. `stack`: MC samples stacked on the 2b morphed data. |
| `-ml`, `--mc-labels` | `None` | Legend labels of the MC samples, one per `-im` file. By default the label is `HH (κλ=<value>)` if the file name contains `kl-<value>`, otherwise the file name. |
| `-vf`, `--variables-file` | `configs/HH4b_common/dnn_input_variables.py` | Python file with the dictionary of the variables to plot. |
| `-vd`, `--variables-dict` | `None` | Name of the dictionary in `-vf` with the variables to plot. Default: plot all the variables. |
| `--unblind` | `False` | Do not blind the score variables. By default the 4b data in the highest 20% of the score bins in the SR is blinded and excluded from the $\chi^2$ and the pull. |
| `-o`, `--output` | `plots_morphing_closure` (`test_morphing_closure` with `--test`) | Output directory. |
| `-n`, `--normalisation` | `sum_weights` | `sum_weights`, `num_events` or `density` (see above). |
| `-sn`, `--separate-normalisation` | `False` | Compute the 2b normalisation separately in each region. By default the CR factors are also used in the SR. |
| `-r`, `--region-suffix` | `""` | Suffix added to the region names (e.g. `-r _VR1` reads `4b_VR1_control_region`, ...). |
| `-r2`, `--run2` | `False` | Use the Run2 (`DHH` pairing) categories, ending in `Run2`. |
| `--vbf` | `False` | VBF analysis: plot the `vbf_` and `ggf_` CR and SR separately, and their sum (`CR_MERGED`, `SR_MERGED`). |
| `--boosted` | `False` | Boosted analysis: plot the boosted ABCD regions (`boosted_vbf_incl_*`). |
| `--mixed` | `False` | Mixed datasets: compare `4b_*_region` with `4b_*_region_postW/preW` from the `Mixed` files. |
| `-om`, `--onnx-model` | `""` | Path to an ONNX model of the signal/background DNN: the score `events_sig_bkg_dnn_score` is recomputed from the saved columns, for data and MC. |
| `-v`, `--input-variables` | `sig_bkg_dnn_input_variables` | Name of the list in [`dnn_input_variables.py`](../dnn_input_variables.py) with the inputs of the `-om` model. |
| `-wc`, `--weight-column` | `weight` | Column used as weight of the data histograms (e.g. a different morphing weight). |
| `-mw`, `--mask-large-weights` | `None` | If set to `X`, remove the data events with weight > `X`. The weight distribution is still plotted entirely, with a line at `X`. |
| `--novars` | `False` | Old file format, without the saved variations. |
| `-w`, `--workers` | `8` | Number of parallel processes (one variable per process). |
| `-l`, `--linear` | `False` | Linear y axis (default is log). |
| `-t`, `--test` | `False` | Quick test: only the variables containing `score`, `HH_mass`, `HiggsLeading` or the weight, at most 10000 events and 1 parquet file per category. |
| `-cms`, `--cmstext` | `Private` | Text next to the CMS label. |

Only one of `--run2`, `--boosted`, `--vbf`, `--mixed` is used, in this order of priority.

This script has no equivalent of the `-s/--spread` (k-fold spread) and `-c/--comparison` options of
`plot_2bMorphedvs4b.py`, and it does not use `-ir`. The `DATAMC` comparison is replaced by
`--mc-mode`. For the spread plots, use `plot_2bMorphedvs4b.py -s`.

## Examples

```bash
# Only data, all the columns
python AnalysisConfigs/scripts/plot_morphing_closure.py -i /work/$USER/HH4b/out_morphing/ -o plots_closure
```

```bash
# Overlay two MC samples, only the variables of the sig/bkg DNN
python AnalysisConfigs/scripts/plot_morphing_closure.py -i /work/$USER/HH4b/out/ -o plots_closure_overlay \
  -mm overlay -im <HH_kl1_file>.coffea <HH_kl5_file>.coffea -vd sig_bkg_dnn_input_variables
```

```bash
# Stack the MC signal on the morphed background, blinded score in SR (as plot_DNN_score.py)
python AnalysisConfigs/scripts/plot_morphing_closure.py -i /work/$USER/HH4b/out_dnn/ -o plots_closure_stack \
  -mm stack -im /work/$USER/HH4b/out_dnn/output_GluGlutoHHto4B_kl-1p00_kt-1p00_c2-0p00_2022_postEE.coffea \
  -ml "HH SM" -vf my_variables.py -vd closure_variables
```

```bash
# VBF regions, MC stacked, linear scale
python AnalysisConfigs/scripts/plot_morphing_closure.py -i /work/$USER/HH4b/out_vbf/ -o plots_closure_vbf \
  --vbf -mm stack -im <VBF_HH_file>.coffea <ggF_HH_file>.coffea -ml "VBF HH" "ggF HH" -l -w 16
```
