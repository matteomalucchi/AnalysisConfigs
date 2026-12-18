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

The legend shows the weighted number of events of each histogram after the normalisation. This
is the sum of the weights: weight 1 for the 4b and preW data, the morphing weights (`-wc`) for
postW, and the MC weights for the MC samples. For the blinded 4b data it shows only the not blinded
events, e.g. `4b SR (1,523 - not blinded)`.

Normalisation (`-n`):

- `sum_weights`: the 2b `postW` and `preW` histograms are scaled so that their sum of weights
  equals the 4b one;
- `num_events`: the same, using the number of events;
- `density`: every histogram is normalised to unit area, using the not blinded bins.

Where the `sum_weights`/`num_events` factors are computed (`-nm`, `--norm-mode`):

- `region`: separately in each plot, in the same region. Only the compared bins are
  used: the blinded bins and the removed first bins are excluded;
- `region_with_blinded`: separately in each plot, in the same region, using all the bins. The
  4b total includes the blinded events (only the removed first bins are excluded). The normalised
  2b yield in the legend then equals the total number of 4b events, blinded ones included;
- `cr` (default): inclusively on the whole CR categories, using all the events with no binning. The same
  factors are used in the CR and in the SR (as in `plot_DNN_score.py`). The CR of each SR is
  found by replacing `SR` with `CR` in the region name (e.g. `vbf_SR` -> `vbf_CR`). With
  `--remove-first-bins N`, for the score variables the CR factors are computed only with the CR
  events above the first `N` bins (score >= lower edge of bin `N+1`). The bins of the score are the
  same in the CR and in the SR (see below), so the same cut is applied in both. This excludes the
  first bins, which are poorly sensitive and usually not well modelled, from the normalisation,
  without using the SR data. The other variables keep the inclusive CR factors.

The MC weights are not normalised to the data. They are already normalised to the luminosity of
their data-taking period (the `weight` column is divided by the sum of the generator weights when
it is read). They are then rescaled by (data lumi) / (full lumi of the MC periods):

- the data lumi is taken from the eras of the data files;
- the MC periods are found from the MC dataset names (`2022_preEE`, `2022_postEE`,
  `2023_preBPix`, `2023_postBPix`, `2024`; their luminosities are in `MC_PERIOD_LUMI` at the top
  of the script).

The factor is 1 when the data covers the same periods as the MC (e.g. 2024 data and 2024 MC). It is
smaller than 1 when the data is only a subset of the eras (e.g. 2022 Era E data with postEE MC).
If the period of an MC sample is not identified, its weights are not rescaled (with a warning). The
MC always uses the `weight` column, even if `-wc` is set.

Binning:

- 20 bins between the 0.1% and 99.9% quantiles of the 4b data;
- integer variables get one bin per value if their range is smaller than 200;
- the score variables always use all the events (no quantile range). Without MC they use 20
  uniform bins between 0 and 1 (widened if the 4b score goes beyond this range). With MC they use
  20 bins with constant signal yield. These bins are computed on the first MC sample in the SR,
  and the same bins are also used in the corresponding CR. They are extended to 0 and 1. The score is then also plotted as `<score>_TRANSFORM` (the
  same bins drawn with equal width) and `<score>_UNIFORM` (20 uniform bins between 0 and 1). The
  upper edge is moved just above the last value, so that scores equal to 1 are included.

Score variables are the variables whose name contains `SCORE_STRING`, a global variable at the top
of the script (default `score`). Only the score variables get:

- the constant signal binning, plus the `_TRANSFORM` and `_UNIFORM` versions (only with MC);
- the blinding in the SR;
- the $s/\sqrt{b}$ plots (only with MC);
- the removal of the first `N` bins with `--remove-first-bins N` (the other variables are not
  affected). The events in these bins are then ignored everywhere: in the plots, the normalisation (also
  with `--norm-mode cr`, see above), the $\chi^2$, the pull and the $s/\sqrt{b}$.

Blinding is on by default, as in `plot_DNN_score.py`. In the signal regions, the 4b data in the
highest 20% of the bins (`BLINDED_SIGNAL_FRACTION`) of the score variables is removed. The blinded
bins are ignored everywhere: they are excluded from the $\chi^2$ (and from its ndof) and are
not drawn in the ratio and in the pull. Use
`--unblind` to disable the blinding.

Additional outputs:

- `weights_<category>`: the distribution of the morphing weights of each `postW` category;
- `chi2_values.json` and `chi2_pvalue_<region>`: the $\chi^2$ and p-value of the `postW`
  (or `postW + MC` in `stack` mode) and `preW` histograms with respect to the 4b data, for every
  variable (as in `plot_2bMorphedvs4b.py`);
- `N_<collection>`: the multiplicity of each jagged collection;
- with MC (`overlay` or `stack`), only for the score variables: `<score>_sob`, `<score>_sig` and
  `<score>_bkg`, with the bin-by-bin $s/\sqrt{b}$, signal (sum of the MC samples) and background
  (2b morphed data), saved in the `sob_sig_bkg/` subdirectory of the region directory to keep
  them separate from the closure plots. The combined $s/\sqrt{b}$ is shown on the score plot.
  Bins without background are skipped;
- `event_counts_DATA.txt` and `event_counts_MC<j>.txt`: the number of events and the sum of
  weights in each category.

### Selecting the variables

By default every column in the files is plotted. To plot only some variables use
`-pv`/`--plot-variables`, which accepts two formats.

**Dictionary**: `<python_file>:<dict_name>`, a dictionary in the same format as
[`dnn_input_variables.py`](../dnn_input_variables.py) (same syntax as `input_variables` in the
`apply_onnx` YAML configs). The format is `{name: [collection, feature, ...]}`, optionally split
into `"sequential"` and `"global"`:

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

then run with `-pv my_variables.py:closure_variables`. The column names are built as in
`get_DNN_input_list` (`<collection>_<feature>`, or `<collection>_<feature>_<index>` for
`collection:index`). A collection without an index selects all of its objects. The
multiplicities `N_<collection>` are plotted only if they are in the dictionary.

**Patterns**: any other value is a comma separated list of patterns, e.g.
`-pv '*pt*,HH_mass,N_*'`. A variable is plotted if its name (as in the output file names,
without `Run2`, e.g. `JetGood_pt_0`, `HiggsLeading_mass`, `N_JetGood`) fully matches at least
one pattern, either as a regex (`re.fullmatch`, e.g. `HiggsLeading_.*`, `JetGood_eta_[01]`) or
as a shell-like wildcard (`fnmatch`, e.g. `*pt*`). Quote the value so that the shell does not
expand the `*`.

In both cases only the needed columns are read from the files, which saves memory. With `-om`,
the inputs of the DNN are always read (but plotted only if selected) and the score of the ONNX
model is always plotted.

## Arguments

| Argument | Default | Description |
| --- | --- | --- |
| `-i`, `--input-data` | *required* | Coffea files of the data, or a directory: in this case all the `.coffea` files in it whose name contains `DATA` or `Mixed` are used. |
| `-im`, `--input-mc` | `None` | MC coffea files, one per MC sample. Needed with `--mc-mode overlay/stack`. |
| `-mm`, `--mc-mode` | `data` | `data`: only data. `overlay`: MC samples drawn as lines. `stack`: MC samples stacked on the 2b morphed data. |
| `-ml`, `--mc-labels` | `None` | Legend labels of the MC samples, one per `-im` file. By default the label is `HH (κλ=<value>)` if the file name contains `kl-<value>`, otherwise the file name. |
| `-pv`, `--plot-variables` | `None` | Variables to plot: `<python_file>:<dict_name>` (dictionary as in `dnn_input_variables.py`) or comma separated regex/wildcard patterns (e.g. `'*pt*,HH_mass'`). Default: plot all the variables. See above. |
| `--unblind` | `False` | Do not blind the score variables. By default the 4b data in the highest 20% of the score bins in the SR is blinded and ignored in the ratio, the $\chi^2$ and the pull. |
| `-o`, `--output` | `plots_morphing_closure` (`test_morphing_closure` with `--test`) | Output directory. |
| `--remove-first-bins` | `0` | Number of first bins of the score variables to remove, from the plots, the normalisation, the $\chi^2$, the pull and the $s/\sqrt{b}$. Only the score variables are affected. With `--norm-mode cr` the CR factors of the score variables are computed above the removed bins (same cut in CR and SR). At least one not blinded bin must be left, otherwise the script stops with an error. |
| `-n`, `--normalisation` | `sum_weights` | `sum_weights`, `num_events` or `density` (see above). |
| `-nm`, `--norm-mode` | `cr` | Where the normalisation is computed: `region` (each plot, not blinded bins), `region_with_blinded` (each plot, all bins including the blinded 4b events) or `cr` (inclusively in the CR, also used in the SR). See above. |
| `-r`, `--region-suffix` | `""` | Suffix added to the region names (e.g. `-r _VR1` reads `4b_VR1_control_region`, ...). |
| `-r2`, `--run2` | `False` | Use the Run2 (`DHH` pairing) categories, ending in `Run2`. |
| `--vbf` | `False` | VBF analysis: plot the `vbf_` and `ggf_` CR and SR separately, and their sum (`CR_MERGED`, `SR_MERGED`). |
| `--boosted` | `False` | Boosted analysis: plot the boosted ABCD regions (`boosted_vbf_incl_*`). |
| `--mixed` | `False` | Mixed datasets: compare `4b_*_region` with `4b_*_region_postW/preW` from the `Mixed` files. |
| `--ext-mass-regions` | `False` | Also plot the extended mass regions (ZZ, ZH and HZ windows), `CR_ZZ_ZH_HZ` and `SR_ZZ_ZH_HZ`: `4b_ZZ_ZH_HZ_<control/signal>_region` vs `2b_ZZ_ZH_HZ_<control/signal>_region_postW/preW`, in addition to the regions of the selected mode. If the `postW` categories are missing, they are built from the `preW` ones with the `-wc` weights. |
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
# Only the variables matching the patterns (pT of all the objects, HH mass, multiplicities)
python AnalysisConfigs/scripts/plot_morphing_closure.py -i /work/$USER/HH4b/out_morphing/ -o plots_closure_pt \
  -pv '*pt*,HH_mass,N_*'
```

```bash
# Overlay two MC samples, only the variables of the sig/bkg DNN
python AnalysisConfigs/scripts/plot_morphing_closure.py -i /work/$USER/HH4b/out/ -o plots_closure_overlay \
  -mm overlay -im <HH_kl1_file>.coffea <HH_kl5_file>.coffea -pv configs/HH4b_common/dnn_input_variables.py:sig_bkg_dnn_input_variables
```

```bash
# Stack the MC signal on the morphed background, blinded score in SR (as plot_DNN_score.py)
python AnalysisConfigs/scripts/plot_morphing_closure.py -i /work/$USER/HH4b/out_dnn/ -o plots_closure_stack \
  -mm stack -im /work/$USER/HH4b/out_dnn/output_GluGlutoHHto4B_kl-1p00_kt-1p00_c2-0p00_2022_postEE.coffea \
  -ml "HH SM" -pv my_variables.py:closure_variables
```

```bash
# VBF regions, MC stacked, linear scale
python AnalysisConfigs/scripts/plot_morphing_closure.py -i /work/$USER/HH4b/out_vbf/ -o plots_closure_vbf \
  --vbf -mm stack -im <VBF_HH_file>.coffea <ggF_HH_file>.coffea -ml "VBF HH" "ggF HH" -l -w 16
```
