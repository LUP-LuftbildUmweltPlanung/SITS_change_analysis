# SITS_change_harmonic

Harmonic Model for ChangeDetection based on FORCE Datacube

## 1. Installing
```
conda create --name SITSclass python==3.9
conda activate SITSclass
cd /path/to/repository/SITS_classification
pip install -r requirements.txt
sudo apt-get install xterm
```

_**Notes:**_

code is build upon FORCE-Datacube and -Framework (Docker, FORCE-Version 3.7.11)

[How to Install FORCE with Docker](https://force-eo.readthedocs.io/en/latest/setup/docker.html#docker)


## 2. Getting Started


### 2.1 Basics

This repository contains the code necessary to run Changedetection for Satellite Image Time Series with [Harmonic Model](https://www.sciencedirect.com/science/article/abs/pii/S0034425715000590) based on the [FORCE Datacube](https://force-eo.readthedocs.io/en/latest/index.html). 
It's based on the following folder structure:
<div align="center">
<img src="img/folder_structure.png" width="400" height="320">
</div>
Harmonic Model based on reference period will be used to predict expected spectral values. Those values will be compared with real spectral values. You can choose between absolute or relative comparison.  
<br> Furthermore the Deviation can also just be calculated for significant disturbances (3 consecutive times below or above specific threshold / standard deviation). 

Results can be plots for points:

<img src="img/change.png" width="360" height="240" /> <img src="img/nochange.png" width="360" height="240" />

And results can be grid based where every pixel has e.g.:
- the first date where the disturbance occurred
- metric value for disturbance residuals over the entire time period and/or within specified periods

Metrics can be computed for: 
- raw residuals: Every residual within the specified time period.
- threshold: Residuals are filtered using a threshold. Only residuals that exceed or fall below the threshold three consecutive times are used for metric computation.

Metrics that can be computed:
- p10_p90: If positive residuals are more frequent, the 90th percentile is computed. If negative residuals dominate, the 10th percentile is used.
- median: Median over all residuals within time period is computed.
- mean: The cumulative sums of positive and negative residuals are compared. The mean is then calculated for the residuals with the larger cumulative sum.
  
Output Values (Int16, nodata = -32768):  
-32768 (nodata): areas outside of AOI and pixels without any valid observation (e.g. permanent clouds) or without a valid harmonic model  
5000: valid pixel, but nothing detected (no disturbance exceeding the threshold in the time range)  
other values: metric of the residuals, clipped to -200 ... 200 (in % for `prc_change = True`, otherwise in DWSI * 100)

The threshold for a disturbance is `times_std` x the RMSE of the harmonic model in the reference period
(`prc_change = True`: relative RMSE in %, `prc_change = False`: RMSE in DWSI * 100). It is not a coefficient of variation.

Periods (`vit_period`) start at `start_date` and follow in steps of `period_length` months while the start is before `end_date`.
With `skip_months` (English month names, e.g. `['December']`) a period is skipped completely if it **starts** in one of
these months. Only the start month is checked: observations of these months are still used in other periods, in `vit_whole`,
in `firstdate_whole` and for the detection of disturbances (3 consecutive observations).

Output file names: `vit_<start>_<end>_<mode>_<metric>_v3.tif` (`<mode>` = `thresholding` or `raw`).
For periods (`vit_period`) `<start>`/`<end>` are the first and last month of the period (YYYYMM),
for the whole time range (`vit_whole`) they are the first and last month of the TSS date range (`TSS_DATE_RANGE`).
In the `vit_whole` files the mode appears as `threshold` instead of `thresholding`.


### 2.2 Workflow

To execute the script simply set parameters in harmonic_main /harmonic_visualize and execute the file

There are entry points and use cases which are briefly shown in the following flow chart:
<div align="center">
<img src="img/flowchart.png" width="460" height="320">
</div>

## Help/Known Issues

* None yet

# Info

## Authors

* [**Benjamin Stöckigt**](https://github.com/Bensouh)

## Version History

* 0.1
    * Initial Release

## License

GPL-3.0 license

## Acknowledgments

Inspiration, code snippets, etc.

* [FORDEAD](https://fordead.gitlab.io/fordead_package/)
* [FORCE Tutorials](https://force-eo.readthedocs.io/en/latest/howto/udf_py.html)
