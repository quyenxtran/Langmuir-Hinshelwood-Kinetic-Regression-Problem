# Gas-Solid Kinetics Parameter Regression

This project fits kinetic parameters for an endothermic gas-solid reaction using measured rates across gas composition, temperature, and sample mass conditions.

The reaction is

```text
A(g) + B(s) -> C(g) + D(s)
```

The target empirical rate law is

```math
\frac{d[A]}{dt}
= -\frac{k_1[A]\exp(-E_{a1}/RT)}
{1+k_2[C]\exp(-E_{a2}/RT)}
```

The data report negative values of `d[A]/dt` because reactant `A` is consumed. The fitting code converts these to positive rate magnitudes,

```math
r_A = -\frac{d[A]}{dt},
```

then reports predicted signed rates for direct comparison with the original table.

## Repository Contents

Core files for publication:

| File | Purpose |
|---|---|
| `fit_gas_solid_kinetics.py` | Full regression and plotting workflow |
| `q2_fit_params.json` | Final nonlinear least-squares parameters |
| `q2_linearized_params.json` | Linearized Arrhenius parameter estimates |
| `q2_fit_results.csv` | Observed rates, predicted rates, residuals, percent errors |
| `q2_arrhenius_regression_points.csv` | Points used to regress `k1` and `Ea1` |
| `q2_inhibition_regression_points.csv` | Points used to regress `k2` and `Ea2` |
| `q2_regress_k1_ea1.png` | Linearized regression for `k1` and `Ea1` |
| `q2_regress_k2_ea2.png` | Linearized regression for `k2` and `Ea2` |
| `q2_observed_vs_predicted.png` | Observed-vs-predicted final model check |
| `q2_signed_residuals.png` | Signed residual diagnostic |
| `q2_absolute_percent_error.png` | Absolute percent error diagnostic |

The `.gitignore` excludes legacy/support artifacts that are not needed for publishing, including the old PowerShell plotting script, an earlier combined diagnostic image, the prompt-style markdown handoff, and Python cache files.

## Data and Outlier Handling

The input data include 24 measurements over:

- Reactant pressure `[A]`: `50000` or `80000` Pa
- Product pressure `[C]`: `0` or `20000` Pa
- Sample mass: `100` or `400` mg
- Temperature: `0`, `200`, or `400` deg C

The intrinsic kinetic model depends on `[A]`, `[C]`, and `T`, but not on sample mass after normalization by kg of solid. Therefore, same-condition `100 mg` and `400 mg` pairs provide a diagnostic for transport or heat-transfer bias.

Measurement `#18` is excluded from the primary fit. It is paired with measurement `#17` at:

```text
[A] = 80000 Pa
[C] = 0 Pa
T = 400 deg C
```

The rates are:

```text
#17, 100 mg: -24.72 mol/kg/hr
#18, 400 mg: -21.55 mol/kg/hr
```

The absolute difference is `3.17 mol/kg/hr`, the largest same-condition mass-pair discrepancy in the dataset. This condition also has the highest expected intrinsic rate, so heat-transfer and transport limitations are most likely there. The final model is therefore fit to all data except measurement `#18`, while still reporting prediction error for `#18`.

## Regression Method

The workflow uses two stages:

1. Linearized Arrhenius regressions to show how the constants and activation energies are estimated from the data.
2. Nonlinear least squares on the full rate law to obtain the final reported parameters.

### 1. Regress `k1` and `Ea1`

When `[C] = 0`, the denominator is 1:

```math
r_A = k_1[A]\exp(-E_{a1}/RT)
```

Divide by `[A]`:

```math
\frac{r_A}{[A]} = k_1\exp(-E_{a1}/RT)
```

Take the natural logarithm:

```math
\ln\left(\frac{r_A}{[A]}\right)
= \ln(k_1)-\frac{E_{a1}}{R}\frac{1}{T}
```

This is a straight-line regression:

```math
Y_1 = b_1 + m_1 X
```

with

```math
Y_1=\ln\left(\frac{r_A}{[A]}\right),
\qquad
X=\frac{1}{T}
```

The regression gives:

```math
k_1 = \exp(b_1)
```

and

```math
E_{a1} = -m_1R
```

![Regression of k1 and Ea1](q2_regress_k1_ea1.png)

Linearized estimate:

| Parameter | Value |
|---|---:|
| `k1` | `0.0143158` |
| `Ea1` | `21.4244 kJ/mol` |
| `R^2` | `0.999826` |

### 2. Regress `k2` and `Ea2`

For product inhibition, compare the rate with no product, `r0`, against the rate with product present, `rC`, at the same `[A]` and `T`.

No-product rate:

```math
r_0 = k_1[A]\exp(-E_{a1}/RT)
```

Product-inhibited rate:

```math
r_C =
\frac{k_1[A]\exp(-E_{a1}/RT)}
{1+k_2[C]\exp(-E_{a2}/RT)}
```

Taking the ratio cancels `k1`, `Ea1`, and `[A]`:

```math
\frac{r_0}{r_C}-1
= k_2[C]\exp(-E_{a2}/RT)
```

Divide by `[C]` and take the natural logarithm:

```math
\ln\left(\frac{r_0/r_C-1}{[C]}\right)
= \ln(k_2)-\frac{E_{a2}}{R}\frac{1}{T}
```

This is also a straight-line regression:

```math
Y_2 = b_2 + m_2X
```

with

```math
Y_2=\ln\left(\frac{r_0/r_C-1}{[C]}\right),
\qquad
X=\frac{1}{T}
```

The regression gives:

```math
k_2 = \exp(b_2)
```

and

```math
E_{a2} = -m_2R
```

![Regression of k2 and Ea2](q2_regress_k2_ea2.png)

Linearized estimate:

| Parameter | Value |
|---|---:|
| `k2` | `0.000119630` |
| `Ea2` | `10.6371 kJ/mol` |
| `R^2` | `0.985253` |

### 3. Nonlinear Least-Squares Refinement

The linearized regressions are useful because they show the parameter origin transparently. The final reported values come from fitting all four parameters together in the original nonlinear model:

```math
\hat y_i =
\frac{k_1[A]_i\exp(-E_{a1}/RT_i)}
{1+k_2[C]_i\exp(-E_{a2}/RT_i)}
```

where

```math
y_i = -\left(\frac{d[A]}{dt}\right)_i
```

Because rates span several orders of magnitude, the objective uses log residuals:

```math
\min_{k_1,E_{a1},k_2,E_{a2}}
\sum_i
\left[
\ln(\hat y_i)-\ln(y_i)
\right]^2
```

The implementation fits transformed variables:

```math
\log(k_1),\quad \log(E_{a1}),\quad \log(k_2),\quad \log(E_{a2})
```

This keeps all fitted parameters positive.

## Final Fitted Parameters

Primary nonlinear fit, excluding measurement `#18`:

| Parameter | Value |
|---|---:|
| `k1` | `0.014298745` |
| `Ea1` | `21419.5565 J/mol` |
| `Ea1` | `21.4196 kJ/mol` |
| `k2` | `0.0001178256` |
| `Ea2` | `10499.3564 J/mol` |
| `Ea2` | `10.4994 kJ/mol` |

The nonlinear fitted values are close to the linearized estimates, which supports the internal consistency of the regression.

## Model Diagnostics

### Observed vs. Predicted

The observed-vs-predicted plot uses positive rate magnitudes on log-log axes. Most points lie close to the 1:1 line across the full temperature range.

![Observed vs predicted rates](q2_observed_vs_predicted.png)

### Signed Residuals

Residuals are computed in the original signed-rate convention:

```math
\text{residual}
=
\left(\frac{d[A]}{dt}\right)_{\text{obs}}
-
\left(\frac{d[A]}{dt}\right)_{\text{pred}}
```

Measurement `#18`, which is excluded from fitting, has the largest residual.

![Signed residuals](q2_signed_residuals.png)

### Absolute Percent Error

Absolute percent error is computed as:

```math
\text{APE}
=
100
\left|
\frac{
\left(d[A]/dt\right)_{\text{obs}}
-
\left(d[A]/dt\right)_{\text{pred}}
}{
\left(d[A]/dt\right)_{\text{obs}}
}
\right|
```

The largest errors are:

| Measurement | Condition | Absolute percent error |
|---:|---|---:|
| `#18` | `[A]=80000 Pa`, `[C]=0 Pa`, `400 deg C`, `400 mg` | `15.58%` |
| `#24` | `[A]=80000 Pa`, `[C]=20000 Pa`, `400 deg C`, `400 mg` | `9.45%` |
| `#5` | `[A]=50000 Pa`, `[C]=0 Pa`, `400 deg C`, `100 mg` | `6.84%` |

![Absolute percent error](q2_absolute_percent_error.png)

## Reproducing the Results

Install dependencies:

```bash
pip install numpy pandas scipy matplotlib
```

Run the workflow:

```bash
python fit_gas_solid_kinetics.py
```

This regenerates:

- `q2_linearized_params.json`
- `q2_fit_params.json`
- `q2_arrhenius_regression_points.csv`
- `q2_inhibition_regression_points.csv`
- `q2_fit_results.csv`
- `q2_linearized_regressions.png`
- `q2_nonlinear_fit_diagnostics.png`
- `q2_regress_k1_ea1.png`
- `q2_regress_k2_ea2.png`
- `q2_observed_vs_predicted.png`
- `q2_signed_residuals.png`
- `q2_absolute_percent_error.png`

## Interpretation

The fitted apparent activation energy for reactant consumption is about `21.4 kJ/mol`, while the product-inhibition apparent activation energy is about `10.5 kJ/mol`. The positive `k2` term confirms that product `C` suppresses the observed rate, and the denominator structure captures that inhibition without fitting sample mass as a kinetic variable.

The sample-mass discrepancy at high temperature indicates that some measurements are likely influenced by finite heat transfer or transport limitations. Excluding measurement `#18` produces a physically interpretable intrinsic fit while still making the excluded point visible in the diagnostics.
