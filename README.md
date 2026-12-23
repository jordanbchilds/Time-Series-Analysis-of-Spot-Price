# Forecasting day-ahead electricity prices in Great Britain

How much can a time-series model improve on repeating the previous day's electricity prices? In the day-ahead market, producers and large consumers can use price forecasts to plan when to generate or use electricity. Changes in demand, wind and solar output can make yesterday's prices a poor guide, especially during price spikes.

This analysis compares eight forecasts from the seasonal ARIMA, vector autoregression (VAR) and GARCH families with a previous-day baseline. Each forecast covers all 24 hours of one UTC day.

In September 2020, **sARIMAt had the lowest mean absolute error (MAE)** and **sARIMA had the lowest root mean squared error (RMSE)**. Both reduced MAE by about 20% and RMSE by about 23% relative to the baseline. [Table 2](#day-ahead-forecast-accuracy) compares all nine forecasts.

## Data

The [data preparation notebook](Data%20Preparation/data_processing.ipynb) extracts Great Britain’s hourly series from the [Kaggle electricity dataset](https://www.kaggle.com/datasets/eugeniyosetrov/load-wind-and-solar-prices-in-hourly-resolution). [Open Power System Data](https://github.com/Open-Power-System-Data/time_series/blob/master/main.ipynb) describes the underlying data collection. The [original GB extract](Data/gb_energy_data.csv) contains 50,401 hourly timestamps from 31 December 2014 at 23:00 through 30 September 2020 at 23:00 UTC.

Prices vary by hour and day of the week. Figure 2 shows a morning peak on weekdays and a higher peak in the early evening. The correlation between observed prices 24 hours apart is 0.677, which motivates using the same hour on the previous day as a benchmark. The largest recorded price was £999/MWh at 18:00 UTC on 15 September 2016. The minimum was −£38.80/MWh at 14:00 UTC on 23 May 2020.

![Full price history and September 2020 detail](static/spot_price_data.png)

**Figure 1.** Hourly day-ahead prices over the full period (top) and the validation month (bottom). The shaded bands mark Saturdays in purple and Sundays in pink.

![Mean hourly price by day of the week](static/energy_price_by_day.png)

**Figure 2.** Mean price by UTC hour and day of the week across the dataset.

### Missing values and price transformation

The models use $Y_t = \log(1 + P_t)$, where $P_t$ is the hourly price in £/MWh. The original extract has 111 missing prices, 55 missing solar generation values, 41 missing wind generation values and 121 missing load forecasts. A further 64 prices are below −1, so they have no real-valued `log1p` transform. This leaves 175 gaps in the transformed price series.

The [imputation notebook](Data%20Preparation/data_filling_missing_values.ipynb) fits separate seasonal ARIMA models with `SARIMAX` and fills gaps with fitted values. The forecasting models use the [prepared data](Data/gb_energy_data_filled.csv). The imputation models were estimated on the full series before the split, so validation data could influence the fitted imputation parameters. The forecast comparison uses only original observations as targets.

## Methods

Training ends on 31 August 2020. The validation period covers the 30 days of September 2020. The seasonal ARIMA and GARCH notebooks refit each day using data through the preceding day. Their start and end dates are 730 days apart and both endpoints are included, giving **731 days** per window. The [VAR and VARX models](#var-and-varx) use 730 days per window.

### Naive forecast

For every hour $t$, the forecast is the observed price 24 hours earlier,

$$
\widehat{P}_t = P_{t-24}.
$$

For example, the forecast for midnight on 1 September is the price at midnight on 31 August, £30.40/MWh. The actual price was £32.90/MWh. The [baseline notebook](Analysis%20Scripts/naive_prediction.ipynb) shifts the full hourly series before selecting September, so the first day has all 24 forecasts. The baseline requires no fitted parameters.

### Seasonal ARIMA

The [single-series notebook](Analysis%20Scripts/arima_fitting.ipynb) models the hourly price series with daily seasonality. A seasonal autoregressive integrated moving average model combines lagged values and past innovations after differencing. With optional explanatory variables, the regression with seasonal ARIMA errors takes the form

$$
\Phi(L^s)\phi(L)(1-L)^d(1-L^s)^D
\left(Y_t-\boldsymbol{\beta}^{\mathsf T}\boldsymbol{x}_t\right)
= \Theta(L^s)\theta(L)\epsilon_t.
$$

Here $L^j Y_t = Y_{t-j}$. The polynomials $\phi$ and $\Phi$ describe ordinary and seasonal autoregressive terms, while $\theta$ and $\Theta$ describe moving-average terms. The differencing orders are $d$ and $D$, and $s$ is the seasonal period. The regression term is omitted for sARIMA.

The notebook uses `auto_arima` to select orders by Akaike information criterion (AIC) on the last 100 training days. It then fits `SARIMAX` and forecasts 24 hourly steps. The saved training summaries report the following orders.

| Model | Ordinary order $(p,d,q)$ | Seasonal order $(P,D,Q,s)$ | Explanatory variables |
|:--|:--|:--|:--|
| sARIMA | (1, 1, 2) | (1, 1, 2, 24) | None |
| sARIMAX | (2, 1, 2) | (0, 0, 1, 24) | Previous day's wind and solar generation, day-ahead load forecast, Saturday and Sunday indicators |

The continuous explanatory variables in sARIMAX and GARCH-ARX use `log1p`. Generation is lagged by 24 hours, while the load forecast and weekend indicators refer to the forecast day.

In Figures 3–6, the blue line is the point forecast and the shading shows the nominal 95% prediction interval. The dashed black line shows the transformed price series. Most panels plot the filled series, including the final hour that is excluded from scoring.

![sARIMA and sARIMAX forecasts](static/arima_predictions.png)

**Figure 3.** September forecasts from sARIMA (top) and sARIMAX (bottom).

### Hour-specific seasonal ARIMA

The [hour-specific notebook](Analysis%20Scripts/arimat_fitting.ipynb) fits 24 separate daily series, one per UTC hour. Each series uses a weekly seasonal period of seven days. Order selection uses the last 730 daily observations for that hour. Each model forecasts one step, and the 24 forecasts together form the next day's price profile.

The **sARIMAXt** label needs care. Order selection uses the explanatory variables, but the subsequent `SARIMAX` calls pass `X` or `x` instead of `exog`. The notebook reports that these arguments were ignored. The saved forecasts therefore reflect different order choices, and cannot establish the benefit of adding regressors to the hour-specific fits.

![Hour-specific sARIMAt and sARIMAXt forecasts](static/arimat_predictions.png)

**Figure 4.** Hour-specific forecasts labelled sARIMAt (top) and sARIMAXt (bottom).

### VAR and VARX

The [VAR notebook](Analysis%20Scripts/varx_fitting.ipynb) groups each day's 24 transformed prices into a vector $\boldsymbol{Y}_d$. A vector autoregression allows every hour to depend on every hour of previous days,

$$
\boldsymbol{Y}_d = \boldsymbol{c} + \sum_{i=1}^{p} A_i\boldsymbol{Y}_{d-i}
+ B\boldsymbol{x}_d + \boldsymbol{\epsilon}_d.
$$

Each $A_i$ is a $24 \times 24$ matrix. VAR omits the regression term. VARX uses the previous day's 24 solar and 24 wind generation values on their original scale. The notebook rebuilds the predictor matrix before fitting, dropping the load forecast and weekend indicators. Both fits select eight daily lags by AIC from a search up to 40 lags.

Both models refit on the **730 complete days immediately before each forecast day**. The window advances by one day and includes completed validation days. For example, the forecast for 30 September uses prices through 29 September, with 22–29 September supplying the last eight daily price vectors. VARX aligns the lagged generation inputs to the same window and uses 29 September's generation for the 30 September forecast.

![VAR and VARX forecasts](static/var_predictions.png)

**Figure 5.** Daily vector forecasts from VAR (top) and VARX (bottom).

### GARCH

The [GARCH notebook](Analysis%20Scripts/garch_fitting.ipynb) combines an autoregressive mean with generalised autoregressive conditional heteroskedasticity (GARCH), which allows the conditional variance to change over time. The mean can include the explanatory variables used by sARIMAX. With lag set $\mathcal{L}$ and standard normal innovations $z_t$, the model is

$$
\begin{aligned}
Y_t &= c + \sum_{j\in\mathcal{L}}\phi_j Y_{t-j}
       + \boldsymbol{\beta}^{\mathsf T}\boldsymbol{x}_t + \epsilon_t, \\
\epsilon_t &= \sigma_t z_t, \\
\sigma_t^2 &= \omega + \sum_{i=1}^{p}\alpha_i\epsilon_{t-i}^2
                   + \sum_{j=1}^{q}\beta_j\sigma_{t-j}^2.
\end{aligned}
$$

The notebook compares candidate orders by training AIC. GARCH-AR uses mean lags 1 and 24 without regressors and variance orders $(p,q)=(4,0)$. GARCH-ARX uses mean lags 1, 2 and 24 with regressors and variance orders $(2,3)$. The shaded bands use the forecast mean plus or minus 1.96 forecast standard deviations.

![GARCH-AR and GARCH-ARX forecasts](static/garch_predictions.png)

**Figure 6.** GARCH-AR (top) and GARCH-ARX (bottom). The prediction intervals widen after some large price movements.

## Results

### Training fit

**Table 1.** Training log-likelihood, AIC and errors on the `log1p` scale. Log-likelihood and AIC come from the saved notebook summaries. The hour-specific models sum these values across 24 fits. The VAR implementation reports a normalised AIC, and the models use different samples and likelihoods. These AIC values do not support a ranking across families. The naive forecast has no fitted likelihood or AIC.

| Model | Log-likelihood | AIC | MAE | RMSE |
|:--|--:|--:|--:|--:|
| sARIMA | 29,752.65 | −59,491.31 | 0.0776 | 0.1331 |
| sARIMAX | 24,602.56 | −49,183.13 | ≈0.0869 | ≈0.1475 |
| sARIMAt | −620.07 | 1,482.13 | 0.1252 | 0.2499 |
| sARIMAXt | −1,814.51 | 3,825.01 | 0.1275 | 0.2531 |
| VAR | 45,739.87 | −108.00 | 0.1109 | 0.1692 |
| VARX | 46,720.87 | −107.83 | 0.1083 | 0.1642 |
| GARCH-AR | 33,151.18 | −66,286.35 | 0.1049 | 0.2025 |
| GARCH-ARX | 34,286.81 | −68,543.62 | 0.1011 | 0.1947 |

Three details affect the interpretation of these training errors.

- **sARIMAX** drops the first 24 hours to construct lagged predictors. The original scoring cell paired the fitted values with observations 24 hours too early. The approximate errors above use the saved summary's rounded coefficients and match observations by timestamp. A separate refit reached its iteration limit and gave MAE 0.0869 and RMSE 0.1476.
- **VAR and VARX** errors start on the first fitted day, excluding the initial days for which the models have no fitted values.
- **sARIMAt and sARIMAXt** errors are the saved notebook outputs. The training cells refer to inconsistent variable and column names, and some fits raised convergence warnings. Refitting the saved sARIMAt orders gave slightly different training errors (MAE 0.1254, RMSE 0.2503).

### Day-ahead forecast accuracy

**Table 2.** Forecast errors for the **719 observed hours** in September 2020. The price at 23:00 UTC on 30 September is missing. All models are scored on the same hours, including sARIMAX, whose original scoring cell included the filled final value.

| Forecast | MAE | RMSE | MAE reduction | RMSE reduction |
|:--|--:|--:|--:|--:|
| **Naive (previous day)** | **0.1699** | **0.2418** | — | — |
| sARIMA | 0.1361 | **0.1850** | 19.9% | **23.5%** |
| sARIMAX | 0.1588 | 0.2199 | 6.5% | 9.1% |
| sARIMAt | **0.1354** | 0.1855 | **20.3%** | 23.3% |
| sARIMAXt | 0.1490 | 0.2025 | 12.3% | 16.3% |
| VAR | 0.1429 | 0.1914 | 15.9% | 20.9% |
| VARX | 0.1521 | 0.1971 | 10.5% | 18.5% |
| GARCH-AR | 0.1778 | 0.2459 | −4.7% | −1.7% |
| GARCH-ARX | 0.1747 | 0.2425 | −2.9% | −0.3% |

MAE averages absolute errors. RMSE takes the square root of the mean squared error and gives larger misses more weight. Both use `log1p` prices, so the figures are in transformed units. Each reduction is $100 \times (1 - \text{model error}/\text{naive error})$, calculated before rounding. A negative reduction means the previous-day forecast was more accurate.

All four seasonal ARIMA forecasts and both VAR forecasts beat the baseline on both measures. VAR ranked third on both MAE and RMSE. Adding lagged generation in VARX increased both errors relative to VAR. The baseline beat both GARCH forecasts.

### Reproduce the forecast comparison

Run [`naive_prediction.ipynb`](Analysis%20Scripts/naive_prediction.ipynb) from the repository root or the `Analysis Scripts` directory with NumPy and pandas installed. It writes [the 720 previous-day forecasts](Analysis%20Scripts/Predictions/naive_validation_data_predictions.csv) and compares them with the [saved model forecasts](Analysis%20Scripts/Predictions) by UTC timestamp. It also reports a previous-week benchmark separately. No model refitting is required to reproduce Table 2.

### Residual diagnostics

The sARIMA residuals in Figure 7 have heavier tails than a normal distribution. The GARCH-ARX residuals in Figure 8 lie closer to the reference line through the centre, but both tails still deviate. These plots describe the distribution of training residuals. They cannot establish whether the prediction intervals achieve 95% coverage on future days.

![sARIMA residual histogram and normal Q–Q plot](static/sarima_std_residuals.png)

**Figure 7.** Standardised sARIMA forecast errors and the standard normal density (left), with a normal Q–Q plot of scaled residuals (right).

![GARCH-ARX residual histogram and normal Q–Q plot](static/garcharx_std_residuals.png)

**Figure 8.** Standardised GARCH-ARX residuals and the standard normal density (left), with a normal Q–Q plot (right).

## Conclusion

For this month, the choice between sARIMAt and sARIMA depends on how heavily large misses are penalised. Their errors differ by less than 0.001 on both measures. The improvement over repeating yesterday's prices is much larger.

The results cover one month, and several optimisation runs raised convergence warnings. A stronger comparison would repeat the exercise across seasons, estimate imputation models on training data alone and pass the regressors explicitly to the hour-specific sARIMAX fits.
