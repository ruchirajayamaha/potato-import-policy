# Study inputs and provenance

[Overview](../README.md) · [Execution guide](execution_guide.md) · [File manifest](../data/MANIFEST.yaml) · [Bibliography](../references/references.bib)

## What is available

The input manifest records the expected paths, sources, coverage, units, row counts and SHA-256 values for nine study files. This edition distributes that metadata and the code. Observations, downloaded documents and result files are held separately. Permission to redistribute the DCS, HARTI and CBSL material remains unconfirmed.

For exact reproduction, use authorized copies of the original nine files. Place them at the paths below, relative to the project root. A fresh transcription or a newer release from a source institution may differ from the recorded study inputs.

| Local path | Rows | First period | Last period | Use |
|---|---:|---|---|---|
| `data/raw/potato_supply.csv` | 139 | 2006-11 | 2018-05 | Study A supply series |
| `data/raw/potato_price.csv` | 78 | 2018-06 | 2024-11 | Study B price and import series |
| `data/processed/scl_potato_orders.csv` | 27 | 2017-11-09 | 2025-11-25 | Special Commodity Levy orders |
| `data/processed/scl_potato_monthly.csv` | 97 | 2017-11 | 2025-11 | Monthly levy series |
| `data/processed/ccpi_monthly.csv` | 155 | 2014-01 | 2026-11 | Deflator |
| `data/processed/usdlkr_monthly.csv` | 102 | 2017-01 | 2025-06 | Exchange rate |
| `data/processed/dcs_potato_production_cropyear.csv` | 12 | 2007 | 2018p | Supply integrity check |
| `data/processed/cbsl_potato_prices_monthly.csv` | 79 | 2018-06 | 2024-12 | Robustness price series |
| `data/processed/cbsl_potato_prices_daily.csv` | 321 | 2018-06-01 | 2024-12-31 | Robustness price series (daily) |

## Sources and limits

- **Production.** The author compiled monthly district production from Sri Lanka's Department of Census and Statistics [Highland Crops, table CO3-1](https://www.statistics.gov.lk/Agriculture/StaticalInformation/Highlandcrops/Potato). The two district series cover November 2006 to May 2018. Recorded zero months are retained. The crop-year totals provide a separate cross-check.
- **Prices and imports.** The author manually compiled local and imported retail prices in LKR/kg and monthly import quantities in MT from HARTI Food Information Bulletins. The original records do not identify the issue, market or weekly averaging rule for each entry. Five price months and eight quantity months are missing. The main sample excludes April 2020 through April 2021. No missing price or import quantity is filled in. An exact reconstruction from bulletins alone cannot be assured.
- **Levy.** The orders concern HS 0701.90. The evidence field distinguishes Extraordinary Gazettes from secondary and inferred Global Trade Alert records. Five windows rely on secondary or inferred evidence. The main monthly series averages rates by days in force. The [levy script](../scripts/data_preprocessing/build_scl_monthly.py) uses the original order table.
- **Inflation and foreign exchange.** The [DCS price indices](https://www.statistics.gov.lk/InflationAndPrices/StaticalInformation/MonthlyCCPI) are linked at January 2022. The exchange rate comes from the [World Bank Global Economic Monitor](https://api.worldbank.org/v2/country/LKA/indicator/DPANUSSPB?source=15&format=json&date=2017M01:2025M06). The [construction script](../scripts/data_preprocessing/build_ccpi_fx.py) expects two original DCS PDFs and the World Bank JSON response to rebuild these series. The main analysis reads the prepared CSV files.
- **Price comparison.** The CBSL [Daily Price Reports](https://www.cbsl.gov.lk/en/statistics) were retrieved from Internet Archive captures. Ten of 321 reports could not be parsed. The monthly counts identify how many observations support each average. The [parser](../scripts/data_preprocessing/parse_cbsl_price_reports.py) extracts daily fields from local PDFs. Adding the capture URLs and assembling monthly averages require separate steps. These comparison records cannot establish the missing HARTI issue or market information.

## Exact column headings

The headings below preserve original spelling and spacing, including the manually entered price headings. They contain no observation rows.

**`potato_supply.csv`**

```text
Year,Month,Nuwara Eliya,Badulla
```

**`potato_price.csv`**

```text
Year,Month,Local_Price (Rs),Imprted _price (Rs),Imported Quantity (MT)
```

**`scl_potato_orders.csv`**

```text
order_no,gazette_date,effective_from,effective_to,scl_lkr_per_kg,previous_lkr_per_kg,evidence,source_url,notes
```

**`scl_potato_monthly.csv`**

```text
Year,Month,scl_lkr_per_kg_daywtd,scl_lkr_per_kg_monthend,days_covered,days_in_month,weakest_evidence,orders
```

**`ccpi_monthly.csv`**

```text
Year,Month,ccpi_2013_100,ccpi_2021_100,ccpi_linked_2021_100,linked_method
```

**`usdlkr_monthly.csv`**

```text
Year,Month,lkr_per_usd_avg
```

**`dcs_potato_production_cropyear.csv`**

```text
crop_year,period,nuwara_eliya_mt,badulla_mt,other_districts_mt,national_total_mt,nuwara_eliya_ha,badulla_ha,other_districts_ha,national_total_ha,other_flag
```

**`cbsl_potato_prices_monthly.csv`**

```text
Year,Month,local_wh_pettah,local_wh_dambulla,local_rt_pettah,local_rt_dambulla,local_rt_narahenpita,imp_wh_pettah,imp_wh_dambulla,imp_rt_pettah,imp_rt_dambulla,imp_rt_narahenpita,n_local_wh_pettah,n_local_wh_dambulla,n_local_rt_pettah,n_local_rt_dambulla,n_local_rt_narahenpita,n_imp_wh_pettah,n_imp_wh_dambulla,n_imp_rt_pettah,n_imp_rt_dambulla,n_imp_rt_narahenpita,user_covid_gap
```

**`cbsl_potato_prices_daily.csv`**

```text
date,status,local_wh_pettah,local_wh_dambulla,local_rt_pettah,local_rt_dambulla,local_rt_narahenpita,imp_wh_pettah,imp_wh_dambulla,imp_rt_pettah,imp_rt_dambulla,imp_rt_narahenpita,archive_url
```

## Historical material

The manifest lists two excluded files from the earlier project. The analysis never uses those forecasts or imputed quantities as observations. One archive test reads the older combined file solely to compare historical calculations. The [execution guide](execution_guide.md) gives separate commands for the three levels of testing.
