# Literature search log

This log documents the searches behind Chapter 2 of the thesis so that they can be repeated. It records what was found, what could and could not be opened, and how each item was used. The searches were run on 4 December 2026, and selected items were checked again on 9 December 2026.

"Full text" means that the relevant passages were located in the text of the published document. "Abstract" and "metadata" mean that only the abstract or the bibliographic record was available. Items with abstract or metadata access are cited only for what the abstract or record states.

## Search strategy

- **Search tools:** one general-purpose web search engine (29 queries), publisher pages and the Crossref REST API for bibliographic records. Scopus and Web of Science were not available.
- **Included:** peer-reviewed articles, books and official reports that bear directly on a modelling or inference decision. Priority was given to Sri Lankan evidence on potatoes or the Special Commodity Levy, then to South Asian or small-market agricultural work, and then to international methodological work. Items from 2021–2026 were preferred where they exist; older sources are kept for established theorems and tests.
- **Excluded:** news articles and commentary as evidence of an effect, market-research reports, preprints presented as peer-reviewed work, and duplicate versions of the same study.
- **Limitation:** statements that no study was found describe the outcome of this search. They do not show that no such study exists.

## Queries of 4 December 2026

| No. | Topic of query | Outcome | Access | Use |
|---|---|---|---|---|
| 1 | Ibañez and Monterola (2023), global crop-production forecasting | Global transformer trained on 10,949 quarterly Philippine crop series | abstract | Study A: a global model needs a large panel of related series |
| 2 | Agustina et al. (2025), monthly red-chili production | SARIMA compared with bagged exponential smoothing | abstract; full text on 9 December | Study A: precedent for an exponential-smoothing candidate |
| 3–4 | HARTI Research Report 249 | Report identified; the first address returned an error | not opened on 4 December; full text on 9 December | supply-chain context |
| 5 | Sabaragamuwa University policy brief on the levy | Not found by the search engine | not found on 4 December; full text on 9 December | closest Sri Lankan predecessor |
| 6 | Potato levy and farmers in Sri Lanka | Sandika, Sewwandi and Senarath (2026), tax burden on maize, potato and big onion | abstract | related Sri Lankan study with a different question |
| 7 | Cavallo et al. (2021), tariff pass-through | High pass-through at the border, limited pass-through at retail | abstract | Study B: border and retail pass-through can differ |
| 8 | Emediegwu and Rogna (2024), international price transmission | Strong transmission for most staple commodities | abstract | Study B: recent evidence |
| 9 | Lokuge et al. (2019), food demand in Sri Lanka | Bibliographic record confirmed; full text refused | metadata; full text on 9 December | Study C: elasticity |
| 10 | More recent potato demand elasticity for Sri Lanka | None found at potato level | abstracts | Study C: reason for keeping the food-group proxy with a wide band |
| 11 | Datta and Du (2012), HAC with missing observations | Amplitude-modulated and equal-spacing estimators | abstract | Study B: calendar-time and row-adjacent HAC |
| 12 | Okpanachi et al. (2022), goal programming for farm plans | Record confirmed | metadata | Study C: related application |
| 13 | Mardani Najafabadi et al. (2023), interval meta-goal programming | Record confirmed | metadata | Study C: related application |
| 14 | Tariff-rate quotas and multi-objective optimisation | No recent study found | – | stated as a search outcome |
| 15 | Barber et al. (2023), conformal prediction beyond exchangeability | Bound on the loss of coverage | abstract | Study A: nominal rather than guaranteed coverage |
| 16 | Recent monthly agricultural forecasting comparisons | Mixed evidence on complex models | abstracts | background; not cited |
| 17 | Potato market integration in Sri Lanka | No formal transmission or cointegration study found | – | stated as a search outcome |
| 18 | Import demand for potatoes in Sri Lanka | AgEcon Search record 339096; full text refused; authors and year not confirmed | abstract | not cited |
| 19 | Lee et al. (2022), weak instruments | tF procedure for a single instrument | abstract | Study B: weak-instrument inference |
| 20 | Feenstra et al. (2018), Armington elasticity | The DOI first tried belongs to another paper | record confirmed on 9 December | conceptual background |
| 21 | Petropoulos et al. (2022), forecasting review | Record confirmed | metadata | Study A: practice reference |
| 22 | Food-price inflation in Sri Lanka | Malaviarachchi and Korale-Gedara (2025); exchange rate a key driver | abstract | Study B: exchange-rate and crisis controls |
| 23 | Kripfganz and Schneider (2020), bounds test | Asymptotic critical values unreliable in small samples | abstract | Study B: no bounds test |
| 24 | Zaffran et al. (2022), adaptive conformal inference | Method for time series | abstract | background; not cited |
| 25 | Andrews, Stock and Sun (2019), weak instruments | Review of theory and practice | abstract | Study B |
| 26 | Colapinto et al. (2017), goal programming review | Record confirmed after correction of the DOI | metadata | Study C |
| 27 | Import restrictions and consumer prices in Sri Lanka | News and commentary only | – | not cited |
| 28 | Makridakis et al. (2022), M5 competition | Record confirmed | metadata | Study A |
| 29 | CBSL Annual Report 2022, Chapter 4 | Chapter located | partial; text of p. 145 on 9 December | price context |

## Documents checked again on 9 December 2026

| Document | What was checked | Use in the thesis |
|---|---|---|
| Lokuge, Zivkovic, Lange and Chidmi (2019), *International Food and Agribusiness Management Review* 22(5), doi:10.22434/IFAMR2019.0031 | Table 4, p. 724: the entry in the Yams row and Yams column is −0.88 (significant at 1%), an uncompensated elasticity based on HIES 2012/13 unit values. The article does not define a potato-only estimate. | magnitude 0.88, used as a food-group proxy; the ±50% band is an assumption of the thesis |
| Agustina, Fitrianto and Indahwati (2025), *Jurnal Ilmu Pertanian Indonesia* 30(2), 333–339, doi:10.18343/jipi.30.2.333 | Table 3, p. 338: test MAPE 7.06 (SARIMA) and 8.09 (bagged Holt–Winters) for 2020–2021. The MAPE of 5.39 (p. 338) refers to the selected model's forecasts for 2022. | precedent for including a seasonal exponential-smoothing model |
| Udara, Amarasighe and Wickramasinghe (2021), *Policy Insights 2021*, pp. 71–75, Sabaragamuwa University of Sri Lanka | Preliminary undergraduate research in Badulla District: regression on wholesale prices (62% of variation explained) and a survey of 70 farmers. Not peer reviewed. The second author's name is spelled as printed. | closest Sri Lankan predecessor; no causal or national claim |
| HARTI Research Report 249 (October 2022), ISBN 978-624-5973-29-8 | Imports (p. 26), price determination and seasonal indices (p. 28), levy revisions 2010–2020 (pp. 30–32), market margins (pp. 52–53) | supply-chain context; no number taken |
| CBSL Annual Report 2022, Chapter 4 | p. 145: caption, source and units of Figure 4.6 and the statement of a levy of Rs 20/kg from 15 June 2022, which agrees with Gazette 2284/03. The plotted lines were not read. | context and consistency check |
| Feenstra, Luck, Obstfeld and Russ (2018), *Review of Economics and Statistics* 100(1), 135–150, doi:10.1162/REST_a_00696 | Crossref record only | conceptual background |

## Bibliographic records

The records of the recent journal articles cited in the thesis were checked against Crossref. Datta and Du (2012) is a Federal Reserve International Finance Discussion Paper (No. 1060) without a Crossref DOI and is cited from the series record.
