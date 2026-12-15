# CoastAction

[Compare sampling plans across four study areas](https://priyarnbhayani.github.io/#coast)

Darshil and I looked at where to collect four water samples. We compared two reasons for visiting a site. One was a high estimate of chlorophyll-a. The other was a gap between the satellite reading and the marine model’s estimate. In Skagerrak, the plan that covered more nearby cells also left the average cell farther from a sampling site.

![Kattegat source disagreement map, four visits and strategy comparison](docs/kattegat.png)

## Try the four saved cases

Use Python 3.12. Run these commands from the repository root in an activated virtual environment.

```sh
python -m pip install --require-hashes -r requirements.lock
python -m streamlit run streamlit_app.py --server.address 127.0.0.1
```

The demo uses saved candidate grids. No Copernicus account or network request is needed after installation. Choose **Kattegat**, switch between the two priorities and compare the selected sites. Change the visit budget from three to five. Download the suggested locations and reasons as CSV.

## A decision with competing objectives

In Kattegat, the disagreement plan covers **20 of 324** valid model cells (6.2%) within 2 km of four sites. It chooses from the 208 cells with comparable satellite data. With the high-chlorophyll objective, the balanced plan covers **19 of 324** (5.9%). Disagreement flags where to investigate. It cannot establish which source is right.

The balanced planner greedily combines relative signal rank (65%) and incremental coverage (35%). All three methods use 2 km minimum spacing. These are demonstration settings. Coverage counts grid centres, and the score is a relative priority.

| Saved case · high chlorophyll · four visits | Spread sites | Highest model values | Balanced |
|---|---:|---:|---:|
| [Helsinki · 6 Nov 2026](demo/helsinki/comparison.csv) | 4.7% | 6.1% | 9.4% |
| [Skagerrak · 10 Aug 2023](demo/skagerrak/comparison.csv) | 2.8% | 1.8% | 4.0% |
| [Landskrona · 15 Jul 2023](demo/landskrona/comparison.csv) | 12.1% | 12.9% | 15.5% |
| [Kattegat · 28 Oct 2026](demo/kattegat/comparison.csv) | 4.3% | 4.3% | 5.9% |

The two approaches give different results when measured by distance. In Skagerrak, the mean distance from a grid cell to the nearest visit was 12.2 km for spread sites and 20.6 km for the balanced plan. A monitoring team concerned with regional representation might choose the spread plan.

## Evidence and limits

CoastAction compares coastal sampling plans with two baseline strategies and updates the choice of sites as new observations arrive. Independent field validation is still needed.

Each [case](demo) contains a mission, processed candidate grid, original comparison and benchmark rows. Across 144 archived method runs, 128 completed, 15 were classified infeasible and one search was incomplete. Run `python -m pytest -q` to check the implementation, including whether the planner reproduces all twelve original four-visit selections. On Windows use a short checkout and a short temporary directory. For the PDF consistency tests, install `python -m pip install pypdf==7.4.0` if the system `pdftotext` utility is unavailable or fails to read from standard input.

- Model and satellite comparisons use the same UTC day and require at least 25% valid satellite coverage per cell. Helsinki has no qualifying same-day satellite comparison.
- [Experimental Gaussian process updates](src/coastaction/planning/adaptive.py) condition log chlorophyll residuals on observations. Only four historical matches were available in Skagerrak and one in Landskrona. Independent field benefit and model calibration remain open questions.
- Access, safe navigation, travel time and ecological status are outside the demonstrated results. The demo excludes operational restrictions and seabed filters.
- The [original research workspace](src/coastaction/ui/workspace.py) remains available with `?workspace=1` appended to the local URL. Its import, replay and export workflows require additional inputs. The raw archives, converted notebooks and full saved runs remain separate. Historical manifests and verification records refer to the original package.

## Sources and credit

The four examples use saved grids. Rebuilding them from the original marine data requires separate downloads and your own Copernicus account.

Generated using E.U. Copernicus Marine Service Information. [Baltic biogeochemical model](https://doi.org/10.48670/moi-00009) · [Ocean colour](https://doi.org/10.48670/moi-00079) · [In situ observations](https://doi.org/10.48670/moi-00032). Coastline from Natural Earth. Research seabed fixture from EMODnet Bathymetry 2022. Two catalogue snapshots omit contact addresses.

CoastAction is a collaborative hackathon project by Priya Bhayani and Darshil. This portfolio edition adds a compact case explorer and regression tests with Codex assistance. Check data, media and team permissions before redistributing this work.
