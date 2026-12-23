# Data Sources

The NFL play-by-play data used in this project was obtained from
[nflverse](https://github.com/nflverse/nflverse-data) using the
[nflreadpy](https://github.com/nflverse/nflreadpy) Python package.

The upstream nflverse-data repository is licensed under
[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).

The datasets included in this repository have been modified through
column selection, filtering, cleaning, target definition,
feature engineering, and statistical aggregation.

## Included Datasets

| File | Description |
|---|---|
| `nfl_pbp_2023_2025_reduced.parquet` | Historical play-by-play data |
| `nfl_pbp_2026_cutoff_2026-12-21.parquet` | Frozen independent test data |
| `historical_replay_2026.parquet` | Processed historical replay dataset |
| `historical_team_stats.csv` | Historical team tendencies |
| `team_data.csv` | Team metadata, colors, and external logo URLs |

## Evaluation Cutoff

The independent test dataset contains eligible completed games
from the 2026 NFL season before December 21, 2026.

The evaluation dataset is intentionally frozen to ensure
reproducibility of the reported model performance.

## Attribution and Trademarks

Data credit: nflverse and its respective data contributors.

NFL team names, logos, and trademarks belong to their
respective owners and are not covered by the project's
software license.

This is an independent educational and research project.
It is not affiliated with or endorsed by the NFL or its teams.