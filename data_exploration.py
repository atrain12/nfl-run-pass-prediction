# %% Imports
import nflreadpy as nfl
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from config import TEAM_DATA_PATH

# %% Data Collection
df = nfl.load_pbp(2025).to_pandas()

# %% Data Exploration
print(df.shape)
print(df.head())
print(df.columns.tolist())
#print(df["play_type"].value_counts(normalize=True) * 100)

#%% Data Cleaning
df_clean = df[df["play_type"].isin(["pass", "run"])].copy()
df_clean["target"] = df_clean["play_type"]
df_clean.loc[df_clean["qb_scramble"] == 1, "target"] = "pass"

#%% Exercise
n_sacks = df_clean["sack"].sum()
n_scrambles = df_clean["qb_scramble"].sum()
print("number of sacks: " + str(n_sacks))
print("number of scrambles: " + str(n_scrambles))
n_pass = (df_clean["target"] == "pass").sum()
n_run = (df_clean["target"] == "run").sum()
print("number of passes: " + str(n_pass))
print("number of runs: " + str(n_run))
print("percentage of passes: " + str(n_pass / (n_pass + n_run) * 100))
print("percentage of runs: " + str(n_run / (n_pass + n_run) * 100))

# %% Down Analysis
down_stats_pct = pd.crosstab(
    df_clean["down"],
    df_clean["target"],
    normalize="index"
) * 100
print(down_stats_pct)
down_stats_pct.plot(kind="bar", stacked=True)

# %% Down and Distance Analysis
df_clean["distance_category"] = pd.cut(
    df_clean["ydstogo"],
    bins=[0, 3, 6, 10, 17, np.inf],
    labels=["Short", "Medium", "Long", "Very Long", "Parkplatz"],
    include_lowest=True
)
down_distance_stats = pd.crosstab(
    [df_clean["down"], df_clean["distance_category"]],
    df_clean["target"],
    normalize="index"
) * 100

print(down_distance_stats)

# %% Down & Distance Heatmap
pass_heatmap = down_distance_stats["pass"].unstack()
plt.figure(figsize=(10, 5))

sns.heatmap(
    pass_heatmap,
    annot=True,
    fmt=".1f",
    cmap="Blues",
    vmin=0,
    vmax=100,
    linewidths=0.5,
    cbar_kws={"label": "Pass Probability (%)"}
)

plt.title("Pass Probability by Down and Distance")
plt.xlabel("Distance Category")
plt.ylabel("Down")
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()

# %% Field Position Analysis
df_clean["field_position_category"] = pd.cut(
    df_clean["yardline_100"],
    bins=[0, 6, 21, 51, 91, np.inf],
    labels=["Goal Line", "Red Zone", "Opponent Territory",
            "Own Territory", "Backed Up"],
    right=False
)
print(df_clean["field_position_category"].value_counts())

# %% Percentage of Passes by Field Position
n_pass_backed_up = (
    (df_clean["target"] == "pass") &
    (df_clean["field_position_category"] == "Backed Up")
).sum()

n_pass_own_territory = (
    (df_clean["target"] == "pass") &
    (df_clean["field_position_category"] == "Own Territory")
).sum()

n_pass_opponent_territory = (
    (df_clean["target"] == "pass") &
    (df_clean["field_position_category"] == "Opponent Territory")
).sum()

n_pass_red_zone = (
    (df_clean["target"] == "pass") &
    (df_clean["field_position_category"] == "Red Zone")
).sum()

n_pass_goal_line = (
    (df_clean["target"] == "pass") &
    (df_clean["field_position_category"] == "Goal Line")
).sum()

n_backed_up = (df_clean["field_position_category"] == "Backed Up").sum()
n_own_territory = (df_clean["field_position_category"] == "Own Territory").sum()
n_opponent_territory = (df_clean["field_position_category"] == "Opponent Territory").sum()
n_red_zone = (df_clean["field_position_category"] == "Red Zone").sum()
n_goal_line = (df_clean["field_position_category"] == "Goal Line").sum()

pass_percentage_backed_up = n_pass_backed_up / n_backed_up * 100
print(f"Percentage of passes when backed up: {pass_percentage_backed_up:.2f}%")
print(f"Percentage of passes in own territory: {n_pass_own_territory / n_own_territory * 100:.2f}%")
print(f"Percentage of passes in opponent territory: {n_pass_opponent_territory / n_opponent_territory * 100:.2f}%")
print(f"Percentage of passes in red zone: {n_pass_red_zone / n_red_zone * 100:.2f}%")
print(f"Percentage of passes at goal line: {n_pass_goal_line / n_goal_line * 100:.2f}%")

# %% Score Differential and Game Time Analysis

# Exclude overtime for this analysis
df_regulation = df_clean[df_clean["qtr"] <= 4].copy()

# Score differential categories
df_regulation["score_category"] = pd.cut(
    df_regulation["score_differential"],
    bins=[-np.inf, -8, 0, 1, 9, np.inf],
    labels=[
        "Trailing 2+ Scores",
        "Trailing 1 Score",
        "Tied",
        "Leading 1 Score",
        "Leading 2+ Scores"
    ],
    right=False
)

# Remaining game time categories
df_regulation["time_category"] = pd.cut(
    df_regulation["game_seconds_remaining"],
    bins=[-1, 120, 300, 900, 1800, np.inf],
    labels=[
        "Final 2 Minutes",
        "Final 5 Minutes",
        "Early 4th Quarter",
        "3rd Quarter",
        "1st Half"
    ],
    right=True
)

# %% Score Differential Statistics

score_stats = pd.crosstab(
    df_regulation["score_category"],
    df_regulation["target"]
)

score_stats_pct = pd.crosstab(
    df_regulation["score_category"],
    df_regulation["target"],
    normalize="index"
) * 100

print(score_stats)
print(score_stats_pct)

score_stats_pct.plot(
    kind="bar",
    stacked=True,
    figsize=(10, 5),
    color=["royalblue", "orange"]
)

plt.title("Playcalling by Score Differential")
plt.xlabel("Score Differential")
plt.ylabel("Percentage (%)")
plt.xticks(rotation=30)
plt.legend(title="Play Type")
plt.tight_layout()
plt.show()

# %% Combined Score and Game Time Analysis

score_time_stats = pd.crosstab(
    [df_regulation["score_category"],
     df_regulation["time_category"]],
    df_regulation["target"],
    normalize="index"
) * 100

print(score_time_stats)

# %% Score and Game Time Heatmap

score_time_heatmap = score_time_stats["pass"].unstack()

time_order = [
    "1st Half",
    "3rd Quarter",
    "Early 4th Quarter",
    "Final 5 Minutes",
    "Final 2 Minutes"
]

score_time_heatmap = score_time_heatmap.reindex(columns=time_order)

plt.figure(figsize=(12, 6))

sns.heatmap(
    score_time_heatmap,
    annot=True,
    fmt=".1f",
    cmap="Blues",
    vmin=0,
    vmax=100,
    linewidths=0.5,
    cbar_kws={"label": "Pass Probability (%)"}
)

plt.title("Pass Probability by Score Differential and Game Time")
plt.xlabel("Game Time")
plt.ylabel("Score Differential")
plt.xticks(rotation=20)
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()

# %% Offensive Team Tendencies
offense_stats = pd.crosstab(
    df_clean["posteam"],
    df_clean["target"],
    normalize="index"
) * 100

offense_stats = offense_stats.sort_values(
    by="pass",
    ascending=False
)

print(offense_stats)

offense_stats.plot(
    kind="barh",
    stacked=True,
    figsize=(10, 12),
    color=["royalblue", "orange"]
)

plt.title("Offensive Playcalling Tendencies by Team")
plt.xlabel("Percentage (%)")
plt.ylabel("NFL Team")
plt.axvline(x=60.31, color="black", linestyle="--")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

# %% Defensive Team Tendencies
defense_stats = pd.crosstab(
    df_clean["defteam"],
    df_clean["target"],
    normalize="index"
) * 100

defense_stats = defense_stats.sort_values(
    by="pass",
    ascending=False
)

print(defense_stats)

defense_stats.plot(
    kind="barh",
    stacked=True,
    figsize=(10, 12),
    color=["royalblue", "orange"]
)

plt.title("Defensive Playcalling Tendencies by Team")
plt.xlabel("Percentage (%)")
plt.ylabel("NFL Team")
plt.axvline(x=60.31, color="black", linestyle="--")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

# %% NFL Team Data

import nflreadpy as nfl
import pandas as pd

team_data = nfl.load_teams().to_pandas()

team_data = team_data[[
    "team_abbr",
    "team_name",
    "team_color",
    "team_color2",
    "team_logo_espn"
]].copy()

team_data.to_csv(
    TEAM_DATA_PATH,
    index=False
)

print(team_data.head())
print(team_data.shape)