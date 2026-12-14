
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# 1. Load Dataset

df = pd.read_csv("india_covid_series.csv")

df["date"] = pd.to_datetime(
    df["date"],
    format="%d-%m-%Y"
)

print(df.head())
print(df.shape)
print(df.columns)
print(df.info())


# 2. Data Cleaning

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

df = df.drop_duplicates()

print("\nAfter Removing Duplicates:")
print(df.shape)


# 3. NumPy Analysis

confirmed = df["new_confirmed"].to_numpy()
recovered = df["new_recovered"].to_numpy()
deceased = df["new_deaths"].to_numpy()

print("\nAverage Daily Cases:", np.mean(confirmed))
print("Maximum Daily Cases:", np.max(confirmed))
print("Minimum Daily Cases:", np.min(confirmed))

print("Average Recoveries:", np.mean(recovered))
print("Total Deaths:", np.sum(deceased))


# 4. Highest COVID Cases

highest = df["new_confirmed"].max()
index = df["new_confirmed"].idxmax()

print("\nHighest Daily Cases:", highest)
print("Date:", df.loc[index, "date"])
print("State:", df.loc[index, "state"])

print("Total Confirmed Records:", df["total_confirmed"].sum())
print("Total Recovered Records:", df["total_recovered"].sum())
print("Total Death Records:", df["total_deaths"].sum())


# 5. Recovery Rate and Death Rate

latest_date = df["date"].max()
latest_data = df[df["date"] == latest_date]

total_confirmed = latest_data["total_confirmed"].sum()
total_recovered = latest_data["total_recovered"].sum()
total_deceased = latest_data["total_deaths"].sum()

recovery_rate = (total_recovered / total_confirmed) * 100
death_rate = (total_deceased / total_confirmed) * 100

print("\nCOVID Recovery Rate:", recovery_rate)
print("COVID Death Rate:", death_rate)


# 6. Prepare Chart Data

daily = df.groupby("date")["new_confirmed"].sum()

state_cases = df.groupby("state")["total_confirmed"].mean()

recovery = latest_data.groupby("state")["total_recovered"].sum()

top_recovery = recovery.nlargest(5)
other = recovery.sum() - top_recovery.sum()

pie_data = list(top_recovery.values) + [other]
pie_labels = list(top_recovery.index) + ["Other"]

states = sorted(df["state"].unique())

box_data = [
    df.loc[df["state"] == state, "new_deaths"].values
    for state in states
]


# 7. Individual Chart 1 - Line Chart

plt.figure(figsize=(11, 5))

plt.plot(
    daily.index,
    daily.values,
    color="blue",
    marker="o",
    linewidth=2
)

plt.title("Daily Confirmed Cases")
plt.xlabel("Date")
plt.ylabel("Confirmed Cases")
plt.xticks(rotation=45)
plt.grid(alpha=0.4)
plt.tight_layout()
plt.show()


# 8. Individual Chart 2 - Bar Chart

plt.figure(figsize=(12, 6))

plt.bar(
    state_cases.index,
    state_cases.values,
    color="teal"
)

plt.title("State-wise Confirmed Cases")
plt.xlabel("State")
plt.ylabel("Average Confirmed Cases")
plt.xticks(rotation=55, ha="right")
plt.tight_layout()
plt.show()


# 9. Individual Chart 3 - Histogram

plt.figure(figsize=(10, 5))

plt.hist(
    df["positivity_rate_pct"],
    bins=20,
    color="orange",
    edgecolor="black"
)

plt.title("Positivity Rate Distribution")
plt.xlabel("Positivity Rate")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()


# 10. Individual Chart 4 - Pie Chart

plt.figure(figsize=(9, 7))

plt.pie(
    pie_data,
    labels=pie_labels,
    autopct="%1.1f%%",
    startangle=90,
    textprops={"fontsize": 9}
)

plt.title("State-wise Recovery Distribution")
plt.tight_layout()
plt.show()


# 11. Individual Chart 5 - Scatter Plot

plt.figure(figsize=(10, 6))

plt.scatter(
    df["total_tests"],
    df["total_confirmed"],
    color="purple",
    alpha=0.6,
    s=40
)

plt.title("Total Tests vs Confirmed Cases")
plt.xlabel("Total Tests")
plt.ylabel("Total Confirmed")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# 12. Individual Chart 6 - Box Plot

plt.figure(figsize=(13, 6))

bp = plt.boxplot(
    box_data,
    tick_labels=states,
    patch_artist=True
)

for patch in bp["boxes"]:
    patch.set_facecolor("skyblue")

plt.title("State-wise New Deaths")
plt.xlabel("State")
plt.ylabel("New Deaths")
plt.xticks(rotation=55, ha="right")
plt.tight_layout()
plt.show()


# 13. Final Dashboard - 6 Charts

print("\nCreating Final Dashboard...")

plt.close("all")

fig, axes = plt.subplots(
    3, 2,
    figsize=(16, 10)
)

fig.suptitle(
    "INDIA COVID-19 DATA ANALYTICS DASHBOARD",
    fontsize=19,
    fontweight="bold"
)


# 1. Line Chart

axes[0, 0].plot(
    daily.index,
    daily.values,
    color="blue",
    marker="o",
    linewidth=2
)

axes[0, 0].set_title("Daily Confirmed Cases")
axes[0, 0].set_xlabel("Date")
axes[0, 0].set_ylabel("Confirmed Cases")

axes[0, 0].xaxis.set_major_locator(
    mdates.DayLocator(interval=5)
)

axes[0, 0].xaxis.set_major_formatter(
    mdates.DateFormatter("%d-%b")
)

axes[0, 0].tick_params(axis="x", rotation=35)
axes[0, 0].grid(alpha=0.3)


# 2. Bar Chart

axes[0, 1].bar(
    state_cases.index,
    state_cases.values,
    color="teal"
)

axes[0, 1].set_title("State-wise Confirmed Cases")
axes[0, 1].set_xlabel("State")
axes[0, 1].set_ylabel("Average Cases")

axes[0, 1].tick_params(
    axis="x",
    rotation=45,
    labelsize=7
)


# 3. Histogram

axes[1, 0].hist(
    df["positivity_rate_pct"],
    bins=20,
    color="orange",
    edgecolor="black"
)

axes[1, 0].set_title("Positivity Rate Distribution")
axes[1, 0].set_xlabel("Positivity Rate")
axes[1, 0].set_ylabel("Frequency")


# 4. Pie Chart

total_pie = sum(pie_data)

legend_labels = [
    f"{name} ({value / total_pie * 100:.1f}%)"
    for name, value in zip(pie_labels, pie_data)
]

wedges, _ = axes[1, 1].pie(
    pie_data,
    startangle=90,
    radius=0.75,
    wedgeprops={"edgecolor": "white", "linewidth": 1.5}
)

axes[1, 1].legend(
    wedges,
    legend_labels,
    title="States and Percentage",
    loc="center left",
    bbox_to_anchor=(0.85, 0.5),
    fontsize=8
)

axes[1, 1].set_title("State-wise Recovery Distribution")
axes[1, 1].set_aspect("equal")


# 5. Scatter Plot

axes[2, 0].scatter(
    df["total_tests"],
    df["total_confirmed"],
    color="purple",
    alpha=0.6,
    s=25
)

axes[2, 0].set_title("Tests vs Confirmed Cases")
axes[2, 0].set_xlabel("Total Tests")
axes[2, 0].set_ylabel("Total Confirmed")
axes[2, 0].grid(alpha=0.3)


# 6. Box Plot

bp = axes[2, 1].boxplot(
    box_data,
    tick_labels=states,
    patch_artist=True,
    showfliers=False
)

for patch in bp["boxes"]:
    patch.set_facecolor("skyblue")

axes[2, 1].set_title("State-wise New Deaths")
axes[2, 1].set_xlabel("State")
axes[2, 1].set_ylabel("New Deaths")

axes[2, 1].tick_params(
    axis="x",
    rotation=45,
    labelsize=7
)


# Dashboard Spacing

plt.tight_layout(
    rect=[0, 0, 1, 0.94],
    h_pad=4,
    w_pad=3
)

# Save Dashboard Image

fig.savefig(
    "COVID_Dashboard.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Dashboard Created Successfully!")

