import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("dataset/ai4i2020.csv")

# Set graph style
sns.set_style("whitegrid")


# ==================================
# GRAPH 1: Machine Failure Distribution
# ==================================

plt.figure(figsize=(7, 5))

sns.countplot(
    x="Machine failure",
    data=df
)

plt.title("Machine Failure Distribution")
plt.xlabel("Machine Failure (0 = No, 1 = Yes)")
plt.ylabel("Number of Machines")

plt.savefig("machine_failure.png")
plt.show()


# ==================================
# GRAPH 2: Failure Type Distribution
# ==================================

failure_columns = ["TWF", "HDF", "PWF", "OSF", "RNF"]

failure_counts = df[failure_columns].sum()

plt.figure(figsize=(8, 5))

failure_counts.plot(kind="bar")

plt.title("Different Types of Machine Failures")
plt.xlabel("Failure Type")
plt.ylabel("Number of Failures")

plt.xticks(rotation=0)

plt.savefig("failure_types.png")
plt.show()


# ==================================
# GRAPH 3: Temperature Analysis
# ==================================

plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="Air temperature [K]",
    y="Process temperature [K]",
    hue="Machine failure",
    alpha=0.6
)

plt.title("Temperature vs Machine Failure")

plt.savefig("temperature_analysis.png")
plt.show()


# ==================================
# GRAPH 4: Torque Analysis
# ==================================

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Machine failure",
    y="Torque [Nm]"
)

plt.title("Torque vs Machine Failure")

plt.savefig("torque_analysis.png")
plt.show()


# ==================================
# GRAPH 5: Tool Wear Analysis
# ==================================

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Machine failure",
    y="Tool wear [min]"
)

plt.title("Tool Wear vs Machine Failure")

plt.savefig("tool_wear_analysis.png")
plt.show()


# ==================================
# GRAPH 6: Correlation Heatmap
# ==================================

numeric_df = df.select_dtypes(include="number")

plt.figure(figsize=(12, 8))

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Feature Correlation Heatmap")

plt.savefig("correlation_heatmap.png")
plt.show()


print("\nEDA Completed Successfully!")