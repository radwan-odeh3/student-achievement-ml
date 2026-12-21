import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src import config as C
from src.data_utils import load_raw, clean_data


def load_clean_training_data():

    # Load original training data
    df = load_raw(C.TRAIN_PATH)

    # Apply Member 2 cleaning function
    df = clean_data(df)

    return df

def plot_class_distribution(df):

    C.FIG_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))

    ax = sns.countplot(
        data=df,
        x=C.TARGET,
        order=C.TARGET_ORDER
    )

    ax.set_title("Student Achievement Level Distribution")
    ax.set_xlabel("Achievement Level")
    ax.set_ylabel("Number of Students")

    for container in ax.containers:
        ax.bar_label(container)

    plt.tight_layout()

    save_path = C.FIG_DIR / "class_distribution.png"

    plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()
    plt.close()

    print("Figure saved to:", save_path)
def plot_numeric_features_by_class(df):

    C.FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Histograms
    fig, axes = plt.subplots(2, 3, figsize=(17, 10))
    axes = axes.flatten()

    for i, col in enumerate(C.NUMERIC):

        sns.histplot(
            data=df,
            x=col,
            hue=C.TARGET,
            bins=20,
            element="step",
            stat="density",
            common_norm=False,
            ax=axes[i]
        )

        axes[i].set_title(f"{col} Distribution by Achievement Level")
        axes[i].set_xlabel(col)
        axes[i].set_ylabel("Density")

    fig.suptitle(
        "Numerical Features Distribution by Achievement Level",
        fontsize=16
    )

    plt.tight_layout()

    plt.savefig(
        C.FIG_DIR / "numeric_histograms_by_class.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()


    # 2. Boxplots
    fig, axes = plt.subplots(2, 3, figsize=(17, 10))
    axes = axes.flatten()

    for i, col in enumerate(C.NUMERIC):

        sns.boxplot(
            data=df,
            x=C.TARGET,
            y=col,
            order=C.TARGET_ORDER,
            ax=axes[i]
        )

        axes[i].set_title(f"{col} by Achievement Level")
        axes[i].set_xlabel("Achievement Level")
        axes[i].set_ylabel(col)

    fig.suptitle(
        "Numerical Features Boxplots by Achievement Level",
        fontsize=16
    )

    plt.tight_layout()

    plt.savefig(
        C.FIG_DIR / "numeric_boxplots_by_class.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()

    print("Numeric histograms and boxplots saved successfully.")
def plot_categorical_features_by_class(df):

    C.FIG_DIR.mkdir(parents=True, exist_ok=True)

    # All categorical features
    categorical_cols = (
        list(C.ORDINAL.keys())
        + list(C.BINARY.keys())
        + list(C.NOMINAL)
    )

    # Define the correct order of categories
    category_orders = {}

    category_orders.update(C.ORDINAL)

    category_orders.update({
        col: list(values)
        for col, values in C.BINARY.items()
    })

    category_orders["Commute_Mode"] = [
        "Walk", "Bicycle", "Bus", "Car"
    ]

    # Create one count plot for each feature
    for col in categorical_cols:

        plt.figure(figsize=(9, 5))

        ax = sns.countplot(
            data=df,
            x=col,
            hue=C.TARGET,
            order=category_orders[col],
            hue_order=C.TARGET_ORDER
        )

        ax.set_title(f"{col} by Achievement Level")
        ax.set_xlabel(col)
        ax.set_ylabel("Number of Students")

        plt.xticks(rotation=25)
        plt.legend(title="Achievement Level")

        plt.tight_layout()

        save_path = C.FIG_DIR / f"categorical_{col}.png"

        plt.savefig(
            save_path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

    print("All categorical count plots saved successfully.")

def plot_correlation_heatmap(df):

    C.FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Calculate correlation between numerical features
    corr_matrix = df[C.NUMERIC].corr()

    plt.figure(figsize=(10, 8))

    sns.heatmap(
        corr_matrix,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        vmin=-1,
        vmax=1,
        center=0,
        square=True
    )

    plt.title("Correlation Heatmap of Numerical Features")

    plt.tight_layout()

    save_path = C.FIG_DIR / "correlation_heatmap.png"

    plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()
    plt.close()

    print("Correlation heatmap saved to:", save_path)    
def plot_feature_pair(df):

    C.FIG_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(9, 6))

    sns.scatterplot(
    data=df,
    x="Hours_Studied",
    y="Attendance",
    hue=C.TARGET,
    hue_order=C.TARGET_ORDER,
    alpha=0.25,
    s=18,
    linewidth=0
)

    plt.title("Hours Studied vs Attendance")
    plt.xlabel("Hours Studied per Week")
    plt.ylabel("Attendance Percentage")

    plt.legend(title="Achievement Level")

    plt.tight_layout()

    save_path = C.FIG_DIR / "attendance_vs_hours.png"

    plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()
    plt.close()

    print("Feature pair plot saved to:", save_path)

def main():

    df = load_clean_training_data()

    print("===== DATA INFORMATION =====")

    print("Dataset shape:", df.shape)

    print("\n===== MISSING VALUES =====")

    print(df.isnull().sum())

    print("\n===== TARGET DISTRIBUTION =====")

    print(df[C.TARGET].value_counts())
    plot_class_distribution(df)
    plot_numeric_features_by_class(df)
    plot_categorical_features_by_class(df)
    plot_correlation_heatmap(df)
    plot_feature_pair(df)




if __name__ == "__main__":
    main()