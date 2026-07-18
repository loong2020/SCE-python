"""
Python translation of the original ``Tutorial.r``.

Run with::

    uv run python Tutorial/tutorial.py

The script demonstrates:

1. Fitting a single-tree SCA model.
2. Fitting an SCE ensemble (single predictant).
3. Fitting an SCE ensemble with multiple predictants.
4. Recursive Feature Elimination (RFE).
"""

from __future__ import annotations

from sce import (
    evaluate,
    importance,
    load_air_quality_testing,
    load_air_quality_training,
    load_streamflow_testing_10var,
    load_streamflow_testing_22var,
    load_streamflow_training_10var,
    load_streamflow_training_22var,
    plot_rfe,
    predict,
    rfe_sce,
    sca,
    sce,
    summary,
)


def section(title: str) -> None:
    print()
    print(title)
    print("=" * len(title))
    print()


def main() -> None:
    print("SCE Package Tutorial")
    print("===================")
    print()

    # -------------------------------------------------------------------
    section("1. SCA (Single tree) Analysis")
    training_10var = load_streamflow_training_10var()
    testing_10var = load_streamflow_testing_10var()

    predictors = ["Prcp", "SRad", "Tmax", "Tmin", "VP",
                  "smlt", "swvl1", "swvl2", "swvl3", "swvl4"]
    predictants = ["Flow"]

    print("Building SCA model...")
    sca_model = sca(
        training_data=training_10var,
        x=predictors,
        y=predictants,
        nmin=5,
        alpha=0.05,
        resolution=100,
    )
    sca_model.print_model()
    print()
    summary(sca_model)

    print("\nCalculating variable importance...")
    sca_imp = importance(sca_model, digits=2)
    print(sca_imp)

    print("\nMaking predictions...")
    sca_pred = predict(sca_model, testing_10var)
    print(sca_pred.head())

    print("\nEvaluating performance...")
    perf = evaluate(sca_model, testing_data=testing_10var,
                    training_data=training_10var, digits=2)
    print(perf)

    # -------------------------------------------------------------------
    section("2. SCE (Tree ensemble) Analysis")
    print("Building SCE model...")
    sce_model = sce(
        training_data=training_10var,
        x=predictors,
        y=predictants,
        mfeature=round(0.5 * len(predictors)),
        nmin=5,
        ntree=40,
        alpha=0.05,
        resolution=100,
        parallel=True,
        random_state=0,
    )
    sce_model.print_model()
    print()
    summary(sce_model)

    print("\nMaking predictions...")
    sce_pred = predict(sce_model, testing_10var)
    print(sce_pred["Testing"].head())

    print("\nCalculating variable importance...")
    sce_imp = importance(sce_model, oob_weight=True, digits=2)
    print(sce_imp)

    print("\nEvaluating performance...")
    evaluation = evaluate(sce_model, testing_data=testing_10var,
                          training_data=training_10var, digits=2)
    print(evaluation)

    # -------------------------------------------------------------------
    section("3. Multiple Predictants Case")
    aq_training = load_air_quality_training()
    aq_testing = load_air_quality_testing()
    predictors_aq = ["SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
    predictants_aq = ["PM2.5", "PM10"]

    print("Building SCE model with multiple predictants...")
    aq_model = sce(
        training_data=aq_training,
        x=predictors_aq,
        y=predictants_aq,
        mfeature=round(len(predictors_aq) / 2),
        nmin=5,
        ntree=40,
        alpha=0.05,
        random_state=123,
    )
    aq_model.print_model()

    print("\nMaking predictions...")
    aq_pred = predict(aq_model, aq_testing)
    print(aq_pred["Testing"].head())

    print("\nCalculating variable importance...")
    imp_ranking = importance(aq_model, digits=2)
    print(imp_ranking.sort_values("Relative_Importance", ascending=False))

    print("\nEvaluating performance...")
    aq_evaluation = evaluate(aq_model, testing_data=aq_testing,
                              training_data=aq_training, digits=2)
    for pred, df in aq_evaluation.items():
        print(f"\n-- {pred} --")
        print(df)

    # -------------------------------------------------------------------
    section("4. Recursive Feature Elimination")
    training_22 = load_streamflow_training_22var()
    testing_22 = load_streamflow_testing_22var()
    predictors_22 = [
        "Precipitation", "Radiation", "Tmax", "Tmin", "VP",
        "Precipitation_2Mon", "Radiation_2Mon", "Tmax_2Mon", "Tmin_2Mon", "VP_2Mon",
        "PNA", "Nino3.4", "IPO", "PDO",
        "PNA_lag1", "Nino3.4_lag1", "IPO_lag1", "PDO_lag1",
        "PNA_lag2", "Nino3.4_lag2", "IPO_lag2", "PDO_lag2",
    ]
    predictants_22 = ["Flow"]

    print("Performing Recursive Feature Elimination...")
    result = rfe_sce(
        training_data=training_22,
        testing_data=testing_22,
        predictors=predictors_22,
        predictant=predictants_22,
        nmin=5,
        ntree=48,
        alpha=0.05,
        resolution=1000,
        step=3,
        verbose=False,
        random_state=0,
    )
    print(result["summary"])

    try:
        import matplotlib.pyplot as plt

        plot_rfe(result, main="RFE for Streamflow")
        plt.tight_layout()
        plt.savefig("rfe_streamflow.png", dpi=300)
        print("Saved plot to rfe_streamflow.png")
    except ImportError:
        print("matplotlib not installed; skipping RFE plot")


if __name__ == "__main__":
    main()
