from session import SparkSessionManager
from load_data import DataLoader
from transformations import PatientTransformations

#Change this path to your CSV location 
DATA_PATH = "hdfs://localhost:9000/user/unik/es_project/patients.csv"


def main():
    # 1. Start Spark
    session_manager = SparkSessionManager()
    spark = session_manager.get_session()

    # 2. Load raw data
    loader = DataLoader(spark)
    raw_df = loader.load_csv(DATA_PATH)
    raw_df.printSchema()

    # 3. Clean and enrich the data
    transformer = (
        PatientTransformations(raw_df)
        .cast_numeric_columns()
        .drop_null_rows()
        .fill_nulls_with_mean()
        .remove_duplicates()
        .add_bmi_category()
        .add_age_band()
        .add_extended_stay_flag()
        .add_high_risk_flag()
        .add_visit_date_features()
        .add_age_at_visit()
    )
    df = transformer.get_df()

    # 4. Show cleaned data sample
    print("\n--- Cleaned & Enriched Data Sample ---")
    df.select(
        "visit_id", "patient_id", "age", "age_band",
        "bmi", "bmi_category", "high_risk_flag",
        "visit_date", "visit_season", "age_at_visit"
    ).show(5, truncate=False)

    # 5. Aggregations
    print("\n--- Revenue by Department ---")
    transformer.revenue_by_department().show(5)

    print("\n--- Average Stay by Department & Facility ---")
    transformer.avg_stay_by_dept_and_facility().show(5)

    print("\n--- Top 10 Diagnoses ---")
    transformer.top_diagnoses(n=10).show(truncate=False)

    print("\n--- Insurance Payout Ratio ---")
    transformer.insurance_payout_ratio().show()

    # 6. Window functions
    print("\n--- Top 5 Patients by Total Spend ---")
    transformer.rank_patients_by_spend().show(5)

    print("\n--- Top 5 Facilities by Revenue ---")
    transformer.rank_facilities_by_revenue().show(5)

    print("\n--- Running Average Charge by Department ---")
    transformer.running_avg_charge_by_dept().show(5)

    print("\n--- Previous Visit Dates per Patient ---")
    transformer.lag_previous_visit_date().show(10)

    # 7. Stop Spark
    session_manager.stop()
    print("Done!")


if __name__ == "__main__":
    main()