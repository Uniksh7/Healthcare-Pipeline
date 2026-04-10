from pyspark.sql.functions import *
from pyspark.sql.types import DoubleType, IntegerType
from pyspark.sql.window import Window

class PatientTransformations:
    def __init__(self, df):
        self._df = df
    def get_df(self):
        return self._df

#Cleaning 
    def cast_numeric_columns(self):
        print("Casting numeric columns...")
        self._df = self._df \
            .withColumn("glucose_level", col("glucose_level").cast(DoubleType())) \
            .withColumn("cholesterol_total", col("cholesterol_total").cast(DoubleType())) \
            .withColumn("weight_lbs", col("weight_lbs").cast(DoubleType())) \
            .withColumn("height_in", col("height_in").cast(DoubleType()))
        return self

    def drop_null_rows(self):
        before = self._df.count()
        self._df = self._df.na.drop(
            subset=["glucose_level", "cholesterol_total", "hba1c"],
            how="all"
        )
        print(f"Dropped {before - self._df.count()} fully-null rows.")
        return self

    def fill_nulls_with_mean(self):
        numeric_cols = ["glucose_level", "cholesterol_total", "bmi", "hba1c"]
        means = self._df.select([mean(c).alias(c) for c in numeric_cols]).collect()[0]
        fill_dict = {c: means[c] for c in numeric_cols if means[c] is not None}
        self._df = self._df.fillna(fill_dict)
        print("Filled nulls with column means.")
        return self

    def remove_duplicates(self):
        before = self._df.count()
        self._df = self._df.dropDuplicates(["visit_id"])
        print(f"Removed {before - self._df.count()} duplicate rows.")
        return self

#Feature Engineering 
    def add_bmi_category(self):
        self._df = self._df.withColumn(
            "bmi_category",
            when(col("bmi") < 18.5, "Underweight")
             .when((col("bmi") >= 18.5) & (col("bmi") < 25), "Normal")
             .when((col("bmi") >= 25) & (col("bmi") < 30), "Overweight")
             .when(col("bmi") >= 30, "Obese")
             .otherwise("Unknown")
        )
        print("Added bmi_category column.")
        return self

    def add_age_band(self):
        self._df = self._df.withColumn(
            "age_band",
            when(col("age") <= 17, "0-17")
             .when((col("age") >= 18) & (col("age") <= 34), "18-34")
             .when((col("age") >= 35) & (col("age") <= 54), "35-54")
             .when((col("age") >= 55) & (col("age") <= 74), "55-74")
             .when(col("age") >= 75, "75+")
             .otherwise("Unknown")
        )
        print("Added age_band column.")
        return self

    def add_extended_stay_flag(self):
        self._df = self._df.withColumn(
            "extended_flag",
            when(col("length_of_stay_days") > 7, 1).otherwise(0)
        )
        print("Added extended_flag column.")
        return self

    def add_high_risk_flag(self):
        self._df = self._df.withColumn(
            "high_risk_flag",
            when(
                col("primary_diagnosis_code").isin("E11.9", "I10") &
                (col("hba1c") > 7.0), 1
            ).otherwise(0)
        )
        print("Added high_risk_flag column.")
        return self

    def add_visit_date_features(self):
        self._df = self._df \
            .withColumn("visit_month", month("visit_date")) \
            .withColumn("visit_quarter", quarter("visit_date")) \
            .withColumn("visit_year", year("visit_date")) \
            .withColumn(
                "visit_season",
                when(col("visit_month").isin(12, 1, 2), "Winter")
                 .when(col("visit_month").isin(3, 4, 5), "Spring")
                 .when(col("visit_month").isin(6, 7, 8), "Summer")
                 .when(col("visit_month").isin(9, 10, 11), "Fall")
            )
        print("Added visit date features (month, quarter, year, season).")
        return self

    def add_age_at_visit(self):
        self._df = self._df.withColumn(
            "age_at_visit",
            (datediff(col("visit_date"), col("date_of_birth")) / 365).cast(IntegerType())
        )
        self._df = self._df.withColumn(
            "age_at_visit",
            when(col("age_at_visit") < 0, 0).otherwise(col("age_at_visit"))
        )
        print("Added age_at_visit column.")
        return self
    
#Aggregations 

    def revenue_by_department(self):
        return self._df.groupBy("department").agg(
            round(sum("total_charge"), 2).alias("total_revenue"),
            round(avg("total_charge"), 2).alias("avg_charge"),
            count("visit_id").alias("visit_count")
        ).orderBy(col("total_revenue").desc())

    def avg_stay_by_dept_and_facility(self):
        return self._df.groupBy("department", "facility_id").agg(
            round(avg("length_of_stay_days"), 2).alias("avg_stay_days"),
            count("visit_id").alias("visit_count")
        ).orderBy(col("avg_stay_days").desc())

    def top_diagnoses(self, n=10):
        return self._df \
            .groupBy("primary_diagnosis_code", "primary_diagnosis_desc") \
            .count() \
            .orderBy(col("count").desc()) \
            .limit(n)

    def insurance_payout_ratio(self):
        return self._df.groupBy("insurance_type").agg(
            round(avg(col("insurance_paid") / col("total_charge")), 4).alias("avg_pay_ratio"),
            round(sum("insurance_paid"), 2).alias("total_insurance_paid"),
            round(sum("total_charge"), 2).alias("total_charged")
        )

#Window Functions

    def rank_patients_by_spend(self):
        patient_spend = self._df.groupBy("patient_id") \
            .agg(round(sum("total_charge"), 2).alias("total_spend"))
        window = Window.orderBy(col("total_spend").desc())
        return patient_spend.withColumn("spend_rank", rank().over(window))

    def rank_facilities_by_revenue(self):
        facility_rev = self._df.groupBy("facility_id") \
            .agg(round(sum("total_charge"), 2).alias("total_revenue"))
        window = Window.orderBy(col("total_revenue").desc())
        return facility_rev.withColumn("facility_revenue_rank",rank().over(window))

    def running_avg_charge_by_dept(self):
        window = Window.partitionBy("department").orderBy("total_charge")
        return self._df \
            .withColumn("running_avg_dept", avg("total_charge").over(window)) \
            .select("department", "total_charge", "running_avg_dept")

    def lag_previous_visit_date(self):
        window = Window.partitionBy("patient_id").orderBy("visit_date")
        return self._df \
            .withColumn("prev_visit_date", lag("visit_date", 1).over(window)) \
            .select("patient_id", "visit_date", "prev_visit_date") \
            .filter(col("prev_visit_date").isNotNull()) \
            .orderBy("patient_id", "visit_date")